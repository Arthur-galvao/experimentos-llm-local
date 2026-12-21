"""Move 37 spherical hyper-token gate v2: CPU-only unit tests (no torch).

Covers scripts/eval_move37_spherical_gate_v2.py:
  - contiguous block partitioning (100% coverage, balanced remainder)
  - C4_salience vs C4_chordal: a divergent decision token outweights repeated
    syntactic filler tokens and pulls the mean toward itself
  - C4_recency weights are linear and order-sensitive
  - unit-norm output and nGPT rho scaling for every spherical method
  - block_hyper_tokens dispatch, C8 empty, C1 raw last token
  - exact float64 KL / teacher-forced NLL helpers
  - all four pre-registered verdict branches (GO, PARTIAL_SIGNAL, NO_GO,
    CEILING_INVALID) plus their boundaries
  - `--mode dry-run` CLI end-to-end (0 CU, no torch import, JSON + Markdown)

Stdlib unittest + NumPy only.
"""

import contextlib
import importlib.util
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = _load("eval_move37_spherical_gate_v2", Path("scripts") / "eval_move37_spherical_gate_v2.py")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def base_mean_delta():
    return {
        "C0_full": 0.0,
        "C1_block_last": 0.30,
        "C4_chordal": 0.25,
        "C4_salience": 0.20,
        "C4_recency": 0.28,
        "C5_karcher": 0.24,
        "C6_cross_shuffled": 0.50,
        "C7_random_unit": 0.55,
        "C8_drop_cot": 0.45,
    }


def v2_metrics(salience=0.20, ci=(-0.2, -0.01), **over):
    mean = base_mean_delta()
    mean["C4_salience"] = salience
    mean["C4_chordal"] = salience + 0.05
    mean["C4_recency"] = salience + 0.08
    mean["C5_karcher"] = salience + 0.04
    mean.update(over)
    return {
        "mean_delta_nll": mean,
        "paired_ci95_best_minus_block_last": list(ci) if ci is not None else None,
    }


class TestPartitionBlocks(unittest.TestCase):
    def test_exact_split(self):
        self.assertEqual(gate.partition_blocks(128, 16), [(i * 8, (i + 1) * 8) for i in range(16)])

    def test_remainder_goes_first_and_covers_all(self):
        blocks = gate.partition_blocks(130, 16)
        self.assertEqual(len(blocks), 16)
        sizes = [b - a for a, b in blocks]
        self.assertEqual(sum(sizes), 130)
        self.assertEqual(sizes[:2], [9, 9])
        self.assertEqual(sizes[2:], [8] * 14)
        self.assertEqual(blocks[0][0], 0)
        self.assertEqual(blocks[-1][1], 130)
        for (a, b), (c, _) in itertools.pairwise(blocks):
            self.assertEqual(b, c)
            self.assertLess(a, b)

    def test_k_larger_than_n_gives_singletons(self):
        self.assertEqual(gate.partition_blocks(5, 16), [(i, i + 1) for i in range(5)])

    def test_k_equals_one(self):
        self.assertEqual(gate.partition_blocks(37, 1), [(0, 37)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gate.partition_blocks(0, 4)
        with self.assertRaises(ValueError):
            gate.partition_blocks(10, 0)
        with self.assertRaises(ValueError):
            gate.partition_blocks(-3, 2)


class TestSalience(unittest.TestCase):
    def setUp(self):
        self.filler = unit([1.0, 0.0, 0.0])
        self.outlier = unit([0.0, 1.0, 0.0])
        self.block = np.stack([self.filler] * 7 + [self.outlier], axis=0)

    def test_outlier_weight_dominates_filler(self):
        w = gate.salience_weights(self.block)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertGreater(float(w[-1]), 5.0 * float(w[0]))

    def test_salience_mean_is_pulled_toward_outlier(self):
        chordal = gate.chordal_spherical_mean(self.block)
        salience = gate.salience_spherical_mean(self.block)
        self.assertGreater(float(salience @ self.outlier), float(chordal @ self.outlier))
        self.assertAlmostEqual(float(np.linalg.norm(salience)), 1.0, places=12)

    def test_identical_vectors_give_uniform_weights(self):
        v = unit([1.0, 2.0, 3.0, 4.0])
        w = gate.salience_weights(np.stack([v] * 5, axis=0))
        np.testing.assert_allclose(w, np.full(5, 0.2), atol=1e-12)

    def test_salience_differs_from_chordal_on_skewed_block(self):
        self.assertGreater(
            float(np.linalg.norm(gate.salience_spherical_mean(self.block)
                                - gate.chordal_spherical_mean(self.block))),
            1e-3,
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gate.salience_weights(self.block, eps=0.0)
        with self.assertRaises(ValueError):
            gate.salience_weights([[0.0, 0.0]])


class TestRecency(unittest.TestCase):
    def test_linear_weights(self):
        np.testing.assert_allclose(gate.recency_weights(4), [0.1, 0.2, 0.3, 0.4], atol=1e-12)

    def test_matches_weighted_chordal(self):
        rng = np.random.default_rng(0)
        block = rng.normal(size=(6, 5))
        np.testing.assert_allclose(
            gate.recency_spherical_mean(block),
            gate.chordal_spherical_mean(block, weights=gate.recency_weights(6)),
            atol=1e-12,
        )

    def test_order_sensitive(self):
        rng = np.random.default_rng(1)
        block = rng.normal(size=(8, 4))
        a = gate.recency_spherical_mean(block)
        b = gate.recency_spherical_mean(block[::-1])
        self.assertGreater(float(np.linalg.norm(a - b)), 1e-3)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gate.recency_weights(0)


class TestNormScaling(unittest.TestCase):
    def test_scale_to_rho_preserves_direction(self):
        v = np.array([3.0, 0.0, 4.0])
        out = gate.scale_to_rho(v, 2.5)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 2.5, places=12)
        np.testing.assert_allclose(out, unit(v) * 2.5, atol=1e-12)

    def test_scale_to_rho_rejects_bad_input(self):
        for rho in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gate.scale_to_rho([1.0, 1.0], rho)
        with self.assertRaises(ValueError):
            gate.scale_to_rho([0.0, 0.0], 1.0)

    def test_block_rho_is_median_norm(self):
        emb = np.array([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]])  # norms 5, 2, 1
        self.assertAlmostEqual(gate.block_rho(emb), 2.0)


class TestBlockHyperTokens(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.blocks = [rng.normal(size=(5, 6)), rng.normal(size=(3, 6)), rng.normal(size=(8, 6))]
        self.rhos = [1.5, 0.5, 2.0]

    def test_one_vector_per_block(self):
        for method in gate.SPHERICAL_METHODS + ("C6_cross_shuffled", "C1_block_last"):
            out = gate.block_hyper_tokens(self.blocks, method, rhos=self.rhos, rng=np.random.default_rng(0))
            self.assertEqual(len(out), len(self.blocks), method)
            self.assertTrue(all(v.shape == (6,) for v in out), method)

    def test_spherical_methods_are_unit_norm_without_rho(self):
        for method in gate.SPHERICAL_METHODS + ("C6_cross_shuffled",):
            out = gate.block_hyper_tokens(self.blocks, method, rng=np.random.default_rng(0))
            for v in out:
                self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12, msg=method)

    def test_spherical_methods_respect_rho(self):
        for method in gate.SPHERICAL_METHODS + ("C6_cross_shuffled", "C7_random_unit"):
            out = gate.block_hyper_tokens(self.blocks, method, rhos=self.rhos, rng=np.random.default_rng(0))
            for v, rho in zip(out, self.rhos):
                self.assertAlmostEqual(float(np.linalg.norm(v)), rho, places=12, msg=method)

    def test_rho_scaling_keeps_direction(self):
        for method in gate.SPHERICAL_METHODS:
            plain = gate.block_hyper_tokens(self.blocks, method)
            scaled = gate.block_hyper_tokens(self.blocks, method, rhos=self.rhos)
            for p, s in zip(plain, scaled):
                np.testing.assert_allclose(unit(p), unit(s), atol=1e-12, err_msg=method)

    def test_c1_is_raw_last_token_unscaled(self):
        out = gate.block_hyper_tokens(self.blocks, "C1_block_last", rhos=self.rhos)
        for v, block in zip(out, self.blocks):
            np.testing.assert_allclose(v, unit(block[-1]), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12)

    def test_c6_uses_given_blocks_like_chordal(self):
        cross = [np.flip(b, axis=0) for b in self.blocks]
        c6 = gate.block_hyper_tokens(cross, "C6_cross_shuffled", rhos=self.rhos)
        c4 = gate.block_hyper_tokens(cross, "C4_chordal", rhos=self.rhos)
        for a, b in zip(c6, c4):
            np.testing.assert_allclose(a, b, atol=1e-12)

    def test_c8_drop_cot_is_empty(self):
        self.assertEqual(gate.block_hyper_tokens(self.blocks, "C8_drop_cot"), [])

    def test_deterministic_random(self):
        a = gate.block_hyper_tokens(self.blocks, "C7_random_unit", rng=np.random.default_rng(3))
        b = gate.block_hyper_tokens(self.blocks, "C7_random_unit", rng=np.random.default_rng(3))
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1e-12)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            gate.block_hyper_tokens(self.blocks, "nope")
        with self.assertRaises(ValueError):
            gate.block_hyper_tokens(self.blocks, "C4_chordal", rhos=[1.0])
        with self.assertRaises(ValueError):
            gate.block_hyper_tokens(self.blocks, "C7_random_unit")
        with self.assertRaises(ValueError):
            gate.block_hyper_tokens([], "C4_chordal")


class TestKLAndNLL(unittest.TestCase):
    def test_kl_identical_is_zero(self):
        logits = np.array([0.3, -1.2, 4.0, 2.5])
        self.assertEqual(gate.kl_divergence_from_logits(logits, logits), 0.0)

    def test_kl_shifted_is_positive(self):
        p = np.zeros(5)
        q = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertGreater(gate.kl_divergence_from_logits(p, q), 0.0)

    def test_kl_two_class_analytic(self):
        p = np.array([0.0, 0.0])
        q = np.array([math.log(3.0), 0.0])
        expected = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
        self.assertAlmostEqual(gate.kl_divergence_from_logits(p, q), expected, places=12)

    def test_kl_shape_mismatch(self):
        with self.assertRaises(ValueError):
            gate.kl_divergence_from_logits([0.0, 1.0], [0.0, 1.0, 2.0])

    def test_nll_delta_zero_on_identical(self):
        rng = np.random.default_rng(8)
        logits = rng.normal(size=(4, 6))
        self.assertAlmostEqual(gate._nll_delta(logits, logits, [0, 1, 2, 3]), 0.0, places=12)

    def test_nll_delta_positive_when_worse(self):
        ref = np.zeros((3, 5))
        cond = np.zeros((3, 5))
        targets = [0, 1, 2]
        cond[np.arange(3), targets] = -2.0
        self.assertGreater(gate._nll_delta(ref, cond, targets), 0.0)

    def test_nll_delta_empty_targets(self):
        self.assertEqual(gate._nll_delta(np.zeros((0, 3)), np.zeros((0, 3)), []), 0.0)

    def test_topk_agreement(self):
        logits = np.array([0.0, 3.0, 1.0, 2.0, -1.0, 0.5])
        self.assertEqual(gate._topk_agreement(logits, logits), (1.0, 1.0))
        shifted = np.array([9.0, -3.0, 5.0, 4.0, 3.0, 2.0])
        self.assertEqual(gate._topk_agreement(logits, shifted), (0.0, 0.0))


class TestV2Verdict(unittest.TestCase):
    def test_go(self):
        out = gate.evaluate_v2_verdict(v2_metrics())
        self.assertEqual(out["verdict"], "GO")
        self.assertTrue(out["anti_ceiling"])
        self.assertEqual(out["best_spherical"], "C4_salience")

    def test_partial_signal(self):
        out = gate.evaluate_v2_verdict(v2_metrics(salience=0.35))
        self.assertEqual(out["verdict"], "PARTIAL_SIGNAL")
        self.assertAlmostEqual(out["recovery_ratio"], 0.70)

    def test_no_go(self):
        out = gate.evaluate_v2_verdict(v2_metrics(salience=0.45))
        self.assertEqual(out["verdict"], "NO_GO")

    def test_ceiling_invalid_c6(self):
        out = gate.evaluate_v2_verdict(v2_metrics(C6_cross_shuffled=0.09))
        self.assertEqual(out["verdict"], "CEILING_INVALID")
        self.assertFalse(out["anti_ceiling"])

    def test_ceiling_invalid_c8(self):
        out = gate.evaluate_v2_verdict(v2_metrics(C8_drop_cot=0.09))
        self.assertEqual(out["verdict"], "CEILING_INVALID")

    def test_ceiling_invalid_wins_over_perfect_recovery(self):
        out = gate.evaluate_v2_verdict(
            v2_metrics(salience=0.0, C6_cross_shuffled=0.05)
        )
        self.assertEqual(out["verdict"], "CEILING_INVALID")

    def test_anti_ceiling_boundary_is_inclusive(self):
        out = gate.evaluate_v2_verdict(
            v2_metrics(C6_cross_shuffled=0.10, C8_drop_cot=0.10)
        )
        self.assertTrue(out["anti_ceiling"])

    def test_go_ratio_boundary_exactly_half(self):
        out = gate.evaluate_v2_verdict(v2_metrics(salience=0.25))
        self.assertAlmostEqual(out["recovery_ratio"], 0.5)
        self.assertEqual(out["verdict"], "GO")

    def test_half_recovery_without_ci_is_partial(self):
        out = gate.evaluate_v2_verdict(v2_metrics(salience=0.25, ci=None))
        self.assertEqual(out["verdict"], "PARTIAL_SIGNAL")

    def test_partial_ratio_boundary_exactly_three_quarters(self):
        out = gate.evaluate_v2_verdict(v2_metrics(salience=0.375))
        self.assertAlmostEqual(out["recovery_ratio"], 0.75)
        self.assertEqual(out["verdict"], "PARTIAL_SIGNAL")

    def test_ci_including_zero_blocks_go(self):
        out = gate.evaluate_v2_verdict(v2_metrics(ci=(-0.2, 0.01)))
        self.assertEqual(out["verdict"], "PARTIAL_SIGNAL")

    def test_best_spherical_is_minimum(self):
        out = gate.evaluate_v2_verdict(v2_metrics(C5_karcher=0.10))
        self.assertEqual(out["best_spherical"], "C5_karcher")
        self.assertEqual(out["verdict"], "GO")

    def test_missing_condition_raises(self):
        m = v2_metrics()
        del m["mean_delta_nll"]["C6_cross_shuffled"]
        with self.assertRaises(ValueError):
            gate.evaluate_v2_verdict(m)

    def test_non_finite_raises(self):
        with self.assertRaises(ValueError):
            gate.evaluate_v2_verdict(v2_metrics(C8_drop_cot=float("nan")))

    def test_missing_mean_delta_raises(self):
        with self.assertRaises(ValueError):
            gate.evaluate_v2_verdict({})


class TestBuildMetrics(unittest.TestCase):
    def _records(self):
        records = []
        for p in range(6):
            for cid, delta in zip(
                gate.CONDITION_IDS,
                [0.0, 0.3, 0.25, 0.2 + 0.01 * p, 0.28, 0.24, 0.5, 0.55, 0.45],
            ):
                records.append(
                    {
                        "condition": cid,
                        "prompt_id": f"p{p}",
                        "kl": abs(delta),
                        "top1": 1.0 - delta,
                        "top5": 1.0,
                        "delta_nll": delta,
                    }
                )
        return records

    def test_metrics_shape_and_pairing(self):
        by_cond = gate._records_by_condition(self._records())
        out = gate.build_v2_metrics(by_cond, n_bootstrap=200, seed=0)
        self.assertEqual(set(out["mean_delta_nll"]), set(gate.CONDITION_IDS))
        self.assertEqual(out["best_spherical"], "C4_salience")
        self.assertEqual(out["n_prompts"], 6)
        self.assertIsNotNone(out["paired_ci95_best_minus_block_last"])
        self.assertLess(out["paired_ci95_best_minus_block_last"][1], 0.0)

    def test_missing_spherical_raises(self):
        records = [r for r in self._records() if r["condition"] != "C4_recency"]
        with self.assertRaises(ValueError):
            gate.build_v2_metrics(gate._records_by_condition(records), n_bootstrap=50)

    def test_missing_block_last_raises(self):
        records = [r for r in self._records() if r["condition"] != "C1_block_last"]
        with self.assertRaises(ValueError):
            gate.build_v2_metrics(gate._records_by_condition(records), n_bootstrap=50)


class TestDryRunPipeline(unittest.TestCase):
    def test_structure_and_determinism(self):
        a = gate.run_dry_run(seed=0)
        b = gate.run_dry_run(seed=0)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual([c["id"] for c in a["conditions"]], list(gate.CONDITION_IDS))
        self.assertEqual(len(a["conditions"]), 9)
        self.assertIn(
            a["verdict"]["verdict"], ("GO", "PARTIAL_SIGNAL", "NO_GO", "CEILING_INVALID")
        )
        self.assertEqual(a["compute_units"], 0.0)
        self.assertFalse(a["torch_used"])
        self.assertTrue(a["verdict"]["anti_ceiling"])
        for row in a["conditions"]:
            self.assertEqual(row["n"], a["config"]["n_prompts"])
            for key in ("top1", "top5", "kl_median", "kl_p95", "delta_nll"):
                self.assertTrue(math.isfinite(row[key]), key)
        self.assertAlmostEqual(a["gate_metrics"]["mean_delta_nll"]["C0_full"], 0.0)

    def test_cli_writes_json_and_markdown_and_zero_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = gate.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads((out / "gate_v2.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry-run")
            markdown = (out / "gate_v2.md").read_text(encoding="utf-8")
            self.assertIn("Move 37 spherical hyper-token gate v2", markdown)
            self.assertIn(payload["verdict"]["verdict"], markdown)
            self.assertIn("VERDICT:", buf.getvalue())
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()

