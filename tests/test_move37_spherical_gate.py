"""Move 37 spherical hyper-token gate: CPU-only unit tests (no torch).

Covers scripts/eval_move37_spherical_gate.py against
docs/f3/MOVE37_HYPER_TOKENS_SPEC.md section 4:
  - chordal / Karcher means stay on S^{d-1}, are permutation invariant and
    agree where they must (identical vectors, n_iters=0)
  - exact float64 KL: 0 on identical, >0 on shifted, finite on extreme logits
  - GO / NO-GO / INCONCLUSIVE logic at every pre-registered threshold
  - clustered bootstrap and Wilcoxon helpers
  - `--mode dry-run` CLI smoke test (0 CU, no torch import)

Stdlib unittest + NumPy only.
"""

import contextlib
import importlib.util
import io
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


gate = _load("eval_move37_spherical_gate", Path("scripts") / "eval_move37_spherical_gate.py")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def base_metrics(**over):
    m = {
        "top1": 0.94,
        "top5": 0.99,
        "kl_median": 0.02,
        "kl_p95": 0.10,
        "delta_nll_32": 0.01,
        "kl_spherical_median": 0.02,
        "kl_last_token_median": 0.08,
        "kl_shuffled_median": 0.10,
    }
    m.update(over)
    return m


class TestChordalMean(unittest.TestCase):
    def test_unit_norm_and_normalized_sum(self):
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(7, 13))
        got = gate.chordal_spherical_mean(vecs)
        self.assertAlmostEqual(float(np.linalg.norm(got)), 1.0, places=12)
        np.testing.assert_allclose(got, unit(vecs.mean(axis=0)), atol=1e-12)

    def test_permutation_invariant(self):
        rng = np.random.default_rng(1)
        vecs = rng.normal(size=(9, 5))
        a = gate.chordal_spherical_mean(vecs)
        b = gate.chordal_spherical_mean(vecs[rng.permutation(9)])
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_weighted_matches_replication(self):
        rng = np.random.default_rng(2)
        vecs = rng.normal(size=(2, 4))
        weighted = gate.chordal_spherical_mean(vecs, weights=[1, 3])
        replicated = gate.chordal_spherical_mean(np.vstack([vecs[0], vecs[1], vecs[1], vecs[1]]))
        np.testing.assert_allclose(weighted, replicated, atol=1e-12)

    def test_single_vector_is_normalized(self):
        v = np.array([3.0, 0.0, 4.0])
        np.testing.assert_allclose(gate.chordal_spherical_mean([v]), [0.6, 0.0, 0.8], atol=1e-12)

    def test_rejects_empty_and_zero(self):
        with self.assertRaises(ValueError):
            gate.chordal_spherical_mean([])
        with self.assertRaises(ValueError):
            gate.chordal_spherical_mean([[0.0, 0.0]])

    def test_rejects_bad_weights(self):
        with self.assertRaises(ValueError):
            gate.chordal_spherical_mean([[1.0, 0.0]], weights=[0.0])
        with self.assertRaises(ValueError):
            gate.chordal_spherical_mean([[1.0, 0.0], [0.0, 1.0]], weights=[1.0])


class TestKarcherMean(unittest.TestCase):
    def test_unit_norm(self):
        rng = np.random.default_rng(3)
        got = gate.karcher_spherical_mean(rng.normal(size=(6, 9)), n_iters=10)
        self.assertAlmostEqual(float(np.linalg.norm(got)), 1.0, places=12)

    def test_identical_vectors_fixed(self):
        v = unit([1.0, 2.0, 3.0])
        got = gate.karcher_spherical_mean([v, v, v], n_iters=10)
        np.testing.assert_allclose(got, v, atol=1e-9)

    def test_zero_iters_equals_chordal(self):
        rng = np.random.default_rng(4)
        vecs = rng.normal(size=(5, 7))
        vecs = np.stack([unit(v) for v in vecs])
        np.testing.assert_allclose(
            gate.karcher_spherical_mean(vecs, n_iters=0),
            gate.chordal_spherical_mean(vecs),
            atol=1e-12,
        )

    def test_converges(self):
        rng = np.random.default_rng(5)
        centre = unit(rng.normal(size=8))
        vecs = np.stack([unit(centre + 0.05 * rng.normal(size=8)) for _ in range(12)])
        one = gate.karcher_spherical_mean(vecs, n_iters=1)
        many = gate.karcher_spherical_mean(vecs, n_iters=100)
        self.assertLess(float(np.linalg.norm(one - many)), 1e-6)
        # Karcher and chordal agree to first order for a tight cluster.
        self.assertLess(float(np.linalg.norm(many - gate.chordal_spherical_mean(vecs))), 1e-3)

    def test_permutation_invariant(self):
        rng = np.random.default_rng(6)
        vecs = rng.normal(size=(8, 6))
        a = gate.karcher_spherical_mean(vecs, n_iters=10)
        b = gate.karcher_spherical_mean(vecs[rng.permutation(8)], n_iters=10)
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_antipodal_is_finite(self):
        got = gate.karcher_spherical_mean([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], n_iters=10)
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertAlmostEqual(float(np.linalg.norm(got)), 1.0, places=12)

    def test_rejects_negative_iters(self):
        with self.assertRaises(ValueError):
            gate.karcher_spherical_mean([[1.0, 0.0]], n_iters=-1)


class TestKLDivergence(unittest.TestCase):
    def test_identical_is_exactly_zero(self):
        logits = np.array([0.3, -1.2, 4.0, 2.5])
        self.assertEqual(gate.kl_divergence_from_logits(logits, logits), 0.0)

    def test_shifted_is_positive(self):
        p = np.zeros(5)
        q = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertGreater(gate.kl_divergence_from_logits(p, q), 0.0)

    def test_two_class_analytic(self):
        # p = [log 1, 0] -> (0.5, 0.5); q = [log 3, 0] -> (0.75, 0.25)
        p = np.array([0.0, 0.0])
        q = np.array([math.log(3.0), 0.0])
        expected = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
        self.assertAlmostEqual(gate.kl_divergence_from_logits(p, q), expected, places=12)

    def test_extreme_logits_finite(self):
        p = np.array([1e4, -1e4, 0.0])
        q = np.array([-1e4, 1e4, 0.0])
        val = gate.kl_divergence_from_logits(p, q)
        self.assertTrue(math.isfinite(val))
        self.assertGreater(val, 0.0)

    def test_mass_where_q_is_impossible_is_infinite(self):
        p = np.array([0.0, 0.0])
        q = np.array([-np.inf, 0.0])
        self.assertTrue(math.isinf(gate.kl_divergence_from_logits(p, q)))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            gate.kl_divergence_from_logits([0.0, 1.0], [0.0, 1.0, 2.0])

    def test_batched(self):
        p = np.array([[0.0, 1.0], [1.0, 0.0]])
        q = np.array([[1.0, 0.0], [1.0, 0.0]])
        out = gate.kl_divergence_from_logits(p, q)
        self.assertEqual(np.shape(out), (2,))
        self.assertAlmostEqual(float(out[1]), 0.0, places=12)


class TestGateVerdict(unittest.TestCase):
    def test_go(self):
        out = gate.evaluate_gate_verdict(base_metrics())
        self.assertEqual(out["verdict"], "GO")
        self.assertEqual(out["failed_go_checks"], [])

    def test_no_go_low_top1(self):
        out = gate.evaluate_gate_verdict(base_metrics(top1=0.79))
        self.assertEqual(out["verdict"], "NO-GO")

    def test_top1_exactly_080_is_not_no_go(self):
        out = gate.evaluate_gate_verdict(base_metrics(top1=0.80))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_no_go_high_median_kl(self):
        out = gate.evaluate_gate_verdict(base_metrics(kl_median=0.151))
        self.assertEqual(out["verdict"], "NO-GO")

    def test_no_go_when_c4_loses_to_last_token(self):
        out = gate.evaluate_gate_verdict(
            base_metrics(kl_spherical_median=0.09, kl_last_token_median=0.08)
        )
        self.assertEqual(out["verdict"], "NO-GO")

    def test_inconclusive_mid_top1(self):
        out = gate.evaluate_gate_verdict(base_metrics(top1=0.85))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_inconclusive_mid_median_kl(self):
        out = gate.evaluate_gate_verdict(base_metrics(kl_median=0.10))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_inconclusive_when_p95_fails(self):
        out = gate.evaluate_gate_verdict(base_metrics(kl_p95=0.26))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_inconclusive_when_top5_fails(self):
        out = gate.evaluate_gate_verdict(base_metrics(top5=0.97))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_inconclusive_when_delta_nll_fails(self):
        out = gate.evaluate_gate_verdict(base_metrics(delta_nll_32=0.051))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_inconclusive_when_effect_size_fails(self):
        out = gate.evaluate_gate_verdict(
            base_metrics(kl_spherical_median=0.06, kl_shuffled_median=0.10)
        )
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_effect_size_boundary_passes(self):
        out = gate.evaluate_gate_verdict(
            base_metrics(kl_spherical_median=0.05, kl_shuffled_median=0.10)
        )
        self.assertEqual(out["verdict"], "GO")

    def test_ci_excluding_zero_passes(self):
        out = gate.evaluate_gate_verdict(base_metrics(paired_diff_ci95=[-0.2, -0.01]))
        self.assertEqual(out["verdict"], "GO")

    def test_ci_including_zero_fails(self):
        out = gate.evaluate_gate_verdict(base_metrics(paired_diff_ci95=[-0.2, 0.01]))
        self.assertEqual(out["verdict"], "INCONCLUSIVE")

    def test_block_type_coverage(self):
        four = {name: 0.02 for name in gate.BLOCK_TYPES[:4]}
        four[gate.BLOCK_TYPES[4]] = 0.2
        self.assertEqual(
            gate.evaluate_gate_verdict(base_metrics(block_type_median_kl=four))["verdict"], "GO"
        )
        three = {name: 0.2 for name in gate.BLOCK_TYPES}
        for name in gate.BLOCK_TYPES[:3]:
            three[name] = 0.02
        self.assertEqual(
            gate.evaluate_gate_verdict(base_metrics(block_type_median_kl=three))["verdict"],
            "INCONCLUSIVE",
        )

    def test_missing_key_raises(self):
        m = base_metrics()
        del m["kl_p95"]
        with self.assertRaises(ValueError):
            gate.evaluate_gate_verdict(m)

    def test_non_finite_raises(self):
        with self.assertRaises(ValueError):
            gate.evaluate_gate_verdict(base_metrics(top1=float("nan")))


class TestStatisticsHelpers(unittest.TestCase):
    def test_summarize_empty_is_nan(self):
        out = gate.summarize_condition([])
        self.assertEqual(out["n"], 0)
        self.assertTrue(math.isnan(out["kl_median"]))

    def test_summarize_condition(self):
        recs = [
            {"kl": 0.0, "top1": 1.0, "top5": 1.0, "delta_nll": 0.0},
            {"kl": 0.2, "top1": 0.0, "top5": 1.0, "delta_nll": 0.4},
        ]
        out = gate.summarize_condition(recs)
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["kl_median"], 0.1)
        self.assertAlmostEqual(out["top1"], 0.5)
        self.assertAlmostEqual(out["delta_nll_32"], 0.2)

    def test_bootstrap_clustered_ci_degenerate(self):
        lo, hi = gate.bootstrap_clustered_ci(
            {"a": [1.0, 1.0], "b": [1.0, 1.0]}, n_resamples=200, seed=0
        )
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)

    def test_bootstrap_clustered_ci_brackets_data(self):
        lo, hi = gate.bootstrap_clustered_ci(
            {"a": [0.0, 0.1], "b": [5.0, 5.1], "c": [9.0, 9.1]},
            n_resamples=500,
            seed=1,
        )
        self.assertLessEqual(lo, hi)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 9.1)
        self.assertGreater(hi - lo, 0.0)

    def test_wilcoxon_all_positive(self):
        out = gate.wilcoxon_signed_rank([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertLess(out["p_value"], 0.05)

    def test_wilcoxon_all_zero(self):
        out = gate.wilcoxon_signed_rank([0.0, 0.0])
        self.assertEqual(out["p_value"], 1.0)
        self.assertEqual(out["n"], 0)

    def test_query_weights_simplex(self):
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(6, 4))
        w = gate._query_weights(unit(rng.normal(size=4)), vecs)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.all(w >= 0))

    def test_span_selection_whole_block(self):
        text = "spec: one two three four five six seven\ninv: a b c d e\n"
        # One token per whitespace-separated word, offsets tracked by hand.
        offsets = []
        for match in __import__("re").finditer(r"\S+", text):
            offsets.append((match.start(), match.end()))
        spans = gate.select_block_spans(text, offsets, len(offsets), spans_per_prompt=5)
        self.assertTrue(spans)
        for span in spans:
            self.assertIn(span["m"], (4, 8, 16))
            self.assertEqual(span["end"] - span["start"], span["m"])
            self.assertLess(span["end"], len(offsets))

    def test_topk_agreement(self):
        logits = np.array([0.0, 3.0, 1.0, 2.0, -1.0, 0.5])
        self.assertEqual(gate._topk_agreement(logits, logits), (1.0, 1.0))
        shifted = np.array([9.0, -3.0, 5.0, 4.0, 3.0, 2.0])
        self.assertEqual(gate._topk_agreement(logits, shifted), (0.0, 0.0))

    def test_nll_delta_zero_on_identical(self):
        rng = np.random.default_rng(8)
        logits = rng.normal(size=(4, 6))
        self.assertAlmostEqual(gate._nll_delta(logits, logits, [0, 1, 2, 3]), 0.0, places=12)

    def test_nll_delta_positive_when_condition_is_worse(self):
        ref = np.zeros((3, 5))
        cond = np.zeros((3, 5))
        targets = [0, 1, 2]
        cond[np.arange(3), targets] = -2.0  # lower logit on the true token
        self.assertGreater(gate._nll_delta(ref, cond, targets), 0.0)


class TestDryRunPipeline(unittest.TestCase):
    def test_structure_and_determinism(self):
        a = gate.run_dry_run(seed=0)
        b = gate.run_dry_run(seed=0)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual([c["id"] for c in a["conditions"]], [c[0] for c in gate.CONDITIONS])
        self.assertEqual(len(a["conditions"]), 7)
        self.assertIn(a["verdict"]["verdict"], ("GO", "NO-GO", "INCONCLUSIVE"))
        self.assertEqual(a["compute_units"], 0.0)
        self.assertFalse(a["torch_used"])
        for row in a["conditions"]:
            self.assertEqual(row["n"], a["config"]["n_prompts"] * a["config"]["spans_per_prompt"])
            for key in ("top1", "top5", "kl_median", "kl_p95", "delta_nll_32"):
                self.assertTrue(math.isfinite(row[key]))

    def test_cli_writes_json_and_zero_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gate.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = gate.main(["--mode", "dry-run", "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry-run")
            self.assertIn("VERDICT:", buf.getvalue())
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
