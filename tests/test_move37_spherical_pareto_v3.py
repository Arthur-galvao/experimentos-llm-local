"""Move 37 spherical Pareto sweep v3: CPU-only unit tests (no torch).

Covers scripts/eval_move37_spherical_pareto_v3.py:
  - ratio parsing and fixed-size block partitioning (exact multiples, remainders,
    block count == ceil(L / m))
  - C_keep_top1 keeps the highest-salience real token verbatim (no averaging)
  - C4_salience direction matches the salience spherical mean and its norm is rho
  - gap_recovery_pct math and edge cases
  - paired, prompt-clustered CI -> AVERAGING_WINS / PRUNING_WINS / TIE
  - Pareto knee detection at the 50% / 75% thresholds
  - length-matched cross-shuffled blocks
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


pareto = _load("eval_move37_spherical_pareto_v3", Path("scripts") / "eval_move37_spherical_pareto_v3.py")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class TestParseRatios(unittest.TestCase):
    def test_sorted_and_deduplicated(self):
        self.assertEqual(pareto.parse_ratios("8,2,4,2"), [2, 4, 8])

    def test_whitespace_and_sequence(self):
        self.assertEqual(pareto.parse_ratios(" 16 , 4 "), [4, 16])
        self.assertEqual(pareto.parse_ratios([32, 2]), [2, 32])

    def test_default(self):
        self.assertEqual(pareto.parse_ratios(pareto.DEFAULT_RATIOS), [2, 4, 8, 16, 32])

    def test_invalid(self):
        for spec in ("", "  ", "0,4", "-2,4", "a,4"):
            with self.assertRaises((ValueError, TypeError)):
                pareto.parse_ratios(spec)
        with self.assertRaises(ValueError):
            pareto.parse_ratios([])


class TestFixedBlocks(unittest.TestCase):
    def test_exact_multiple(self):
        blocks = pareto.fixed_blocks(128, 8)
        self.assertEqual(blocks, [(i * 8, (i + 1) * 8) for i in range(16)])
        self.assertEqual(len(blocks), math.ceil(128 / 8))

    def test_remainder_block_is_last_and_short(self):
        blocks = pareto.fixed_blocks(130, 8)
        self.assertEqual(len(blocks), math.ceil(130 / 8))
        self.assertEqual(blocks[-1], (128, 130))
        self.assertEqual([b - a for a, b in blocks][:-1], [8] * 16)
        self.assertEqual(blocks[0][0], 0)
        self.assertEqual(blocks[-1][1], 130)
        self.assertEqual(sum(b - a for a, b in blocks), 130)
        for (_, b), (c, _) in itertools.pairwise(blocks):
            self.assertEqual(b, c)

    def test_m_larger_than_length(self):
        self.assertEqual(pareto.fixed_blocks(5, 8), [(0, 5)])

    def test_m_equals_one_is_every_token(self):
        self.assertEqual(pareto.fixed_blocks(4, 1), [(0, 1), (1, 2), (2, 3), (3, 4)])

    def test_compressed_length_is_ceil(self):
        for n in (1, 7, 8, 9, 31, 32, 33):
            for m in (2, 4, 8, 16, 32):
                self.assertEqual(len(pareto.fixed_blocks(n, m)), math.ceil(n / m))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            pareto.fixed_blocks(0, 4)
        with self.assertRaises(ValueError):
            pareto.fixed_blocks(10, 0)
        with self.assertRaises(ValueError):
            pareto.fixed_blocks(-3, 2)


class TestCompressors(unittest.TestCase):
    def setUp(self):
        self.filler = unit([1.0, 0.0, 0.0])
        self.outlier = unit([0.0, 1.0, 0.0])
        self.block = np.stack([self.filler] * 6 + [self.outlier], axis=0)

    def test_keep_top1_is_highest_salience_token_verbatim(self):
        weights = pareto.salience_weights(self.block)
        expected_idx = int(np.argmax(weights))
        out = pareto.block_top1_salience_vector(self.block)
        # exact original vector, not an average of any kind
        np.testing.assert_array_equal(out, self.block[expected_idx])
        self.assertEqual(pareto.block_top1_salience_index(self.block), expected_idx)
        self.assertEqual(expected_idx, 6)  # the divergent decision token

    def test_keep_top1_never_equals_salience_mean_for_skewed_block(self):
        top1 = pareto.block_top1_salience_vector(self.block)
        rho = 1.0
        averaged = pareto.block_salience_vector(self.block, rho)
        self.assertGreater(float(np.linalg.norm(top1 - averaged)), 1e-2)
        # top1 has the token's own norm (1.0 here), not the requested rho
        scaled = pareto.block_salience_vector(self.block, 2.5)
        self.assertAlmostEqual(float(np.linalg.norm(scaled)), 2.5, places=12)

    def test_salience_vector_norm_and_direction(self):
        rho = 3.0
        out = pareto.block_salience_vector(self.block, rho)
        self.assertAlmostEqual(float(np.linalg.norm(out)), rho, places=12)
        np.testing.assert_allclose(
            unit(out), pareto.salience_spherical_mean(self.block), atol=1e-12
        )

    def test_block_last_is_last_token_verbatim(self):
        np.testing.assert_array_equal(
            pareto.block_last_vector(self.block), self.block[-1]
        )

    def test_identical_block_keep_top1_is_that_vector(self):
        v = unit([1.0, 2.0, 3.0])
        out = pareto.block_top1_salience_vector(np.stack([v] * 4))
        np.testing.assert_allclose(out, v, atol=1e-12)


class TestLengthMatchedBlocks(unittest.TestCase):
    def test_exact_count_and_coverage(self):
        rng = np.random.default_rng(0)
        src = rng.normal(size=(37, 5))
        blocks = pareto.length_matched_blocks(src, 10)
        self.assertEqual(len(blocks), 10)
        self.assertEqual(sum(b.shape[0] for b in blocks), 37)
        np.testing.assert_array_equal(np.concatenate(blocks, axis=0), src)

    def test_tiles_when_source_shorter_than_k(self):
        src = np.arange(6, dtype=np.float64).reshape(3, 2)
        blocks = pareto.length_matched_blocks(src, 5)
        self.assertEqual(len(blocks), 5)
        self.assertTrue(all(b.shape[1] == 2 for b in blocks))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            pareto.length_matched_blocks(np.empty((0, 3)), 2)
        with self.assertRaises(ValueError):
            pareto.length_matched_blocks(np.ones((3, 2)), 0)


class TestGapRecovery(unittest.TestCase):
    def test_math(self):
        self.assertAlmostEqual(pareto.gap_recovery_pct(0.0, 0.5), 100.0)
        self.assertAlmostEqual(pareto.gap_recovery_pct(0.5, 0.5), 0.0)
        self.assertAlmostEqual(pareto.gap_recovery_pct(0.25, 0.5), 50.0)
        self.assertAlmostEqual(pareto.gap_recovery_pct(0.75, 0.5), -50.0)

    def test_non_positive_c6_is_nan(self):
        self.assertTrue(math.isnan(pareto.gap_recovery_pct(0.2, 0.0)))
        self.assertTrue(math.isnan(pareto.gap_recovery_pct(0.2, -1.0)))
        self.assertTrue(math.isnan(pareto.gap_recovery_pct(0.2, float("nan"))))


class TestAveragingVsPruning(unittest.TestCase):
    def _records(self, sal, prune, ratio=2):
        recs = []
        for i, (s, p) in enumerate(zip(sal, prune, strict=True)):
            for cid, value in (
                (pareto.SALIENCE_CONDITION, s),
                (pareto.PRUNE_CONDITION, p),
            ):
                recs.append(
                    {
                        "prompt_id": f"p{i}",
                        "ratio": ratio,
                        "condition": cid,
                        "cot_tokens": 64,
                        "compressed_cot_tokens": 32,
                        "kl": abs(value),
                        "top1": 0.0,
                        "top5": 0.0,
                        "delta_nll": value,
                    }
                )
        return recs

    def test_verdict_from_ci(self):
        self.assertEqual(pareto.averaging_vs_pruning_verdict((-0.5, -0.1)), pareto.AVERAGING_WINS)
        self.assertEqual(pareto.averaging_vs_pruning_verdict((0.1, 0.5)), pareto.PRUNING_WINS)
        self.assertEqual(pareto.averaging_vs_pruning_verdict((-0.1, 0.2)), pareto.TIE)
        self.assertEqual(pareto.averaging_vs_pruning_verdict(None), pareto.TIE)
        self.assertEqual(
            pareto.averaging_vs_pruning_verdict((float("nan"), 0.2)), pareto.TIE
        )

    def test_ci_detects_averaging_win(self):
        recs = self._records([0.1] * 10, [0.5] * 10)
        ci = pareto.paired_ci_salience_minus_prune(recs, 2, n_resamples=500, seed=0)
        self.assertIsNotNone(ci)
        self.assertLess(ci[1], 0.0)
        self.assertEqual(pareto.averaging_vs_pruning_verdict(ci), pareto.AVERAGING_WINS)

    def test_ci_detects_pruning_win(self):
        recs = self._records([0.6] * 10, [0.2] * 10)
        ci = pareto.paired_ci_salience_minus_prune(recs, 2, n_resamples=500, seed=0)
        self.assertGreater(ci[0], 0.0)
        self.assertEqual(pareto.averaging_vs_pruning_verdict(ci), pareto.PRUNING_WINS)

    def test_ci_includes_zero_for_identical(self):
        recs = self._records([0.3] * 10, [0.3] * 10)
        ci = pareto.paired_ci_salience_minus_prune(recs, 2, n_resamples=200, seed=0)
        self.assertEqual(ci, (0.0, 0.0))
        self.assertEqual(pareto.averaging_vs_pruning_verdict(ci), pareto.TIE)

    def test_wrong_ratio_returns_none(self):
        recs = self._records([0.1] * 3, [0.5] * 3, ratio=4)
        self.assertIsNone(pareto.paired_ci_salience_minus_prune(recs, 2, n_resamples=50))


class TestParetoKnee(unittest.TestCase):
    def test_highest_ratio_above_threshold(self):
        rec = {2: 95.0, 4: 80.0, 8: 60.0, 16: 49.0, 32: 10.0}
        self.assertEqual(pareto.pareto_knee(rec, 75.0), 4)
        self.assertEqual(pareto.pareto_knee(rec, 50.0), 8)

    def test_none_when_nothing_qualifies(self):
        self.assertIsNone(pareto.pareto_knee({2: 10.0, 4: 5.0}, 50.0))

    def test_ignores_non_finite(self):
        self.assertEqual(pareto.pareto_knee({2: 90.0, 4: float("nan")}, 50.0), 2)

    def test_empty(self):
        self.assertIsNone(pareto.pareto_knee({}, 50.0))


class TestParetoTableAndSummary(unittest.TestCase):
    def test_table_groups_by_ratio_and_condition(self):
        result = pareto.run_dry_run(n_prompts=4, ratios=[2, 4], seed=0, n_bootstrap=50)
        table = result["pareto_table"]
        keys = {(r["ratio"], r["condition"]) for r in table}
        self.assertIn((None, "C0_full"), keys)
        self.assertIn((None, "C8_drop_cot"), keys)
        for m in (2, 4):
            for cid in pareto.PER_RATIO_CONDITIONS:
                self.assertIn((m, cid), keys)
        for row in table:
            if row["condition"] != "C6_cross_shuffled" and row["gap_recovery_pct"] is not None:
                self.assertTrue(math.isfinite(row["gap_recovery_pct"]))
        c6 = [r for r in table if r["condition"] == "C6_cross_shuffled"]
        for row in c6:
            self.assertAlmostEqual(row["gap_recovery_pct"], 0.0)

    def test_summary_fields(self):
        result = pareto.run_dry_run(n_prompts=4, ratios=[2, 4], seed=0, n_bootstrap=50)
        summary = result["summary"]
        for key in (
            "anti_ceiling_c8_pass",
            "anti_ceiling_c6_pass",
            "pareto_knee_75pct",
            "pareto_knee_50pct",
            "averaging_vs_pruning_at_m2",
            "averaging_vs_pruning_at_m4",
            "overall_verdict",
        ):
            self.assertIn(key, summary)
        self.assertIsInstance(summary["overall_verdict"], str)
        self.assertTrue(summary["overall_verdict"])
        for key in ("averaging_vs_pruning_at_m2", "averaging_vs_pruning_at_m4"):
            self.assertIn(
                summary[key], (pareto.AVERAGING_WINS, pareto.PRUNING_WINS, pareto.TIE)
            )

    def test_missing_ratio_marks_na(self):
        result = pareto.run_dry_run(n_prompts=4, ratios=[8], seed=0, n_bootstrap=50)
        summary = result["summary"]
        self.assertEqual(summary["averaging_vs_pruning_at_m2"], pareto.NOT_APPLICABLE)
        self.assertEqual(summary["averaging_vs_pruning_at_m4"], pareto.NOT_APPLICABLE)


class TestDryRunPipeline(unittest.TestCase):
    def test_structure_and_determinism(self):
        a = pareto.run_dry_run(seed=0)
        b = pareto.run_dry_run(seed=0)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(a["mode"], "dry-run")
        self.assertEqual(a["compute_units"], 0.0)
        self.assertFalse(a["torch_used"])
        self.assertEqual(a["config"]["ratios"], [2, 4, 8, 16, 32])
        self.assertIn("overall_verdict", a["summary"])

    def test_cli_writes_json_and_markdown_and_zero_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pareto.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads((out / "pareto_v3.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry-run")
            self.assertIn("pareto_table", payload)
            self.assertIn("summary", payload)
            markdown = (out / "pareto_v3.md").read_text(encoding="utf-8")
            self.assertIn("Move 37 spherical Pareto sweep v3", markdown)
            self.assertIn("Pareto table", markdown)
            self.assertIn("Averaging vs pruning", markdown)
            self.assertIn("VERDICT:", buf.getvalue())
        self.assertNotIn("torch", sys.modules)

    def test_cli_ratio_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pareto.main(["--mode", "dry-run", "--ratios", "2,8", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads((out / "pareto_v3.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["config"]["ratios"], [2, 8])


if __name__ == "__main__":
    unittest.main()
