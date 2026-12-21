"""Move 37 adaptive v4: CPU-only unit tests (no torch).

Covers scripts/eval_move37_adaptive_v4.py:
  - surprise / angle / hybrid importance scores (zero-std safe)
  - exact-budget hard dropping (B slots, verbatim tokens, original order)
  - binary-search adaptive merging (never above B, maximal K, anchors verbatim,
    merged spans are directional-salience spherical vectors at rho)
  - fixed v3 blocks, slot compression in both spaces
  - low-surprise filler span detection (length, boundary, tail, cap)
  - recovery fractions and all three pre-registered GO/NO-GO verdicts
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


v4 = _load("eval_move37_adaptive_v4", Path("scripts") / "eval_move37_adaptive_v4.py")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _rec(store, **kw):
    base = {
        "prompt_id": "p0",
        "ratio": 0,
        "depth": None,
        "signal": None,
        "condition": "x",
        "cot_tokens": 64,
        "compressed_cot_tokens": 32,
        "kl": 0.0,
        "top1": 0.0,
        "delta_nll": 0.0,
    }
    base.update(kw)
    store.append(base)
    return base


class TestParsing(unittest.TestCase):
    def test_ratios_sorted_deduplicated(self):
        self.assertEqual(v4.parse_ratios("8,2,4,2"), [2, 4, 8])
        self.assertEqual(v4.parse_ratios([16, 4]), [4, 16])

    def test_ratios_invalid(self):
        for spec in ("", " ", "0,4", "-2", "a,4"):
            with self.assertRaises((ValueError, TypeError)):
                v4.parse_ratios(spec)

    def test_tests_subset(self):
        self.assertEqual(v4.parse_tests("3,1"), [1, 3])
        with self.assertRaises(ValueError):
            v4.parse_tests("1,4")

    def test_budget_is_ceil(self):
        self.assertEqual(v4.budget_for_ratio(100, 4), 25)
        self.assertEqual(v4.budget_for_ratio(101, 4), 26)
        self.assertEqual(v4.budget_for_ratio(1, 16), 1)
        with self.assertRaises(ValueError):
            v4.budget_for_ratio(0, 4)
        with self.assertRaises(ValueError):
            v4.budget_for_ratio(10, 0)


class TestSurprise(unittest.TestCase):
    def test_values_are_negative_log_prob(self):
        lp = np.log(np.array([[0.5, 0.25], [0.1, 0.9]]))
        out = v4.surprise_scores(lp, [0, 1])
        np.testing.assert_allclose(out, [-math.log(0.5), -math.log(0.9)], atol=1e-12)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            v4.surprise_scores(np.zeros((3, 4)), [0, 1])

    def test_invalid_targets(self):
        with self.assertRaises(ValueError):
            v4.surprise_scores(np.zeros((2, 4)), [])
        with self.assertRaises(ValueError):
            v4.surprise_scores(np.zeros((2, 4)), [0, 7])

    def test_non_finite_log_prob(self):
        lp = np.zeros((2, 3))
        lp[1, 1] = -np.inf
        with self.assertRaises(ValueError):
            v4.surprise_scores(lp, [0, 1])


class TestAngle(unittest.TestCase):
    def test_first_token_is_max(self):
        hidden = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
        out = v4.angle_scores(hidden)
        self.assertEqual(out[0], float(out[1:].max()))
        self.assertAlmostEqual(out[1], 0.0)
        self.assertAlmostEqual(out[2], 2.0)
        self.assertAlmostEqual(out[3], 2.0)

    def test_range_and_single_token(self):
        rng = np.random.default_rng(0)
        out = v4.angle_scores(rng.normal(size=(12, 5)))
        self.assertTrue(np.all(out >= -1e-12))
        self.assertTrue(np.all(out <= 2.0 + 1e-12))
        np.testing.assert_array_equal(v4.angle_scores([[1.0, 2.0]]), [1.0])

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            v4.angle_scores([[1.0, 0.0], [0.0, 0.0]])


class TestZScoreHybrid(unittest.TestCase):
    def test_zscore_standardises(self):
        out = v4.zscore([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(out.mean()), 0.0)
        self.assertAlmostEqual(float(out.std()), 1.0)

    def test_zscore_constant_is_zero(self):
        np.testing.assert_array_equal(v4.zscore([5.0, 5.0, 5.0]), np.zeros(3))

    def test_hybrid_cancels_opposite_ranks(self):
        out = v4.hybrid_scores([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
        np.testing.assert_allclose(out, np.zeros(3), atol=1e-12)

    def test_hybrid_length_mismatch(self):
        with self.assertRaises(ValueError):
            v4.hybrid_scores([1.0, 2.0], [1.0])


class TestRankedTop(unittest.TestCase):
    def test_order_and_stable_ties(self):
        out = v4.ranked_top([0.5, 1.0, 0.5, 2.0], 3)
        self.assertEqual([int(i) for i in out], [3, 1, 0])

    def test_budget_clamped_and_invalid(self):
        self.assertEqual(len(v4.ranked_top([1.0, 2.0], 10)), 2)
        with self.assertRaises(ValueError):
            v4.ranked_top([1.0], 0)
        with self.assertRaises(ValueError):
            v4.ranked_top([], 1)


class TestHardDrop(unittest.TestCase):
    def test_exact_budget_and_order(self):
        slots = v4.hard_drop_slots(np.arange(10, dtype=float), 4)
        self.assertEqual(len(slots), 4)
        starts = [a for _, a, _ in slots]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(starts, [6, 7, 8, 9])
        self.assertTrue(all(kind == "anchor" for kind, _, _ in slots))

    def test_budget_above_length_keeps_everything(self):
        slots = v4.hard_drop_slots([0.1, 0.2, 0.3], 99)
        self.assertEqual(len(slots), 3)

    def test_kept_tokens_are_verbatim(self):
        rng = np.random.default_rng(1)
        hidden, embed = rng.normal(size=(12, 4)), rng.normal(size=(12, 4))
        slots = v4.hard_drop_slots(rng.normal(size=12), 5)
        h, e = v4.compress_slots(slots, hidden, embed)
        for row, (_, a, _) in enumerate(slots):
            np.testing.assert_array_equal(h[row], hidden[a])
            np.testing.assert_array_equal(e[row], embed[a])


class TestAdaptiveMerge(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.n = 50
        self.scores = self.rng.normal(size=self.n)

    def test_never_exceeds_budget(self):
        for budget in (1, 2, 5, 13, 25, 49):
            slots = v4.adaptive_merge_slots(self.scores, budget)
            self.assertLessEqual(len(slots), budget)

    def test_k_is_maximal(self):
        budget = 13
        slots = v4.adaptive_merge_slots(self.scores, budget)
        k = sum(1 for kind, _, _ in slots if kind == "anchor")
        order = v4.ranked_top(self.scores, budget)
        bigger = sorted(int(i) for i in order[: k + 1])
        if k < budget:
            self.assertGreater(len(v4.slots_for_anchors(self.n, bigger)), budget)

    def test_merges_exist_and_cover_everything(self):
        slots = v4.adaptive_merge_slots(self.scores, 10)
        self.assertTrue(any(kind == "merge" for kind, _, _ in slots))
        self.assertEqual(slots[0][1], 0)
        self.assertEqual(slots[-1][2], self.n)
        for (_, _, b), (_, c, _) in itertools.pairwise(slots):
            self.assertEqual(b, c)

    def test_anchors_verbatim_and_merges_on_sphere(self):
        rng = np.random.default_rng(3)
        hidden, embed = rng.normal(size=(self.n, 6)), rng.normal(size=(self.n, 6))
        slots = v4.adaptive_merge_slots(self.scores, 12)
        h, e = v4.compress_slots(slots, hidden, embed)
        for row, (kind, a, b) in enumerate(slots):
            if kind == "anchor":
                np.testing.assert_array_equal(h[row], hidden[a])
                np.testing.assert_array_equal(e[row], embed[a])
            else:
                rho = v4.block_rho(embed[a:b])
                self.assertAlmostEqual(float(np.linalg.norm(h[row])), rho, places=10)
                self.assertAlmostEqual(float(np.linalg.norm(e[row])), rho, places=10)
                np.testing.assert_allclose(
                    unit(h[row]), v4.salience_spherical_mean(hidden[a:b]), atol=1e-12
                )

    def test_budget_at_least_length_is_identity(self):
        slots = v4.adaptive_merge_slots(self.scores, self.n + 5)
        self.assertEqual(len(slots), self.n)
        self.assertTrue(all(kind == "anchor" for kind, _, _ in slots))

    def test_budget_one_is_one_merged_span(self):
        slots = v4.adaptive_merge_slots(self.scores, 1)
        self.assertEqual(slots, [("merge", 0, self.n)])

    def test_slot_count_monotone_in_k(self):
        order = v4.ranked_top(self.scores, self.n)
        counts = [
            len(v4.slots_for_anchors(self.n, sorted(int(i) for i in order[:k])))
            for k in range(self.n + 1)
        ]
        self.assertTrue(all(b >= a for a, b in itertools.pairwise(counts)))


class TestFixedSlots(unittest.TestCase):
    def test_count_is_ceil_and_covers(self):
        slots = v4.fixed_slots(130, 8)
        self.assertEqual(len(slots), math.ceil(130 / 8))
        self.assertEqual(slots[-1], ("merge", 128, 130))
        self.assertEqual(sum(b - a for _, a, b in slots), 130)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            v4.fixed_slots(0, 4)
        with self.assertRaises(ValueError):
            v4.fixed_slots(10, 0)


class TestCompressSlotsValidation(unittest.TestCase):
    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            v4.compress_slots([("anchor", 0, 1)], [[1.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]])

    def test_bad_slot(self):
        with self.assertRaises(ValueError):
            v4.compress_slots([("merge", 2, 1)], [[1.0], [1.0]], [[1.0], [1.0]])
        with self.assertRaises(ValueError):
            v4.compress_slots([("weird", 0, 1)], [[1.0]], [[1.0]])


class TestDetectFiller(unittest.TestCase):
    def _surprise(self, n=40, runs=(), value_after=3.0):
        arr = np.full(n, 3.0)
        for a, b in runs:
            arr[a:b] = 0.2
        for a, b in runs:
            if b < n:
                arr[b] = value_after
        return arr

    def test_detects_planted_span(self):
        spans = v4.detect_filler_spans(self._surprise(runs=[(10, 15)]))
        self.assertEqual(spans, [(10, 15)])

    def test_min_length(self):
        self.assertEqual(v4.detect_filler_spans(self._surprise(runs=[(10, 13)])), [])

    def test_needs_tail(self):
        spans = v4.detect_filler_spans(self._surprise(runs=[(20, 25)]), tail=16)
        self.assertEqual(spans, [])

    def test_needs_high_boundary(self):
        arr = np.array([1.0] * 18 + [5.0] * 22)
        arr[10:15] = 0.2
        arr[15] = 3.0  # >= low percentile but < high percentile
        self.assertEqual(v4.detect_filler_spans(arr), [])
        arr[15] = 5.0
        self.assertEqual(v4.detect_filler_spans(arr), [(10, 15)])

    def test_caps_and_prefers_longest(self):
        arr = self._surprise(runs=[(5, 10), (15, 21)])
        self.assertEqual(v4.detect_filler_spans(arr, max_spans=1), [(15, 21)])
        self.assertEqual(v4.detect_filler_spans(arr, max_spans=2), [(5, 10), (15, 21)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            v4.detect_filler_spans([])
        with self.assertRaises(ValueError):
            v4.detect_filler_spans([1.0, float("nan")])
        with self.assertRaises(ValueError):
            v4.detect_filler_spans([1.0, 2.0], min_len=0)


class TestRecovery(unittest.TestCase):
    def test_math(self):
        self.assertAlmostEqual(v4.recovery_fraction(1.0, 1.1, 1.04), 0.6)
        self.assertAlmostEqual(v4.recovery_fraction(1.0, 1.1, 1.12), -0.2)

    def test_nan_without_loss(self):
        self.assertTrue(math.isnan(v4.recovery_fraction(1.0, 1.0, 0.9)))
        self.assertTrue(math.isnan(v4.recovery_fraction(1.0, 0.9, 0.8)))


class TestGapAndBootstrap(unittest.TestCase):
    def test_gap_math(self):
        self.assertAlmostEqual(v4.gap_recovery_pct(0.25, 0.5), 50.0)
        self.assertAlmostEqual(v4.gap_recovery_pct(0.0, 0.5), 100.0)
        self.assertTrue(math.isnan(v4.gap_recovery_pct(0.2, 0.0)))
        self.assertTrue(math.isnan(v4.gap_recovery_pct(0.2, -1.0)))

    def test_bootstrap_deterministic_and_ordered(self):
        clusters = {"a": [0.1, 0.2], "b": [0.5], "c": [0.3, 0.4]}
        first = v4.bootstrap_clustered_ci(clusters, n_resamples=200, seed=0)
        second = v4.bootstrap_clustered_ci(clusters, n_resamples=200, seed=0)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        with self.assertRaises(ValueError):
            v4.bootstrap_clustered_ci({}, n_resamples=10)


class TestVerdicts(unittest.TestCase):
    def _t1_row(self, cond, sig, gap):
        return {"ratio": 4, "condition": cond, "signal": sig, "gap_recovery_pct": gap}

    def test_t1_go(self):
        table = [self._t1_row(v4.A_MERGE, "hybrid", 90.0)]
        cis = {f"{v4.A_MERGE}|hybrid": (-0.5, -0.1)}
        self.assertEqual(v4.verdict_t1(table, cis)["verdict"], v4.GO)

    def test_t1_no_go_low_gap(self):
        table = [self._t1_row(v4.B_DROP, "angle", 80.0)]
        cis = {f"{v4.B_DROP}|angle": (-0.5, -0.1)}
        self.assertEqual(v4.verdict_t1(table, cis)["verdict"], v4.NO_GO)

    def test_t1_no_go_ci_straddles_zero(self):
        table = [self._t1_row(v4.A_MERGE, "surprise", 95.0)]
        cis = {f"{v4.A_MERGE}|surprise": (-0.1, 0.2)}
        self.assertEqual(v4.verdict_t1(table, cis)["verdict"], v4.NO_GO)

    def test_t1_picks_best_adaptive(self):
        table = [
            self._t1_row(v4.A_MERGE, "hybrid", 70.0),
            self._t1_row(v4.B_DROP, "hybrid", 92.0),
        ]
        cis = {
            f"{v4.A_MERGE}|hybrid": (-0.9, -0.8),
            f"{v4.B_DROP}|hybrid": (-0.5, -0.1),
        }
        out = v4.verdict_t1(table, cis)
        self.assertEqual(out["best_adaptive"], f"{v4.B_DROP}|hybrid")
        self.assertEqual(out["verdict"], v4.GO)

    def _t2_table(self, fixed_gaps):
        return [
            {
                "depth": depth,
                "ratio": 4,
                "condition": v4.C_FIXED,
                "gap_recovery_pct": gap,
            }
            for depth, gap in fixed_gaps.items()
        ]

    def test_t2_go(self):
        table = self._t2_table({1: 50.0, 2: 60.0, 4: 70.0})
        self.assertEqual(v4.verdict_t2(table)["verdict"], v4.GO)

    def test_t2_no_go_small_jump(self):
        table = self._t2_table({1: 50.0, 2: 60.0, 4: 63.0})
        self.assertEqual(v4.verdict_t2(table)["verdict"], v4.NO_GO)

    def test_t2_no_go_non_monotone(self):
        table = self._t2_table({1: 50.0, 2: 70.0, 4: 60.0})
        self.assertEqual(v4.verdict_t2(table)["verdict"], v4.NO_GO)

    def test_t3_go(self):
        out = v4.verdict_t3(6, {4: 0.6}, {4: (-0.5, -0.1)})
        self.assertEqual(out["verdict"], v4.GO)

    def test_t3_no_go_few_spans(self):
        out = v4.verdict_t3(4, {4: 0.9}, {4: (-0.5, -0.1)})
        self.assertEqual(out["verdict"], v4.NO_GO)

    def test_t3_no_go_low_recovery(self):
        out = v4.verdict_t3(9, {4: 0.3}, {4: (-0.5, -0.1)})
        self.assertEqual(out["verdict"], v4.NO_GO)

    def test_t3_no_go_ci(self):
        out = v4.verdict_t3(9, {4: 0.7}, {4: (-0.05, 0.1)})
        self.assertEqual(out["verdict"], v4.NO_GO)


class TestTables(unittest.TestCase):
    def test_test1_table_has_fixed_rows_per_signal(self):
        result = v4.run_dry_run(n_prompts=4, ratios=[2, 4], seed=0, n_bootstrap=50, tests=[1])
        table = result["test1"]["table"]
        for sig in v4.SIGNALS:
            row = next(r for r in table if r["ratio"] == 4 and r["signal"] == sig and r["condition"] == v4.C_FIXED)
            self.assertGreater(row["n"], 0)
        c6 = [r for r in table if r["condition"] == v4.C6_CROSS]
        self.assertTrue(c6)
        for row in c6:
            self.assertEqual(row["gap_recovery_pct"], 0.0)

    def test_test3_records_annotated(self):
        raw = [
            {
                "prompt_id": "p0",
                "span_start": 2,
                "span_end": 6,
                "span_len": 4,
                "nll_full_L2": 1.0,
                "nll_drop_L2": 1.1,
                "nll_drop_L4": 1.04,
                "nll_drop_L6": 1.02,
            }
        ]
        spans, summary = v4.build_test3_span_records(raw, [2, 4, 6], n_resamples=50, seed=0)
        self.assertAlmostEqual(spans[0]["loss_from_drop"], 0.1)
        self.assertAlmostEqual(spans[0]["recovery_L4"], 0.6)
        self.assertAlmostEqual(spans[0]["recovery_L6"], 0.8)
        self.assertEqual(summary["n_hidden_compute_spans"], 1)
        self.assertIn(4, summary["mean_recovery_by_loop"])


class TestDryRun(unittest.TestCase):
    def test_structure(self):
        out = v4.run_dry_run(n_prompts=6, seed=0, n_bootstrap=50)
        self.assertEqual(out["mode"], "dry-run")
        self.assertTrue(out["synthetic"])
        self.assertFalse(out["torch_used"])
        self.assertEqual(out["compute_units"], 0.0)
        for key in ("test1", "test2", "test3"):
            self.assertIn(key, out)
        for key in ("T1", "T2", "T3"):
            self.assertIn(out["summary"][key], (v4.GO, v4.NO_GO))

    def test_deterministic(self):
        a = v4.run_dry_run(n_prompts=6, seed=3, n_bootstrap=50)
        b = v4.run_dry_run(n_prompts=6, seed=3, n_bootstrap=50)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_subset_of_tests(self):
        out = v4.run_dry_run(n_prompts=6, seed=0, n_bootstrap=50, tests=[2])
        self.assertIn("test2", out)
        self.assertNotIn("test1", out)
        self.assertNotIn("test3", out)
        self.assertEqual(set(out["summary"]), {"T2"})

    def test_adaptive_budget_respected_in_output(self):
        out = v4.run_dry_run(n_prompts=6, seed=0, n_bootstrap=50, tests=[1])
        for row in out["test1"]["table"]:
            if row["condition"] == v4.A_MERGE and row["n"]:
                budget = math.ceil(row["mean_cot_tokens"] / row["ratio"])
                self.assertLessEqual(row["mean_compressed_cot_tokens"], budget + 1e-9)

    def test_cli_writes_json_and_markdown_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = v4.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads((out / "adaptive_v4.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry-run")
            for key in ("test1", "test2", "test3", "summary"):
                self.assertIn(key, payload)
            markdown = (out / "adaptive_v4.md").read_text(encoding="utf-8")
            for token in ("T1", "T2", "T3", "verdict"):
                self.assertIn(token, markdown)
            self.assertIn("VERDICT:", buf.getvalue())
        self.assertNotIn("torch", sys.modules)

    def test_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = v4.main(
                    [
                        "--mode",
                        "dry-run",
                        "--ratios",
                        "2,8",
                        "--tests",
                        "1",
                        "--seed",
                        "5",
                        "--output-dir",
                        str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads((out / "adaptive_v4.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["config"]["ratios"], [2, 8])
            self.assertEqual(payload["config"]["tests"], [1])
            self.assertEqual(payload["config"]["seed"], 5)
            self.assertNotIn("test2", payload)


if __name__ == "__main__":
    unittest.main()
