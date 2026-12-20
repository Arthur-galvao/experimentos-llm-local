"""F2 v2 post-output stopping decider (scripts/f2_train_post_output_decider.py).

Stdlib only, CPU, no torch: AUROC (incl. ties), ECE, Brier/log-loss, the
threshold sweep / Pareto frontier invariants, effective-layer math (L1=72,
L2=112), feature-file validation and the ``--mode dry-run-sweep`` CLI
end-to-end. The torch modes (collect/train/eval) are not exercised here.
"""

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "f2_train_post_output_decider.py"

_spec = importlib.util.spec_from_file_location("f2_train_post_output_decider", SCRIPT)
dec = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dec
_spec.loader.exec_module(dec)


# ---------------------------------------------------------------------------
# AUROC
# ---------------------------------------------------------------------------
class TestAuroc(unittest.TestCase):
    def test_perfect_and_reversed(self):
        labels = [0, 0, 1, 1]
        self.assertEqual(dec.auroc([0.1, 0.2, 0.8, 0.9], labels), 1.0)
        self.assertEqual(dec.auroc([0.9, 0.8, 0.2, 0.1], labels), 0.0)

    def test_known_value_without_ties(self):
        # positives at ranks 2 and 4 -> U = (2+4) - 2*3/2 = 3 -> AUC = 3/4
        self.assertAlmostEqual(dec.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75)

    def test_ties_get_average_rank(self):
        self.assertEqual(dec.auroc([0.5, 0.5], [0, 1]), 0.5)
        self.assertEqual(dec.auroc([0.2, 0.2, 0.2, 0.2], [0, 1, 0, 1]), 0.5)

    def test_single_class_is_undefined(self):
        self.assertIsNone(dec.auroc([0.1, 0.2], [1, 1]))
        self.assertIsNone(dec.auroc([0.1, 0.2], [0, 0]))
        self.assertIsNone(dec.auroc([], []))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            dec.auroc([0.1, 0.2], [1])

    def test_non_binary_label_raises(self):
        with self.assertRaises(ValueError):
            dec.auroc([0.1, 0.2], [0, 2])


# ---------------------------------------------------------------------------
# Calibration / proper scores
# ---------------------------------------------------------------------------
class TestCalibration(unittest.TestCase):
    def test_ece_zero_when_calibrated(self):
        # one bin: p=0 and label=0, another: p=1 and label=1
        self.assertAlmostEqual(dec.ece([0.0, 1.0], [0, 1], n_bins=2), 0.0)

    def test_ece_overconfident(self):
        # all in the last bin: confidence 0.9, accuracy 0
        self.assertAlmostEqual(dec.ece([0.9] * 10, [0] * 10, n_bins=10), 0.9)

    def test_ece_weighted_by_bin_size(self):
        probs = [0.05, 0.95, 0.95]
        labels = [0, 0, 0]
        expected = (1 / 3) * 0.05 + (2 / 3) * 0.95
        self.assertAlmostEqual(dec.ece(probs, labels, n_bins=10), expected)

    def test_ece_empty_is_zero(self):
        self.assertEqual(dec.ece([], []), 0.0)

    def test_ece_rejects_out_of_range_probability(self):
        with self.assertRaises(ValueError):
            dec.ece([1.2], [1])

    def test_brier_and_log_loss(self):
        self.assertAlmostEqual(dec.brier_score([0.8, 0.2], [1, 0]), 0.04)
        # perfect confident predictions -> ~0 loss
        self.assertLess(dec.log_loss([1.0, 0.0], [1, 0]), 1e-9)
        self.assertAlmostEqual(dec.log_loss([0.5, 0.5], [1, 0]), math.log(2.0))

    def test_confidence_features(self):
        feats = dec.confidence_features([0.5, 0.3, 0.2])
        self.assertAlmostEqual(feats["top1_prob"], 0.5)
        self.assertAlmostEqual(feats["margin"], 0.2)
        expected_entropy = -(0.5 * math.log(0.5) + 0.3 * math.log(0.3) + 0.2 * math.log(0.2))
        self.assertAlmostEqual(feats["entropy"], expected_entropy)


# ---------------------------------------------------------------------------
# Effective-layer math (L1 = 72, L2 = 112)
# ---------------------------------------------------------------------------
class TestLayerMath(unittest.TestCase):
    def test_dory_sublayer_counts(self):
        self.assertEqual(dec.fixed_sublayers(1), 72)
        self.assertEqual(dec.fixed_sublayers(2), 112)
        self.assertEqual(dec.fixed_sublayers(4), 192)

    def test_expected_layers_endpoints_and_midpoint(self):
        self.assertEqual(dec.expected_effective_layers(0.0), 112.0)  # never exit -> L2
        self.assertEqual(dec.expected_effective_layers(1.0), 72.0)   # always exit -> L1
        self.assertAlmostEqual(dec.expected_effective_layers(0.5), 92.0)

    def test_savings_vs_l2(self):
        self.assertAlmostEqual(dec.compute_savings_vs_l2(1.0), (112 - 72) / 112)
        self.assertAlmostEqual(dec.compute_savings_vs_l2(0.5), (112 - 92) / 112)
        self.assertEqual(dec.compute_savings_vs_l2(0.0), 0.0)

    def test_probe_wasted_sensitivity_model(self):
        # the L1 output block is charged again on escalation: 72 + 56
        self.assertEqual(dec.expected_effective_layers(0.0, cost_model="probe_wasted"), 128.0)
        self.assertEqual(dec.expected_effective_layers(1.0, cost_model="probe_wasted"), 72.0)

    def test_exit_rate_bounds(self):
        with self.assertRaises(ValueError):
            dec.expected_effective_layers(-0.1)
        with self.assertRaises(ValueError):
            dec.expected_effective_layers(1.1)


# ---------------------------------------------------------------------------
# Threshold sweep / Pareto
# ---------------------------------------------------------------------------
SCORES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
LABELS = [1, 1, 0, 1, 0, 0]


class TestThresholdSweep(unittest.TestCase):
    def setUp(self):
        self.rows = dec.threshold_sweep(SCORES, LABELS, thresholds=[0.0, 0.5, 0.7, 0.95])
        self.by_t = {r["threshold"]: r for r in self.rows}

    def test_rows_sorted_descending(self):
        self.assertEqual([r["threshold"] for r in self.rows], [0.95, 0.7, 0.5, 0.0])

    def test_all_exit_endpoint(self):
        r = self.by_t[0.0]
        self.assertEqual(r["exit_rate"], 1.0)
        self.assertEqual(r["effective_layers_per_token"], 72.0)
        self.assertAlmostEqual(r["exit_precision"], 0.5)
        self.assertAlmostEqual(r["answer_agreement_vs_l2"], 0.5)

    def test_no_exit_endpoint(self):
        r = self.by_t[0.95]
        self.assertEqual(r["exit_rate"], 0.0)
        self.assertEqual(r["effective_layers_per_token"], 112.0)
        self.assertIsNone(r["exit_precision"])
        self.assertEqual(r["answer_agreement_vs_l2"], 1.0)
        self.assertEqual(r["accuracy_drop_vs_l2"], 0.0)
        self.assertEqual(r["compute_savings_vs_l2"], 0.0)

    def test_partial_threshold(self):
        r = self.by_t[0.7]  # exits 0.9, 0.8, 0.7 -> labels 1, 1, 0
        self.assertAlmostEqual(r["exit_rate"], 0.5)
        self.assertAlmostEqual(r["exit_precision"], 2 / 3)
        self.assertAlmostEqual(r["answer_agreement_vs_l2"], 0.5 + 0.5 * (2 / 3))
        self.assertAlmostEqual(r["effective_layers_per_token"], 92.0)

    def test_exit_rate_monotone_in_threshold(self):
        rates = [r["exit_rate"] for r in self.rows]  # descending thresholds
        self.assertEqual(rates, sorted(rates))

    def test_agree_recall(self):
        self.assertAlmostEqual(self.by_t[0.0]["agree_recall"], 1.0)
        self.assertAlmostEqual(self.by_t[0.7]["agree_recall"], 2 / 3)
        self.assertEqual(self.by_t[0.95]["agree_recall"], 0.0)  # nothing exits -> no recall

    def test_default_thresholds(self):
        rows = dec.threshold_sweep(SCORES, LABELS)
        self.assertEqual(len(rows), 101)
        self.assertEqual(rows[0]["threshold"], 1.0)
        self.assertEqual(rows[-1]["threshold"], 0.0)

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            dec.threshold_sweep([], [])


class TestPareto(unittest.TestCase):
    def test_frontier_is_non_dominated(self):
        rows = dec.threshold_sweep(SCORES, LABELS)
        frontier = dec.pareto_frontier(rows)
        self.assertTrue(frontier)
        for r in frontier:
            for o in rows:
                dominated = (
                    o["compute_savings_vs_l2"] >= r["compute_savings_vs_l2"]
                    and o["accuracy_drop_vs_l2"] <= r["accuracy_drop_vs_l2"]
                    and (
                        o["compute_savings_vs_l2"] > r["compute_savings_vs_l2"]
                        or o["accuracy_drop_vs_l2"] < r["accuracy_drop_vs_l2"]
                    )
                )
                self.assertFalse(dominated, f"{r} dominated by {o}")

    def test_frontier_keeps_extremes(self):
        rows = dec.threshold_sweep(SCORES, LABELS)
        frontier = dec.pareto_frontier(rows)
        self.assertEqual(max(r["compute_savings_vs_l2"] for r in frontier),
                         max(r["compute_savings_vs_l2"] for r in rows))
        self.assertEqual(min(r["accuracy_drop_vs_l2"] for r in frontier),
                         min(r["accuracy_drop_vs_l2"] for r in rows))

    def test_sorted_by_savings(self):
        rows = dec.threshold_sweep(SCORES, LABELS)
        frontier = dec.pareto_frontier(rows)
        savings = [r["compute_savings_vs_l2"] for r in frontier]
        self.assertEqual(savings, sorted(savings))

    def test_operating_point_respects_drop_budget(self):
        rows = dec.threshold_sweep(SCORES, LABELS)
        best = dec.pick_operating_point(rows, max_accuracy_drop=0.2)
        self.assertIsNotNone(best)
        self.assertLessEqual(best["accuracy_drop_vs_l2"], 0.2)

    def test_empty(self):
        self.assertEqual(dec.pareto_frontier([]), [])
        self.assertIsNone(dec.pick_operating_point([]))


# ---------------------------------------------------------------------------
# Feature-file validation
# ---------------------------------------------------------------------------
class TestFeatureRows(unittest.TestCase):
    def _write(self, rows):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        with tmp:
            for row in rows:
                tmp.write(json.dumps(row) + "\n")
        self.addCleanup(Path(tmp.name).unlink)
        return tmp.name

    def test_valid_roundtrip(self):
        path = self._write([
            {"features": [0.1, 0.2], "label": 1},
            {"features": [0.3, 0.4], "label": 0},
        ])
        rows = dec.load_feature_rows(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["label"], 1)

    def test_bad_label_raises(self):
        path = self._write([{"features": [0.1, 0.2], "label": 2}])
        with self.assertRaises(ValueError):
            dec.load_feature_rows(path)

    def test_ragged_features_raise(self):
        path = self._write([
            {"features": [0.1, 0.2], "label": 1},
            {"features": [0.3], "label": 0},
        ])
        with self.assertRaises(ValueError):
            dec.load_feature_rows(path)

    def test_empty_file_raises(self):
        path = self._write([])
        with self.assertRaises(ValueError):
            dec.load_feature_rows(path)


# ---------------------------------------------------------------------------
# Dry-run sweep (function + CLI)
# ---------------------------------------------------------------------------
class TestDryRunSweep(unittest.TestCase):
    def test_report_shape(self):
        report = dec.dry_run_sweep(n=256, pos_rate=0.6, seed=1)
        self.assertEqual(report["mode"], "dry-run-sweep")
        self.assertEqual(report["n"], 256)
        self.assertGreater(report["auroc"], 0.5)
        self.assertEqual(len(report["sweep"]), 21)
        self.assertTrue(report["pareto"])
        self.assertIsNotNone(report["operating_point"])
        for row in report["sweep"]:
            self.assertGreaterEqual(row["effective_layers_per_token"], 72.0)
            self.assertLessEqual(row["effective_layers_per_token"], 112.0)

    def test_deterministic(self):
        a = dec.dry_run_sweep(n=128, seed=3)
        b = dec.dry_run_sweep(n=128, seed=3)
        self.assertEqual(a["auroc"], b["auroc"])
        self.assertEqual(a["sweep"], b["sweep"])

    def test_no_top_level_torch_import(self):
        self.assertNotIn("torch", dec.__dict__)

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--mode", "dry-run-sweep",
                 "--n-synthetic", "512", "--n-thresholds", "11",
                 "--seed", "7", "--output-json", str(out)],
                capture_output=True, text=True, cwd=ROOT, timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("AUROC", proc.stdout)
            self.assertIn("Pareto", proc.stdout)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "dry-run-sweep")
            self.assertEqual(report["n"], 512)
            self.assertEqual(len(report["sweep"]), 11)
            self.assertGreater(report["auroc"], 0.5)
            self.assertTrue(report["pareto"])


if __name__ == "__main__":
    unittest.main()
