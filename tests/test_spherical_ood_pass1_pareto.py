"""Exp B wave 10: CPU-only unit tests for eval_spherical_ood_pass1_pareto.

Covers (no torch, no vLLM):
  - balanced blocks: contiguity, coverage, size balance, invalid inputs
  - uniform_preserved: shape, unit direction, median-norm rescale, span-center
    positions, exact identity at slots >= L, zero-row rejection
  - slot budget M = max(1, round(L (1 - f))) with its edges
  - plan_fraction: f=0 exact C0 identity, f=1 drop-CoT with the exact tail,
    intermediate preserved positions (head < CoT < tail, tail bit-identical)
  - assemble_positions validation
  - left-padding: right alignment, mask/positions zero on pad, mask sums
  - exact two-sided McNemar binomial p-value: b+c=0, asymmetric, symmetric cap
  - retention / delta edge cases
  - all three pre-registered verdict branches (GO / PARTIAL / NO_GO) plus the
    significance and delta guards
  - per-fraction cell aggregation and flip counts
  - JSONL persistence, --resume de-duplication and non-resume unlink
  - NaN -> null JSON sanitisation and lossless fraction keys
  - end-to-end --mode dry-run CLI writing valid JSON, Markdown and records
  - CLI parser defaults and fraction overrides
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


w10 = _load(
    "eval_spherical_ood_pass1_pareto",
    Path("scripts") / "eval_spherical_ood_pass1_pareto.py",
)


def _cell(pass1, retention=None, delta=None, p_c0=1.0):
    return {
        "pass1": pass1,
        "retention_pct": retention,
        "delta_pp_vs_c0": delta,
        "mcnemar_p_vs_c0": p_c0,
    }


# ---------------------------------------------------------------------------
# Balanced blocks
# ---------------------------------------------------------------------------
class TestBalancedBlocks(unittest.TestCase):
    def test_sizes_sum_and_cover_every_index_once(self):
        for length, slots in ((17, 5), (100, 7), (8, 8), (9, 4)):
            blocks = w10.balanced_blocks(length, slots)
            self.assertEqual(len(blocks), slots)
            flat = np.concatenate(blocks)
            np.testing.assert_array_equal(flat, np.arange(length))
            self.assertEqual(sum(b.size for b in blocks), length)

    def test_first_blocks_hold_the_remainder(self):
        blocks = w10.balanced_blocks(10, 4)  # sizes 3,3,2,2
        self.assertEqual([b.size for b in blocks], [3, 3, 2, 2])

    def test_blocks_are_contiguous_and_non_empty(self):
        blocks = w10.balanced_blocks(23, 6)
        for idx in blocks:
            self.assertGreater(idx.size, 0)
            np.testing.assert_array_equal(idx, np.arange(idx[0], idx[-1] + 1))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            w10.balanced_blocks(0, 1)
        with self.assertRaises(ValueError):
            w10.balanced_blocks(5, 0)
        with self.assertRaises(ValueError):
            w10.balanced_blocks(5, 6)


# ---------------------------------------------------------------------------
# uniform_preserved
# ---------------------------------------------------------------------------
class TestUniformPreserved(unittest.TestCase):
    def setUp(self):
        self.cot = np.random.default_rng(0).normal(size=(17, 6))

    def test_shape_and_span_center_positions(self):
        comp = w10.uniform_preserved(self.cot, 5, head_len=4)
        self.assertEqual(comp["vec"].shape, (5, 6))
        self.assertEqual(comp["pos"].size, 5)
        blocks = w10.balanced_blocks(17, 5)
        for b, idx in enumerate(blocks):
            self.assertAlmostEqual(float(comp["pos"][b]), 4 + float(idx.mean()))
        self.assertTrue(np.all(np.diff(comp["pos"]) > 0))
        self.assertGreaterEqual(float(comp["pos"][0]), 4.0)
        self.assertLess(float(comp["pos"][-1]), 4.0 + 17)

    def test_unit_direction_and_median_norm(self):
        comp = w10.uniform_preserved(self.cot, 5)
        blocks = w10.balanced_blocks(17, 5)
        rho = np.linalg.norm(self.cot, axis=1)
        unit = self.cot / rho[:, None]
        for b, idx in enumerate(blocks):
            row = comp["vec"][b]
            self.assertAlmostEqual(float(np.linalg.norm(row / np.linalg.norm(row))), 1.0)
            self.assertAlmostEqual(
                float(np.linalg.norm(row)), float(np.median(rho[idx]))
            )
            expected = unit[idx].sum(axis=0)
            np.testing.assert_allclose(
                row / np.linalg.norm(row),
                expected / np.linalg.norm(expected),
                atol=1e-12,
            )

    def test_median_norm_is_not_mean(self):
        rows = np.array([[1.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
        comp = w10.uniform_preserved(rows, 1)
        self.assertAlmostEqual(float(np.linalg.norm(comp["vec"][0])), 1.0)

    def test_identity_when_slots_at_least_length(self):
        for slots in (17, 25):
            comp = w10.uniform_preserved(self.cot, slots, head_len=2)
            np.testing.assert_array_equal(comp["vec"], self.cot)
            np.testing.assert_array_equal(comp["pos"], 2 + np.arange(17))

    def test_single_slot_is_spherical_mean(self):
        comp = w10.uniform_preserved(self.cot, 1)
        rho = np.linalg.norm(self.cot, axis=1)
        unit = self.cot / rho[:, None]
        direction = unit.sum(axis=0)
        expected = direction / np.linalg.norm(direction) * float(np.median(rho))
        np.testing.assert_allclose(comp["vec"][0], expected, atol=1e-12)
        self.assertAlmostEqual(float(comp["pos"][0]), float(np.arange(17).mean()))

    def test_zero_row_raises(self):
        bad = self.cot.copy()
        bad[3] = 0.0
        with self.assertRaises(ValueError):
            w10.uniform_preserved(bad, 4)

    def test_invalid_slots_and_empty(self):
        with self.assertRaises(ValueError):
            w10.uniform_preserved(self.cot, 0)
        with self.assertRaises(ValueError):
            w10.uniform_preserved(np.zeros((0, 4)), 1)


# ---------------------------------------------------------------------------
# Slot budget
# ---------------------------------------------------------------------------
class TestCotSlots(unittest.TestCase):
    def test_formula(self):
        for length in (2, 5, 17, 100):
            for fraction in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.9):
                expected = max(1, min(length, round(length * (1.0 - fraction))))
                self.assertEqual(
                    w10.cot_slots(length, fraction), expected, (length, fraction)
                )

    def test_edges(self):
        self.assertEqual(w10.cot_slots(100, 0.0), 100)
        self.assertEqual(w10.cot_slots(100, 1.0), 0)
        self.assertEqual(w10.cot_slots(100, 0.99), 1)
        self.assertEqual(w10.cot_slots(2, 0.75), 1)
        with self.assertRaises(ValueError):
            w10.cot_slots(0, 0.5)
        with self.assertRaises(ValueError):
            w10.cot_slots(10, 1.5)


# ---------------------------------------------------------------------------
# plan_fraction
# ---------------------------------------------------------------------------
class TestPlanFraction(unittest.TestCase):
    def setUp(self):
        self.cot = np.random.default_rng(1).normal(size=(12, 5))
        self.head, self.tail = 6, 3

    def test_f0_is_exact_c0_identity(self):
        plan = w10.plan_fraction(
            self.cot, 0.0, head_len=self.head, tail_len=self.tail
        )
        np.testing.assert_array_equal(plan["vec"], self.cot)
        np.testing.assert_array_equal(
            plan["pos"], np.arange(self.head + 12 + self.tail)
        )
        self.assertEqual(plan["slots"], 12)
        self.assertAlmostEqual(plan["eff_ratio"], 1.0)

    def test_f1_drops_cot_and_keeps_tail_positions(self):
        plan = w10.plan_fraction(
            self.cot, 1.0, head_len=self.head, tail_len=self.tail
        )
        self.assertEqual(plan["slots"], 0)
        self.assertEqual(plan["vec"].shape, (0, 5))
        expected = np.concatenate(
            [np.arange(self.head), np.arange(self.head + 12, self.head + 12 + self.tail)]
        )
        np.testing.assert_array_equal(plan["pos"], expected)
        self.assertTrue(math.isinf(plan["eff_ratio"]))

    def test_intermediate_positions_and_tail(self):
        c0 = w10.plan_fraction(self.cot, 0.0, head_len=self.head, tail_len=self.tail)
        for fraction in (0.2, 0.4, 0.75):
            plan = w10.plan_fraction(
                self.cot, fraction, head_len=self.head, tail_len=self.tail
            )
            self.assertEqual(
                plan["pos"].size, self.head + plan["slots"] + self.tail
            )
            self.assertTrue(np.all(np.diff(plan["pos"]) > 0))
            np.testing.assert_array_equal(plan["pos"][-self.tail :], c0["pos"][-self.tail :])
            cot_pos = plan["pos"][self.head : self.head + plan["slots"]]
            self.assertGreaterEqual(float(cot_pos[0]), self.head)
            self.assertLess(float(cot_pos[-1]), self.head + 12)

    def test_tiny_fraction_clamps_to_full(self):
        plan = w10.plan_fraction(
            self.cot, 1e-6, head_len=self.head, tail_len=self.tail
        )
        np.testing.assert_array_equal(plan["vec"], self.cot)
        self.assertEqual(plan["slots"], 12)

    def test_invalid_fraction(self):
        for fraction in (-0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                w10.plan_fraction(
                    self.cot, fraction, head_len=self.head, tail_len=self.tail
                )


# ---------------------------------------------------------------------------
# assemble_positions
# ---------------------------------------------------------------------------
class TestAssemblePositions(unittest.TestCase):
    def test_rejects_bad_positions(self):
        with self.assertRaises(ValueError):
            w10.assemble_positions(4, 10, [3.0], 0)
        with self.assertRaises(ValueError):
            w10.assemble_positions(4, 10, [4.0, 100.0], 0)
        with self.assertRaises(ValueError):
            w10.assemble_positions(0, 10, [2.0, 2.0], 0)

    def test_tail_starts_at_head_plus_cot_len(self):
        pos = w10.assemble_positions(3, 7, [3.5, 5.5], 4)
        np.testing.assert_array_equal(pos[-4:], np.arange(10, 14))


# ---------------------------------------------------------------------------
# Left padding
# ---------------------------------------------------------------------------
class TestLeftPadBatch(unittest.TestCase):
    def test_shapes_and_mask(self):
        hiddens = [np.ones((3, 4)), np.ones((5, 4)) * 2]
        positions = [np.arange(3.0), np.arange(5.0)]
        batch = w10.left_pad_batch(hiddens, positions)
        self.assertEqual(batch["hidden"].shape, (2, 5, 4))
        self.assertEqual(batch["mask"].shape, (2, 5))
        self.assertEqual(batch["max_len"], 5)
        np.testing.assert_array_equal(batch["mask"][0], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(batch["mask"][1], [1, 1, 1, 1, 1])

    def test_right_alignment_and_zero_pad(self):
        hiddens = [np.array([[1.0], [2.0]]), np.array([[7.0]])]
        positions = [np.array([4.0, 5.0]), np.array([9.0])]
        batch = w10.left_pad_batch(hiddens, positions)
        np.testing.assert_array_equal(batch["hidden"][0, :, 0], [1.0, 2.0])
        np.testing.assert_array_equal(batch["hidden"][1, :, 0], [0.0, 7.0])
        np.testing.assert_array_equal(batch["pos"][0], [4.0, 5.0])
        np.testing.assert_array_equal(batch["pos"][1], [0.0, 9.0])

    def test_mask_sums_to_sequence_lengths(self):
        hiddens = [np.zeros((n, 2)) for n in (1, 4, 2, 7)]
        positions = [np.arange(n, dtype=float) for n in (1, 4, 2, 7)]
        batch = w10.left_pad_batch(hiddens, positions)
        np.testing.assert_array_equal(
            batch["mask"].sum(axis=1), [1, 4, 2, 7]
        )

    def test_requires_items(self):
        with self.assertRaises(ValueError):
            w10.left_pad_batch([], [])


# ---------------------------------------------------------------------------
# Exact McNemar
# ---------------------------------------------------------------------------
class TestMcNemar(unittest.TestCase):
    def test_no_discordant_pairs(self):
        self.assertEqual(w10.mcnemar_exact(0, 0), (0, 0, 1.0))

    def test_asymmetric_flips(self):
        b, c, p = w10.mcnemar_exact(1, 4)
        self.assertEqual((b, c), (1, 4))
        # 2 * (C(5,0) + C(5,1)) / 2**5 = 12/32
        self.assertAlmostEqual(p, 0.375)

    def test_symmetric_is_capped_at_one(self):
        _, _, p = w10.mcnemar_exact(3, 3)
        self.assertEqual(p, 1.0)

    def test_extreme_case(self):
        _, _, p = w10.mcnemar_exact(10, 0)
        self.assertAlmostEqual(p, 2 / 1024)

    def test_from_pairs(self):
        pairs = [(True, False), (True, True), (False, True), (False, False)]
        self.assertEqual(w10.mcnemar_from_pairs(pairs), (1, 1, 1.0))
        self.assertEqual(w10.mcnemar_from_pairs([]), (0, 0, 1.0))

    def test_negative_counts_raise(self):
        with self.assertRaises(ValueError):
            w10.mcnemar_exact(-1, 2)


# ---------------------------------------------------------------------------
# Retention / delta
# ---------------------------------------------------------------------------
class TestRetention(unittest.TestCase):
    def test_landmarks(self):
        self.assertAlmostEqual(w10.retention_pct(0.8, 0.8, 0.3), 100.0)
        self.assertAlmostEqual(w10.retention_pct(0.3, 0.8, 0.3), 0.0)
        self.assertAlmostEqual(w10.retention_pct(0.55, 0.8, 0.3), 50.0)

    def test_undefined_when_no_gap(self):
        self.assertIsNone(w10.retention_pct(0.5, 0.5, 0.5))
        self.assertIsNone(w10.retention_pct(0.5, 0.4, 0.6))
        self.assertIsNone(w10.retention_pct(None, 0.8, 0.3))

    def test_delta_pp(self):
        self.assertAlmostEqual(w10.delta_pp(0.6, 0.5), 10.0)
        self.assertAlmostEqual(w10.delta_pp(0.5, 0.5), 0.0)
        self.assertIsNone(w10.delta_pp(None, 0.5))


# ---------------------------------------------------------------------------
# Pre-registered verdict
# ---------------------------------------------------------------------------
class TestVerdict(unittest.TestCase):
    def test_go(self):
        cells = {"0": _cell(0.8), "0.4": _cell(0.7, 92.0, -10.0), "1": _cell(0.3)}
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.3, c0_vs_c8_p=0.001
        )
        self.assertEqual(v["status"], "GO")
        self.assertEqual(v["best_fraction_ge40"], 0.4)

    def test_go_requires_significant_c0_c8(self):
        cells = {"0": _cell(0.8), "0.4": _cell(0.7, 92.0, -10.0), "1": _cell(0.3)}
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.3, c0_vs_c8_p=0.5
        )
        self.assertEqual(v["status"], "NO_GO")

    def test_go_via_delta_without_significance(self):
        cells = {
            "0": _cell(0.8),
            "0.2": _cell(0.4, 40.0, -30.0, p_c0=0.01),
            "0.5": _cell(0.78, 50.0, -2.0, p_c0=0.4),
            "1": _cell(0.3),
        }
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.3, c0_vs_c8_p=0.001
        )
        self.assertEqual(v["status"], "GO")

    def test_partial_mid_retention(self):
        cells = {"0": _cell(0.8), "0.4": _cell(0.6, 80.0, -20.0), "1": _cell(0.4)}
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.4, c0_vs_c8_p=0.2
        )
        self.assertEqual(v["status"], "PARTIAL")

    def test_partial_via_f02(self):
        cells = {
            "0": _cell(0.8),
            "0.2": _cell(0.75, 95.0, -5.0),
            "0.5": _cell(0.45, 20.0, -35.0),
            "1": _cell(0.4),
        }
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.4, c0_vs_c8_p=0.2
        )
        self.assertEqual(v["status"], "PARTIAL")

    def test_no_go(self):
        cells = {"0": _cell(0.4), "0.5": _cell(0.2, 10.0, -20.0), "1": _cell(0.39)}
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.4, c8_pass1=0.39, c0_vs_c8_p=0.9
        )
        self.assertEqual(v["status"], "NO_GO")

    def test_no_go_without_c0_or_c8(self):
        v = w10.pre_registered_verdict(
            {"0.5": _cell(0.5, 50.0, 0.0)},
            c0_pass1=None,
            c8_pass1=None,
            c0_vs_c8_p=None,
        )
        self.assertEqual(v["status"], "NO_GO")

    def test_tie_break_prefers_higher_fraction(self):
        cells = {
            "0": _cell(0.8),
            "0.4": _cell(0.7, 90.0, -10.0),
            "0.5": _cell(0.7, 90.0, -10.0),
            "1": _cell(0.3),
        }
        v = w10.pre_registered_verdict(
            cells, c0_pass1=0.8, c8_pass1=0.3, c0_vs_c8_p=0.001
        )
        self.assertEqual(v["best_fraction_ge40"], 0.5)


# ---------------------------------------------------------------------------
# Per-fraction cells
# ---------------------------------------------------------------------------
class TestFractionCell(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"task_id": "t1", "fraction": 0.0, "passed": True, "slots": 4,
             "eff_ratio": 1.0, "n_code_tokens": 10, "code_truncated": False},
            {"task_id": "t2", "fraction": 0.0, "passed": True, "slots": 4,
             "eff_ratio": 1.0, "n_code_tokens": 12, "code_truncated": False},
            {"task_id": "t3", "fraction": 0.0, "passed": False, "slots": 4,
             "eff_ratio": 1.0, "n_code_tokens": 14, "code_truncated": True},
            {"task_id": "t1", "fraction": 0.5, "passed": False, "slots": 2,
             "eff_ratio": 2.0, "n_code_tokens": 11, "code_truncated": False},
            {"task_id": "t2", "fraction": 0.5, "passed": True, "slots": 2,
             "eff_ratio": 2.0, "n_code_tokens": 13, "code_truncated": False},
            {"task_id": "t3", "fraction": 0.5, "passed": True, "slots": 2,
             "eff_ratio": 2.0, "n_code_tokens": 15, "code_truncated": True},
        ]
        self.c0 = {"t1": True, "t2": True, "t3": False}
        self.c8 = {"t1": False, "t2": False, "t3": False}

    def test_fields_and_values(self):
        cell = w10.fraction_cell(
            self.records, 0.5, c0_by_task=self.c0, c8_by_task=self.c8
        )
        self.assertEqual(
            set(cell),
            {
                "n", "passed", "pass1", "delta_pp_vs_c0", "retention_pct",
                "mean_cot_slots", "effective_ratio", "mean_code_tokens",
                "code_truncated_rate", "flips_c0_pass_f_fail",
                "flips_c0_fail_f_pass", "mcnemar_p_vs_c0", "mcnemar_p_vs_c8",
            },
        )
        self.assertEqual(cell["n"], 3)
        self.assertEqual(cell["passed"], 2)
        self.assertAlmostEqual(cell["pass1"], 2 / 3)
        self.assertEqual(cell["flips_c0_pass_f_fail"], 1)
        self.assertEqual(cell["flips_c0_fail_f_pass"], 1)
        self.assertAlmostEqual(cell["mcnemar_p_vs_c0"], 1.0)
        self.assertAlmostEqual(cell["retention_pct"], 100.0)
        self.assertAlmostEqual(cell["mean_cot_slots"], 2.0)
        self.assertAlmostEqual(cell["effective_ratio"], 2.0)
        self.assertAlmostEqual(cell["mean_code_tokens"], 13.0)
        self.assertAlmostEqual(cell["code_truncated_rate"], 1 / 3)

    def test_empty_fraction(self):
        cell = w10.fraction_cell(
            self.records, 0.75, c0_by_task=self.c0, c8_by_task=self.c8
        )
        self.assertEqual(cell["n"], 0)
        self.assertIsNone(cell["pass1"])
        self.assertEqual(cell["flips_c0_pass_f_fail"], 0)


# ---------------------------------------------------------------------------
# Persistence / resume
# ---------------------------------------------------------------------------
class TestPersistence(unittest.TestCase):
    def test_append_and_resume_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            record = {"task_id": "HumanEval/0", "fraction": 0.5, "passed": True}
            with w10.JsonlWriter(path) as writer:
                done = set()
                self.assertTrue(w10.append_if_new(writer, done, record))
                self.assertFalse(w10.append_if_new(writer, done, record))
            self.assertEqual(w10.load_done_keys(path), {w10.record_key(record)})
            self.assertEqual(len(w10.read_jsonl(path)), 1)

    def test_phase1_key_is_task_only(self):
        self.assertEqual(w10.record_key({"task_id": "x"}), "x")
        self.assertEqual(
            w10.record_key({"task_id": "x", "fraction": 0.75}), "x|0.75"
        )

    def test_prepare_records_path_unlinks_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            out = w10.prepare_records_path(path, resume=False)
            self.assertEqual(out, path)
            self.assertFalse(path.exists())

    def test_prepare_records_path_keeps_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            w10.prepare_records_path(path, resume=True)
            self.assertTrue(path.exists())

    def test_read_jsonl_missing_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            self.assertEqual(w10.read_jsonl(path), [])
            path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
            self.assertEqual(w10.read_jsonl(path), [{"a": 1}, {"a": 2}])


# ---------------------------------------------------------------------------
# JSON sanitisation / keys
# ---------------------------------------------------------------------------
class TestJsonSafe(unittest.TestCase):
    def test_nan_and_inf_become_null(self):
        payload = {
            "a": float("nan"),
            "b": [float("inf"), 1.0, float("-inf")],
            "c": np.float64(2.5),
            "d": np.int64(3),
            "e": np.bool_(True),
        }
        safe = w10.json_safe(payload)
        self.assertEqual(
            safe, {"a": None, "b": [None, 1.0, None], "c": 2.5, "d": 3, "e": True}
        )
        json.dumps(safe)  # must be strict-JSON serialisable

    def test_fraction_keys_are_lossless(self):
        fractions = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 1.0]
        keys = [w10.fraction_key(f) for f in fractions]
        self.assertEqual(len(set(keys)), len(fractions))
        self.assertEqual(w10.fraction_key(0.75), "0.75")
        self.assertEqual(w10.fraction_key(0.2), "0.2")
        self.assertEqual(w10.fraction_key(1.0), "1")

    def test_parse_fractions_dedup_and_validation(self):
        self.assertEqual(
            w10.parse_fractions("0.0,0.5,0.5,1.0"), (0.0, 0.5, 1.0)
        )
        self.assertEqual(w10.parse_fractions([0.2, 0.2]), (0.2,))
        with self.assertRaises(ValueError):
            w10.parse_fractions("0.5,1.5")
        with self.assertRaises(ValueError):
            w10.parse_fractions("")


# ---------------------------------------------------------------------------
# Decode bookkeeping / micro-batching / masking (P0 fixes)
# ---------------------------------------------------------------------------
class TestMicroBatches(unittest.TestCase):
    def test_budget_is_respected(self):
        lengths = [16000, 9000, 500, 400, 300, 12000]
        chunks = w10.plan_micro_batches(lengths, budget=16384)
        self.assertEqual(
            sorted(i for chunk in chunks for i in chunk), list(range(len(lengths)))
        )
        for chunk in chunks:
            self.assertGreaterEqual(len(chunk), 1)
            self.assertLessEqual(len(chunk) * max(lengths[i] for i in chunk), 16384)

    def test_small_sequences_share_a_chunk(self):
        chunks = w10.plan_micro_batches([10, 20, 30], budget=16384)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0]), 3)

    def test_oversized_sequence_is_alone(self):
        chunks = w10.plan_micro_batches([20000, 10], budget=16384)
        self.assertEqual([chunk for chunk in chunks if 0 in chunk], [[0]])
        self.assertTrue(all(len(chunk) == 1 for chunk in chunks if 0 in chunk))

    def test_empty(self):
        self.assertEqual(w10.plan_micro_batches([]), [])


class TestInAttnMask(unittest.TestCase):
    def test_cot_span_is_zeroed(self):
        mask = w10.build_in_attn_mask(head_len=3, cot_len=5, s_orig=10, step=2, batch=4)
        self.assertEqual(mask.shape, (4, 13))
        np.testing.assert_array_equal(mask[:, 3:8], 0.0)
        np.testing.assert_array_equal(mask[:, :3], 1.0)
        np.testing.assert_array_equal(mask[:, 8:], 1.0)

    def test_generated_positions_are_one(self):
        mask = w10.build_in_attn_mask(2, 4, 8, 5, 1)
        self.assertEqual(mask.shape, (1, 14))
        np.testing.assert_array_equal(mask[0, 8:], np.ones(6))

    def test_no_cot_is_all_ones(self):
        mask = w10.build_in_attn_mask(2, 0, 5, 0, 2)
        np.testing.assert_array_equal(mask, np.ones((2, 6)))


class TestLaneIsolation(unittest.TestCase):
    def test_finished_lanes_do_not_grow(self):
        finished = [False, True, False, True]
        self.assertEqual(
            w10.active_lane_lengths(finished, [3, 7, 0, 9]), [4, 7, 1, 9]
        )

    def test_code_truncated_only_for_unfinished_lanes(self):
        flags = w10.lane_code_truncated([False, True, False], [16, 16, 5], 16)
        self.assertEqual(flags, [True, False, False])

    def test_finished_lanes_feed_eos(self):
        self.assertEqual(
            w10.feed_tokens([42, 7, 99], [False, True, True], 2), [42, 2, 2]
        )


class TestEmptyCotPlan(unittest.TestCase):
    def test_head_tail_only(self):
        plan = w10.empty_cot_plan(4, 2, dim=6)
        self.assertEqual(plan["slots"], 0)
        self.assertEqual(plan["vec"].shape, (0, 6))
        np.testing.assert_array_equal(plan["pos"], np.arange(6))
        self.assertTrue(math.isinf(plan["eff_ratio"]))


class TestDestroyEngine(unittest.TestCase):
    def test_releases_engine_and_clears_module_cache(self):
        import types
        from unittest import mock

        released = []
        fake_gen = types.SimpleNamespace()
        fake_gen._release_vllm_engine = released.append
        fake_gen._CACHED_VLLM_ENGINE = ("key", object())
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False)
        )
        engine = object()
        with mock.patch.dict(
            sys.modules,
            {"lib": types.SimpleNamespace(gen=fake_gen), "lib.gen": fake_gen},
        ):
            w10._destroy_engine(engine, fake_torch)
        self.assertEqual(released, [engine])
        self.assertIsNone(fake_gen._CACHED_VLLM_ENGINE)


# ---------------------------------------------------------------------------
# Dry run end-to-end
# ---------------------------------------------------------------------------
class TestDryRun(unittest.TestCase):
    def test_schema(self):
        result, records = w10.run_dry_run(
            n_problems=6, fractions=[0.0, 0.5, 1.0], seed=0
        )
        for key in (
            "mode", "benchmark", "model", "n_problems", "n_loops", "fractions",
            "config", "phase1", "c0_full_pass1", "c8_drop_cot_pass1",
            "c0_minus_c8", "c0_vs_c8_mcnemar_p", "per_fraction", "verdict",
        ):
            self.assertIn(key, result)
        self.assertEqual(result["mode"], "dry-run")
        self.assertEqual(result["n_problems"], 6)
        self.assertEqual(set(result["per_fraction"]), {"0", "0.5", "1"})
        self.assertIn(result["verdict"]["status"], ("GO", "PARTIAL", "NO_GO"))
        self.assertEqual({r["task_id"] for r in records}, {f"HumanEval/{i}" for i in range(6)})

    def test_pass1_is_monotone_non_increasing(self):
        result, _ = w10.run_dry_run(n_problems=20, seed=1)
        pass1 = [
            result["per_fraction"][w10.fraction_key(f)]["pass1"]
            for f in result["fractions"]
        ]
        for prev, cur in itertools.pairwise(pass1):
            self.assertGreaterEqual(prev, cur)

    def test_deterministic(self):
        a, _ = w10.run_dry_run(seed=3)
        b, _ = w10.run_dry_run(seed=3)
        self.assertEqual(
            json.dumps(w10.json_safe(a), sort_keys=True),
            json.dumps(w10.json_safe(b), sort_keys=True),
        )

    def test_cli_writes_json_markdown_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = w10.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out / w10.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(len(payload["fractions"]), 8)
            markdown = (out / w10.OUTPUT_MD).read_text(encoding="utf-8")
            self.assertIn("OOD pass@1 Pareto validation", markdown)
            self.assertIn("Pareto grid", markdown)
            self.assertIn("Verdict (pre-registered)", markdown)
            self.assertIn("VERDICT:", buf.getvalue())
            rows = [
                json.loads(line)
                for line in (out / w10.EVAL_RECORDS)
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertGreater(len(rows), 0)
        self.assertNotIn("torch", sys.modules)

    def test_cli_fraction_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = w10.main(
                    ["--mode", "dry-run", "--fractions", "0.1,0.4",
                     "--output-dir", str(out)]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out / w10.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["fractions"], [0.1, 0.4])


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
class TestParser(unittest.TestCase):
    def test_defaults(self):
        ns = w10.build_parser().parse_args([])
        self.assertEqual(ns.mode, "dry-run")
        self.assertEqual(ns.model, w10.DORY_REPO)
        self.assertEqual(ns.n_loops, 2)
        self.assertEqual(ns.fractions, w10.DEFAULT_FRACTIONS)
        self.assertFalse(ns.resume)
        self.assertIsNone(ns.phase1_cots)
        self.assertEqual(ns.max_think_tokens, 16000)
        self.assertEqual(ns.max_code_tokens, 1024)
        self.assertAlmostEqual(ns.temperature, 1.0)
        self.assertAlmostEqual(ns.top_p, 0.95)
        self.assertEqual(ns.seed, 42)
        self.assertEqual(
            ns.output_dir, Path("results/eval_out/wave10_ood_pass1_pareto")
        )

    def test_run_flags(self):
        ns = w10.build_parser().parse_args(
            ["--mode", "run", "--resume", "--phase1-cots", "x.jsonl",
             "--fractions", "0.0,0.5"]
        )
        self.assertEqual(ns.mode, "run")
        self.assertTrue(ns.resume)
        self.assertEqual(ns.phase1_cots, "x.jsonl")
        self.assertEqual(w10.parse_fractions(ns.fractions), (0.0, 0.5))


if __name__ == "__main__":
    unittest.main()
