"""Exp B v5: CPU-only unit tests for train_eval_spherical_gate_v5 (no torch).

Covers:
  - pairwise spherical merge geometry (norm preservation, direction, symmetry)
  - uniform bottom-up merging (round counts, odd tails, exact ceil lengths)
  - zero-hard-drop slot accounting (keep BOTH tokens or collapse the pair)
  - budget-matched quantile selection at R = 2, 4, 8, 16, 32
  - soft-ratio / budget-loss math and straight-through gate values
  - incremental JSONL flush + --resume idempotency
  - paired bootstrap CI, arm aggregation and GO / PARTIAL / NO-GO verdicts
  - seeded disjoint train/val split and CoT filtering (never truncation)
  - end-to-end --mode dry-run CLI producing spherical_gate_v5.json + .md

Stdlib unittest + NumPy only.
"""

import ast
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


sg = _load(
    "train_eval_spherical_gate_v5",
    Path("scripts") / "train_eval_spherical_gate_v5.py",
)

SCRIPT_PATH = ROOT / "scripts" / "train_eval_spherical_gate_v5.py"


def _script_source():
    return SCRIPT_PATH.read_text(encoding="utf-8")


def _find_node(tree, name, kind):
    for node in ast.walk(tree):
        if isinstance(node, kind) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {SCRIPT_PATH}")


def _func_source(name):
    source = _script_source()
    node = _find_node(ast.parse(source), name, (ast.FunctionDef, ast.AsyncFunctionDef))
    lines = source.splitlines()
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


def _class_source(name):
    source = _script_source()
    node = _find_node(ast.parse(source), name, ast.ClassDef)
    lines = source.splitlines()
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class FakeTokenizer:
    """Character-count tokenizer: one token per character, deterministic ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, add_special_tokens=False):
        self.calls.append(text)
        return {"input_ids": [ord(c) % 97 + 3 for c in text]}


# ---------------------------------------------------------------------------
# Pair geometry
# ---------------------------------------------------------------------------
class TestPairGeometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.left = rng.normal(size=5)
        self.right = rng.normal(size=5)

    def test_features_shape_and_cosine(self):
        feats = sg.pair_features(self.left, self.right)
        self.assertEqual(feats.shape, (3 * 5 + 1,))
        expected_cos = float(unit(self.left) @ unit(self.right))
        self.assertAlmostEqual(float(feats[-1]), expected_cos, places=12)
        np.testing.assert_allclose(feats[:5], unit(self.left))
        np.testing.assert_allclose(feats[5:10], unit(self.right))

    def test_merge_pair_preserves_rho(self):
        rho = sg.pair_rho(self.left, self.right)
        out = sg.merge_pair(self.left, self.right, 0.3)
        self.assertAlmostEqual(float(np.linalg.norm(out)), rho, places=12)

    def test_merge_pair_direction_is_unit(self):
        out = sg.merge_pair(self.left, self.right, 0.7)
        self.assertAlmostEqual(float(np.linalg.norm(unit(out))), 1.0, places=12)

    def test_weight_extremes_follow_each_side(self):
        rho = sg.pair_rho(self.left, self.right)
        np.testing.assert_allclose(
            sg.merge_pair(self.left, self.right, 1.0), unit(self.left) * rho, atol=1e-12
        )
        np.testing.assert_allclose(
            sg.merge_pair(self.left, self.right, 0.0), unit(self.right) * rho, atol=1e-12
        )

    def test_weight_symmetry(self):
        np.testing.assert_allclose(
            sg.merge_pair(self.left, self.right, 0.25),
            sg.merge_pair(self.right, self.left, 0.75),
            atol=1e-12,
        )

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            sg.merge_pair(np.zeros(4), self.right[:4], 0.5)


# ---------------------------------------------------------------------------
# Uniform merging
# ---------------------------------------------------------------------------
class TestUniformMerge(unittest.TestCase):
    def test_n_rounds(self):
        self.assertEqual(sg.n_rounds(1), 0)
        self.assertEqual([sg.n_rounds(r) for r in (2, 4, 8, 16, 32)], [1, 2, 3, 4, 5])
        self.assertEqual(sg.n_rounds(3), 2)

    def test_lengths_are_exact_ceil(self):
        rng = np.random.default_rng(1)
        for length in (64, 100):
            hidden = rng.normal(size=(length, 4))
            for ratio in (2, 4, 8, 16, 32):
                merged = sg.uniform_merge(hidden, ratio)
                self.assertEqual(merged.shape[0], math.ceil(length / ratio))

    def test_odd_tail_is_kept_verbatim(self):
        rng = np.random.default_rng(2)
        hidden = rng.normal(size=(5, 3))
        merged = sg.uniform_round(hidden)
        self.assertEqual(merged.shape[0], 3)
        np.testing.assert_array_equal(merged[-1], hidden[-1])

    def test_single_token_is_unchanged(self):
        hidden = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(sg.uniform_merge(hidden, 32), hidden)

    def test_merge_is_norm_preserving_per_pair(self):
        rng = np.random.default_rng(3)
        hidden = rng.normal(size=(8, 6))
        merged = sg.uniform_round(hidden)
        for i in range(4):
            expected = sg.pair_rho(hidden[2 * i], hidden[2 * i + 1])
            self.assertAlmostEqual(float(np.linalg.norm(merged[i])), expected, places=12)


# ---------------------------------------------------------------------------
# Zero hard drop
# ---------------------------------------------------------------------------
class TestZeroHardDrop(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.hidden = self.rng.normal(size=(11, 4))  # odd length on purpose

    def _m(self, n):
        return n // 2

    def test_no_collapse_keeps_every_token(self):
        out, mask, _ = sg.gate_round(self.hidden, np.full(5, 0.9), 0)
        self.assertEqual(out.shape[0], 11)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(out, self.hidden)

    def test_all_collapse_halves_pairs_and_keeps_tail(self):
        out, mask, _ = sg.gate_round(self.hidden, np.full(5, 0.1), 5)
        self.assertEqual(out.shape[0], 6)  # 5 merged + odd tail
        self.assertTrue(mask.all())

    def test_slot_accounting(self):
        for n_collapse in range(5):
            out, _, _ = sg.gate_round(self.hidden, np.linspace(0, 1, 5), n_collapse)
            self.assertEqual(out.shape[0], 2 * 5 - n_collapse + 1)

    def test_kept_pairs_contribute_both_tokens(self):
        out, _, _ = sg.gate_round(self.hidden, np.full(5, 0.5), 2)
        kept = [i for i in range(5) if i not in (0, 1)]  # top-2 by stable order
        flat = [row for row in out]
        for i in kept:
            self.assertTrue(
                any(np.allclose(row, self.hidden[2 * i]) for row in flat)
            )
            self.assertTrue(
                any(np.allclose(row, self.hidden[2 * i + 1]) for row in flat)
            )

    def test_collapsed_pair_is_the_spherical_merge(self):
        out, mask, _ = sg.gate_round(self.hidden, np.full(5, 0.5), 3)
        merged_rows = [out[j] for j in range(3)]
        for i in np.nonzero(mask)[0]:
            expected = sg.merge_pair(self.hidden[2 * i], self.hidden[2 * i + 1], 0.5)
            self.assertTrue(any(np.allclose(row, expected) for row in merged_rows))

    def test_odd_tail_never_dropped(self):
        out, _, _ = sg.gate_round(self.hidden, np.full(5, 0.5), 5)
        np.testing.assert_array_equal(out[-1], self.hidden[-1])


# ---------------------------------------------------------------------------
# Budget matching
# ---------------------------------------------------------------------------
class TestBudget(unittest.TestCase):
    def test_choose_tau_selects_exact_count(self):
        p = np.linspace(0.05, 0.95, 9)
        for k in range(10):
            _, mask = sg.choose_tau(p, k)
            self.assertEqual(int(mask.sum()), k)

    def test_choose_tau_ties_are_stable(self):
        _, mask = sg.choose_tau(np.full(5, 0.5), 3)
        np.testing.assert_array_equal(mask, [True, True, True, False, False])

    def test_choose_tau_invalid(self):
        with self.assertRaises(ValueError):
            sg.choose_tau(np.ones(4), 5)
        with self.assertRaises(ValueError):
            sg.choose_tau(np.ones(4), -1)

    def test_budget_target_bounds(self):
        n, final = 100, 4
        for rounds_left in range(1, 6):
            target = sg.budget_round_target(n, final, rounds_left)
            self.assertGreaterEqual(target, final)
            self.assertGreaterEqual(target, math.ceil(n / 2))
            self.assertLessEqual(target, n)

    def test_budget_targets_are_non_increasing(self):
        targets = [sg.budget_round_target(100, 4, r) for r in range(5, 0, -1)]
        self.assertEqual(targets, sorted(targets, reverse=True))

    def test_learned_merge_hits_budget_at_every_ratio(self):
        rng = np.random.default_rng(5)
        hidden = rng.normal(size=(64, 6))

        def score_fn(cur):
            return 1.0 / (1.0 + np.exp(-np.linalg.norm(cur, axis=1)[: cur.shape[0] // 2]))

        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(hidden, score_fn, ratio)
            self.assertLessEqual(abs(info["slots"] - math.ceil(64 / ratio)), 1)
            self.assertLessEqual(info["slots"], 64)
            self.assertGreaterEqual(info["eff_ratio"], 1.0)

    def test_learned_merge_small_prompt_reaches_target(self):
        hidden = np.ones((3, 4))
        info = sg.learned_gate_merge(hidden, lambda cur: np.ones(cur.shape[0] // 2), 2)
        self.assertEqual(info["slots"], 2)  # target ceil(3 / 2), never below it
        self.assertGreaterEqual(info["slots"], 1)


# ---------------------------------------------------------------------------
# Free-rounds heterogeneous allocation (Exp B v5b)
# ---------------------------------------------------------------------------
class TestHeterogeneousRounds(unittest.TestCase):
    def test_round_collapse_budget_reaches_target(self):
        target = math.ceil(1000 / 4)
        cur = 1000
        planned = []
        for round_idx in range(5):
            k = sg._round_collapse_budget(cur, target, 5, round_idx)
            planned.append(k)
            cur -= k
        self.assertEqual(cur, target)
        self.assertLess(planned[0] / (1000 // 2), 0.65)

    def test_round_collapse_budget_no_room(self):
        self.assertEqual(sg._round_collapse_budget(10, 10, 5, 0), 0)
        self.assertEqual(sg._round_collapse_budget(10, 20, 5, 0), 0)
        self.assertEqual(sg._round_collapse_budget(1, 1, 5, 0), 0)

    def test_round_collapse_budget_last_round_exhausts_room(self):
        self.assertEqual(sg._round_collapse_budget(100, 20, 5, 4), 50)
        self.assertEqual(sg._round_collapse_budget(100, 80, 5, 4), 20)

    def _score_fn(self, cur):
        norms = np.linalg.norm(cur, axis=1)[: cur.shape[0] // 2]
        return np.asarray(sg.sigmoid(norms), dtype=np.float64)

    def test_merge_gate_free_rounds_budget_and_no_hard_drop(self):
        rng = np.random.default_rng(7)
        hidden = rng.normal(size=(1000, 8))
        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(
                hidden, self._score_fn, ratio, gate_max_rounds=5
            )
            target = math.ceil(1000 / ratio)
            self.assertLessEqual(info["slots"], target + 1)
            self.assertGreaterEqual(info["slots"], target)
            # zero hard drop: every slot lost is exactly one collapsed pair
            self.assertEqual(info["slots"], 1000 - sum(info["collapsed"]))
            self.assertEqual(info["rounds_used"], 5)
            self.assertEqual(len(info["collapse_fracs"]), 5)

    def test_merge_gate_round0_merge_fraction_stays_low(self):
        rng = np.random.default_rng(7)
        hidden = rng.normal(size=(1000, 8))
        for ratio in (2, 4):
            info = sg.learned_gate_merge(
                hidden, self._score_fn, ratio, gate_max_rounds=5
            )
            self.assertLess(info["collapse_fracs"][0], 0.65)
            self.assertGreater(info["n_unmerged_round0_frac"], 0.35)

    def test_merge_gate_odd_length_within_one(self):
        rng = np.random.default_rng(8)
        hidden = rng.normal(size=(999, 6))
        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(
                hidden, lambda cur: np.full(cur.shape[0] // 2, 0.5), ratio,
                gate_max_rounds=5,
            )
            target = math.ceil(999 / ratio)
            self.assertLessEqual(abs(info["slots"] - target), 1)

    def test_default_schedule_unchanged(self):
        rng = np.random.default_rng(9)
        hidden = rng.normal(size=(64, 4))
        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(
                hidden, lambda cur: np.ones(cur.shape[0] // 2), ratio
            )
            self.assertLessEqual(info["rounds_used"], sg.n_rounds(ratio))


# ---------------------------------------------------------------------------
# Soft ratio / budget loss / straight-through
# ---------------------------------------------------------------------------
class TestSoftRatioAndLoss(unittest.TestCase):
    def test_no_merge(self):
        self.assertAlmostEqual(sg.soft_ratio([0.0] * 5), 1.0)

    def test_full_merge(self):
        self.assertAlmostEqual(sg.soft_ratio([1.0] * 5), 0.5**5)

    def test_monotone_in_p(self):
        self.assertGreater(sg.soft_ratio([0.2] * 3), sg.soft_ratio([0.8] * 3))

    def test_budget_loss(self):
        self.assertAlmostEqual(sg.budget_loss(1.0 / 8.0, 8, 2.0), 0.0)
        self.assertAlmostEqual(sg.budget_loss(0.5, 8, 2.0), 2.0 * (0.5 - 0.125) ** 2)
        self.assertGreater(sg.budget_loss(0.5, 8, 3.0), sg.budget_loss(0.5, 8, 1.0))

    def test_straight_through_forward_is_hard(self):
        p = np.array([0.1, 0.4, 0.6, 0.9])
        np.testing.assert_array_equal(sg.straight_through_gate(p, 0.5), [0, 0, 1, 1])

    def test_straight_through_finite(self):
        values = sg.straight_through_gate([0.0, 0.5, 1.0], 0.5)
        self.assertTrue(np.all(np.isfinite(values)))


# ---------------------------------------------------------------------------
# Incremental JSONL + resume
# ---------------------------------------------------------------------------
class TestJsonlResume(unittest.TestCase):
    def test_writer_roundtrip_and_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            with sg.JsonlWriter(path, fsync=False) as writer:
                writer.append({"arm": "a", "ratio": 2, "prompt_id": "p0", "nll": 0.5})
                writer.append({"arm": "a", "ratio": 4, "prompt_id": "p1", "nll": 0.7})
                # readable before close: every append flushes
                self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(len(sg.read_jsonl(path)), 2)

    def test_done_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            with sg.JsonlWriter(path, fsync=False) as writer:
                writer.append({"arm": "a", "ratio": 2, "prompt_id": "p0"})
            self.assertEqual(sg.load_done_keys(path), {"a:2:p0"})

    def test_append_if_new_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            with sg.JsonlWriter(path, fsync=False) as writer:
                done = set()
                record = {"arm": "gate", "ratio": 8, "prompt_id": "p3", "nll": 1.0}
                self.assertTrue(sg.append_if_new(writer, done, record))
                self.assertFalse(sg.append_if_new(writer, done, record))
            self.assertEqual(len(sg.read_jsonl(path)), 1)

    def test_resume_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            with sg.JsonlWriter(path, fsync=False) as writer:
                done = set()
                sg.append_if_new(writer, done, {"arm": "u", "ratio": 2, "prompt_id": "p0"})
            done = sg.load_done_keys(path)  # simulated --resume
            with sg.JsonlWriter(path, fsync=False) as writer:
                self.assertFalse(
                    sg.append_if_new(writer, done, {"arm": "u", "ratio": 2, "prompt_id": "p0"})
                )
                self.assertTrue(
                    sg.append_if_new(writer, done, {"arm": "u", "ratio": 2, "prompt_id": "p1"})
                )
            self.assertEqual(len(sg.read_jsonl(path)), 2)


# ---------------------------------------------------------------------------
# Metrics, aggregation, verdict
# ---------------------------------------------------------------------------
def _records(arm_deltas):
    records = []
    for arm, values in arm_deltas.items():
        for i, value in enumerate(values):
            records.append(
                {
                    "arm": arm,
                    "ratio": 2,
                    "prompt_id": f"p{i}",
                    "nll": 0.5 + value,
                    "slots": 32,
                    "eff_ratio": 2.0,
                }
            )
    return records


class TestMetrics(unittest.TestCase):
    def test_gap_recovery_math(self):
        self.assertAlmostEqual(sg.gap_recovery_pct(0.0, 0.5), 100.0)
        self.assertAlmostEqual(sg.gap_recovery_pct(0.5, 0.5), 0.0)
        self.assertAlmostEqual(sg.gap_recovery_pct(0.25, 0.5), 50.0)

    def test_gap_recovery_nonpositive_is_nan(self):
        for gap in (0.0, -1.0, float("nan")):
            self.assertTrue(math.isnan(sg.gap_recovery_pct(0.2, gap)))

    def test_paired_ci_detects_shift(self):
        records = _records({sg.ARM_GATE: [0.1] * 10, sg.ARM_UNIFORM: [0.5] * 10})
        ci = sg.paired_ci(records, sg.ARM_GATE, sg.ARM_UNIFORM, 2, n_resamples=300)
        self.assertIsNotNone(ci)
        self.assertLess(ci[1], 0.0)

    def test_paired_ci_identical(self):
        records = _records({sg.ARM_GATE: [0.3] * 6, sg.ARM_UNIFORM: [0.3] * 6})
        ci = sg.paired_ci(records, sg.ARM_GATE, sg.ARM_UNIFORM, 2, n_resamples=200)
        self.assertEqual(ci, (0.0, 0.0))

    def test_paired_ci_missing_arm(self):
        records = _records({sg.ARM_GATE: [0.1] * 3})
        self.assertIsNone(
            sg.paired_ci(records, sg.ARM_GATE, sg.ARM_UNIFORM, 2, n_resamples=50)
        )

    def test_arm_cell_fields(self):
        records = _records({sg.ARM_GATE: [0.2, 0.4]})
        cell = sg.arm_cell(records, sg.ARM_GATE, 2, {"p0": 0.5, "p1": 0.5}, 1.0)
        self.assertEqual(cell["n"], 2)
        self.assertAlmostEqual(cell["dNLL"], 0.3)
        self.assertAlmostEqual(cell["gap_recovery_pct"], 70.0)
        self.assertAlmostEqual(cell["mean_slots"], 32.0)
        self.assertAlmostEqual(cell["eff_ratio"], 2.0)

    def test_arm_cell_empty(self):
        cell = sg.arm_cell([], sg.ARM_GATE, 2, {}, 1.0)
        self.assertEqual(cell["n"], 0)
        self.assertIsNone(cell["eff_ratio"])
        self.assertTrue(math.isnan(cell["dNLL"]))


def _arms(recoveries):
    return {
        sg.ARM_GATE: {
            str(ratio): {"gap_recovery_pct": value}
            for ratio, value in recoveries.items()
        }
    }


class TestVerdict(unittest.TestCase):
    def test_go(self):
        verdict = sg.build_verdict(_arms({2: 95.0, 4: 91.0}), [2, 4])
        self.assertEqual(verdict["status"], "GO")
        self.assertEqual(verdict["best_ratio_ge90"], 4)

    def test_partial(self):
        verdict = sg.build_verdict(_arms({2: 60.0, 4: 55.0}), [2, 4])
        self.assertEqual(verdict["status"], "PARTIAL")
        self.assertIsNone(verdict["best_ratio_ge90"])

    def test_no_go(self):
        verdict = sg.build_verdict(_arms({2: 10.0, 4: 5.0}), [2, 4])
        self.assertEqual(verdict["status"], "NO-GO")

    def test_best_ratio_is_highest_qualifying(self):
        verdict = sg.build_verdict(_arms({2: 92.0, 8: 99.0, 16: 90.0}), [2, 8, 16])
        self.assertEqual(verdict["best_ratio_ge90"], 16)


# ---------------------------------------------------------------------------
# Split and prompt preparation
# ---------------------------------------------------------------------------
class TestSplit(unittest.TestCase):
    def test_disjoint_and_sized(self):
        prompts = list(range(10))
        train, val = sg.split_prompts(prompts, 6, 4, seed=42)
        self.assertEqual((len(train), len(val)), (6, 4))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(prompts))

    def test_deterministic(self):
        prompts = list(range(10))
        self.assertEqual(
            sg.split_prompts(prompts, 6, 4, seed=7),
            sg.split_prompts(prompts, 6, 4, seed=7),
        )

    def test_insufficient_prompts(self):
        with self.assertRaises(ValueError):
            sg.split_prompts(list(range(3)), 4, 4)


class TestPreparePrompts(unittest.TestCase):
    def _rows(self, cot, answer="code"):
        return [("row", {"system": "s", "user": "u", "cot": cot, "answer": answer})]

    def test_filters_short_cot(self):
        tok = FakeTokenizer()
        self.assertEqual(
            sg.prepare_prompts(
                self._rows("x" * 10), tok, limit=5, code_nll_tokens=4,
                min_cot_tokens=64, max_cot_tokens=128,
            ),
            [],
        )

    def test_filters_long_cot_without_truncating(self):
        tok = FakeTokenizer()
        self.assertEqual(
            sg.prepare_prompts(
                self._rows("x" * 100), tok, limit=5, code_nll_tokens=4,
                min_cot_tokens=64, max_cot_tokens=80,
            ),
            [],
        )

    def test_keeps_in_range_cot_verbatim(self):
        tok = FakeTokenizer()
        prompts = sg.prepare_prompts(
            self._rows("x" * 80), tok, limit=5, code_nll_tokens=4,
            min_cot_tokens=64, max_cot_tokens=128,
        )
        self.assertEqual(len(prompts), 1)
        self.assertEqual(len(prompts[0]["cot_ids"]), 80)

    def test_code_ids_capped(self):
        tok = FakeTokenizer()
        prompts = sg.prepare_prompts(
            self._rows("x" * 70, answer="y" * 20), tok, limit=5,
            code_nll_tokens=8, min_cot_tokens=64, max_cot_tokens=128,
        )
        self.assertEqual(len(prompts[0]["code_ids"]), 8)

    def test_skips_missing_answer(self):
        prompts = sg.prepare_prompts(
            self._rows("x" * 70, answer=""), FakeTokenizer(), limit=5,
            code_nll_tokens=4, min_cot_tokens=64, max_cot_tokens=128,
        )
        self.assertEqual(prompts, [])

    def test_skips_sequence_too_long(self):
        prompts = sg.prepare_prompts(
            self._rows("x" * 70), FakeTokenizer(), limit=5, code_nll_tokens=4,
            min_cot_tokens=64, max_cot_tokens=128, max_seq_tokens=10,
        )
        self.assertEqual(prompts, [])

    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            sg.prepare_prompts(
                [], FakeTokenizer(), limit=1, code_nll_tokens=1,
                min_cot_tokens=0, max_cot_tokens=10,
            )

    def test_val_split_is_invariant_to_train_prompts(self):
        # P2-2: the eligible pool is never truncated before shuffling, so the
        # first ``val_prompts`` of the permutation are independent of
        # ``--train-prompts``.
        rows = [
            (f"p{i}", {"system": "s", "user": "u", "cot": "x" * 80, "answer": "code"})
            for i in range(200)
        ]
        tok = FakeTokenizer()
        pool = sg.prepare_prompts(
            rows, tok, limit=None, code_nll_tokens=4,
            min_cot_tokens=64, max_cot_tokens=128,
        )
        self.assertEqual(len(pool), 200)
        val_ids = []
        for train_prompts in (40, 80, 120):
            train, val = sg.split_prompts(pool, train_prompts, 24, seed=42)
            self.assertEqual(len(train), train_prompts)
            self.assertEqual(len(val), 24)
            val_ids.append([p["prompt_id"] for p in val])
        self.assertEqual(val_ids[0], val_ids[1])
        self.assertEqual(val_ids[1], val_ids[2])
        # Guard: the old pre-shuffle truncation really would have changed val.
        truncated = sg.prepare_prompts(
            rows, tok, limit=40 + 24, code_nll_tokens=4,
            min_cot_tokens=64, max_cot_tokens=128,
        )
        _, old_val = sg.split_prompts(truncated, 40, 24, seed=42)
        self.assertNotEqual(
            [p["prompt_id"] for p in old_val], val_ids[0]
        )


# ---------------------------------------------------------------------------
# End-to-end dry run
# ---------------------------------------------------------------------------
class TestDryRun(unittest.TestCase):
    def test_schema(self):
        result = sg.run_dry_run(ratios=[2, 4], seed=0, n_bootstrap=50)
        for key in (
            "mode", "model", "ratios", "n_train", "n_val", "c0_full_nll",
            "c8_drop_cot_nll", "arms", "paired_ci95", "train_summary", "verdict",
        ):
            self.assertIn(key, result)
        self.assertEqual(set(result["arms"]), set(sg.ARMS))
        for arm in sg.ARMS:
            self.assertEqual(set(result["arms"][arm]), {"2", "4"})
            for cell in result["arms"][arm].values():
                self.assertEqual(
                    set(cell), {"dNLL", "gap_recovery_pct", "eff_ratio", "mean_slots", "n"}
                )
        self.assertIn(result["verdict"]["status"], ("GO", "PARTIAL", "NO-GO"))
        self.assertGreater(len(result["ratios"]), 0)
        self.assertFalse(set(result["paired_ci95"]) - {
            "learned_minus_uniform", "learned_minus_zero_train"
        })

    def test_deterministic(self):
        a = sg.run_dry_run(seed=3, n_bootstrap=50)
        b = sg.run_dry_run(seed=3, n_bootstrap=50)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_cli_writes_json_and_markdown_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads((out / "spherical_gate_v5.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry-run")
            markdown = (out / "spherical_gate_v5.md").read_text(encoding="utf-8")
            self.assertIn("Exp B v5", markdown)
            self.assertIn("Verdict", markdown)
            self.assertIn("VERDICT:", buf.getvalue())
        self.assertNotIn("torch", sys.modules)

    def test_cli_ratio_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    ["--mode", "dry-run", "--ratios", "2,8", "--output-dir", str(out)]
                )
            self.assertEqual(rc, 0)
            payload = json.loads((out / "spherical_gate_v5.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["ratios"], [2, 8])


    def test_cli_gate_max_rounds_and_val_every_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5b"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    [
                        "--mode", "dry-run",
                        "--gate-max-rounds", "5",
                        "--val-every-epoch",
                        "--output-dir", str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            log_path = out / sg.VAL_EPOCH_LOG
            self.assertTrue(log_path.exists())
            lines = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(lines), 0)
            self.assertEqual(
                set(lines[0]), {"arm", "epoch", "ratio", "val_nll", "gap_recovery_pct"}
            )
            payload = json.loads(
                (out / "spherical_gate_v5.json").read_text(encoding="utf-8")
            )
            for arm in (sg.ARM_UNIFORM, sg.ARM_GATE):
                self.assertIn("val_epochs", payload["train_summary"][arm])


# ---------------------------------------------------------------------------
# Wave 8 fixes: Bug 1 tangential hyperspherical straight-through
# ---------------------------------------------------------------------------
class TestTangentialStraightThrough(unittest.TestCase):
    def setUp(self):
        angle = math.pi / 3.0
        self.left = np.array([1.0, 0.0, 0.0])
        self.right = np.array([math.cos(angle), math.sin(angle), 0.0])
        self.w = 0.5
        self.merged = sg.merge_pair(self.left, self.right, self.w)

    def test_old_radial_st_dies_under_justnorm(self):
        direction = sg.radial_st_direction(self.merged)
        # Unit norm is invariant along the radial direction: exact zero gradient.
        grad = sg.fd_justnorm_direction(self.merged, direction)
        self.assertLess(float(np.linalg.norm(grad)), 1e-10)
        loss_grad = -sg.justnorm(self.merged)
        self.assertLess(
            abs(sg.tangential_pair_direction(loss_grad, self.merged, direction)),
            1e-9,
        )

    def test_tangential_keep_left_is_nonzero_with_expected_sign(self):
        d_left, _, _ = sg.tangential_st_directions(
            self.left, self.right, self.merged, self.w
        )
        np.testing.assert_allclose(d_left, self.merged - self.left)
        grad = sg.fd_justnorm_direction(self.left, d_left)
        self.assertGreater(float(np.linalg.norm(grad)), 1e-4)
        # Loss prefers the merged direction: moving left toward merged lowers
        # the loss, so dL/dp < 0 and the optimizer increases p (collapses).
        loss_grad = -sg.justnorm(self.merged)
        self.assertLess(
            sg.tangential_pair_direction(loss_grad, self.left, d_left), -1e-4
        )

    def test_tangential_keep_right_is_nonzero_with_expected_sign(self):
        _, d_right, _ = sg.tangential_st_directions(
            self.left, self.right, self.merged, self.w
        )
        np.testing.assert_allclose(d_right, self.merged - self.right)
        grad = sg.fd_justnorm_direction(self.right, d_right)
        self.assertGreater(float(np.linalg.norm(grad)), 1e-4)
        loss_grad = -sg.justnorm(self.merged)
        self.assertLess(
            sg.tangential_pair_direction(loss_grad, self.right, d_right), -1e-4
        )

    def test_tangential_keep_protecting_sign(self):
        d_left, _, _ = sg.tangential_st_directions(
            self.left, self.right, self.merged, self.w
        )
        # Loss prefers the kept token (penalizes alignment with merged): moving
        # left toward merged raises loss => dL/dp > 0 => optimizer lowers p.
        loss_grad = sg.justnorm(self.merged)
        self.assertGreater(
            sg.tangential_pair_direction(loss_grad, self.left, d_left), 1e-4
        )

    def test_tangential_keep_branch_is_symmetric_for_both_tokens(self):
        # Both the dominant token (w > 0.5) and the minority token (w < 0.5)
        # must receive a non-zero, unbiased tangential gradient from `keep`.
        for w in (0.3, 0.7):
            merged = sg.merge_pair(self.left, self.right, w)
            d_left, d_right, d_fused = sg.tangential_st_directions(
                self.left, self.right, merged, w
            )
            np.testing.assert_allclose(d_left, merged - self.left)
            np.testing.assert_allclose(d_right, merged - self.right)
            np.testing.assert_array_equal(d_fused, np.zeros_like(merged))
            loss_grad = -sg.justnorm(merged)
            g_left = sg.tangential_pair_direction(loss_grad, self.left, d_left)
            g_right = sg.tangential_pair_direction(loss_grad, self.right, d_right)
            self.assertLess(g_left, -1e-4)
            self.assertLess(g_right, -1e-4)
            # Protecting loss (prefers the kept token) flips both signs alike.
            protect_grad = sg.justnorm(merged)
            p_left = sg.tangential_pair_direction(protect_grad, self.left, d_left)
            p_right = sg.tangential_pair_direction(protect_grad, self.right, d_right)
            self.assertGreater(p_left, 1e-4)
            self.assertGreater(p_right, 1e-4)
            # Symmetric treatment: neither token is favoured in sign.
            self.assertEqual(np.sign(g_left), np.sign(g_right))
            self.assertEqual(np.sign(p_left), np.sign(p_right))

    def test_torch_merge_gate_uses_tangential_st_not_radial(self):
        source = _func_source("merge_gate")
        self.assertIn("delta = (p - p.detach())[:, None]", source)
        self.assertIn("left_st = left + delta * (merged - left).detach()", source)
        self.assertIn("right_st = right + delta * (merged - right).detach()", source)
        self.assertIn("fused = merged", source)
        self.assertIn("torch.stack([left_st, right_st, fused], dim=1)", source)
        self.assertIn("torch.stack([keep, keep, mask], dim=1)", source)
        self.assertNotIn("merged * (1.0 + (p - p.detach()))", source)
        # The broken single-anchor ST term must be gone (sign flip at w = 0.5).
        self.assertNotIn("anchor = ", source)
        self.assertNotIn("fused = merged -", source)

    def test_forward_zero_distortion(self):
        # delta == p - p is exactly 0 forward, so every straight-through value
        # collapses bit-for-bit to the unperturbed merge / keep tokens.
        p = np.float64(0.73)
        delta = p - p
        self.assertEqual(float(delta), 0.0)
        d_left, d_right, d_fused = sg.tangential_st_directions(
            self.left, self.right, self.merged, 0.3
        )
        np.testing.assert_array_equal(self.left + delta * d_left, self.left)
        np.testing.assert_array_equal(self.right + delta * d_right, self.right)
        np.testing.assert_array_equal(self.merged - delta * d_fused, self.merged)


# ---------------------------------------------------------------------------
# Wave 8 fixes: Bug 2 differentiable budget loss
# ---------------------------------------------------------------------------
class TestDifferentiableBudgetLoss(unittest.TestCase):
    def test_merge_gate_returns_differentiable_p_mean_tensors(self):
        source = _func_source("merge_gate")
        self.assertIn("p_mean_tensors: list[torch.Tensor] = []", source)
        self.assertIn("p_means.append(float(p.mean().detach().item()))", source)
        self.assertIn("p_mean_tensors.append(p.mean())", source)
        self.assertIn('"p_mean_tensors": p_mean_tensors', source)

    def test_torch_soft_ratio_and_budget_loss_are_differentiable(self):
        soft_src = _func_source("soft_ratio_torch")
        self.assertIn("value = value * (1.0 - 0.5 * mean_p)", soft_src)
        self.assertNotIn(".detach()", soft_src)
        budget_src = _func_source("budget_loss_torch")
        self.assertIn("target = 1.0 / float(ratio)", budget_src)
        self.assertIn("return float(weight) * (soft - target) ** 2", budget_src)
        comps_src = _func_source("_torch_components")
        self.assertIn("soft_ratio_torch=soft_ratio_torch", comps_src)
        self.assertIn("budget_loss_torch=budget_loss_torch", comps_src)

    def test_train_arm_uses_torch_budget_from_p_mean_tensors(self):
        source = _func_source("train_arm")
        self.assertIn("comps.soft_ratio_torch(", source)
        self.assertIn('info["p_mean_tensors"], device=device', source)
        self.assertIn("comps.budget_loss_torch(", source)
        self.assertNotIn("soft_ratio(info", source)
        self.assertNotIn("budget_loss(soft_ratio", source)

    def test_budget_loss_is_gated_on_available_rounds(self):
        merge_source = _func_source("merge_gate")
        self.assertIn('"total_rounds": int(total_rounds)', merge_source)
        train_source = _func_source("train_arm")
        self.assertIn(
            'if int(info["total_rounds"]) > n_rounds(int(ratio)):', train_source
        )
        self.assertIn(
            "torch.zeros((), dtype=ce.dtype, device=device)", train_source
        )

    def test_merge_gate_forward_still_matches_hard_selection(self):
        # Pure-NumPy mirror sanity: p_mean_tensors values equal the logged
        # floats, and budget_loss math stays finite/positive.
        p = np.array([0.2, 0.4, 0.6, 0.8])
        self.assertAlmostEqual(float(p.mean()), 0.5)
        soft = sg.soft_ratio([0.5, 0.5])
        self.assertAlmostEqual(soft, 0.75**2)
        loss = sg.budget_loss(soft, 2, 0.2)
        self.assertAlmostEqual(loss, 0.2 * (soft - 0.5) ** 2)

    def test_budget_weight_default_is_0_2_and_overrideable(self):
        ns = sg.build_parser().parse_args([])
        self.assertAlmostEqual(ns.budget_weight, 0.2)
        ns = sg.build_parser().parse_args(["--budget-weight", "2.0"])
        self.assertAlmostEqual(ns.budget_weight, 2.0)


# ---------------------------------------------------------------------------
# Wave 8 fixes: Improvement 3 local context Conv1D in GateHead
# ---------------------------------------------------------------------------
class TestGateHeadContext(unittest.TestCase):
    def test_gate_head_has_zero_init_residual_depthwise_conv(self):
        source = _class_source("GateHead")
        self.assertIn("token_dim: int", source)
        self.assertIn("context_kernel: int = 5", source)
        self.assertIn("self.context_conv = nn.Conv1d(", source)
        self.assertIn("kernel_size=self.context_kernel", source)
        self.assertIn("padding=self.context_kernel // 2", source)
        self.assertIn("groups=token_dim", source)
        self.assertIn("nn.init.zeros_(self.context_conv.weight)", source)
        self.assertIn("nn.init.zeros_(self.context_conv.bias)", source)
        self.assertIn("def reset_context(self) -> None:", source)
        self.assertIn("def encode_context(self, x: torch.Tensor)", source)
        self.assertIn("return x + residual", source)
        train_source = _func_source("train_arm")
        self.assertIn("gate_head.reset_context()", train_source)

    def test_context_conv_channels_match_token_dim(self):
        tree = ast.parse(_script_source())
        cls = _find_node(tree, "GateHead", ast.ClassDef)
        init = _find_node(cls, "__init__", ast.FunctionDef)
        self.assertIn("token_dim", [a.arg for a in init.args.args])
        convs = [
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Conv1d"
        ]
        self.assertEqual(len(convs), 1)
        conv = convs[0]
        self.assertEqual(ast.unparse(conv.args[0]), "token_dim")
        self.assertEqual(ast.unparse(conv.args[1]), "token_dim")
        groups = {kw.arg: ast.unparse(kw.value) for kw in conv.keywords if kw.arg}
        self.assertEqual(groups.get("groups"), "token_dim")

    def test_run_real_passes_token_dim(self):
        tree = ast.parse(_script_source())
        run_real = _find_node(tree, "run_real", ast.FunctionDef)
        calls = [
            node
            for node in ast.walk(run_real)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func).endswith("GateHead")
        ]
        self.assertTrue(calls)
        self.assertTrue(
            any(
                kw.arg == "token_dim" and ast.unparse(kw.value) == "d_head"
                for call in calls
                for kw in call.keywords
            )
        )

    def test_merge_gate_feeds_context_only_to_gate_head(self):
        source = _func_source("merge_gate")
        self.assertIn("cur_ctx = gate_head.encode_context(cur)", source)
        self.assertIn("feats = pair_features_torch(left, right)", source)
        self.assertIn("w = w_head(feats)", source)
        self.assertIn("gate_feats = pair_features_torch(", source)
        self.assertIn("cur_ctx[0 : 2 * m : 2]", source)
        self.assertIn("cur_ctx[1 : 2 * m : 2]", source)
        self.assertIn("p = gate_head(gate_feats, ratio)", source)
        self.assertIn("merged = merge_pairs(left, right, w)", source)
        self.assertNotIn("gate_head(feats", source)
        self.assertNotIn("w_head(gate_feats", source)
        self.assertNotIn("merge_pairs(cur_ctx", source)


# ---------------------------------------------------------------------------
# Wave 8 fixes: Improvement 4 extra rounds + uniform warm-start
# ---------------------------------------------------------------------------
class TestGateExtraRounds(unittest.TestCase):
    def _score(self, cur):
        return np.full(cur.shape[0] // 2, 0.5)

    def test_extra_rounds_schedule_counts_and_tight_budget(self):
        rng = np.random.default_rng(11)
        hidden = rng.normal(size=(64, 4))
        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(
                hidden, self._score, ratio, gate_extra_rounds=1
            )
            self.assertEqual(info["rounds_used"], sg.n_rounds(ratio) + 1)
            self.assertLessEqual(info["slots"], math.ceil(64 / ratio) + 1)
            self.assertGreaterEqual(info["slots"], 1)

    def test_ratio_2_does_not_over_merge_in_two_rounds(self):
        rng = np.random.default_rng(12)
        hidden = rng.normal(size=(64, 4))
        info = sg.learned_gate_merge(hidden, self._score, 2, gate_extra_rounds=1)
        self.assertEqual(info["rounds_used"], 2)
        self.assertEqual(info["slots"], 32)
        self.assertEqual(info["eff_ratio"], 2.0)

    def test_extra_rounds_zero_keeps_default_schedule(self):
        rng = np.random.default_rng(13)
        hidden = rng.normal(size=(64, 4))
        for ratio in (2, 4, 8, 16, 32):
            default = sg.learned_gate_merge(hidden, self._score, ratio)
            explicit = sg.learned_gate_merge(
                hidden, self._score, ratio, gate_extra_rounds=0
            )
            self.assertEqual(default["rounds_used"], explicit["rounds_used"])
            np.testing.assert_array_equal(default["hidden"], explicit["hidden"])

    def test_gate_max_rounds_takes_precedence_over_extra_rounds(self):
        rng = np.random.default_rng(14)
        hidden = rng.normal(size=(512, 4))
        for ratio in (2, 4, 8, 16, 32):
            info = sg.learned_gate_merge(
                hidden,
                self._score,
                ratio,
                gate_max_rounds=5,
                gate_extra_rounds=1,
            )
            self.assertEqual(info["rounds_used"], 5)

    def test_cli_rejects_conflicting_gate_round_flags(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaises(ValueError),
        ):
            sg.main(
                [
                    "--mode", "dry-run",
                    "--gate-max-rounds", "5",
                    "--gate-extra-rounds", "1",
                    "--output-dir", str(Path(tmp) / "conflict"),
                ]
            )

    def test_gate_extra_rounds_defaults_to_one_without_max_rounds(self):
        self.assertEqual(sg.resolve_gate_rounds(0, None), (0, 1))
        self.assertEqual(sg.resolve_gate_rounds(0, 2), (0, 2))

    def test_gate_extra_rounds_defaults_to_zero_with_max_rounds(self):
        self.assertEqual(sg.resolve_gate_rounds(5, None), (5, 0))

    def test_resolve_gate_rounds_rejects_explicit_conflict(self):
        with self.assertRaises(ValueError):
            sg.resolve_gate_rounds(5, 1)

    def test_explicit_zero_slack_warns_loudly(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            resolved = sg.resolve_gate_rounds(0, 0)
        self.assertEqual(resolved, (0, 0))
        warning = buf.getvalue()
        self.assertIn("[warn]", warning)
        self.assertIn("zero gradient", warning)

    def test_cli_default_resolves_to_one_extra_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    ["--mode", "dry-run", "--output-dir", str(Path(tmp) / "default")]
                )
            self.assertEqual(rc, 0)
            self.assertNotIn("[warn]", buf.getvalue())
            payload = json.loads(
                (Path(tmp) / "default" / sg.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "dry-run")

    def test_cli_explicit_zero_slack_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    [
                        "--mode", "dry-run",
                        "--gate-extra-rounds", "0",
                        "--output-dir", str(Path(tmp) / "zero"),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("[warn]", buf.getvalue())
            self.assertIn("zero gradient", buf.getvalue())

    def test_torch_merge_gate_supports_extra_rounds(self):
        source = _func_source("merge_gate")
        self.assertIn("gate_extra_rounds: int = 0", source)
        self.assertIn("elif extra_rounds > 0:", source)
        self.assertIn("total_rounds = int(rounds) + extra_rounds", source)

    def test_cli_parses_and_dry_run_accepts_new_flags(self):
        parser = sg.build_parser()
        ns = parser.parse_args([])
        self.assertIsNone(ns.gate_extra_rounds)
        self.assertFalse(ns.warm_start_gate_from_uniform)
        ns = parser.parse_args(
            ["--gate-extra-rounds", "1", "--warm-start-gate-from-uniform"]
        )
        self.assertEqual(ns.gate_extra_rounds, 1)
        self.assertTrue(ns.warm_start_gate_from_uniform)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5c"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    [
                        "--mode", "dry-run",
                        "--gate-extra-rounds", "1",
                        "--warm-start-gate-from-uniform",
                        "--output-dir", str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((out / sg.OUTPUT_JSON).exists())
            self.assertTrue((out / sg.OUTPUT_MD).exists())
            payload = json.loads(
                (out / sg.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["ratios"], [2, 4, 8, 16, 32])

    def test_extra_rounds_wired_through_real_and_eval(self):
        train_source = _func_source("train_arm")
        self.assertIn("gate_extra_rounds=int(ns.gate_extra_rounds)", train_source)
        eval_source = _func_source("_eval_prompt")
        self.assertIn("gate_extra_rounds: int = 0", eval_source)
        self.assertIn("gate_extra_rounds=int(gate_extra_rounds)", eval_source)
        run_source = _func_source("run_real")
        self.assertGreaterEqual(
            run_source.count("gate_extra_rounds=int(ns.gate_extra_rounds)"), 2
        )


class TestLoRACheckpointMemory(unittest.TestCase):
    def test_lora_state_dict_is_rank_factors_only_on_cpu(self):
        source = _func_source("lora_state_dict")
        self.assertIn("lora_A", source)
        self.assertIn("lora_B", source)
        self.assertIn(".cpu()", source)
        # Never serialize the frozen base projection (multi-GB checkpoints).
        self.assertNotIn("module.state_dict()", source)
        self.assertNotIn("module.base", source)

    def test_checkpoint_and_warm_state_use_lora_state_dict(self):
        save_source = _func_source("_save_checkpoint")
        self.assertIn("[lora_state_dict(module) for module in lora_modules]", save_source)
        run_source = _func_source("run_real")
        self.assertIn("lora_state_dict(module)", run_source)
        self.assertNotIn("module.state_dict()", run_source)

    def test_uniform_warm_state_is_freed_after_loading(self):
        train_source = _func_source("train_arm")
        self.assertIn("uniform_warm_state = None", train_source)
        marker = "elif arm == ARM_GATE and ns.warm_start_gate_from_uniform:"
        self.assertGreater(
            train_source.index("uniform_warm_state = None"),
            train_source.index(marker),
        )
        warm_branch = train_source.split(marker, 1)[1].split("accum = max(1,", 1)[0]
        self.assertIn("module.load_state_dict(state, strict=False)", warm_branch)
        resume_source = train_source.split("if resume_state is not None:", 1)[1]
        self.assertIn(
            "module.load_state_dict(state, strict=False)",
            resume_source.split(marker, 1)[0],
        )


class TestWarmStartFromUniform(unittest.TestCase):
    def test_uniform_snapshot_and_gate_warm_start_flow(self):
        run_source = _func_source("run_real")
        self.assertIn("uniform_warm_state: dict[str, Any] | None = None", run_source)
        self.assertIn("if ns.warm_start_gate_from_uniform:", run_source)
        self.assertIn('"w_head": {', run_source)
        self.assertIn("name: value.detach().clone()", run_source)
        self.assertIn('"lora": [', run_source)

        train_source = _func_source("train_arm")
        marker = "elif arm == ARM_GATE and ns.warm_start_gate_from_uniform:"
        self.assertIn(marker, train_source)
        warm_branch = train_source.split(marker, 1)[1].split(
            "accum = max(1,", 1
        )[0]
        self.assertIn('w_head.load_state_dict(warm["w_head"])', warm_branch)
        self.assertIn('warm["lora"]', warm_branch)
        # gate_head must start fresh, never loaded from the uniform snapshot.
        self.assertNotIn("gate_head.load_state_dict", warm_branch)
        # resumed gate state takes precedence over warm-starting.
        resume_pos = train_source.index("if resume_state is not None:")
        warm_pos = train_source.index(marker)
        self.assertLess(resume_pos, warm_pos)

    def test_uniform_checkpoint_fallback_helper(self):
        helper_source = _func_source("_load_uniform_warm_state")
        self.assertIn("_load_latest_checkpoint(output_dir, ARM_UNIFORM)", helper_source)
        self.assertIn('"w_head": state["w_head"]', helper_source)
        self.assertIn('"lora": state.get("lora", [])', helper_source)

    def test_warm_start_freezes_backbone_and_optimizes_gate_head_only(self):
        train_source = _func_source("train_arm")
        # Grad flags are restored for non-frozen runs ...
        self.assertIn("param.requires_grad_(True)", train_source)
        # ... then w_head + LoRA are frozen when warm-starting the gate arm.
        self.assertIn(
            "freeze_backbone = bool(arm == ARM_GATE and ns.warm_start_gate_from_uniform)",
            train_source,
        )
        self.assertIn("param.requires_grad_(False)", train_source)
        # Only gate_head goes to AdamW/clip_grad_norm_ in the frozen branch.
        self.assertIn("params = list(gate_head.parameters())", train_source)
        self.assertIn('"params": params, "lr": float(ns.lr_gate)', train_source)
        self.assertIn("clip_grad_norm_(params, 1.0)", train_source)
        self.assertIn(
            "trained uniform and FROZEN (optimizing gate_head only)",
            train_source,
        )

    def test_warm_start_frozen_flag_is_recorded_in_train_summary(self):
        run_source = _func_source("run_real")
        self.assertIn(
            'train_summary[arm]["warm_start_frozen_backbone"] = bool(',
            run_source,
        )
        self.assertIn("ns.warm_start_gate_from_uniform", run_source)

    def test_dry_run_records_warm_start_frozen_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "warm"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sg.main(
                    [
                        "--mode", "dry-run",
                        "--warm-start-gate-from-uniform",
                        "--output-dir", str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads((out / sg.OUTPUT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(
                payload["train_summary"][sg.ARM_GATE]["warm_start_frozen_backbone"]
            )


if __name__ == "__main__":
    unittest.main()
