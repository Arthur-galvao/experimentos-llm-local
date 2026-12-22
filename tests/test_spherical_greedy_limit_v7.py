"""Exp B v7: CPU-only unit tests for eval_spherical_greedy_limit_v7 (no torch).

Covers:
  - exact slot budgets ``B = min(L, max(1, L - round(f L)))`` for all 11
    fractions (``10%`` .. ``93.75%`` / ``16:1``) and edge lengths ``2, 5, 17, 100``
  - the ``O(L log L)`` heap greedy merge against a brute-force ``O(L^2)``
    reference: identical merge sequence, vectors, masses and positions for both
    the spherical-merge and pure-drop modes (including all-identical tie cases)
  - strict monotonicity of preserved ``pos`` (``head < cot < tail``) for all four
    arms and a bit-identical tail to ``C0``; dense renumbering for the ablation
  - arm semantics: drop keeps survivors verbatim, mass merges on the sphere,
    uniform blocks are spherical means with span-center positions
  - speed: ``L = 4096`` full snapshot across all 11 fractions < 1.0 s per mode
  - val-first split invariance against v6 (``seed=42``, the exact same 40 prompts)
  - Pareto knees at ``99 / 97 / 95 / 90 / 80%`` and verdict levels
  - incremental JSONL persistence / ``--resume`` de-duplication
  - end-to-end ``--mode dry-run`` CLI writing JSON, Markdown and records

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
import time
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


v6 = _load(
    "train_eval_spherical_pareto_v6",
    Path("scripts") / "train_eval_spherical_pareto_v6.py",
)
v7 = _load(
    "eval_spherical_greedy_limit_v7",
    Path("scripts") / "eval_spherical_greedy_limit_v7.py",
)

FRACTIONS = tuple(v6.parse_fractions(v7.DEFAULT_FRACTIONS))
LENGTHS = (2, 5, 17, 100)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def brute_force_snapshot(cot, slots, mode="mass"):
    """Independent O(L^2) scan sharing the exact merge arithmetic."""
    arr = np.asarray(cot, dtype=np.float64)
    unit_v = [unit(row) for row in arr]
    rho = [float(np.linalg.norm(row)) for row in arr]
    vec = [row.copy() for row in arr]
    mass = [1.0] * arr.shape[0]
    pos = [float(i) for i in range(arr.shape[0])]
    min_cos = float("nan")
    while len(vec) > int(slots):
        best_k = -1
        best_c = -math.inf
        for k in range(len(vec) - 1):
            c = float(np.clip(unit_v[k] @ unit_v[k + 1], -1.0, 1.0))
            if c > best_c:  # ascending scan keeps the smallest index on ties
                best_c = c
                best_k = k
        k = best_k
        min_cos = best_c if not math.isfinite(min_cos) else min(min_cos, best_c)
        total = mass[k] + mass[k + 1]
        if mode == "mass":
            direction = mass[k] * unit_v[k] + mass[k + 1] * unit_v[k + 1]
            norm = float(np.linalg.norm(direction))
            if norm < v7.EPS:
                direction = unit_v[k].copy()
                norm = 1.0
            unit_v[k] = direction / norm
            rho[k] = (mass[k] * rho[k] + mass[k + 1] * rho[k + 1]) / total
            vec[k] = unit_v[k] * rho[k]
            pos[k] = (mass[k] * pos[k] + mass[k + 1] * pos[k + 1]) / total
        else:
            keep = k if mass[k] >= mass[k + 1] else k + 1
            if keep != k:
                unit_v[k] = unit_v[k + 1].copy()
                rho[k] = rho[k + 1]
                vec[k] = vec[k + 1].copy()
                pos[k] = pos[k + 1]
        mass[k] = total
        for store in (unit_v, rho, vec, mass, pos):
            del store[k + 1]
    return {
        "vec": np.stack(vec),
        "pos": np.asarray(pos),
        "mass": np.asarray(mass),
        "min_merged_cos": min_cos,
    }


# ---------------------------------------------------------------------------
# Slot budgets
# ---------------------------------------------------------------------------
class TestSlotBudget(unittest.TestCase):
    def test_exact_formula_across_fractions(self):
        for length in LENGTHS:
            for fraction in FRACTIONS:
                expected = max(1, min(length, length - round(fraction * length)))
                self.assertEqual(
                    v7.target_slots(length, fraction), expected, (length, fraction)
                )

    def test_ratio_landmarks(self):
        self.assertEqual(v7.target_slots(160, 0.50), 80)  # 2:1
        self.assertEqual(v7.target_slots(160, 0.75), 40)  # 4:1
        self.assertEqual(v7.target_slots(160, 0.875), 20)  # 8:1
        self.assertEqual(v7.target_slots(160, 0.9375), 10)  # 16:1

    def test_monotone_non_increasing(self):
        for length in LENGTHS:
            slots = [v7.target_slots(length, f) for f in FRACTIONS]
            self.assertTrue(
                all(a >= b for a, b in itertools.pairwise(slots)), length
            )
            self.assertTrue(all(1 <= b <= length for b in slots))

    def test_edges(self):
        self.assertEqual(v7.target_slots(100, 0.0), 100)
        self.assertEqual(v7.target_slots(100, 1.0), 1)
        self.assertEqual(v7.target_slots(2, 0.9375), 1)
        self.assertEqual(v7.slots_table(100, [0.10, 0.50]), {0.10: 90, 0.50: 50})
        with self.assertRaises(ValueError):
            v7.target_slots(0, 0.5)
        with self.assertRaises(ValueError):
            v7.target_slots(10, 1.5)


# ---------------------------------------------------------------------------
# Heap greedy == brute force
# ---------------------------------------------------------------------------
class TestGreedyEquivalence(unittest.TestCase):
    def _check(self, cot, targets, mode):
        snaps = v7.greedy_snapshots(cot, targets, mode=mode)
        for slots in targets:
            ref = brute_force_snapshot(cot, slots, mode=mode)
            got = snaps[slots]
            np.testing.assert_allclose(got["vec"], ref["vec"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(got["pos"], ref["pos"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(got["mass"], ref["mass"], rtol=0, atol=1e-12)
            if math.isfinite(ref["min_merged_cos"]):
                self.assertAlmostEqual(
                    got["min_merged_cos"], ref["min_merged_cos"], places=12
                )

    def test_random_matches_brute_force(self):
        for seed in (0, 1, 2):
            cot = np.random.default_rng(seed).normal(size=(20, 7))
            targets = (19, 15, 10, 5, 1)
            for mode in ("mass", "drop"):
                self._check(cot, targets, mode)

    def test_identical_rows_tie_break_left(self):
        cot = np.tile(np.array([1.0, 2.0, 3.0]), (12, 1))
        snap = v7.greedy_snapshots(cot, [11], mode="mass")[11]
        # The leftmost pair merges first: its span center sits at 0.5.
        self.assertAlmostEqual(float(snap["pos"][0]), 0.5)
        self.assertEqual(snap["vec"].shape, (11, 3))
        for mode in ("mass", "drop"):
            self._check(cot, (11, 8, 4, 1), mode)

    def test_target_keys_and_shapes(self):
        cot = np.random.default_rng(4).normal(size=(30, 5))
        targets = [v7.target_slots(30, f) for f in FRACTIONS]
        snaps = v7.greedy_snapshots(cot, targets, mode="mass")
        self.assertEqual(set(snaps), set(targets))
        for slots, snap in snaps.items():
            self.assertEqual(snap["vec"].shape, (slots, 5))
            self.assertEqual(snap["pos"].size, slots)
            self.assertTrue(np.all(np.diff(snap["pos"]) > 0))

    def test_invalid_inputs(self):
        cot = np.ones((4, 3))
        with self.assertRaises(ValueError):
            v7.greedy_snapshots(cot, [0])
        with self.assertRaises(ValueError):
            v7.greedy_snapshots(cot, [5])
        with self.assertRaises(ValueError):
            v7.greedy_snapshots(cot, [2], mode="bogus")
        with self.assertRaises(ValueError):
            v7.greedy_snapshots(np.zeros((3, 3)), [2])


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------
class TestPositions(unittest.TestCase):
    def test_strict_monotonic_and_tail(self):
        rng = np.random.default_rng(5)
        head_len, tail_len = 5, 3
        for length in LENGTHS:
            cot = rng.normal(size=(length, 6))
            for fraction in FRACTIONS:
                for arm in v7.ARMS:
                    plan = v7.compress(
                        cot, fraction, arm, head_len=head_len, tail_len=tail_len
                    )
                    pos = plan["pos"]
                    self.assertEqual(pos.size, head_len + plan["slots"] + tail_len)
                    self.assertTrue(np.all(np.diff(pos) > 0), (length, arm))
                    np.testing.assert_array_equal(pos[:head_len], np.arange(head_len))
                    cot_pos = pos[head_len : head_len + plan["slots"]]
                    if arm == v7.ARM_UNIFORM_RENUMBERED:
                        np.testing.assert_array_equal(
                            pos, np.arange(head_len + plan["slots"] + tail_len)
                        )
                    else:
                        self.assertGreaterEqual(float(cot_pos[0]), head_len)
                        self.assertLess(float(cot_pos[-1]), head_len + length)
                        np.testing.assert_array_equal(
                            pos[-tail_len:],
                            np.arange(
                                head_len + length,
                                head_len + length + tail_len,
                            ),
                        )

    def test_assemble_rejects_bad_cot_positions(self):
        with self.assertRaises(ValueError):
            v7.assemble_positions(4, 10, [3.0], 0)
        with self.assertRaises(ValueError):
            v7.assemble_positions(4, 10, [4.0, 100.0], 0)
        with self.assertRaises(ValueError):
            v7.assemble_positions(0, 10, [2.0, 2.0], 0)

    def test_renumbered_is_dense(self):
        np.testing.assert_array_equal(
            v7.assemble_positions(3, 10, [3.5, 7.5], 4, renumber=True),
            np.arange(3 + 2 + 4),
        )


# ---------------------------------------------------------------------------
# Arm semantics
# ---------------------------------------------------------------------------
class TestArmSemantics(unittest.TestCase):
    def setUp(self):
        self.cot = np.random.default_rng(6).normal(size=(24, 8))

    def test_drop_preserves_survivors_verbatim(self):
        for fraction in FRACTIONS:
            plan = v7.compress(
                self.cot, fraction, v7.ARM_GREEDY_DROP, head_len=0, tail_len=0
            )
            for row, pos in zip(plan["vec"], plan["pos"]):
                idx = round(float(pos))
                np.testing.assert_array_equal(row, self.cot[idx])

    def test_mass_merges_on_the_sphere(self):
        # One slot keeps the mean norm exactly and a unit direction.
        one = v7.compress(self.cot, 1.0, v7.ARM_GREEDY_MASS, head_len=0, tail_len=0)
        expected_rho = float(np.linalg.norm(self.cot, axis=1).mean())
        self.assertAlmostEqual(
            float(np.linalg.norm(one["vec"][0])), expected_rho, places=12
        )
        self.assertAlmostEqual(float(np.linalg.norm(unit(one["vec"][0]))), 1.0)
        # Merging two identical vectors is the identity on the sphere.
        row = np.array([1.0, 2.0, -3.0, 0.5])
        pair = np.stack([row, row])
        snap = v7.greedy_snapshots(pair, [1], mode="mass")[1]
        np.testing.assert_allclose(snap["vec"][0], row, atol=1e-12)
        self.assertAlmostEqual(float(snap["pos"][0]), 0.5)
        # The mass arm genuinely averages: its output is not a surviving token.
        plan = v7.compress(
            self.cot, 0.9375, v7.ARM_GREEDY_MASS, head_len=0, tail_len=0
        )
        for row in plan["vec"]:
            self.assertFalse(
                any(np.array_equal(row, original) for original in self.cot)
            )

    def test_mass_at_zero_fraction_is_identity(self):
        plan = v7.compress(self.cot, 0.0, v7.ARM_GREEDY_MASS, head_len=0, tail_len=0)
        np.testing.assert_array_equal(plan["vec"], self.cot)
        np.testing.assert_array_equal(plan["pos"], np.arange(24))

    def test_uniform_blocks_are_spherical_means(self):
        slots = 7
        snap = v7.uniform_compress(self.cot, slots, head_len=3)
        blocks = v7.uniform_block_indices(24, slots)
        units = self.cot / np.linalg.norm(self.cot, axis=1, keepdims=True)
        rho = np.linalg.norm(self.cot, axis=1)
        for b, idx in enumerate(blocks):
            expected = unit(units[idx].sum(axis=0)) * float(rho[idx].mean())
            np.testing.assert_allclose(snap["vec"][b], expected, atol=1e-12)
            self.assertAlmostEqual(float(snap["pos"][b]), 3 + float(idx.mean()))

    def test_uniform_renumbered_reuses_vectors(self):
        for fraction in FRACTIONS:
            pres = v7.compress(
                self.cot, fraction, v7.ARM_UNIFORM_PRESERVED, head_len=4, tail_len=2
            )
            renum = v7.compress(
                self.cot, fraction, v7.ARM_UNIFORM_RENUMBERED, head_len=4, tail_len=2
            )
            np.testing.assert_array_equal(pres["vec"], renum["vec"])
            self.assertEqual(pres["slots"], renum["slots"])

    def test_plan_prompt_agrees_with_compress(self):
        plans = v7.plan_prompt(self.cot, FRACTIONS, head_len=2, tail_len=3)
        for fraction in FRACTIONS:
            for arm in v7.ARMS:
                alone = v7.compress(
                    self.cot, fraction, arm, head_len=2, tail_len=3
                )
                np.testing.assert_allclose(
                    plans[fraction][arm]["vec"], alone["vec"], atol=1e-12
                )
                np.testing.assert_array_equal(
                    plans[fraction][arm]["pos"], alone["pos"]
                )


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
class TestSpeed(unittest.TestCase):
    def test_4096_full_snapshot_under_one_second(self):
        cot = np.random.default_rng(7).normal(size=(4096, 16))
        targets = [v7.target_slots(4096, f) for f in FRACTIONS]
        for mode in ("mass", "drop"):
            start = time.perf_counter()
            snaps = v7.greedy_snapshots(cot, targets, mode=mode)
            elapsed = time.perf_counter() - start
            self.assertEqual(set(snaps), set(targets))
            self.assertLess(elapsed, 1.0, f"{mode} took {elapsed:.3f}s")


# ---------------------------------------------------------------------------
# Split invariance against v6
# ---------------------------------------------------------------------------
class TestSplitInvariance(unittest.TestCase):
    def test_val_is_the_same_40_prompts_as_v6(self):
        prompts = [{"prompt_id": f"p{i:03d}"} for i in range(300)]
        _, val_v6 = v6.split_prompts(prompts, 106, 40, seed=42)
        _, val_v7 = v6.split_prompts(prompts, 0, 40, seed=42)
        self.assertEqual(val_v6, val_v7)
        self.assertEqual(len(val_v7), 40)

    def test_prepare_prompts_is_reused(self):
        class FakeTokenizer:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [ord(c) % 97 + 3 for c in text]}

        rows = [
            ("short", {"cot": "x" * 10, "answer": "code", "user": "q"}),
            ("ok", {"cot": "y" * 40, "answer": "code", "user": "q"}),
            ("long", {"cot": "z" * 200, "answer": "code", "user": "q"}),
        ]
        kwargs = {
            "limit": None,
            "code_nll_tokens": 8,
            "min_cot_tokens": 20,
            "max_cot_tokens": 100,
        }
        self.assertEqual(
            v7.load_v6().prepare_prompts(rows, FakeTokenizer(), **kwargs),
            v6.prepare_prompts(rows, FakeTokenizer(), **kwargs),
        )


# ---------------------------------------------------------------------------
# Knees, verdict, keys
# ---------------------------------------------------------------------------
class TestKneesAndVerdict(unittest.TestCase):
    def test_knee_summary_has_five_thresholds(self):
        arms = {
            "a": {
                "0.1": {"gap_recovery_pct": 100.0},
                "0.5": {"gap_recovery_pct": 85.0},
                "0.9": {"gap_recovery_pct": 70.0},
            }
        }
        summary = v7.pareto_knee_summary(arms)
        self.assertEqual(
            set(summary["a"]),
            {f"max_fraction_at_{int(t)}pct" for t in (99, 97, 95, 90, 80)},
        )
        self.assertAlmostEqual(summary["a"]["max_fraction_at_99pct"], 0.1)
        # 85% at f=0.5 misses the 90% bar, but clears 80%.
        self.assertAlmostEqual(summary["a"]["max_fraction_at_90pct"], 0.1)
        self.assertAlmostEqual(summary["a"]["max_fraction_at_80pct"], 0.5)

    def test_verdict_levels(self):
        go_arms = {v7.ARM_GREEDY_MASS: {"0.5": {"gap_recovery_pct": 91.0}}}
        self.assertEqual(
            v7.build_verdict(go_arms, v7.pareto_knee_summary(go_arms))["status"],
            "GO",
        )
        partial_arms = {v7.ARM_GREEDY_MASS: {"0.1": {"gap_recovery_pct": 70.0}}}
        self.assertEqual(
            v7.build_verdict(
                partial_arms, v7.pareto_knee_summary(partial_arms)
            )["status"],
            "PARTIAL",
        )
        no_arms = {v7.ARM_GREEDY_MASS: {"0.1": {"gap_recovery_pct": 10.0}}}
        self.assertEqual(
            v7.build_verdict(no_arms, v7.pareto_knee_summary(no_arms))["status"],
            "NO-GO",
        )

    def test_fraction_key_is_lossless(self):
        keys = [v7.fraction_key(f) for f in FRACTIONS]
        self.assertEqual(len(set(keys)), len(FRACTIONS))
        self.assertEqual(v7.fraction_key(0.9375), "0.9375")
        self.assertEqual(v7.fraction_key(0.875), "0.875")
        self.assertEqual(v7.fraction_key(0.10), "0.1")


# ---------------------------------------------------------------------------
# Incremental JSONL persistence / resume
# ---------------------------------------------------------------------------
class TestJsonlResume(unittest.TestCase):
    def test_append_and_resume_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval_records.jsonl"
            record = {"arm": "a", "fraction": 0.5, "prompt_id": "p", "nll": 1.0}
            with v6.JsonlWriter(path) as writer:
                done = set()
                self.assertTrue(v6.append_if_new(writer, done, record))
                self.assertFalse(v6.append_if_new(writer, done, record))
            self.assertEqual(v6.load_done_keys(path), {v6.record_key(record)})
            self.assertEqual(len(v6.read_jsonl(path)), 1)


# ---------------------------------------------------------------------------
# End-to-end dry run
# ---------------------------------------------------------------------------
class TestDryRun(unittest.TestCase):
    def test_schema(self):
        result, records = v7.run_dry_run(
            fractions=[0.10, 0.50, 0.9375], seed=0, n_bootstrap=50
        )
        for key in (
            "mode",
            "model",
            "zero_train",
            "lora",
            "benchmaxx_pct",
            "fractions",
            "knee_thresholds",
            "n_train",
            "n_val",
            "c0_full_nll",
            "c8_drop_cot_nll",
            "arms",
            "paired_ci95",
            "pareto_knee",
            "verdict",
        ):
            self.assertIn(key, result)
        self.assertEqual(result["n_train"], 0)
        self.assertEqual(set(result["arms"]), set(v7.ARMS))
        for arm in v7.ARMS:
            self.assertEqual(set(result["arms"][arm]), {"0.1", "0.5", "0.9375"})
            for cell in result["arms"][arm].values():
                self.assertEqual(
                    set(cell),
                    {
                        "dNLL",
                        "gap_recovery_pct",
                        "eff_ratio",
                        "mean_slots",
                        "n",
                        "mean_min_merged_cos",
                    },
                )
        self.assertEqual(set(result["paired_ci95"]), set(v7.COMPARISONS))
        self.assertIn(result["verdict"]["status"], ("GO", "PARTIAL", "NO-GO"))
        self.assertIn(v7.COND_FULL, {r["arm"] for r in records})
        self.assertIn(v7.COND_DROP, {r["arm"] for r in records})

    def test_more_removed_fraction_means_fewer_slots(self):
        result, _ = v7.run_dry_run(
            fractions=[0.10, 0.9375], seed=1, n_bootstrap=20
        )
        for arm in v7.ARMS:
            low = result["arms"][arm]["0.1"]
            high = result["arms"][arm]["0.9375"]
            self.assertGreaterEqual(low["mean_slots"], high["mean_slots"])
            self.assertGreater(high["eff_ratio"], low["eff_ratio"])

    def test_deterministic(self):
        a, _ = v7.run_dry_run(seed=3, n_bootstrap=50)
        b, _ = v7.run_dry_run(seed=3, n_bootstrap=50)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_cli_writes_json_markdown_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = v7.main(["--mode", "dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out / v7.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(len(payload["fractions"]), len(FRACTIONS))
            markdown = (out / v7.OUTPUT_MD).read_text(encoding="utf-8")
            self.assertIn("Exp B v7", markdown)
            self.assertIn("Pareto knees", markdown)
            self.assertIn("Paired 95% CI", markdown)
            self.assertIn("Verdict", markdown)
            self.assertIn("VERDICT:", buf.getvalue())
            lines = [
                json.loads(line)
                for line in (out / v7.EVAL_RECORDS)
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertGreater(len(lines), 0)
        self.assertNotIn("torch", sys.modules)

    def test_cli_fraction_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = v7.main(
                    [
                        "--mode",
                        "dry-run",
                        "--fractions",
                        "0.1,0.4",
                        "--output-dir",
                        str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out / v7.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["fractions"], [0.1, 0.4])


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
class TestParser(unittest.TestCase):
    def test_defaults(self):
        ns = v7.build_parser().parse_args([])
        self.assertEqual(ns.mode, "dry-run")
        self.assertEqual(ns.fractions, v7.DEFAULT_FRACTIONS)
        self.assertEqual(ns.min_cot_tokens, 64)
        self.assertEqual(ns.max_cot_tokens, 4096)
        self.assertEqual(ns.val_prompts, 40)
        self.assertEqual(ns.code_nll_tokens, 256)
        self.assertEqual(ns.n_loops, 2)
        self.assertFalse(ns.resume)
        self.assertEqual(ns.bootstrap, 500)
        self.assertEqual(ns.seed, 42)
        self.assertEqual(ns.model, v7.DORY_REPO)


if __name__ == "__main__":
    unittest.main()
