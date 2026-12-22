"""Exp B v6: CPU-only unit tests for train_eval_spherical_pareto_v6 (no torch).

Covers:
  - the tiny 4D ``attention_mask`` branch in ``lib/dory.py`` (AST + source)
  - exact ``k`` pair selection across every fraction for the uniform, salience
    and learned arms (including ``L = 2, 3, 7, 100``)
  - preserved RoPE ``position_ids`` invariants (strictly increasing, merged at
    the left slot, tail bit-identical to C0)
  - the pure-NumPy soft attention mirror (p=0 identity, p=1 censoring,
    finite-difference gradient non-zero at both ends)
  - ``target_pair_frac = min(1, 2f)``
  - val-first split invariance across ``train_prompts = 40, 80, 106``
  - Pareto knee finding at 99 / 97 / 95 / 90%
  - end-to-end ``--mode dry-run --val-every-epoch`` CLI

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


sp = _load(
    "train_eval_spherical_pareto_v6",
    Path("scripts") / "train_eval_spherical_pareto_v6.py",
)

SCRIPT_PATH = ROOT / "scripts" / "train_eval_spherical_pareto_v6.py"
DORY_PATH = ROOT / "lib" / "dory.py"
FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _method_source(path, class_name, method_name):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == method_name:
                    lines = source.splitlines()
                    return "\n".join(lines[child.lineno - 1 : child.end_lineno])
    raise AssertionError(f"{class_name}.{method_name} not found in {path}")


class FakeTokenizer:
    """Character-count tokenizer: one token per character, deterministic ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, add_special_tokens=False):
        self.calls.append(text)
        return {"input_ids": [ord(c) % 97 + 3 for c in text]}


# ---------------------------------------------------------------------------
# lib/dory.py 4D attention-mask patch
# ---------------------------------------------------------------------------
class TestDory4DMaskPatch(unittest.TestCase):
    def setUp(self):
        self.source = DORY_PATH.read_text(encoding="utf-8")
        self.forward = _method_source(DORY_PATH, "DoryAttention", "forward")

    def test_source_compiles(self):
        compile(self.source, str(DORY_PATH), "exec")

    def test_4d_branch_is_exactly_the_spec_block(self):
        expected = (
            "        elif attention_mask is not None and attention_mask.ndim == 4:\n"
            "            # Additive differentiable attention bias: "
            "[bsz, 1, 1 or q_len, kv_len]\n"
            "            attn_bias = attn_bias + attention_mask[..., -kv_len:].to(\n"
            "                device=attn_bias.device, dtype=attn_bias.dtype\n"
            "            )"
        )
        self.assertIn(expected, self.forward)

    def test_2d_branch_is_preserved(self):
        self.assertIn(
            "if attention_mask is not None and attention_mask.ndim == 2:",
            self.forward,
        )
        self.assertIn(
            'attn_bias = attn_bias.masked_fill(~pad_mask, float("-inf"))',
            self.forward,
        )
        self.assertIn("torch.zeros_like(attn_bias)", self.forward)

    def test_4d_branch_follows_2d_branch(self):
        self.assertLess(
            self.forward.index("attention_mask.ndim == 2"),
            self.forward.index("attention_mask.ndim == 4"),
        )

    def test_no_other_mask_handling_was_added(self):
        self.assertEqual(self.forward.count("attention_mask.ndim"), 2)
        self.assertEqual(
            self.source.count("attn_bias = attn_bias + attention_mask"), 1
        )

    def test_4d_branch_does_not_mutate_the_mask(self):
        start = self.forward.index("attention_mask.ndim == 4")
        block = self.forward[start:]
        self.assertNotIn("attention_mask =", block)
        self.assertNotIn("attention_mask.masked_fill_", block)
        self.assertNotIn("attention_mask.add_", block)

    def test_math_kernel_only_for_differentiable_bias(self):
        self.assertIn(
            "_math_sdpa_kernel() if attn_bias.requires_grad else contextlib.nullcontext()",
            self.forward,
        )

    def test_none_mask_still_reaches_sdpa_unchanged(self):
        # The patch is an ``elif``: a ``None`` mask skips both branches.
        self.assertIn("if attention_mask is not None and attention_mask.ndim == 2:", self.forward)
        self.assertIn(
            "attn_mask=attn_bias,", self.forward
        )


# ---------------------------------------------------------------------------
# Exact k pair selection
# ---------------------------------------------------------------------------
class TestPairSelection(unittest.TestCase):
    def test_n_collapse_pairs_formula(self):
        for length in (2, 3, 7, 100):
            m = length // 2
            for fraction in FRACTIONS:
                expected = min(m, max(1, round(fraction * length)))
                self.assertEqual(
                    sp.n_collapse_pairs(length, fraction), expected, (length, fraction)
                )

    def test_n_collapse_pairs_degenerate_lengths(self):
        self.assertEqual(sp.n_collapse_pairs(0, 0.5), 0)
        self.assertEqual(sp.n_collapse_pairs(1, 0.5), 0)
        # A length-2 CoT has a single pair and always collapses it for f > 0.
        for fraction in FRACTIONS:
            self.assertEqual(sp.n_collapse_pairs(2, fraction), 1)

    def test_uniform_selection_exact_k(self):
        for length in (2, 3, 7, 100):
            m = length // 2
            for fraction in FRACTIONS:
                k = sp.n_collapse_pairs(length, fraction)
                indices = sp.evenly_spaced_indices(m, k)
                self.assertEqual(len(indices), k)
                self.assertEqual(len(set(indices)), k)
                self.assertEqual(indices, sorted(indices))
                self.assertTrue(all(0 <= i < m for i in indices))

    def test_uniform_selection_evenly_spaced_examples(self):
        self.assertEqual(sp.evenly_spaced_indices(7, 3), [0, 3, 6])
        self.assertEqual(sp.evenly_spaced_indices(2, 1), [0])
        self.assertEqual(sp.evenly_spaced_indices(100, 5), [0, 25, 50, 74, 99])
        self.assertEqual(sp.evenly_spaced_indices(4, 4), [0, 1, 2, 3])
        self.assertEqual(sp.evenly_spaced_indices(4, 0), [])

    def test_salience_picks_highest_adjacent_cosine(self):
        angles = [0.0, math.pi, math.pi / 2.0, math.pi / 3.0]
        rows = []
        for angle in angles:
            rows.append([1.0, 0.0])
            rows.append([math.cos(angle), math.sin(angle)])
        cot = np.asarray(rows)
        self.assertEqual(sp.salience_indices(cot, 2), [0, 3])
        self.assertEqual(sp.salience_indices(cot, 4), [0, 1, 2, 3])

    def test_salience_selection_exact_k(self):
        rng = np.random.default_rng(0)
        for length in (2, 3, 7, 100):
            cot = rng.normal(size=(length, 8))
            m = length // 2
            for fraction in FRACTIONS:
                k = sp.n_collapse_pairs(length, fraction)
                indices = sp.salience_indices(cot, k)
                self.assertEqual(len(indices), k)
                self.assertEqual(len(set(indices)), k)
                self.assertTrue(all(0 <= i < m for i in indices))

    def test_learned_selection_exact_k(self):
        rng = np.random.default_rng(1)
        for length in (2, 3, 7, 100):
            scores = rng.random(length // 2)
            for fraction in FRACTIONS:
                k = sp.n_collapse_pairs(length, fraction)
                indices = sp.top_score_indices(scores, k)
                self.assertEqual(len(indices), k)
                chosen = set(indices)
                if k < len(scores):
                    threshold = sorted(scores, reverse=True)[k - 1]
                    self.assertTrue(
                        all(scores[i] >= threshold for i in chosen)
                    )

    def test_top_score_indices_ties_and_edges(self):
        scores = [0.5, 0.5, 0.5]
        self.assertEqual(sp.top_score_indices(scores, 2), [0, 1])
        self.assertEqual(sp.top_score_indices(scores, 0), [])
        self.assertEqual(sp.top_score_indices(scores, 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            sp.top_score_indices(scores, 4)
        with self.assertRaises(ValueError):
            sp.top_score_indices([float("nan")], 1)

    def test_pair_mask(self):
        mask = sp.pair_mask(5, [0, 3])
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.tolist(), [True, False, False, True, False])
        with self.assertRaises(ValueError):
            sp.pair_mask(3, [3])


# ---------------------------------------------------------------------------
# Preserved RoPE positions
# ---------------------------------------------------------------------------
class TestPreservedPositions(unittest.TestCase):
    def _check(self, head_len, cot_len, mask, tail_len):
        k = int(np.sum(mask))
        positions = sp.preserved_position_ids(head_len, cot_len, tail_len, mask)
        self.assertEqual(
            positions.size, head_len + cot_len - k + tail_len
        )
        self.assertTrue(np.all(np.diff(positions) > 0))
        np.testing.assert_array_equal(
            positions[:head_len], np.arange(head_len)
        )
        np.testing.assert_array_equal(
            positions[-tail_len:] if tail_len else np.arange(0),
            np.arange(head_len + cot_len, head_len + cot_len + tail_len),
        )
        m = cot_len // 2
        for j in range(m):
            self.assertIn(head_len + 2 * j, positions)
            if mask[j]:
                self.assertNotIn(head_len + 2 * j + 1, positions)
            else:
                self.assertIn(head_len + 2 * j + 1, positions)
        if cot_len % 2:
            self.assertIn(head_len + cot_len - 1, positions)

    def test_invariants_across_shapes(self):
        for head_len in (0, 5):
            for cot_len in (2, 3, 7, 100):
                m = cot_len // 2
                for tail_len in (0, 3):
                    for fraction in FRACTIONS:
                        k = sp.n_collapse_pairs(cot_len, fraction)
                        mask = sp.pair_mask(
                            m, sp.evenly_spaced_indices(m, k)
                        )
                        self._check(head_len, cot_len, mask, tail_len)

    def test_all_kept_and_all_merged(self):
        self._check(0, 8, np.zeros(4, dtype=bool), 4)
        self._check(0, 8, np.ones(4, dtype=bool), 4)

    def test_tail_is_bit_identical_to_c0(self):
        head_len, cot_len, tail_len = 5, 7, 3
        mask = np.array([True, False, True])
        positions = sp.preserved_position_ids(head_len, cot_len, tail_len, mask)
        c0 = np.arange(head_len + cot_len + tail_len)
        np.testing.assert_array_equal(positions[-tail_len:], c0[-tail_len:])

    def test_renumbered_is_dense(self):
        seq_len = 11
        np.testing.assert_array_equal(
            sp.renumbered_position_ids(seq_len), np.arange(seq_len)
        )

    def test_bad_mask_length_raises(self):
        with self.assertRaises(ValueError):
            sp.preserved_position_ids(0, 7, 0, np.zeros(2, dtype=bool))


# ---------------------------------------------------------------------------
# Pure-NumPy soft attention mirror
# ---------------------------------------------------------------------------
def _central_diff(fn, p, eps=1e-6):
    return (fn(p + eps) - fn(p - eps)) / (2.0 * eps)


class TestSoftAttentionMirror(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.left = rng.normal(size=6)
        self.right = rng.normal(size=6)
        self.merged = sp.merge_pair(self.left, self.right, 0.3)
        self.query = unit(self.right - self.merged)

    def test_p_zero_is_exact_one_to_one(self):
        soft_left, bias = sp.soft_left_and_bias(
            0.0, self.left, self.right, self.merged
        )
        np.testing.assert_allclose(soft_left, self.left, atol=1e-12)
        self.assertEqual(bias, 0.0)

    def test_p_one_left_slot_is_merged_and_right_is_censored(self):
        soft_left, bias = sp.soft_left_and_bias(
            1.0, self.left, self.right, self.merged
        )
        np.testing.assert_allclose(soft_left, self.merged, atol=1e-12)
        self.assertAlmostEqual(bias, math.log(1e-4), places=12)
        prob, _, _ = sp.soft_right_prob(
            1.0, self.left, self.right, self.merged, self.query
        )
        self.assertLess(prob, 1e-3)

    def test_gradient_nonzero_at_both_ends(self):
        def loss(p):
            return sp.soft_pair_loss(
                p, self.left, self.right, self.merged, self.query
            )
        for p in (0.05, 0.5, 0.95):
            grad = _central_diff(loss, p)
            self.assertGreater(abs(grad), 1e-3, p)

    def test_softmax_is_stable(self):
        probs = sp.softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)
        self.assertTrue(np.all(np.isfinite(probs)))


# ---------------------------------------------------------------------------
# Target pair fraction and physical collapse
# ---------------------------------------------------------------------------
class TestTargetPairFraction(unittest.TestCase):
    def test_math(self):
        self.assertAlmostEqual(sp.target_pair_frac(0.05), 0.10)
        self.assertAlmostEqual(sp.target_pair_frac(0.25), 0.50)
        self.assertAlmostEqual(sp.target_pair_frac(0.5), 1.0)
        self.assertAlmostEqual(sp.target_pair_frac(0.9), 1.0)


class TestPhysicalCollapse(unittest.TestCase):
    def test_shapes_and_values(self):
        rng = np.random.default_rng(4)
        cot = rng.normal(size=(8, 5))
        mask = np.array([True, False, True, False])
        out = sp.physical_collapse(cot, mask, 0.5)
        self.assertEqual(out.shape, (8 - int(mask.sum()), 5))
        np.testing.assert_allclose(out[0], sp.merge_pair(cot[0], cot[1], 0.5))
        np.testing.assert_array_equal(out[1], cot[2])
        np.testing.assert_array_equal(out[2], cot[3])

    def test_odd_tail_is_kept(self):
        rng = np.random.default_rng(5)
        cot = rng.normal(size=(7, 4))
        out = sp.physical_collapse(cot, np.array([True, False, True]), 0.5)
        self.assertEqual(out.shape[0], 7 - 2)
        np.testing.assert_array_equal(out[-1], cot[-1])

    def test_per_pair_weights(self):
        rng = np.random.default_rng(6)
        cot = rng.normal(size=(4, 3))
        out = sp.physical_collapse(
            cot, np.array([True, True]), np.array([0.0, 1.0])
        )
        np.testing.assert_allclose(out[0], sp.merge_pair(cot[0], cot[1], 0.0))
        np.testing.assert_allclose(out[1], sp.merge_pair(cot[2], cot[3], 1.0))

    def test_invalid_inputs_raise(self):
        cot = np.ones((4, 3))
        with self.assertRaises(ValueError):
            sp.physical_collapse(cot, np.array([True]))
        with self.assertRaises(ValueError):
            sp.physical_collapse(cot, np.array([True, False]), np.array([0.5]))


# ---------------------------------------------------------------------------
# Val-first split invariance
# ---------------------------------------------------------------------------
class TestSplitInvariance(unittest.TestCase):
    def test_val_is_independent_of_train_prompts(self):
        prompts = [{"prompt_id": f"p{i:03d}"} for i in range(300)]
        val_sets = []
        train_sets = []
        for n_train in (40, 80, 106):
            train, val = sp.split_prompts(prompts, n_train, 40, seed=42)
            val_sets.append([p["prompt_id"] for p in val])
            train_sets.append({p["prompt_id"] for p in train})
            self.assertEqual(len(train), n_train)
            self.assertEqual(len(val), 40)
            self.assertFalse(set(val_sets[-1]) & train_sets[-1])
        self.assertEqual(val_sets[0], val_sets[1])
        self.assertEqual(val_sets[1], val_sets[2])
        self.assertTrue(train_sets[0] < train_sets[1] < train_sets[2])

    def test_too_few_prompts_raise(self):
        with self.assertRaises(ValueError):
            sp.split_prompts(list(range(10)), 8, 4, seed=0)


# ---------------------------------------------------------------------------
# Pareto knees and verdict
# ---------------------------------------------------------------------------
class TestParetoKnee(unittest.TestCase):
    def test_knee_finder(self):
        recovery = {0.05: 100.0, 0.10: 95.0, 0.20: 91.0, 0.30: 89.0}
        self.assertEqual(sp.pareto_knee(recovery, 99.0), 0.05)
        self.assertEqual(sp.pareto_knee(recovery, 97.0), 0.05)
        self.assertEqual(sp.pareto_knee(recovery, 95.0), 0.10)
        self.assertEqual(sp.pareto_knee(recovery, 90.0), 0.20)
        self.assertIsNone(sp.pareto_knee(recovery, 101.0))

    def test_knee_ignores_nan(self):
        recovery = {0.05: float("nan"), 0.10: 92.0}
        self.assertEqual(sp.pareto_knee(recovery, 90.0), 0.10)

    def test_knee_summary_schema(self):
        arms = {
            "a": {
                "0.05": {"gap_recovery_pct": 100.0},
                "0.10": {"gap_recovery_pct": 92.0},
            }
        }
        summary = sp.pareto_knee_summary(arms)
        self.assertEqual(
            set(summary["a"]),
            {
                "max_fraction_at_99pct",
                "max_fraction_at_97pct",
                "max_fraction_at_95pct",
                "max_fraction_at_90pct",
            },
        )
        self.assertAlmostEqual(summary["a"]["max_fraction_at_90pct"], 0.10)
        self.assertAlmostEqual(summary["a"]["max_fraction_at_99pct"], 0.05)

    def test_verdict_levels(self):
        go_arms = {
            sp.ARM_LEARNED: {
                "0.05": {"gap_recovery_pct": 95.0},
                "0.25": {"gap_recovery_pct": 91.0},
            }
        }
        go_knees = sp.pareto_knee_summary(go_arms)
        self.assertEqual(sp.build_verdict(go_arms, go_knees)["status"], "GO")

        partial_arms = {
            sp.ARM_LEARNED: {"0.05": {"gap_recovery_pct": 70.0}}
        }
        partial_knees = sp.pareto_knee_summary(partial_arms)
        self.assertEqual(
            sp.build_verdict(partial_arms, partial_knees)["status"], "PARTIAL"
        )

        no_arms = {
            sp.ARM_LEARNED: {"0.05": {"gap_recovery_pct": 10.0}}
        }
        no_knees = sp.pareto_knee_summary(no_arms)
        self.assertEqual(
            sp.build_verdict(no_arms, no_knees)["status"], "NO-GO"
        )


# ---------------------------------------------------------------------------
# End-to-end dry run
# ---------------------------------------------------------------------------
class TestDryRun(unittest.TestCase):
    def test_schema(self):
        result = sp.run_dry_run(fractions=[0.05, 0.25], seed=0, n_bootstrap=50)
        for key in (
            "mode",
            "model",
            "fractions",
            "knee_thresholds",
            "n_train",
            "n_val",
            "c0_full_nll",
            "c8_drop_cot_nll",
            "arms",
            "paired_ci95",
            "pareto_knee",
            "train_summary",
            "verdict",
        ):
            self.assertIn(key, result)
        self.assertEqual(set(result["arms"]), set(sp.ARMS))
        for arm in sp.ARMS:
            self.assertEqual(set(result["arms"][arm]), {"0.05", "0.25"})
            for cell in result["arms"][arm].values():
                self.assertEqual(
                    set(cell),
                    {"dNLL", "gap_recovery_pct", "eff_ratio", "mean_slots", "n"},
                )
            self.assertEqual(
                set(result["pareto_knee"][arm]),
                {
                    "max_fraction_at_99pct",
                    "max_fraction_at_97pct",
                    "max_fraction_at_95pct",
                    "max_fraction_at_90pct",
                },
            )
        self.assertEqual(
            set(result["paired_ci95"]),
            {
                "learned_minus_uniform",
                "learned_minus_salience",
                "salience_minus_uniform",
                "preserved_minus_renumbered",
            },
        )
        self.assertIn(result["verdict"]["status"], ("GO", "PARTIAL", "NO-GO"))

    def test_more_removed_fraction_means_fewer_slots(self):
        result = sp.run_dry_run(fractions=[0.10, 0.50], seed=1, n_bootstrap=20)
        for arm in sp.ARMS:
            small = result["arms"][arm]["0.10"]["mean_slots"]
            large = result["arms"][arm]["0.50"]["mean_slots"]
            self.assertLess(large, small)
            self.assertGreater(result["arms"][arm]["0.50"]["eff_ratio"], 1.0)

    def test_deterministic(self):
        a = sp.run_dry_run(seed=3, n_bootstrap=50)
        b = sp.run_dry_run(seed=3, n_bootstrap=50)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_cli_writes_json_markdown_and_val_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sp.main(
                    [
                        "--mode",
                        "dry-run",
                        "--val-every-epoch",
                        "--output-dir",
                        str(out),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(
                (out / sp.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["mode"], "dry-run")
            markdown = (out / sp.OUTPUT_MD).read_text(encoding="utf-8")
            self.assertIn("Exp B v6", markdown)
            self.assertIn("Pareto knees", markdown)
            self.assertIn("Verdict", markdown)
            self.assertIn("VERDICT:", buf.getvalue())
            log_path = out / sp.VAL_EPOCH_LOG
            self.assertTrue(log_path.exists())
            lines = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreater(len(lines), 0)
            self.assertEqual(
                set(lines[0]),
                {
                    "arm",
                    "epoch",
                    "fraction",
                    "val_nll",
                    "gap_recovery_pct",
                },
            )
        self.assertNotIn("torch", sys.modules)

    def test_cli_fraction_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sp.main(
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
                (out / sp.OUTPUT_JSON).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["fractions"], [0.1, 0.4])


# ---------------------------------------------------------------------------
# Dry-run JSON -> Pareto chart integration
# ---------------------------------------------------------------------------
class TestParetoChartIntegration(unittest.TestCase):
    def test_dry_run_json_renders_chart(self):
        png = _load(
            "build_exp_b_v6_pareto_png",
            Path("scripts") / "build_exp_b_v6_pareto_png.py",
        )
        result = sp.run_dry_run(seed=0, n_bootstrap=50)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "pareto_v6.json"
            target = Path(tmp) / "pareto_v6.png"
            source.write_text(json.dumps(result), encoding="utf-8")
            doc = json.loads(source.read_text(encoding="utf-8"))
            knees = png.pareto_knees(doc)
            self.assertTrue(knees, "dry-run pareto_knee produced no knees")
            self.assertTrue(any(knees.values()), "every knee value is empty")
            png.build_chart(source, target)
            width, height, size = png.validate_png(target)
            self.assertGreaterEqual(width, 800)
            self.assertGreater(height, 0)
            self.assertGreater(size, 0)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
class TestPreparePrompts(unittest.TestCase):
    def test_filters_never_truncates(self):
        tokenizer = FakeTokenizer()
        rows = [
            ("short", {"cot": "x" * 10, "answer": "code", "user": "q"}),
            ("ok", {"cot": "y" * 40, "answer": "code", "user": "q"}),
            ("long", {"cot": "z" * 200, "answer": "code", "user": "q"}),
        ]
        prompts = sp.prepare_prompts(
            rows,
            tokenizer,
            limit=None,
            code_nll_tokens=8,
            min_cot_tokens=20,
            max_cot_tokens=100,
        )
        self.assertEqual([p["prompt_id"] for p in prompts], ["ok"])
        self.assertEqual(len(prompts[0]["cot_ids"]), 40)

    def test_invalid_bounds_raise(self):
        with self.assertRaises(ValueError):
            sp.prepare_prompts(
                [],
                FakeTokenizer(),
                code_nll_tokens=8,
                min_cot_tokens=10,
                max_cot_tokens=5,
            )


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
class TestParser(unittest.TestCase):
    def test_defaults(self):
        ns = sp.build_parser().parse_args([])
        self.assertEqual(ns.mode, "dry-run")
        self.assertEqual(ns.fractions, sp.DEFAULT_FRACTIONS)
        self.assertEqual(ns.min_cot_tokens, 64)
        self.assertEqual(ns.max_cot_tokens, 4096)
        self.assertEqual(ns.train_prompts, 106)
        self.assertEqual(ns.val_prompts, 40)
        self.assertEqual(ns.code_nll_tokens, 256)
        self.assertEqual(ns.n_loops, 2)
        self.assertEqual(ns.epochs, 4)
        self.assertAlmostEqual(ns.lr_gate, 1e-3)
        self.assertEqual(ns.grad_accum, 4)
        self.assertAlmostEqual(ns.budget_weight, 0.5)
        self.assertFalse(ns.val_every_epoch)
        self.assertFalse(ns.resume)
        self.assertEqual(ns.bootstrap, 500)
        self.assertEqual(ns.seed, 42)
        self.assertEqual(ns.model, sp.DORY_REPO)


if __name__ == "__main__":
    unittest.main()
