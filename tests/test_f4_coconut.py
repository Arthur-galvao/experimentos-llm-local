"""F4 Spherical Coconut prototype: CPU-only invariants from the spec.

Covers docs/f4/F4_SPHERICAL_COCONUT_SPEC.md:
  - sublayer count S(L) = 32 + 40L (L1=72, L2=112, L4=192)
  - matmul GFLOP/pos M(L) = 2*(16+20L)*83,886,080/1e9
  - Coconut episode cost (K+2)*S(L) and break-even K+2 == r
  - KV cache: per_loop grows with L, last_loop is flat in L, logical length
    never grows with L, segment-aware mixed-loop accounting
  - curriculum stage builder (spec section 5) smoke-tested on the first 5 rows
    of data/f3/f3_structural_clean_260.jsonl: stage progression + answer
    preservation
  - edge cases (K=0, L1 vs L2, empty / missing sections)

Stdlib unittest only; the torch rollout hook is not exercised (torch absent).
"""

import importlib.util
import json
import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "f3" / "f3_structural_clean_260.jsonl"


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    # dataclasses + `from __future__ import annotations` needs the module
    # registered in sys.modules before exec_module.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


f4 = _load("f4_spherical_coconut_proto", Path("scripts") / "f4_spherical_coconut_proto.py")
f3 = _load("f3_dsl", Path("lib") / "f3_dsl.py")

# spec section 2 constants
S = {0: 32, 1: 72, 2: 112, 4: 192}
PAIR = 83_886_080
LM_HEAD = 335_544_320
KV_BYTES_PER_SLOT_TOKEN = 4096  # 2*(K+V)*4 heads*256 dim*2B bf16


def cfg(segments, visible=0, latent=0):
    return f4.Config("t", list(segments), visible, latent)


def args(**over):
    ns = f4.build_parser().parse_args([])
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def row_loader(limit=None):
    rows = []
    with DATA.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


# --------------------------------------------------------------------------
# 1. Sublayer count
# --------------------------------------------------------------------------
class TestSublayerCount(unittest.TestCase):
    def test_formula_32_plus_40L(self):
        for L in range(0, 9):
            self.assertEqual(f4.sublayers_per_token(L), 32 + 40 * L)

    def test_spec_values(self):
        self.assertEqual(f4.sublayers_per_token(1), 72)
        self.assertEqual(f4.sublayers_per_token(2), 112)
        self.assertEqual(f4.sublayers_per_token(4), 192)

    def test_block_decomposition(self):
        # input(16) + recurrent(40)*L + output(16)
        self.assertEqual(f4.N_INPUT + f4.N_OUTPUT, 32)
        self.assertEqual(f4.N_RECURRENT, 40)
        for L in (1, 2, 4):
            self.assertEqual(
                f4.sublayers_per_token(L),
                f4.N_INPUT + f4.N_OUTPUT + f4.N_RECURRENT * L,
            )

    def test_attn_halves_and_vertical_delta(self):
        for L in (1, 2, 4):
            self.assertEqual(f4.attn_sublayers_per_token(L), 16 + 20 * L)
            self.assertEqual(
                f4.attn_sublayers_per_token(L) * 2, f4.sublayers_per_token(L)
            )
        self.assertEqual(f4.sublayers_per_token(2) - f4.sublayers_per_token(1), 40)
        self.assertEqual(f4.sublayers_per_token(4) - f4.sublayers_per_token(2), 80)

    def test_params_pair(self):
        self.assertEqual(f4.P_ATTN, 28_835_840)
        self.assertEqual(f4.P_MLP, 55_050_240)
        self.assertEqual(f4.P_SUBLAYER_PAIR, PAIR)
        self.assertEqual(f4.P_LM_HEAD, LM_HEAD)


# --------------------------------------------------------------------------
# 2. Matmul GFLOP
# --------------------------------------------------------------------------
class TestMatmul(unittest.TestCase):
    def test_M_L_matches_spec(self):
        for L, expected in ((1, 6.04), (2, 9.40), (4, 16.11)):
            self.assertAlmostEqual(cfg([f4.Segment(1, L)]).matmul_gflop(), expected, places=2)

    def test_M_L_exact_formula(self):
        for L in (1, 2, 4):
            expected = 2 * (16 + 20 * L) * PAIR / 1e9
            self.assertAlmostEqual(cfg([f4.Segment(1, L)]).matmul_gflop(), expected, places=9)

    def test_vertical_delta_gflop(self):
        m2 = cfg([f4.Segment(1, 2)]).matmul_gflop()
        m4 = cfg([f4.Segment(1, 4)]).matmul_gflop()
        self.assertAlmostEqual(m4 - m2, 2 * 40 * PAIR / 1e9, places=9)  # +6.71

    def test_lm_head_only_on_visible_generated(self):
        base = cfg([f4.Segment(1, 2)]).matmul_gflop()
        one = cfg([f4.Segment(1, 2)], visible=1).matmul_gflop()
        self.assertAlmostEqual(one - base, 2 * LM_HEAD / 1e9, places=9)  # 0.671
        # latent positions never pay lm_head when eot-exit is off
        self.assertAlmostEqual(base, 2 * (16 + 20 * 2) * PAIR / 1e9, places=9)

    def test_linear_in_positions(self):
        one = cfg([f4.Segment(1, 2)]).matmul_gflop()
        ten = cfg([f4.Segment(10, 2)]).matmul_gflop()
        self.assertAlmostEqual(ten, 10 * one, places=6)

    def test_attn_score_exact_small(self):
        # per query pos: 4*q_size*(full_slots*pos + sliding_slots*min(pos,1024))
        n, L = 3, 1
        full = f4.BLOCK_ATTN["input"][1] + f4.BLOCK_ATTN["output"][1] + f4.BLOCK_ATTN["recurrent"][1] * L
        sliding = f4.BLOCK_ATTN["input"][0] + f4.BLOCK_ATTN["output"][0] + f4.BLOCK_ATTN["recurrent"][0] * L
        expected = 4 * f4.Q_SIZE * (full + sliding) * (n * (n + 1) // 2) / 1e9
        self.assertAlmostEqual(cfg([f4.Segment(n, L)]).attn_score_gflop(), expected, places=12)

    def test_attn_score_sliding_cap(self):
        # for pos > 1024 the sliding term stops growing
        short = cfg([f4.Segment(f4.SLIDING_WINDOW, 1)]).attn_score_gflop()
        long = cfg([f4.Segment(f4.SLIDING_WINDOW + 1, 1)]).attn_score_gflop()
        full = f4.BLOCK_ATTN["input"][1] + f4.BLOCK_ATTN["output"][1] + f4.BLOCK_ATTN["recurrent"][1]
        sliding = f4.BLOCK_ATTN["input"][0] + f4.BLOCK_ATTN["output"][0] + f4.BLOCK_ATTN["recurrent"][0]
        extra = 4 * f4.Q_SIZE * (full * (f4.SLIDING_WINDOW + 1) + sliding * f4.SLIDING_WINDOW)
        self.assertAlmostEqual(long - short, extra / 1e9, places=12)


# --------------------------------------------------------------------------
# 3. Coconut episode accounting and break-even
# --------------------------------------------------------------------------
class TestCoconutAccounting(unittest.TestCase):
    def test_episode_cost_is_K_plus_2_sublayers(self):
        # bot + K latent + eot positions, each paying S(L)
        for K in (0, 1, 8, 16, 64):
            for L in (1, 2, 4):
                self.assertEqual(cfg([f4.Segment(K + 2, L)]).sublayer_evals(), (K + 2) * S[L])

    def test_break_even_identity(self):
        for K in (0, 4, 16):
            r = K + 2
            for L in (1, 2, 4):
                delta = cfg([f4.Segment(K + 2, L)]).sublayer_evals() - cfg([f4.Segment(r, L)]).sublayer_evals()
                self.assertEqual(delta, 0)  # break-even K+2 == r
            self.assertLess(cfg([f4.Segment(K + 2, 1)]).sublayer_evals(),
                            cfg([f4.Segment(K + 3, 1)]).sublayer_evals())  # K+2 < r saves
            self.assertGreater(cfg([f4.Segment(K + 2, 1)]).sublayer_evals(),
                               cfg([f4.Segment(K + 1, 1)]).sublayer_evals())  # K+2 > r costs

    def test_build_configs_coconut_latent_segment(self):
        ns = args()
        rows = {c.name: c for c in f4.build_configs(ns)}
        for name, L in (("Spherical Coconut L1", 1), ("Spherical Coconut L2", 2)):
            c = rows[name]
            self.assertEqual(c.latent_steps, ns.k_latent)
            # segments: prompt + (bot+K+eot) at L, remaining think + code at L2
            self.assertEqual(c.segments[0], f4.Segment(ns.prompt_tokens, L))
            self.assertEqual(c.segments[1], f4.Segment(ns.k_latent + 2, L))
            self.assertEqual(
                c.segments[2],
                f4.Segment(max(ns.think_f3 - ns.latent_replaces_tokens, 0) + ns.code_tokens, 2),
            )
            self.assertEqual(c.visible_generated, 2 + max(ns.think_f3 - ns.latent_replaces_tokens, 0) + ns.code_tokens)
            # latent positions are real positions: total length grows by K
            self.assertEqual(c.total_positions, ns.prompt_tokens + ns.k_latent + 2
                             + max(ns.think_f3 - ns.latent_replaces_tokens, 0) + ns.code_tokens)

    def test_coconut_l2_net_equals_episode_delta(self):
        # at L2 every position shares L, so the pure identity holds exactly
        ns = args()
        rows = {c.name: c for c in f4.build_configs(ns)}
        delta = rows["Spherical Coconut L2"].sublayer_evals() - rows["F3-clean (L2 all)"].sublayer_evals()
        self.assertEqual(delta, (ns.k_latent + 2 - ns.latent_replaces_tokens) * S[2])

    def test_coconut_l1_net_includes_prompt_savings(self):
        # L1 mixes loops (prompt/latent L1, remaining DSL+code L2), so the net is
        # NOT (K+2-r)*S(1); it is that plus the prompt/remaining loop savings.
        ns = args()
        rows = {c.name: c for c in f4.build_configs(ns)}
        delta = rows["Spherical Coconut L1"].sublayer_evals() - rows["F3-clean (L2 all)"].sublayer_evals()
        naive = (ns.k_latent + 2 - ns.latent_replaces_tokens) * S[1]
        self.assertNotEqual(delta, naive)  # documents the mixed-loop caveat
        self.assertEqual(delta, naive - 40 * (ns.prompt_tokens + ns.latent_replaces_tokens))

    def test_k_zero_keeps_wrapper_only(self):
        ns = args(k_latent=0)
        c = [c for c in f4.build_configs(ns) if c.name == "Spherical Coconut L1"][0]
        self.assertEqual(c.latent_steps, 0)
        self.assertEqual(c.segments[1], f4.Segment(2, 1))  # <bot> + <eot>, no latent

    def test_zero_replaced_clamps_remaining(self):
        ns = args(latent_replaces_tokens=10_000)
        c = [c for c in f4.build_configs(ns) if c.name == "Spherical Coconut L2"][0]
        self.assertEqual(c.segments[2], f4.Segment(ns.code_tokens, 2))  # max(...,0)

    def test_visible_generated_excludes_prompt_and_latent(self):
        ns = args()
        for c in f4.build_configs(ns):
            self.assertLessEqual(c.visible_generated, c.total_positions)
        cocon = [c for c in f4.build_configs(ns) if c.name.startswith("Spherical")]
        for c in cocon:
            self.assertLess(c.visible_generated, c.total_positions)


# --------------------------------------------------------------------------
# 4. KV cache accounting
# --------------------------------------------------------------------------
class TestKVCache(unittest.TestCase):
    def test_per_slot_token_is_4096(self):
        self.assertEqual(2 * f4.N_KV_HEADS * f4.HEAD_DIM * 2, KV_BYTES_PER_SLOT_TOKEN)
        # T=1: full 4+5L, sliding min(1,1024)=1, L=1 -> 9 full + 27 sliding
        self.assertEqual(f4.kv_bytes(1, 1, "per_loop"), KV_BYTES_PER_SLOT_TOKEN * (9 + 27))

    def test_spec_formula(self):
        for T in (1, 512, 1024, 2048):
            for L in (1, 2, 4):
                full = 4 + 5 * L
                sliding = 12 + 15 * L
                expected = KV_BYTES_PER_SLOT_TOKEN * (
                    full * T + sliding * min(T, f4.SLIDING_WINDOW)
                )
                self.assertEqual(f4.kv_bytes(T, L, "per_loop"), expected)

    def test_per_loop_grows_with_L(self):
        T = 2048
        vals = [f4.kv_bytes(T, L, "per_loop") for L in (1, 2, 4)]
        self.assertLess(vals[0], vals[1])
        self.assertLess(vals[1], vals[2])

    def test_last_loop_flat_in_L(self):
        T = 2048
        vals = [f4.kv_bytes(T, L, "last_loop") for L in (1, 2, 4)]
        self.assertEqual(len(set(vals)), 1)
        self.assertEqual(vals[0], KV_BYTES_PER_SLOT_TOKEN * (9 * T + 27 * min(T, f4.SLIDING_WINDOW)))

    def test_logical_positions_never_grow_with_L(self):
        for L in (1, 2, 4):
            self.assertEqual(cfg([f4.Segment(100, L)]).total_positions, 100)
        self.assertEqual(cfg([f4.Segment(100, 4)]).max_loops, 4)

    def test_coconut_latent_grows_logical_length(self):
        ns = args()
        rows = {c.name: c for c in f4.build_configs(ns)}
        base = rows["F3-clean (L2 all)"].total_positions
        self.assertEqual(rows["Spherical Coconut L2"].total_positions,
                         ns.prompt_tokens + ns.k_latent + 2
                         + max(ns.think_f3 - ns.latent_replaces_tokens, 0) + ns.code_tokens)
        self.assertGreater(rows["Spherical Coconut L2"].total_positions, base - ns.think_f3)  # K real positions

    def test_segments_uniform_matches_simple(self):
        for T in (500, 2048):
            for L in (1, 2, 4):
                segs = [f4.Segment(T, L)]
                self.assertEqual(f4.kv_bytes_segments(segs, "per_loop"), f4.kv_bytes(T, L, "per_loop"))
                self.assertEqual(f4.kv_bytes_segments(segs, "last_loop"), f4.kv_bytes(T, L, "last_loop"))

    def test_segments_mixed_loop_exact(self):
        # loop 0 sees all 20 positions, loop 1 only the 10 at L2
        segs = [f4.Segment(10, 1), f4.Segment(10, 2)]
        expected = KV_BYTES_PER_SLOT_TOKEN * (
            12 * min(20, f4.SLIDING_WINDOW) + 4 * 20      # input+output slots
            + 15 * min(20, f4.SLIDING_WINDOW) + 5 * 20     # loop 0
            + 15 * min(10, f4.SLIDING_WINDOW) + 5 * 10     # loop 1
        )
        self.assertEqual(f4.kv_bytes_segments(segs, "per_loop"), expected)

    def test_segments_last_loop_sees_all_positions_once(self):
        segs = [f4.Segment(10, 1), f4.Segment(10, 2)]
        expected = KV_BYTES_PER_SLOT_TOKEN * (
            (12 + 15) * min(20, f4.SLIDING_WINDOW) + (4 + 5) * 20
        )
        self.assertEqual(f4.kv_bytes_segments(segs, "last_loop"), expected)

    def test_segments_last_loop_flat_in_L(self):
        segs1 = [f4.Segment(300, 1)]
        segs2 = [f4.Segment(300, 2)]
        segs4 = [f4.Segment(300, 4)]
        self.assertEqual(f4.kv_bytes_segments(segs1, "last_loop"), f4.kv_bytes_segments(segs4, "last_loop"))
        self.assertLess(f4.kv_bytes_segments(segs1, "per_loop"), f4.kv_bytes_segments(segs4, "per_loop"))

    def test_dtype_bytes_scales(self):
        segs = [f4.Segment(100, 2)]
        self.assertEqual(f4.kv_bytes(100, 2, "per_loop", dtype_bytes=4),
                         2 * f4.kv_bytes(100, 2, "per_loop", dtype_bytes=2))
        self.assertEqual(f4.kv_bytes_segments(segs, "per_loop", dtype_bytes=4),
                         2 * f4.kv_bytes_segments(segs, "per_loop", dtype_bytes=2))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            f4.kv_bytes(10, 1, "nope")
        with self.assertRaises(ValueError):
            f4.kv_bytes_segments([f4.Segment(1, 1)], "nope")

    def test_coconut_kv_modes_differ_at_L2(self):
        ns = args()
        c = [c for c in f4.build_configs(ns) if c.name == "Spherical Coconut L2"][0]
        per = f4.kv_bytes_segments(c.segments, "per_loop")
        last = f4.kv_bytes_segments(c.segments, "last_loop")
        self.assertGreater(per, last)  # pinning kv_cache_mode is mandatory


# --------------------------------------------------------------------------
# 5. Curriculum stage builder (spec section 5) on the first 5 F3-clean rows
# --------------------------------------------------------------------------
REPLACE_ORDER = ("spec", "algo", "goal", "inv", "edge", "case", "chk")
MARKER = {"spec": "spec", "algo": "ALGO", "goal": "goal", "inv": "inv",
          "edge": "edge", "case": "CASE", "chk": "chk"}


def present_blocks(parsed):
    """DSL blocks with content, in the spec's fixed replacement order."""
    return tuple(k for k in REPLACE_ORDER if parsed.get(k))


@dataclass
class StagePlan:
    stage: int
    replaced: tuple
    visible: tuple
    latent_positions: int
    wrapper_positions: int
    visible_text: str
    answer: str


def build_stage(cot, answer, stage, m=4):
    """Reference stage builder: stage s replaces the first s present blocks.

    Each replaced block maps to m latent positions, the latent run is wrapped
    in <bot>...<eot> (2 positions), later blocks and the code stay visible.
    """
    parsed = f3.parse_f3_cot(cot)
    present = present_blocks(parsed)
    if stage < 0 or stage > len(present):
        raise ValueError(f"stage {stage} outside 0..{len(present)}")
    replaced = present[:stage]
    visible = present[stage:]
    lines = []
    for key in visible:
        lines.extend(f"{MARKER[key]}: {ln}" for ln in parsed[key])
    return StagePlan(
        stage=stage,
        replaced=replaced,
        visible=visible,
        latent_positions=stage * m,
        wrapper_positions=2 if stage > 0 else 0,
        visible_text="\n".join(lines),
        answer=answer,
    )


class TestCurriculumStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DATA.exists():
            raise unittest.SkipTest(f"missing {DATA}")
        cls.rows = row_loader(limit=5)

    def test_data_file_shape(self):
        self.assertEqual(len(self.rows), 5)
        with DATA.open(encoding="utf-8") as fh:
            self.assertEqual(sum(1 for _ in fh), 260)
        for row in self.rows:
            self.assertIn("cot", row)
            self.assertIn("answer", row)

    def test_first_rows_parse_with_structure(self):
        for row in self.rows:
            parsed = f3.parse_f3_cot(row["cot"])
            self.assertFalse(parsed["metrics"]["empty_cot"], row["task_id"])
            self.assertTrue(parsed["metrics"]["has_structure"], row["task_id"])
            self.assertGreater(len(present_blocks(parsed)), 0, row["task_id"])

    def test_stage_progression(self):
        for row in self.rows:
            parsed = f3.parse_f3_cot(row["cot"])
            present = present_blocks(parsed)
            m = 4
            prev = None
            for s in range(len(present) + 1):
                plan = build_stage(row["cot"], row["answer"], s, m=m)
                self.assertEqual(plan.replaced, present[:s])
                self.assertEqual(plan.visible, present[s:])
                self.assertEqual(plan.latent_positions, s * m)
                self.assertEqual(plan.wrapper_positions, 2 if s else 0)
                if prev is not None:
                    self.assertEqual(len(plan.replaced), len(prev.replaced) + 1)
                    self.assertEqual(len(plan.visible), len(prev.visible) - 1)
                    self.assertEqual(plan.latent_positions - prev.latent_positions, m)
                prev = plan

    def test_stage_zero_is_full_trace(self):
        for row in self.rows:
            parsed = f3.parse_f3_cot(row["cot"])
            plan = build_stage(row["cot"], row["answer"], 0)
            self.assertEqual(plan.replaced, ())
            self.assertEqual(plan.latent_positions, 0)
            self.assertEqual(plan.wrapper_positions, 0)
            self.assertEqual(set(plan.visible), set(present_blocks(parsed)))

    def test_visible_text_drops_only_replaced_markers(self):
        for row in self.rows:
            parsed = f3.parse_f3_cot(row["cot"])
            present = present_blocks(parsed)
            for s in range(len(present) + 1):
                plan = build_stage(row["cot"], row["answer"], s)
                starts = [ln.split(":", 1)[0] for ln in plan.visible_text.splitlines()]
                for key in plan.visible:
                    self.assertIn(MARKER[key], starts, (row["task_id"], s, key))
                for key in plan.replaced:
                    self.assertNotIn(MARKER[key], starts, (row["task_id"], s, key))

    def test_answer_preserved_every_stage(self):
        for row in self.rows:
            n = len(present_blocks(f3.parse_f3_cot(row["cot"])))
            for s in range(n + 1):
                plan = build_stage(row["cot"], row["answer"], s)
                self.assertEqual(plan.answer, row["answer"])
                # the code is never a DSL block, so it is never replaced
                self.assertNotIn(plan.answer, plan.visible_text)

    def test_stage_beyond_present_raises(self):
        row = self.rows[0]
        n = len(present_blocks(f3.parse_f3_cot(row["cot"])))
        with self.assertRaises(ValueError):
            build_stage(row["cot"], row["answer"], n + 1)
        with self.assertRaises(ValueError):
            build_stage(row["cot"], row["answer"], -1)

    def test_missing_sections_are_skipped(self):
        cot = "spec: x\nchk: y"
        parsed = f3.parse_f3_cot(cot)
        self.assertEqual(present_blocks(parsed), ("spec", "chk"))
        plan1 = build_stage(cot, "code", 1)
        self.assertEqual(plan1.replaced, ("spec",))
        self.assertEqual(plan1.visible, ("chk",))
        self.assertIn("chk: y", plan1.visible_text)
        self.assertNotIn("spec:", plan1.visible_text)

    def test_no_blocks_only_stage_zero(self):
        cot = "just some free text without markers"
        self.assertEqual(present_blocks(f3.parse_f3_cot(cot)), ())
        plan = build_stage(cot, "code", 0)
        self.assertEqual(plan.visible, ())
        self.assertEqual(plan.latent_positions, 0)
        with self.assertRaises(ValueError):
            build_stage(cot, "code", 1)

    def test_empty_cot(self):
        self.assertTrue(f3.parse_f3_cot("")["metrics"]["empty_cot"])
        self.assertEqual(present_blocks(f3.parse_f3_cot("")), ())


# --------------------------------------------------------------------------
# 6. Edge cases
# --------------------------------------------------------------------------
class TestEdgeCases(unittest.TestCase):
    def test_empty_config(self):
        c = cfg([])
        self.assertEqual(c.total_positions, 0)
        self.assertEqual(c.max_loops, 1)
        self.assertEqual(c.sublayer_evals(), 0)
        self.assertEqual(c.matmul_gflop(), 0.0)
        self.assertEqual(c.attn_score_gflop(), 0.0)

    def test_empty_kv(self):
        self.assertEqual(f4.kv_bytes(0, 2, "per_loop"), 0)
        self.assertEqual(f4.kv_bytes_segments([], "per_loop"), 0)
        self.assertEqual(f4.kv_bytes_segments([], "last_loop"), 0)

    def test_L1_vs_L2_same_positions(self):
        n = 7
        for segs in ([f4.Segment(n, 1)], [f4.Segment(n, 2)]):
            self.assertEqual(cfg(segs).total_positions, n)
        self.assertEqual(cfg([f4.Segment(n, 2)]).sublayer_evals() - cfg([f4.Segment(n, 1)]).sublayer_evals(), 40 * n)

    def test_zero_positions_segment(self):
        c = cfg([f4.Segment(0, 4)])
        self.assertEqual(c.total_positions, 0)
        self.assertEqual(c.sublayer_evals(), 0)
        self.assertEqual(c.max_loops, 4)

    def test_max_loops_from_segments(self):
        self.assertEqual(cfg([f4.Segment(1, 1), f4.Segment(1, 4), f4.Segment(1, 2)]).max_loops, 4)

    def test_negative_loops_not_validated_in_calculator(self):
        # documented behaviour: the pure-Python calculator does not validate L;
        # the torch hook does. Negative L would subtract sublayers.
        self.assertEqual(f4.sublayers_per_token(-1), -8)

    def test_parser_choices_reject_bad_feedback(self):
        import contextlib
        import io

        for argv in (["--feedback", "bogus"], ["--scale-mode", "bogus"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                f4.build_parser().parse_args(argv)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                         "torch not installed: rollout-hook validation is GPU/smoke only")
    def test_forward_hook_argument_validation(self):
        with self.assertRaises(ValueError):
            f4.forward_spherical_coconut(None, feedback="bogus")
        with self.assertRaises(ValueError):
            f4.forward_spherical_coconut(None, n_latent=-1)
        with self.assertRaises(ValueError):
            f4.forward_spherical_coconut(None, n_loops=0)


if __name__ == "__main__":
    unittest.main()
