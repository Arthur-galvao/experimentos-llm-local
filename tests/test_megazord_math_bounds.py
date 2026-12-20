"""Unit tests for the Dory 1.0 4B Megazord mathematical ceiling model.

Stdlib ``unittest`` only; the model script is pure Python (no torch, no numpy).
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import dory_megazord_math_bounds as mb  # noqa: E402

SCRIPT = SCRIPTS / "dory_megazord_math_bounds.py"


class TestArchitectureAndParameters(unittest.TestCase):
    def test_constants_match_dory_config(self) -> None:
        self.assertEqual(mb.VOCAB_SIZE, 131_072)
        self.assertEqual(mb.HIDDEN_SIZE, 2_560)
        self.assertEqual(mb.N_SUBLAYERS, 72)
        self.assertEqual(mb.INTERMEDIATE_SIZE, 7_168)
        self.assertEqual(mb.N_HEADS, 16)
        self.assertEqual(mb.N_KV_HEADS, 4)
        self.assertEqual(mb.HEAD_DIM, 256)
        self.assertEqual((mb.N_INPUT, mb.N_RECURRENT, mb.N_OUTPUT), (16, 40, 16))

    def test_sublayer_counts(self) -> None:
        c = mb.sublayer_counts()
        self.assertEqual(c["attention"], 36)
        self.assertEqual(c["sliding_attention"], 27)
        self.assertEqual(c["full_attention"], 9)
        self.assertEqual(c["mlp"], 36)
        self.assertEqual(c["attention"] + c["mlp"], mb.N_SUBLAYERS)

    def test_sliding_share_is_42_of_56(self) -> None:
        c = mb.sublayer_counts()
        self.assertAlmostEqual(c["sliding_attention"] / c["attention"], 42 / 56)
        self.assertAlmostEqual(mb.SLIDING_SLOTS / mb.ATTENTION_SLOTS, 0.75)

    def test_sublayer_parameter_counts_exact(self) -> None:
        self.assertEqual(mb.attention_sublayer_params(), 36_710_912)
        self.assertEqual(mb.mlp_sublayer_params(), 55_067_136)

    def test_total_parameters_exact(self) -> None:
        pb = mb.param_breakdown()
        self.assertEqual(pb["total"], 3_975_229_440)
        self.assertEqual(pb["embeddings"], 335_544_320)
        self.assertEqual(pb["lm_head_weight"], 335_544_320)
        self.assertEqual(pb["lm_head_logit_scale"], 131_072)
        self.assertEqual(
            pb["total"],
            pb["embeddings"]
            + pb["attention_sublayers"]
            + pb["mlp_sublayers"]
            + pb["lm_head_weight"]
            + pb["lm_head_logit_scale"],
        )

    def test_untied_embeddings(self) -> None:
        pb = mb.param_breakdown()
        self.assertEqual(pb["embeddings"], pb["lm_head_weight"])
        # Both matrices are counted, i.e. embeddings are not tied.
        self.assertGreater(pb["total"], 2 * pb["embeddings"])

    def test_f5_vocab_pruning_saves_three_quarters_of_io_params(self) -> None:
        full = mb.total_params(mb.VOCAB_SIZE)
        pruned = mb.total_params(mb.F5_PRUNED_VOCAB)
        saved = 2 * (mb.VOCAB_SIZE - mb.F5_PRUNED_VOCAB) * mb.HIDDEN_SIZE + (
            mb.VOCAB_SIZE - mb.F5_PRUNED_VOCAB
        )
        self.assertEqual(full - pruned, saved)
        self.assertEqual(pruned, 3_471_814_656)

    def test_block_params_sum_to_layers(self) -> None:
        blocks = (
            mb.block_params(0, mb.N_INPUT)
            + mb.block_params(mb.N_INPUT, mb.N_RECURRENT)
            + mb.block_params(mb.N_INPUT + mb.N_RECURRENT, mb.N_OUTPUT)
        )
        pb = mb.param_breakdown()
        self.assertEqual(blocks, pb["attention_sublayers"] + pb["mlp_sublayers"])


class TestBytesAndPrecision(unittest.TestCase):
    def test_precision_scaling(self) -> None:
        p = mb.total_params()
        self.assertEqual(mb.weight_bytes("bf16"), 2 * p)
        self.assertEqual(mb.weight_bytes("int8"), p)
        self.assertEqual(mb.weight_bytes("int4"), p // 2)
        self.assertLess(mb.weight_bytes("int4"), mb.weight_bytes("int8"))
        self.assertLess(mb.weight_bytes("int8"), mb.weight_bytes("bf16"))

    def test_unknown_precision_raises(self) -> None:
        with self.assertRaises(ValueError):
            mb.param_bytes(1, "int3")

    def test_vocab_pruning_reduces_bytes(self) -> None:
        self.assertLess(
            mb.weight_bytes("int4", mb.F5_PRUNED_VOCAB), mb.weight_bytes("int4")
        )


class TestSublayerExecutions(unittest.TestCase):
    def test_identity_32_plus_40L(self) -> None:
        for loops in (1, 2, 3, 4, 8):
            self.assertEqual(mb.sublayer_executions(loops), 32 + 40 * loops)

    def test_known_values(self) -> None:
        self.assertEqual(mb.sublayer_executions(1), 72)
        self.assertEqual(mb.sublayer_executions(2), 112)
        self.assertEqual(mb.sublayer_executions(4), 192)

    def test_monotonic_and_invalid(self) -> None:
        values = [mb.sublayer_executions(n) for n in range(1, 9)]
        self.assertEqual(values, sorted(values))
        with self.assertRaises(ValueError):
            mb.sublayer_executions(0)


class TestKVCache(unittest.TestCase):
    def test_per_token_layer_bytes(self) -> None:
        # 2 (K and V) * 4 kv heads * 256 head_dim * 2 bytes (BF16)
        self.assertEqual(mb.kv_bytes_per_token_layer(), 4_096)

    def test_identity_last_loop_equals_single_loop_per_loop(self) -> None:
        for t in (0, 512, 1_024, 2_048, 4_096):
            self.assertEqual(
                mb.kv_cache_bytes(t, loops=2, mode="last_loop"),
                mb.kv_cache_bytes(t, loops=1, mode="per_loop"),
            )

    def test_per_loop_scales_linearly_with_loops(self) -> None:
        t = 2_048
        k1 = mb.kv_cache_bytes(t, loops=1, mode="per_loop")
        k2 = mb.kv_cache_bytes(t, loops=2, mode="per_loop")
        k3 = mb.kv_cache_bytes(t, loops=3, mode="per_loop")
        last2 = mb.kv_cache_bytes(t, loops=2, mode="last_loop")
        # kv(L) = A + L*R: equal increments, and last_loop(L=2) == per_loop(L=1).
        self.assertEqual(k2 - k1, k3 - k2)
        self.assertEqual(last2, k1)
        self.assertEqual(k2 - last2, k2 - k1)

    def test_monotonic_in_context(self) -> None:
        vals = [mb.kv_cache_bytes(t) for t in (0, 512, 1_024, 2_048, 4_096)]
        self.assertEqual(vals[0], 0)
        self.assertEqual(vals, sorted(vals))

    def test_sliding_window_caps_growth(self) -> None:
        # Past 1024 tokens only the 9 full-attention slots keep growing, so the
        # per-token slope is constant but total KV is far below quadratic-free 2x.
        a = mb.kv_cache_bytes(1_024)
        b = mb.kv_cache_bytes(2_048)
        c = mb.kv_cache_bytes(4_096)
        self.assertLess(b, 2 * a)
        self.assertAlmostEqual((b - a) / 1_024, (c - b) / 2_048)

    def test_linear_after_window(self) -> None:
        step1 = mb.kv_cache_bytes(2_048) - mb.kv_cache_bytes(1_536)
        step2 = mb.kv_cache_bytes(4_096) - mb.kv_cache_bytes(3_584)
        self.assertEqual(step1, step2)

    def test_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            mb.kv_cache_bytes(1_024, mode="bogus")


class TestRoofline(unittest.TestCase):
    def test_bytes_per_step_identity(self) -> None:
        r = mb.decode_ceiling("colab_nvidia_l4", batch=4, seq_len=2_048)
        self.assertEqual(r.bytes_per_step, r.weight_bytes + 4 * r.kv_bytes)

    def test_tokens_per_s_is_min_of_bounds(self) -> None:
        for hw in mb.HARDWARE:
            for batch in (1, 16):
                r = mb.decode_ceiling(hw, batch=batch, seq_len=2_048)
                self.assertAlmostEqual(
                    r.tokens_per_s, min(r.memory_tok_s, r.compute_tok_s)
                )
                self.assertGreater(r.tokens_per_s, 0)

    def test_memory_bound_on_all_three_devices(self) -> None:
        for hw in mb.HARDWARE:
            r = mb.decode_ceiling(hw, batch=1, seq_len=2_048)
            self.assertEqual(r.bottleneck, "memory")

    def test_decreasing_in_context(self) -> None:
        vals = [
            mb.decode_ceiling("colab_nvidia_l4", seq_len=t).tokens_per_s
            for t in (512, 2_048, 4_096)
        ]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_scales_with_bandwidth(self) -> None:
        l4 = mb.decode_ceiling("colab_nvidia_l4").memory_tok_s
        rx = mb.decode_ceiling("local_amd_rx_7600").memory_tok_s
        rtx = mb.decode_ceiling("lab_rtx_2060_super").memory_tok_s
        self.assertLess(l4, rtx)
        self.assertLess(rx, rtx)
        self.assertAlmostEqual(rtx / l4, 448 / 300)

    def test_batching_amortizes_weights(self) -> None:
        b1 = mb.decode_ceiling("colab_nvidia_l4", batch=1).tokens_per_s
        b16 = mb.decode_ceiling("colab_nvidia_l4", batch=16).tokens_per_s
        self.assertGreater(b16, b1)
        self.assertLess(b16, 16 * b1)

    def test_l2_resident_is_upper_bound(self) -> None:
        for hw in mb.HARDWARE:
            pess = mb.decode_ceiling(hw, l2_resident=False).tokens_per_s
            opt = mb.decode_ceiling(hw, l2_resident=True).tokens_per_s
            self.assertGreaterEqual(opt, pess)
            self.assertLess(
                mb.weights_per_decode_step(l2_resident=True),
                mb.weights_per_decode_step(l2_resident=False),
            )

    def test_recurrent_block_exceeds_all_l2_caches(self) -> None:
        rec_bytes = mb.block_params(mb.N_INPUT, mb.N_RECURRENT) * 2
        for hw in mb.HARDWARE.values():
            self.assertGreater(rec_bytes, hw.l2_bytes)

    def test_loops_one_time_weights(self) -> None:
        once = mb.weights_per_decode_step(loops=1)
        twice = mb.weights_per_decode_step(loops=2)
        rec = mb.block_params(mb.N_INPUT, mb.N_RECURRENT) * 2
        self.assertEqual(twice - once, rec)

    def test_quantization_lifts_memory_ceiling(self) -> None:
        bf16 = mb.decode_ceiling("colab_nvidia_l4", precision="bf16", seq_len=2_048)
        int4 = mb.decode_ceiling("colab_nvidia_l4", precision="int4", seq_len=2_048)
        self.assertGreater(int4.tokens_per_s, bf16.tokens_per_s)
        self.assertEqual(int4.kv_bytes, bf16.kv_bytes)

    def test_invalid_batch(self) -> None:
        with self.assertRaises(ValueError):
            mb.decode_ceiling("colab_nvidia_l4", batch=0)


class TestMegazord(unittest.TestCase):
    def test_profile_ordering(self) -> None:
        cons = mb.megazord("conservative")["discounted_product"]
        real = mb.megazord("realistic")["discounted_product"]
        ceil = mb.megazord("ceiling")["discounted_product"]
        self.assertLess(cons, real)
        self.assertLess(real, ceil)

    def test_discounts_reduce_product(self) -> None:
        for profile in ("conservative", "realistic", "ceiling"):
            m = mb.megazord(profile)
            self.assertLess(m["discounted_product"], m["raw_product"])
            self.assertGreater(m["discounted_product"], 1.0)

    def test_no_discount_equals_raw(self) -> None:
        m = mb.megazord("realistic", discount_token=1.0, discount_spec=1.0)
        self.assertAlmostEqual(m["discounted_product"], m["raw_product"])

    def test_quantization_is_separable(self) -> None:
        m = mb.megazord("realistic", quant_multiplier=3.0)
        base = mb.megazord("realistic")
        self.assertAlmostEqual(m["with_quantization"], base["discounted_product"] * 3.0)
        self.assertAlmostEqual(m["discounted_product"], base["discounted_product"])

    def test_axis_values(self) -> None:
        m = mb.megazord("ceiling")
        self.assertEqual(m["A"], 2.4)
        self.assertEqual(m["C"], 1.556)
        self.assertEqual(m["D"], 2.2)

    def test_invalid_profile(self) -> None:
        with self.assertRaises(ValueError):
            mb.megazord("impossible")


class TestQuantizationMultiplier(unittest.TestCase):
    def test_weights_only_matches_byte_ratio(self) -> None:
        ratio = mb.weights_per_decode_step("bf16", mb.VOCAB_SIZE) / mb.weights_per_decode_step(
            "int4", mb.F5_PRUNED_VOCAB
        )
        self.assertAlmostEqual(mb.quantization_multiplier_weights_only(), ratio)
        self.assertGreater(ratio, 4.0)

    def test_kv_context_shrinks_multiplier(self) -> None:
        m512 = mb.quantization_multiplier(512)
        m4096 = mb.quantization_multiplier(4_096)
        self.assertGreater(m512, m4096)
        self.assertGreater(m4096, 1.0)

    def test_identity(self) -> None:
        t = 2_048
        base = mb.weights_per_decode_step("bf16") + mb.kv_cache_bytes(t)
        opt = mb.weights_per_decode_step("int4", mb.F5_PRUNED_VOCAB) + mb.kv_cache_bytes(t)
        self.assertAlmostEqual(mb.quantization_multiplier(t), base / opt)


class TestAmdahl(unittest.TestCase):
    def test_monotonic_in_cot(self) -> None:
        vals = [mb.amdahl(c).speedup for c in (5_000, 2_200, 1_000, 500, 100, 0)]
        self.assertEqual(vals, sorted(vals))

    def test_base_is_unity(self) -> None:
        a = mb.amdahl(mb.BASE_TOTAL_TOKENS - mb.ANSWER_TOKENS)
        self.assertAlmostEqual(a.speedup, 1.0)
        self.assertAlmostEqual(a.prefill_share + a.answer_share + a.cot_share, 1.0)

    def test_limit_is_zero_cot(self) -> None:
        self.assertAlmostEqual(mb.amdahl_limit(), mb.amdahl(0.0).speedup)
        self.assertGreater(mb.amdahl_limit(), 1.0)

    def test_per_token_speed_helps(self) -> None:
        slow = mb.amdahl(1_000, 1.0).speedup
        fast = mb.amdahl(1_000, 2.0).speedup
        self.assertGreater(fast, slow)

    def test_faster_per_token_raises_limit(self) -> None:
        self.assertGreater(mb.amdahl_limit(2.0), mb.amdahl_limit(1.0))

    def test_answer_dominates_once_cot_is_small(self) -> None:
        a = mb.amdahl(0.0)
        self.assertGreater(a.answer_share + a.prefill_share, 0.99)

    def test_invalid_speed(self) -> None:
        with self.assertRaises(ValueError):
            mb.amdahl(100, 0.0)


class TestReportAndCLI(unittest.TestCase):
    def test_build_report_structure(self) -> None:
        rep = mb.build_report(seq_lens=(512, 2_048), batches=(1,), loops=1)
        self.assertIn("parameters", rep)
        self.assertIn("roofline", rep)
        self.assertIn("megazord", rep)
        self.assertIn("amdahl", rep)
        self.assertEqual(rep["architecture"]["loops"], 1)
        self.assertEqual(rep["architecture"]["sublayer_executions"], 72)
        self.assertTrue(rep["roofline"])
        for row in rep["roofline"]:
            self.assertGreaterEqual(row["tokens_per_s"], 0)

    def test_cli_text(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, cwd=str(ROOT), timeout=120
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Roofline", proc.stdout)
        self.assertIn("Megazord", proc.stdout)
        self.assertIn("Amdahl", proc.stdout)

    def test_cli_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--json", "--loops", "1", "--kv-mode", "last_loop"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rep = json.loads(proc.stdout)
        self.assertEqual(rep["architecture"]["loops"], 1)
        self.assertEqual(rep["architecture"]["kv_mode"], "last_loop")
        self.assertEqual(rep["parameters"]["total"], 3_975_229_440)

    def test_cli_rejects_bad_kv_mode(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--kv-mode", "bogus"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=120,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
