"""CPU-only unit tests for scripts/eval_move37_twophase_vllm.py (0 CU, no torch/vLLM).

Covers the v1 blueprint of
docs/f2/MOVE37_VLLM_FEASIBILITY_2026-12-20.md:
  - Phase-2 prompt stitching (normal close, duplicate close, post-close junk,
    truncated think force-close/skip, empty CoT, stop-token excluded from text)
  - think-truncation detection from text / token ids / finish_reason
  - effective sublayer accounting: S(1)=72, S(2)=112, all-think -> 72,
    all-code -> 112, exact mixed formula, FLOP estimate
  - Think-Guard logits processor parity with eval_ood_ablations_vllm.py
  - two-phase core wiring (Phase-2 prompts, per-problem wall shares)
  - `--mode dry-run` CLI end-to-end + summary JSON schema
  - `--mode run` argument validation without a GPU

Stdlib unittest only.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


two = _load("eval_move37_twophase_vllm", Path("scripts") / "eval_move37_twophase_vllm.py")
ref = _load("eval_ood_ablations_vllm_ref", Path("scripts") / "eval_ood_ablations_vllm.py")

CLOSE = two.THINK_CLOSE

SUMMARY_KEYS = (
    "script", "mode", "tag", "bench", "n", "pass1", "cot_mean", "code_mean",
    "total_mean", "trunc_rate", "think_trunc_rate", "empty_cot_rate",
    "phase1_wall_s", "phase2_wall_s", "total_wall_s", "wall_s",
    "effective_sublayers_per_token", "sublayer_tokens", "est_flops",
    "est_tflops", "thinking_pass1", "empty_cot_pass1", "n_thinking",
    "n_empty_cot", "n_phase2", "stitch", "think_guard", "sampling",
    "definitions", "per_problem_jsonl", "torch_used", "compute_units",
)

RECORD_KEYS = (
    "task_id", "passed", "error_type", "n_cot_tokens", "n_code_tokens",
    "n_total_tokens", "empty_cot", "truncated", "think_truncated",
    "skipped_phase2", "loops_think", "loops_code",
    "effective_sublayers_per_token", "phase1_wall_s", "phase2_wall_s",
    "total_wall_s", "latency_s", "backend",
)

TIMING_KEYS = {"phase1_wall_s", "phase2_wall_s", "total_wall_s", "wall_s", "latency_s", "tok_per_s"}


def _strip_timing(obj):
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


class TestStitchPrompt(unittest.TestCase):
    def test_normal_close_appended_once(self):
        s = two.stitch_phase2_prompt("PROMPT", "We add.\n")
        self.assertEqual(s.prompt, f"PROMPTWe add.{CLOSE}\n")
        self.assertEqual(s.continuation, f"We add.{CLOSE}\n")
        self.assertEqual(s.continuation.count(CLOSE), 1)
        self.assertFalse(s.think_truncated)
        self.assertFalse(s.forced_close)
        self.assertFalse(s.skipped)
        self.assertTrue(s.close_appended)
        self.assertEqual(s.duplicates_removed, 0)

    def test_existing_close_kept_once(self):
        s = two.stitch_phase2_prompt("P", f"cot{CLOSE}")
        self.assertEqual(s.continuation, f"cot{CLOSE}\n")
        self.assertEqual(s.duplicates_removed, 0)

    def test_duplicate_close_collapsed(self):
        s = two.stitch_phase2_prompt("P", f"cot{CLOSE}{CLOSE}\n")
        self.assertEqual(s.continuation, f"cot{CLOSE}\n")
        self.assertEqual(s.continuation.count(CLOSE), 1)
        self.assertEqual(s.duplicates_removed, 1)
        self.assertFalse(s.close_appended)

    def test_post_close_junk_dropped(self):
        s = two.stitch_phase2_prompt("P", f"cot{CLOSE}def junk():")
        self.assertEqual(s.continuation, f"cot{CLOSE}\n")
        self.assertEqual(s.duplicates_removed, 0)

    def test_empty_cot(self):
        s = two.stitch_phase2_prompt("P", "")
        self.assertEqual(s.continuation, f"{CLOSE}\n")
        self.assertEqual(s.prompt, f"P{CLOSE}\n")
        self.assertFalse(s.think_truncated)
        self.assertTrue(s.close_appended)

    def test_stop_token_excluded_from_text(self):
        # Phase 1 stopped on </think> but vLLM omitted it from the text.
        s = two.stitch_phase2_prompt("P", "Reasoning done.", truncated=False)
        self.assertEqual(s.continuation, f"Reasoning done.{CLOSE}\n")
        self.assertTrue(s.close_appended)
        self.assertFalse(s.forced_close)
        self.assertFalse(s.think_truncated)

    def test_truncated_force_close(self):
        s = two.stitch_phase2_prompt("P", "long think", truncated=True)
        self.assertEqual(s.continuation, f"long think{CLOSE}\n")
        self.assertTrue(s.think_truncated)
        self.assertTrue(s.forced_close)
        self.assertFalse(s.skipped)

    def test_truncated_skip(self):
        s = two.stitch_phase2_prompt(
            "P", "long think", truncated=True, force_close_truncated=False
        )
        self.assertTrue(s.skipped)
        self.assertTrue(s.think_truncated)
        self.assertIsNone(s.prompt)
        self.assertEqual(s.continuation, "")

    def test_no_appended_newline(self):
        s = two.stitch_phase2_prompt("P", "cot", append_newline=False)
        self.assertEqual(s.continuation, f"cot{CLOSE}")


class TestThinkTruncation(unittest.TestCase):
    def test_length_without_close_is_truncated(self):
        self.assertTrue(two.is_think_truncated("abc", [1, 2, 3], "length"))

    def test_stop_is_never_truncated(self):
        self.assertFalse(two.is_think_truncated("abc", [1, 2, 3], "stop"))

    def test_close_in_text_is_not_truncated(self):
        self.assertFalse(two.is_think_truncated(f"abc{CLOSE}", [1, 2, 3], "length"))

    def test_close_in_token_ids_is_not_truncated(self):
        self.assertFalse(two.is_think_truncated("abc", [1, 13], "length"))

    def test_no_token_ids_falls_back_to_text(self):
        self.assertTrue(two.is_think_truncated("abc", None, "length"))


class TestSublayerAccounting(unittest.TestCase):
    def test_sublayers_l1_l2(self):
        cfg = two.DEFAULT_SUBLAYERS
        self.assertEqual(cfg.sublayers(1), 72)
        self.assertEqual(cfg.sublayers(2), 112)
        self.assertEqual(cfg.sublayers(4), 192)
        self.assertEqual(two.N_INPUT_LAYERS + two.N_OUTPUT_LAYERS, 32)

    def test_sublayers_rejects_zero_loops(self):
        with self.assertRaises(ValueError):
            two.DEFAULT_SUBLAYERS.sublayers(0)

    def test_custom_layout(self):
        cfg = two.SublayerConfig(n_input=2, n_recurrent=3, n_output=1)
        self.assertEqual((cfg.sublayers(1), cfg.sublayers(2)), (6, 9))

    def test_all_think_is_72(self):
        self.assertEqual(two.effective_sublayers_per_token(100, 0), 72.0)

    def test_all_code_is_112(self):
        self.assertEqual(two.effective_sublayers_per_token(0, 100), 112.0)

    def test_mixed_exact_formula(self):
        # (72*100 + 112*50) / 150 = 12800 / 150
        self.assertAlmostEqual(
            two.effective_sublayers_per_token(100, 50), 12800 / 150, places=6
        )

    def test_zero_total_is_none(self):
        self.assertIsNone(two.effective_sublayers_per_token(0, 0))

    def test_work_accounting(self):
        w = two.work_accounting(100, 50)
        self.assertEqual(w["sublayer_tokens"], 12800)
        self.assertEqual(w["total_tokens"], 150)
        self.assertAlmostEqual(w["effective_sublayers_per_token"], 12800 / 150, places=6)
        self.assertAlmostEqual(w["flop_per_sublayer_token"], 2 * 4.0e9 / 72)
        self.assertAlmostEqual(w["est_flops"], 12800 * (2 * 4.0e9 / 72))
        self.assertAlmostEqual(w["est_tflops"], w["est_flops"] / 1e12)


class TestMinThinkGuard(unittest.TestCase):
    def _logits(self):
        row = [0.0] * 32
        row[13] = 7.0
        return row

    def test_masks_before_min(self):
        proc = two.MinThinkLogitsProcessor(13, 16)
        row = self._logits()
        proc([1, 2, 3], row)
        self.assertEqual(row[13], float("-inf"))

    def test_allows_at_min(self):
        proc = two.MinThinkLogitsProcessor(13, 16)
        row = self._logits()
        proc(list(range(16)), row)
        self.assertEqual(row[13], 7.0)

    def test_three_arg_convention(self):
        proc = two.MinThinkLogitsProcessor(13, 4)
        row = self._logits()
        proc([9, 9], [1, 2, 3], row)
        self.assertEqual(row[13], float("-inf"))

    def test_batch_dim(self):
        class FakeBatch:
            def __init__(self, rows):
                self.rows = rows

            def __getitem__(self, key):
                if isinstance(key, tuple):
                    return [row[13] for row in self.rows]
                return self.rows[key]

            def __setitem__(self, key, value):
                if isinstance(key, tuple):
                    for row in self.rows:
                        row[13] = value
                else:
                    self.rows[key] = value

        proc = two.MinThinkLogitsProcessor(13, 4)
        batch = FakeBatch([self._logits(), self._logits()])
        proc([1], batch)
        self.assertTrue(all(r[13] == float("-inf") for r in batch.rows))

    def test_parity_with_reference_processor(self):
        ours = two.MinThinkLogitsProcessor(13, 5)
        theirs = ref.MinThinkLogitsProcessor(13, 5)
        for past in ([], [1, 2], list(range(5)), list(range(9))):
            a, b = self._logits(), self._logits()
            ours(past, a)
            theirs(past, b)
            self.assertEqual(a, b)


class TestTwoPhaseCore(unittest.TestCase):
    def _run(self, phase1, phase2, *, force_close=True, n=2):
        problems = [{"task_id": f"t/{i}"} for i in range(n)]
        prompts = [f"PROMPT{i}" for i in range(n)]
        return two._two_phase_core(
            problems,
            prompts,
            phase1_generate=lambda _ps: list(phase1),
            phase2_generate=lambda ps: (self.seen.extend(ps), list(phase2))[1],
            count_cot=lambda o: two.count_cot_token_ids(o.token_ids or []),
            count_code=lambda o: len(o.token_ids or []),
            extract_answer=two.answer_after_close,
            grade=lambda _p, ans: (bool(ans), None),
            force_close_truncated=force_close,
        )

    def setUp(self):
        self.seen = []

    def test_phase2_prompts_are_exact_continuations(self):
        p1 = [
            two.GenOut(f"cot{CLOSE}", [1, 13], "stop"),
            two.GenOut("cot", [2, 3], "stop"),
        ]
        p2 = [two.GenOut("code", [7, 8], "stop"), two.GenOut("code", [7], "stop")]
        records, summary = self._run(p1, p2)
        self.assertEqual(
            self.seen, [f"PROMPT0cot{CLOSE}\n", f"PROMPT1cot{CLOSE}\n"]
        )
        self.assertEqual(summary["n_phase2"], 2)
        self.assertEqual(summary["stitch"]["n_cot_closed"], 1)
        self.assertEqual([r["n_cot_tokens"] for r in records], [1, 2])
        self.assertEqual([r["n_code_tokens"] for r in records], [2, 1])
        self.assertEqual([r["n_total_tokens"] for r in records], [3, 3])
        self.assertTrue(all(r["passed"] for r in records))
        self.assertEqual(set(records[0]) >= set(RECORD_KEYS), True)

    def test_skip_truncated_skips_phase2(self):
        p1 = [two.GenOut("closed", [1, 13], "stop"), two.GenOut("open", [2, 3], "length")]
        p2 = [two.GenOut("code", [7], "stop")]
        records, summary = self._run(p1, p2, force_close=False)
        self.assertEqual(len(self.seen), 1)
        self.assertEqual(summary["n_phase2"], 1)
        self.assertTrue(records[1]["skipped_phase2"])
        self.assertTrue(records[1]["think_truncated"])
        self.assertFalse(records[1]["passed"])
        self.assertEqual(records[1]["error_type"], "think_truncated_skipped")
        self.assertEqual(records[1]["phase2_wall_s"], 0.0)

    def test_per_problem_effective_sublayers(self):
        p1 = [two.GenOut(f"cot{CLOSE}", [1, 13], "stop"), two.GenOut(f"x{CLOSE}", [2, 13], "stop")]
        p2 = [two.GenOut("code", [7, 8, 9], "stop"), two.GenOut("c", [7], "stop")]
        records, summary = self._run(p1, p2)
        self.assertAlmostEqual(records[0]["effective_sublayers_per_token"], (72 * 1 + 112 * 3) / 4, places=6)
        self.assertAlmostEqual(summary["effective_sublayers_per_token"], (72 * 2 + 112 * 4) / 6, places=6)

    def test_phase2_length_marks_truncated(self):
        p1 = [two.GenOut(f"cot{CLOSE}", [1, 13], "stop")] * 2
        p2 = [two.GenOut("code", [7], "length"), two.GenOut("code", [7], "stop")]
        records, _ = self._run(p1, p2)
        self.assertTrue(records[0]["truncated"])
        self.assertFalse(records[1]["truncated"])


class TestDryRun(unittest.TestCase):
    def test_pipeline_schema_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = two.run_dry(output_dir=tmp, tag="drytest", min_think_tokens=8)
            for key in SUMMARY_KEYS:
                self.assertIn(key, summary, key)
            self.assertEqual(summary["mode"], "dry-run")
            self.assertEqual(summary["tag"], "drytest")
            self.assertEqual(summary["bench"], "synthetic")
            self.assertEqual(summary["n"], 6)
            self.assertEqual(summary["compute_units"], 0.0)
            self.assertFalse(summary["torch_used"])
            self.assertAlmostEqual(summary["pass1"], 5 / 6, places=6)
            self.assertAlmostEqual(summary["empty_cot_rate"], 1 / 6, places=6)
            self.assertAlmostEqual(summary["trunc_rate"], 1 / 6, places=6)
            self.assertAlmostEqual(summary["think_trunc_rate"], 1 / 6, places=6)
            self.assertEqual(summary["n_empty_cot"], 1)
            self.assertEqual(summary["n_phase2"], 6)
            self.assertEqual(summary["stitch"]["n_duplicates_removed"], 1)
            self.assertEqual(summary["stitch"]["n_cot_closed"], 5)
            self.assertEqual(summary["stitch"]["n_close_appended"], 5)
            self.assertEqual(summary["stitch"]["n_forced_close"], 1)
            self.assertTrue(summary["think_guard"]["masked_before_min"])
            self.assertTrue(summary["think_guard"]["allowed_at_min"])
            self.assertIsNone(summary["tok_per_s"])
            jsonl = Path(summary["per_problem_jsonl"])
            self.assertTrue(jsonl.exists())
            rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(set(RECORD_KEYS) <= set(row), True, RECORD_KEYS)
                self.assertEqual(row["backend"], "dry-run")
                self.assertEqual((row["loops_think"], row["loops_code"]), (1, 2))

    def test_determinism(self):
        a = two.run_dry(min_think_tokens=8)
        b = two.run_dry(min_think_tokens=8)
        self.assertEqual(json.dumps(_strip_timing(a), sort_keys=True), json.dumps(_strip_timing(b), sort_keys=True))

    def test_skip_mode(self):
        summary = two.run_dry(min_think_tokens=8, force_close_truncated=False)
        self.assertEqual(summary["n_phase2"], 5)
        self.assertEqual(summary["stitch"]["n_skipped"], 1)
        self.assertEqual(summary["stitch"]["n_forced_close"], 0)

    def test_cli_dry_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = two.main(
                    ["--mode", "dry-run", "--output-dir", tmp, "--tag", "t1", "--min-think-tokens", "8"]
                )
            self.assertEqual(rc, 0)
            out = Path(tmp) / "t1_synthetic_summary.json"
            self.assertTrue(out.exists())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["script"], "eval_move37_twophase_vllm")
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["min_think_tokens"], 8)
            self.assertIn("DRY-RUN", buf.getvalue())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("vllm", sys.modules)

    def test_run_mode_requires_merged_dir(self):
        with self.assertRaises(SystemExit):
            two.main(["--mode", "run", "--merged-dir", ""])
        with self.assertRaises(SystemExit):
            two.main(["--mode", "run", "--merged-dir", "C:/definitely/not/here"])

    def test_validate_rejects_bad_budgets(self):
        with self.assertRaises(SystemExit):
            two.main(["--mode", "dry-run", "--min-think-tokens", "4096", "--max-think-tokens", "4096"])


class TestRunModeRegressions(unittest.TestCase):
    """Regressions for the Wave 5 `rc=1` on Colab L4 (vLLM PR #60149)."""

    def test_think_guard_is_native_and_picklable(self):
        # A custom logits processor defined in __main__ cannot be unpickled by
        # the spawned vLLM engine-core process; the guard must use native fields.
        attempts = two._guard_sampling_attempts(13)
        mechanisms = [name for name, _ in attempts]
        self.assertEqual(mechanisms[0], "logit_bias")
        self.assertIn("bad_words", mechanisms)
        self.assertNotIn("logits_processors", mechanisms)
        self.assertEqual(attempts[0][1]["logit_bias"], {13: -100.0})
        self.assertEqual(attempts[1][1]["bad_words"], [two.THINK_CLOSE])

    def test_merge_phase1_stages_concatenates(self):
        first = [
            two.GenOut("a", [1, 2], "length"),
            two.GenOut("b", [3], "stop"),
            two.GenOut("c", None, "length"),
        ]
        second = [two.GenOut("A", [7], "stop"), two.GenOut("C", [9], "length")]
        merged = two._merge_phase1_stages(first, second, [0, 2])
        self.assertEqual([o.text for o in merged], ["aA", "b", "cC"])
        self.assertEqual(merged[0].token_ids, [1, 2, 7])
        self.assertEqual(merged[1].token_ids, [3])
        self.assertIsNone(merged[2].token_ids)  # one side without ids -> None
        self.assertEqual(merged[0].finish_reason, "stop")
        self.assertEqual(merged[2].finish_reason, "length")

    def test_merge_phase1_stages_length_mismatch(self):
        with self.assertRaises(ValueError):
            two._merge_phase1_stages([two.GenOut("a")], [], [0])

    def test_phase2_stop_ids_excludes_unk(self):
        class Tok:
            def __init__(self):
                self.eos_token_id = [2, 3]
                self.unk_token_id = 0

            def convert_tokens_to_ids(self, tok):
                return {"<|im_end|>": 4, "<|endoftext|>": 0}[tok]

        self.assertEqual(two._phase2_stop_ids(Tok()), [2, 3, 4])

    def test_phase2_stop_ids_single_eos(self):
        class Tok:
            eos_token_id = 2
            unk_token_id = 0

            def convert_tokens_to_ids(self, tok):
                return 2

        self.assertEqual(two._phase2_stop_ids(Tok()), [2])

    def test_main_prints_traceback_and_returns_1(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with (
                mock.patch.object(two, "run_vllm", side_effect=RuntimeError("engine boom")),
                contextlib.redirect_stderr(err),
            ):
                rc = two.main(["--mode", "run", "--merged-dir", tmp])
        self.assertEqual(rc, 1)
        text = err.getvalue()
        self.assertIn("Traceback (most recent call last)", text)
        self.assertIn("RuntimeError: engine boom", text)

    def test_dry_run_reports_kv_cache_mode(self):
        self.assertEqual(two.run_dry(kv_cache_mode="last_loop")["kv_cache_mode"], "last_loop")
        self.assertEqual(two.run_dry()["kv_cache_mode"], two.KV_CACHE_MODE)


if __name__ == "__main__":
    unittest.main()
