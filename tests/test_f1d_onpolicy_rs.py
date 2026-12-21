"""Unit tests for F1d on-policy Best-of-N rejection sampling (CPU only)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import f1d_onpolicy_rejection_sampling as f1d

THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"


def _rollout(
    index: int,
    *,
    cot: int,
    total: int | None = None,
    passed: bool = True,
    empty: bool = False,
    truncated: bool = False,
) -> dict:
    return {
        "index": index,
        "cot": f"reasoning {index}",
        "answer": f"```python\nprint({index})\n```",
        "n_cot_tokens": cot,
        "n_total_tokens": total if total is not None else cot + 10,
        "all_passed": passed,
        "empty_cot": empty,
        "truncated": truncated,
    }


class TestParseRollout(unittest.TestCase):
    def test_full_think_block(self) -> None:
        parsed = f1d.parse_rollout(f"reasoning here{THINK_CLOSE}\n```python\nprint(1)\n```")
        self.assertEqual(parsed["cot"], "reasoning here")
        self.assertIn("print(1)", parsed["answer"])
        self.assertFalse(parsed["empty_cot"])
        self.assertFalse(parsed["truncated"])

    def test_explicit_open_tag(self) -> None:
        parsed = f1d.parse_rollout(f"{THINK_OPEN}abc{THINK_CLOSE}answer")
        self.assertEqual(parsed["cot"], "abc")
        self.assertEqual(parsed["answer"], "answer")

    def test_empty_cot(self) -> None:
        parsed = f1d.parse_rollout(f"{THINK_CLOSE}\n```python\nprint(2)\n```")
        self.assertEqual(parsed["cot"], "")
        self.assertTrue(parsed["empty_cot"])
        self.assertFalse(parsed["truncated"])

    def test_truncated_without_close(self) -> None:
        parsed = f1d.parse_rollout("half a thought, then the budget ran out")
        self.assertTrue(parsed["truncated"])
        self.assertEqual(parsed["answer"], "")
        self.assertFalse(parsed["empty_cot"])

    def test_plain_answer_when_prompt_did_not_end_with_think(self) -> None:
        parsed = f1d.parse_rollout("just an answer", prompt_ended_with_think=False)
        self.assertFalse(parsed["truncated"])
        self.assertEqual(parsed["answer"], "just an answer")


class TestExtractCode(unittest.TestCase):
    def test_python_fence(self) -> None:
        self.assertEqual(
            f1d.extract_python_code("blah\n```python\nprint(1)\n```\nbye"),
            "print(1)",
        )

    def test_bare_fence(self) -> None:
        self.assertEqual(f1d.extract_python_code("```\nx = 2\n```"), "x = 2")

    def test_raw_code(self) -> None:
        self.assertEqual(f1d.extract_python_code("print(3)\n"), "print(3)")

    def test_last_fence_wins(self) -> None:
        answer = "```python\n# YOUR CODE HERE\n```\n```python\nprint(42)\n```"
        self.assertEqual(f1d.extract_python_code(answer), "print(42)")


class TestRunTests(unittest.TestCase):
    def test_passing_solution(self) -> None:
        tests = [{"input": "2 3\n", "output": "5\n"}, {"input": "1 1\n", "output": "2\n"}]
        code = "a, b = map(int, input().split())\nprint(a + b)\n"
        out = f1d.run_tests(code, tests, timeout=5.0)
        self.assertTrue(out["all_passed"])
        self.assertEqual(out["n_passed"], 2)

    def test_wrong_output(self) -> None:
        out = f1d.run_tests("print(0)", [{"input": "", "output": "1"}], timeout=5.0)
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["results"][0]["error"], "wrong_output")

    def test_syntax_error(self) -> None:
        out = f1d.run_tests("def (", [{"input": "", "output": ""}], timeout=5.0)
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["results"][0]["error"], "runtime_error")

    def test_runtime_error(self) -> None:
        out = f1d.run_tests("raise RuntimeError('boom')", [{"input": "", "output": ""}], timeout=5.0)
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["results"][0]["error"], "runtime_error")

    def test_timeout(self) -> None:
        out = f1d.run_tests(
            "import time\ntime.sleep(10)\nprint('late')",
            [{"input": "", "output": "late"}],
            timeout=0.3,
        )
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["results"][0]["error"], "timeout")

    def test_no_tests_is_not_passing(self) -> None:
        out = f1d.run_tests("print(1)", [], timeout=5.0)
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["error"], "no_tests")

    def test_empty_code_is_not_passing(self) -> None:
        out = f1d.run_tests("   ", [{"input": "", "output": ""}], timeout=5.0)
        self.assertFalse(out["all_passed"])
        self.assertEqual(out["error"], "empty_code")

    def test_output_lines_are_stripped(self) -> None:
        out = f1d.run_tests("print('  a  ')\nprint('b')", [{"input": "", "output": "a\nb\n"}], timeout=5.0)
        self.assertTrue(out["all_passed"])


class TestSelection(unittest.TestCase):
    def test_picks_shortest_passing(self) -> None:
        rollouts = [_rollout(0, cot=300), _rollout(1, cot=100), _rollout(2, cot=200)]
        chosen = f1d.select_shortest_passing_rollout(rollouts)
        self.assertEqual(chosen["index"], 1)

    def test_ignores_failing_shorter_rollout(self) -> None:
        rollouts = [_rollout(0, cot=50, passed=False), _rollout(1, cot=150)]
        self.assertEqual(f1d.select_shortest_passing_rollout(rollouts)["index"], 1)

    def test_ignores_empty_cot(self) -> None:
        rollouts = [_rollout(0, cot=0, empty=True), _rollout(1, cot=120)]
        self.assertEqual(f1d.select_shortest_passing_rollout(rollouts)["index"], 1)

    def test_ignores_truncated(self) -> None:
        rollouts = [_rollout(0, cot=80, truncated=True), _rollout(1, cot=120)]
        self.assertEqual(f1d.select_shortest_passing_rollout(rollouts)["index"], 1)

    def test_ignores_below_min_cot(self) -> None:
        rollouts = [_rollout(0, cot=10), _rollout(1, cot=64)]
        self.assertEqual(f1d.select_shortest_passing_rollout(rollouts, min_cot_tokens=64)["index"], 1)

    def test_respects_max_cot(self) -> None:
        rollouts = [_rollout(0, cot=5000), _rollout(1, cot=900)]
        chosen = f1d.select_shortest_passing_rollout(rollouts, min_cot_tokens=64, max_cot_tokens=4096)
        self.assertEqual(chosen["index"], 1)

    def test_zero_max_cot_means_no_cap(self) -> None:
        rollouts = [_rollout(0, cot=9000)]
        chosen = f1d.select_shortest_passing_rollout(rollouts, min_cot_tokens=64, max_cot_tokens=0)
        self.assertEqual(chosen["index"], 0)

    def test_no_candidate_returns_none(self) -> None:
        self.assertIsNone(f1d.select_shortest_passing_rollout([_rollout(0, cot=1, passed=False)]))

    def test_tie_break_total_tokens_then_index(self) -> None:
        rollouts = [
            _rollout(0, cot=100, total=200),
            _rollout(1, cot=100, total=150),
            _rollout(2, cot=100, total=150),
        ]
        chosen = f1d.select_shortest_passing_rollout(rollouts)
        self.assertEqual(chosen["index"], 1)


class TestSftSchema(unittest.TestCase):
    def _row(self) -> dict:
        rollout = _rollout(3, cot=128, total=400)
        return f1d.make_sft_row(
            task_id="taco/1",
            problem="Sum two ints",
            user_prompt=f1d.build_user_prompt("Sum two ints"),
            rollout=rollout,
        )

    def test_required_fields(self) -> None:
        row = self._row()
        for key in ("task_id", "problem", "system", "user", "cot", "answer", "n_cot_tokens",
                    "n_total_tokens", "empty_cot"):
            self.assertIn(key, row)
        self.assertFalse(row["empty_cot"])

    def test_f1b_row_to_messages_accepts_row(self) -> None:
        try:
            import f1b_sft_lora_colab as f1b
        except Exception:  # noqa: BLE001 - torch/peft missing: check exact fields instead
            f1b = None
        row = self._row()
        if f1b is not None:
            messages, payload = f1b._row_to_messages(row)
            self.assertEqual(messages[-1]["role"], "user")
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(payload, (row["cot"], row["answer"]))
        else:
            # Equivalent exact contract of f1b._row_to_messages for this schema.
            self.assertIsNotNone(row.get("user"))
            self.assertIn("cot", row)
            self.assertIn("answer", row)
            messages = [{"role": "system", "content": row["system"]},
                        {"role": "user", "content": row["user"]}]
            self.assertEqual(messages[-1]["role"], "user")

    def test_row_serializes_as_jsonl(self) -> None:
        line = json.dumps(self._row(), ensure_ascii=False)
        self.assertEqual(json.loads(line)["task_id"], "taco/1")


class TestCli(unittest.TestCase):
    def test_defaults(self) -> None:
        args = f1d.parse_args([])
        self.assertEqual(args.mode, "dry-run")
        self.assertEqual(args.problems, "data/f1a/problems_v2.jsonl")
        self.assertEqual(args.n_samples, 8)
        self.assertEqual(args.min_think_tokens, 16)
        self.assertEqual(args.min_cot_tokens, 64)
        self.assertEqual(args.max_cot_tokens, 4096)
        self.assertEqual(args.max_new_tokens, 8192)
        self.assertEqual(args.temperature, 1.0)
        self.assertEqual(args.top_p, 0.95)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.n_loops, 2)
        self.assertEqual(args.test_timeout, 2.0)
        self.assertEqual(args.workers, 4)
        self.assertEqual(args.limit_problems, 0)
        self.assertIsNone(args.merged_dir)
        self.assertIsNone(args.output_jsonl)

    def test_run_mode_requires_merged_dir(self) -> None:
        with self.assertRaises(SystemExit):
            f1d.main(["--mode", "run"])

    def test_max_cot_below_min_cot_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            f1d.main(["--mode", "dry-run", "--min-cot-tokens", "100", "--max-cot-tokens", "50"])

    def test_dry_run_end_to_end(self) -> None:
        row = {
            "task_id": "t/1",
            "problem": "Read two ints and print their sum.",
            "tests": [{"input": "1 2\n", "output": "3\n"}],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "problems.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            out = Path(td) / "out.jsonl"
            rc = f1d.main(
                [
                    "--mode", "dry-run",
                    "--problems", str(path),
                    "--output-jsonl", str(out),
                    "--limit-problems", "1",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists(), "dry-run must not write the SFT output")

    def test_dry_run_uses_limit_problems(self) -> None:
        rows = [
            {"task_id": f"t/{i}", "problem": "p", "tests": [{"input": "", "output": ""}]}
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "problems.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            args = f1d.parse_args(
                ["--mode", "dry-run", "--problems", str(path), "--limit-problems", "2"]
            )
            stats = f1d._dry_run(args)
            self.assertEqual(stats["n_problems"], 2)


class TestStats(unittest.TestCase):
    def test_stats_shape_and_zero_empty(self) -> None:
        args = f1d.parse_args([])
        rows = [
            f1d.make_sft_row(
                task_id="t/1", problem="p", user_prompt="u",
                rollout=_rollout(0, cot=100, total=300),
            )
        ]
        stats = f1d.compute_stats(
            rows=rows, n_problems=1, pass_at_n=1.0, n_empty_cot_rollouts=2,
            n_rejected_too_short=3, n_rejected_too_long=0, n_rollouts=8,
            wall_s=1.5, args=args,
        )
        self.assertEqual(stats["n_selected"], 1)
        self.assertEqual(stats["n_empty_cot"], 0)
        self.assertEqual(stats["n_empty_cot_rollouts"], 2)
        self.assertEqual(stats["n_rejected_too_short"], 3)
        self.assertEqual(stats["mean_cot_tokens"], 100.0)
        self.assertEqual(stats["median_cot_tokens"], 100.0)
        self.assertEqual(stats["p90_cot_tokens"], 100.0)

    def test_p90(self) -> None:
        self.assertEqual(f1d._p90([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 9.0)
        self.assertEqual(f1d._p90([]), 0.0)


class _FakeReq:
    def __init__(self, outputs: list) -> None:
        self.outputs = outputs


class _RecordingFile:
    """Wraps a real file handle and counts flush calls."""

    def __init__(self, fh) -> None:
        self._fh = fh
        self.flushes = 0

    def write(self, data: str) -> int:
        return self._fh.write(data)

    def flush(self) -> None:
        self.flushes += 1
        self._fh.flush()

    def fileno(self) -> int:
        return self._fh.fileno()


def _counters(*, empty: int = 0, short: int = 0, long: int = 0) -> dict:
    return {
        "n_empty_cot_rollouts": empty,
        "n_rejected_too_short": short,
        "n_rejected_too_long": long,
    }


class TestChunking(unittest.TestCase):
    def test_partitions_with_remainder(self) -> None:
        self.assertEqual(f1d._chunk_items(list(range(7)), 3), [[0, 1, 2], [3, 4, 5], [6]])

    def test_non_positive_chunk_size_is_single_batch(self) -> None:
        self.assertEqual(f1d._chunk_items([1, 2, 3], 0), [[1, 2, 3]])
        self.assertEqual(f1d._chunk_items([1, 2, 3], -5), [[1, 2, 3]])

    def test_chunk_larger_than_input(self) -> None:
        self.assertEqual(f1d._chunk_items([1, 2], 10), [[1, 2]])

    def test_empty(self) -> None:
        self.assertEqual(f1d._chunk_items([], 3), [])


class TestChunkCli(unittest.TestCase):
    def test_defaults(self) -> None:
        args = f1d.parse_args([])
        self.assertEqual(args.chunk_size, 25)
        self.assertFalse(args.resume)

    def test_flags_parse(self) -> None:
        args = f1d.parse_args(["--chunk-size", "0", "--resume"])
        self.assertEqual(args.chunk_size, 0)
        self.assertTrue(args.resume)


class TestChunkedSaving(unittest.TestCase):
    def _args(self):
        return f1d.parse_args(["--min-cot-tokens", "0"])

    def _problems(self, n: int) -> list[dict]:
        return [
            {"task_id": f"t/{i}", "problem": f"problem {i}", "tests": [{"input": "", "output": ""}]}
            for i in range(n)
        ]

    def test_incremental_flush_and_checkpoint_after_each_chunk(self) -> None:
        problems = self._problems(4)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.jsonl"
            done = f1d._done_ids_path(out)
            fsync_calls: list[int] = []
            real_fsync = os.fsync

            def counting_fsync(fd: int) -> None:
                fsync_calls.append(fd)
                real_fsync(fd)

            with out.open("w", encoding="utf-8") as raw:
                rec = _RecordingFile(raw)
                snapshots: list[tuple[int, int]] = []

                out_fd = raw.fileno()

                def generate(prompts):
                    snapshots.append(
                        (rec.flushes, sum(1 for fd in fsync_calls if fd == out_fd))
                    )
                    return [_FakeReq([]) for _ in prompts]

                def evaluate(problem, req):
                    return [_rollout(0, cot=100)], _counters()

                with mock.patch.object(f1d.os, "fsync", side_effect=counting_fsync):
                    f1d._process_chunks(
                        args=self._args(),
                        chunks=f1d._chunk_items(problems, 2),
                        tokenizer=object(),
                        generate_fn=generate,
                        evaluate_fn=evaluate,
                        out_fh=rec,
                        done_ids=set(),
                        done_path=done,
                        stats_path=None,
                        total_problems=4,
                        t_start=time.time(),
                    )

            # Chunk 2 starts only after chunk 1 was flushed + fsynced.
            self.assertEqual(snapshots, [(0, 0), (1, 1)])
            self.assertEqual(rec.flushes, 2)
            self.assertEqual(sum(1 for fd in fsync_calls if fd == out_fd), 2)
            self.assertEqual(f1d._load_done_ids(done), {"t/0", "t/1", "t/2", "t/3"})
            self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), 4)

    def test_resume_skips_selected_and_zero_pass_without_duplicating(self) -> None:
        problems = self._problems(4)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.jsonl"
            done = f1d._done_ids_path(out)
            kept = f1d.make_sft_row(
                task_id="t/1", problem="problem 1", user_prompt="u", rollout=_rollout(0, cot=100)
            )
            out.write_text(json.dumps(kept) + "\n", encoding="utf-8")
            # t/0 was attempted but had 0 passing rollouts: only in the companion file.
            f1d._atomic_write_json(done, ["t/0", "t/1"])

            state = f1d._init_run_state(out, problems, resume=True)
            self.assertEqual([p["task_id"] for p in state["remaining"]], ["t/2", "t/3"])
            self.assertEqual(state["mode"], "a")

            generated: list[str] = []

            def generate(prompts):
                generated.extend(prompts)
                return [_FakeReq([]) for _ in prompts]

            def evaluate(problem, req):
                return [_rollout(0, cot=100)], _counters()

            with out.open(state["mode"], encoding="utf-8") as raw:
                f1d._process_chunks(
                    args=self._args(),
                    chunks=f1d._chunk_items(state["remaining"], 10),
                    tokenizer=object(),
                    generate_fn=generate,
                    evaluate_fn=evaluate,
                    out_fh=raw,
                    done_ids=state["done_ids"],
                    done_path=state["done_path"],
                    stats_path=None,
                    total_problems=4,
                    t_start=time.time(),
                    existing_rows=state["existing_rows"],
                )

            self.assertEqual(len(generated), 2)  # only t/2 and t/3 were generated
            ids = [
                json.loads(line)["task_id"]
                for line in out.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(ids, ["t/1", "t/2", "t/3"])  # no duplicate t/1
            self.assertEqual(f1d._load_done_ids(done), {"t/0", "t/1", "t/2", "t/3"})

    def test_resume_falls_back_to_output_task_ids(self) -> None:
        problems = self._problems(3)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.jsonl"
            row = f1d.make_sft_row(
                task_id="t/0", problem="p", user_prompt="u", rollout=_rollout(0, cot=100)
            )
            out.write_text(json.dumps(row) + "\n", encoding="utf-8")
            state = f1d._init_run_state(out, problems, resume=True)
            self.assertEqual([p["task_id"] for p in state["remaining"]], ["t/1", "t/2"])

    def test_fresh_run_overwrites_output_and_clears_done_ids(self) -> None:
        problems = self._problems(2)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.jsonl"
            done = f1d._done_ids_path(out)
            out.write_text('{"task_id": "stale"}\n', encoding="utf-8")
            f1d._atomic_write_json(done, ["stale"])

            state = f1d._init_run_state(out, problems, resume=False)
            self.assertEqual(state["mode"], "w")
            self.assertEqual(state["done_ids"], set())
            self.assertEqual([p["task_id"] for p in state["remaining"]], ["t/0", "t/1"])
            self.assertFalse(done.exists())

            stats_path = Path(td) / "stats.json"
            with out.open(state["mode"], encoding="utf-8") as raw:
                f1d._process_chunks(
                    args=self._args(),
                    chunks=f1d._chunk_items(state["remaining"], 10),
                    tokenizer=object(),
                    generate_fn=lambda prompts: [_FakeReq([]) for _ in prompts],
                    evaluate_fn=lambda problem, req: ([_rollout(0, cot=100)], _counters()),
                    out_fh=raw,
                    done_ids=state["done_ids"],
                    done_path=state["done_path"],
                    stats_path=stats_path,
                    total_problems=2,
                    t_start=time.time(),
                )

            ids = [
                json.loads(line)["task_id"]
                for line in out.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(ids, ["t/0", "t/1"])
            self.assertTrue(stats_path.exists())


if __name__ == "__main__":
    unittest.main()
