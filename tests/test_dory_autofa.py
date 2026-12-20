#!/usr/bin/env python3
"""Unit tests for scripts/dory_autofa.py (stdlib unittest only)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dory_autofa as autofa  # noqa: E402

SCRIPT_PATH = SCRIPTS_DIR / "dory_autofa.py"


def _rec(**overrides):
    base = {
        "task_id": "Task/0",
        "passed": False,
        "n_cot_tokens": 100,
        "n_total_tokens": 200,
        "error_type": "WrongAnswer",
        "truncated": False,
    }
    base.update(overrides)
    return base


class TestDetectors(unittest.TestCase):
    def test_special_token_leak(self):
        rec = _rec(answer="def f():\n    return 1\n<|im_end|>")
        hits = autofa.detect_rollout(rec)
        self.assertIn("special_token_leak", hits)  # leaked token also breaks ast.parse
        self.assertEqual(autofa.primary_detector(hits), "special_token_leak")
        self.assertEqual(autofa.detect_rollout(_rec(answer="def f(): return 1  # </think>")), ["special_token_leak"])
        self.assertTrue(autofa.has_special_token_leak("x</think>y"))
        self.assertTrue(autofa.has_special_token_leak("a<think>b"))
        self.assertTrue(autofa.has_special_token_leak("a<|endoftext|>"))
        self.assertFalse(autofa.has_special_token_leak("def f(): return 1"))
        # Only extracted code/answer is inspected, not raw text.
        rec_raw_only = _rec(raw_output="<|im_end|>", answer="def f(): return 1")
        self.assertNotIn("special_token_leak", autofa.detect_rollout(rec_raw_only))

    def test_empty_code_extraction(self):
        rec = _rec(raw_output="some generated text", answer="   \n")
        self.assertEqual(autofa.detect_rollout(rec), ["empty_code_extraction"])
        # Empty raw as well: not a harness extraction bug.
        rec_both_empty = _rec(raw_output="", answer="")
        self.assertNotIn("empty_code_extraction", autofa.detect_rollout(rec_both_empty))
        # No extracted field at all: cannot fire.
        self.assertNotIn("empty_code_extraction", autofa.detect_rollout(_rec(raw_output="hi")))

    def test_truncation(self):
        self.assertEqual(autofa.detect_rollout(_rec(truncated=True)), ["truncation"])
        self.assertEqual(autofa.detect_rollout(_rec(truncated=False, finish_reason="length")), ["truncation"])
        self.assertNotIn("truncation", autofa.detect_rollout(_rec(truncated=False, finish_reason="stop")))

    def test_premature_nothink_and_ultra_short_cot(self):
        self.assertEqual(autofa.detect_rollout(_rec(n_cot_tokens=0)), ["premature_nothink"])
        self.assertEqual(autofa.detect_rollout(_rec(n_cot_tokens=1)), ["ultra_short_cot"])
        self.assertEqual(autofa.detect_rollout(_rec(n_cot_tokens=15)), ["ultra_short_cot"])
        self.assertEqual(autofa.detect_rollout(_rec(n_cot_tokens=16)), ["logic_or_runtime_fail"])
        # Fallback to empty_cot when n_cot_tokens absent.
        rec = {"task_id": "T", "passed": False, "empty_cot": True}
        self.assertIn("premature_nothink", autofa.detect_rollout(rec))

    def test_repetition_4gram_loop(self):
        looped = " ".join(["a b c d"] * 20) + " x"
        rec = _rec(preview=looped)
        self.assertEqual(autofa.detect_rollout(rec), ["repetition_4gram_loop"])
        self.assertGreater(autofa.duplicate_ngram_ratio(looped), 0.35)
        # Diverse text should not trigger.
        diverse = " ".join(f"tok{i} tok{i+1} tok{i+2} tok{i+3}" for i in range(60))
        self.assertLessEqual(autofa.duplicate_ngram_ratio(diverse), 0.35)
        self.assertFalse(autofa.is_repetition_loop(_rec(text=diverse)))
        self.assertFalse(autofa.is_repetition_loop(_rec(text="too short")))
        self.assertEqual(autofa.duplicate_ngram_ratio("a b c"), 0.0)

    def test_syntax_error(self):
        rec = _rec(answer="def f(:\n    return 1")
        self.assertEqual(autofa.detect_rollout(rec), ["syntax_error"])
        rec_ok = _rec(answer="def f():\n    return 1")
        self.assertNotIn("syntax_error", autofa.detect_rollout(rec_ok))
        # Fallback: grading error text mentions SyntaxError/IndentationError.
        self.assertEqual(autofa.detect_rollout(_rec(error_type="SyntaxError")), ["syntax_error"])
        self.assertEqual(
            autofa.detect_rollout(_rec(error_type="RuntimeError", traceback="IndentationError: unexpected indent")),
            ["syntax_error"],
        )

    def test_logic_or_runtime_fail_is_residual(self):
        rec = _rec(n_cot_tokens=500, error_type="WrongAnswer")
        self.assertEqual(autofa.detect_rollout(rec), ["logic_or_runtime_fail"])
        # Passing rollout with no signatures yields no detectors.
        self.assertEqual(autofa.detect_rollout(_rec(passed=True, n_cot_tokens=500)), [])

    def test_primary_detector_prefers_harness(self):
        rec = _rec(truncated=True, n_cot_tokens=0, raw_output="x", answer="")
        hits = autofa.detect_rollout(rec)
        self.assertEqual(hits, ["empty_code_extraction", "truncation", "premature_nothink"])
        self.assertEqual(autofa.primary_detector(hits), "empty_code_extraction")
        self.assertEqual(autofa.primary_category(hits), "harness_bug")


class TestFisherExact(unittest.TestCase):
    def test_known_values(self):
        # Reference R fisher.test(matrix(c(1,9,11,3), nrow=2, byrow=TRUE)): p = 0.002759457
        self.assertAlmostEqual(autofa.fisher_exact_two_sided(1, 9, 11, 3), 0.002759457, places=8)
        # Reference R fisher.test(matrix(c(3,1,1,3), 2)): p = 0.4857143
        self.assertAlmostEqual(autofa.fisher_exact_two_sided(3, 1, 1, 3), 0.4857143, places=6)
        # Fully separated 5x5 table: 2 / C(10,5) = 2/252
        self.assertAlmostEqual(autofa.fisher_exact_two_sided(5, 0, 0, 5), 2 / 252, places=12)

    def test_symmetries_and_borders(self):
        p = autofa.fisher_exact_two_sided(2, 7, 9, 1)
        self.assertAlmostEqual(p, autofa.fisher_exact_two_sided(7, 2, 1, 9), places=12)  # swap rows
        self.assertAlmostEqual(p, autofa.fisher_exact_two_sided(9, 1, 2, 7), places=12)  # swap cols
        self.assertEqual(autofa.fisher_exact_two_sided(0, 0, 0, 0), 1.0)
        self.assertEqual(autofa.fisher_exact_two_sided(0, 5, 0, 5), 1.0)
        self.assertAlmostEqual(autofa.fisher_exact_two_sided(4, 4, 4, 4), 1.0, places=12)

    def test_matches_hypergeometric_sum(self):
        a, b, c, d = 6, 2, 4, 8
        total = a + b + c + d
        r1 = a + b
        c1 = a + c
        obs = math.comb(r1, a) * math.comb(total - r1, c1 - a) / math.comb(total, c1)
        expected = 0.0
        for x in range(max(0, c1 - (c + d)), min(r1, c1) + 1):
            prob = math.comb(r1, x) * math.comb(total - r1, c1 - x) / math.comb(total, c1)
            if prob <= obs + 1e-12:
                expected += prob
        self.assertAlmostEqual(autofa.fisher_exact_two_sided(a, b, c, d), expected, places=12)

    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            autofa.fisher_exact_two_sided(-1, 0, 0, 0)


class TestAnalysisAndRendering(unittest.TestCase):
    def _sample_records(self):
        return [
            _rec(task_id="P/1", passed=True, n_cot_tokens=100, n_total_tokens=140),
            _rec(task_id="P/2", passed=True, n_cot_tokens=0, n_total_tokens=40),
            _rec(task_id="P/3", passed=True, n_cot_tokens=20, n_total_tokens=60),
            _rec(task_id="F/1", passed=False, n_cot_tokens=0, n_total_tokens=50, error_type="WrongAnswer"),
            _rec(task_id="F/2", passed=False, n_cot_tokens=0, n_total_tokens=70, error_type="WrongAnswer"),
            _rec(task_id="F/3", passed=False, n_cot_tokens=200, n_total_tokens=260, error_type="WrongAnswer"),
            _rec(task_id="F/4", passed=False, n_cot_tokens=1200, n_total_tokens=1300, truncated=True, error_type="TimeoutError"),
            _rec(task_id="F/5", passed=False, n_cot_tokens=5, n_total_tokens=55, answer="def f(:"),
        ]

    def test_analyze_records_counts_and_efficiency(self):
        res = autofa.analyze_records(self._sample_records(), "demo", "demo.jsonl")
        self.assertEqual(res["n"], 8)
        self.assertEqual(res["n_passed"], 3)
        self.assertEqual(res["n_failed"], 5)
        self.assertEqual(res["categories"]["harness_bug"]["count"], 1)  # truncation on F/4
        self.assertEqual(res["categories"]["model_fault"]["count"], 4)
        primary = {d["id"]: d["count"] for d in res["detectors_primary"]}
        self.assertEqual(primary["premature_nothink"], 2)
        self.assertEqual(primary["logic_or_runtime_fail"], 1)
        self.assertEqual(primary["ultra_short_cot"], 1)
        self.assertEqual(primary["truncation"], 1)
        self.assertEqual(primary["syntax_error"], 0)  # F/5 also has ultra_short_cot, which wins
        self.assertEqual(sum(primary.values()), 5)

        eff = res["efficiency"]
        # passed: cot [100, 0, 20] mean 40, median 20; total [140,40,60] mean 80, median 60
        self.assertEqual(eff["passed"]["n"], 3)
        self.assertEqual(eff["passed"]["n_cot_tokens_mean"], 40.0)
        self.assertEqual(eff["passed"]["n_cot_tokens_median"], 20.0)
        self.assertEqual(eff["passed"]["n_total_tokens_mean"], 80.0)
        self.assertEqual(eff["passed"]["n_total_tokens_median"], 60.0)
        # failed: cot [0, 0, 200, 1200, 5] mean 281, median 5; total [50,70,260,1300,55] mean 347, median 70
        self.assertEqual(eff["failed"]["n_cot_tokens_mean"], 281.0)
        self.assertEqual(eff["failed"]["n_cot_tokens_median"], 5.0)
        self.assertEqual(eff["failed"]["n_total_tokens_mean"], 347.0)
        self.assertEqual(eff["failed"]["n_total_tokens_median"], 70.0)

        ns = res["premature_nothink_vs_passed"]
        self.assertEqual(ns["table"], [[1, 2], [2, 3]])
        self.assertAlmostEqual(ns["p_value"], autofa.fisher_exact_two_sided(1, 2, 2, 3), places=12)

    def test_failure_card_rendering(self):
        results = [autofa.analyze_records(self._sample_records(), "demo", "demo.jsonl")]
        md = autofa.render_markdown(results, ["demo.jsonl"])
        self.assertIn("## demo — `demo.jsonl`", md)
        self.assertIn("Top-down failure taxonomy", md)
        self.assertIn("Efficiency analysis (Pass vs Fail)", md)
        self.assertIn("Failure Cards", md)
        for det in autofa.DETECTOR_ORDER:
            self.assertIn(f"#### `{det}`", md)
        self.assertIn("Coverage of failures", md)
        self.assertIn("Pass-rate split", md)
        self.assertIn("Recommended intervention", md)
        self.assertIn("`F/1`", md)  # example task id for premature_nothink
        self.assertIn("[[1, 2], [2, 3]]", md)
        self.assertIn("harness_bug", md)

    def test_missing_token_fields_are_na(self):
        recs = [{"task_id": "A", "passed": False, "error_type": "WrongAnswer"}]
        res = autofa.analyze_records(recs, "minimal", "minimal.jsonl")
        self.assertEqual(res["n_failed"], 1)
        self.assertIsNone(res["efficiency"]["failed"]["n_cot_tokens_mean"])
        md = autofa.render_markdown([res], ["minimal.jsonl"])
        self.assertIn("n/a", md)


class TestCLI(unittest.TestCase):
    def test_cli_synthetic_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in1 = tmp / "a.jsonl"
            in2 = tmp / "b.jsonl"
            rows1 = [
                {"task_id": "A/1", "passed": True, "n_cot_tokens": 50, "n_total_tokens": 80, "error_type": None, "truncated": False},
                {"task_id": "A/2", "passed": False, "n_cot_tokens": 0, "n_total_tokens": 40, "error_type": "WrongAnswer", "truncated": False},
                {"task_id": "A/3", "passed": False, "n_cot_tokens": 300, "n_total_tokens": 400, "error_type": "WrongAnswer", "truncated": False},
            ]
            rows2 = [
                {"task_id": "B/1", "passed": False, "n_cot_tokens": 10, "n_total_tokens": 30, "raw_output": "code", "answer": "def f(:\n  pass", "error_type": "SyntaxError", "truncated": False, "preview": "x"},
            ]
            in1.write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
            in2.write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
            out_md = tmp / "out" / "report.md"
            out_json = tmp / "out" / "report.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--inputs", str(in1), str(in2),
                    "--labels", "a", "b",
                    "--output-md", str(out_md),
                    "--output-json", str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("## a —", md)
            self.assertIn("## b —", md)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual([r["label"] for r in payload["results"]], ["a", "b"])
            self.assertEqual(payload["results"][0]["n_failed"], 2)
            self.assertEqual(payload["results"][1]["categories"]["model_fault"]["count"], 1)
            primary_b = {d["id"]: d["count"] for d in payload["results"][1]["detectors_primary"]}
            self.assertEqual(primary_b["ultra_short_cot"], 1)
            self.assertEqual(primary_b["syntax_error"], 0)

    def test_cli_stdout_and_mismatch_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in1 = tmp / "a.jsonl"
            in1.write_text(json.dumps({"task_id": "A", "passed": True, "n_cot_tokens": 5, "n_total_tokens": 10}) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--inputs", str(in1), "--labels", "a"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Failure Cards", proc.stdout)
            bad = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--inputs", str(in1), "--labels", "a", "b"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
