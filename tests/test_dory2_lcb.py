"""CPU-only unit and integration tests for `lib.dory2_lcb` and `scripts.dory2_lcb`."""

from __future__ import annotations

import base64
import json
import pickle
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import lib.evals as evals
from lib.dory2_gate import _is_official_lcb_protocol
from lib.dory2_report import parse_record
from lib.dory2_lcb import (
    DEFAULT_MAX_MEMORY_MB,
    DEFAULT_TIMEOUT_S,
    DORY2_OFFICIAL_MODEL,
    LCB_PROTOCOL_ID,
    LCB_SYSTEM_MESSAGE,
    LCBIntegrityError,
    _decode_lcb_test_cases_restricted,
    _restricted_pickle_loads,
    benchmark_name,
    build_task,
    export_tasks_jsonl,
    iter_tasks,
    load_jsonl,
    score,
    score_detailed,
    score_predictions_jsonl,
    strip_thinking,
)


def _encode_private_lcb_tests(cases: list[dict[str, str]]) -> str:
    """Encode test cases in official LiveCodeBench format: base64(zlib(pickle(json_str)))."""
    payload = pickle.dumps(json.dumps(cases))
    return base64.b64encode(zlib.compress(payload)).decode("ascii")


def _sample_raw_rows() -> list[dict[str, Any]]:
    priv_cases = [{"input": f"{i}\n", "output": f"{i + 1}\n"} for i in range(10, 30)]
    return [
        {
            "question_id": "q_old",
            "question_title": "Old Stdin",
            "question_content": "Read an integer n and print n + 1.",
            "starter_code": "",
            "contest_date": "2024-01-10",
            "difficulty": "easy",
            "public_test_cases": json.dumps([{"input": "1\n", "output": "2\n"}]),
            "private_test_cases": _encode_private_lcb_tests(priv_cases),
            "metadata": json.dumps({}),
        },
        {
            "question_id": "q_mid",
            "question_title": "Functional Add",
            "question_content": "Implement add(a, b) returning a + b.",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass",
            "contest_date": "2025-03-15",
            "difficulty": "medium",
            "public_test_cases": json.dumps([{"input": "1\n2", "output": "3"}]),
            "private_test_cases": _encode_private_lcb_tests([{"input": "10\n-4", "output": "6"}]),
            "metadata": json.dumps({"func_name": "add"}),
        },
        {
            "question_id": "q_new",
            "question_title": "Double Value",
            "question_content": "Read x and print 2*x.",
            "starter_code": "",
            "contest_date": "2025-11-20",
            "difficulty": "hard",
            "public_test_cases": json.dumps([{"input": "3\n", "output": "6\n"}]),
            "private_test_cases": json.dumps([{"input": "7\n", "output": "14\n"}]),
            "metadata": "{}",
        },
        {
            "question_id": "q_notests",
            "question_title": "No Tests",
            "question_content": "Empty tests edge case.",
            "starter_code": "",
            "contest_date": "2023-05-01",
            "difficulty": "easy",
            "public_test_cases": "[]",
            "private_test_cases": "",
            "metadata": "{}",
        },
    ]


def test_iter_tasks_quick_selection_cache_and_stale_regeneration(tmp_path: Path) -> None:
    rows = _sample_raw_rows()
    cache = tmp_path / "lcb_quick.json"
    # Simulate stale v1 cache (missing lcb_schema / truncated tests)
    cache.write_text(
        json.dumps([{"question_id": "stale", "question_content": "old", "io_examples": []}]),
        encoding="utf-8",
    )

    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        tasks = list(iter_tasks("quick", quick_path=cache, n_quick=2))
    assert [t["task_id"] for t in tasks] == ["q_new", "q_mid"]
    assert all(t["benchmark"] == "lcb_v6_quick" for t in tasks)
    assert all(t["split"] == "quick" for t in tasks)
    assert all(t["protocol_id"] == LCB_PROTOCOL_ID for t in tasks)
    assert all(t["system_prompt"] == LCB_SYSTEM_MESSAGE for t in tasks)
    assert tasks[0]["fn_name"] is None
    assert "### Question:" in tasks[0]["prompt"]
    assert "# YOUR CODE HERE" in tasks[0]["prompt"]
    assert tasks[1]["fn_name"] == "add"
    assert "class Solution:" in tasks[1]["prompt"]
    assert tasks[0]["sandbox_kwargs"] == {
        "timeout_s": DEFAULT_TIMEOUT_S,
        "max_memory_mb": DEFAULT_MAX_MEMORY_MB,
    }

    # Cached read succeeds without preloaded_items or network
    cached_again = list(iter_tasks("quick", quick_path=cache, n_quick=2))
    assert [t["task_id"] for t in cached_again] == ["q_new", "q_mid"]

    # A cache created with a smaller n_quick must be rebuilt instead of failing closed
    # when the restricted source has enough canonical tasks for the larger request.
    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        larger = list(iter_tasks("quick", quick_path=cache, n_quick=3))
    assert [t["task_id"] for t in larger] == ["q_new", "q_mid", "q_old"]


def test_iter_tasks_full_keeps_all_private_tests_and_filters() -> None:
    rows = _sample_raw_rows()
    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        full_tasks = list(iter_tasks("full", require_tests=False))

    assert [t["task_id"] for t in full_tasks] == ["q_old", "q_mid", "q_new", "q_notests"]
    assert all(t["benchmark"] == "lcb_v6_full" for t in full_tasks)
    # 1 public + 20 private tests decoded without truncation
    assert full_tasks[0]["n_tests"] == 21
    assert len(full_tasks[0]["io_examples"]) == 21

    rows_with_tests = rows[:3]
    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows_with_tests)):
        only_with_tests = list(iter_tasks("full", require_tests=True))
    assert [t["task_id"] for t in only_with_tests] == ["q_old", "q_mid", "q_new"]

    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        with pytest.raises(LCBIntegrityError, match="zero valid tests"):
            list(iter_tasks("full", require_tests=True))

    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows_with_tests)):
        only_easy = list(iter_tasks("full", difficulty="EASY", require_tests=True))
    assert [t["task_id"] for t in only_easy] == ["q_old"]

    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        limited = list(iter_tasks("full", limit=2))
    assert [t["task_id"] for t in limited] == ["q_old", "q_mid"]


def test_decode_official_lcb_json_string_and_plain_list_payloads() -> None:
    cases = [{"input": "4\n", "output": "8\n"}, {"input": "-1\n", "output": "-2\n"}]

    encoded_json_string = base64.b64encode(
        zlib.compress(pickle.dumps(json.dumps(cases)))
    ).decode("ascii")
    encoded_plain_list = base64.b64encode(zlib.compress(pickle.dumps(cases))).decode("ascii")

    assert _decode_lcb_test_cases_restricted(encoded_json_string) == cases
    assert _decode_lcb_test_cases_restricted(encoded_plain_list) == cases


def test_decode_rejects_incompatible_objects_and_arbitrary_pickle_globals(tmp_path: Path) -> None:
    # Plain-data pickles of shapes that are not the documented list[dict] are rejected.
    tuple_payload = base64.b64encode(
        zlib.compress(pickle.dumps(({"input": "1", "output": "2"},)))
    ).decode("ascii")
    assert _decode_lcb_test_cases_restricted(tuple_payload) == []

    # A GLOBAL/REDUCE payload must be rejected before `os.system` is even resolved.
    marker = tmp_path / "pickle_payload_executed"
    command = f"touch {marker}"
    malicious_pickle = b"cos\nsystem\n(S'" + command.encode() + b"'\ntR."
    malicious = base64.b64encode(zlib.compress(malicious_pickle)).decode("ascii")
    assert _decode_lcb_test_cases_restricted(malicious) == []
    assert not marker.exists()

    with pytest.raises(pickle.UnpicklingError, match="forbidden"):
        _restricted_pickle_loads(pickle.dumps(object()))


def test_dory2_lcb_paths_never_call_unrestricted_evals_decoder(tmp_path: Path) -> None:
    rows = _sample_raw_rows()
    quick_cache = tmp_path / "quick.json"
    with (
        mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)),
        mock.patch.object(evals, "_decode_lcb_test_cases", side_effect=AssertionError("unsafe decoder")),
        mock.patch.object(evals, "load_lcb_v6_dataset", side_effect=AssertionError("unsafe loader")),
    ):
        quick_tasks = list(iter_tasks("quick", quick_path=quick_cache, n_quick=2))
        full_tasks = list(iter_tasks("full", limit=2))

    assert [t["task_id"] for t in quick_tasks] == ["q_new", "q_mid"]
    assert [t["task_id"] for t in full_tasks] == ["q_old", "q_mid"]
    assert full_tasks[0]["n_tests"] == 21


def test_iter_tasks_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported LiveCodeBench split"):
        benchmark_name("dev")
    with pytest.raises(ValueError, match="Unsupported LiveCodeBench split"):
        list(iter_tasks("invalid"))
    with pytest.raises(ValueError, match="limit must be >= 0"):
        list(iter_tasks("full", preloaded_items=[], limit=-1))
    with pytest.raises(ValueError, match="n_quick must be > 0"):
        list(iter_tasks("quick", preloaded_items=[], n_quick=0))


def test_strip_thinking_edge_cases() -> None:
    assert strip_thinking("") == ""
    assert strip_thinking("plain answer") == "plain answer"
    assert strip_thinking("<think>draft</think>\nfinal") == "\nfinal"
    assert strip_thinking("<think>mention </think> inside</think>\nreal") == "\nreal"
    assert strip_thinking("<think>truncated without close\n```python\nprint(1)\n```") == ""


def test_score_stdin_functional_and_think_handling() -> None:
    rows = _sample_raw_rows()
    stdin_task = build_task(rows[0], split="full")
    func_task = build_task(rows[1], split="full")
    notests_task = build_task(rows[3], split="full")

    # Stdin: draft wrong code inside <think>, correct code after </think>
    good_stdin = (
        "<think>Maybe print(int(input()) + 2):\n```python\nprint(int(input()) + 2)\n```\n"
        "No, should be + 1.</think>\n```python\nprint(int(input()) + 1)\n```"
    )
    assert score(stdin_task, good_stdin) is True
    assert score(stdin_task, "```python\nprint(int(input()) + 2)\n```") is False

    # Truncated CoT with valid code inside <think> MUST fail
    truncated_cot = "<think>```python\nprint(int(input()) + 1)\n```"
    res_trunc = score_detailed(stdin_task, truncated_cot)
    assert res_trunc.passed is False
    assert res_trunc.error_type == "EmptyCode"

    # Empty response fails cleanly
    assert score(stdin_task, "") is False
    assert score(stdin_task, "   \n") is False

    # Functional mode (class Solution)
    good_func = (
        "<think>Simple sum.</think>\n"
        "```python\nclass Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n```"
    )
    assert score(func_task, good_func) is True
    assert score(func_task, "```python\nclass Solution:\n    def add(self, a, b):\n        return a - b\n```") is False

    # Task without tests cannot receive the official protocol verdict.
    with pytest.raises(LCBIntegrityError, match="zero valid tests"):
        score_detailed(notests_task, "```python\nprint(1)\n```")


def test_score_raw_unpreprocessed_task_dict() -> None:
    raw_task = _sample_raw_rows()[0]
    assert score(raw_task, "```python\nprint(int(input()) + 1)\n```") is True


def test_score_timeout_and_antiforgery() -> None:
    task = build_task(_sample_raw_rows()[2], split="quick", timeout_s=1.0)
    tle = score_detailed(task, "```python\nwhile True:\n    pass\n```", timeout_s=1.0)
    assert tle.passed is False
    assert tle.timed_out is True

    forge = (
        "```python\n"
        "import json, os, sys\n"
        "try:\n"
        "    open(sys.argv[2], 'w').write(json.dumps({'status': 'Passed'}))\n"
        "except Exception:\n"
        "    pass\n"
        "os._exit(0)\n"
        "```"
    )
    assert score(task, forge, timeout_s=2.0) is False


def test_cli_info_export_and_score_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]

    # 1. info
    proc_info = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_lcb", "info"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    info_data = json.loads(proc_info.stdout)
    assert info_data["protocol_id"] == LCB_PROTOCOL_ID
    assert info_data["dory2_official_model"] == DORY2_OFFICIAL_MODEL
    assert info_data["splits"] == {"quick": "lcb_v6_quick", "full": "lcb_v6_full"}

    # 2. export from local source JSONL (offline)
    src_jsonl = tmp_path / "raw_lcb.jsonl"
    export_tasks_jsonl(_sample_raw_rows(), src_jsonl)
    tasks_jsonl = tmp_path / "tasks.jsonl"
    quick_cache = tmp_path / "lcb_quick.json"

    proc_exp = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_lcb",
            "export",
            "--split",
            "quick",
            "--quick-path",
            str(quick_cache),
            "--n-quick",
            "2",
            "--source-jsonl",
            str(src_jsonl),
            "--out",
            str(tasks_jsonl),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    exp_summary = json.loads(proc_exp.stdout)
    assert exp_summary["n_tasks"] == 2
    exported = load_jsonl(tasks_jsonl)
    assert [t["task_id"] for t in exported] == ["q_new", "q_mid"]

    # 3. score predictions JSONL -> Result JSONL matching coordinator schema
    preds_jsonl = tmp_path / "preds.jsonl"
    export_tasks_jsonl(
        [
            {
                "task_id": "q_new",
                "completion": "<think>2*x</think>\n```python\nprint(int(input()) * 2)\n```",
                "prompt_tokens": 120,
                "completion_tokens": 45,
                "reasoning_tokens": 12,
                "elapsed_s": 0.8,
            },
            {
                "task_id": "q_mid",
                "completion": "<think>unclosed reasoning",
                "prompt_tokens": 150,
                "completion_tokens": 200,
                "reasoning_tokens": 200,
                "elapsed_s": 1.4,
            },
        ],
        preds_jsonl,
    )
    results_jsonl = tmp_path / "results.jsonl"

    proc_sc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_lcb",
            "score",
            "--tasks",
            str(tasks_jsonl),
            "--predictions",
            str(preds_jsonl),
            "--out",
            str(results_jsonl),
            "--arm",
            "dory2_k2_lastloop",
            "--seed",
            "7",
            "--loops",
            "2",
            "--kv-mode",
            "last_loop",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    sc_summary = json.loads(proc_sc.stdout)
    assert sc_summary["n_total"] == 2
    assert sc_summary["n_passed"] == 1
    assert sc_summary["pass1"] == 0.5

    result_rows = load_jsonl(results_jsonl)
    assert len(result_rows) == 2

    required_keys = {
        "task_id",
        "benchmark",
        "arm",
        "seed",
        "passed",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "elapsed_s",
        "truncated",
        "empty",
        "model",
        "loops",
        "kv_mode",
    }
    for row in result_rows:
        assert required_keys.issubset(row.keys())
        assert row["benchmark"] == "lcb_v6_quick"
        assert row["arm"] == "dory2_k2_lastloop"
        assert row["seed"] == 7
        assert row["loops"] == 2
        assert row["kv_mode"] == "last_loop"
        parsed = parse_record(row)
        assert "protocol_id=lcb_official_all_tests_v2" in parsed.protocol
        assert _is_official_lcb_protocol(parsed.protocol) is True

    assert result_rows[0]["task_id"] == "q_new"
    assert result_rows[0]["passed"] is True
    assert result_rows[0]["truncated"] is False
    assert result_rows[0]["empty"] is False

    assert result_rows[1]["task_id"] == "q_mid"
    assert result_rows[1]["passed"] is False
    assert result_rows[1]["truncated"] is True
    assert result_rows[1]["empty"] is True
    assert result_rows[1]["error_type"] == "EmptyCode"


def _valid_prediction_for_task(task: dict[str, Any], content: str) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "content": content,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "reasoning_tokens": 10,
        "elapsed_s": 0.25,
        "truncated": False,
    }


def test_score_predictions_jsonl_missing_prediction_is_rejected_without_output(tmp_path: Path) -> None:
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"

    export_tasks_jsonl([build_task(_sample_raw_rows()[2], split="quick")], tasks_jsonl)
    export_tasks_jsonl([], preds_jsonl)

    with pytest.raises(LCBIntegrityError, match="Missing predictions"):
        score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert not out_jsonl.exists()



def test_strict_official_decode_rejects_corrupt_private_payload() -> None:
    corrupt = base64.b64encode(zlib.compress(b"not-a-valid-pickle-or-json")).decode("ascii")
    assert _decode_lcb_test_cases_restricted(corrupt) == []
    with pytest.raises(LCBIntegrityError, match="corrupt or unsupported"):
        _decode_lcb_test_cases_restricted(corrupt, strict=True, field_name="q.private_test_cases")

    malformed_cases = json.dumps([{"input": "1\n"}])
    with pytest.raises(LCBIntegrityError, match="input/output"):
        _decode_lcb_test_cases_restricted(malformed_cases, strict=True)

    rows = _sample_raw_rows()
    rows[0]["private_test_cases"] = corrupt
    with mock.patch.object(evals, "_iter_lcb_rows", lambda tag: iter(rows)):
        with pytest.raises(LCBIntegrityError, match="q_old.private_test_cases"):
            list(iter_tasks("full", limit=1))


def test_score_predictions_refuses_zero_test_official_task(tmp_path: Path) -> None:
    task = build_task(_sample_raw_rows()[3], split="full")
    tasks_path = tmp_path / "tasks.jsonl"
    preds_path = tmp_path / "preds.jsonl"
    out_path = tmp_path / "results.jsonl"
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
    preds_path.write_text(
        json.dumps({"task_id": task["task_id"], "content": "```python\nprint(1)\n```"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LCBIntegrityError, match="zero valid tests"):
        score_predictions_jsonl(tasks_path, preds_path, out_path)
    assert not out_path.exists()



def test_export_validation_failure_preserves_previous_tasks_file(tmp_path: Path) -> None:
    out = tmp_path / "tasks.jsonl"
    previous = '{"task_id":"previous","prompt":"keep"}\n'
    out.write_text(previous, encoding="utf-8")

    def invalid_tasks() -> Any:
        yield {"task_id": "partial", "prompt": "must not be written"}
        raise LCBIntegrityError("corrupt task")

    with pytest.raises(LCBIntegrityError, match="corrupt task"):
        export_tasks_jsonl(invalid_tasks(), out)
    assert out.read_text(encoding="utf-8") == previous



def test_cli_export_zero_test_task_fails_closed_before_writing(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_jsonl = tmp_path / "raw_lcb.jsonl"
    export_tasks_jsonl(_sample_raw_rows(), src_jsonl)
    tasks_jsonl = tmp_path / "tasks.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_lcb",
            "export",
            "--split",
            "full",
            "--source-jsonl",
            str(src_jsonl),
            "--out",
            str(tasks_jsonl),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "zero valid tests" in proc.stderr
    assert not tasks_jsonl.exists()



@pytest.mark.parametrize("mode", ["duplicate", "foreign", "infra"])
def test_score_predictions_jsonl_rejects_duplicate_foreign_or_infra_predictions(tmp_path: Path, mode: str) -> None:
    task = build_task(_sample_raw_rows()[2], split="quick")
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    export_tasks_jsonl([task], tasks_jsonl)
    pred = _valid_prediction_for_task(task, "```python\nprint(int(input()) * 2)\n```")
    if mode == "duplicate":
        preds = [pred, dict(pred)]
        match = "Duplicate prediction"
    elif mode == "foreign":
        preds = [pred, dict(pred, task_id="foreign/id")]
        match = "Foreign predictions"
    else:
        preds = [dict(pred, error_type="InfraError")]
        match = "infrastructure failure"
    export_tasks_jsonl(preds, preds_jsonl)

    with pytest.raises(LCBIntegrityError, match=match):
        score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert not out_jsonl.exists()


def test_score_predictions_jsonl_requires_generation_time_and_valid_caps(tmp_path: Path) -> None:
    task = build_task(_sample_raw_rows()[2], split="quick")
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    export_tasks_jsonl([task], tasks_jsonl)
    pred = _valid_prediction_for_task(task, "```python\nprint(int(input()) * 2)\n```")

    no_time = dict(pred)
    no_time.pop("elapsed_s")
    export_tasks_jsonl([no_time], preds_jsonl)
    with pytest.raises(LCBIntegrityError, match="sandbox time is never substituted"):
        score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert not out_jsonl.exists()

    contradictory = dict(pred, max_tokens=16000, generation_config={"max_new_tokens": 2048})
    export_tasks_jsonl([contradictory], preds_jsonl)
    with pytest.raises(LCBIntegrityError, match="contradictory generation cap"):
        score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert not out_jsonl.exists()


def test_score_predictions_jsonl_preserves_metadata_without_overriding_scorer_identity(tmp_path: Path) -> None:
    task = build_task(_sample_raw_rows()[2], split="quick")
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    export_tasks_jsonl([task], tasks_jsonl)
    pred = _valid_prediction_for_task(task, "```python\nprint(int(input()) + 1)\n```")
    pred.update(
        {
            "passed": True,
            "benchmark": "foreign_benchmark",
            "protocol_id": "fake_protocol",
            "eval_protocol": LCB_PROTOCOL_ID,
            "max_new_tokens": 16000,
            "generation_config": {"max_tokens": 16000},
            "host": "pc-a",
            "gguf_sha256": "a" * 64,
            "ctx_size": 8192,
            "gpu_layers": 32,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "synthetic": True,
            "pilot_only": False,
            "dry_run": False,
            "demo": False,
        }
    )
    export_tasks_jsonl([pred], preds_jsonl)

    summary = score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert summary["n_passed"] == 0
    row = load_jsonl(out_jsonl)[0]
    assert row["passed"] is False  # wrong code; prediction metadata cannot override scorer verdict
    assert row["task_id"] == task["task_id"]
    assert row["benchmark"] == "lcb_v6_quick"
    assert row["protocol_id"] == LCB_PROTOCOL_ID
    assert row["eval_protocol"] == LCB_PROTOCOL_ID
    assert row["max_new_tokens"] == 16000
    assert row["generation_config"] == {"max_tokens": 16000}
    assert row["host"] == "pc-a"
    assert row["gguf_sha256"] == "a" * 64
    assert row["ctx_size"] == 8192
    assert row["gpu_layers"] == 32
    assert row["cache_type_k"] == "q8_0"
    assert row["cache_type_v"] == "q8_0"
    assert row["synthetic"] is True
    assert row["pilot_only"] is False
    assert row["dry_run"] is False
    assert row["demo"] is False
    assert row["elapsed_s"] == 0.25
    assert row["eval_elapsed_s"] >= 0.0


def test_score_predictions_jsonl_rejects_inflated_or_unofficial_task_metadata(tmp_path: Path) -> None:
    task = build_task(_sample_raw_rows()[2], split="quick")
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    pred = _valid_prediction_for_task(task, "```python\nprint(int(input()) * 2)\n```")
    export_tasks_jsonl([pred], preds_jsonl)

    inflated = dict(task, n_tests=int(task["n_tests"]) + 1)
    export_tasks_jsonl([inflated], tasks_jsonl)
    with pytest.raises(LCBIntegrityError, match="n_tests inconsistent"):
        score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    assert not out_jsonl.exists()

    for bad_protocol in (
        "lcb_public_tests_fallback_v1",
        "lcb_official_all_tests",
        "lcb_official_all_tests_v1",
        "lcb_official_all_tests_vX",
        "lcb_official_all_tests_v02",
        "lcb_official_all_tests_v2_extra",
    ):
        unofficial = dict(task, protocol_id=bad_protocol)
        export_tasks_jsonl([unofficial], tasks_jsonl)
        with pytest.raises(LCBIntegrityError, match="official all-tests protocol"):
            score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
        assert not out_jsonl.exists()



def test_score_predictions_jsonl_normalizes_unknown_nested_cap_for_gate(tmp_path: Path) -> None:
    task = build_task(_sample_raw_rows()[2], split="quick")
    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    export_tasks_jsonl([task], tasks_jsonl)
    pred = _valid_prediction_for_task(task, "```python\nprint(int(input()) * 2)\n```")
    pred["vendor_runtime"] = {"max_tokens": 16000}
    export_tasks_jsonl([pred], preds_jsonl)

    score_predictions_jsonl(tasks_jsonl, preds_jsonl, out_jsonl)
    row = load_jsonl(out_jsonl)[0]
    assert row["max_new_tokens"] == 16000
