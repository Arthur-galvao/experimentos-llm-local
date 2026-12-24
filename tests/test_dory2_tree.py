"""Testes unitarios offline (CPU doubles) para `lib.dory2_tree` e `scripts.dory2_tree`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_eval import EvalConfig
from lib.dory2_tree import (
    TreeConfig,
    compare_tree_vs_linear,
    make_tree_generate_fn,
    parse_selection,
    run_linear_eval,
    run_tree_eval,
)
from lib.sandbox import SandboxResult
from scripts import dory2_tree as cli


def test_tree_config_validation() -> None:
    cfg = TreeConfig(hyp_budget=64, select_budget=32, min_solve_budget=128, loops=2, kv_mode="per_loop")
    assert cfg.hyp_budget == 64
    with pytest.raises(ValueError):
        TreeConfig(hyp_budget=0)
    with pytest.raises(ValueError):
        TreeConfig(loops=5)
    with pytest.raises(ValueError):
        TreeConfig(kv_mode="invalid")


def test_parse_selection_and_fallback() -> None:
    assert parse_selection("CHOICE: B\nSimpler O(n) scan.") == ("B", False)
    assert parse_selection("A - avoids extra memory") == ("A", False)
    assert parse_selection("B") == ("B", False)
    assert parse_selection("unclear response") == ("A", True)


def test_tree_total_cost_no_guard_and_zero_leakage(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    grader_calls: list[str] = []

    def fake_client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        idx = len(calls)
        if idx == 1:
            return {
                "content": "Approach A: nested loop O(n^2), edge: empty.",
                "reasoning": "", "prompt_tokens": 20, "completion_tokens": 18,
                "reasoning_tokens": 0, "elapsed_s": 0.1, "truncated": False, "empty": False,
            }
        if idx == 2:
            return {
                "content": "Approach B: hash map O(n), edge: duplicates.",
                "reasoning": "", "prompt_tokens": 30, "completion_tokens": 22,
                "reasoning_tokens": 0, "elapsed_s": 0.15, "truncated": False, "empty": False,
            }
        if idx == 3:
            return {
                "content": "CHOICE: B\nLinear time and clean duplicate handling.",
                "reasoning": "", "prompt_tokens": 45, "completion_tokens": 12,
                "reasoning_tokens": 0, "elapsed_s": 0.08, "truncated": False, "empty": False,
            }
        return {
            "content": "def add(a, b):\n    return a + b",
            "reasoning": "", "prompt_tokens": 35, "completion_tokens": 28,
            "reasoning_tokens": 0, "elapsed_s": 0.2, "truncated": False, "empty": False,
        }

    def fake_grader(content: str) -> SandboxResult:
        grader_calls.append(content)
        return SandboxResult(passed=True, elapsed_s=0.01)

    secret_test = "SECRET_PRIVATE_ASSERT_999"
    secret_canonical = "SECRET_CANONICAL_IMPL_888"
    tasks = [{
        "task_id": "t/1",
        "prompt": "Write add(a, b).",
        "test_code": secret_test,
        "canonical_solution": secret_canonical,
        "grader": fake_grader,
    }]

    tree_out = tmp_path / "tree.jsonl"
    tree_log = tmp_path / "tree_log.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", seed=42, loops=2, kv_mode="per_loop", max_tokens=256)
    tcfg = TreeConfig(hyp_budget=64, select_budget=32, min_solve_budget=128, loops=2, kv_mode="per_loop")

    summary = run_tree_eval(cfg, tcfg, tree_out, tree_log_path=tree_log, tasks=tasks, client_fn=fake_client)
    assert summary["passed"] == 1
    assert len(calls) == 4
    assert len(grader_calls) == 1

    # Zero leakage: private test / canonical never appear in any prompt
    for call in calls:
        assert secret_test not in call["prompt"]
        assert secret_canonical not in call["prompt"]
        # Zero Think-Guard: no logit_bias or extra_body guard
        assert "logit_bias" not in call["kwargs"]
        assert "extra_body" not in call["kwargs"]

    # Discarded branch A is NOT passed to solve stage (call 4)
    assert "Approach B: hash map" in calls[3]["prompt"]
    assert "Approach A: nested loop" not in calls[3]["prompt"]

    # Total cost sums all 4 calls (including discarded branch + prefill)
    rec = json.loads(tree_out.read_text(encoding="utf-8").strip())
    assert rec["prompt_tokens"] == 20 + 30 + 45 + 35
    assert rec["completion_tokens"] == 18 + 22 + 12 + 28
    assert rec["reasoning_tokens"] == 18 + 22 + 12

    log_row = json.loads(tree_log.read_text(encoding="utf-8").strip())
    assert log_row["selected_branch"] == "B"
    assert log_row["discarded_branch"] == "A"
    assert log_row["discarded_completion_tokens"] == 18
    assert log_row["distinct_branches"] is True
    assert log_row["selection_fallback"] is False
    assert log_row["solve_skipped"] is False


def test_shared_budget_exhaustion_skips_solve() -> None:
    def heavy_client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        del prompt
        return {
            "content": "long hypothesis", "reasoning": "",
            "prompt_tokens": 10, "completion_tokens": int(kwargs["max_tokens"]),
            "reasoning_tokens": 0, "elapsed_s": 0.05, "truncated": True, "empty": False,
        }

    gen = make_tree_generate_fn(TreeConfig(hyp_budget=50, select_budget=30, min_solve_budget=10), client_fn=heavy_client)
    res = gen("Write f(x).", max_tokens=50, seed=42)
    assert res["truncated"] is True
    assert res["empty"] is True
    assert res["completion_tokens"] == 50


def test_compare_tree_vs_linear_and_cli_parser(tmp_path: Path) -> None:
    def fake_grader(content: str) -> SandboxResult:
        return SandboxResult(passed=("return a + b" in content), elapsed_s=0.01)

    tasks = [{"task_id": "t/1", "prompt": "Write add(a, b).", "grader": fake_grader}]

    def lin_client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        del prompt, kwargs
        return {
            "content": "def add(a, b):\n    return a + b", "reasoning": "direct",
            "prompt_tokens": 25, "completion_tokens": 40, "reasoning_tokens": 10,
            "elapsed_s": 0.25, "truncated": False, "empty": False,
        }

    idx = {"n": 0}

    def tree_client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        del prompt, kwargs
        idx["n"] += 1
        txt = {1: "Hyp A", 2: "Hyp B", 3: "CHOICE: A", 4: "def add(a, b):\n    return a + b"}[idx["n"]]
        return {
            "content": txt, "reasoning": "", "prompt_tokens": 20, "completion_tokens": 10,
            "reasoning_tokens": 0, "elapsed_s": 0.1, "truncated": False, "empty": False,
        }

    ec = EvalConfig(benchmark="custom_v4", seed=42, loops=2, kv_mode="per_loop", max_tokens=256)
    t_path, l_path, log_path = tmp_path / "tree.jsonl", tmp_path / "linear.jsonl", tmp_path / "log.jsonl"
    run_linear_eval(ec, l_path, tasks=tasks, client_fn=lin_client)
    run_tree_eval(ec, TreeConfig(loops=2, kv_mode="per_loop"), t_path, tree_log_path=log_path, tasks=tasks, client_fn=tree_client)

    cmp_res = compare_tree_vs_linear(t_path, l_path, tree_log_path=log_path)
    assert cmp_res["n_paired"] == 1
    assert cmp_res["tree_prompt_tokens"] == 80
    assert cmp_res["linear_prompt_tokens"] == 25
    assert cmp_res["extra_prefill_tokens"] == 55
    assert cmp_res["tree_completion_tokens"] == 40
    assert cmp_res["discarded_completion_tokens"] == 10

    parser = cli._build_parser()
    parsed = parser.parse_args(["run", "--benchmark", "custom_v4", "--out", str(t_path), "--max-tokens", "256"])
    assert parsed.command == "run" and parsed.max_tokens == 256
