"""Testes unitarios offline (CPU doubles) para `lib.dory2_tree` e `scripts.dory2_tree`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_eval import EvalConfig, ResumeIntegrityError
from lib.dory2_tree import (
    TreeConfig,
    compare_tree_vs_linear,
    make_tree_generate_fn,
    parse_selection,
    run_linear_eval,
    run_tree_eval,
    validate_tree_budget,
    validate_tree_log_path,
)
from lib.sandbox import SandboxResult
from scripts import dory2_tree as cli


def test_tree_config_budget_and_path_validation(tmp_path: Path) -> None:
    cfg = TreeConfig(hyp_budget=64, select_budget=32, min_solve_budget=128, loops=2, kv_mode="per_loop")
    assert cfg.solve_thinking is True
    assert validate_tree_budget(256, cfg) == 128
    with pytest.raises(ValueError):
        TreeConfig(hyp_budget=0)
    with pytest.raises(ValueError):
        validate_tree_budget(130, cfg)
    out = tmp_path / "tree.jsonl"
    with pytest.raises(ValueError):
        validate_tree_log_path(out, out)
    with pytest.raises(ValueError):
        validate_tree_log_path(out, tmp_path / "tree.meta.json")
    with pytest.raises(ValueError):
        validate_tree_log_path(out, tmp_path / "tree.jsonl.meta.json")


def test_parse_selection_and_fallback() -> None:
    assert parse_selection("CHOICE: B\nSimpler O(n) scan.") == ("B", False)
    assert parse_selection("A - avoids extra memory") == ("A", False)
    assert parse_selection("B") == ("B", False)
    assert parse_selection("unclear response") == ("A", True)


def test_tree_total_cost_no_guard_zero_leakage_and_unknown_rt(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake_client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        idx = len(calls)
        if idx == 1:
            return {
                "content": "Approach A: nested loop O(n^2), edge: empty.", "reasoning": "",
                "prompt_tokens": 20, "completion_tokens": 18, "reasoning_tokens": None,
                "elapsed_s": 0.1, "truncated": False, "empty": False,
            }
        if idx == 2:
            return {
                "content": "Approach B: hash map O(n), edge: duplicates.", "reasoning": "",
                "prompt_tokens": 30, "completion_tokens": 22, "reasoning_tokens": None,
                "elapsed_s": 0.15, "truncated": False, "empty": False,
            }
        if idx == 3:
            return {
                "content": "CHOICE: B\nLinear time and clean duplicate handling.", "reasoning": "",
                "prompt_tokens": 45, "completion_tokens": 12, "reasoning_tokens": None,
                "elapsed_s": 0.08, "truncated": False, "empty": False,
            }
        return {
            "content": "def add(a, b):\n    return a + b", "reasoning": "",
            "prompt_tokens": 35, "completion_tokens": 28, "reasoning_tokens": None,
            "elapsed_s": 0.2, "truncated": False, "empty": False,
        }

    secret_test, secret_canonical = "SECRET_PRIVATE_ASSERT_999", "SECRET_CANONICAL_IMPL_888"
    tasks = [{
        "task_id": "t/1", "prompt": "Write add(a, b).", "test_code": secret_test,
        "canonical_solution": secret_canonical,
        "grader": lambda content: SandboxResult(
            passed=("return a + b" in content),
            timed_out=False,
            memory_exceeded=False,
            exit_code=0 if "return a + b" in content else 1,
            stdout="",
            stderr="",
            elapsed_s=0.01,
        ),
    }]
    tree_out, tree_log = tmp_path / "tree.jsonl", tmp_path / "tree_log.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", seed=42, loops=2, kv_mode="per_loop", max_tokens=256, thinking=False)
    tcfg = TreeConfig(hyp_budget=64, select_budget=32, min_solve_budget=128, solve_thinking=True, loops=2, kv_mode="per_loop")

    summary = run_tree_eval(cfg, tcfg, tree_out, tree_log_path=tree_log, tasks=tasks, client_fn=fake_client)
    assert summary["passed"] == 1 and summary["tree_log_rows"] == 1
    assert len(calls) == 4
    for call in calls:
        assert secret_test not in call["prompt"] and secret_canonical not in call["prompt"]
        assert "logit_bias" not in call["kwargs"] and "extra_body" not in call["kwargs"]
    assert "Approach B: hash map" in calls[3]["prompt"] and "Approach A: nested loop" not in calls[3]["prompt"]

    rec = json.loads(tree_out.read_text(encoding="utf-8").strip())
    assert rec["thinking"] is True
    assert rec["prompt_tokens"] == 130 and rec["completion_tokens"] == 80
    assert rec["reasoning_tokens"] is None
    assert rec["meta"]["solve_reasoning_tokens"] is None

    log_row = json.loads(tree_log.read_text(encoding="utf-8").strip())
    assert log_row["task_id"] == "t/1" and log_row["selected_branch"] == "B" and log_row["discarded_completion_tokens"] == 18

    # Strict resume rejects changed tree parameters via extra_meta
    with pytest.raises(ResumeIntegrityError):
        run_tree_eval(cfg, TreeConfig(hyp_budget=32, select_budget=32, min_solve_budget=128, solve_thinking=True), tree_out, tasks=tasks, client_fn=fake_client)


def test_preserves_min_solve_budget_in_b_and_select() -> None:
    budgets: list[int] = []

    def client(prompt: str, **kwargs: Any) -> dict[str, Any]:
        del prompt
        b = int(kwargs["max_tokens"])
        budgets.append(b)
        return {
            "content": f"step-{len(budgets)}", "reasoning": "",
            "prompt_tokens": 10, "completion_tokens": b, "reasoning_tokens": 0,
            "elapsed_s": 0.05, "truncated": False, "empty": False,
        }

    gen = make_tree_generate_fn(TreeConfig(hyp_budget=50, select_budget=30, min_solve_budget=100), client_fn=client)
    res = gen("Write f(x).", max_tokens=160, seed=42)
    # pre_solve_cap = 60 -> b_a=50, b_b=10, b_sel=0 (skipped), solve_budget=100
    assert budgets == [50, 10, 100]
    assert res["completion_tokens"] == 160 and res["empty"] is False


def test_compare_strict_checks_and_cli_defaults(tmp_path: Path) -> None:
    tasks = [{
        "task_id": "t/1", "prompt": "Write add(a, b).",
        "grader": lambda content: SandboxResult(
            passed=("return a + b" in content),
            timed_out=False,
            memory_exceeded=False,
            exit_code=0 if "return a + b" in content else 1,
            stdout="",
            stderr="",
            elapsed_s=0.01,
        ),
    }]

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

    ec = EvalConfig(benchmark="custom_v4", seed=42, loops=2, kv_mode="per_loop", max_tokens=256, thinking=True)
    t_path, l_path, log_path = tmp_path / "tree.jsonl", tmp_path / "linear.jsonl", tmp_path / "log.jsonl"
    run_linear_eval(ec, l_path, tasks=tasks, client_fn=lin_client)
    run_tree_eval(ec, TreeConfig(loops=2, kv_mode="per_loop", solve_thinking=True), t_path, tree_log_path=log_path, tasks=tasks, client_fn=tree_client)

    cmp_res = compare_tree_vs_linear(t_path, l_path, tree_log_path=log_path)
    assert cmp_res["n_paired"] == 1 and cmp_res["extra_prefill_tokens"] == 55 and cmp_res["discarded_completion_tokens"] == 10

    # Reject divergent thinking/temperature/max_tokens
    bad_l = tmp_path / "linear_bad.jsonl"
    row = json.loads(l_path.read_text(encoding="utf-8").strip())
    row["max_tokens"] = 512
    bad_l.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_tokens"):
        compare_tree_vs_linear(t_path, bad_l)

    parser = cli._build_parser()
    a_run = parser.parse_args(["run", "--benchmark", "custom_v4", "--out", str(t_path)])
    a_lin = parser.parse_args(["linear", "--benchmark", "custom_v4", "--out", str(l_path)])
    assert a_run.no_thinking is False and a_lin.no_thinking is False
