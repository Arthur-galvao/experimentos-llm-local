"""CPU-only tests with doubles for `lib.dory2_phase` and `scripts.dory2_phase`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_eval import EvalConfig
from lib.dory2_phase import (
    PhaseConfig,
    build_handoff_messages,
    compare_phase_vs_control,
    compute_phase_cost,
    control_arm_name,
    make_two_phase_generate_fn,
    phase_arm_name,
    run_control_eval,
    run_phase_eval,
)


def _sample_tasks() -> list[dict[str, Any]]:
    return [
        {
            "task_id": "t1",
            "prompt": "Write add(a, b) returning a + b.",
            "entry_point": "add",
            "test_code": "def check(fn):\n    assert fn(2, 3) == 5\n    assert fn(-1, 1) == 0\n",
        },
        {
            "task_id": "t2",
            "prompt": "Write mul(a, b) returning a * b.",
            "entry_point": "mul",
            "test_code": "def check(fn):\n    assert fn(3, 4) == 12\n",
        },
    ]


class _FakeTwoEndpoints:
    """In-memory double simulating two separate llama.cpp servers (L1 think, L2 code)."""

    def __init__(self, *, truncate_task_substr: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.truncate_task_substr = truncate_task_substr

    def __call__(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, **kwargs})
        url = kwargs["base_url"]
        max_tokens = int(kwargs["max_tokens"])

        # Phase 1: L=1 think endpoint
        if "8081" in url:
            if self.truncate_task_substr and self.truncate_task_substr in prompt:
                return {
                    "content": "",
                    "reasoning": "still thinking when cap hit",
                    "prompt_tokens": 50,
                    "completion_tokens": max_tokens,
                    "reasoning_tokens": max_tokens,
                    "elapsed_s": 0.4,
                    "truncated": True,
                    "empty": True,
                }
            return {
                "content": "",
                "reasoning": f"Plan for {prompt[:16]}",
                "prompt_tokens": 50,
                "completion_tokens": 120,
                "reasoning_tokens": 120,
                "elapsed_s": 0.25,
                "truncated": False,
                "empty": True,
            }

        # Phase 2 or Control: L=2 code endpoint
        extra = kwargs.get("extra_body") or {}
        is_handoff = "messages" in extra
        code = (
            "```python\ndef add(a, b):\n    return a + b\n```"
            if "add(" in prompt
            else "```python\ndef mul(a, b):\n    return a * b\n```"
        )
        if is_handoff:
            return {
                "content": code,
                "reasoning": "",
                "prompt_tokens": 180,  # full re-prefill (50 prompt + 120 think + 10 overhead)
                "completion_tokens": 30,
                "reasoning_tokens": 0,
                "elapsed_s": 0.15,
                "truncated": False,
                "empty": False,
            }
        # Single-phase L=2 control
        return {
            "content": code,
            "reasoning": "Full L2 CoT",
            "prompt_tokens": 50,
            "completion_tokens": 150,
            "reasoning_tokens": 120,
            "elapsed_s": 0.60,
            "truncated": False,
            "empty": False,
        }


def test_arm_names_and_phase_config_validation() -> None:
    assert phase_arm_name(1, 2, "per_loop") == "move37_l1_to_l2_per_loop"
    assert control_arm_name(2, "last_loop") == "control_l2_last_loop"
    with pytest.raises(ValueError):
        PhaseConfig(think_loops=0)
    with pytest.raises(ValueError):
        PhaseConfig(code_loops=5)
    with pytest.raises(ValueError):
        PhaseConfig(kv_mode="invalid")
    with pytest.raises(ValueError):
        PhaseConfig(think_base_url="")


def test_handoff_messages_and_dory2_layer_cost() -> None:
    msgs = build_handoff_messages("Solve X", "step 1", system_prompt="sys")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[-1] == {"role": "assistant", "content": "", "reasoning_content": "step 1"}

    # Dory2.0: K=1 => 52 layers (1.0x), K=2 => 76 layers (76/52 = 1.461538x)
    cost = compute_phase_cost(
        p1_prompt_tokens=50,
        p1_completion_tokens=100,
        p2_prompt_tokens=160,
        p2_completion_tokens=40,
        think_loops=1,
        code_loops=2,
    )
    assert cost["total_prefill_tokens"] == 210
    assert cost["extra_prefill_tokens"] == 160
    assert cost["total_decode_tokens"] == 140
    assert cost["phase1_l1_eq"] == pytest.approx(150.0, rel=1e-3)
    assert cost["phase2_prefill_l1_eq"] == pytest.approx(160 * (76 / 52), rel=1e-3)
    assert cost["phase2_decode_l1_eq"] == pytest.approx(40 * (76 / 52), rel=1e-3)
    assert 0.0 < cost["prefill_share"] < 1.0


def test_phase2_handoff_payload_matches_llama_continuation_contract() -> None:
    double = _FakeTwoEndpoints()
    gen = make_two_phase_generate_fn(PhaseConfig(), client_fn=double)
    gen(
        "Write add(a, b) returning a + b.",
        base_url="unused",
        model="unused",
        max_tokens=512,
        seed=3,
        thinking=True,
        temperature=0.0,
        top_p=1.0,
    )

    p2 = next(c for c in double.calls if "8082" in c["base_url"])
    extra = p2["extra_body"]
    assert extra["add_generation_prompt"] is False
    assert extra["continue_final_message"] == "content"
    assert extra["chat_template_kwargs"] == {"enable_thinking": True}

    final = extra["messages"][-1]
    assert final["role"] == "assistant"
    assert final["content"] == ""
    assert final["reasoning_content"].startswith("Plan for Write add")
    assert "<think>" not in final["content"] and "</think>" not in final["content"]


def test_two_phase_routing_budget_and_compare_vs_control(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    double = _FakeTwoEndpoints()
    phase_out = tmp_path / "move37.jsonl"
    phase_log = tmp_path / "move37_trace.jsonl"
    ctrl_out = tmp_path / "control_l2.jsonl"

    eval_cfg = EvalConfig(benchmark="humaneval+", max_tokens=512, seed=7, kv_mode="last_loop")
    phase_cfg = PhaseConfig(
        think_base_url="http://127.0.0.1:8081/v1",
        code_base_url="http://127.0.0.1:8082/v1",
        think_loops=1,
        code_loops=2,
        kv_mode="last_loop",
        min_code_tokens=128,
    )

    p_sum = run_phase_eval(
        eval_cfg, phase_cfg, phase_out, phase_log_path=phase_log, tasks=tasks, client_fn=double
    )
    c_sum = run_control_eval(
        EvalConfig(
            benchmark="humaneval+",
            loops=2,
            kv_mode="last_loop",
            base_url="http://127.0.0.1:8082/v1",
            max_tokens=512,
            seed=7,
        ),
        ctrl_out,
        tasks=tasks,
        client_fn=double,
    )

    # Distinct canonical arm identification
    assert p_sum["arm"] == "move37_l1_to_l2_last_loop"
    assert c_sum["arm"] == "control_l2_last_loop"
    assert p_sum["passed"] == 2 and c_sum["passed"] == 2

    # Verify two-endpoint routing & remaining budget enforcement
    p1_calls = [c for c in double.calls if "8081" in c["base_url"]]
    p2_calls = [c for c in double.calls if "8082" in c["base_url"] and "messages" in (c.get("extra_body") or {})]
    assert len(p1_calls) == 2 and len(p2_calls) == 2
    assert p1_calls[0]["max_tokens"] == 512 - 128
    assert p1_calls[0]["extra_body"]["stop"] == ["</think>"]
    assert p2_calls[0]["max_tokens"] == 512 - 120
    assert p2_calls[0]["thinking"] is True
    assert p2_calls[0]["extra_body"]["messages"][-1]["reasoning_content"].startswith("Plan for")

    # Compare paired JSONLs + phase trace
    cmp = compare_phase_vs_control(phase_out, ctrl_out, phase_log_path=phase_log)
    assert cmp["n_paired"] == 2
    assert cmp["phase_arm"] == "move37_l1_to_l2_last_loop"
    assert cmp["control_arm"] == "control_l2_last_loop"
    assert cmp["pass_rate_delta"] == 0.0
    assert cmp["extra_prefill_tokens"] == 360  # 2 * 180 re-prefill tokens
    assert cmp["speedup_wall"] == pytest.approx(1.2 / 0.8, rel=1e-3)
    assert cmp["phase2_skipped_count"] == 0
    assert cmp["phase2_prefill_l1_eq_tokens"] > 0

    # CLI compare subcommand works end-to-end
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_phase",
            "compare",
            "--phase",
            str(phase_out),
            "--control",
            str(ctrl_out),
            "--phase-log",
            str(phase_log),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_cmp = json.loads(proc.stdout)
    assert cli_cmp["phase_arm"] == "move37_l1_to_l2_last_loop"
    assert cli_cmp["extra_prefill_tokens"] == 360


def test_phase1_truncation_skips_phase2_and_same_arm_rejected(tmp_path: Path) -> None:
    tasks = _sample_tasks()
    double = _FakeTwoEndpoints(truncate_task_substr="mul(")
    phase_out = tmp_path / "m37.jsonl"
    phase_log = tmp_path / "m37_trace.jsonl"

    summary = run_phase_eval(
        EvalConfig(benchmark="humaneval+", max_tokens=256, seed=1),
        PhaseConfig(think_max_tokens=200),
        phase_out,
        phase_log_path=phase_log,
        tasks=tasks,
        client_fn=double,
    )
    assert summary["passed"] == 1
    assert summary["truncated"] == 1
    assert summary["empty"] == 1

    traces = [json.loads(line) for line in phase_log.read_text(encoding="utf-8").splitlines() if line]
    assert [t["p2_skipped"] for t in traces] == [False, True]
    assert traces[1]["p2_prompt_tokens"] == 0

    # Reject identical arm names when comparing
    with pytest.raises(ValueError, match="indistinguíveis"):
        compare_phase_vs_control(phase_out, phase_out)
