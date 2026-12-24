"""Testes CPU do piloto Fathom Code (`lib` + CLI), com sandbox real e doubles."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_eval import EvalConfig, run_eval
from lib.dory2_fathom import (
    ARMS,
    FATHOM_SYSTEM_PROMPT,
    FathomConfig,
    generate_fathom,
    make_generate_fn,
    requirement_anchors,
    validate_plan,
)
from lib.dory2_report import build_report_from_files
from scripts import dory2_fathom as cli

REPO = Path(__file__).resolve().parents[1]


def resp(content: str, *, reasoning: str = "", p: int = 10, c: int = 5,
         rt: int | None = 2, elapsed: float = 0.1, truncated: bool = False) -> dict[str, Any]:
    return {
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": p,
        "completion_tokens": c,
        "reasoning_tokens": rt,
        "elapsed_s": elapsed,
        "truncated": truncated,
        "empty": not content.strip(),
    }


class Recorder:
    def __init__(self, responses: list[dict[str, Any]] | None = None, *, malicious_plan: str | None = None) -> None:
        self.responses = list(responses or [])
        self.malicious_plan = malicious_plan
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompt: str, **kw: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, **kw})
        if self.responses:
            return self.responses.pop(0)
        system = str(kw.get("system_prompt") or "")
        if "PLAN ONLY" in system:
            plan = self.malicious_plan or "# SPEC double\n# INV entrada numerica\n# PLAN return 2*x\n# EDGE zero/negativos"
            return resp(plan, p=11, c=7, rt=None, elapsed=0.2)
        bad = "FAILME" in prompt
        body = "return x * 3" if bad else "return x * 2"
        code = f"```python\ndef double(x):\n    {body}\n```"
        return resp(code, reasoning="final curto", p=23, c=5, rt=2, elapsed=0.3)


def task(task_id: str = "t_pass", marker: str = "") -> dict[str, Any]:
    return {
        "task_id": task_id,
        "prompt": f"{marker}\nImplemente def double(x): retornando o dobro de x.",
        "entry_point": "double",
        "test_code": "def check(f):\n    assert f(3) == 6\n    assert f(-2) == -4",
    }


def eval_cfg(tmp_path: Path, arm: str) -> EvalConfig:
    return EvalConfig(
        benchmark="custom_v4", arm=arm, seed=42, loops=2, kv_mode="per_loop",
        base_url="http://double.local/v1", model="double", max_tokens=128,
        temperature=1.0, top_p=0.95, max_retries=0,
    )


def test_config_and_arm_presets() -> None:
    assert tuple(ARMS) == ("baseline_k2", "fathom_k2", "fathom_plan_k2")
    assert ARMS["baseline_k2"]["phases"] == 1
    assert ARMS["fathom_k2"]["fathom_prompt"] is True
    assert ARMS["fathom_plan_k2"]["phases"] == 2
    assert FathomConfig("baseline_k2").mode == "baseline"
    assert FathomConfig("fathom_plan_k2").phases == 2
    with pytest.raises(ValueError, match="arm desconhecido"):
        FathomConfig("inexistente")
    with pytest.raises(ValueError, match="plan_max_tokens"):
        FathomConfig(plan_max_tokens=0)
    with pytest.raises(ValueError, match="max_plan_chars"):
        FathomConfig(max_plan_chars=-1)


def test_static_plan_validation_and_anchors() -> None:
    prompt = "Implemente def double(x): retorne o dobro. Também function named `helper`."
    assert requirement_anchors(prompt)[:2] == ["double", "helper"]
    info = validate_plan("# SPEC double helper\n# PLAN direto", prompt, max_plan_chars=100)
    assert info["nonempty"] is True
    assert info["tag_leak"] is False
    assert info["within_char_budget"] is True
    assert info["requirement_anchors_preserved"] is True
    assert info["compression_vs_prompt"] < 1.0
    leaky = validate_plan("</think> exec x", prompt)
    assert leaky["tag_leak"] is True
    assert "exec" in leaky["dangerous_tokens"]


def test_single_phase_arms_preserve_sampling_and_prompt_contract() -> None:
    base = Recorder([resp("ok", p=1, c=2, rt=0)])
    generate_fathom(
        "prompt", base_url="u", model="m", max_tokens=99, seed=42, thinking=True,
        temperature=1.0, top_p=0.95, config=FathomConfig("baseline_k2"), base_generate_fn=base,
    )
    assert "system_prompt" not in base.calls[0]
    assert base.calls[0]["temperature"] == 1.0
    assert base.calls[0]["top_p"] == 0.95
    assert base.calls[0]["seed"] == 42
    assert base.calls[0]["max_tokens"] == 99

    fat = Recorder([resp("ok", p=1, c=2, rt=0)])
    generate_fathom(
        "prompt", base_url="u", model="m", max_tokens=99, seed=42, thinking=True,
        temperature=1.0, top_p=0.95, config=FathomConfig("fathom_k2"), base_generate_fn=fat,
    )
    assert FATHOM_SYSTEM_PROMPT in fat.calls[0]["system_prompt"]
    assert "logit_bias" not in fat.calls[0]


def test_two_phase_exact_cost_accounting_and_sidecar(tmp_path: Path) -> None:
    double = Recorder()
    sidecar = tmp_path / "phases.jsonl"
    phase_log: list[dict[str, Any]] = []
    out = generate_fathom(
        "Implemente def double(x): retorne o dobro.",
        base_url="u", model="m", max_tokens=128, seed=42, thinking=True,
        temperature=1.0, top_p=0.95, config=FathomConfig("fathom_plan_k2", plan_max_tokens=32),
        base_generate_fn=double, phase_log=phase_log, phase_log_path=sidecar,
    )
    assert len(double.calls) == 2
    assert double.calls[0]["max_tokens"] == 32
    assert double.calls[1]["max_tokens"] == 128
    assert double.calls[0]["thinking"] is True
    assert double.calls[1]["thinking"] is True
    assert out["prompt_tokens"] == 34       # 11 + re-prefill 23
    assert out["completion_tokens"] == 12   # plano 7 + final 5
    assert out["reasoning_tokens"] == 9     # plano 7 + reasoning final reportado 2
    assert out["elapsed_s"] == pytest.approx(0.5)
    assert out["truncated"] is False
    row = phase_log[0]
    assert row["phase1_prompt_tokens"] == 11
    assert row["phase1_completion_tokens"] == 7
    assert row["phase2_prompt_tokens"] == 23
    assert row["phase2_completion_tokens"] == 5
    assert row["extra_prompt_tokens"] == 23
    assert row["extra_completion_tokens"] == 7
    assert row["plan_chars"] > 0
    assert row["requirement_anchors_preserved"] is True
    assert json.loads(sidecar.read_text().strip())["total_prompt_tokens"] == 34


def test_truncation_propagates_from_either_phase() -> None:
    responses = [
        resp("plano", p=1, c=3, rt=None, truncated=True),
        resp("def double(x):\n    return 2*x", p=2, c=4, rt=0, truncated=False),
    ]
    out = generate_fathom(
        "def double(x):", base_url="u", model="m", max_tokens=9, seed=42, thinking=True,
        temperature=1.0, top_p=0.95, config=FathomConfig("fathom_plan_k2"), base_generate_fn=Recorder(responses),
    )
    assert out["truncated"] is True


def test_phase2_contains_complete_original_prompt() -> None:
    original = "LINHA_UNICA_DO_REQUISITO\nImplemente def double(x): retorne o dobro."
    double = Recorder()
    generate_fathom(
        original, base_url="u", model="m", max_tokens=128, seed=42, thinking=True,
        temperature=1.0, top_p=0.95, config=FathomConfig("fathom_plan_k2"), base_generate_fn=double,
    )
    phase2_prompt = double.calls[1]["prompt"]
    assert phase2_prompt.startswith(original)
    assert "LINHA_UNICA_DO_REQUISITO" in phase2_prompt
    assert "# FATHOM PLAN" in phase2_prompt


def test_end_to_end_run_eval_real_sandbox_pass_fail_and_report(tmp_path: Path) -> None:
    tasks = [task("t_pass"), task("t_fail", "FAILME")]
    out = tmp_path / "fathom.jsonl"
    summary = run_eval(
        eval_cfg(tmp_path, "fathom_plan_k2"), out, tasks=tasks,
        generate_fn=make_generate_fn(FathomConfig("fathom_plan_k2"), base_generate_fn=Recorder()),
    )
    assert summary["total"] == 2
    assert summary["passed"] == 1
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["passed"] for r in rows] == [True, False]
    assert all(r["prompt_tokens"] == 34 and r["completion_tokens"] == 12 for r in rows)
    assert all(r["eval_protocol"] == "sandbox_unit_tests" for r in rows)

    base_out = tmp_path / "baseline.jsonl"
    base_rec = Recorder([
        resp("```python\ndef double(x):\n    return x * 2\n```", p=23, c=5, rt=2),
        resp("```python\ndef double(x):\n    return x * 3\n```", p=23, c=5, rt=2),
    ])
    run_eval(
        eval_cfg(tmp_path, "baseline_k2"), base_out, tasks=tasks,
        generate_fn=make_generate_fn(FathomConfig("baseline_k2"), base_generate_fn=base_rec),
    )
    report = build_report_from_files([base_out, out], baseline="baseline_k2", candidate="fathom_plan_k2", n_boot=20)
    assert report["overall"]["paired"]["n_pairs"] == 2


def test_malicious_plan_is_never_executed_and_final_only_goes_to_sandbox(tmp_path: Path) -> None:
    marker = tmp_path / "plan_executed_marker"
    malicious = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')\nsubprocess.run(['true'])"
    double = Recorder(malicious_plan=malicious)
    out = tmp_path / "malicious.jsonl"
    summary = run_eval(
        eval_cfg(tmp_path, "fathom_plan_k2"), out, tasks=[task()],
        generate_fn=make_generate_fn(FathomConfig("fathom_plan_k2"), base_generate_fn=double),
    )
    assert summary["passed"] == 1
    assert not marker.exists()
    assert "subprocess" in double.calls[1]["prompt"]  # texto citado no handoff, não execução

    tree = ast.parse((REPO / "lib" / "dory2_fathom.py").read_text(encoding="utf-8"))
    forbidden = {"eval", "exec", "system", "popen", "run", "call"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            assert name not in forbidden


def test_cli_demo_subprocess_exit_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_fathom", "--demo"],
        cwd=REPO, text=True, capture_output=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "demo_synthetic_cpu_doubles"
    assert set(payload["arms"]) == set(ARMS)
    assert all(v["pass_rate"] == 1.0 for v in payload["arms"].values())
    assert payload["arms"]["fathom_plan_k2"]["total_completion_tokens"] < payload["arms"]["baseline_k2"]["total_completion_tokens"]
    assert "não são evidência" in payload["warning"]


def test_cli_standard_mode_with_injected_double(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "cli.jsonl"
    phase_log = tmp_path / "cli_phases.jsonl"
    rc = cli.main([
        "--benchmark", "custom_v4", "--output", str(output), "--arm", "fathom_plan_k2",
        "--plan-max-tokens", "32", "--max-retries", "0", "--phase-log", str(phase_log),
    ], base_generate_fn=Recorder(), tasks=[task()])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] == 1
    assert payload["fathom"] == {
        "arm": "fathom_plan_k2", "phases": 2, "plan_max_tokens": 32, "phases_logged": 1, "guard": "none"
    }
    assert output.exists() and phase_log.exists()
