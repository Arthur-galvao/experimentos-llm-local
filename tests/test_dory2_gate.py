"""Testes CPU para `lib.dory2_gate` e `scripts.dory2_gate`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from lib.dory2_gate import GatePolicy, audit_failures_from_rows, evaluate_gate, load_report_and_rows
from lib.dory2_report import build_report_from_files, dumps_report_json
from scripts import dory2_gate as cli


def _make_pair_rows(
    benchmark: str,
    n: int,
    *,
    cap: int,
    base_pass_n: int,
    cand_pass_n: int,
    base_tok: int = 1000,
    cand_tok: int = 400,
    cand_trunc_n: int = 0,
    cand_empty_n: int = 0,
    protocol: str = "proto_v1",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        tid = f"{benchmark}/{i}"
        b_pass = i < base_pass_n
        c_pass = i < cand_pass_n
        c_trunc = i >= n - cand_trunc_n if cand_trunc_n else False
        c_empty = i >= n - cand_empty_n if cand_empty_n else False
        rows.append(
            {
                "task_id": tid,
                "benchmark": benchmark,
                "arm": "base",
                "seed": 42,
                "passed": b_pass,
                "prompt_tokens": 100,
                "completion_tokens": base_tok,
                "reasoning_tokens": base_tok - 100,
                "elapsed_s": 2.0,
                "truncated": False,
                "empty": False,
                "model": "dory",
                "loops": 2,
                "kv_mode": "per_loop",
                "max_tokens": cap,
                "eval_protocol": protocol,
                "content": "def f(): return 1",
                "reasoning": "step by step reasoning",
            }
        )
        rows.append(
            {
                "task_id": tid,
                "benchmark": benchmark,
                "arm": "cand",
                "seed": 42,
                "passed": c_pass,
                "prompt_tokens": 100,
                "completion_tokens": cand_tok,
                "reasoning_tokens": max(0, cand_tok - 80),
                "elapsed_s": 0.9,
                "truncated": c_trunc,
                "empty": c_empty,
                "model": "dory",
                "loops": 2,
                "kv_mode": "last_loop",
                "max_tokens": cap,
                "eval_protocol": protocol,
                "content": "" if c_empty else "def f(): return 1",
                "reasoning": "short reasoning",
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_full_gate_promotes_and_reports_scicode_gap(tmp_path: Path) -> None:
    rows = (
        _make_pair_rows("custom_v4", 126, cap=81920, base_pass_n=110, cand_pass_n=112, base_tok=1000, cand_tok=450)
        + _make_pair_rows("humaneval+", 164, cap=16000, base_pass_n=148, cand_pass_n=148, base_tok=800, cand_tok=350)
        + _make_pair_rows("mbpp+", 378, cap=16000, base_pass_n=320, cand_pass_n=322, base_tok=700, cand_tok=300)
    )
    jsonl = _write_jsonl(tmp_path / "all.jsonl", rows)
    out = tmp_path / "gate.json"

    rc = cli.main(
        [
            "--baseline",
            "base",
            "--candidate",
            "cand",
            "--n-boot",
            "200",
            "-o",
            str(out),
            str(jsonl),
        ]
    )
    assert rc == 0
    gate = json.loads(out.read_text(encoding="utf-8"))
    assert gate["verdict"] == "PROMOTE"
    assert gate["promoted"] is True
    assert gate["scicode_gap"]["status"] == "MISSING_GAP"
    assert gate["scicode_gap"]["expected_subproblems"] == 288
    for bench in ("custom_v4", "humaneval+", "mbpp+"):
        assert gate["benchmarks"][bench]["passed"] is True
        assert gate["benchmarks"][bench]["token_savings"] >= 0.50


def test_gate_rejects_low_savings_or_accuracy_drop_or_truncation(tmp_path: Path) -> None:
    # Economia de apenas 30% em humaneval+ e truncamento alto em mbpp+
    rows = (
        _make_pair_rows("custom_v4", 126, cap=81920, base_pass_n=110, cand_pass_n=105, base_tok=1000, cand_tok=400)
        + _make_pair_rows("humaneval+", 164, cap=16000, base_pass_n=140, cand_pass_n=140, base_tok=1000, cand_tok=700)
        + _make_pair_rows("mbpp+", 378, cap=16000, base_pass_n=320, cand_pass_n=320, base_tok=1000, cand_tok=400, cand_trunc_n=30)
    )
    jsonl = _write_jsonl(tmp_path / "fail.jsonl", rows)
    out = tmp_path / "gate_fail.json"

    rc = cli.main(["--baseline", "base", "--candidate", "cand", "--n-boot", "200", "-o", str(out), str(jsonl)])
    assert rc == 1
    gate = json.loads(out.read_text(encoding="utf-8"))
    assert gate["verdict"] == "REJECT"
    assert "accuracy_ge_baseline" in gate["benchmarks"]["custom_v4"]["failed_checks"]
    assert "token_savings_ge_target" in gate["benchmarks"]["humaneval+"]["failed_checks"]
    assert "truncation" in gate["benchmarks"]["mbpp+"]["failed_checks"]


def test_pilot_separation_by_n_and_cap(tmp_path: Path) -> None:
    # n=18, cap=4096 em custom_v4 -> piloto censurado por orçamento, nunca promove
    rows = _make_pair_rows("custom_v4", 18, cap=4096, base_pass_n=10, cand_pass_n=12, base_tok=1000, cand_tok=300)
    jsonl = _write_jsonl(tmp_path / "pilot.jsonl", rows)
    out = tmp_path / "pilot_gate.json"

    rc = cli.main(
        [
            "--baseline",
            "base",
            "--candidate",
            "cand",
            "--required-benchmarks",
            "custom_v4",
            "--n-boot",
            "200",
            "-o",
            str(out),
            str(jsonl),
        ]
    )
    assert rc == 3
    gate = json.loads(out.read_text(encoding="utf-8"))
    assert gate["verdict"] == "PILOT_ONLY"
    assert gate["promoted"] is False
    b = gate["benchmarks"]["custom_v4"]
    assert b["is_pilot"] is True
    assert "coverage" in b["failed_checks"]
    assert "cap" in b["failed_checks"]


def test_report_json_input_and_scicode_requirement(tmp_path: Path) -> None:
    rows = _make_pair_rows("humaneval+", 164, cap=16000, base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400)
    jsonl = _write_jsonl(tmp_path / "he.jsonl", rows)
    rep = build_report_from_files([jsonl], baseline="base", candidate="cand", n_boot=200)
    rep_path = tmp_path / "report.json"
    rep_path.write_text(dumps_report_json(rep), encoding="utf-8")

    # Sem --require-scicode e com --required-benchmarks humaneval+ -> PROMOTE
    out_ok = tmp_path / "ok.json"
    rc_ok = cli.main(
        [
            "--report",
            str(rep_path),
            "--required-benchmarks",
            "humaneval+",
            "--cap",
            "humaneval+=16000",
            "-o",
            str(out_ok),
        ]
    )
    assert rc_ok == 0
    gate_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert gate_ok["overall_autofa"]["source"] == "report_summary_only"

    # Com --require-scicode -> REJECT por lacuna SciCode
    out_sc = tmp_path / "sc.json"
    rc_sc = cli.main(
        [
            "--report",
            str(rep_path),
            "--required-benchmarks",
            "humaneval+",
            "--require-scicode",
            "-o",
            str(out_sc),
        ]
    )
    assert rc_sc == 1
    gate_sc = json.loads(out_sc.read_text(encoding="utf-8"))
    assert gate_sc["scicode_gap"]["blocks_promotion"] is True


def test_autofa_failure_categories() -> None:
    rows = [
        {"arm": "c", "passed": True, "content": "def f(): return 1"},
        {"arm": "c", "passed": False, "content": "<|im_end|>def f(): pass"},
        {"arm": "c", "passed": False, "empty": True, "completion_tokens": 50, "content": "", "reasoning": "abc"},
        {"arm": "c", "passed": False, "truncated": True, "content": "def f(): return 1"},
        {"arm": "c", "passed": False, "reasoning_tokens": 0, "content": "def f(): return 1"},
        {"arm": "c", "passed": False, "reasoning_tokens": 8, "content": "def f(): return 1"},
        {"arm": "c", "passed": False, "reasoning": "a b c d " * 12, "content": "def f(): return 1"},
        {"arm": "c", "passed": False, "content": "def f(:\n  pass"},
        {"arm": "c", "passed": False, "content": "def f(): return 999", "reasoning": "unique words one two three four five six seven eight"},
    ]
    audit = audit_failures_from_rows(rows, arm="c")
    assert audit["n_failed"] == 8
    assert audit["harness_bug_count"] == 3
    assert audit["model_fault_count"] == 5
    for cat in (
        "special_token_leak",
        "empty_code_extraction",
        "truncation",
        "premature_nothink",
        "ultra_short_cot",
        "repetition_4gram_loop",
        "syntax_error",
        "logic_or_runtime_fail",
    ):
        assert audit["by_category"][cat] == 1


def test_cli_help_and_validation_error() -> None:
    proc = subprocess.run([sys.executable, "-m", "scripts.dory2_gate", "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
    assert "--min-token-savings" in proc.stdout
    assert "--pilot" in proc.stdout
    assert cli.main([]) == 2


def test_gate_rejects_incomplete_unique_task_coverage_across_multiple_seeds(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for seed in (42, 43):
        for i in range(82):
            for arm, tok in (("base", 200), ("cand", 100)):
                rows.append(
                    {
                        "task_id": f"HumanEval/{i}",
                        "benchmark": "humaneval+",
                        "arm": arm,
                        "seed": seed,
                        "passed": True,
                        "prompt_tokens": 50,
                        "completion_tokens": tok,
                        "reasoning_tokens": 40,
                        "elapsed_s": 0.5,
                        "truncated": False,
                        "empty": False,
                        "model": "dory",
                        "loops": 2,
                        "kv_mode": "per_loop",
                        "max_tokens": 16384,
                        "temperature": 1.0,
                        "top_p": 0.95,
                    }
                )
    p = tmp_path / "multi_seed.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    report, raw_rows = load_report_and_rows(jsonl_paths=[p], baseline="base", candidate="cand", n_boot=200)
    res = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=raw_rows)
    bench = res["benchmarks"]["humaneval+"]
    assert bench["n_pairs"] == 164
    assert bench["n_unique_tasks"] == 82
    assert bench["checks"]["coverage"] is False
    assert bench["is_pilot"] is True
    assert res["verdict"] == "PILOT_ONLY"
    assert res["promoted"] is False
