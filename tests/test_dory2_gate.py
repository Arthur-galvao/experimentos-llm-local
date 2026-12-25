"""Testes CPU para `lib.dory2_gate` e `scripts.dory2_gate`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_gate import (
    GatePolicy,
    GateValidationError,
    _evaluate_benchmark,
    audit_failures_from_rows,
    custom_v4_canonical_task_ids,
    evaluate_gate,
    load_report_and_rows,
)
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
    protocol: str | None = None,
) -> list[dict[str, Any]]:
    row_protocol = protocol or ("evalplus_base_plus_v1" if benchmark in ("humaneval+", "mbpp+") else "custom_v4")
    rows: list[dict[str, Any]] = []
    canonical_ids = custom_v4_canonical_task_ids(benchmark)
    if canonical_ids is not None:
        task_ids = sorted(canonical_ids)[:n]
        assert len(task_ids) == n
    else:
        task_ids = [f"{benchmark}/{i}" for i in range(n)]
    for i in range(n):
        tid = task_ids[i]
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
                "eval_protocol": row_protocol,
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
                "eval_protocol": row_protocol,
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
        _make_pair_rows("custom_v4_full", 504, cap=81920, base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=450)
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
    for bench in ("custom_v4_full", "humaneval+", "mbpp+"):
        assert gate["benchmarks"][bench]["passed"] is True
        assert gate["benchmarks"][bench]["token_savings"] >= 0.50


def test_gate_rejects_low_savings_or_accuracy_drop_or_truncation(tmp_path: Path) -> None:
    # Economia de apenas 30% em humaneval+ e truncamento alto em mbpp+
    rows = (
        _make_pair_rows("custom_v4_full", 504, cap=81920, base_pass_n=440, cand_pass_n=420, base_tok=1000, cand_tok=400)
        + _make_pair_rows("humaneval+", 164, cap=16000, base_pass_n=140, cand_pass_n=140, base_tok=1000, cand_tok=700)
        + _make_pair_rows("mbpp+", 378, cap=16000, base_pass_n=320, cand_pass_n=320, base_tok=1000, cand_tok=400, cand_trunc_n=30)
    )
    jsonl = _write_jsonl(tmp_path / "fail.jsonl", rows)
    out = tmp_path / "gate_fail.json"

    rc = cli.main(["--baseline", "base", "--candidate", "cand", "--n-boot", "200", "-o", str(out), str(jsonl)])
    assert rc == 1
    gate = json.loads(out.read_text(encoding="utf-8"))
    assert gate["verdict"] == "REJECT"
    assert "accuracy_ge_baseline" in gate["benchmarks"]["custom_v4_full"]["failed_checks"]
    assert "token_savings_ge_target" in gate["benchmarks"]["humaneval+"]["failed_checks"]
    assert "truncation" in gate["benchmarks"]["mbpp+"]["failed_checks"]


def test_pilot_separation_by_n_and_cap(tmp_path: Path) -> None:
    # n=126, cap=4096 em custom_v4 quick -> piloto, nunca promove
    rows = _make_pair_rows("custom_v4", 126, cap=4096, base_pass_n=100, cand_pass_n=110, base_tok=1000, cand_tok=300)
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
    assert b["passed"] is False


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
            str(jsonl),
        ]
    )
    assert rc_ok == 0
    gate_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert gate_ok["overall_autofa"]["source"] == "jsonl_autofa"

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
            str(jsonl),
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


def _gate_from_rows(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    *,
    required: tuple[str, ...] = ("custom_v4_full",),
    cap_overrides: dict[str, int] | None = None,
) -> dict[str, Any]:
    jsonl = _write_jsonl(tmp_path / "rows.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=100)
    return evaluate_gate(
        report,
        policy=GatePolicy(required_benchmarks=required),
        raw_rows=raw_rows,
        cap_overrides=cap_overrides,
    )


def test_custom_v4_full_cap_4096_blocks_gate_and_override_cannot_raise_it(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "custom_v4_full", 504, cap=4096,
        base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400,
    )
    gate = _gate_from_rows(tmp_path, rows, cap_overrides={"custom_v4_full": 81920})
    bench = gate["benchmarks"]["custom_v4_full"]
    assert bench["observed_cap"] == 4096
    assert bench["effective_cap"] == 4096
    assert bench["expected_cap"] == 81920
    assert bench["checks"]["cap"] is False
    assert gate["promoted"] is False


def test_missing_cap_blocks_gate_and_override_cannot_supply_it(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "custom_v4_full", 504, cap=81920,
        base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400,
    )
    for row in rows:
        row.pop("max_tokens", None)
        row.pop("max_new_tokens", None)
    gate = _gate_from_rows(tmp_path, rows, cap_overrides={"custom_v4_full": 81920})
    bench = gate["benchmarks"]["custom_v4_full"]
    assert bench["observed_cap"] is None
    assert bench["effective_cap"] is None
    assert bench["checks"]["cap"] is False
    assert gate["verdict"] == "REJECT"
    assert gate["promoted"] is False


def test_custom_v4_quick_126_is_always_pilot_while_custom_v4_full_504_can_gate(tmp_path: Path) -> None:
    quick_rows = _make_pair_rows(
        "custom_v4", 126, cap=81920,
        base_pass_n=100, cand_pass_n=110, base_tok=1000, cand_tok=300,
    )
    quick = _gate_from_rows(tmp_path, quick_rows, required=("custom_v4",))
    assert quick["verdict"] == "PILOT_ONLY"
    assert quick["benchmarks"]["custom_v4"]["is_pilot"] is True
    assert quick["benchmarks"]["custom_v4"]["passed"] is False

    full_rows = _make_pair_rows(
        "custom_v4_full", 504, cap=81920,
        base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400,
    )
    full_jsonl = _write_jsonl(tmp_path / "full.jsonl", full_rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[full_jsonl], baseline="base", candidate="cand", n_boot=100)
    full = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("custom_v4_full",)), raw_rows=raw_rows)
    assert full["verdict"] == "PROMOTE"
    assert full["benchmarks"]["custom_v4_full"]["n_unique_tasks"] == 504


def test_humaneval_and_mbpp_aliases_without_plus_are_not_accepted(tmp_path: Path) -> None:
    rows = (
        _make_pair_rows("custom_v4_full", 504, cap=81920, base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400)
        + _make_pair_rows("humaneval", 164, cap=16000, base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400)
        + _make_pair_rows("mbpp", 378, cap=16000, base_pass_n=320, cand_pass_n=325, base_tok=1000, cand_tok=400)
    )
    jsonl = _write_jsonl(tmp_path / "aliases.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=100)
    gate = evaluate_gate(report, raw_rows=raw_rows)
    assert "humaneval+" in gate["missing_required_benchmarks"]
    assert "mbpp+" in gate["missing_required_benchmarks"]
    assert gate["verdict"] == "REJECT"


@pytest.mark.parametrize(
    "bad_protocol",
    (
        "evalplus_fallback_base_only_v1",
        "evalplus_fallback_hf_dataset_v1",
        "base-only",
        "hf_dataset",
        "unknown",
    ),
)
def test_evalplus_fallback_or_unknown_protocol_is_rejected(tmp_path: Path, bad_protocol: str) -> None:
    rows = _make_pair_rows(
        "humaneval+", 164, cap=16000,
        base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400,
        protocol=bad_protocol,
    )
    gate = _gate_from_rows(tmp_path, rows, required=("humaneval+",))
    bench = gate["benchmarks"]["humaneval+"]
    assert bench["checks"]["protocol"] is False
    assert "protocol" in bench["failed_checks"]
    assert gate["verdict"] == "REJECT"


def test_official_evalplus_protocol_is_accepted_for_valid_controls(tmp_path: Path) -> None:
    rows = (
        _make_pair_rows("humaneval+", 164, cap=16000, base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400)
        + _make_pair_rows("mbpp+", 378, cap=16000, base_pass_n=320, cand_pass_n=325, base_tok=1000, cand_tok=400)
    )
    jsonl = _write_jsonl(tmp_path / "evalplus.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=100)
    gate = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+", "mbpp+")), raw_rows=raw_rows)
    assert gate["verdict"] == "PROMOTE"
    assert gate["benchmarks"]["humaneval+"]["checks"]["protocol"] is True
    assert gate["benchmarks"]["mbpp+"]["checks"]["protocol"] is True



def test_foreign_evidence_rows_rejected_by_api_and_cli(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "humaneval+", 164, cap=16000,
        base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400,
    )
    foreign = [dict(rows[0], arm="foreign", benchmark="gsm8k", task_id=f"foreign/{i}") for i in range(3)]
    all_rows = rows + foreign
    jsonl = _write_jsonl(tmp_path / "foreign.jsonl", all_rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)
    with pytest.raises(GateValidationError, match="Evidência externa"):
        evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=raw_rows)

    rc = cli.main([
        "--baseline", "base", "--candidate", "cand", "--n-boot", "20",
        "--required-benchmarks", "humaneval+", str(jsonl),
    ])
    assert rc == 2


def test_same_size_report_or_row_tampering_is_rejected(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "humaneval+", 164, cap=16000,
        base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400,
    )
    jsonl = _write_jsonl(tmp_path / "rows.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)

    tampered_report = json.loads(json.dumps(report))
    tampered_report["overall"]["candidate_summary"]["completion_tokens_mean"] += 1.0
    with pytest.raises(GateValidationError, match="não é reproduzível"):
        evaluate_gate(tampered_report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=raw_rows)

    tampered_rows = [dict(r) for r in raw_rows]
    tampered_rows[10]["completion_tokens"] += 1
    with pytest.raises(GateValidationError, match="Evidence SHA-256"):
        evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=tampered_rows)


def test_missing_raw_rows_fail_closed_even_with_complete_report(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "humaneval+", 164, cap=16000,
        base_pass_n=140, cand_pass_n=145, base_tok=1000, cand_tok=400,
    )
    jsonl = _write_jsonl(tmp_path / "rows.jsonl", rows)
    report, _ = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)
    gate = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=[])
    assert gate["verdict"] == "REJECT"
    assert gate["evidence"]["status"] == "missing_raw_rows"
    assert "missing_raw_evidence" in gate["evidence"]["failed_checks"]


@pytest.mark.parametrize("marker", ["synthetic", "pilot_only", "dry_run", "demo"])
@pytest.mark.parametrize("marked_arm", ["base", "cand"])
def test_synthetic_pilot_dry_run_or_demo_evidence_rejects_in_either_arm(
    tmp_path: Path, marker: str, marked_arm: str
) -> None:
    rows = _make_pair_rows(
        "humaneval+", 2, cap=16000,
        base_pass_n=2, cand_pass_n=2, base_tok=1000, cand_tok=400,
    )
    marker_value: Any = True if marker != "demo" else "fathom-demo"
    for row in rows:
        if row["arm"] == marked_arm:
            row[marker] = marker_value
            break
    jsonl = _write_jsonl(tmp_path / "marked.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)
    gate = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=raw_rows)
    assert gate["verdict"] == "REJECT"
    assert gate["evidence"]["status"] == "blocked_markers"
    assert gate["evidence"]["flag_counts"][marker] == 1


def test_complementary_partial_seeds_do_not_promote(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "custom_v4_full", 504, cap=81920,
        base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400,
    )
    canonical = sorted(custom_v4_canonical_task_ids("custom_v4_full"))
    first_half = set(canonical[: len(canonical) // 2])
    for row in rows:
        row["seed"] = 1 if row["task_id"] in first_half else 2
    gate = _gate_from_rows(tmp_path, rows, required=("custom_v4_full",))
    bench = gate["benchmarks"]["custom_v4_full"]
    assert bench["n_pairs"] == 504
    assert bench["n_unique_tasks"] == 504
    assert bench["checks"]["coverage"] is True
    assert bench["checks"]["seed_coverage"] is False
    assert gate["verdict"] != "PROMOTE"


def test_custom_v4_full_fake_task_ids_do_not_count_as_canonical_coverage(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "custom_v4_full", 504, cap=81920,
        base_pass_n=440, cand_pass_n=448, base_tok=1000, cand_tok=400,
    )
    for pair_idx in range(504):
        fake = f"custom_v4_full/fake/{pair_idx}"
        rows[2 * pair_idx]["task_id"] = fake
        rows[2 * pair_idx + 1]["task_id"] = fake
    gate = _gate_from_rows(tmp_path, rows, required=("custom_v4_full",))
    bench = gate["benchmarks"]["custom_v4_full"]
    assert bench["n_unique_tasks"] == 504
    assert bench["checks"]["coverage"] is True
    assert bench["checks"]["canonical_task_identity"] is False
    assert gate["verdict"] != "PROMOTE"



def test_hyphenated_dry_run_marker_is_not_hidden_by_null_underscore_field(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "humaneval+", 2, cap=16000,
        base_pass_n=2, cand_pass_n=2, base_tok=1000, cand_tok=400,
    )
    rows[0]["dry_run"] = None
    rows[0]["dry-run"] = True
    jsonl = _write_jsonl(tmp_path / "dry-run.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)
    gate = evaluate_gate(report, policy=GatePolicy(required_benchmarks=("humaneval+",)), raw_rows=raw_rows)
    assert gate["verdict"] == "REJECT"
    assert gate["evidence"]["flag_counts"]["dry_run"] == 1


def test_gate_uses_minimum_cap_across_both_arms(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "custom_v4_full", 4, cap=81920, base_pass_n=4, cand_pass_n=4,
        base_tok=1000, cand_tok=400,
    )
    for row in rows:
        if row["arm"] == "base":
            row["max_new_tokens"] = 2048
            row.pop("max_tokens")
    jsonl = _write_jsonl(tmp_path / "caps.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)

    gate = evaluate_gate(
        report,
        policy=GatePolicy(required_benchmarks=("custom_v4_full",)),
        raw_rows=raw_rows,
    )
    bench = gate["benchmarks"]["custom_v4_full"]
    assert bench["baseline_observed_cap"] == 2048
    assert bench["candidate_observed_cap"] == 81920
    assert bench["effective_cap"] == 2048
    assert bench["checks"]["cap"] is False
    assert gate["verdict"] != "PROMOTE"


def test_unregistered_benchmark_is_never_promoted(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "foreign_bench", 8, cap=16000, base_pass_n=8, cand_pass_n=8,
        base_tok=1000, cand_tok=200,
    )
    jsonl = _write_jsonl(tmp_path / "foreign.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)

    gate = evaluate_gate(
        report,
        policy=GatePolicy(required_benchmarks=("foreign_bench",)),
        raw_rows=raw_rows,
    )
    bench = gate["benchmarks"]["foreign_bench"]
    assert bench["checks"]["registered_benchmark"] is False
    assert bench["is_pilot"] is True
    assert gate["verdict"] == "PILOT_ONLY"
    assert gate["promoted"] is False


def test_lcb_quick_is_pilot_even_with_complete_official_coverage(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "lcb_v6_quick", 200, cap=16000, base_pass_n=180, cand_pass_n=185,
        base_tok=1000, cand_tok=300, protocol="lcb_official_all_tests_v2",
    )
    jsonl = _write_jsonl(tmp_path / "lcb_quick.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=20)

    gate = evaluate_gate(
        report,
        policy=GatePolicy(required_benchmarks=("lcb_v6_quick",)),
        raw_rows=raw_rows,
    )
    bench = gate["benchmarks"]["lcb_v6_quick"]
    assert bench["checks"]["coverage"] is True
    assert bench["checks"]["protocol"] is True
    assert bench["is_pilot"] is True
    assert gate["verdict"] == "PILOT_ONLY"


def test_lcb_full_promotes_only_with_complete_coverage_and_official_protocol(tmp_path: Path) -> None:
    rows = _make_pair_rows(
        "lcb_v6_full", 1055, cap=16000, base_pass_n=950, cand_pass_n=960,
        base_tok=1000, cand_tok=400, protocol="lcb_official_all_tests_v2",
    )
    jsonl = _write_jsonl(tmp_path / "lcb_full.jsonl", rows)
    report, raw_rows = load_report_and_rows(jsonl_paths=[jsonl], baseline="base", candidate="cand", n_boot=10)
    policy = GatePolicy(required_benchmarks=("lcb_v6_full",))

    official = evaluate_gate(report, policy=policy, raw_rows=raw_rows)
    assert official["benchmarks"]["lcb_v6_full"]["checks"]["coverage"] is True
    assert official["benchmarks"]["lcb_v6_full"]["checks"]["protocol"] is True
    assert official["verdict"] == "PROMOTE"

    unofficial_report = json.loads(json.dumps(report))
    unofficial_report["by_benchmark"]["lcb_v6_full"]["protocol"] = "lcb_public_tests_fallback_v1"
    # Evidence rows still carry the original protocol, so recompute the exact report binding
    # shape by changing the raw rows consistently as a paired input would.
    unofficial_rows = [dict(r, eval_protocol="lcb_public_tests_fallback_v1") for r in raw_rows]
    unofficial_report = build_report_from_files(
        [_write_jsonl(tmp_path / "lcb_full_unofficial.jsonl", unofficial_rows)],
        baseline="base", candidate="cand", n_boot=10,
    )
    unofficial = evaluate_gate(unofficial_report, policy=policy, raw_rows=unofficial_rows)
    bench = unofficial["benchmarks"]["lcb_v6_full"]
    assert bench["checks"]["protocol"] is False
    assert bench["is_pilot"] is True
    assert unofficial["verdict"] == "PILOT_ONLY"


def _lcb_full_summary(protocol: str) -> dict[str, Any]:
    return {
        "baseline_summary": {
            "n": 1055,
            "passed_count": 950,
            "pass_at_1": 950 / 1055,
            "completion_tokens_total": 1_055_000,
            "truncated_rate": 0.0,
        },
        "candidate_summary": {
            "n": 1055,
            "passed_count": 960,
            "pass_at_1": 960 / 1055,
            "completion_tokens_total": 422_000,
            "truncated_rate": 0.0,
            "empty_rate": 0.0,
        },
        "paired": {
            "n_pairs": 1055,
            "n_unique_tasks": 1055,
            "pass_at_1_delta": {"estimate": 10 / 1055, "ci": [0.0, 0.02]},
            "mcnemar": {"p_value_exact": 1.0},
            "completion_tokens_ratio": {"ci": [0.35, 0.45]},
        },
        "seed_coverage": {
            "n_unique_tasks_by_seed": {"42": 1055},
            "consistent_task_set_across_seeds": True,
        },
        "protocol": protocol,
    }


def test_evaluate_benchmark_lcb_full_accepts_canonical_numeric_protocol_v2_or_newer() -> None:
    for protocol in (
        "protocol_id=lcb_official_all_tests_v2",
        "protocol_id=lcb_official_all_tests_v3|harness=dory2_eval",
    ):
        result = _evaluate_benchmark(
            "lcb_v6_full",
            _lcb_full_summary(protocol),
            GatePolicy(),
            baseline_cap=16000,
            candidate_cap=16000,
            cap_override=None,
            bench_rows=(),
            candidate="cand",
        )
        assert result["n_pairs"] == 1055
        assert result["effective_cap"] == 16000
        assert result["checks"]["coverage"] is True
        assert result["checks"]["cap"] is True
        assert result["checks"]["protocol"] is True
        assert result["is_pilot"] is False
        assert result["passed"] is True


@pytest.mark.parametrize(
    "protocol",
    [
        "protocol_id=lcb_official_all_tests",
        "protocol_id=lcb_official_all_tests_v1",
        "protocol_id=lcb_official_all_tests_vX",
        "protocol_id=lcb_official_all_tests_v02",
        "protocol_id=lcb_official_all_tests_v2_extra",
        "protocol_id=lcb_public_tests_fallback_v1",
    ],
)
def test_evaluate_benchmark_lcb_full_rejects_noncanonical_protocol_versions(protocol: str) -> None:
    result = _evaluate_benchmark(
        "lcb_v6_full",
        _lcb_full_summary(protocol),
        GatePolicy(),
        baseline_cap=16000,
        candidate_cap=16000,
        cap_override=None,
        bench_rows=(),
        candidate="cand",
    )
    assert result["n_pairs"] == 1055
    assert result["effective_cap"] == 16000
    assert result["checks"]["coverage"] is True
    assert result["checks"]["cap"] is True
    assert result["checks"]["protocol"] is False
    assert result["is_pilot"] is True
    assert result["passed"] is False
