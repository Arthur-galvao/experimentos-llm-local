"""CPU pytest suite for lib/dory2_report.py and scripts/dory2_report.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_report import (
    DuplicateKeyError,
    MissingArmError,
    MissingPairError,
    ProtocolMismatchError,
    ReportValidationError,
    build_report,
    build_report_from_files,
    compute_evidence_digest,
    compute_pareto,
    dumps_report_json,
    mcnemar_test,
    paired_bootstrap_ci,
    parse_record,
    seed_coverage_summary,
    summarize_arm,
    summarize_evidence_flags,
)


def _row(
    task_id: str = "t1",
    benchmark: str = "humaneval",
    arm: str = "k1",
    seed: int = 0,
    passed: bool = True,
    prompt_tokens: int = 100,
    completion_tokens: int = 200,
    reasoning_tokens: int | None = 120,
    elapsed_s: float = 1.5,
    truncated: bool = False,
    empty: bool = False,
    model: str = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
    loops: int | None = 1,
    kv_mode: str = "last_loop",
    **extra: Any,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "task_id": task_id,
        "benchmark": benchmark,
        "arm": arm,
        "seed": seed,
        "passed": passed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "elapsed_s": elapsed_s,
        "truncated": truncated,
        "empty": empty,
        "model": model,
        "loops": loops,
        "kv_mode": kv_mode,
    }
    d.update(extra)
    return d


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_mcnemar_exact_values_and_large_n() -> None:
    # No discordant pairs -> p = 1.0
    res0 = mcnemar_test([True, False, True], [True, False, True])
    assert res0["discordant"] == 0
    assert res0["p_value_exact"] == 1.0
    assert res0["chi2_cc"] == 0.0

    # b=0, c=6 -> 2 * (1 / 64) = 0.03125
    res6 = mcnemar_test([False] * 6, [True] * 6)
    assert res6["baseline_only"] == 0
    assert res6["candidate_only"] == 6
    assert res6["net_gain"] == 6
    assert res6["p_value_exact"] == pytest.approx(0.03125)

    # b=1, c=5 -> 2 * (1 + 6) / 64 = 0.21875
    res15 = mcnemar_test([True] + [False] * 5, [False] + [True] * 5)
    assert res15["p_value_exact"] == pytest.approx(0.21875)

    # Overflow safety for large discordant count (> 1000)
    res_big = mcnemar_test([False] * 1200 + [True] * 100, [True] * 1200 + [False] * 100)
    assert 0.0 <= res_big["p_value_exact"] < 1e-100


def test_paired_bootstrap_determinism_and_edge_cases() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    b = [2.0, 4.0, 5.0, 7.0]
    stat = lambda xs, ys: sum(y - x for x, y in zip(xs, ys)) / len(xs)

    r1 = paired_bootstrap_ci(a, b, stat_fn=stat, n_boot=500, ci_level=0.95, seed=42)
    r2 = paired_bootstrap_ci(a, b, stat_fn=stat, n_boot=500, ci_level=0.95, seed=42)
    assert r1 == r2
    assert r1["estimate"] == pytest.approx(2.0)
    assert r1["ci"][0] <= r1["estimate"] <= r1["ci"][1]

    # Constant delta -> collapsed CI
    rc = paired_bootstrap_ci([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], stat_fn=stat, n_boot=200, seed=0)
    assert rc["ci"] == [1.0, 1.0]
    assert rc["se"] == 0.0

    # n_boot == 0
    r0 = paired_bootstrap_ci(a, b, stat_fn=stat, n_boot=0, seed=0)
    assert r0["estimate"] == pytest.approx(2.0)
    assert r0["ci"] is None

    # Empty sequence
    re = paired_bootstrap_ci([], [], stat_fn=stat, n_boot=100, seed=0)
    assert re["estimate"] is None
    assert re["ci"] is None


def test_strict_pairing_multibenchmark_and_metrics() -> None:
    rows = [
        # humaneval seed 0 & 1
        _row("he1", "humaneval", "k1", 0, passed=False, completion_tokens=300, reasoning_tokens=200, elapsed_s=3.0, truncated=True),
        _row("he1", "humaneval", "k2", 0, passed=True, completion_tokens=180, reasoning_tokens=100, elapsed_s=2.0, loops=2),
        _row("he2", "humaneval", "k1", 0, passed=True, completion_tokens=200, reasoning_tokens=100, elapsed_s=2.0),
        _row("he2", "humaneval", "k2", 0, passed=True, completion_tokens=120, reasoning_tokens=60, elapsed_s=1.5, loops=2),
        _row("he1", "humaneval", "k1", 1, passed=True, completion_tokens=250, reasoning_tokens=150, elapsed_s=2.5),
        _row("he1", "humaneval", "k2", 1, passed=True, completion_tokens=150, reasoning_tokens=80, elapsed_s=1.5, loops=2),
        # gsm8k seed 0
        _row("g1", "gsm8k", "k1", 0, passed=False, completion_tokens=0, reasoning_tokens=0, elapsed_s=0.5, empty=True),
        _row("g1", "gsm8k", "k2", 0, passed=True, completion_tokens=100, reasoning_tokens=50, elapsed_s=1.0, loops=2),
    ]
    records = [parse_record(r) for r in rows]
    report = build_report(records, baseline="k1", candidate="k2", n_boot=300, boot_seed=7)

    assert report["benchmarks"] == ["gsm8k", "humaneval"]
    ov = report["overall"]
    assert ov["paired"]["n_pairs"] == 4
    assert ov["baseline_summary"]["pass_at_1"] == pytest.approx(0.5)
    assert ov["candidate_summary"]["pass_at_1"] == pytest.approx(1.0)
    assert ov["baseline_summary"]["truncated_rate"] == pytest.approx(0.25)
    assert ov["baseline_summary"]["empty_rate"] == pytest.approx(0.25)
    assert ov["candidate_summary"]["truncated_rate"] == pytest.approx(0.0)
    assert ov["candidate_summary"]["empty_rate"] == pytest.approx(0.0)

    # Tokens & seconds per pass
    # baseline: total comp = 750, passed = 2 -> 375.0; elapsed = 8.0, passed = 2 -> 4.0
    assert ov["baseline_summary"]["completion_tokens_per_pass"] == pytest.approx(375.0)
    assert ov["baseline_summary"]["seconds_per_pass"] == pytest.approx(4.0)
    # candidate: total comp = 550, passed = 4 -> 137.5; elapsed = 6.0, passed = 4 -> 1.5
    assert ov["candidate_summary"]["completion_tokens_per_pass"] == pytest.approx(137.5)
    assert ov["candidate_summary"]["seconds_per_pass"] == pytest.approx(1.5)

    # Pareto: candidate strictly dominates baseline on pass, tokens, and elapsed_s overall
    assert ov["pareto"]["frontiers"]["pass_vs_completion_tokens"]["candidate_vs_baseline"] == "candidate_dominates"
    assert ov["pareto"]["frontiers"]["pass_vs_elapsed_s"]["candidate_vs_baseline"] == "candidate_dominates"
    assert ov["pareto"]["frontiers"]["pass_vs_tokens_and_elapsed_s"]["frontier_arms"] == ["k2"]

    # Per-benchmark breakdown exists and matches
    he = report["by_benchmark"]["humaneval"]
    assert he["paired"]["n_pairs"] == 3
    assert he["seeds"] == [0, 1]
    gsm = report["by_benchmark"]["gsm8k"]
    assert gsm["paired"]["n_pairs"] == 1
    assert gsm["baseline_summary"]["completion_tokens_per_pass"] is None
    assert gsm["baseline_summary"]["seconds_per_pass"] is None

    # Strict JSON export (no NaN / Infinity)
    serialized = dumps_report_json(report)
    parsed = json.loads(serialized)
    assert parsed["schema_version"] == "dory2.report.v1"


def test_zero_and_unknown_handling() -> None:
    warnings: list[str] = []
    rows = [
        _row("t1", benchmark="", arm="b", seed=0, passed=False, prompt_tokens=0, completion_tokens=0, reasoning_tokens=None, elapsed_s=0.0, empty=True, model="", loops=None, kv_mode=""),
        _row("t1", benchmark="", arm="c", seed=0, passed=False, prompt_tokens=0, completion_tokens=0, reasoning_tokens=None, elapsed_s=0.0, empty=True, model="", loops=None, kv_mode=""),
        _row("t2", benchmark="", arm="b", seed=0, passed=False, prompt_tokens=10, completion_tokens=0, reasoning_tokens=None, elapsed_s=0.0, empty=True, model="", loops=None, kv_mode=""),
        _row("t2", benchmark="", arm="c", seed=0, passed=False, prompt_tokens=10, completion_tokens=0, reasoning_tokens=5, elapsed_s=0.0, empty=False, model="", loops=None, kv_mode=""),
    ]
    records = [parse_record(r, warnings=warnings) for r in rows]
    report = build_report(records, baseline="b", candidate="c", n_boot=100, warnings=warnings)

    assert report["benchmarks"] == ["unknown"]
    assert any("normalized to 'unknown'" in w for w in report["warnings"])

    ov = report["overall"]
    bs = ov["baseline_summary"]
    cs = ov["candidate_summary"]
    assert bs["pass_at_1"] == 0.0
    assert bs["completion_tokens_per_pass"] is None
    assert bs["seconds_per_pass"] is None
    assert bs["passes_per_1k_completion_tokens"] is None
    assert bs["passes_per_second"] is None
    assert bs["reasoning_tokens_known_count"] == 0
    assert bs["reasoning_tokens_unknown_count"] == 2
    assert bs["reasoning_tokens_mean"] is None
    assert "unknown" in bs["models"]
    assert "unknown" in bs["kv_modes"]
    assert "unknown" in bs["loops_observed"]

    assert cs["reasoning_tokens_known_count"] == 1
    assert cs["reasoning_tokens_unknown_count"] == 1
    assert cs["reasoning_tokens_mean"] == pytest.approx(5.0)

    paired = ov["paired"]
    assert paired["completion_tokens_ratio"]["estimate"] is None
    assert paired["elapsed_s_ratio"]["estimate"] is None
    assert paired["completion_tokens_per_pass_delta"]["estimate"] is None
    assert paired["seconds_per_pass_delta"]["estimate"] is None
    assert paired["reasoning_tokens_delta"]["known_pairs"] == 0
    assert paired["reasoning_tokens_delta"]["unknown_pairs"] == 2
    assert paired["reasoning_tokens_delta"]["estimate"] is None

    # Must serialize strictly without NaN/Inf
    json.loads(dumps_report_json(report))


def test_reject_duplicates_within_and_across_files(tmp_path: Path) -> None:
    f1 = _write_jsonl(tmp_path / "f1.jsonl", [_row("t1", arm="b"), _row("t1", arm="c")])
    f2 = _write_jsonl(tmp_path / "f2.jsonl", [_row("t1", arm="b")])
    with pytest.raises(DuplicateKeyError):
        build_report_from_files([f1, f2], baseline="b", candidate="c")

    f_dup = _write_jsonl(tmp_path / "dup.jsonl", [_row("t1", arm="b"), _row("t1", arm="b"), _row("t1", arm="c")])
    with pytest.raises(DuplicateKeyError):
        build_report_from_files([f_dup], baseline="b", candidate="c")


def test_reject_missing_pairs_and_missing_arms() -> None:
    # Missing pair in candidate
    recs = [parse_record(_row("t1", arm="b")), parse_record(_row("t2", arm="b")), parse_record(_row("t1", arm="c"))]
    with pytest.raises(MissingPairError):
        build_report(recs, baseline="b", candidate="c")

    # Missing seed pair
    recs_seed = [
        parse_record(_row("t1", arm="b", seed=0)),
        parse_record(_row("t1", arm="c", seed=1)),
    ]
    with pytest.raises(MissingPairError):
        build_report(recs_seed, baseline="b", candidate="c")

    # Missing arm
    with pytest.raises(MissingArmError):
        build_report([parse_record(_row("t1", arm="b"))], baseline="b", candidate="nonexistent")


def test_reject_mixed_protocols() -> None:
    # Mismatch between baseline and candidate on same pair
    recs_pair = [
        parse_record(_row("t1", arm="b", protocol="evalplus_v1")),
        parse_record(_row("t1", arm="c", protocol="evalplus_v2")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_pair, baseline="b", candidate="c")

    # Known vs unknown protocol within same benchmark
    recs_known_unknown = [
        parse_record(_row("t1", arm="b", protocol="v1")),
        parse_record(_row("t1", arm="c", protocol="v1")),
        parse_record(_row("t2", arm="b")),
        parse_record(_row("t2", arm="c")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_known_unknown, baseline="b", candidate="c")

    # Different protocols across different benchmarks: warned by default, rejected with strict_single_protocol=True
    recs_cross = [
        parse_record(_row("h1", benchmark="humaneval", arm="b", protocol="evalplus")),
        parse_record(_row("h1", benchmark="humaneval", arm="c", protocol="evalplus")),
        parse_record(_row("g1", benchmark="gsm8k", arm="b", protocol="math_verify")),
        parse_record(_row("g1", benchmark="gsm8k", arm="c", protocol="math_verify")),
    ]
    rep = build_report(recs_cross, baseline="b", candidate="c", n_boot=50)
    assert rep["overall"]["mixed_protocols_across_benchmarks"] is True
    assert rep["protocol_by_benchmark"] == {
        "gsm8k": "protocol=math_verify",
        "humaneval": "protocol=evalplus",
    }

    with pytest.raises(ProtocolMismatchError):
        build_report(recs_cross, baseline="b", candidate="c", n_boot=50, strict_single_protocol=True)


def test_multi_arm_pareto_and_extra_arm_exclusion() -> None:
    rows = [
        # k1: low pass, low tokens (frontier)
        _row("t1", arm="k1", passed=False, completion_tokens=100, elapsed_s=1.0, loops=1),
        _row("t2", arm="k1", passed=True, completion_tokens=100, elapsed_s=1.0, loops=1),
        # k2: high pass, medium tokens (frontier)
        _row("t1", arm="k2", passed=True, completion_tokens=200, elapsed_s=1.5, loops=2),
        _row("t2", arm="k2", passed=True, completion_tokens=200, elapsed_s=1.5, loops=2),
        # k3: same pass as k2, higher tokens & elapsed (dominated by k2)
        _row("t1", arm="k3", passed=True, completion_tokens=300, elapsed_s=2.5, loops=3),
        _row("t2", arm="k3", passed=True, completion_tokens=300, elapsed_s=2.5, loops=3),
        # k4_incomplete: missing t2 -> excluded from Pareto
        _row("t1", arm="k4_incomplete", passed=True, completion_tokens=50, elapsed_s=0.5, loops=4),
    ]
    records = [parse_record(r) for r in rows]
    report = build_report(records, baseline="k1", candidate="k2", n_boot=100)

    assert report["eligible_pareto_arms"] == ["k1", "k2", "k3"]
    assert report["excluded_arms"] == {"k4_incomplete": "key_set_mismatch_with_baseline_candidate"}

    pf = report["overall"]["pareto"]["frontiers"]["pass_vs_completion_tokens"]
    assert pf["frontier_arms"] == ["k1", "k2"]
    assert pf["dominated_by"] == {"k3": ["k2"]}
    assert pf["candidate_vs_baseline"] == "tradeoff"


def test_pareto_equal_and_baseline_dominates() -> None:
    summaries = {
        "a": {"pass_at_1": 0.8, "completion_tokens_mean": 100.0, "elapsed_s_mean": 1.0},
        "b": {"pass_at_1": 0.8, "completion_tokens_mean": 100.0, "elapsed_s_mean": 1.0},
        "c": {"pass_at_1": 0.6, "completion_tokens_mean": 150.0, "elapsed_s_mean": 2.0},
    }
    p_eq = compute_pareto(summaries, baseline="a", candidate="b")
    assert p_eq["frontiers"]["pass_vs_completion_tokens"]["candidate_vs_baseline"] == "equal"

    p_dom = compute_pareto(summaries, baseline="a", candidate="c")
    assert p_dom["frontiers"]["pass_vs_completion_tokens"]["candidate_vs_baseline"] == "baseline_dominates"


def test_summarize_arm_empty_and_invalid_record() -> None:
    empty_sum = summarize_arm([])
    assert empty_sum["n"] == 0
    assert empty_sum["pass_at_1"] is None

    with pytest.raises(ReportValidationError):
        parse_record(_row(passed="yes"))  # type: ignore[arg-type]

    with pytest.raises(ReportValidationError):
        parse_record(_row(completion_tokens=-1))

    with pytest.raises(ReportValidationError):
        parse_record(_row(elapsed_s=float("nan")))


def test_cli_end_to_end(tmp_path: Path) -> None:
    f_base = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            _row("t1", "humaneval", "armB", 0, passed=False, completion_tokens=200, elapsed_s=2.0),
            _row("t2", "humaneval", "armB", 0, passed=True, completion_tokens=150, elapsed_s=1.5),
        ],
    )
    f_cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [
            _row("t1", "humaneval", "armC", 0, passed=True, completion_tokens=180, elapsed_s=1.8, loops=2),
            _row("t2", "humaneval", "armC", 0, passed=True, completion_tokens=120, elapsed_s=1.2, loops=2),
        ],
    )
    out_json = tmp_path / "out" / "report.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_report",
            "--baseline",
            "armB",
            "--candidate",
            "armC",
            "--n-boot",
            "200",
            "--summary",
            "-o",
            str(out_json),
            str(f_base),
            str(f_cand),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    assert "Dory2.0 Paired Report" in proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["baseline"] == "armB"
    assert data["candidate"] == "armC"
    assert data["overall"]["paired"]["n_pairs"] == 2
    assert data["overall"]["candidate_summary"]["pass_at_1"] == pytest.approx(1.0)

    # Error exit code 2 on missing pair
    f_bad = _write_jsonl(tmp_path / "bad.jsonl", [_row("t1", "humaneval", "armC", 0)])
    proc_err = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_report",
            "--baseline",
            "armB",
            "--candidate",
            "armC",
            str(f_base),
            str(f_bad),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_err.returncode == 2
    assert "ERROR:" in proc_err.stderr


def test_protocol_id_and_eval_protocol_capture() -> None:
    recs_ok = [
        parse_record(_row("t1", arm="b", protocol_id="p1", eval_protocol="ep1")),
        parse_record(_row("t1", arm="c", protocol_id="p1", eval_protocol="ep1")),
    ]
    rep = build_report(recs_ok, baseline="b", candidate="c", n_boot=20)
    proto = rep["protocol_by_benchmark"]["humaneval"]
    assert "protocol_id=p1" in proto
    assert "eval_protocol=ep1" in proto

    recs_bad = [
        parse_record(_row("t1", arm="b", protocol_id="p1", eval_protocol="ep1")),
        parse_record(_row("t1", arm="c", protocol_id="p2", eval_protocol="ep1")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_bad, baseline="b", candidate="c", n_boot=20)


def test_task_sha256_pair_verification() -> None:
    recs_ok = [
        parse_record(_row("t1", arm="b", task_sha256="abc123")),
        parse_record(_row("t1", arm="c", task_sha256="abc123")),
    ]
    rep = build_report(recs_ok, baseline="b", candidate="c", n_boot=20)
    assert rep["overall"]["paired"]["n_pairs"] == 1

    # Different hashes on same pair -> reject
    recs_diff = [
        parse_record(_row("t1", arm="b", task_sha256="abc123")),
        parse_record(_row("t1", arm="c", task_sha256="def456")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_diff, baseline="b", candidate="c", n_boot=20)

    # Present on one side, missing on other -> reject
    recs_one = [
        parse_record(_row("t1", arm="b", task_sha256="abc123")),
        parse_record(_row("t1", arm="c")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_one, baseline="b", candidate="c", n_boot=20)


def test_arm_config_consistency_per_benchmark() -> None:
    # Differing thinking within same arm & benchmark -> reject
    recs_think = [
        parse_record(_row("t1", arm="b", thinking=True)),
        parse_record(_row("t2", arm="b", thinking=False)),
        parse_record(_row("t1", arm="c", thinking=True)),
        parse_record(_row("t2", arm="c", thinking=True)),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_think, baseline="b", candidate="c", n_boot=20)

    # Differing loops within same arm & benchmark -> reject
    recs_loops = [
        parse_record(_row("t1", arm="b", loops=1)),
        parse_record(_row("t2", arm="b", loops=2)),
        parse_record(_row("t1", arm="c", loops=2)),
        parse_record(_row("t2", arm="c", loops=2)),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_loops, baseline="b", candidate="c", n_boot=20)

    # Differing kv_mode within same arm & benchmark -> reject
    recs_kv = [
        parse_record(_row("t1", arm="b", kv_mode="last_loop")),
        parse_record(_row("t2", arm="b", kv_mode="full")),
        parse_record(_row("t1", arm="c", kv_mode="last_loop")),
        parse_record(_row("t2", arm="c", kv_mode="last_loop")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_kv, baseline="b", candidate="c", n_boot=20)

    # Differing model within same arm & benchmark -> reject
    recs_model = [
        parse_record(_row("t1", arm="b", model="m1")),
        parse_record(_row("t2", arm="b", model="m2")),
        parse_record(_row("t1", arm="c", model="m1")),
        parse_record(_row("t2", arm="c", model="m1")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_model, baseline="b", candidate="c", n_boot=20)

    # Consistent per (arm, benchmark), different between baseline and candidate -> OK
    recs_ok = [
        parse_record(_row("t1", arm="b", loops=1, kv_mode="last_loop", thinking=False)),
        parse_record(_row("t2", arm="b", loops=1, kv_mode="last_loop", thinking=False)),
        parse_record(_row("t1", arm="c", loops=2, kv_mode="full", thinking=True)),
        parse_record(_row("t2", arm="c", loops=2, kv_mode="full", thinking=True)),
    ]
    rep = build_report(recs_ok, baseline="b", candidate="c", n_boot=20)
    assert rep["overall"]["paired"]["n_pairs"] == 2


def test_shard_coverage_both_arms() -> None:
    # Complete coverage 0..1 on both arms -> OK
    recs_ok = [
        parse_record(_row("t1", arm="b", shard_index=0, num_shards=2)),
        parse_record(_row("t2", arm="b", shard_index=1, num_shards=2)),
        parse_record(_row("t1", arm="c", shard_index=0, num_shards=2)),
        parse_record(_row("t2", arm="c", shard_index=1, num_shards=2)),
    ]
    rep = build_report(recs_ok, baseline="b", candidate="c", n_boot=20)
    assert rep["overall"]["paired"]["n_pairs"] == 2

    # Missing shard 2 in candidate -> reject
    recs_miss_cand = [
        parse_record(_row("t1", arm="b", shard_index=0, num_shards=2)),
        parse_record(_row("t2", arm="b", shard_index=1, num_shards=2)),
        parse_record(_row("t1", arm="c", shard_index=0, num_shards=3)),
        parse_record(_row("t2", arm="c", shard_index=1, num_shards=3)),
    ]
    with pytest.raises(MissingPairError):
        build_report(recs_miss_cand, baseline="b", candidate="c", n_boot=20)

    # Missing shard 1 in baseline -> reject
    recs_miss_base = [
        parse_record(_row("t1", arm="b", shard_index=0, num_shards=2)),
        parse_record(_row("t2", arm="b", shard_index=0, num_shards=2)),
        parse_record(_row("t1", arm="c", shard_index=0, num_shards=2)),
        parse_record(_row("t2", arm="c", shard_index=1, num_shards=2)),
    ]
    with pytest.raises(MissingPairError):
        build_report(recs_miss_base, baseline="b", candidate="c", n_boot=20)

    # Mixed sharded and unsharded in same arm -> reject
    recs_mixed = [
        parse_record(_row("t1", arm="b", shard_index=0, num_shards=1)),
        parse_record(_row("t2", arm="b")),
        parse_record(_row("t1", arm="c", shard_index=0, num_shards=1)),
        parse_record(_row("t2", arm="c", shard_index=0, num_shards=1)),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(recs_mixed, baseline="b", candidate="c", n_boot=20)

    # Invalid shard_index >= num_shards or half-specified -> reject
    with pytest.raises(ReportValidationError):
        parse_record(_row("t1", arm="b", shard_index=2, num_shards=2))
    with pytest.raises(ReportValidationError):
        parse_record(_row("t1", arm="b", shard_index=0))



@pytest.mark.parametrize(
    ("field", "base_value", "cand_value"),
    [
        ("host", "pc-a", "pc-b"),
        ("host", "pc-a", None),
        ("gguf_sha256", "a" * 64, "b" * 64),
        ("gguf_sha256", "a" * 64, None),
        ("ctx_size", 8192, 4096),
        ("ctx_size", 8192, None),
        ("gpu_layers", 32, 24),
        ("gpu_layers", 32, None),
    ],
)
def test_pairwise_runtime_controls_match_and_presence(field: str, base_value: Any, cand_value: Any) -> None:
    rows = [
        parse_record(_row("t1", arm="b", **{field: base_value})),
        parse_record(_row("t1", arm="c", **{field: cand_value})),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(rows, baseline="b", candidate="c", n_boot=20)


def test_pairwise_shard_index_must_match_between_arms() -> None:
    rows = [
        parse_record(_row("t1", arm="b", shard_index=0, num_shards=1)),
        parse_record(_row("t1", arm="c", shard_index=1, num_shards=2)),
    ]
    with pytest.raises(MissingPairError):
        build_report(rows, baseline="b", candidate="c", n_boot=20)


def test_cache_types_constant_within_arm_and_host_but_may_differ_by_host() -> None:
    inconsistent = [
        parse_record(_row("t1", arm="b", host="pc-a", cache_type_k="k8", cache_type_v="v8")),
        parse_record(_row("t2", arm="b", host="pc-a", cache_type_k="k4", cache_type_v="v8")),
        parse_record(_row("t1", arm="c", host="pc-a", cache_type_k="k8", cache_type_v="v8")),
        parse_record(_row("t2", arm="c", host="pc-a", cache_type_k="k4", cache_type_v="v8")),
    ]
    with pytest.raises(ProtocolMismatchError):
        build_report(inconsistent, baseline="b", candidate="c", n_boot=20)

    across_hosts = [
        parse_record(_row("t1", arm="b", host="pc-a", cache_type_k="k8", cache_type_v="v8")),
        parse_record(_row("t2", arm="b", host="pc-b", cache_type_k="k4", cache_type_v="v4")),
        parse_record(_row("t1", arm="c", host="pc-a", cache_type_k="k8", cache_type_v="v8")),
        parse_record(_row("t2", arm="c", host="pc-b", cache_type_k="k4", cache_type_v="v4")),
    ]
    rep = build_report(across_hosts, baseline="b", candidate="c", n_boot=20)
    assert rep["overall"]["paired"]["n_pairs"] == 2


def test_evidence_flags_and_digest_include_marker_fields() -> None:
    clean = parse_record(_row("t1", arm="b", synthetic=False, pilot_only=False, dry_run=False, demo=False))
    synthetic = parse_record(_row("t1", arm="b", synthetic=True, pilot_only=False, dry_run=False, demo=False))
    flags = summarize_evidence_flags([clean, synthetic])
    assert flags["totals"]["synthetic"] == 1
    assert flags["promotion_eligible"] is False
    assert compute_evidence_digest([clean]) != compute_evidence_digest([synthetic])


def test_seed_coverage_detects_complementary_partial_seeds() -> None:
    recs = [
        parse_record(_row("t1", arm="b", seed=1)),
        parse_record(_row("t1", arm="c", seed=1)),
        parse_record(_row("t2", arm="b", seed=2)),
        parse_record(_row("t2", arm="c", seed=2)),
    ]
    summary = seed_coverage_summary([rec for rec in recs if rec.arm == "b"])
    assert summary["seeds"] == [1, 2]
    assert summary["n_pairs_by_seed"] == {"1": 1, "2": 1}
    assert summary["consistent_task_set_across_seeds"] is False
    rep = build_report(recs, baseline="b", candidate="c", n_boot=20)
    assert rep["by_benchmark"]["humaneval"]["seed_coverage"]["consistent_task_set_across_seeds"] is False


def test_parse_record_normalizes_nested_max_token_aliases() -> None:
    row = _row(max_tokens=16000, generation_config={"max_new_tokens": 16000, "nested": [{"max_tokens": 16000}]})
    rec = parse_record(row)
    assert rec.max_completion_tokens == 16000
    assert rec.generation_config[0] == 16000


def test_parse_record_rejects_contradictory_nested_caps() -> None:
    row = _row(max_tokens=16000, generation_config={"max_new_tokens": 2048})
    with pytest.raises(ReportValidationError, match="contradictory max_tokens/max_new_tokens"):
        parse_record(row)


def test_parse_record_rejects_malformed_generation_cap() -> None:
    with pytest.raises(ReportValidationError, match="integer generation cap"):
        parse_record(_row(max_new_tokens=True))
    with pytest.raises(ReportValidationError, match="integer generation cap"):
        parse_record(_row(generation_config={"max_tokens": "16000"}))
    with pytest.raises(ReportValidationError, match="integer generation cap"):
        parse_record(_row(max_new_tokens=[16000]))
