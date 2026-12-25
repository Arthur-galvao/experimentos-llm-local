"""Testes CPU para lib/dory2_fleet.py e scripts/dory2_fleet.py."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import lib.dory2_fleet as fleet_lib
from lib.dory2_fleet import (
    FleetNode,
    apportion_shards,
    build_shard_plan,
    collect_local_diagnostic,
    detect_system_ram_gb,
    diagnostic_to_inventory_rows,
    estimate_capacity_weight,
    load_inventory_csv,
    load_task_ids_jsonl,
    parse_inventory_csv,
    parse_nvidia_smi_csv,
    partition_tasks_for_shard,
    recommend_checkpoint_format,
    validate_inventory,
    write_inventory_csv,
)
from scripts import dory2_fleet as cli

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CSV = REPO_ROOT / "lab" / "dory2_inventory.example.csv"


def test_example_inventory_loads_and_validates() -> None:
    nodes, parse_errors, digest = load_inventory_csv(EXAMPLE_CSV)
    assert not parse_errors
    assert len(digest) == 64
    assert len(nodes) == 6

    report = validate_inventory(nodes, parse_errors=parse_errors)
    assert report.ok
    assert [n.host for n in report.eligible] == ["lan-pc-01", "lan-pc-02", "lan-pc-03", "lan-pc-04"]

    excluded_by_host = {e.host: e.reasons for e in report.excluded}
    assert set(excluded_by_host) == {"lan-pc-05", "lan-pc-06"}
    assert any(r.startswith("insufficient_vram_free:") for r in excluded_by_host["lan-pc-05"])
    assert "host_offline" in excluded_by_host["lan-pc-06"]


def test_validation_rejects_bad_rows_and_duplicates() -> None:
    csv_text = """
host,gpu_index,gpu_name,vram_total_gb,vram_free_gb,ram_gb,status,empirical_weight
pc-1,0,RTX 4060,8.0,7.5,32.0,online,25.0
pc-1,0,RTX 4060,8.0,7.5,32.0,online,25.0
pc-2,0,RTX 4060,8.0,9.5,32.0,online,25.0
pc-3,0,RTX 4060,8.0,7.0,32.0,unknown_state,25.0
pc-4,0,RTX 4060,8.0,7.0,12.0,online,25.0
pc-5,0,RTX 4060,8.0,7.0,32.0,busy,25.0
""".strip()
    nodes, parse_errors = parse_inventory_csv(csv_text)
    assert not parse_errors

    report = validate_inventory(nodes)
    assert not report.ok
    assert any("duplicado" in err.lower() for err in report.errors)
    assert any("excede vram_total_gb" in err for err in report.errors)
    assert any("status desconhecido" in err for err in report.errors)

    excluded_map = {e.host: e.reasons for e in report.excluded}
    assert any(r.startswith("insufficient_ram:") for r in excluded_map["pc-4"])
    assert "status:busy" in excluded_map["pc-5"]


def test_missing_required_columns_fails_parse() -> None:
    nodes, errors = parse_inventory_csv("host,gpu_name\npc-1,RTX 4060\n")
    assert nodes == []
    assert errors and "Colunas obrigatórias ausentes" in errors[0]


def test_shard_plan_is_deterministic_across_row_permutations() -> None:
    raw_lines = [line for line in EXAMPLE_CSV.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    header, body = raw_lines[0], raw_lines[1:]
    reversed_csv = "\n".join([header, *reversed(body)]) + "\n"

    nodes_a, err_a = parse_inventory_csv("\n".join(raw_lines))
    nodes_b, err_b = parse_inventory_csv(reversed_csv)

    plan_a = build_shard_plan(validate_inventory(nodes_a, parse_errors=err_a), num_shards=10, weight_mode="auto")
    plan_b = build_shard_plan(validate_inventory(nodes_b, parse_errors=err_b), num_shards=10, weight_mode="auto")

    assert plan_a["assignments"] == plan_b["assignments"]
    assert plan_a["host_summary"] == plan_b["host_summary"]
    assert [a["shard_index"] for a in plan_a["assignments"]] == list(range(10))
    assert all(a["num_shards"] == 10 for a in plan_a["assignments"])


def test_weight_modes_empirical_capacity_equal_and_mixed() -> None:
    nodes, parse_errors, _ = load_inventory_csv(EXAMPLE_CSV)
    report = validate_inventory(nodes, parse_errors=parse_errors)

    plan_emp = build_shard_plan(report, num_shards=12, weight_mode="empirical")
    counts_emp = {h["host"]: h["shard_count"] for h in plan_emp["host_summary"]}
    assert sum(counts_emp.values()) == 12
    assert counts_emp["lan-pc-01"] >= counts_emp["lan-pc-02"] >= counts_emp["lan-pc-03"]

    plan_cap = build_shard_plan(report, num_shards=12, weight_mode="capacity")
    counts_cap = {h["host"]: h["shard_count"] for h in plan_cap["host_summary"]}
    assert sum(counts_cap.values()) == 12
    assert counts_cap["lan-pc-01"] > counts_cap["lan-pc-03"]
    assert all(a["weight_source"] == "capacity" for a in plan_cap["assignments"])

    plan_eq = build_shard_plan(report, num_shards=8, weight_mode="equal")
    counts_eq = {h["host"]: h["shard_count"] for h in plan_eq["host_summary"]}
    assert counts_eq == {"lan-pc-01": 2, "lan-pc-02": 2, "lan-pc-03": 2, "lan-pc-04": 2}

    # Menos shards que hosts: aloca para os hosts de maior peso.
    plan_small = build_shard_plan(report, num_shards=2, weight_mode="empirical")
    assert [a["host"] for a in plan_small["assignments"]] == ["lan-pc-01", "lan-pc-02"]


def test_mixed_weights_warns_in_auto_and_errors_in_empirical() -> None:
    csv_text = """
host,gpu_index,gpu_name,vram_total_gb,vram_free_gb,ram_gb,status,empirical_weight
pc-a,0,NVIDIA GeForce RTX 5060 Ti,16.0,15.0,32.0,online,40.0
pc-b,0,NVIDIA GeForce RTX 4060,8.0,7.2,32.0,online,
""".strip()
    nodes, err = parse_inventory_csv(csv_text)
    report = validate_inventory(nodes, parse_errors=err)

    plan_auto = build_shard_plan(report, num_shards=4, weight_mode="auto")
    assert any("Mistura de hosts" in w for w in plan_auto["warnings"])

    with pytest.raises(ValueError, match="weight_mode='empirical'"):
        build_shard_plan(report, num_shards=4, weight_mode="empirical")


def test_capacity_weight_and_format_recommendation() -> None:
    n_5060_16 = FleetNode("a", 0, "NVIDIA GeForce RTX 5060 Ti", 16.0, 15.0, 32.0, "online", compute_capability="12.0")
    n_5060_8 = FleetNode("b", 0, "NVIDIA GeForce RTX 5060 Ti", 8.0, 7.4, 32.0, "online", compute_capability="12.0")
    n_4060_8 = FleetNode("c", 0, "NVIDIA GeForce RTX 4060", 8.0, 7.2, 32.0, "online", compute_capability="8.9")

    assert estimate_capacity_weight(n_5060_16) > estimate_capacity_weight(n_5060_8) > estimate_capacity_weight(n_4060_8)
    assert recommend_checkpoint_format(n_5060_16) == "bf16_or_nvfp4"
    assert recommend_checkpoint_format(n_5060_8) == "nvfp4_or_gguf_bf16_partial_offload"
    assert recommend_checkpoint_format(n_4060_8) == "gguf_bf16_partial_offload"


def test_multi_gpu_single_host_apportionment() -> None:
    n0 = FleetNode("rig-1", 0, "NVIDIA GeForce RTX 4060", 8.0, 7.4, 32.0, "online")
    n1 = FleetNode("rig-1", 1, "NVIDIA GeForce RTX 5060 Ti", 16.0, 15.0, 32.0, "online")
    counts = apportion_shards([(n0, 1.0), (n1, 2.0)], num_shards=6)
    assert counts == {("rig-1", 0): 2, ("rig-1", 1): 4}


def test_tasks_jsonl_partitioning_and_plan_counts(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    lines = [json.dumps({"task_id": f"t-{i:03d}", "prompt": f"Solve {i}"}) for i in range(11)]
    tasks_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    task_ids = load_task_ids_jsonl(tasks_path)
    assert len(task_ids) == 11

    shards = [partition_tasks_for_shard(task_ids, i, 4) for i in range(4)]
    assert [len(s) for s in shards] == [3, 3, 3, 2]
    assert sorted(t for s in shards for t in s) == sorted(task_ids)

    nodes, err, sha = load_inventory_csv(EXAMPLE_CSV)
    report = validate_inventory(nodes, parse_errors=err)
    plan = build_shard_plan(report, num_shards=4, task_ids=task_ids, inventory_sha256=sha)
    assert plan["total_tasks"] == 11
    assert sum(a["task_count"] for a in plan["assignments"]) == 11


def test_local_nvidia_smi_diagnostic_parse_and_roundtrip(tmp_path: Path) -> None:
    fake_stdout = (
        "0, NVIDIA GeForce RTX 5060 Ti, 16384, 15360, 575.51, 12.0\n"
        "1, NVIDIA GeForce RTX 4060, 8192, 7424, 575.51, 8.9\n"
    )
    gpus = parse_nvidia_smi_csv(fake_stdout)
    assert len(gpus) == 2
    assert gpus[0]["vram_total_gb"] == 16.0
    assert gpus[0]["vram_free_gb"] == 15.0
    assert gpus[1]["vram_total_gb"] == 8.0
    assert gpus[1]["vram_free_gb"] == 7.25

    def fake_runner(cmd, **kwargs):
        assert cmd[0] == "nvidia-smi"
        return subprocess.CompletedProcess(cmd, 0, stdout=fake_stdout, stderr="")

    diag = collect_local_diagnostic(host_alias="lan-test-01", runner=fake_runner)
    assert diag["nvidia_smi_available"] is True
    assert diag["gpu_count"] == 2
    assert diag["error"] is None

    # Força RAM sintética para round-trip determinístico em qualquer VM
    diag["ram_gb"] = 32.0
    csv_out = tmp_path / "exported.csv"
    write_inventory_csv(csv_out, diagnostic_to_inventory_rows(diag))

    nodes, parse_errors, _ = load_inventory_csv(csv_out)
    report = validate_inventory(nodes, parse_errors=parse_errors)
    assert report.ok
    assert len(report.eligible) == 2


def test_windows_ram_detection_uses_global_memory_status_ex(monkeypatch, tmp_path: Path) -> None:
    total_bytes = int(15.75 * (1024**3))

    class FakeKernel32:
        @staticmethod
        def GlobalMemoryStatusEx(status_ref) -> bool:  # noqa: N802 - nome da API Win32
            status_ref._obj.ullTotalPhys = total_bytes
            return True

    monkeypatch.setattr(fleet_lib.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=FakeKernel32),
        raising=False,
    )

    assert detect_system_ram_gb(tmp_path / "missing-meminfo") == pytest.approx(15.75)


def test_unknown_ram_exports_no_invalid_zero_rows(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(fleet_lib.platform, "system", lambda: "Windows")
    monkeypatch.setattr(fleet_lib, "_windows_total_phys_bytes", lambda: None)

    def broken_sysconf(*_args):
        raise OSError("sysconf unavailable")

    monkeypatch.setattr(fleet_lib.os, "sysconf", broken_sysconf)
    assert detect_system_ram_gb(tmp_path / "missing-meminfo") is None

    fake_stdout = "0, NVIDIA GeForce RTX 2060 SUPER, 8192, 7000, 575.51, 7.5\n"

    def fake_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=fake_stdout, stderr="")

    monkeypatch.setattr(fleet_lib, "detect_system_ram_gb", lambda: None)
    diag = collect_local_diagnostic(host_alias="win-p2", runner=fake_runner)
    assert diag["ram_gb"] is None
    assert diag["ram_detection_error"]
    assert diagnostic_to_inventory_rows(diag) == []


def test_local_diagnostic_handles_missing_nvidia_smi() -> None:
    def missing_runner(cmd, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    diag = collect_local_diagnostic(host_alias="cpu-only-box", runner=missing_runner)
    assert diag["nvidia_smi_available"] is False
    assert diag["gpu_count"] == 0
    assert diag["error"] and "não encontrado" in diag["error"]


def test_cli_end_to_end_planning_and_validation(tmp_path: Path) -> None:
    out_json = tmp_path / "plan.json"
    rc = cli.main(["--inventory", str(EXAMPLE_CSV), "--output", str(out_json), "--shards", "8"])
    assert rc == 0

    plan = json.loads(out_json.read_text(encoding="utf-8"))
    assert "assignments" in plan
    assert len(plan["assignments"]) == 8
    for idx, item in enumerate(plan["assignments"]):
        assert isinstance(item["host"], str)
        assert item["shard_index"] == idx
        assert item["num_shards"] == 8

    # Execução via `python -m scripts.dory2_fleet` em subprocesso
    out_sub = tmp_path / "plan_sub.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_fleet",
            "--inventory",
            str(EXAMPLE_CSV),
            "--output",
            str(out_sub),
            "--shards",
            "6",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    plan_sub = json.loads(out_sub.read_text(encoding="utf-8"))
    assert len(plan_sub["assignments"]) == 6

    # --validate-only
    val_out = tmp_path / "val.json"
    assert cli.main(["--inventory", str(EXAMPLE_CSV), "--validate-only", "--output", str(val_out)]) == 0
    val_payload = json.loads(val_out.read_text(encoding="utf-8"))
    assert val_payload["ok"] is True


def test_cli_diagnose_local_offline(tmp_path: Path) -> None:
    diag_json = tmp_path / "diag.json"
    diag_csv = tmp_path / "diag.csv"
    rc = cli.main(
        [
            "--diagnose-local",
            "--host-alias",
            "lan-local-test",
            "--output",
            str(diag_json),
            "--diagnose-csv",
            str(diag_csv),
        ]
    )
    assert rc == 0
    payload = json.loads(diag_json.read_text(encoding="utf-8"))
    assert payload["host"] == "lan-local-test"
    assert diag_csv.is_file()
