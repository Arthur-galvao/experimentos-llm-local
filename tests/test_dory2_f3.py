"""Testes CPU para F3 básico do Dory2.0 (corpus estrutural/DSL, controle pareado e auditoria)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lib.dory2_data import sha256_file
from lib.dory2_f3 import (
    DEMO_RECORDS,
    F3BuildConfig,
    ProxyTokenizer,
    audit_dsl_costs,
    build_f3_corpus,
    find_new_token_candidates,
    load_dory2_tokenizer,
    split_completion,
)


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_split_completion_and_invalid() -> None:
    assert split_completion("<think>\npasso 1</think>def f(): return 1") == ("passo 1", "def f(): return 1")
    assert split_completion("<think></think>return 0") == ("", "return 0")
    with pytest.raises(ValueError):
        split_completion("sem tag think")


def test_build_f3_preserves_prompt_and_code_and_pairs_control(tmp_path: Path) -> None:
    in_path = tmp_path / "train.jsonl"
    with in_path.open("w", encoding="utf-8") as fh:
        for row in DEMO_RECORDS:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    out_dir = tmp_path / "out"
    audit = build_f3_corpus(in_path, out_dir, config=F3BuildConfig(target_ratio=0.55))

    f3_rows = _read_jsonl(out_dir / "f3_train.jsonl")
    ctrl_rows = _read_jsonl(out_dir / "control_train.jsonl")

    assert audit["paired_control_verified"] is True
    assert [r["task_id"] for r in f3_rows] == [r["task_id"] for r in ctrl_rows]
    assert len(f3_rows) == len(DEMO_RECORDS)

    for f3_r, ctrl_r in zip(f3_rows, ctrl_rows):
        assert set(f3_r.keys()) == {"task_id", "prompt", "completion"}
        assert f3_r["prompt"] == ctrl_r["prompt"]
        f3_cot, f3_code = split_completion(f3_r["completion"])
        ctrl_cot, ctrl_code = split_completion(ctrl_r["completion"])
        assert f3_code == ctrl_code  # código preservado byte-a-byte
        if not ctrl_cot.strip():
            assert f3_cot == ""
        else:
            assert "```" not in f3_cot

    assert audit["think_tokens"]["f3"]["total"] < audit["think_tokens"]["control"]["total"]
    assert audit["think_tokens"]["savings_pct"] > 0.0
    assert audit["counts"]["dsl_structured"] == 2
    assert audit["pruner_counters"]["fenced_blocks_removed"] == 1

    # Confere SHA-256 em disco
    for key, fname in (("f3_train", "f3_train.jsonl"), ("control_train", "control_train.jsonl")):
        disk_sha, disk_bytes, _ = sha256_file(out_dir / fname)
        assert audit["outputs"][key]["sha256"] == disk_sha
        assert audit["outputs"][key]["bytes"] == disk_bytes


def test_drop_empty_cot_keeps_control_paired(tmp_path: Path) -> None:
    in_path = tmp_path / "train.jsonl"
    with in_path.open("w", encoding="utf-8") as fh:
        for row in DEMO_RECORDS:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    out_dir = tmp_path / "out_no_empty"
    audit = build_f3_corpus(in_path, out_dir, config=F3BuildConfig(drop_empty_cot=True))
    f3_rows = _read_jsonl(out_dir / "f3_train.jsonl")
    ctrl_rows = _read_jsonl(out_dir / "control_train.jsonl")

    assert len(f3_rows) == len(ctrl_rows) == 2
    assert [r["task_id"] for r in f3_rows] == [r["task_id"] for r in ctrl_rows]
    assert audit["counts"]["empty_think_dropped"] == 1


def test_audit_costs_and_new_token_candidates() -> None:
    tok = ProxyTokenizer()
    costs = audit_dsl_costs(tok)
    assert "spec:" in costs["markers"]
    assert costs["markers"]["spec:"]["standalone"] == 2  # "spec" + ":"
    assert costs["symbol_ops"]["<=>"] >= 2

    cots = [
        "spec: binary search\nALGO: binary search on sorted array\nchk: binary search",
        "spec: edge case\nALGO: binary search on sorted array\nchk: edge case",
    ]
    cands = find_new_token_candidates(tok, cots, min_freq=2, top_k=10)
    assert cands
    top = cands[0]
    assert top["current_tokens"] >= 2
    assert top["est_saved_tokens"] == top["freq"] * (top["current_tokens"] - 1)


def test_tokenizer_loader_proxy_and_invalid() -> None:
    tok, info = load_dory2_tokenizer("proxy")
    assert info["mode"] == "proxy_regex"
    assert len(tok.encode("spec: a + b").ids) >= 4
    with pytest.raises(ValueError):
        load_dory2_tokenizer("nao_existe_tokenizer.json")


def test_cli_demo_runs_on_cpu(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_demo"
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_f3", "--demo", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["paired_examples"] == 3
    assert summary["synthetic"] is True and summary["pilot_only"] is True
    assert summary["paired_control_verified"] is True
    assert summary["savings_pct"] > 0.0
    assert (out_dir / "f3_train.jsonl").is_file()
    assert (out_dir / "control_train.jsonl").is_file()
    assert (out_dir / "audit.json").is_file()
    audit_payload = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
    assert audit_payload["synthetic"] is True and audit_payload["pilot_only"] is True
