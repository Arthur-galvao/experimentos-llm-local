"""Testes CPU offline para lib/dory2_vocab.py e scripts/dory2_vocab.py."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from lib.dory2_vocab import (
    DEFAULT_TARGETS,
    DORY2_REQUIRED_SPECIALS,
    DORY2_VOCAB_SIZE,
    build_dory2_tokenizer_fixture,
    check_restricted_logit_parity,
    count_tokens_from_rows,
    dory2_theoretical_vram_savings,
    export_pruned_tokenizer_artifacts,
    plan_vocab_pruning,
    split_train_val,
)
from scripts import dory2_vocab as cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dory2_theoretical_vram_savings_32k_and_49k() -> None:
    s32 = dory2_theoretical_vram_savings(32_768)
    s49 = dory2_theoretical_vram_savings(49_152)
    assert s32["removed_rows"] == 98_304
    assert s32["params_removed"] == 2 * 98_304 * 3_072
    assert s32["vram_saved_gib"]["bf16"] == 1.125
    assert s32["vram_saved_gib"]["int8"] == 0.5625
    assert s32["vram_saved_gib"]["int4"] == 0.2812

    assert s49["removed_rows"] == 81_920
    assert s49["vram_saved_gib"]["bf16"] == 0.9375
    assert s32["params_removed"] > s49["params_removed"]


def test_deterministic_32k_49k_plan_with_pretokenized_dory2_ids() -> None:
    train_ids = [1, 10, 12, 13, 11, 2000, 2001, 2002, 50000, 90000] * 3
    val_ids = [1, 12, 2000, 2001, 50000, 120000]  # 120000 fora do treino -> OOV em 32k/49k
    tr_counter = Counter(train_ids)
    va_counter = Counter(val_ids)

    rep_a = plan_vocab_pruning(
        train_counter=tr_counter,
        val_counter=va_counter,
        targets=DEFAULT_TARGETS,
        vocab_size=DORY2_VOCAB_SIZE,
        run_parity=False,
    )
    rep_b = plan_vocab_pruning(
        train_counter=tr_counter,
        val_counter=va_counter,
        targets=reversed(DEFAULT_TARGETS),
        vocab_size=DORY2_VOCAB_SIZE,
        run_parity=False,
    )

    assert rep_a["weights_modified"] is False
    assert [p["target_vocab"] for p in rep_a["plans"]] == [32_768, 49_152]
    assert [p["keep_ids_sha256"] for p in rep_a["plans"]] == [p["keep_ids_sha256"] for p in rep_b["plans"]]

    for plan in rep_a["plans"]:
        assert plan["special_tokens_preserved"] is True
        assert plan["missing_special_tokens"] == []
        for sid in DORY2_REQUIRED_SPECIALS:
            assert sid in plan["keep_ids"]
        assert plan["train_coverage"]["occ_ratio"] == 1.0
        assert plan["val_coverage"]["oov_occ"] == 1
        assert plan["val_coverage"]["oov_unique"] == 1


def test_fixture_tokenizer_pruning_merges_and_restricted_logit_parity(tmp_path: Path) -> None:
    tok_obj = build_dory2_tokenizer_fixture(extra_merges=40)
    rows = [
        {"task_id": f"t-{i}", "prompt": f"def solve(n): return n + {i}", "completion": "<think>for x in solve: print(x)</think>\nreturn n"}
        for i in range(10)
    ]
    tr_rows, va_rows = split_train_val(rows, val_ratio=0.2)
    tr_c, backend = count_tokens_from_rows(tr_rows, tok_obj=tok_obj)
    va_c, _ = count_tokens_from_rows(va_rows, tok_obj=tok_obj)
    assert backend == "stdlib_bpe"

    rep = plan_vocab_pruning(
        train_counter=tr_c,
        val_counter=va_c,
        targets=(290, 310),
        tok_obj=tok_obj,
        run_parity=True,
        parity_hidden_size=16,
    )
    for plan in rep["plans"]:
        assert plan["special_tokens_preserved"] is True
        assert plan["dangling_merges"] == 0
        parity = plan["restricted_logit_parity"]
        assert parity["passed"] is True
        assert parity["read_only_weights"] is True
        assert parity["argmax_exact_match"] is True
        assert parity["embed_row_exact_match"] is True
        assert parity["max_abs_diff"] <= 1e-5

    out_files = export_pruned_tokenizer_artifacts(tok_obj, rep["plans"][0]["keep_ids"], tmp_path / "k290")
    assert Path(out_files["tokenizer_json"]).is_file()
    assert Path(out_files["old_to_new_json"]).is_file()


def test_restricted_logit_parity_direct() -> None:
    res = check_restricted_logit_parity([0, 1, 10, 11, 12, 13, 42, 99], vocab_size=128, hidden_size=24, batch_size=6)
    assert res["passed"] is True
    assert res["max_abs_diff"] <= 1e-5


def test_cli_demo_fixture_and_sft_jsonl(tmp_path: Path) -> None:
    demo_out = tmp_path / "demo.json"
    tok_dir = tmp_path / "tok_export"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_vocab",
            "--demo-fixture",
            "--output",
            str(demo_out),
            "--pruned-tokenizer-dir",
            str(tok_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(demo_out.read_text(encoding="utf-8"))
    assert payload["weights_modified"] is False
    assert payload["synthetic"] is True and payload["pilot_only"] is True
    assert len(payload["plans"]) == 2
    assert all(p["restricted_logit_parity"]["passed"] for p in payload["plans"])
    assert (tok_dir / "k290" / "tokenizer.json").is_file()

    # Modo corpus JSONL com token_ids reais (32k/49k sem sobrescrever nada)
    sft_path = tmp_path / "sft_ids.jsonl"
    sft_rows = [
        {"task_id": f"id-{i}", "token_ids": [1, 10, 12, 1500 + i, 13, 11]} for i in range(10)
    ]
    sft_path.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
    ids_out = tmp_path / "ids_plan.json"
    rc = cli.main(
        [
            "--sft-jsonl",
            str(sft_path),
            "--targets",
            "32768,49152",
            "--no-parity",
            "--output",
            str(ids_out),
        ]
    )
    assert rc == 0
    ids_plan = json.loads(ids_out.read_text(encoding="utf-8"))
    assert [p["target_vocab"] for p in ids_plan["plans"]] == [32_768, 49_152]
    assert ids_plan["plans"][0]["vram_savings"]["vram_saved_gib"]["bf16"] == 1.125
