"""Testes pytest em CPU para lib/dory2_train.py e scripts/dory2_train.py (sem GPU e sem pesos)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lib.dory2_train import (
    DORY2_BF16_WEIGHT_GIB,
    DORY2_HF_REVISION,
    DORY2_MODEL_ID,
    IGNORE_INDEX,
    IM_END,
    IM_START,
    NEMO_AUTOMODEL_REVISION,
    Dory2TrainConfig,
    SFTTrainingRecord,
    SimpleHashTokenizer,
    build_nemo_automodel_recipe,
    cosine_lr_multiplier,
    encode_dataset,
    encode_sft_example,
    estimate_lora_trainable_params,
    estimate_vram_budget,
    find_latest_checkpoint,
    format_dory2_assistant_completion,
    format_dory2_prompt_prefix,
    load_training_jsonl,
    run_training,
    split_train_val,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _sample_rows(n: int = 6) -> list[dict]:
    return [
        {
            "task_id": f"task-{i:03d}",
            "prompt": f"Compute {i} * {i + 1} in Python.",
            "completion": f"<think>\nMultiply {i} by {i + 1}.\n</think>\n```python\nprint({i * (i + 1)})\n```",
        }
        for i in range(1, n + 1)
    ]


def test_load_training_jsonl_valid_and_stats(tmp_path: Path) -> None:
    p = _write_jsonl(tmp_path / "train.jsonl", _sample_rows(4))
    records, stats = load_training_jsonl(p)
    assert len(records) == 4
    assert stats["num_records"] == 4
    assert stats["with_think_tags"] == 4
    assert stats["without_think_tags"] == 0
    assert records[0].task_id == "task-001"
    assert "<think>" in records[0].completion


def test_load_training_jsonl_rejects_bad_schema_and_duplicates(tmp_path: Path) -> None:
    bad = _write_jsonl(tmp_path / "missing.jsonl", [{"task_id": "t1", "prompt": "hi"}])
    with pytest.raises(ValueError, match="completion"):
        load_training_jsonl(bad)

    dup = _write_jsonl(
        tmp_path / "dup.jsonl",
        [
            {"task_id": "t1", "prompt": "a", "completion": "<think>x</think>y"},
            {"task_id": "t1", "prompt": "b", "completion": "<think>z</think>w"},
        ],
    )
    with pytest.raises(ValueError, match="duplicado"):
        load_training_jsonl(dup)
    recs, stats = load_training_jsonl(dup, allow_duplicate_task_ids=True)
    assert len(recs) == 2
    assert stats["duplicate_task_ids"] == 1


def test_chat_formatting_preserves_raw_think_tags() -> None:
    prefix = format_dory2_prompt_prefix("What is 2+2?", system_prompt="Be concise.")
    assert prefix == (
        f"{IM_START}system\nBe concise.{IM_END}\n"
        f"{IM_START}user\nWhat is 2+2?{IM_END}\n"
        f"{IM_START}assistant\n"
    )
    raw = "<think>\n2+2=4\n</think>\n4"
    formatted = format_dory2_assistant_completion(raw)
    assert formatted == f"<think>\n2+2=4\n</think>\n4{IM_END}\n"
    assert formatted.count("<think>") == 1

    no_think = format_dory2_assistant_completion("4", normalize_missing_think=True)
    assert no_think.startswith("<think></think>4")


def test_assistant_only_loss_mask_and_truncation() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord(
        task_id="mask-1",
        prompt="Solve 17 * 23.",
        completion="<think>\n17*20=340, 17*3=51\n</think>\n391",
    )
    ex = encode_sft_example(rec, tok, max_seq_len=256)
    assert len(ex.input_ids) == len(ex.labels) == len(ex.attention_mask)
    assert ex.prompt_tokens > 0
    assert ex.supervised_tokens > 0
    assert not ex.truncated
    # Every prompt/header token must be masked with -100
    assert all(lbl == IGNORE_INDEX for lbl in ex.labels[: ex.prompt_tokens])
    # Every completion token must match input_ids verbatim
    p_len = ex.prompt_tokens
    assert ex.labels[p_len:] == ex.input_ids[p_len:]
    assert tok.eos_token_id in ex.labels[p_len:]

    # Heavy truncation leaving only prompt tokens must produce 0 supervised tokens and be skipped
    ex_short = encode_sft_example(rec, tok, max_seq_len=ex.prompt_tokens)
    assert ex_short.truncated
    assert ex_short.supervised_tokens == 0
    kept, enc_stats = encode_dataset([rec], tok, max_seq_len=ex.prompt_tokens)
    assert kept == []
    assert enc_stats["skipped_zero_supervised"] == 1


def test_split_train_val_deterministic() -> None:
    recs = [SFTTrainingRecord(f"t{i}", f"p{i}", f"<think>r{i}</think>a{i}") for i in range(10)]
    tr1, va1 = split_train_val(recs, val_ratio=0.2, seed=42)
    tr2, va2 = split_train_val(recs, val_ratio=0.2, seed=42)
    assert tr1 == tr2 and va1 == va2
    assert len(tr1) == 8 and len(va1) == 2
    assert set(r.task_id for r in tr1).isdisjoint(r.task_id for r in va1)


def test_config_rejects_unsupported_4bit_and_invalid_loops(tmp_path: Path) -> None:
    cfg_4bit = Dory2TrainConfig(data_path=str(tmp_path / "x.jsonl"), quantization="4bit")
    with pytest.raises(ValueError, match="NAO e suportado"):
        cfg_4bit.validate()

    cfg_loops = Dory2TrainConfig(data_path=str(tmp_path / "x.jsonl"), num_loops=5)
    with pytest.raises(ValueError, match="num_loops"):
        cfg_loops.validate()

    # Valid config passes
    cfg_ok = Dory2TrainConfig(data_path=str(tmp_path / "x.jsonl"), num_loops=2, quantization="none")
    cfg_ok.validate()


def test_vram_budget_flags_8gb_limit_and_allows_16gb(tmp_path: Path) -> None:
    cfg_8gb = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        vram_gb=8.0,
        num_loops=2,
        max_seq_len=1024,
        checkpoint_group_size=2,
        cpu_offload=False,
    )
    b8 = estimate_vram_budget(cfg_8gb)
    assert pytest.approx(b8["base_weights_gib"], rel=1e-2) == round(DORY2_BF16_WEIGHT_GIB, 3)
    assert b8["fits_single_gpu"] is False
    assert any("8.0 GB" in w for w in b8["warnings"])
    assert estimate_lora_trainable_params(cfg_8gb) > 0

    cfg_8gb_offload = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        vram_gb=8.0,
        num_loops=1,
        max_seq_len=512,
        checkpoint_group_size=1,
        cpu_offload=True,
    )
    b8_off = estimate_vram_budget(cfg_8gb_offload)
    assert b8_off["gpu_weights_gib"] < b8["gpu_weights_gib"]
    assert b8_off["fits_single_gpu"] is True

    cfg_16gb = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        vram_gb=16.0,
        num_loops=2,
        max_seq_len=1024,
        checkpoint_group_size=2,
    )
    b16 = estimate_vram_budget(cfg_16gb)
    assert b16["fits_single_gpu"] is True


def test_nemo_automodel_recipe_and_checked_in_yaml(tmp_path: Path) -> None:
    cfg = Dory2TrainConfig(
        data_path=str(tmp_path / "train.jsonl"),
        output_dir=str(tmp_path / "out"),
        num_loops=2,
        use_loop_schedule=True,
        lora_r=16,
        lora_alpha=32,
        checkpoint_group_size=2,
    )
    recipe = build_nemo_automodel_recipe(cfg)
    assert recipe["model"]["_target_"] == "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained"
    assert recipe["model"]["pretrained_model_name_or_path"] == DORY2_MODEL_ID
    assert recipe["model"]["revision"] == DORY2_HF_REVISION
    assert recipe["model"]["fsdp_root_layers"] == "14-37"
    assert recipe["model"]["loop_schedule"]["_target_"] == "nemo_automodel.components.models.dory2.LoopSchedule"
    assert recipe["peft"]["_target_"] == "nemo_automodel.components._peft.lora.PeftConfig"
    assert "gate_proj" not in recipe["peft"]["target_modules"]
    assert "z_proj" in recipe["peft"]["target_modules"]
    assert recipe["optimizer"]["betas"] == [0.9, 0.95]
    assert recipe["optimizer"]["weight_decay"] == 0.0
    assert recipe["dory2_train_metadata"]["nemo_automodel_revision"] == NEMO_AUTOMODEL_REVISION

    # Also verify configs/dory2_train.yaml parses cleanly
    repo_yaml = Path(__file__).resolve().parent.parent / "configs" / "dory2_train.yaml"
    loaded = yaml.safe_load(repo_yaml.read_text(encoding="utf-8"))
    assert loaded["model"]["pretrained_model_name_or_path"] == DORY2_MODEL_ID
    assert loaded["peft"]["dim"] == 16


def test_cosine_lr_schedule() -> None:
    assert cosine_lr_multiplier(0, 10, warmup_steps=0, min_ratio=0.0) == pytest.approx(1.0)
    assert cosine_lr_multiplier(10, 10, warmup_steps=0, min_ratio=0.0) == pytest.approx(0.0)
    assert cosine_lr_multiplier(0, 10, warmup_steps=2, min_ratio=0.1) == pytest.approx(0.5)


def test_dry_run_save_val_and_resume_end_to_end(tmp_path: Path) -> None:
    data_path = _write_jsonl(tmp_path / "train.jsonl", _sample_rows(6))
    out_dir = tmp_path / "run_out"

    cfg1 = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(out_dir),
        max_steps=2,
        grad_accum_steps=1,
        val_every_steps=1,
        save_every_steps=1,
        val_ratio=0.2,
        dry_run=True,
    )
    summary1 = run_training(cfg1)
    assert summary1["training"]["end_step"] == 2
    assert summary1["training"]["last_train_loss"] is not None
    assert summary1["training"]["last_val_loss"] is not None
    assert (out_dir / "nemo_automodel_recipe.yaml").exists()
    assert (out_dir / "metrics.jsonl").exists()
    latest = find_latest_checkpoint(out_dir)
    assert latest is not None and latest.name == "step-000002"

    # Resume with --resume auto up to step 4
    cfg2 = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(out_dir),
        max_steps=4,
        grad_accum_steps=1,
        val_every_steps=2,
        save_every_steps=2,
        val_ratio=0.2,
        resume="auto",
        dry_run=True,
    )
    summary2 = run_training(cfg2)
    assert summary2["resumed_from"] == str(latest)
    assert summary2["training"]["start_step"] == 2
    assert summary2["training"]["end_step"] == 4
    assert summary2["training"]["steps_executed"] == 2
    assert find_latest_checkpoint(out_dir).name == "step-000004"


def test_cli_module_dry_run_and_4bit_rejection(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_path = _write_jsonl(tmp_path / "cli_train.jsonl", _sample_rows(5))
    out_dir = tmp_path / "cli_out"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_train",
            "--data",
            str(data_path),
            "--output-dir",
            str(out_dir),
            "--max-steps",
            "2",
            "--grad-accum",
            "1",
            "--val-every",
            "1",
            "--save-every",
            "1",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["training"]["end_step"] == 2
    assert payload["train_encoding"]["encoded"] >= 1
    assert payload["vram_budget"]["fits_single_gpu"] is False

    # 4-bit must fail cleanly with exit code 2
    proc_4bit = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_train",
            "--data",
            str(data_path),
            "--quantization",
            "4bit",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_4bit.returncode == 2
    assert "NAO e suportado" in proc_4bit.stderr
