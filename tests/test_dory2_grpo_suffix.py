"""Testes CPU pequenos do update offline GRPO no sufixo, com doubles e cache NPZ."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

import lib.dory2_grpo_suffix as grpo_suffix
from lib.dory2_grpo import GrpoRewardConfig, build_grpo_dataset
from lib.dory2_grpo_suffix import (
    GrpoSuffixUpdateConfig,
    GrpoSuffixValidationError,
    load_validated_grpo_cache,
    run_suffix_grpo_update,
)
from lib.dory2_suffix import CACHE_SCHEMA_VERSION, write_prefix_cache_npz
from lib.dory2_train import (
    DORY2_HF_REVISION,
    DORY2_MODEL_ID,
    NEMO_AUTOMODEL_REVISION,
    SFTTrainingRecord,
    SimpleHashTokenizer,
    encode_sft_example,
)

HIDDEN = 4


class TinySuffixModule(nn.Module):
    """Double Torch mínimo com a interface exata esperada por suffix_logprobs_interface."""

    def __init__(self, hidden: int = HIDDEN, vocab_size: int = 4096) -> None:
        super().__init__()
        self.base_proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.base_proj.weight.copy_(torch.eye(hidden) * 0.3)
        self.lora_A = nn.Parameter(torch.eye(hidden) * 0.05)
        self.lora_B = nn.Parameter(torch.zeros(hidden, hidden))
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        for param in (self.base_proj.weight, self.lm_head.weight):
            param.requires_grad_(False)

    def forward(self, state: torch.Tensor, attention_mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        delta = self.lora_B @ self.lora_A
        effective = self.base_proj.weight + delta
        hidden = torch.tanh(state @ effective.T + cond.mean() * 0.01)
        return hidden * attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)


def _rollout(cache_key: str, seed: int, passed: bool, completion_tokens: int) -> dict[str, Any]:
    return {
        "task_id": "taco/grpo-suffix",
        "benchmark": "taco",
        "arm": "dory2_L2_last",
        "seed": seed,
        "passed": passed,
        "completion_tokens": completion_tokens,
        "truncated": False,
        "empty": False,
        "model": "dory",
        "base_model_id": DORY2_MODEL_ID,
        "base_model_revision": DORY2_HF_REVISION,
        "policy_version": "policy-v1",
        "adapter_id": "base",
        "adapter_revision": "none",
        "quantization": "none",
        "tokenizer_id": "tiny-hash",
        "tokenizer_revision": "hash-v1",
        "loops": 2,
        "kv_mode": "last_loop",
        "max_tokens": 96,
        "temperature": 1.0,
        "top_p": 0.95,
        "thinking": True,
        "per_request_loops": False,
        "prompt": "Resolva x.",
        "reasoning": "passo curto",
        "content": "print(42)",
        "completion": "<think>\npasso curto</think>print(42)",
        "cache_key": cache_key,
    }


def _examples() -> list[dict[str, Any]]:
    rows = [
        _rollout("cache/seed-1", 1, True, 20),
        _rollout("cache/seed-2", 2, False, 60),
    ]
    examples, summary = build_grpo_dataset(rows, reward_cfg=GrpoRewardConfig(len_alpha=0.1), min_group_size=2)
    assert summary["n_groups"] == 1
    return examples


def _write_batch(path: Path, examples: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples), encoding="utf-8")
    return path


def _cache_identity(num_examples: int, checkpoint_fingerprint: str | None = None) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA_VERSION,
        "model_id": DORY2_MODEL_ID,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "revision": DORY2_HF_REVISION,
        "automodel_revision": NEMO_AUTOMODEL_REVISION,
        "num_loops": 2,
        "max_seq_len": 128,
        "system_prompt": "",
        "normalize_missing_think": False,
        "split": "train",
        "dtype": "float32",
        "backend_gdp": "torch",
        "examples_sha256": "test",
        "num_examples": num_examples,
        "layer_ranges": {"prefix": [0, 38], "suffix": [38, 52]},
    }


def _write_cache(
    cache_dir: Path,
    examples: list[dict[str, Any]],
    tokenizer: SimpleHashTokenizer,
    *,
    corrupt_tokens: bool = False,
    checkpoint_fingerprint: str | None = None,
) -> None:
    entries = []
    trainable = [row for row in examples if row.get("has_trainable_completion")]
    for idx, row in enumerate(trainable):
        encoded = encode_sft_example(
            SFTTrainingRecord(task_id=str(row["cache_key"]), prompt=str(row["prompt"]), completion=str(row["completion"])),
            tokenizer,
            max_seq_len=128,
        )
        ids = np.asarray(encoded.input_ids, dtype=np.int64)
        if corrupt_tokens and idx == 0:
            ids = ids.copy()
            ids[-1] += 1
        rng = np.random.default_rng(100 + idx)
        entries.append(
            {
                "task_id": str(row["cache_key"]),
                "input_ids": ids,
                "attention_mask": np.asarray(encoded.attention_mask, dtype=np.int64),
                "labels": np.asarray(encoded.labels, dtype=np.int64),
                "state": rng.normal(size=(len(encoded.input_ids), HIDDEN)).astype(np.float32) * 0.1,
                "cond": np.full((4,), 0.2, dtype=np.float32),
            }
        )
    write_prefix_cache_npz(cache_dir, _cache_identity(len(entries), checkpoint_fingerprint), entries)


def _cfg(tmp_path: Path, batch: Path, cache: Path, **overrides: Any) -> GrpoSuffixUpdateConfig:
    vals: dict[str, Any] = {
        "batch_path": str(batch),
        "cache_dir": str(cache),
        "adapter_output": str(tmp_path / "grpo_adapter.pt"),
        "tokenizer_id": "tiny-hash",
        "tokenizer_revision": "hash-v1",
        "policy_version": "policy-v1",
        "num_loops": 2,
        "max_seq_len": 128,
        "dtype": "float32",
        "backend_gdp": "torch",
        "device": "cpu",
        "micro_batch_size": 2,
        "updates": 1,
        "ce_chunk_size": 2,
    }
    vals.update(overrides)
    return GrpoSuffixUpdateConfig(**vals)


def _fixture(tmp_path: Path, *, corrupt_tokens: bool = False):
    examples = _examples()
    batch = _write_batch(tmp_path / "batch.jsonl", examples)
    cache = tmp_path / "cache"
    tokenizer = SimpleHashTokenizer()
    _write_cache(cache, examples, tokenizer, corrupt_tokens=corrupt_tokens)
    return examples, batch, cache, tokenizer


def test_suffix_grpo_update_tiny_cpu_computes_update_and_saves_adapter(tmp_path: Path) -> None:
    _examples_out, batch, cache, tokenizer = _fixture(tmp_path)
    module = TinySuffixModule()
    before = {name: p.detach().clone() for name, p in module.named_parameters()}

    result = run_suffix_grpo_update(
        _cfg(tmp_path, batch, cache),
        suffix_module=module,
        tokenizer=tokenizer,
    )

    assert result["trainable_rollouts"] == 2
    assert result["zero_token_rollouts_skipped"] == 0
    assert result["behavior_logprobs_source"] == "computed_from_verified_initial_policy"
    assert result["on_policy_claimed"] is False
    assert result["updates"][0]["grad_norm"] > 0.0
    assert Path(result["adapter_output"]).is_file()
    after = dict(module.named_parameters())
    assert not torch.equal(before["lora_B"], after["lora_B"])
    assert torch.equal(before["base_proj.weight"], after["base_proj.weight"])
    payload = torch.load(result["adapter_output"], map_location="cpu")
    assert sorted(payload["tensors"]) == ["lora_A", "lora_B"]
    assert payload["metadata"]["model_id"] == DORY2_MODEL_ID


def test_template_forced_think_labels_are_masked_but_sampled_close_is_trained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _examples_out, batch, cache, tokenizer = _fixture(tmp_path)
    encoded = encode_sft_example(
        SFTTrainingRecord(
            task_id="cache/seed-1",
            prompt="Resolva x.",
            completion="<think>\npasso curto</think>print(42)",
        ),
        tokenizer,
        max_seq_len=128,
    )
    positions = grpo_suffix.template_forced_think_label_positions(encoded, tokenizer, thinking=True)
    open_id = tokenizer.encode("<think>", add_special_tokens=False)[0]
    close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    open_pos = int(encoded.prompt_tokens)
    close_pos = encoded.input_ids.index(close_id, open_pos)
    assert positions == (open_pos,)

    captured: list[torch.Tensor] = []
    original_interface = grpo_suffix.suffix_logprobs_interface

    def spy_interface(state: Any, mask: Any, cond: Any, module: Any, labels: Any, *, chunk_size: int) -> Any:
        captured.append(labels.detach().clone())
        return original_interface(state, mask, cond, module, labels, chunk_size=chunk_size)

    monkeypatch.setattr(grpo_suffix, "suffix_logprobs_interface", spy_interface)
    run_suffix_grpo_update(
        _cfg(tmp_path, batch, cache),
        suffix_module=TinySuffixModule(),
        tokenizer=tokenizer,
    )

    assert captured
    for labels in captured:
        assert torch.all(labels[:, open_pos] == -100)
        assert torch.all(labels[:, close_pos] == close_id)
    assert encoded.input_ids[open_pos] == open_id


def test_template_forced_empty_think_block_masks_open_and_close() -> None:
    tokenizer = SimpleHashTokenizer()
    encoded = encode_sft_example(
        SFTTrainingRecord(task_id="x", prompt="p", completion="<think></think>print(42)"),
        tokenizer,
        max_seq_len=128,
    )
    positions = grpo_suffix.template_forced_think_label_positions(encoded, tokenizer, thinking=False)
    open_id = tokenizer.encode("<think>", add_special_tokens=False)[0]
    close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    open_pos = int(encoded.prompt_tokens)
    assert positions == (open_pos, open_pos + 1)
    assert encoded.input_ids[positions[0]] == open_id
    assert encoded.input_ids[positions[1]] == close_id


def test_cache_validation_is_lazy_and_checks_real_checkpoint_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    examples, batch, cache, tokenizer = _fixture(tmp_path)
    model_dir = tmp_path / "local-checkpoint"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"dory2"}\n', encoding="utf-8")
    (model_dir / "pytorch_model.bin").write_bytes(b"tiny-local-weights")
    fingerprint = grpo_suffix._local_checkpoint_fingerprint(str(model_dir))
    assert fingerprint

    with pytest.raises(GrpoSuffixValidationError, match="checkpoint_fingerprint"):
        load_validated_grpo_cache(_cfg(tmp_path, batch, cache, model_path=str(model_dir)))
    with pytest.raises(GrpoSuffixValidationError, match="model_path local é obrigatório"):
        run_suffix_grpo_update(_cfg(tmp_path, batch, cache), tokenizer=tokenizer)

    cache_fp = tmp_path / "cache-with-fingerprint"
    _write_cache(cache_fp, examples, tokenizer, checkpoint_fingerprint=fingerprint)
    calls: list[str] = []
    original_load = grpo_suffix._load_npz_cache_entry

    def counting_load(cache_root: str | Path, item: dict[str, Any]) -> dict[str, Any]:
        calls.append(str(item["task_id"]))
        return original_load(cache_root, item)

    monkeypatch.setattr(grpo_suffix, "_load_npz_cache_entry", counting_load)
    cfg = _cfg(tmp_path, batch, cache_fp, model_path=str(model_dir))
    _manifest, refs = load_validated_grpo_cache(cfg)
    assert len(refs) == 2
    assert calls == []

    entry = refs[0].load()
    assert calls == [refs[0].task_id]
    assert entry["task_id"] == refs[0].task_id
    assert entry["state"].shape[1] == HIDDEN

    (model_dir / "pytorch_model.bin").write_bytes(b"changed-local-weights")
    with pytest.raises(GrpoSuffixValidationError, match="diverge do checkpoint local real"):
        load_validated_grpo_cache(cfg)


def test_suffix_grpo_update_rejects_incompatible_provenance_quantization_and_tokens(tmp_path: Path) -> None:
    _examples_out, batch, cache, tokenizer = _fixture(tmp_path)

    with pytest.raises(GrpoSuffixValidationError, match="quantization"):
        run_suffix_grpo_update(
            _cfg(tmp_path, batch, cache, quantization="int4"),
            suffix_module=TinySuffixModule(),
            tokenizer=tokenizer,
        )

    with pytest.raises(GrpoSuffixValidationError, match="tokenizer_id"):
        run_suffix_grpo_update(
            _cfg(tmp_path, batch, cache, tokenizer_id="other-tokenizer"),
            suffix_module=TinySuffixModule(),
            tokenizer=tokenizer,
        )

    _examples_bad, bad_batch, bad_cache, bad_tokenizer = _fixture(tmp_path / "corrupt", corrupt_tokens=True)
    with pytest.raises(GrpoSuffixValidationError, match="tokens incompatíveis"):
        run_suffix_grpo_update(
            _cfg(tmp_path / "corrupt", bad_batch, bad_cache),
            suffix_module=TinySuffixModule(),
            tokenizer=bad_tokenizer,
        )


def test_encode_rows_accepts_truncated_tail_only_after_final_terminator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = _examples()[:1]
    cfg = _cfg(tmp_path, tmp_path / "batch.jsonl", tmp_path / "cache")

    def fake_encode(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            input_ids=[1, 2, 3],
            labels=[-100, 5, 11],
            attention_mask=[1, 1, 1],
            truncated=True,
            supervised_tokens=2,
            final_terminator_index=2,
        )

    monkeypatch.setattr(grpo_suffix, "encode_sft_example", fake_encode)
    encoded_rows, zero_token, untrainable = grpo_suffix.encode_rows_for_cache(rows, object(), cfg)
    assert len(encoded_rows) == 1 and zero_token == 0 and untrainable == 0

    def fake_encode_before_terminator(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            input_ids=[1, 2],
            labels=[-100, 5],
            attention_mask=[1, 1],
            truncated=True,
            supervised_tokens=1,
            final_terminator_index=2,
        )

    monkeypatch.setattr(grpo_suffix, "encode_sft_example", fake_encode_before_terminator)
    with pytest.raises(GrpoSuffixValidationError, match="antes do terminador"):
        grpo_suffix.encode_rows_for_cache(rows, object(), cfg)


def test_suffix_grpo_update_skips_zero_token_rollout_but_keeps_group_advantage(tmp_path: Path) -> None:
    rows = [
        _rollout("cache/seed-1", 1, True, 20),
        _rollout("cache/seed-2", 2, False, 60),
        _rollout("cache/seed-3", 3, False, 0),
    ]
    rows[2].update(empty=True, completion="", content="", reasoning="")
    examples, summary = build_grpo_dataset(rows, reward_cfg=GrpoRewardConfig(len_alpha=0.1), min_group_size=2)
    assert summary["n_groups"] == 1
    assert summary["zero_completion_token_rollouts"] == 1
    batch = _write_batch(tmp_path / "batch.jsonl", examples)
    cache = tmp_path / "cache"
    tokenizer = SimpleHashTokenizer()
    _write_cache(cache, examples, tokenizer)

    result = run_suffix_grpo_update(
        _cfg(tmp_path, batch, cache),
        suffix_module=TinySuffixModule(),
        tokenizer=tokenizer,
    )
    assert result["trainable_rollouts"] == 2
    assert result["zero_token_rollouts_skipped"] == 1
    assert result["untrainable_completion_rollouts_skipped"] == 1
    assert result["cache_entries_used"] == 2


def test_suffix_grpo_update_skips_empty_scaffold_but_preserves_cost_and_advantage(tmp_path: Path) -> None:
    rows = [
        _rollout("cache/seed-1", 1, True, 20),
        _rollout("cache/seed-2", 2, False, 60),
        _rollout("cache/seed-3", 3, False, 42),
    ]
    rows[2].update(empty=True, completion="<think></think>", content="", reasoning="")
    examples, summary = build_grpo_dataset(rows, reward_cfg=GrpoRewardConfig(len_alpha=0.1), min_group_size=2)
    assert summary["n_groups"] == 1
    empty_row = next(row for row in examples if row["seed"] == 3)
    assert empty_row["completion_tokens"] == 42
    assert empty_row["reward"] == 0.0
    assert empty_row["advantage"] != 0.0
    assert empty_row["has_trainable_completion"] is False

    batch = _write_batch(tmp_path / "batch.jsonl", examples)
    cache = tmp_path / "cache"
    tokenizer = SimpleHashTokenizer()
    _write_cache(cache, examples, tokenizer)
    result = run_suffix_grpo_update(
        _cfg(tmp_path, batch, cache),
        suffix_module=TinySuffixModule(),
        tokenizer=tokenizer,
    )
    assert result["trainable_rollouts"] == 2
    assert result["zero_token_rollouts_skipped"] == 0
    assert result["untrainable_completion_rollouts_skipped"] == 1
    assert result["cache_entries_used"] == 2


def test_suffix_grpo_update_rejects_truncated_and_bad_recorded_logprobs(tmp_path: Path) -> None:
    examples, batch, cache, tokenizer = _fixture(tmp_path)

    truncated_rows = [dict(row, truncated=True) for row in examples]
    truncated_batch = _write_batch(tmp_path / "truncated.jsonl", truncated_rows)
    with pytest.raises(GrpoSuffixValidationError, match="rollout truncado"):
        run_suffix_grpo_update(
            _cfg(tmp_path, truncated_batch, cache),
            suffix_module=TinySuffixModule(),
            tokenizer=tokenizer,
        )

    bad_lp_rows = [dict(row, old_logprobs=[-0.1]) for row in examples]
    bad_lp_batch = _write_batch(tmp_path / "bad_lp.jsonl", bad_lp_rows)
    with pytest.raises(GrpoSuffixValidationError, match="old_logprobs incompatível"):
        run_suffix_grpo_update(
            _cfg(tmp_path, bad_lp_batch, cache),
            suffix_module=TinySuffixModule(),
            tokenizer=tokenizer,
        )
