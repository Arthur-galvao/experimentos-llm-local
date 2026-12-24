"""Testes offline CPU da frente suffix-only Dory2 (sem GPU, pesos ou torch obrigatório)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lib.dory2_suffix import (
    ADAPTER_SCHEMA_VERSION,
    IGNORE_INDEX,
    CacheMismatchError,
    Dory2SuffixConfig,
    MemoryProbe,
    SuffixValidationError,
    TinyNumpyDory2,
    build_cache_identity,
    build_dry_run_plan,
    encode_suffix_dataset,
    estimate_chunked_ce_memory_bytes,
    estimate_suffix_lora_params,
    is_suffix_checkpoint_key,
    load_prefix_cache_npz,
    numpy_chunked_cross_entropy,
    numpy_full_cross_entropy,
    prepare_cache_entries_from_encoded,
    restore_numpy_lora_adapter,
    run_two_phase_pipeline,
    save_numpy_lora_adapter,
    suffix_logprobs_interface,
    suffix_preflight,
    torch_chunked_cross_entropy,
    write_prefix_cache_npz,
)
from lib.dory2_train import (
    IGNORE_INDEX as TRAIN_IGNORE_INDEX,
    SFTTrainingRecord,
    SimpleHashTokenizer,
    check_vram_fits_initialization,
    collate_microbatch,
    encode_sft_example,
)
from scripts import dory2_suffix as cli


def _write_train_jsonl(path: Path, n: int = 3) -> Path:
    rows = [
        {"task_id": f"task-{i}", "prompt": f"pergunta {i}", "completion": f"<think>r{i}</think>resposta {i}"}
        for i in range(n)
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _cfg(tmp_path: Path, data: Path, **kw: object) -> Dory2SuffixConfig:
    vals = {
        "data_path": str(data),
        "output_dir": str(tmp_path / "out"),
        "cache_dir": str(tmp_path / "cache"),
        "max_seq_len": 96,
        "strict_preflight": False,
    }
    vals.update(kw)
    return Dory2SuffixConfig(**vals)  # type: ignore[arg-type]


def _mask_labels() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 11, 11]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=np.int64)
    labels = np.array(
        [[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, 6], [IGNORE_INDEX, IGNORE_INDEX, 3, 4, 11, IGNORE_INDEX]],
        dtype=np.int64,
    )
    return ids, mask, labels


def test_two_phase_numpy_double_exact_logits_loss_and_lora_gradients() -> None:
    ids, mask, labels = _mask_labels()
    model = TinyNumpyDory2()

    # Execução inteira ponta a ponta vs Fase A (`state`) + Fase B (`suffix`).
    end_logits = model.end_to_end(ids, mask, num_loops=2)
    state, cond = model.prefix_forward(ids, mask, num_loops=2)
    two_phase_logits, cache = model.suffix_forward(state, cond)
    np.testing.assert_array_equal(two_phase_logits, end_logits)

    # CE completa vs chunked: mesmo loss causal e mesmo gradiente de hidden, com padding ignorado.
    full_loss, full_grad, _ = numpy_full_cross_entropy(cache["hidden"], model.base["lm_head.weight"], labels)
    chunked_loss, chunked_grad = numpy_chunked_cross_entropy(
        cache["hidden"], model.base["lm_head.weight"], labels, chunk_size=2
    )
    assert chunked_loss == pytest.approx(full_loss, rel=0, abs=1e-13)
    np.testing.assert_allclose(chunked_grad, full_grad, rtol=0, atol=1e-13)

    # Gradientes LoRA da execução 2-fases + CE chunked são equivalentes à referência completa.
    ref_loss, ref_grads = model.suffix_loss_and_lora_grads(state, cond, labels)
    chunked_model_loss, chunked_model_grads = model.suffix_loss_and_lora_grads(state, cond, labels, chunk_size=2)
    assert chunked_model_loss == pytest.approx(ref_loss, rel=0, abs=1e-13)
    for name in ref_grads:
        np.testing.assert_allclose(chunked_model_grads[name], ref_grads[name], rtol=0, atol=1e-13)
        assert np.any(chunked_model_grads[name] != 0.0)

    # Apenas os quatro tensores LoRA do sufixo são treináveis; base, lm_head e norm ficam congelados.
    trainables = model.trainable_parameter_names()
    assert trainables == sorted(model.lora)
    assert all(name.startswith("suffix") and "lora_" in name for name in trainables)
    assert all(not model.trainable_flags[name] for name in model.base)

    # Checagem independente de um gradiente manual por diferença finita central.
    key = "suffix1.lora_A"
    pos = (0, 0)
    original = model.lora[key][pos]
    eps = 1e-6
    model.lora[key][pos] = original + eps
    plus, _ = model.suffix_loss_and_lora_grads(state, cond, labels)
    model.lora[key][pos] = original - eps
    minus, _ = model.suffix_loss_and_lora_grads(state, cond, labels)
    model.lora[key][pos] = original
    numeric = (plus - minus) / (2 * eps)
    assert numeric == pytest.approx(ref_grads[key][pos], rel=1e-5, abs=1e-6)


def test_assistant_only_mask_shift_and_padding_contract() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord(task_id="m1", prompt="calcule", completion="<think>ok</think>resp")
    ex = encode_sft_example(rec, tok, max_seq_len=80, system_prompt="sys")
    assert ex.prompt_tokens > 0
    assert all(x == TRAIN_IGNORE_INDEX for x in ex.labels[: ex.prompt_tokens])
    assert ex.labels[ex.prompt_tokens :] == ex.input_ids[ex.prompt_tokens :]
    assert ex.supervised_tokens == len(ex.labels) - ex.prompt_tokens

    batch = collate_microbatch([ex, ex], pad_token_id=tok.pad_token_id)
    assert batch["attention_mask"][0] == [1] * len(ex.input_ids)
    assert batch["labels"][0][: len(ex.input_ids)] == ex.labels

    # O shift é estritamente posição t -> label t+1; padding permanece com attention_mask=0 e label ignorado.
    _, mask, labels = _mask_labels()
    assert mask[1, 4:] .tolist() == [0, 0]
    assert labels[1, -1] == TRAIN_IGNORE_INDEX
    hidden = np.arange(2 * 6 * 5, dtype=np.float64).reshape(2, 6, 5) / 100.0
    weight = np.arange(13 * 5, dtype=np.float64).reshape(13, 5) / 70.0
    full_loss, full_grad, _ = numpy_full_cross_entropy(hidden, weight, labels)
    chunked_loss, chunked_grad = numpy_chunked_cross_entropy(hidden, weight, labels, chunk_size=1)
    assert chunked_loss == pytest.approx(full_loss, abs=1e-12)
    np.testing.assert_allclose(chunked_grad, full_grad, atol=1e-12)
    # Posições padding fora do shift supervisionado não recebem gradiente.
    assert np.allclose(chunked_grad[1, 4:, :], 0.0)


def test_torch_chunked_cross_entropy_matches_f_cross_entropy_loss_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(17)
    batch, seq_len, hidden_size, vocab = 2, 6, 5, 13
    labels = torch.tensor(
        [[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, 6], [IGNORE_INDEX, IGNORE_INDEX, 2, 7, 8, IGNORE_INDEX]],
        dtype=torch.long,
    )
    hidden_base = torch.randn(batch, seq_len, hidden_size, dtype=torch.float32)
    weight_base = torch.randn(vocab, hidden_size, dtype=torch.float32)

    for chunk_size in (1, 2, 3, 99):
        hidden = hidden_base.clone().requires_grad_()
        weight = weight_base.clone().requires_grad_()
        actual = torch_chunked_cross_entropy(hidden, weight, labels, chunk_size=chunk_size)

        hidden_ref = hidden_base.clone().requires_grad_()
        weight_ref = weight_base.clone().requires_grad_()
        logits_ref = torch.matmul(hidden_ref, weight_ref.t())
        expected = F.cross_entropy(
            logits_ref[:, :-1, :].reshape(-1, vocab),
            labels[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
        )

        assert torch.allclose(actual, expected, rtol=2e-5, atol=2e-6)
        actual.backward()
        expected.backward()
        assert torch.allclose(hidden.grad, hidden_ref.grad, rtol=3e-4, atol=3e-5)
        assert torch.allclose(weight.grad, weight_ref.grad, rtol=3e-4, atol=3e-5)
        assert torch.allclose(hidden.grad[:, -1, :], torch.zeros_like(hidden.grad[:, -1, :]))

    no_supervision = torch.full_like(labels, IGNORE_INDEX)
    with pytest.raises(ValueError, match="nenhum label supervisionado"):
        torch_chunked_cross_entropy(hidden_base, weight_base, no_supervision, chunk_size=2)


def test_suffix_logprobs_interface_matches_torch_reference_and_keeps_api() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(19)
    batch, seq_len, hidden_size, vocab = 2, 6, 5, 13
    labels = torch.tensor(
        [[IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, 6], [IGNORE_INDEX, IGNORE_INDEX, 2, 7, 8, IGNORE_INDEX]],
        dtype=torch.long,
    )
    hidden_base = torch.randn(batch, seq_len, hidden_size, dtype=torch.float32)
    weight_base = torch.randn(vocab, hidden_size, dtype=torch.float32)

    class FixedSuffix:
        def __init__(self, hidden, weight):
            self.hidden = hidden
            self.lm_head = type("Head", (), {"weight": weight})()

        def __call__(self, state_batch, attention_mask, cond):
            return self.hidden

    def run_pair(chunk_size: int):
        hidden = hidden_base.clone().requires_grad_()
        weight = weight_base.clone().requires_grad_()
        module = FixedSuffix(hidden, weight)
        actual = suffix_logprobs_interface(
            torch.zeros(batch, seq_len, hidden_size),
            torch.ones(batch, seq_len, dtype=torch.long),
            None,
            module,
            labels,
            chunk_size=chunk_size,
        )

        hidden_ref = hidden_base.clone().requires_grad_()
        weight_ref = weight_base.clone().requires_grad_()
        logits = torch.matmul(hidden_ref, weight_ref.t())[:, :-1, :]
        shifted = labels[:, 1:]
        chosen = torch.log_softmax(logits, dim=-1).gather(2, shifted.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        expected = torch.zeros_like(chosen)
        expected[shifted != IGNORE_INDEX] = chosen[shifted != IGNORE_INDEX]
        assert actual.shape == expected.shape == (batch, seq_len - 1)
        assert torch.allclose(actual, expected, rtol=2e-5, atol=2e-6)

        actual.sum().backward()
        expected.sum().backward()
        assert torch.allclose(hidden.grad, hidden_ref.grad, rtol=3e-4, atol=3e-5)
        assert torch.allclose(weight.grad, weight_ref.grad, rtol=3e-4, atol=3e-5)

    run_pair(2)
    run_pair(99)


def test_chunked_ce_preflight_counts_two_vocab_matrices_not_stale_third() -> None:
    mem = estimate_chunked_ce_memory_bytes(batch_tokens=3328, chunk_size=3328)
    vocab_matrix = mem["vocab_matrix_fp32_bytes"]
    assert mem["effective_chunk"] == 3328
    assert vocab_matrix / (1024**3) == pytest.approx(1.625)
    assert mem["logits_plus_probs_fp32_bytes"] == 2 * vocab_matrix
    assert mem["transient_bytes"] < 3 * vocab_matrix
    assert mem["total_bytes"] == (
        mem["transient_bytes"]
        + mem["retained_supervised_hidden_bytes"]
        + mem["grad_supervised_hidden_bytes"]
        + mem["output_gradient_hidden_bytes"]
        + mem["retained_indices_bytes"]
    )


def test_suffix_dataset_rejects_structurally_truncated_completion_with_reason(tmp_path: Path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps({"task_id": "bad", "prompt": "pergunta", "completion": "<think>rascunho"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    cfg = _cfg(tmp_path, data, split="all")
    with pytest.raises(SuffixValidationError) as exc_info:
        encode_suffix_dataset(cfg, tokenizer=SimpleHashTokenizer())
    message = str(exc_info.value)
    assert "invalid_completion=1" in message
    assert "truncated_unclosed_think:1" in message


def test_suffix_dataset_fully_discarded_fails_with_breakdown(tmp_path: Path) -> None:
    data = _write_train_jsonl(tmp_path / "train.jsonl", n=1)
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord("task-0", "pergunta 0", "<think>r0</think>resposta 0")
    full = encode_sft_example(rec, tok, max_seq_len=512)
    cfg = _cfg(tmp_path, data, max_seq_len=full.prompt_tokens + 2, split="all")
    with pytest.raises(SuffixValidationError, match="todo o dataset/split foi descartado"):
        encode_suffix_dataset(cfg, tokenizer=tok)


def test_cache_identity_strict_reuse_invalidation_and_corruption(tmp_path: Path) -> None:
    data = _write_train_jsonl(tmp_path / "train.jsonl")
    cfg = _cfg(tmp_path, data)
    examples, _ = encode_suffix_dataset(cfg)
    identity = build_cache_identity(cfg, examples)
    assert identity["backend_gdp"] == "fla"
    assert "model_path" not in identity
    assert "prefix_streaming" not in identity
    assert "checkpoint_fingerprint" in identity
    entries = prepare_cache_entries_from_encoded(examples)
    write_prefix_cache_npz(cfg.cache_dir, identity, entries)
    loaded = load_prefix_cache_npz(cfg.cache_dir, identity)
    assert len(loaded) == len(entries)
    np.testing.assert_array_equal(loaded[0]["labels"], entries[0]["labels"])

    changed_cfg = Dory2SuffixConfig(**{**cfg.__dict__, "num_loops": cfg.num_loops + 1})
    changed_identity = build_cache_identity(changed_cfg, examples)
    with pytest.raises(CacheMismatchError, match="identidade incompatível"):
        load_prefix_cache_npz(cfg.cache_dir, changed_identity)

    changed_examples = list(examples)
    ex0 = changed_examples[0]
    ex0.input_ids = list(ex0.input_ids)
    ex0.input_ids[0] += 1
    changed_identity = build_cache_identity(cfg, changed_examples)
    with pytest.raises(CacheMismatchError):
        load_prefix_cache_npz(cfg.cache_dir, changed_identity)

    first_file = tmp_path / "cache" / json.loads((tmp_path / "cache" / "manifest.json").read_text())["entries"][0]["file"]
    with np.load(first_file) as z:
        corrupted = {k: z[k].copy() for k in z.files}
    corrupted["state"][0, 0] += 1.0
    np.savez(first_file, **corrupted)
    with pytest.raises(CacheMismatchError, match="corrompido"):
        load_prefix_cache_npz(cfg.cache_dir, identity)


def test_phase_a_unload_happens_before_phase_b() -> None:
    events: list[str] = []

    def phase_a() -> str:
        events.append("phase_a")
        return "state-cache"

    def unload() -> None:
        events.append("unload")

    def phase_b(state: object) -> str:
        events.append("phase_b")
        assert state == "state-cache"
        return "adapter"

    result = run_two_phase_pipeline(phase_a, unload, phase_b)
    assert events == ["phase_a", "unload", "phase_b"]
    assert result["transition"]["phase_a_unloaded"] is True
    assert result["transition"]["gc_collect_called"] is True
    assert result["phase_b"] == "adapter"


def test_memory_probe_registers_ram_and_cuda_fields_by_phase() -> None:
    with MemoryProbe("phase_x", "cpu") as probe:
        buf = np.ones((256, 256), dtype=np.float64)
        buf *= 2.0
    result = probe.result()
    assert result["phase"] == "phase_x"
    assert result["ram_peak_bytes"] >= result["ram_start_bytes"] > 0
    assert "ram_delta_bytes" in result
    assert "vram_peak_bytes" in result
    assert result["cuda_measured"] is False


def test_numpy_lora_adapter_save_restore_exact_and_metadata_validation(tmp_path: Path) -> None:
    model = TinyNumpyDory2()
    metadata = {
        "schema": ADAPTER_SCHEMA_VERSION,
        "layer_range": [38, 52],
        "num_loops": 2,
        "model_id": "tiny-double",
        "revision": "test-rev",
        "r": model.rank,
        "alpha": 32,
        "tensor_names": sorted(model.lora),
    }
    path = save_numpy_lora_adapter(tmp_path / "adapter.npz", model.lora, metadata)

    restored_model = TinyNumpyDory2(seed=99)
    assert not np.array_equal(restored_model.lora["suffix1.lora_A"], model.lora["suffix1.lora_A"])
    meta = restore_numpy_lora_adapter(
        restored_model,
        path,
        {"num_loops": 2, "model_id": "tiny-double", "revision": "test-rev", "r": model.rank, "alpha": 32},
    )
    assert meta["layer_range"] == [38, 52]
    for name in model.lora:
        np.testing.assert_array_equal(restored_model.lora[name], model.lora[name])

    with pytest.raises(Exception, match="metadata"):
        restore_numpy_lora_adapter(model, path, {"num_loops": 3, "model_id": "tiny-double", "revision": "test-rev", "r": model.rank, "alpha": 32})


def test_cli_dry_run_default_is_safe_and_documents_real_lan_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _write_train_jsonl(tmp_path / "train.jsonl")
    out = tmp_path / "out"
    rc = cli.main(["--data", str(data), "--output-dir", str(out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry_run"
    assert payload["cache_identity_sha256"]
    assert payload["preflight"]["full_bf16_initialization_blocked"] is True
    for mode in ("phase_a", "phase_b", "all"):
        assert "--execute" in payload["real_lan_commands"][mode]
        assert "--model-path" in payload["real_lan_commands"][mode]
    assert not (out / "prefix_cache" / "manifest.json").exists()

    proc = subprocess.run([sys.executable, "-m", "scripts.dory2_suffix", "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
    assert "--mode" in proc.stdout and "--execute" in proc.stdout


def test_bf16_full_model_block_is_preserved_and_suffix_preflight_is_separate(tmp_path: Path) -> None:
    fits, msg = check_vram_fits_initialization(8.0, "bfloat16")
    assert fits is False
    assert "insuficiente" in msg
    data = _write_train_jsonl(tmp_path / "train.jsonl")
    cfg = _cfg(tmp_path, data)
    preflight = suffix_preflight(cfg, num_examples=3)
    assert preflight["full_bf16_initialization_blocked"] is True
    assert preflight["fits_phase_a"] is True
    assert preflight["fits_phase_b"] is True
    assert preflight["backend_gdp"] == "fla"
    assert preflight["lora_params_estimate"] == estimate_suffix_lora_params(cfg)
    assert preflight["ce_chunk_estimated_gib"] > 0
    assert preflight["configured_memory_gb"] == {"vram": 8.0, "ram": 24.0}
    assert preflight["hardware_targets"]["rtx5060ti-24gb"]["ram_gb"] == 24.0
    assert preflight["hardware_targets"]["rtx4060-32gb"]["ram_gb"] == 32.0
    args = cli.build_parser().parse_args(["--data", str(data), "--hardware-profile", "rtx4060-32gb"])
    cli_cfg = cli.config_from_args(args)
    assert cli_cfg.ram_gb == 32.0 and cli_cfg.vram_gb == 8.0
    plan = build_dry_run_plan(cfg)
    assert plan["architecture_contract"]["causal_loss"].endswith("ignore_index=-100")


def test_rev2_backend_validation_and_suffix_checkpoint_key_selection(tmp_path: Path) -> None:
    data = _write_train_jsonl(tmp_path / "train.jsonl")
    with pytest.raises(SuffixValidationError, match="backend_gdp"):
        _cfg(tmp_path, data, dtype="float32", backend_gdp="fla").validate()
    with pytest.raises(SuffixValidationError, match="backend_gdp"):
        _cfg(tmp_path, data, backend_gdp="cudnn").validate()

    assert is_suffix_checkpoint_key("model.layers.38.mixer.q_proj.weight")
    assert is_suffix_checkpoint_key("model.layers.51.mixer.down_proj.weight")
    assert is_suffix_checkpoint_key("model.norm_f.weight")
    assert is_suffix_checkpoint_key("lm_head.weight")
    assert not is_suffix_checkpoint_key("model.layers.37.mixer.q_proj.weight")
    assert not is_suffix_checkpoint_key("model.embed_tokens.weight")
    assert not is_suffix_checkpoint_key("model.loop_conditioner.weight")
