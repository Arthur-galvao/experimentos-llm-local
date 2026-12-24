"""Testes pytest em CPU para lib/dory2_train.py e scripts/dory2_train.py (sem GPU e sem pesos)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
    SFTCompletionValidationError,
    SFTTrainingRecord,
    SimpleHashTokenizer,
    _DryRunLoRAModel,
    _DryRunOptimizer,
    _DryRunScalarParam,
    build_nemo_automodel_recipe_template,
    check_vram_fits_initialization,
    collate_microbatch,
    cosine_lr_multiplier,
    encode_dataset,
    encode_sft_example,
    estimate_lora_trainable_params,
    estimate_vram_budget,
    extract_lora_adapter_state,
    extract_or_compute_loss,
    find_latest_checkpoint,
    format_dory2_assistant_completion,
    format_dory2_prompt_prefix,
    im_end_token_id,
    load_real_dory2_model_and_tokenizer,
    load_training_jsonl,
    run_training,
    save_trainer_checkpoint,
    split_train_val,
    train_model_loop,
    verify_base_frozen_and_lora_trainable,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _sample_rows(n: int = 6) -> list[dict]:
    return [
        {
            "task_id": f"task-{i:03d}",
            "prompt": f"Compute {i} * {i + 1} in Python." + (" extra" * (i % 3)),
            "completion": f"<think>\nMultiply {i} by {i + 1}.\n</think>\n```python\nprint({i * (i + 1)})\n```",
        }
        for i in range(1, n + 1)
    ]


def test_load_training_jsonl_valid_and_rejects_bad_schema(tmp_path: Path) -> None:
    p = _write_jsonl(tmp_path / "train.jsonl", _sample_rows(4))
    records, stats = load_training_jsonl(p)
    assert len(records) == 4
    assert stats["with_think_tags"] == 4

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


def test_chat_formatting_and_assistant_only_mask() -> None:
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

    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord("m1", "Solve 17 * 23.", "<think>\n391\n</think>\n391")
    ex = encode_sft_example(rec, tok, max_seq_len=256)
    p_len = ex.prompt_tokens
    assert all(lbl == IGNORE_INDEX for lbl in ex.labels[:p_len])
    assert ex.labels[p_len:] == ex.input_ids[p_len:]
    assert tok.eos_token_id in ex.labels[p_len:]

    kept, enc_stats = encode_dataset([rec], tok, max_seq_len=p_len)
    assert kept == []
    assert enc_stats["skipped_zero_supervised"] == 1


@pytest.mark.parametrize(
    ("completion", "reason"),
    [
        ("<think>rascunho", "truncated_unclosed_think"),
        ("<think>texto</think>", "missing_final_answer"),
        (f"<think>texto</think>{IM_END}", "missing_final_answer"),
    ],
)
def test_structurally_truncated_completion_is_rejected_before_terminator(
    completion: str, reason: str
) -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord("bad", "prompt", completion)
    with pytest.raises(SFTCompletionValidationError) as exc_info:
        encode_sft_example(rec, tok, max_seq_len=512)
    assert exc_info.value.reason == reason

    kept, stats = encode_dataset([rec], tok, max_seq_len=512)
    assert kept == []
    assert stats["input_records"] == 1
    assert stats["encoded"] == 0
    assert stats["skipped_invalid_completion"] == 1
    assert stats["invalid_completion_reasons"] == {reason: 1}
    assert stats["discarded_total"] == 1


def test_terminator_only_completion_is_rejected_before_adding_another_terminator() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord("only-end", "prompt", IM_END)
    with pytest.raises(SFTCompletionValidationError) as exc_info:
        encode_sft_example(rec, tok, max_seq_len=512)
    assert exc_info.value.reason == "empty_completion"

    class TextEosTokenizer(SimpleHashTokenizer):
        eos_token = "<|eos|>"

    eos_rec = SFTTrainingRecord("only-eos-after-think", "prompt", "<think>x</think><|eos|>")
    with pytest.raises(SFTCompletionValidationError) as eos_exc:
        encode_sft_example(eos_rec, TextEosTokenizer(), max_seq_len=512)
    assert eos_exc.value.reason == "missing_final_answer"


def test_valid_completion_shapes_without_think_empty_think_and_literal_tags_are_preserved() -> None:
    tok = SimpleHashTokenizer()
    valid_completions = [
        "print(1)",
        "<think></think>print(1)",
        'print("<think>")\nprint("</think>")',
        '<think>r</think>print("<think></think>")',
    ]
    records = [
        SFTTrainingRecord(f"valid-{idx}", "prompt", completion)
        for idx, completion in enumerate(valid_completions)
    ]
    examples, stats = encode_dataset(records, tok, max_seq_len=512)
    assert len(examples) == len(valid_completions)
    assert stats["discarded_total"] == 0
    assert stats["skipped_invalid_completion"] == 0
    assert all(ex.supervised_tokens > 0 for ex in examples)
    assert all(ex.final_terminator_index is not None for ex in examples)

    normalized = encode_sft_example(
        SFTTrainingRecord("normalized-no-think", "prompt", "print(1)"),
        tok,
        max_seq_len=512,
        normalize_missing_think=True,
    )
    completion_ids = normalized.input_ids[normalized.prompt_tokens :]
    empty_think_ids = tok.encode("<think></think>", add_special_tokens=False)
    assert completion_ids[: len(empty_think_ids)] == empty_think_ids


def test_im_end_token_id_never_confuses_unk_with_im_end() -> None:
    class UnkForImEndTokenizer(SimpleHashTokenizer):
        unk_token_id = 77

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == IM_END:
                return [self.unk_token_id]
            return super().encode(text, add_special_tokens=add_special_tokens)

    assert im_end_token_id(UnkForImEndTokenizer()) is None
    assert im_end_token_id(SimpleHashTokenizer()) == 11


def test_truncated_think_is_discarded_not_partially_supervised() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord(
        "trunc-think",
        "Solve 17 * 23.",
        "<think>\n17*20=340, 17*3=51, total 391.\n</think>391",
    )
    full = encode_sft_example(rec, tok, max_seq_len=512)
    assert full.truncated is False
    assert tok.eos_token_id in full.labels[full.prompt_tokens :]

    # Mantém tokens do assistente, mas corta antes de </think>, resposta e terminador.
    partial_limit = full.prompt_tokens + 2
    partial = encode_sft_example(rec, tok, max_seq_len=partial_limit)
    assert partial.truncated is True
    assert partial.supervised_tokens > 0
    assert tok.eos_token_id not in partial.labels[partial.prompt_tokens :]

    kept, stats = encode_dataset([rec], tok, max_seq_len=partial_limit)
    assert kept == []
    assert stats["input_records"] == 1
    assert stats["encoded"] == 0
    assert stats["truncated"] == 1
    assert stats["skipped_truncated_incomplete"] == 1
    assert stats["skipped_zero_supervised"] == 0
    assert stats["discarded_total"] == 1

    complete_limit = len(full.input_ids)
    kept_complete, complete_stats = encode_dataset([rec], tok, max_seq_len=complete_limit)
    assert len(kept_complete) == 1
    assert complete_stats["discarded_total"] == 0
    assert complete_stats["kept_truncated"] == 0
    assert tok.eos_token_id in kept_complete[0].labels[kept_complete[0].prompt_tokens :]


def test_quoted_terminator_inside_reasoning_does_not_close_truncated_response() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord(
        "quoted-end",
        "prompt",
        "<think>cite <|im_end|> mas continue raciocinando</think>resposta final",
    )
    full = encode_sft_example(rec, tok, max_seq_len=512)
    assert full.final_terminator_index is not None

    supervised = list(enumerate(full.labels[full.prompt_tokens :], start=full.prompt_tokens))
    quoted_positions = [
        idx for idx, token_id in supervised if token_id == tok.eos_token_id and idx < full.final_terminator_index
    ]
    assert quoted_positions
    cut_after_quote = quoted_positions[-1] + 1
    partial = encode_sft_example(rec, tok, max_seq_len=cut_after_quote)
    assert partial.truncated is True
    assert tok.eos_token_id in partial.labels[partial.prompt_tokens :]

    kept, stats = encode_dataset([rec], tok, max_seq_len=cut_after_quote)
    assert kept == []
    assert stats["skipped_truncated_incomplete"] == 1
    assert stats["discarded_total"] == 1


def test_truncated_after_terminator_is_kept_without_partial_supervision() -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord("edge", "prompt", "<think>reasoning</think>answer")
    full = encode_sft_example(rec, tok, max_seq_len=512)

    # O token final é apenas a quebra de linha após `<|im_end|>`; sem ele a resposta e o
    # terminador supervisionados continuam completos.
    boundary_limit = len(full.input_ids) - 1
    boundary = encode_sft_example(rec, tok, max_seq_len=boundary_limit)
    assert boundary.truncated is True
    assert tok.eos_token_id in boundary.labels[boundary.prompt_tokens :]
    kept, stats = encode_dataset([rec], tok, max_seq_len=boundary_limit)
    assert len(kept) == 1
    assert stats["encoded"] == 1
    assert stats["truncated"] == 1
    assert stats["kept_truncated"] == 1
    assert stats["skipped_truncated_incomplete"] == 0
    assert stats["discarded_total"] == 0

    # Um token a menos corta o próprio `<|im_end|>`/EOS; isso continua sendo descarte.
    before_terminator = len(full.input_ids) - 2
    kept_incomplete, incomplete_stats = encode_dataset([rec], tok, max_seq_len=before_terminator)
    assert kept_incomplete == []
    assert incomplete_stats["skipped_truncated_incomplete"] == 1
    assert incomplete_stats["discarded_total"] == 1


def test_im_end_closes_turn_even_when_distinct_eos_is_truncated_afterward() -> None:
    class DistinctEosTokenizer(SimpleHashTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.eos_token_id = 999

    tok = DistinctEosTokenizer()
    rec = SFTTrainingRecord("edge-distinct-eos", "prompt", "<think>reasoning</think>answer")
    full = encode_sft_example(rec, tok, max_seq_len=512)
    assert full.input_ids[-1] == 999
    assert full.final_terminator_index == len(full.input_ids) - 3  # antes de newline + EOS

    # Corta somente newline/EOS depois de `<|im_end|>`; o turno já está fechado.
    limit_after_im_end = len(full.input_ids) - 2
    kept, stats = encode_dataset([rec], tok, max_seq_len=limit_after_im_end)
    assert len(kept) == 1
    assert kept[0].input_ids[-1] == 11
    assert stats["kept_truncated"] == 1
    assert stats["discarded_total"] == 0


def test_collate_microbatch_pads_ids_mask_and_labels() -> None:
    tok = SimpleHashTokenizer()
    e1 = encode_sft_example(SFTTrainingRecord("a", "short", "<think>x</think>1"), tok, max_seq_len=128)
    e2 = encode_sft_example(
        SFTTrainingRecord("b", "much longer prompt with many extra tokens here", "<think>yy</think>22"),
        tok,
        max_seq_len=128,
    )
    assert len(e1.input_ids) < len(e2.input_ids)
    batch = collate_microbatch([e1, e2], pad_token_id=11)
    assert batch["batch_size"] == 2
    assert batch["seq_len"] == len(e2.input_ids)
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1]) == batch["seq_len"]
    pad_n = len(e2.input_ids) - len(e1.input_ids)
    assert batch["input_ids"][0][-pad_n:] == [11] * pad_n
    assert batch["attention_mask"][0][-pad_n:] == [0] * pad_n
    assert batch["labels"][0][-pad_n:] == [IGNORE_INDEX] * pad_n


def test_contract_model_output_loss_and_logits_fallback() -> None:
    # 1. CausalLMOutputWithPast-like object with .loss (Dory2ForCausalLM default with labels)
    out_obj = SimpleNamespace(loss=1.25, logits="unused")
    assert extract_or_compute_loss(out_obj, labels=[[1, 2]]) == 1.25

    # 2. Dict with loss
    assert extract_or_compute_loss({"loss": 0.75, "logits": None}, labels=[[1, 2]]) == 0.75

    # 3. Logits-only fallback (loss=None) via pure-Python shifted CE loss_fn
    def _shifted_ce_py(logits: list[list[list[float]]], labels: list[list[int]]) -> float:
        losses = []
        for row_logits, row_labels in zip(logits, labels):
            for lg, target in zip(row_logits[:-1], row_labels[1:]):
                if target == IGNORE_INDEX:
                    continue
                m = max(lg)
                exps = [math.exp(v - m) for v in lg]
                probs = [e / sum(exps) for e in exps]
                losses.append(-math.log(max(probs[target], 1e-12)))
        return sum(losses) / len(losses)

    logits_only = SimpleNamespace(loss=None, logits=[[[0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    labels = [[IGNORE_INDEX, 1, 0]]
    computed = extract_or_compute_loss(logits_only, labels, loss_fn=_shifted_ce_py)
    assert computed > 0.0 and math.isfinite(computed)

    # 4. Neither loss nor logits raises
    with pytest.raises(RuntimeError, match="nao contem 'loss' nem 'logits'"):
        extract_or_compute_loss(SimpleNamespace(loss=None, logits=None), labels)


def test_contract_base_frozen_and_lora_only_checkpoint(tmp_path: Path) -> None:
    model = _DryRunLoRAModel(seed=7)
    counts = verify_base_frozen_and_lora_trainable(model)
    assert counts["trainable_lora_tensors"] == 2
    assert counts["frozen_base_tensors"] == 2

    # Only lora_* keys are extracted and saved (NEVER base weights like q_proj.weight or lm_head.weight)
    adapter = extract_lora_adapter_state(model)
    assert all("lora_" in k for k in adapter)
    assert "lm_head.weight" not in adapter
    assert "model.layers.0.mixer.q_proj.weight" not in adapter

    cfg = Dory2TrainConfig(data_path=str(tmp_path / "x.jsonl"), output_dir=str(tmp_path / "out"))
    ckpt = save_trainer_checkpoint(
        tmp_path / "out",
        step=1,
        epoch=1,
        next_group_idx=1,
        best_val_loss=None,
        cfg=cfg,
        model=model,
    )
    saved_state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    assert all("lora_" in k for k in saved_state["saved_lora_keys"])
    assert "lm_head.weight" not in saved_state["saved_lora_keys"]

    # Unfreezing a base weight MUST violate the contract
    model._params["lm_head.weight"].requires_grad = True
    with pytest.raises(RuntimeError, match="descongelados"):
        verify_base_frozen_and_lora_trainable(model)


def test_contract_loader_respects_revision_vram_preflight_and_freeze(tmp_path: Path) -> None:
    calls: dict[str, dict] = {}

    def _make_fake_deps(vram_gib: float, freeze_base: bool = True):
        class _FakeTorch:
            bfloat16 = "bf16"
            float32 = "fp32"

            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def current_device() -> int:
                    return 0

                @staticmethod
                def get_device_properties(idx: int):
                    return SimpleNamespace(total_memory=int(vram_gib * (1024**3)))

            @staticmethod
            def device(kind: str, idx: int) -> str:
                return f"{kind}:{idx}"

        class _FakeTok:
            pad_token_id = 11

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                calls["tokenizer"] = {"model_id": model_id, **kwargs}
                return cls()

        class _FakeModel:
            def __init__(self) -> None:
                self.config = SimpleNamespace(n_recurrent_loops=4, use_cache=True)
                self._params = {
                    "model.layers.0.mixer.q_proj.weight": _DryRunScalarParam(1.0, requires_grad=not freeze_base),
                    "model.layers.0.mixer.q_proj.lora_A.weight": _DryRunScalarParam(0.1, requires_grad=True),
                    "model.layers.0.mixer.q_proj.lora_B.weight": _DryRunScalarParam(0.0, requires_grad=True),
                }
                self.moved_to = None

            def named_parameters(self):
                return list(self._params.items())

            def to(self, dev: str):
                self.moved_to = dev
                return self

        class _FakeAutoModel:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                calls["model"] = {"model_id": model_id, **kwargs}
                return _FakeModel()

        def _fake_apply_lora(model, peft_cfg) -> int:
            calls["peft"] = peft_cfg
            return 2

        return {
            "torch": _FakeTorch,
            "AutoTokenizer": _FakeTok,
            "NeMoAutoModelForCausalLM": _FakeAutoModel,
            "PeftConfig": lambda **kw: kw,
            "apply_lora_to_linear_modules": _fake_apply_lora,
            "BackendConfig": lambda **kw: kw,
        }

    cfg = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        revision=DORY2_HF_REVISION,
        num_loops=2,
        checkpoint_group_size=2,
    )

    # 1. 8 GB GPU MUST fail BEFORE from_pretrained is even called
    calls.clear()
    with pytest.raises(RuntimeError, match="insuficiente para materializar"):
        load_real_dory2_model_and_tokenizer(cfg, deps=_make_fake_deps(8.0))
    assert "model" not in calls

    # 2. 16 GB GPU passes preflight, forwards exact revision, sets num_loops & use_cache=False, verifies freeze
    calls.clear()
    model, _ = load_real_dory2_model_and_tokenizer(cfg, deps=_make_fake_deps(16.0, freeze_base=True))
    assert calls["tokenizer"]["revision"] == DORY2_HF_REVISION
    assert calls["model"]["revision"] == DORY2_HF_REVISION
    assert calls["model"]["checkpoint_group_size"] == 2
    assert model.config.n_recurrent_loops == 2
    assert model.config.use_cache is False
    assert model.moved_to == "cuda:0"
    assert not calls["peft"].get("exclude_modules")
    assert "mixer.up_proj" in calls["peft"]["target_modules"]
    assert "up_proj" not in calls["peft"]["target_modules"]

    # 3. If base wasn't frozen, loader fails loudly
    with pytest.raises(RuntimeError, match="descongelados"):
        load_real_dory2_model_and_tokenizer(cfg, deps=_make_fake_deps(16.0, freeze_base=False))

    invalid_peft_cfg = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        target_modules=("mixer.up_proj",),
        exclude_modules=("lm_head",),
    )
    with pytest.raises(ValueError, match="exclude_modules personalizados"):
        load_real_dory2_model_and_tokenizer(invalid_peft_cfg, deps=_make_fake_deps(16.0, freeze_base=True))


def test_loop_microbatch_partial_last_group_and_num_loops(tmp_path: Path) -> None:
    tok = SimpleHashTokenizer()
    recs = [SFTTrainingRecord(f"t{i}", f"prompt {i}", f"<think>r{i}</think>ans {i}") for i in range(5)]
    examples, _ = encode_dataset(recs, tok, max_seq_len=128)

    # 5 examples, micro_batch_size=2 -> 3 microbatches (sizes 2, 2, 1)
    # grad_accum_steps=2 -> 2 optimizer step groups: group0 has 2 mbs (sizes 2,2), group1 has 1 partial mb (size 1)
    cfg = Dory2TrainConfig(
        data_path=str(tmp_path / "x.jsonl"),
        output_dir=str(tmp_path / "out"),
        micro_batch_size=2,
        grad_accum_steps=2,
        epochs=1,
        num_loops=3,
        use_loop_schedule=True,
        val_every_steps=10,
        save_every_steps=10,
    )
    model = _DryRunLoRAModel(seed=11)
    opt = _DryRunOptimizer([p for _, p in model.named_parameters() if p.requires_grad], lr=cfg.lr)
    group_scales: list[int] = []

    def _backward(loss_bundle, group_size: int) -> float:
        group_scales.append(group_size)
        loss_val, a, b, err = loss_bundle
        a.grad += (2.0 * err * b.value) / group_size
        b.grad += (2.0 * err * a.value) / group_size
        return float(loss_val) / group_size

    res = train_model_loop(
        cfg,
        model=model,
        optimizer=opt,
        train_examples=examples,
        val_examples=[],
        resume_ckpt=None,
        tensorize_batch=lambda b: (b["input_ids"], b["attention_mask"], b["labels"]),
        backward_step=_backward,
        optimizer_step=lambda o, lr, gn: o.step(lr, gn),
        eval_microbatch_loss=lambda m, b: 0.0,
        mode_label="unit_test",
    )
    # Both full group AND trailing partial group MUST execute (no dropped data)
    assert res["steps_executed"] == 2
    assert sorted(res["seen_task_ids"]) == sorted(r.task_id for r in recs)
    assert [c["batch_size"] for c in model.recorded_calls] == [2, 2, 1]
    assert group_scales == [2, 2, 1]
    assert all(c["use_cache"] is False for c in model.recorded_calls)
    assert all(1 <= c["num_loops"] <= 3 for c in model.recorded_calls)


def test_resume_continues_data_cursor_and_respects_max_steps(tmp_path: Path) -> None:
    data_path = _write_jsonl(tmp_path / "train.jsonl", _sample_rows(6))
    out_dir = tmp_path / "resume_out"

    # Run 1: train 2 steps on 6 examples (no val split so all 6 are in train)
    cfg1 = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(out_dir),
        val_ratio=0.0,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=2,
        save_every_steps=1,
        val_every_steps=10,
        seed=42,
        dry_run=True,
    )
    s1 = run_training(cfg1)
    assert s1["training"]["end_step"] == 2
    seen1 = s1["training"]["seen_task_ids"]
    assert len(seen1) == 2

    # Run 2: resume to max_steps=4 -> must see 2 NEW examples, NOT repeat seen1!
    cfg2 = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(out_dir),
        val_ratio=0.0,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=4,
        save_every_steps=1,
        val_every_steps=10,
        seed=42,
        resume="auto",
        dry_run=True,
    )
    s2 = run_training(cfg2)
    assert s2["training"]["start_step"] == 2
    assert s2["training"]["end_step"] == 4
    assert s2["training"]["steps_executed"] == 2
    seen2 = s2["training"]["seen_task_ids"]
    assert len(seen2) == 2
    assert set(seen1).isdisjoint(set(seen2))

    # Run 3: resume again with same max_steps=4 -> 0 steps executed!
    s3 = run_training(cfg2)
    assert s3["training"]["start_step"] == 4
    assert s3["training"]["end_step"] == 4
    assert s3["training"]["steps_executed"] == 0
    assert s3["training"]["seen_task_ids"] == []


def test_run_training_uses_structural_completion_filter(tmp_path: Path) -> None:
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"task_id": "bad", "prompt": "pergunta", "completion": "<think>rascunho"}],
    )
    cfg = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(tmp_path / "out"),
        val_ratio=0.0,
        dry_run=True,
    )
    with pytest.raises(ValueError) as exc_info:
        run_training(cfg)
    message = str(exc_info.value)
    assert "invalid_completion=1" in message
    assert "truncated_unclosed_think:1" in message


def test_run_training_fails_loudly_when_entire_train_split_is_discarded(tmp_path: Path) -> None:
    tok = SimpleHashTokenizer()
    rec = SFTTrainingRecord(
        "only-row",
        "pergunta com alguns tokens",
        "<think>raciocínio longo que não cabe</think>resposta",
    )
    full = encode_sft_example(rec, tok, max_seq_len=512)
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"task_id": rec.task_id, "prompt": rec.prompt, "completion": rec.completion}],
    )
    cfg = Dory2TrainConfig(
        data_path=str(data_path),
        output_dir=str(tmp_path / "out"),
        val_ratio=0.0,
        max_seq_len=full.prompt_tokens + 2,
        dry_run=True,
    )
    with pytest.raises(ValueError, match="truncated_incomplete=1"):
        run_training(cfg)


def test_lora_targets_use_mixer_suffixes_and_official_layer_counts() -> None:
    cfg = Dory2TrainConfig(data_path="x.jsonl", lora_r=16)
    targets = cfg.resolved_target_modules()
    assert "mixer.up_proj" in targets
    assert "mixer.down_proj" in targets
    assert "up_proj" not in targets
    assert "down_proj" not in targets
    assert estimate_lora_trainable_params(cfg) == 25_329_664

    legacy = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("up_proj", "down_proj"),
    )
    dotted = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("mixer.up_proj", "mixer.down_proj"),
    )
    loop_only = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("loop_conditioning.up_proj", "loop_conditioning.down_proj"),
    )
    assert legacy.resolved_target_modules() == ("up_proj", "down_proj")
    assert estimate_lora_trainable_params(legacy) == 15_351_808
    assert estimate_lora_trainable_params(dotted) == 11_304_960
    assert estimate_lora_trainable_params(loop_only) == 4_046_848


def test_peft_target_exclude_validation_matrix() -> None:
    from lib.dory2_train import DEFAULT_EXCLUDE_MODULES
    from scripts.dory2_train import build_parser, config_from_args

    # Default config, empty/None excludes, legacy redundant preset default, and standalone target_modules all work
    Dory2TrainConfig(data_path="x.jsonl").validate()
    Dory2TrainConfig(data_path="x.jsonl", exclude_modules=()).validate()
    Dory2TrainConfig(data_path="x.jsonl", exclude_modules=None).validate()
    Dory2TrainConfig(data_path="x.jsonl", exclude_modules=DEFAULT_EXCLUDE_MODULES).validate()
    Dory2TrainConfig(data_path="x.jsonl", target_modules=("mixer.up_proj",)).validate()
    Dory2TrainConfig(data_path="x.jsonl", target_modules=("mixer.up_proj",), exclude_modules=None).validate()

    # Combining explicit target_modules with legacy DEFAULT_EXCLUDE_MODULES is rejected
    explicit_with_legacy = Dory2TrainConfig(
        data_path="x.jsonl",
        target_modules=("mixer.up_proj",),
        exclude_modules=DEFAULT_EXCLUDE_MODULES,
    )
    with pytest.raises(ValueError, match="target_modules explicitos"):
        explicit_with_legacy.validate()
    with pytest.raises(ValueError, match="target_modules explicitos"):
        build_nemo_automodel_recipe_template(explicit_with_legacy)

    # Custom exclude_modules are never silently dropped
    custom_excludes = ("lm_head",)
    with pytest.raises(ValueError, match="exclude_modules personalizados"):
        Dory2TrainConfig(data_path="x.jsonl", exclude_modules=custom_excludes).validate()
    with pytest.raises(ValueError, match="exclude_modules personalizados"):
        Dory2TrainConfig(
            data_path="x.jsonl",
            target_modules=("mixer.up_proj",),
            exclude_modules=custom_excludes,
        ).validate()

    # CLI --target-modules works standalone without any --exclude-modules option
    cli_args = build_parser().parse_args(["--data", "x.jsonl", "--target-modules", "mixer.up_proj"])
    assert not hasattr(cli_args, "exclude_modules")
    config_from_args(cli_args).validate()


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("val_every_steps", "val_every_steps deve ser >= 1"),
        ("save_every_steps", "save_every_steps deve ser >= 1"),
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_train_config_rejects_nonpositive_step_intervals(field: str, message: str, value: int) -> None:
    kwargs = {"data_path": "x.jsonl", field: value}
    with pytest.raises(ValueError, match=message):
        Dory2TrainConfig(**kwargs).validate()


def test_lora_wildcard_and_exact_targets_have_finite_validation() -> None:
    all_mixers = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("*.mixer.*",),
    )
    assert estimate_lora_trainable_params(all_mixers) == 27_731_968

    all_proj = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("*_proj",),
    )
    assert estimate_lora_trainable_params(all_proj) == 31_778_816

    dotted_wildcard = Dory2TrainConfig(
        data_path="x.jsonl",
        lora_r=16,
        target_modules=("*.mixer.up_proj", "*.mixer.down_proj"),
    )
    assert estimate_lora_trainable_params(dotted_wildcard) == 11_304_960

    for bad_target in (
        "*.layers.*.mixer.up_proj",
        "model.layers.0.mixer.up_proj",
        "lm_head",
        "mixer.gate_proj",
        "mixer.?_proj",
        "mixer.[qk]_proj",
        "mixer.up_proj[0]",
        "unknown_proj",
    ):
        bad_cfg = Dory2TrainConfig(data_path="x.jsonl", target_modules=(bad_target,))
        with pytest.raises(ValueError, match="estim"):
            bad_cfg.validate()
        with pytest.raises(ValueError, match="estim"):
            estimate_lora_trainable_params(bad_cfg)


def test_config_vram_template_and_cli(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NAO e suportado"):
        Dory2TrainConfig(data_path="x.jsonl", quantization="4bit").validate()

    fits_8, _ = check_vram_fits_initialization(8.0, "bfloat16")
    fits_16, _ = check_vram_fits_initialization(16.0, "bfloat16")
    assert fits_8 is False and fits_16 is True

    cfg8 = Dory2TrainConfig(data_path="x.jsonl", vram_gb=8.0)
    b8 = estimate_vram_budget(cfg8)
    assert b8["fits_initialization"] is False
    assert b8["fits_single_gpu"] is False
    assert pytest.approx(b8["base_weights_gib"], rel=1e-2) == round(DORY2_BF16_WEIGHT_GIB, 3)
    assert estimate_lora_trainable_params(cfg8) > 0

    tpl = build_nemo_automodel_recipe_template(cfg8)
    assert tpl["template_status"].startswith("REFERENCE_ONLY")
    assert tpl["model"]["pretrained_model_name_or_path"] == DORY2_MODEL_ID
    assert tpl["model"]["revision"] == DORY2_HF_REVISION
    assert tpl["dory2_train_metadata"]["nemo_automodel_revision"] == NEMO_AUTOMODEL_REVISION
    assert "exclude_modules" not in tpl["peft"]
    assert "mixer.up_proj" in tpl["peft"]["target_modules"]
    assert "up_proj" not in tpl["peft"]["target_modules"]

    repo_yaml = Path(__file__).resolve().parent.parent / "configs" / "dory2_train.yaml"
    loaded = yaml.safe_load(repo_yaml.read_text(encoding="utf-8"))
    assert loaded["template_status"].startswith("REFERENCE_ONLY")
    assert "exclude_modules" not in loaded["peft"]
    assert "mixer.up_proj" in loaded["peft"]["target_modules"]
    assert "up_proj" not in loaded["peft"]["target_modules"]

    assert cosine_lr_multiplier(0, 10, warmup_steps=0, min_ratio=0.0) == pytest.approx(1.0)
    assert cosine_lr_multiplier(10, 10, warmup_steps=0, min_ratio=0.0) == pytest.approx(0.0)

    tr, va = split_train_val([SFTTrainingRecord(f"t{i}", "p", "<think>a</think>b") for i in range(10)], 0.2, 7)
    assert len(tr) == 8 and len(va) == 2

    # Subprocess CLI smoke test
    repo_root = Path(__file__).resolve().parent.parent
    data_path = _write_jsonl(tmp_path / "cli.jsonl", _sample_rows(5))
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
            "--micro-batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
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
    assert find_latest_checkpoint(out_dir).name == "step-000002"

    proc_4bit = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_train", "--data", str(data_path), "--quantization", "4bit", "--dry-run"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_4bit.returncode == 2
    assert "NAO e suportado" in proc_4bit.stderr
