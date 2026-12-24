"""Dory2.0-4B SFT LoRA training core via official NVIDIA NeMo AutoModel.

Official references verified:
- Model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (rev d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)
- Upstream trainer/model: NVIDIA-NeMo/Automodel (rev 5ce6040c0b56a48999b97042c4f4cc0f5de63b41)
  `nemo_automodel.components.models.dory2.Dory2ForCausalLM`

Important facts:
- Dory2.0 is a custom NeMo AutoModel architecture (`model_type="dory2"`), NOT in Hugging Face
  `transformers` `AutoModelForCausalLM` and has no remote code (`modeling_dory2.py`).
- 4-bit BitsAndBytes QLoRA is NOT natively supported for custom NeMo AutoModel models
  (`model_init.py` falls back to HF AutoModel when `quantization_config` is passed, which fails).
- BF16 weights alone are 8,232,405,632 bytes (~7.67 GiB), so single-GPU 8 GB VRAM training
  without CPU offload or multi-GPU sharding is physically infeasible.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import yaml

# Official Hugging Face checkpoint & upstream NeMo AutoModel references
DORY2_MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_HF_REVISION = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
NEMO_AUTOMODEL_REPO = "https://github.com/NVIDIA-NeMo/Automodel"
NEMO_AUTOMODEL_REVISION = "5ce6040c0b56a48999b97042c4f4cc0f5de63b41"

# Exact BF16 safetensors total_size from model.safetensors.index.json
DORY2_BF16_WEIGHT_BYTES = 8_232_405_632
DORY2_BF16_WEIGHT_GIB = DORY2_BF16_WEIGHT_BYTES / (1024.0**3)

# Official Dory2.0-4B architecture constants (config.json)
DORY2_ARCH = {
    "model_type": "dory2",
    "architectures": ["Dory2ForCausalLM"],
    "vocab_size": 131072,
    "hidden_size": 3072,
    "intermediate_size": 12288,
    "hidden_act": "relu2",
    "num_hidden_layers": 52,
    "n_input_layers": 14,
    "n_recurrent_layers": 24,
    "n_output_layers": 14,
    "n_recurrent_loops": 4,
    "loop_conditioning_max_loops": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "linear_num_value_heads": 96,
    "linear_value_head_dim": 32,
    "linear_num_key_heads": 8,
    "linear_key_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3,
    "bos_token_id": 1,
    "eos_token_id": 11,
    "pad_token_id": 11,
    "tie_word_embeddings": False,
}

# Chat template markers from official chat_template.jinja & tokenizer_config.json
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
IGNORE_INDEX = -100

# Verified linear projection names from nemo_automodel/components/models/dory2/layers.py
# Note: Dory2MLP uses squared-ReLU with up_proj/down_proj only (NO gate_proj).
# Dory2GatedDeltaProduct uses q_proj, k_proj, v_proj, z_proj, out_proj, a_proj, b_proj.
# Dory2Attention uses q_proj, k_proj, v_proj, o_proj.
LORA_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "gdp": ("q_proj", "k_proj", "v_proj", "z_proj", "out_proj", "a_proj", "b_proj"),
    "mlp": ("up_proj", "down_proj"),
    "attn_mlp": ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"),
    "attn_gdp_mlp": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "z_proj",
        "out_proj",
        "up_proj",
        "down_proj",
    ),
    "all_mixers": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "z_proj",
        "out_proj",
        "a_proj",
        "b_proj",
        "up_proj",
        "down_proj",
    ),
}

DEFAULT_EXCLUDE_MODULES: tuple[str, ...] = ("lm_head", "embed_tokens")
VALID_ATTN_BACKENDS = ("sdpa", "te")
VALID_LINEAR_BACKENDS = ("torch", "te")
VALID_GDP_BACKENDS = ("fla", "torch")
SUPPORTED_QUANTIZATION = ("none",)


class TokenizerLike(Protocol):
    """Minimal tokenizer interface used by formatting/masking helpers."""

    eos_token_id: int | None
    pad_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class SFTTrainingRecord:
    """Standard training JSONL record: {task_id, prompt, completion}."""

    task_id: str
    prompt: str
    completion: str


@dataclass
class EncodedSFTExample:
    """Tokenized SFT sample with assistant-only loss mask."""

    task_id: str
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_tokens: int
    completion_tokens: int
    supervised_tokens: int
    truncated: bool


@dataclass
class Dory2TrainConfig:
    """Configuration for Dory2.0-4B SFT LoRA fine-tuning."""

    data_path: str
    output_dir: str = "outputs/dory2_sft_lora"
    val_data_path: str | None = None
    val_ratio: float = 0.1
    model_id: str = DORY2_MODEL_ID
    revision: str = DORY2_HF_REVISION
    system_prompt: str = ""
    num_loops: int = 2
    use_loop_schedule: bool = False
    max_seq_len: int = 2048
    # LoRA settings (NeMo AutoModel PeftConfig)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_preset: str = "attn_gdp_mlp"
    target_modules: tuple[str, ...] | None = None
    exclude_modules: tuple[str, ...] = DEFAULT_EXCLUDE_MODULES
    use_memory_efficient_lora: bool = True
    use_triton_lora: bool = False
    # Optimization (follows Dory2 official recipe: Adam betas=(0.9, 0.95), wd=0, cosine to 0)
    lr: float = 1e-4
    min_lr: float = 0.0
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    epochs: int = 1
    max_steps: int | None = None
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    # Memory optimizations
    dtype: str = "bfloat16"
    checkpoint_group_size: int = 2
    checkpoint_free_layers: int = 0
    cpu_offload: bool = False
    quantization: str = "none"
    # Backends (NeMo AutoModel BackendConfig)
    backend_attn: str = "sdpa"
    backend_linear: str = "torch"
    backend_gdp: str = "fla"
    compile_norm: bool = False
    # Validation & checkpointing
    val_every_steps: int = 50
    save_every_steps: int = 50
    resume: str | None = None
    # Hardware awareness & runtime
    vram_gb: float = 8.0
    seed: int = 1111
    dry_run: bool = False
    normalize_missing_think: bool = False
    allow_duplicate_task_ids: bool = False

    def resolved_target_modules(self) -> tuple[str, ...]:
        if self.target_modules:
            return tuple(self.target_modules)
        if self.lora_preset not in LORA_TARGET_PRESETS:
            raise ValueError(
                f"lora_preset invalido '{self.lora_preset}'. Opcoes: {sorted(LORA_TARGET_PRESETS)}"
            )
        return LORA_TARGET_PRESETS[self.lora_preset]

    def validate(self) -> None:
        if self.quantization not in SUPPORTED_QUANTIZATION:
            raise ValueError(
                f"quantization='{self.quantization}' NAO e suportado para Dory2ForCausalLM no NeMo AutoModel. "
                "Motivo verificado no upstream (nemo_automodel/_transformers/model_init.py): "
                "ao passar BitsAndBytesConfig, o NeMo AutoModel desativa o loader customizado do Dory2 e "
                "cai no AutoModelForCausalLM do Hugging Face, que falha porque 'dory2' nao existe em "
                "transformers e o repositorio HF nao contem remote code. Use quantization='none' (BF16 + LoRA)."
            )
        if not (1 <= self.num_loops <= DORY2_ARCH["loop_conditioning_max_loops"]):
            raise ValueError(
                f"num_loops deve estar entre 1 e {DORY2_ARCH['loop_conditioning_max_loops']}, recebido {self.num_loops}"
            )
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len deve ser >= 16, recebido {self.max_seq_len}")
        if self.lora_r < 1:
            raise ValueError(f"lora_r deve ser >= 1, recebido {self.lora_r}")
        if self.lora_alpha < 1:
            raise ValueError(f"lora_alpha deve ser >= 1, recebido {self.lora_alpha}")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError(f"lora_dropout deve estar em [0, 1), recebido {self.lora_dropout}")
        if self.lr <= 0.0:
            raise ValueError(f"lr deve ser > 0, recebido {self.lr}")
        if self.min_lr < 0.0 or self.min_lr > self.lr:
            raise ValueError(f"min_lr deve estar em [0, lr], recebido {self.min_lr}")
        if self.epochs < 1:
            raise ValueError(f"epochs deve ser >= 1, recebido {self.epochs}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps deve ser >= 1 quando definido, recebido {self.max_steps}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size deve ser >= 1, recebido {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps deve ser >= 1, recebido {self.grad_accum_steps}")
        if self.checkpoint_group_size < 0 or self.checkpoint_free_layers < 0:
            raise ValueError("checkpoint_group_size e checkpoint_free_layers devem ser >= 0")
        if not (0.0 <= self.val_ratio < 1.0):
            raise ValueError(f"val_ratio deve estar em [0, 1), recebido {self.val_ratio}")
        if self.backend_attn not in VALID_ATTN_BACKENDS:
            raise ValueError(f"backend_attn invalido '{self.backend_attn}', use {VALID_ATTN_BACKENDS}")
        if self.backend_linear not in VALID_LINEAR_BACKENDS:
            raise ValueError(f"backend_linear invalido '{self.backend_linear}', use {VALID_LINEAR_BACKENDS}")
        if self.backend_gdp not in VALID_GDP_BACKENDS:
            raise ValueError(f"backend_gdp invalido '{self.backend_gdp}', use {VALID_GDP_BACKENDS}")
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"dtype invalido '{self.dtype}', use 'bfloat16' ou 'float32'")
        self.resolved_target_modules()


def estimate_lora_trainable_params(cfg: Dory2TrainConfig) -> int:
    """Estimate number of trainable LoRA parameters for Dory2.0-4B."""
    targets = set(cfg.resolved_target_modules())
    r = cfg.lora_r
    h = DORY2_ARCH["hidden_size"]
    inter = DORY2_ARCH["intermediate_size"]
    q_dim = DORY2_ARCH["num_attention_heads"] * DORY2_ARCH["head_dim"]
    kv_dim = DORY2_ARCH["num_key_value_heads"] * DORY2_ARCH["head_dim"]
    val_dim = DORY2_ARCH["linear_num_value_heads"] * DORY2_ARCH["linear_value_head_dim"]
    key_dim = DORY2_ARCH["linear_num_key_heads"] * DORY2_ARCH["linear_key_head_dim"]
    m = DORY2_ARCH["linear_num_householder"]
    n_val_heads = DORY2_ARCH["linear_num_value_heads"]

    # Layer counts in released 52-layer checkpoint: 6 full_attention, 22 linear_attention (GDP), 24 mlp
    n_attn = 6
    n_gdp = 22
    n_mlp = 24

    total = 0
    if "q_proj" in targets:
        total += n_attn * r * (h + q_dim)
        total += n_gdp * r * (h + key_dim)
    if "k_proj" in targets:
        total += n_attn * r * (h + kv_dim)
        total += n_gdp * r * (h + m * key_dim)
    if "v_proj" in targets:
        total += n_attn * r * (h + kv_dim)
        total += n_gdp * r * (h + m * val_dim)
    if "o_proj" in targets:
        total += n_attn * r * (q_dim + h)
    if "z_proj" in targets:
        total += n_gdp * r * (h + val_dim)
    if "out_proj" in targets:
        total += n_gdp * r * (val_dim + h)
    if "a_proj" in targets:
        total += n_gdp * r * (h + n_val_heads)
    if "b_proj" in targets:
        total += n_gdp * r * (h + m * n_val_heads)
    if "up_proj" in targets:
        total += n_mlp * r * (h + inter)
    if "down_proj" in targets:
        total += n_mlp * r * (inter + h)
    return total


def estimate_vram_budget(cfg: Dory2TrainConfig) -> dict[str, Any]:
    """Itemized GPU VRAM and host RAM budget estimate for Dory2.0-4B SFT LoRA.

    Conservative analytical estimate grounded in Dory2.0-4B's exact BF16 weight size
    (8,232,405,632 bytes = 7.67 GiB).
    """
    bytes_per_weight = 2.0 if cfg.dtype == "bfloat16" else 4.0
    base_weights_gib = (DORY2_BF16_WEIGHT_BYTES * (bytes_per_weight / 2.0)) / (1024.0**3)
    gpu_weights_gib = base_weights_gib * 0.25 if cfg.cpu_offload else base_weights_gib

    lora_params = estimate_lora_trainable_params(cfg)
    # LoRA weights (bf16/fp32) + grads (fp32) + Adam m & v (2x fp32) ~= 16 bytes/param
    lora_and_optim_gib = (lora_params * 16.0) / (1024.0**3)

    # Effective executed layers per forward: 14 input + 24 * num_loops + 14 output
    exec_layers = (
        DORY2_ARCH["n_input_layers"]
        + DORY2_ARCH["n_recurrent_layers"] * cfg.num_loops
        + DORY2_ARCH["n_output_layers"]
    )
    tokens = cfg.micro_batch_size * cfg.max_seq_len
    h = DORY2_ARCH["hidden_size"]
    vocab = DORY2_ARCH["vocab_size"]

    # Activation checkpoints: ~1 hidden tensor per checkpoint boundary + peak recompute buffer
    if cfg.checkpoint_group_size > 0:
        n_saved = math.ceil(exec_layers / cfg.checkpoint_group_size) + cfg.checkpoint_free_layers
        # Each saved checkpoint boundary + active group recompute workspace (attention/GDP/MLP)
        act_bytes = (n_saved * tokens * h * 2) + (cfg.checkpoint_group_size * tokens * h * 16)
    else:
        act_bytes = exec_layers * tokens * h * 18

    # Logits tensor [B, T, vocab] in fp32 for cross-entropy
    logits_bytes = tokens * vocab * 4
    activations_gib = (act_bytes + logits_bytes) / (1024.0**3)

    cuda_overhead_gib = 0.65
    total_vram_gib = gpu_weights_gib + lora_and_optim_gib + activations_gib + cuda_overhead_gib
    usable_vram_gib = max(0.0, cfg.vram_gb - 0.5)
    fits_single_gpu = total_vram_gib <= usable_vram_gib

    warnings: list[str] = []
    if not cfg.cpu_offload and cfg.vram_gb <= 8.5:
        warnings.append(
            f"Pesos BF16 do Dory2.0-4B ocupam {base_weights_gib:.2f} GiB sozinhos; "
            f"nao cabem em uma GPU de {cfg.vram_gb:.1f} GB sem cpu_offload ou FSDP multi-GPU "
            "(4-bit QLoRA nao e suportado pelo NeMo AutoModel para Dory2)."
        )
    elif not fits_single_gpu:
        warnings.append(
            f"Pico estimado ({total_vram_gib:.2f} GiB) excede VRAM utilizavel ({usable_vram_gib:.2f} GiB). "
            "Reduza --max-seq-len, --num-loops, ou aumente --checkpoint-group-size / use --cpu-offload."
        )
    if cfg.cpu_offload:
        warnings.append(
            "cpu_offload ativo: exige ~16-24 GiB de RAM do sistema (OK em 32 GB RAM) "
            "com throughput reduzido por transferencias PCIe."
        )

    return {
        "base_weights_gib": round(base_weights_gib, 3),
        "gpu_weights_gib": round(gpu_weights_gib, 3),
        "lora_trainable_params": lora_params,
        "lora_and_optim_gib": round(lora_and_optim_gib, 3),
        "activations_and_logits_gib": round(activations_gib, 3),
        "cuda_overhead_gib": round(cuda_overhead_gib, 3),
        "estimated_peak_vram_gib": round(total_vram_gib, 3),
        "target_vram_gb": cfg.vram_gb,
        "usable_vram_gib": round(usable_vram_gib, 3),
        "fits_single_gpu": fits_single_gpu,
        "exec_layers_per_forward": exec_layers,
        "warnings": warnings,
    }


def load_training_jsonl(
    path: str | Path,
    *,
    allow_duplicate_task_ids: bool = False,
) -> tuple[list[SFTTrainingRecord], dict[str, Any]]:
    """Load and validate standard training JSONL: {task_id, prompt, completion}."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo JSONL de treino nao encontrado: {file_path}")

    records: list[SFTTrainingRecord] = []
    seen_ids: set[str] = set()
    duplicate_ids = 0
    with_think_tags = 0
    without_think_tags = 0

    with file_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON invalido em {file_path}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Linha {lineno} em {file_path} deve ser um objeto JSON")

            for key in ("task_id", "prompt", "completion"):
                if key not in obj:
                    raise ValueError(f"Campo obrigatorio '{key}' ausente em {file_path}:{lineno}")
                if not isinstance(obj[key], str):
                    raise ValueError(
                        f"Campo '{key}' deve ser string em {file_path}:{lineno}, recebido {type(obj[key]).__name__}"
                    )

            task_id = obj["task_id"].strip()
            prompt = obj["prompt"]
            completion = obj["completion"]
            if not task_id:
                raise ValueError(f"'task_id' vazio em {file_path}:{lineno}")
            if not prompt.strip():
                raise ValueError(f"'prompt' vazio em {file_path}:{lineno} (task_id={task_id})")
            if not completion.strip():
                raise ValueError(f"'completion' vazio em {file_path}:{lineno} (task_id={task_id})")

            if task_id in seen_ids:
                duplicate_ids += 1
                if not allow_duplicate_task_ids:
                    raise ValueError(f"'task_id' duplicado '{task_id}' em {file_path}:{lineno}")
            seen_ids.add(task_id)

            if THINK_OPEN in completion and THINK_CLOSE in completion:
                with_think_tags += 1
            else:
                without_think_tags += 1

            records.append(SFTTrainingRecord(task_id=task_id, prompt=prompt, completion=completion))

    if not records:
        raise ValueError(f"Nenhum registro valido encontrado em {file_path}")

    stats = {
        "path": str(file_path),
        "num_records": len(records),
        "duplicate_task_ids": duplicate_ids,
        "with_think_tags": with_think_tags,
        "without_think_tags": without_think_tags,
    }
    return records, stats


def split_train_val(
    records: list[SFTTrainingRecord],
    val_ratio: float,
    seed: int,
) -> tuple[list[SFTTrainingRecord], list[SFTTrainingRecord]]:
    """Deterministic train/validation split."""
    if val_ratio <= 0.0 or len(records) < 2:
        return list(records), []
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = max(1, int(round(len(records) * val_ratio)))
    n_val = min(n_val, len(records) - 1)
    val_idx = set(indices[:n_val])
    train_recs = [r for i, r in enumerate(records) if i not in val_idx]
    val_recs = [r for i, r in enumerate(records) if i in val_idx]
    return train_recs, val_recs


def format_dory2_prompt_prefix(prompt: str, system_prompt: str = "") -> str:
    """Format system + user + assistant header matching official Dory2 chat_template.jinja."""
    return (
        f"{IM_START}system\n{system_prompt}{IM_END}\n"
        f"{IM_START}user\n{prompt}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


def format_dory2_assistant_completion(
    completion: str,
    *,
    normalize_missing_think: bool = False,
) -> str:
    """Format raw assistant completion (including <think>...</think>) + <|im_end|> terminator.

    Preserves raw `<think>...</think>` verbatim without double-opening `<think>`.
    When `normalize_missing_think=True`, mirrors official `chat_template.jinja` by prepending
    `<think></think>` if neither tag is present.
    """
    text = completion.strip()
    if normalize_missing_think and THINK_OPEN not in text and THINK_CLOSE not in text:
        text = f"{THINK_OPEN}{THINK_CLOSE}{text}"
    if text.endswith(IM_END):
        return text + "\n"
    return f"{text}{IM_END}\n"


def encode_sft_example(
    record: SFTTrainingRecord,
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int,
    system_prompt: str = "",
    normalize_missing_think: bool = False,
) -> EncodedSFTExample:
    """Tokenize one SFT record with strict assistant-only loss masking.

    All system, user, and `<|im_start|>assistant\\n` tokens get `label = -100` (`IGNORE_INDEX`).
    Only the assistant completion tokens (including `<think>...</think>` and `<|im_end|>`)
    receive supervised token-ID labels.
    """
    prefix_text = format_dory2_prompt_prefix(record.prompt, system_prompt=system_prompt)
    completion_text = format_dory2_assistant_completion(
        record.completion,
        normalize_missing_think=normalize_missing_think,
    )

    prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion_text, add_special_tokens=False))

    # Ensure EOS (<|im_end|>, id=11) is present if tokenizer didn't emit it
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not completion_ids or eos_id not in completion_ids[-2:]):
        completion_ids.append(int(eos_id))

    full_ids = prompt_ids + completion_ids
    full_labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)

    truncated = len(full_ids) > max_seq_len
    if truncated:
        full_ids = full_ids[:max_seq_len]
        full_labels = full_labels[:max_seq_len]

    supervised_tokens = sum(1 for tok in full_labels if tok != IGNORE_INDEX)
    attention_mask = [1] * len(full_ids)

    return EncodedSFTExample(
        task_id=record.task_id,
        input_ids=full_ids,
        attention_mask=attention_mask,
        labels=full_labels,
        prompt_tokens=min(len(prompt_ids), len(full_ids)),
        completion_tokens=len(completion_ids),
        supervised_tokens=supervised_tokens,
        truncated=truncated,
    )


class SimpleHashTokenizer:
    """Deterministic offline CPU tokenizer for dry-run & unit tests (no HF weights required)."""

    _TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>|\s+|[^\s<]+|<")

    def __init__(self, vocab_size: int = 4096) -> None:
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 11
        self.pad_token_id = 11
        self._fixed = {
            "<s>": 1,
            IM_START: 10,
            IM_END: 11,
            THINK_OPEN: 12,
            THINK_CLOSE: 13,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        for piece in self._TOKEN_RE.findall(text):
            if piece in self._fixed:
                ids.append(self._fixed[piece])
            else:
                digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
                tok_id = 100 + (int.from_bytes(digest, "little") % (self.vocab_size - 100))
                ids.append(tok_id)
        return ids


def encode_dataset(
    records: Iterable[SFTTrainingRecord],
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int,
    system_prompt: str = "",
    normalize_missing_think: bool = False,
) -> tuple[list[EncodedSFTExample], dict[str, Any]]:
    """Encode records and drop any sample whose assistant tokens were fully truncated."""
    examples: list[EncodedSFTExample] = []
    skipped_zero_supervised = 0
    truncated_count = 0
    total_prompt_tokens = 0
    total_supervised_tokens = 0

    for rec in records:
        ex = encode_sft_example(
            rec,
            tokenizer,
            max_seq_len=max_seq_len,
            system_prompt=system_prompt,
            normalize_missing_think=normalize_missing_think,
        )
        if ex.supervised_tokens == 0:
            skipped_zero_supervised += 1
            continue
        if ex.truncated:
            truncated_count += 1
        total_prompt_tokens += ex.prompt_tokens
        total_supervised_tokens += ex.supervised_tokens
        examples.append(ex)

    summary = {
        "encoded": len(examples),
        "skipped_zero_supervised": skipped_zero_supervised,
        "truncated": truncated_count,
        "total_prompt_tokens": total_prompt_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "mean_seq_len": (
            round(sum(len(e.input_ids) for e in examples) / len(examples), 2) if examples else 0.0
        ),
        "max_observed_seq_len": max((len(e.input_ids) for e in examples), default=0),
    }
    return examples, summary


def check_runtime_environment() -> dict[str, Any]:
    """Probe local Python/PyTorch/NeMo AutoModel/CUDA runtime without failing on missing deps."""
    packages = ("torch", "transformers", "nemo_automodel", "fla", "safetensors", "yaml")
    available = {pkg: importlib.util.find_spec(pkg) is not None for pkg in packages}

    cuda_available = False
    gpu_name = None
    gpu_vram_gib = 0.0
    torch_version = None

    if available["torch"]:
        import torch  # type: ignore

        torch_version = getattr(torch, "__version__", None)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gib = round(props.total_memory / (1024.0**3), 2)

    return {
        "packages": available,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gib": gpu_vram_gib,
        "ready_for_real_dory2_gpu_train": (
            available["torch"]
            and available["transformers"]
            and available["nemo_automodel"]
            and cuda_available
        ),
    }


def build_nemo_automodel_recipe(cfg: Dory2TrainConfig) -> dict[str, Any]:
    """Generate a valid NVIDIA NeMo AutoModel SFT LoRA recipe dict for Dory2.0-4B."""
    cfg.validate()
    model_section: dict[str, Any] = {
        "_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
        "pretrained_model_name_or_path": cfg.model_id,
        "revision": cfg.revision,
        "torch_dtype": "bf16" if cfg.dtype == "bfloat16" else "fp32",
        "checkpoint_group_size": cfg.checkpoint_group_size,
        "checkpoint_free_layers": cfg.checkpoint_free_layers,
        "backend": {
            "_target_": "nemo_automodel.components.models.common.BackendConfig",
            "attn": cfg.backend_attn,
            "linear": cfg.backend_linear,
            "gated_delta_product": cfg.backend_gdp,
            "compile_norm": cfg.compile_norm,
        },
        "fsdp_root_layers": "14-37",
    }
    if cfg.use_loop_schedule:
        model_section["loop_schedule"] = {
            "_target_": "nemo_automodel.components.models.dory2.LoopSchedule",
            "max_loops": cfg.num_loops,
            "sampler": "hash",
        }
    else:
        model_section["n_recurrent_loops"] = cfg.num_loops

    distributed_section: dict[str, Any] = {
        "strategy": "fsdp2",
        "dp_size": "none",
        "tp_size": 1,
        "cp_size": 1,
        "sequence_parallel": False,
        "activation_checkpointing": False,  # Replaced by Dory2's checkpoint_group_size
    }
    if cfg.cpu_offload:
        distributed_section["cpu_offload"] = True

    recipe: dict[str, Any] = {
        "recipe": "TrainFinetuneRecipeForNextTokenPrediction",
        "seed": cfg.seed,
        "step_scheduler": {
            "global_batch_size": cfg.micro_batch_size * cfg.grad_accum_steps,
            "local_batch_size": cfg.micro_batch_size,
            "ckpt_every_steps": cfg.save_every_steps,
            "val_every_steps": cfg.val_every_steps,
            "max_steps": cfg.max_steps or 200,
        },
        "model": model_section,
        "peft": {
            "_target_": "nemo_automodel.components._peft.lora.PeftConfig",
            "target_modules": list(cfg.resolved_target_modules()),
            "exclude_modules": list(cfg.exclude_modules),
            "dim": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "use_memory_efficient_lora": cfg.use_memory_efficient_lora,
            "use_triton": cfg.use_triton_lora,
        },
        "checkpoint": {
            "enabled": True,
            "checkpoint_dir": str(Path(cfg.output_dir) / "nemo_checkpoints"),
            "model_save_format": "safetensors",
            "save_consolidated": False,
        },
        "distributed": distributed_section,
        "loss_fn": {
            "_target_": "nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy",
        },
        "optimizer": {
            "_target_": "torch.optim.Adam",
            "betas": [cfg.adam_beta1, cfg.adam_beta2],
            "eps": cfg.adam_eps,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
        },
        "lr_scheduler": {
            "lr_warmup_steps": cfg.warmup_steps,
            "lr_decay_style": "cosine",
            "min_lr": cfg.min_lr,
        },
        "clip_grad_norm": {
            "max_norm": cfg.max_grad_norm,
        },
        "dory2_train_metadata": {
            "data_path": cfg.data_path,
            "val_data_path": cfg.val_data_path,
            "max_seq_len": cfg.max_seq_len,
            "assistant_only_loss": True,
            "nemo_automodel_revision": NEMO_AUTOMODEL_REVISION,
            "hf_revision": cfg.revision,
        },
    }
    return recipe


def export_nemo_recipe_yaml(cfg: Dory2TrainConfig, out_path: str | Path) -> Path:
    """Write NeMo AutoModel recipe YAML to disk."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    recipe = build_nemo_automodel_recipe(cfg)
    dest.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """Cosine decay multiplier with optional linear warmup (matches Dory2 official schedule)."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress_denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(progress_denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    """Find highest `step-NNNNNN` checkpoint directory inside `output_dir`."""
    root = Path(output_dir)
    if not root.exists():
        return None
    best_step = -1
    best_dir: Path | None = None
    for child in root.iterdir():
        if not child.is_dir():
            continue
        m = re.fullmatch(r"step-(\d+)", child.name)
        if m and (child / "trainer_state.json").exists():
            step_num = int(m.group(1))
            if step_num > best_step:
                best_step = step_num
                best_dir = child
    return best_dir


def resolve_resume_dir(resume_arg: str | None, output_dir: str | Path) -> Path | None:
    """Resolve `--resume` (`auto` or explicit path) to a checkpoint directory."""
    if not resume_arg:
        return None
    if resume_arg == "auto":
        return find_latest_checkpoint(output_dir)
    path = Path(resume_arg)
    if not (path / "trainer_state.json").exists():
        raise FileNotFoundError(f"Checkpoint invalido para resume (falta trainer_state.json): {path}")
    return path


def save_trainer_checkpoint(
    output_dir: str | Path,
    *,
    step: int,
    epoch: int,
    best_val_loss: float | None,
    cfg: Dory2TrainConfig,
    extra_state: dict[str, Any] | None = None,
    model: Any | None = None,
    optimizer: Any | None = None,
) -> Path:
    """Save trainer state + LoRA adapter weights (if PyTorch model provided) for resume."""
    ckpt_dir = Path(output_dir) / f"step-{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "saved_at_unix": time.time(),
        "config": asdict(cfg),
    }
    if extra_state:
        state["extra"] = extra_state
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if model is not None:
        import torch  # type: ignore

        lora_state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if "lora_" in k or v.requires_grad
        }
        try:
            from safetensors.torch import save_file  # type: ignore

            save_file(lora_state, str(ckpt_dir / "lora_adapter.safetensors"))
        except ImportError:
            torch.save(lora_state, ckpt_dir / "lora_adapter.pt")

    if optimizer is not None:
        import torch  # type: ignore

        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")

    return ckpt_dir


def load_trainer_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: Any | None = None,
    optimizer: Any | None = None,
) -> dict[str, Any]:
    """Restore trainer state + optional LoRA weights and optimizer state."""
    path = Path(ckpt_dir)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))

    if model is not None:
        import torch  # type: ignore

        sf_path = path / "lora_adapter.safetensors"
        pt_path = path / "lora_adapter.pt"
        if sf_path.exists():
            from safetensors.torch import load_file  # type: ignore

            lora_state = load_file(str(sf_path))
            model.load_state_dict(lora_state, strict=False)
        elif pt_path.exists():
            lora_state = torch.load(pt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(lora_state, strict=False)

    if optimizer is not None:
        opt_path = path / "optimizer.pt"
        if opt_path.exists():
            import torch  # type: ignore

            optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=False))

    return state


def append_metric(output_dir: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSONL metric record to `<output_dir>/metrics.jsonl`."""
    metrics_path = Path(output_dir) / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_real_dory2_model_and_tokenizer(cfg: Dory2TrainConfig) -> tuple[Any, Any]:
    """Load official Dory2ForCausalLM via NeMo AutoModel and apply LoRA adapters."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        import torch  # type: ignore
        from transformers import AutoTokenizer  # type: ignore
        from nemo_automodel import NeMoAutoModelForCausalLM  # type: ignore
        from nemo_automodel.components._peft.lora import (  # type: ignore
            PeftConfig,
            apply_lora_to_linear_modules,
        )
        from nemo_automodel.components.models.common import BackendConfig  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Dependencias de treino real ausentes. Instale requirements-dory2-train.txt "
            "(NVIDIA NeMo AutoModel >= 5ce6040c, torch >= 2.10, transformers == 5.22.2) "
            "ou execute com --dry-run para validacao em CPU."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA nao detectada. Para validar pipeline, mascaras, save/resume e receita em CPU, use --dry-run."
        )

    torch_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = DORY2_ARCH["pad_token_id"]

    backend = BackendConfig(
        attn=cfg.backend_attn,
        linear=cfg.backend_linear,
        gated_delta_product=cfg.backend_gdp,
        compile_norm=cfg.compile_norm,
    )
    model = NeMoAutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        revision=cfg.revision,
        torch_dtype=torch_dtype,
        backend=backend,
        checkpoint_group_size=cfg.checkpoint_group_size,
        checkpoint_free_layers=cfg.checkpoint_free_layers,
    )

    if hasattr(model, "config"):
        model.config.n_recurrent_loops = cfg.num_loops
        model.config.use_cache = False

    peft_cfg = PeftConfig(
        target_modules=list(cfg.resolved_target_modules()),
        exclude_modules=list(cfg.exclude_modules),
        dim=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        use_memory_efficient_lora=cfg.use_memory_efficient_lora,
        use_triton=cfg.use_triton_lora,
    )
    matched = apply_lora_to_linear_modules(model, peft_cfg)
    if matched == 0:
        raise RuntimeError(
            f"Nenhum modulo LoRA correspondeu a target_modules={cfg.resolved_target_modules()}"
        )

    if cfg.cpu_offload:
        from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard  # type: ignore

        fully_shard(model, offload_policy=CPUOffloadPolicy())
    else:
        model.to(torch.device("cuda", torch.cuda.current_device()))

    return model, tokenizer


def _run_cpu_dry_run_loop(
    cfg: Dory2TrainConfig,
    train_examples: list[EncodedSFTExample],
    val_examples: list[EncodedSFTExample],
    resume_state: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministic CPU dry-run exercising stepping, validation, LR schedule, and save/resume.

    Uses a tiny PyTorch LoRA module if `torch` is installed, otherwise runs a pure-Python
    numeric simulation of assistant-only masked cross-entropy so CPU tests work everywhere.
    """
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_step = int(resume_state["step"]) if resume_state else 0
    best_val_loss = resume_state.get("best_val_loss") if resume_state else None
    total_steps = cfg.max_steps or max(1, min(4, math.ceil(len(train_examples) / cfg.grad_accum_steps)))
    target_end_step = start_step + total_steps if (resume_state and cfg.max_steps is None) else total_steps
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    steps_executed = 0
    last_train_loss: float | None = None
    last_val_loss: float | None = best_val_loss
    saved_checkpoints: list[str] = []

    has_torch = importlib.util.find_spec("torch") is not None
    if has_torch:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore

        torch.manual_seed(cfg.seed)
        vocab = 4096
        hidden = 32
        r = min(cfg.lora_r, 8)

        class _TinyDory2LoRAModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, hidden)
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.lora_A = nn.Parameter(torch.randn(r, hidden) * 0.02)
                self.lora_B = nn.Parameter(torch.zeros(hidden, r))
                self.lm_head = nn.Linear(hidden, vocab, bias=False)
                for p in (self.embed.weight, self.q_proj.weight, self.lm_head.weight):
                    p.requires_grad_(False)

            def forward(self, input_ids: Any, labels: Any) -> Any:
                h = self.embed(input_ids)
                delta = (h @ self.lora_A.t()) @ self.lora_B.t()
                h = self.q_proj(h) + delta * (cfg.lora_alpha / max(1, r))
                logits = self.lm_head(h)
                shift_logits = logits[:, :-1, :].reshape(-1, vocab)
                shift_labels = labels[:, 1:].reshape(-1)
                return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)

        model = _TinyDory2LoRAModel()
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
        )
        if resume_state and cfg.resume:
            ckpt_path = resolve_resume_dir(cfg.resume, cfg.output_dir)
            if ckpt_path is not None:
                load_trainer_checkpoint(ckpt_path, model=model, optimizer=optimizer)

        def _eval_val_torch() -> float | None:
            if not val_examples:
                return None
            model.eval()
            losses = []
            with torch.no_grad():
                for ex in val_examples:
                    if len(ex.input_ids) < 2:
                        continue
                    ids = torch.tensor([ex.input_ids], dtype=torch.long)
                    lbl = torch.tensor([ex.labels], dtype=torch.long)
                    loss_val = float(model(ids, lbl).item())
                    if math.isfinite(loss_val):
                        losses.append(loss_val)
            model.train()
            return sum(losses) / len(losses) if losses else None

        model.train()
        idx = 0
        for step in range(start_step + 1, target_end_step + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            valid_micros = 0
            for _ in range(cfg.grad_accum_steps):
                ex = train_examples[idx % len(train_examples)]
                idx += 1
                if len(ex.input_ids) < 2:
                    continue
                ids = torch.tensor([ex.input_ids], dtype=torch.long)
                lbl = torch.tensor([ex.labels], dtype=torch.long)
                loss = model(ids, lbl) / cfg.grad_accum_steps
                loss.backward()
                accum_loss += float(loss.item())
                valid_micros += 1
            if valid_micros == 0:
                break
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
            lr_now = cfg.lr * cosine_lr_multiplier(step - 1, target_end_step, cfg.warmup_steps, min_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            last_train_loss = round(accum_loss, 6)
            steps_executed += 1
            append_metric(out_dir, {"split": "train", "step": step, "loss": last_train_loss, "lr": lr_now})

            if val_examples and (step % cfg.val_every_steps == 0 or step == target_end_step):
                vloss = _eval_val_torch()
                if vloss is not None:
                    last_val_loss = round(vloss, 6)
                    if best_val_loss is None or last_val_loss < best_val_loss:
                        best_val_loss = last_val_loss
                    append_metric(
                        out_dir,
                        {
                            "split": "val",
                            "step": step,
                            "loss": last_val_loss,
                            "ppl": round(math.exp(min(20.0, last_val_loss)), 4),
                        },
                    )

            if step % cfg.save_every_steps == 0 or step == target_end_step:
                ckpt = save_trainer_checkpoint(
                    out_dir,
                    step=step,
                    epoch=1,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                    extra_state={"dry_run": True, "backend": "tiny_torch_lora"},
                    model=model,
                    optimizer=optimizer,
                )
                saved_checkpoints.append(str(ckpt))
    else:
        # Pure-Python deterministic dry-run (runs even on minimal Python 3.10+ without torch)
        for step in range(start_step + 1, target_end_step + 1):
            ex = train_examples[(step - 1) % len(train_examples)]
            lr_now = cfg.lr * cosine_lr_multiplier(step - 1, target_end_step, cfg.warmup_steps, min_ratio)
            # Synthetic decreasing surrogate loss proportional to supervised token entropy
            last_train_loss = round(math.log(max(2, ex.supervised_tokens + 2)) * (0.95**step), 6)
            steps_executed += 1
            append_metric(out_dir, {"split": "train", "step": step, "loss": last_train_loss, "lr": lr_now})

            if val_examples and (step % cfg.val_every_steps == 0 or step == target_end_step):
                mean_sup = sum(e.supervised_tokens for e in val_examples) / len(val_examples)
                last_val_loss = round(math.log(max(2.0, mean_sup + 2.0)) * (0.96**step), 6)
                if best_val_loss is None or last_val_loss < best_val_loss:
                    best_val_loss = last_val_loss
                append_metric(
                    out_dir,
                    {
                        "split": "val",
                        "step": step,
                        "loss": last_val_loss,
                        "ppl": round(math.exp(min(20.0, last_val_loss)), 4),
                    },
                )

            if step % cfg.save_every_steps == 0 or step == target_end_step:
                ckpt = save_trainer_checkpoint(
                    out_dir,
                    step=step,
                    epoch=1,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                    extra_state={"dry_run": True, "backend": "pure_python"},
                )
                saved_checkpoints.append(str(ckpt))

    return {
        "mode": "dry_run_torch" if has_torch else "dry_run_python",
        "start_step": start_step,
        "end_step": start_step + steps_executed,
        "steps_executed": steps_executed,
        "last_train_loss": last_train_loss,
        "last_val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "saved_checkpoints": saved_checkpoints,
    }


def _run_real_gpu_loop(
    cfg: Dory2TrainConfig,
    model: Any,
    train_examples: list[EncodedSFTExample],
    val_examples: list[EncodedSFTExample],
    resume_ckpt: Path | None,
) -> dict[str, Any]:
    """Real GPU SFT LoRA loop over Dory2ForCausalLM with assistant-only loss, val, and save/resume."""
    import torch  # type: ignore

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=cfg.lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )

    start_step = 0
    best_val_loss: float | None = None
    if resume_ckpt is not None:
        state = load_trainer_checkpoint(resume_ckpt, model=model, optimizer=optimizer)
        start_step = int(state["step"])
        best_val_loss = state.get("best_val_loss")

    steps_per_epoch = max(1, math.ceil(len(train_examples) / (cfg.micro_batch_size * cfg.grad_accum_steps)))
    total_steps = cfg.max_steps or (steps_per_epoch * cfg.epochs)
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    def _eval_val() -> float | None:
        if not val_examples:
            return None
        model.eval()
        total_nll = 0.0
        total_toks = 0
        with torch.no_grad():
            for ex in val_examples:
                ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
                mask = torch.tensor([ex.attention_mask], dtype=torch.long, device=device)
                lbl = torch.tensor([ex.labels], dtype=torch.long, device=device)
                out = model(
                    input_ids=ids,
                    attention_mask=mask,
                    labels=lbl,
                    use_cache=False,
                    num_loops=cfg.num_loops,
                )
                n_sup = max(1, ex.supervised_tokens - 1)
                total_nll += float(out.loss.item()) * n_sup
                total_toks += n_sup
        model.train()
        return (total_nll / total_toks) if total_toks > 0 else None

    rng = random.Random(cfg.seed)
    order = list(range(len(train_examples)))
    model.train()

    step = start_step
    steps_executed = 0
    last_train_loss: float | None = None
    last_val_loss: float | None = best_val_loss
    saved_checkpoints: list[str] = []

    for epoch in range(1, cfg.epochs + 1):
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0

        for idx in order:
            if step >= total_steps:
                break
            ex = train_examples[idx]
            ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            mask = torch.tensor([ex.attention_mask], dtype=torch.long, device=device)
            lbl = torch.tensor([ex.labels], dtype=torch.long, device=device)

            # Optional mixed-depth training over 1..cfg.num_loops
            step_loops = rng.randint(1, cfg.num_loops) if cfg.use_loop_schedule else cfg.num_loops
            out = model(
                input_ids=ids,
                attention_mask=mask,
                labels=lbl,
                use_cache=False,
                num_loops=step_loops,
            )
            loss = out.loss / cfg.grad_accum_steps
            loss.backward()
            accum_loss += float(loss.item())
            accum_count += 1

            if accum_count >= cfg.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                lr_now = cfg.lr * cosine_lr_multiplier(step, total_steps, cfg.warmup_steps, min_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                steps_executed += 1
                last_train_loss = round(accum_loss, 6)
                accum_loss = 0.0
                accum_count = 0

                peak_gib = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
                append_metric(
                    out_dir,
                    {
                        "split": "train",
                        "epoch": epoch,
                        "step": step,
                        "loss": last_train_loss,
                        "lr": lr_now,
                        "num_loops": step_loops,
                        "peak_vram_gib": peak_gib,
                    },
                )

                if val_examples and (step % cfg.val_every_steps == 0 or step == total_steps):
                    vloss = _eval_val()
                    if vloss is not None:
                        last_val_loss = round(vloss, 6)
                        if best_val_loss is None or last_val_loss < best_val_loss:
                            best_val_loss = last_val_loss
                        append_metric(
                            out_dir,
                            {
                                "split": "val",
                                "epoch": epoch,
                                "step": step,
                                "loss": last_val_loss,
                                "ppl": round(math.exp(min(20.0, last_val_loss)), 4),
                            },
                        )

                if step % cfg.save_every_steps == 0 or step == total_steps:
                    ckpt = save_trainer_checkpoint(
                        out_dir,
                        step=step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        cfg=cfg,
                        model=model,
                        optimizer=optimizer,
                    )
                    saved_checkpoints.append(str(ckpt))

        if step >= total_steps:
            break

    return {
        "mode": "real_gpu",
        "start_step": start_step,
        "end_step": step,
        "steps_executed": steps_executed,
        "last_train_loss": last_train_loss,
        "last_val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "saved_checkpoints": saved_checkpoints,
    }


def run_training(
    cfg: Dory2TrainConfig,
    *,
    tokenizer: TokenizerLike | None = None,
    export_yaml_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end entry point for Dory2.0 SFT LoRA training (or CPU dry-run)."""
    cfg.validate()
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vram_budget = estimate_vram_budget(cfg)
    runtime = check_runtime_environment()

    records, data_stats = load_training_jsonl(
        cfg.data_path,
        allow_duplicate_task_ids=cfg.allow_duplicate_task_ids,
    )
    if cfg.val_data_path:
        val_records, val_data_stats = load_training_jsonl(
            cfg.val_data_path,
            allow_duplicate_task_ids=cfg.allow_duplicate_task_ids,
        )
        train_records = records
    else:
        train_records, val_records = split_train_val(records, cfg.val_ratio, cfg.seed)
        val_data_stats = {"split_from_train": True, "num_records": len(val_records)}

    recipe_dest = Path(export_yaml_path) if export_yaml_path else (out_dir / "nemo_automodel_recipe.yaml")
    export_nemo_recipe_yaml(cfg, recipe_dest)

    resume_ckpt = resolve_resume_dir(cfg.resume, out_dir)
    resume_state = load_trainer_checkpoint(resume_ckpt) if resume_ckpt is not None else None

    if cfg.dry_run:
        tok: TokenizerLike = tokenizer if tokenizer is not None else SimpleHashTokenizer()
        train_examples, train_enc_stats = encode_dataset(
            train_records,
            tok,
            max_seq_len=cfg.max_seq_len,
            system_prompt=cfg.system_prompt,
            normalize_missing_think=cfg.normalize_missing_think,
        )
        val_examples, val_enc_stats = encode_dataset(
            val_records,
            tok,
            max_seq_len=cfg.max_seq_len,
            system_prompt=cfg.system_prompt,
            normalize_missing_think=cfg.normalize_missing_think,
        )
        if not train_examples:
            raise ValueError("Nenhum exemplo de treino restou apos tokenizacao/truncamento (supervised_tokens == 0)")

        loop_result = _run_cpu_dry_run_loop(cfg, train_examples, val_examples, resume_state)
    else:
        model, real_tok = _load_real_dory2_model_and_tokenizer(cfg)
        train_examples, train_enc_stats = encode_dataset(
            train_records,
            real_tok,
            max_seq_len=cfg.max_seq_len,
            system_prompt=cfg.system_prompt,
            normalize_missing_think=cfg.normalize_missing_think,
        )
        val_examples, val_enc_stats = encode_dataset(
            val_records,
            real_tok,
            max_seq_len=cfg.max_seq_len,
            system_prompt=cfg.system_prompt,
            normalize_missing_think=cfg.normalize_missing_think,
        )
        if not train_examples:
            raise ValueError("Nenhum exemplo de treino restou apos tokenizacao/truncamento (supervised_tokens == 0)")
        loop_result = _run_real_gpu_loop(cfg, model, train_examples, val_examples, resume_ckpt)

    summary = {
        "model_id": cfg.model_id,
        "revision": cfg.revision,
        "nemo_automodel_revision": NEMO_AUTOMODEL_REVISION,
        "output_dir": str(out_dir),
        "exported_recipe_yaml": str(recipe_dest),
        "resumed_from": str(resume_ckpt) if resume_ckpt else None,
        "data_stats": data_stats,
        "val_data_stats": val_data_stats,
        "train_encoding": train_enc_stats,
        "val_encoding": val_enc_stats,
        "vram_budget": vram_budget,
        "runtime": runtime,
        "training": loop_result,
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
