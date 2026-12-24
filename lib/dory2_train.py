"""Dory2.0-4B SFT LoRA training core via official NVIDIA NeMo AutoModel.

Verified upstream references:
- HF checkpoint: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
  revision d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be
- NeMo AutoModel: NVIDIA-NeMo/Automodel
  revision 5ce6040c0b56a48999b97042c4f4cc0f5de63b41
  - `nemo_automodel.components.models.dory2.Dory2ForCausalLM.forward(..., labels=..., num_loops=...)`
    returns `CausalLMOutputWithPast(loss=..., logits=...)` when `labels` is passed and `compute_logits=True`.
  - `nemo_automodel._transformers.auto_model.NeMoAutoModelForCausalLM.from_pretrained(..., revision=...)`
    resolves `revision` and loads custom `Dory2ForCausalLM` weights onto `cuda:0` on single-GPU init.
  - `nemo_automodel.components._peft.lora.apply_lora_to_linear_modules` freezes base params
    (`requires_grad_(False)`) and attaches trainable `LinearLoRA` (`lora_A`, `lora_B`).
  - `nemo_automodel._transformers.model_init.py` skips custom model loaders when `BitsAndBytesConfig`
    is passed, falling back to HF `AutoModelForCausalLM`, which fails because `dory2` is not in HF
    `transformers` and has no remote code.

Hardware reality:
- BF16 weights alone are 8,232,405,632 bytes (~7.67 GiB).
- On a single 8 GB GPU (RTX 4060 / 5060 Ti 8GB), `NeMoAutoModelForCausalLM.from_pretrained` cannot
  materialize the full BF16 weights at initialization. Block/CPU offload via FSDP2 + `DeviceMesh` +
  meta-init before weight loading is NOT implemented here (pending experiment).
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
from typing import Any, Callable, Iterable, Protocol

import yaml

# Official Hugging Face checkpoint & upstream NeMo AutoModel references
DORY2_MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_HF_REVISION = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
NEMO_AUTOMODEL_REPO = "https://github.com/NVIDIA-NeMo/Automodel"
NEMO_AUTOMODEL_REVISION = "5ce6040c0b56a48999b97042c4f4cc0f5de63b41"

# Exact BF16 safetensors total_size from model.safetensors.index.json
DORY2_BF16_WEIGHT_BYTES = 8_232_405_632
DORY2_BF16_WEIGHT_GIB = DORY2_BF16_WEIGHT_BYTES / (1024.0**3)
# Minimum single-GPU VRAM required just to materialize BF16 weights + CUDA context at init
MIN_SINGLE_GPU_INIT_VRAM_GIB = DORY2_BF16_WEIGHT_GIB + 1.0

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
    "loop_conditioning_hidden_size": 256,
    "loop_conditioning_max_loops": 4,
    "loop_adapter_rank": 256,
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
END_OF_TEXT = "<|endoftext|>"
IGNORE_INDEX = -100

# Verified linear projection names from nemo_automodel/components/models/dory2/layers.py
# Dory2MLP: up_proj, down_proj (squared-ReLU, NO gate_proj)
# Dory2Attention: q_proj, k_proj, v_proj, o_proj
# Dory2GatedDeltaProduct: q_proj, k_proj, v_proj, z_proj, out_proj, a_proj, b_proj
# Built-in presets use dotted suffixes (not wildcards) such as mixer.up_proj: the Automodel
# matcher accepts trailing whole dotted segments, and the mixer prefix prevents accidental matches in
# loop_conditioning.up_proj/down_proj while preserving support for legacy plain suffixes supplied by callers.
LORA_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attn": ("mixer.q_proj", "mixer.k_proj", "mixer.v_proj", "mixer.o_proj"),
    "gdp": (
        "mixer.q_proj",
        "mixer.k_proj",
        "mixer.v_proj",
        "mixer.z_proj",
        "mixer.out_proj",
        "mixer.a_proj",
        "mixer.b_proj",
    ),
    "mlp": ("mixer.up_proj", "mixer.down_proj"),
    "attn_mlp": (
        "mixer.q_proj",
        "mixer.k_proj",
        "mixer.v_proj",
        "mixer.o_proj",
        "mixer.up_proj",
        "mixer.down_proj",
    ),
    "attn_gdp_mlp": (
        "mixer.q_proj",
        "mixer.k_proj",
        "mixer.v_proj",
        "mixer.o_proj",
        "mixer.z_proj",
        "mixer.out_proj",
        "mixer.up_proj",
        "mixer.down_proj",
    ),
    "all_mixers": (
        "mixer.q_proj",
        "mixer.k_proj",
        "mixer.v_proj",
        "mixer.o_proj",
        "mixer.z_proj",
        "mixer.out_proj",
        "mixer.a_proj",
        "mixer.b_proj",
        "mixer.up_proj",
        "mixer.down_proj",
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
    final_terminator_index: int | None = None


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
    exclude_modules: tuple[str, ...] | None = ()
    use_memory_efficient_lora: bool = True
    use_triton_lora: bool = False
    # Optimization (Dory2 recipe: Adam betas=(0.9, 0.95), wd=0, cosine to 0)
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

    def resolved_peft_target_modules(self) -> tuple[str, ...]:
        """Return target_modules after validating Automodel's mutual exclusion with exclude_modules."""
        targets = self.resolved_target_modules()
        excludes = tuple(self.exclude_modules or ())
        if not excludes:
            return targets
        if not self.target_modules and excludes == DEFAULT_EXCLUDE_MODULES:
            # Built-in presets are self-contained and already omit lm_head/embed_tokens; preserve
            # compatibility with legacy callers that still pass DEFAULT_EXCLUDE_MODULES explicitly.
            return targets
        if self.target_modules and excludes == DEFAULT_EXCLUDE_MODULES:
            raise ValueError(
                "target_modules explicitos nao podem ser combinados com exclude_modules. "
                "Use exclude_modules=() ou None com uma lista autocontida em target_modules."
            )
        raise ValueError(
            "target_modules e exclude_modules sao mutuamente exclusivos no ModuleMatcher do Automodel. "
            "Nao combine exclude_modules personalizados com target_modules ou lora_preset."
        )

    def validate(self) -> None:
        if self.quantization not in SUPPORTED_QUANTIZATION:
            raise ValueError(
                f"quantization='{self.quantization}' NAO e suportado para Dory2ForCausalLM no NeMo AutoModel. "
                "Motivo verificado em nemo_automodel/_transformers/model_init.py: ao passar BitsAndBytesConfig, "
                "o NeMo AutoModel ignora o loader customizado do Dory2 e cai no AutoModelForCausalLM do HF, "
                "que falha porque 'dory2' nao existe em transformers e nao ha remote code. "
                "Use quantization='none' (BF16 + LoRA)."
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
        if self.val_every_steps < 1:
            raise ValueError(f"val_every_steps deve ser >= 1, recebido {self.val_every_steps}")
        if self.save_every_steps < 1:
            raise ValueError(f"save_every_steps deve ser >= 1, recebido {self.save_every_steps}")
        if self.backend_attn not in VALID_ATTN_BACKENDS:
            raise ValueError(f"backend_attn invalido '{self.backend_attn}', use {VALID_ATTN_BACKENDS}")
        if self.backend_linear not in VALID_LINEAR_BACKENDS:
            raise ValueError(f"backend_linear invalido '{self.backend_linear}', use {VALID_LINEAR_BACKENDS}")
        if self.backend_gdp not in VALID_GDP_BACKENDS:
            raise ValueError(f"backend_gdp invalido '{self.backend_gdp}', use {VALID_GDP_BACKENDS}")
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"dtype invalido '{self.dtype}', use 'bfloat16' ou 'float32'")
        if not self.revision or not self.revision.strip():
            raise ValueError("revision nao pode ser vazio")
        for target in self.resolved_peft_target_modules():
            _expand_lora_target_for_estimate(target)


LORA_MIXER_PROJECTION_NAMES: tuple[str, ...] = (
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
)
LORA_LOOP_ADAPTER_TARGETS: tuple[str, ...] = (
    "loop_conditioning.up_proj",
    "loop_conditioning.down_proj",
)
LORA_ESTIMABLE_EXACT_TARGETS: frozenset[str] = frozenset(
    LORA_MIXER_PROJECTION_NAMES
    + tuple(f"mixer.{name}" for name in LORA_MIXER_PROJECTION_NAMES)
    + LORA_LOOP_ADAPTER_TARGETS
)


def _expand_lora_target_for_estimate(target: str) -> tuple[str, ...]:
    """Validate and expand LoRA targets against Dory2's finite estimable projection set."""
    if not isinstance(target, str) or not target or any(ch in target for ch in "?[]"):
        raise ValueError(
            f"target_modules '{target}' nao possui estimativa estatica segura para Dory2. "
            "Use sufixos exatos conhecidos (ex.: mixer.up_proj), '*.mixer.*' ou '*_proj'."
        )
    if target == "*.mixer.*":
        return tuple(f"mixer.{name}" for name in LORA_MIXER_PROJECTION_NAMES)
    if target == "*_proj":
        mixer_targets = tuple(f"mixer.{name}" for name in LORA_MIXER_PROJECTION_NAMES)
        return mixer_targets + ("up_proj", "down_proj")
    if "*" not in target:
        if target in LORA_ESTIMABLE_EXACT_TARGETS:
            return (target,)
        raise ValueError(
            f"target_modules '{target}' nao e um alvo estimavel conhecido para Dory2. "
            "Use sufixos exatos conhecidos (ex.: mixer.up_proj, loop_conditioning.up_proj), '*.mixer.*' ou '*_proj'."
        )
    if target.count("*") == 1 and target.startswith("*"):
        candidate = target[1:]
        if candidate.startswith("."):
            candidate = candidate[1:]
        if candidate in LORA_ESTIMABLE_EXACT_TARGETS:
            return (candidate,)
    raise ValueError(
        f"target_modules wildcard '{target}' nao possui estimativa estatica segura para Dory2. "
        "Use sufixos exatos conhecidos (ex.: mixer.up_proj), '*.mixer.*' ou '*_proj'."
    )


def _canonical_lora_target_for_estimate(target: str) -> str:
    """Map exact built-in mixer suffixes to projection names without rejecting legacy suffixes."""
    if "*" not in target and target.startswith("mixer."):
        return target.removeprefix("mixer.")
    return target


def estimate_lora_trainable_params(cfg: Dory2TrainConfig) -> int:
    """Estimate number of trainable LoRA parameters for Dory2.0-4B."""
    raw_targets = tuple(cfg.resolved_target_modules())
    expanded_targets = tuple(
        expanded for target in raw_targets for expanded in _expand_lora_target_for_estimate(target)
    )
    targets = {_canonical_lora_target_for_estimate(target) for target in expanded_targets}
    r = cfg.lora_r
    h = DORY2_ARCH["hidden_size"]
    inter = DORY2_ARCH["intermediate_size"]
    q_dim = DORY2_ARCH["num_attention_heads"] * DORY2_ARCH["head_dim"]
    kv_dim = DORY2_ARCH["num_key_value_heads"] * DORY2_ARCH["head_dim"]
    val_dim = DORY2_ARCH["linear_num_value_heads"] * DORY2_ARCH["linear_value_head_dim"]
    key_dim = DORY2_ARCH["linear_num_key_heads"] * DORY2_ARCH["linear_key_head_dim"]
    m = DORY2_ARCH["linear_num_householder"]
    n_val_heads = DORY2_ARCH["linear_num_value_heads"]

    # Official 52-layer checkpoint layer_types: 6 full_attention, 23 linear_attention (GDP), 23 mlp
    n_attn, n_gdp, n_mlp = 6, 23, 23

    n_loop_conditioned = DORY2_ARCH["num_hidden_layers"] - DORY2_ARCH["n_input_layers"]
    loop_rank = DORY2_ARCH["loop_adapter_rank"]
    include_loop_up = any(target in {"up_proj", "loop_conditioning.up_proj"} for target in expanded_targets)
    include_loop_down = any(target in {"down_proj", "loop_conditioning.down_proj"} for target in expanded_targets)

    total = 0
    if "q_proj" in targets:
        total += n_attn * r * (h + q_dim) + n_gdp * r * (h + key_dim)
    if "k_proj" in targets:
        total += n_attn * r * (h + kv_dim) + n_gdp * r * (h + m * key_dim)
    if "v_proj" in targets:
        total += n_attn * r * (h + kv_dim) + n_gdp * r * (h + m * val_dim)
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
    if include_loop_up:
        total += n_loop_conditioned * r * (h + loop_rank)
    if "down_proj" in targets:
        total += n_mlp * r * (inter + h)
    if include_loop_down:
        total += n_loop_conditioned * r * (loop_rank + h)
    return total


def check_vram_fits_initialization(total_vram_gib: float, dtype: str = "bfloat16") -> tuple[bool, str]:
    """Verify whether a single GPU can even materialize Dory2.0-4B base weights at init."""
    scale = 1.0 if dtype == "bfloat16" else 2.0
    needed_gib = (DORY2_BF16_WEIGHT_GIB * scale) + 1.0
    if total_vram_gib < needed_gib:
        return (
            False,
            f"GPU tem {total_vram_gib:.2f} GiB de VRAM, insuficiente para materializar o Dory2.0-4B "
            f"em {dtype} na inicializacao (minimo ~{needed_gib:.2f} GiB: "
            f"{DORY2_BF16_WEIGHT_GIB * scale:.2f} GiB de pesos + overhead CUDA). "
            "Offload por bloco/CPU com FSDP2+DeviceMesh+meta-init ainda e experimento pendente; "
            "use uma GPU >= 16 GB ou FSDP2 multi-GPU.",
        )
    return True, "ok"


def estimate_vram_budget(cfg: Dory2TrainConfig) -> dict[str, Any]:
    """Analytical single-GPU VRAM estimate grounded in Dory2.0-4B's 7.67 GiB BF16 weights."""
    bytes_per_weight = 2.0 if cfg.dtype == "bfloat16" else 4.0
    base_weights_gib = (DORY2_BF16_WEIGHT_BYTES * (bytes_per_weight / 2.0)) / (1024.0**3)

    lora_params = estimate_lora_trainable_params(cfg)
    # LoRA weights + grads + Adam m & v ~= 16 bytes/param
    lora_and_optim_gib = (lora_params * 16.0) / (1024.0**3)

    exec_layers = (
        DORY2_ARCH["n_input_layers"]
        + DORY2_ARCH["n_recurrent_layers"] * cfg.num_loops
        + DORY2_ARCH["n_output_layers"]
    )
    tokens = cfg.micro_batch_size * cfg.max_seq_len
    h = DORY2_ARCH["hidden_size"]
    vocab = DORY2_ARCH["vocab_size"]

    if cfg.checkpoint_group_size > 0:
        n_saved = math.ceil(exec_layers / cfg.checkpoint_group_size) + cfg.checkpoint_free_layers
        act_bytes = (n_saved * tokens * h * 2) + (cfg.checkpoint_group_size * tokens * h * 16)
    else:
        act_bytes = exec_layers * tokens * h * 18

    logits_bytes = tokens * vocab * 4
    activations_gib = (act_bytes + logits_bytes) / (1024.0**3)

    cuda_overhead_gib = 0.65
    total_vram_gib = base_weights_gib + lora_and_optim_gib + activations_gib + cuda_overhead_gib
    usable_vram_gib = max(0.0, cfg.vram_gb - 0.5)
    fits_init, init_msg = check_vram_fits_initialization(cfg.vram_gb, cfg.dtype)
    fits_single_gpu = fits_init and (total_vram_gib <= usable_vram_gib)

    warnings: list[str] = []
    if not fits_init:
        warnings.append(init_msg)
    elif not fits_single_gpu:
        warnings.append(
            f"Pico estimado ({total_vram_gib:.2f} GiB) excede VRAM utilizavel ({usable_vram_gib:.2f} GiB). "
            "Reduza --max-seq-len, --micro-batch-size ou --num-loops."
        )

    return {
        "base_weights_gib": round(base_weights_gib, 3),
        "lora_trainable_params": lora_params,
        "lora_and_optim_gib": round(lora_and_optim_gib, 3),
        "activations_and_logits_gib": round(activations_gib, 3),
        "cuda_overhead_gib": round(cuda_overhead_gib, 3),
        "estimated_peak_vram_gib": round(total_vram_gib, 3),
        "target_vram_gb": cfg.vram_gb,
        "usable_vram_gib": round(usable_vram_gib, 3),
        "fits_initialization": fits_init,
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


class SFTCompletionValidationError(ValueError):
    """Completion bruta estruturalmente incompleta antes de receber terminador."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


def completion_terminator_strings(tokenizer: TokenizerLike | None = None) -> tuple[str, ...]:
    """Textos de terminadores de turno reconhecidos na validação estrutural."""
    terms: list[str] = [IM_END, END_OF_TEXT]
    if tokenizer is not None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if isinstance(eos_token, str) and eos_token.strip() and eos_token not in terms:
            terms.append(eos_token)
    return tuple(sorted(terms, key=len, reverse=True))


def validate_sft_completion_structure(
    completion: str,
    *,
    terminator_strings: tuple[str, ...] = (),
) -> None:
    """Rejeita completion já truncada antes de acrescentar `<|im_end|>`/EOS.

    Somente um `<think>` no início é estrutural. Tags em qualquer outra posição são
    texto literal da resposta (por exemplo dentro de código). Terminadores no fim são
    removidos apenas para a validação, sem reescrever a completion original.
    """
    terms = terminator_strings or completion_terminator_strings()
    if not isinstance(completion, str):
        raise SFTCompletionValidationError("invalid_completion_type", "completion não é uma string")
    core = completion.strip()
    while core:
        stripped = core.rstrip()
        removed = False
        for term in terms:
            if term and stripped.endswith(term):
                core = stripped[: -len(term)].rstrip()
                removed = True
                break
        if not removed:
            core = stripped
            break
    if not core:
        raise SFTCompletionValidationError(
            "empty_completion", "completion vazia ou composta apenas por terminador"
        )
    if not core.startswith(THINK_OPEN):
        return
    close_at = core.find(THINK_CLOSE, len(THINK_OPEN))
    if close_at < 0:
        raise SFTCompletionValidationError(
            "truncated_unclosed_think", "completion inicia <think> mas não contém </think>"
        )
    answer = core[close_at + len(THINK_CLOSE) :]
    if not answer.strip():
        raise SFTCompletionValidationError(
            "missing_final_answer", "completion fecha </think> sem resposta final"
        )


def format_dory2_assistant_completion(
    completion: str,
    *,
    normalize_missing_think: bool = False,
    terminator_strings: tuple[str, ...] = (),
) -> str:
    """Format validated raw assistant completion + <|im_end|> terminator."""
    validate_sft_completion_structure(completion, terminator_strings=terminator_strings)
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
    """Tokenize one SFT record with strict assistant-only loss masking (-100 on prompt)."""
    prefix_text = format_dory2_prompt_prefix(record.prompt, system_prompt=system_prompt)
    completion_text = format_dory2_assistant_completion(
        record.completion,
        normalize_missing_think=normalize_missing_think,
        terminator_strings=completion_terminator_strings(tokenizer),
    )

    prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion_text, add_special_tokens=False))

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not completion_ids or eos_id not in completion_ids[-2:]):
        completion_ids.append(int(eos_id))

    terminator_ids = supervised_terminator_token_ids(tokenizer)
    im_end_id = im_end_token_id(tokenizer)
    completion_terminator_positions = []
    if im_end_id is not None:
        completion_terminator_positions = [
            idx for idx, token_id in enumerate(completion_ids) if token_id == im_end_id
        ]
    if not completion_terminator_positions:
        completion_terminator_positions = [
            idx for idx, token_id in enumerate(completion_ids) if token_id in terminator_ids
        ]
    final_terminator_index = (
        len(prompt_ids) + completion_terminator_positions[-1]
        if completion_terminator_positions
        else None
    )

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
        final_terminator_index=final_terminator_index,
    )


def collate_microbatch(
    examples: list[EncodedSFTExample],
    *,
    pad_token_id: int = DORY2_ARCH["pad_token_id"],
) -> dict[str, Any]:
    """Right-pad a list of EncodedSFTExample into a dense micro-batch dict."""
    if not examples:
        raise ValueError("collate_microbatch recebeu lista vazia")
    max_len = max(len(e.input_ids) for e in examples)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    batch_labels: list[list[int]] = []
    supervised_total = 0
    for ex in examples:
        pad_n = max_len - len(ex.input_ids)
        batch_ids.append(ex.input_ids + [pad_token_id] * pad_n)
        batch_mask.append(ex.attention_mask + [0] * pad_n)
        batch_labels.append(ex.labels + [IGNORE_INDEX] * pad_n)
        supervised_total += ex.supervised_tokens
    return {
        "task_ids": [ex.task_id for ex in examples],
        "input_ids": batch_ids,
        "attention_mask": batch_mask,
        "labels": batch_labels,
        "batch_size": len(examples),
        "seq_len": max_len,
        "supervised_tokens": supervised_total,
    }


def build_epoch_order(num_examples: int, seed: int, epoch: int) -> list[int]:
    """Deterministic per-epoch sample permutation so resume continues exact order."""
    order = list(range(num_examples))
    rng = random.Random(seed + epoch * 100_003)
    rng.shuffle(order)
    return order


def iter_microbatches(
    examples: list[EncodedSFTExample],
    order: list[int],
    micro_batch_size: int,
) -> list[list[EncodedSFTExample]]:
    """Slice an epoch's ordered examples into micro-batches (keeping trailing partial micro-batch)."""
    batches: list[list[EncodedSFTExample]] = []
    for start in range(0, len(order), micro_batch_size):
        end = start + micro_batch_size
        chunk_idx = order[start:end]
        batches.append([examples[i] for i in chunk_idx])
    return batches


def iter_step_groups(
    microbatches: list[list[EncodedSFTExample]],
    grad_accum_steps: int,
) -> list[list[list[EncodedSFTExample]]]:
    """Group micro-batches into optimizer-step chunks, preserving any final partial group."""
    groups: list[list[list[EncodedSFTExample]]] = []
    for start in range(0, len(microbatches), grad_accum_steps):
        end = start + grad_accum_steps
        groups.append(microbatches[start:end])
    return groups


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


def im_end_token_id(tokenizer: TokenizerLike) -> int | None:
    """Return atomic `<|im_end|>` id, never mistaking tokenizer `unk` for IM_END."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            token_id = convert(IM_END)
        except Exception:
            token_id = None
        if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id:
            return token_id
    encoded_end = tokenizer.encode(IM_END, add_special_tokens=False)
    if len(encoded_end) == 1:
        token_id = int(encoded_end[0])
        if token_id != unk_id:
            return token_id
    return None


def supervised_terminator_token_ids(tokenizer: TokenizerLike) -> set[int]:
    """IDs that close an assistant turn (`<|im_end|>` and/or EOS) for supervision validation."""
    ids: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        ids.add(int(eos_id))
    im_end_id = im_end_token_id(tokenizer)
    if im_end_id is not None:
        ids.add(im_end_id)
    return ids


def encoding_discard_message(summary: dict[str, Any]) -> str:
    """Compact discard breakdown used when a dataset/split is fully filtered out."""
    message = (
        "descartes: "
        f"zero_supervision={summary.get('skipped_zero_supervised', 0)}, "
        f"truncated_incomplete={summary.get('skipped_truncated_incomplete', 0)}, "
        f"missing_terminator={summary.get('skipped_missing_terminator', 0)}, "
        f"invalid_completion={summary.get('skipped_invalid_completion', 0)}"
    )
    reasons = summary.get("invalid_completion_reasons") or {}
    if reasons:
        detail = ",".join(f"{reason}:{reasons[reason]}" for reason in sorted(reasons))
        message += f" (invalid_reasons={detail})"
    return message


def encode_dataset(
    records: Iterable[SFTTrainingRecord],
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int,
    system_prompt: str = "",
    normalize_missing_think: bool = False,
) -> tuple[list[EncodedSFTExample], dict[str, Any]]:
    """Encode records, keeping assistant sequences supervised through EOS/`<|im_end|>`.

    A raw completion that is already truncated before formatting (unclosed initial `<think>`,
    no answer after `</think>`, empty or terminator-only) is rejected before `<|im_end|>`/EOS
    can make it look valid; `encode_sft_example` raises and dataset encoding records the reason.
    A sample truncated by `max_seq_len` before its turn terminator is discarded rather than trained
    partially: keeping a prefix of the completion can supervise an open `<think>` without
    `</think>`, an answer or a turn terminator. Only the final terminator of the formatted completion
    closes the turn; an earlier `<|im_end|>` quoted inside reasoning is not a terminator.
    Truncation after that final terminator is safe because the formatted completion only has
    trailing whitespace/EOS padding after that point. Discard counters are deliberately
    disjoint and sum to `discarded_total`.
    """
    examples: list[EncodedSFTExample] = []
    input_count = 0
    skipped_zero_supervised = 0
    skipped_truncated_incomplete = 0
    skipped_missing_terminator = 0
    skipped_invalid_completion = 0
    invalid_completion_reasons: dict[str, int] = {}
    truncated_count = 0
    kept_truncated = 0
    total_prompt_tokens = 0
    total_supervised_tokens = 0

    for rec in records:
        input_count += 1
        try:
            ex = encode_sft_example(
                rec,
                tokenizer,
                max_seq_len=max_seq_len,
                system_prompt=system_prompt,
                normalize_missing_think=normalize_missing_think,
            )
        except SFTCompletionValidationError as exc:
            skipped_invalid_completion += 1
            invalid_completion_reasons[exc.reason] = invalid_completion_reasons.get(exc.reason, 0) + 1
            continue
        if ex.truncated:
            truncated_count += 1
        if ex.supervised_tokens == 0:
            skipped_zero_supervised += 1
            continue
        has_terminator = (
            ex.final_terminator_index is not None and len(ex.input_ids) > ex.final_terminator_index
        )
        if ex.truncated and not has_terminator:
            skipped_truncated_incomplete += 1
            continue
        if not has_terminator:
            skipped_missing_terminator += 1
            continue
        if ex.truncated:
            kept_truncated += 1
        total_prompt_tokens += ex.prompt_tokens
        total_supervised_tokens += ex.supervised_tokens
        examples.append(ex)

    discarded_total = (
        skipped_zero_supervised
        + skipped_truncated_incomplete
        + skipped_missing_terminator
        + skipped_invalid_completion
    )
    summary = {
        "input_records": input_count,
        "encoded": len(examples),
        "discarded_total": discarded_total,
        "skipped_zero_supervised": skipped_zero_supervised,
        "skipped_truncated_incomplete": skipped_truncated_incomplete,
        "skipped_missing_terminator": skipped_missing_terminator,
        "skipped_invalid_completion": skipped_invalid_completion,
        "invalid_completion_reasons": invalid_completion_reasons,
        # Diagnostic count of over-length inputs; only ones truncated after the terminator are kept.
        "truncated": truncated_count,
        "kept_truncated": kept_truncated,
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


def verify_base_frozen_and_lora_trainable(model: Any) -> dict[str, int]:
    """Contract check: every non-LoRA base parameter MUST be frozen, and >=1 LoRA param trainable."""
    trainable_lora = 0
    frozen_base = 0
    unfrozen_base: list[str] = []

    for name, param in model.named_parameters():
        is_lora = "lora_" in name
        if is_lora:
            if getattr(param, "requires_grad", False):
                trainable_lora += 1
        else:
            if getattr(param, "requires_grad", False):
                unfrozen_base.append(name)
            else:
                frozen_base += 1

    if unfrozen_base:
        preview = ", ".join(unfrozen_base[:5])
        raise RuntimeError(
            f"Contrato violado: {len(unfrozen_base)} parametros da base estao descongelados ({preview})"
        )
    if trainable_lora == 0:
        raise RuntimeError("Contrato violado: nenhum parametro LoRA (lora_*) esta treinavel")

    return {"trainable_lora_tensors": trainable_lora, "frozen_base_tensors": frozen_base}


def extract_lora_adapter_state(model: Any) -> dict[str, Any]:
    """Return ONLY trainable LoRA adapter tensors (never base model weights)."""
    verify_base_frozen_and_lora_trainable(model)
    adapter: dict[str, Any] = {}
    for name, param in model.named_parameters():
        if "lora_" in name and getattr(param, "requires_grad", False):
            val = param.detach().cpu() if hasattr(param, "detach") else param
            adapter[name] = val
    return adapter


def extract_or_compute_loss(output: Any, labels: Any, *, loss_fn: Callable[[Any, Any], Any] | None = None) -> Any:
    """Extract `loss` from NeMo `Dory2ForCausalLM` output, or compute shifted CE from `logits`.

    Upstream `Dory2ForCausalLM.forward(..., labels=labels)` returns `CausalLMOutputWithPast(loss=..., logits=...)`
    when `compute_logits=True`. If a wrapper/model returns only `logits` (`loss is None`), this falls back
    to shifted cross-entropy (`logits[..., :-1, :]` vs `labels[..., 1:]`, `ignore_index=-100`).
    """
    loss = output.get("loss") if isinstance(output, dict) else getattr(output, "loss", None)
    if loss is not None:
        return loss

    logits = output.get("logits") if isinstance(output, dict) else getattr(output, "logits", None)
    if logits is None:
        raise RuntimeError("Saida do modelo nao contem 'loss' nem 'logits'")

    if loss_fn is not None:
        return loss_fn(logits, labels)

    import torch.nn.functional as F  # type: ignore

    shift_logits = logits[..., :-1, :].float().reshape(-1, logits.shape[-1])
    shift_labels = labels[..., 1:].reshape(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)


def build_nemo_automodel_recipe_template(cfg: Dory2TrainConfig) -> dict[str, Any]:
    """Build a REFERENCE NeMo AutoModel SFT LoRA YAML template (requires adding dataset/dataloader)."""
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

    target_modules = cfg.resolved_peft_target_modules()
    peft_section: dict[str, Any] = {
        "_target_": "nemo_automodel.components._peft.lora.PeftConfig",
        "target_modules": list(target_modules),
        "dim": cfg.lora_r,
        "alpha": cfg.lora_alpha,
        "dropout": cfg.lora_dropout,
        "use_memory_efficient_lora": cfg.use_memory_efficient_lora,
        "use_triton": cfg.use_triton_lora,
    }

    return {
        "template_status": "REFERENCE_ONLY_ADD_DATASET_AND_DATALOADER_BEFORE_AUTOMODEL_CLI",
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
        "peft": peft_section,
        "checkpoint": {
            "enabled": True,
            "checkpoint_dir": str(Path(cfg.output_dir) / "nemo_checkpoints"),
            "model_save_format": "safetensors",
            "save_consolidated": False,
        },
        "distributed": {
            "strategy": "fsdp2",
            "dp_size": "none",
            "tp_size": 1,
            "cp_size": 1,
            "sequence_parallel": False,
            "activation_checkpointing": False,
        },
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


def export_nemo_recipe_yaml(cfg: Dory2TrainConfig, out_path: str | Path) -> Path:
    """Write reference NeMo AutoModel YAML template to disk."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    recipe = build_nemo_automodel_recipe_template(cfg)
    header = (
        "# TEMPLATE DE REFERENCIA NeMo AutoModel (NAO executavel diretamente sem secao dataset/dataloader).\n"
        "# Para rodar com o JSONL padrao {task_id, prompt, completion}, use `python -m scripts.dory2_train`.\n"
    )
    dest.write_text(header + yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """Cosine decay multiplier with optional linear warmup."""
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
    next_group_idx: int,
    best_val_loss: float | None,
    cfg: Dory2TrainConfig,
    extra_state: dict[str, Any] | None = None,
    model: Any | None = None,
    optimizer: Any | None = None,
) -> Path:
    """Save trainer cursor/state + ONLY trainable LoRA adapter weights (never base weights)."""
    ckpt_dir = Path(output_dir) / f"step-{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    saved_lora_keys: list[str] = []
    if model is not None:
        lora_state = extract_lora_adapter_state(model)
        saved_lora_keys = sorted(lora_state.keys())
        if not isinstance(model, _DryRunLoRAModel):
            import torch  # type: ignore

            try:
                from safetensors.torch import save_file  # type: ignore

                save_file(lora_state, str(ckpt_dir / "lora_adapter.safetensors"))
            except ImportError:
                torch.save(lora_state, ckpt_dir / "lora_adapter.pt")
        else:
            serializable = {
                k: (v.to_serializable() if hasattr(v, "to_serializable") else v)
                for k, v in lora_state.items()
            }
            (ckpt_dir / "lora_adapter.json").write_text(
                json.dumps(serializable, indent=2),
                encoding="utf-8",
            )

    if optimizer is not None:
        if not isinstance(optimizer, _DryRunOptimizer):
            import torch  # type: ignore

            torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
        elif hasattr(optimizer, "state_dict"):
            (ckpt_dir / "optimizer.json").write_text(
                json.dumps(optimizer.state_dict(), indent=2),
                encoding="utf-8",
            )

    state: dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "next_group_idx": next_group_idx,
        "best_val_loss": best_val_loss,
        "saved_lora_keys": saved_lora_keys,
        "saved_at_unix": time.time(),
        "config": asdict(cfg),
    }
    if extra_state:
        state["extra"] = extra_state
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return ckpt_dir


def load_trainer_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: Any | None = None,
    optimizer: Any | None = None,
) -> dict[str, Any]:
    """Restore trainer state/cursor + LoRA adapter weights and optimizer state."""
    path = Path(ckpt_dir)
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))

    if model is not None:
        expected_keys = {k for k, v in model.named_parameters() if v.requires_grad and "lora_" in k}
        sf_path = path / "lora_adapter.safetensors"
        pt_path = path / "lora_adapter.pt"
        js_path = path / "lora_adapter.json"
        if isinstance(model, _DryRunLoRAModel):
            adapter = json.loads(js_path.read_text(encoding="utf-8"))
        elif sf_path.exists():
            from safetensors.torch import load_file  # type: ignore

            adapter = load_file(str(sf_path))
        elif pt_path.exists():
            import torch  # type: ignore

            adapter = torch.load(pt_path, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"Adaptador LoRA ausente em {path}")
        if set(adapter) != expected_keys:
            raise ValueError("Adaptador LoRA incompatível com o modelo")
        if isinstance(model, _DryRunLoRAModel):
            model.load_lora_state_dict(adapter)
        else:
            model.load_state_dict(adapter, strict=False)

    if optimizer is not None:
        opt_pt = path / "optimizer.pt"
        opt_js = path / "optimizer.json"
        if isinstance(optimizer, _DryRunOptimizer):
            optimizer.load_state_dict(json.loads(opt_js.read_text(encoding="utf-8")))
        else:
            import torch  # type: ignore

            optimizer.load_state_dict(torch.load(opt_pt, map_location="cpu", weights_only=True))

    return state


def append_metric(output_dir: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSONL metric record to `<output_dir>/metrics.jsonl`."""
    metrics_path = Path(output_dir) / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_real_dory2_model_and_tokenizer(
    cfg: Dory2TrainConfig,
    *,
    deps: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Load official Dory2ForCausalLM via NeMo AutoModel, enforce init VRAM preflight & LoRA freeze.

    Accepts optional `deps` injection for CPU contract testing without downloading weights.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg.validate()

    if deps is None:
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
                "(NVIDIA NeMo AutoModel @ 5ce6040c, torch >= 2.10, transformers == 5.22.2) "
                "ou execute com --dry-run para validacao em CPU."
            ) from exc
    else:
        torch = deps["torch"]
        AutoTokenizer = deps["AutoTokenizer"]
        NeMoAutoModelForCausalLM = deps["NeMoAutoModelForCausalLM"]
        PeftConfig = deps["PeftConfig"]
        apply_lora_to_linear_modules = deps["apply_lora_to_linear_modules"]
        BackendConfig = deps["BackendConfig"]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA nao detectada. Para validar pipeline, mascaras, save/resume em CPU, use --dry-run."
        )

    props = torch.cuda.get_device_properties(0)
    total_vram_gib = props.total_memory / (1024.0**3)
    fits_init, init_msg = check_vram_fits_initialization(total_vram_gib, cfg.dtype)
    if not fits_init:
        raise RuntimeError(init_msg)

    torch_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    if getattr(tokenizer, "pad_token_id", None) is None:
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

    target_modules = cfg.resolved_peft_target_modules()
    peft_cfg = PeftConfig(
        target_modules=list(target_modules),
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

    verify_base_frozen_and_lora_trainable(model)
    model.to(torch.device("cuda", torch.cuda.current_device()))
    return model, tokenizer


def train_model_loop(
    cfg: Dory2TrainConfig,
    *,
    model: Any,
    optimizer: Any,
    train_examples: list[EncodedSFTExample],
    val_examples: list[EncodedSFTExample],
    resume_ckpt: Path | None,
    pad_token_id: int = DORY2_ARCH["pad_token_id"],
    tensorize_batch: Callable[[dict[str, Any]], tuple[Any, Any, Any]],
    backward_step: Callable[[Any, int], float],
    optimizer_step: Callable[[Any, float, float], None],
    eval_microbatch_loss: Callable[[Any, dict[str, Any]], float],
    peak_vram_fn: Callable[[], float] | None = None,
    mode_label: str = "real_gpu",
) -> dict[str, Any]:
    """Unified training loop supporting micro-batching, partial last group, max_steps, and exact resume."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    verify_base_frozen_and_lora_trainable(model)

    start_step = 0
    resume_epoch = 1
    resume_group_idx = 0
    best_val_loss: float | None = None

    # Vincula o cursor à sequência tokenizada, inclusive máscara e ordem das tarefas.
    signature = hashlib.sha256()
    for split in (train_examples, val_examples):
        signature.update(str(len(split)).encode())
        for example in split:
            signature.update(json.dumps([example.task_id, example.input_ids, example.labels]).encode())
    run_info = {"mode": mode_label, "data_sha256": signature.hexdigest()}

    if resume_ckpt is not None:
        saved = load_trainer_checkpoint(resume_ckpt)
        if saved.get("extra") != run_info:
            raise ValueError("Modo de treino ou dados incompatíveis com o checkpoint")
        for key in ("model_id", "revision", "seed", "num_loops", "use_loop_schedule",
                    "micro_batch_size", "grad_accum_steps", "lora_r", "lora_alpha", "lora_dropout"):
            if saved["config"][key] != getattr(cfg, key):
                raise ValueError(f"Checkpoint incompatível com {key}")
        state = load_trainer_checkpoint(resume_ckpt, model=model, optimizer=optimizer)
        start_step = int(state["step"])
        resume_epoch = int(state.get("epoch", 1))
        resume_group_idx = int(state.get("next_group_idx", 0))
        best_val_loss = state.get("best_val_loss")

    microbatches_per_epoch = max(1, math.ceil(len(train_examples) / cfg.micro_batch_size))
    steps_per_epoch = max(1, math.ceil(microbatches_per_epoch / cfg.grad_accum_steps))
    total_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    def _run_validation() -> float | None:
        if not val_examples:
            return None
        if hasattr(model, "eval"):
            model.eval()
        total_nll = 0.0
        total_toks = 0
        val_order = list(range(len(val_examples)))
        for mb in iter_microbatches(val_examples, val_order, cfg.micro_batch_size):
            batch = collate_microbatch(mb, pad_token_id=pad_token_id)
            if batch["seq_len"] < 2 or batch["supervised_tokens"] == 0:
                continue
            loss_val = float(eval_microbatch_loss(model, batch))
            if math.isfinite(loss_val):
                weight = max(1, batch["supervised_tokens"])
                total_nll += loss_val * weight
                total_toks += weight
        if hasattr(model, "train"):
            model.train()
        return (total_nll / total_toks) if total_toks > 0 else None

    step = start_step
    steps_executed = 0
    last_train_loss: float | None = None
    last_val_loss: float | None = best_val_loss
    saved_checkpoints: list[str] = []
    seen_task_ids: list[str] = []

    if hasattr(model, "train"):
        model.train()

    for epoch in range(resume_epoch, cfg.epochs + 1):
        if step >= total_steps:
            break
        order = build_epoch_order(len(train_examples), cfg.seed, epoch)
        microbatches = iter_microbatches(train_examples, order, cfg.micro_batch_size)
        groups = iter_step_groups(microbatches, cfg.grad_accum_steps)

        start_g = resume_group_idx if epoch == resume_epoch else 0
        for g_idx in range(start_g, len(groups)):
            if step >= total_steps:
                break
            group = groups[g_idx]
            group_size = len(group)
            if hasattr(optimizer, "zero_grad"):
                optimizer.zero_grad(set_to_none=True)

            # Deterministic per-step loop count (fixed or mixed-depth 1..cfg.num_loops)
            if cfg.use_loop_schedule:
                loop_rng = random.Random(cfg.seed + (step + 1) * 7919)
                step_loops = loop_rng.randint(1, cfg.num_loops)
            else:
                step_loops = cfg.num_loops

            accum_loss = 0.0
            for mb in group:
                batch = collate_microbatch(mb, pad_token_id=pad_token_id)
                seen_task_ids.extend(batch["task_ids"])
                ids, mask, lbl = tensorize_batch(batch)
                out = model(
                    input_ids=ids,
                    attention_mask=mask,
                    labels=lbl,
                    use_cache=False,
                    num_loops=step_loops,
                )
                loss = extract_or_compute_loss(out, lbl)
                accum_loss += backward_step(loss, group_size)
                # Libera os logits do vocabulário completo antes do próximo forward.
                del out, loss

            lr_now = cfg.lr * cosine_lr_multiplier(step, total_steps, cfg.warmup_steps, min_ratio)
            optimizer_step(optimizer, lr_now, cfg.max_grad_norm)

            step += 1
            steps_executed += 1
            last_train_loss = round(accum_loss, 6)

            next_epoch = epoch + 1 if (g_idx + 1) >= len(groups) else epoch
            next_g_idx = 0 if (g_idx + 1) >= len(groups) else (g_idx + 1)

            metric_row: dict[str, Any] = {
                "split": "train",
                "epoch": epoch,
                "step": step,
                "loss": last_train_loss,
                "lr": lr_now,
                "num_loops": step_loops,
                "group_microbatches": group_size,
            }
            if peak_vram_fn is not None:
                metric_row["peak_vram_gib"] = peak_vram_fn()
            append_metric(out_dir, metric_row)

            if val_examples and (step % cfg.val_every_steps == 0 or step == total_steps):
                vloss = _run_validation()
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
                    epoch=next_epoch,
                    next_group_idx=next_g_idx,
                    best_val_loss=best_val_loss,
                    cfg=cfg,
                    extra_state=run_info,
                    model=model,
                    optimizer=optimizer,
                )
                saved_checkpoints.append(str(ckpt))

    return {
        "mode": mode_label,
        "start_step": start_step,
        "end_step": step,
        "steps_executed": steps_executed,
        "seen_task_ids": seen_task_ids,
        "last_train_loss": last_train_loss,
        "last_val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "saved_checkpoints": saved_checkpoints,
    }


class _DryRunScalarParam:
    """Tiny pure-Python parameter double so dry-run exercises the EXACT unified train_model_loop."""

    def __init__(self, value: float, requires_grad: bool) -> None:
        self.value = float(value)
        self.grad = 0.0
        self.requires_grad = requires_grad

    def to_serializable(self) -> float:
        return self.value


class _DryRunLoRAModel:
    """Tiny deterministic CPU model double implementing Dory2ForCausalLM's forward/LoRA contract."""

    def __init__(self, seed: int = 1111) -> None:
        rng = random.Random(seed)
        self._params: dict[str, _DryRunScalarParam] = {
            "model.layers.0.mixer.q_proj.weight": _DryRunScalarParam(1.0, requires_grad=False),
            "model.layers.0.mixer.q_proj.lora_A.weight": _DryRunScalarParam(
                rng.uniform(0.05, 0.2), requires_grad=True
            ),
            "model.layers.0.mixer.q_proj.lora_B.weight": _DryRunScalarParam(0.0, requires_grad=True),
            "lm_head.weight": _DryRunScalarParam(1.0, requires_grad=False),
        }
        self.recorded_calls: list[dict[str, Any]] = []
        self.training = True

    def named_parameters(self) -> list[tuple[str, _DryRunScalarParam]]:
        return list(self._params.items())

    def load_lora_state_dict(self, data: dict[str, float]) -> None:
        for k, v in data.items():
            if k in self._params and "lora_" in k:
                self._params[k].value = float(v)

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def __call__(
        self,
        *,
        input_ids: list[list[int]],
        attention_mask: list[list[int]],
        labels: list[list[int]],
        use_cache: bool = False,
        num_loops: int | None = None,
    ) -> dict[str, Any]:
        self.recorded_calls.append(
            {
                "batch_size": len(input_ids),
                "seq_len": len(input_ids[0]) if input_ids else 0,
                "use_cache": use_cache,
                "num_loops": num_loops,
            }
        )
        sup_tokens = sum(1 for row in labels for tok in row if tok != IGNORE_INDEX)
        a = self._params["model.layers.0.mixer.q_proj.lora_A.weight"]
        b = self._params["model.layers.0.mixer.q_proj.lora_B.weight"]
        # Smooth convex surrogate over supervised tokens so loss decreases with Adam/SGD updates
        target = 0.5
        pred = a.value * b.value
        loss = (pred - target) ** 2 + 0.01 * math.log(max(2, sup_tokens + 1))
        return {"loss": (loss, a, b, pred - target), "logits": None}


class _DryRunOptimizer:
    def __init__(self, params: list[_DryRunScalarParam], lr: float) -> None:
        self.params = params
        self.lr = lr
        self.step_count = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = 0.0

    def step(self, lr: float, max_grad_norm: float) -> None:
        self.lr = lr
        norm = math.sqrt(sum(p.grad * p.grad for p in self.params))
        scale = min(1.0, max_grad_norm / norm) if norm > 0 else 1.0
        for p in self.params:
            p.value -= lr * p.grad * scale
        self.step_count += 1

    def state_dict(self) -> dict[str, Any]:
        return {"lr": self.lr, "step_count": self.step_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lr = float(state.get("lr", self.lr))
        self.step_count = int(state.get("step_count", 0))


def _run_dry_run_via_unified_loop(
    cfg: Dory2TrainConfig,
    train_examples: list[EncodedSFTExample],
    val_examples: list[EncodedSFTExample],
    resume_ckpt: Path | None,
) -> dict[str, Any]:
    """Run the EXACT unified train_model_loop on CPU using the tiny LoRA model double."""
    model = _DryRunLoRAModel(seed=cfg.seed)
    trainable = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = _DryRunOptimizer(trainable, lr=cfg.lr)

    def _tensorize(batch: dict[str, Any]) -> tuple[Any, Any, Any]:
        return batch["input_ids"], batch["attention_mask"], batch["labels"]

    def _backward(loss_bundle: Any, group_size: int) -> float:
        loss_val, a, b, err = loss_bundle
        scale = 1.0 / max(1, group_size)
        # d/da ((a*b - target)^2) = 2 * err * b ; d/db = 2 * err * a
        a.grad += (2.0 * err * b.value) * scale
        b.grad += (2.0 * err * a.value) * scale
        return float(loss_val) * scale

    def _opt_step(opt: _DryRunOptimizer, lr_now: float, max_grad_norm: float) -> None:
        opt.step(lr_now, max_grad_norm)

    def _eval_mb(m: _DryRunLoRAModel, batch: dict[str, Any]) -> float:
        out = m(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
            num_loops=cfg.num_loops,
        )
        return float(out["loss"][0])

    return train_model_loop(
        cfg,
        model=model,
        optimizer=optimizer,
        train_examples=train_examples,
        val_examples=val_examples,
        resume_ckpt=resume_ckpt,
        tensorize_batch=_tensorize,
        backward_step=_backward,
        optimizer_step=_opt_step,
        eval_microbatch_loss=_eval_mb,
        mode_label="dry_run_cpu",
    )


def _run_real_gpu_via_unified_loop(
    cfg: Dory2TrainConfig,
    model: Any,
    tokenizer: Any,
    train_examples: list[EncodedSFTExample],
    val_examples: list[EncodedSFTExample],
    resume_ckpt: Path | None,
) -> dict[str, Any]:
    """Run the unified train_model_loop on CUDA with real PyTorch tensors."""
    import torch  # type: ignore

    device = torch.device("cuda", torch.cuda.current_device())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=cfg.lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = DORY2_ARCH["pad_token_id"]

    def _tensorize(batch: dict[str, Any]) -> tuple[Any, Any, Any]:
        return (
            torch.tensor(batch["input_ids"], dtype=torch.long, device=device),
            torch.tensor(batch["attention_mask"], dtype=torch.long, device=device),
            torch.tensor(batch["labels"], dtype=torch.long, device=device),
        )

    def _backward(loss_tensor: Any, group_size: int) -> float:
        scaled = loss_tensor / float(max(1, group_size))
        scaled.backward()
        return float(scaled.item())

    def _opt_step(opt: Any, lr_now: float, max_grad_norm: float) -> None:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.step()

    def _eval_mb(m: Any, batch: dict[str, Any]) -> float:
        with torch.no_grad():
            ids, mask, lbl = _tensorize(batch)
            out = m(
                input_ids=ids,
                attention_mask=mask,
                labels=lbl,
                use_cache=False,
                num_loops=cfg.num_loops,
            )
            loss_tensor = extract_or_compute_loss(out, lbl)
            return float(loss_tensor.item())

    def _peak_vram() -> float:
        return round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)

    return train_model_loop(
        cfg,
        model=model,
        optimizer=optimizer,
        train_examples=train_examples,
        val_examples=val_examples,
        resume_ckpt=resume_ckpt,
        pad_token_id=int(pad_id),
        tensorize_batch=_tensorize,
        backward_step=_backward,
        optimizer_step=_opt_step,
        eval_microbatch_loss=_eval_mb,
        peak_vram_fn=_peak_vram,
        mode_label="real_gpu",
    )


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
        if {r.task_id for r in records}.intersection(r.task_id for r in val_records):
            raise ValueError("task_id compartilhado entre treino e validação")
        train_records = records
    else:
        train_records, val_records = split_train_val(records, cfg.val_ratio, cfg.seed)
        val_data_stats = {"split_from_train": True, "num_records": len(val_records)}

    recipe_dest = Path(export_yaml_path) if export_yaml_path else (out_dir / "nemo_automodel_recipe_template.yaml")
    export_nemo_recipe_yaml(cfg, recipe_dest)

    resume_ckpt = resolve_resume_dir(cfg.resume, out_dir)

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
            raise ValueError(
                "Nenhum exemplo de treino restou apos tokenizacao/filtragem de sequencias incompletas ("
                + encoding_discard_message(train_enc_stats)
                + ")"
            )
        loop_result = _run_dry_run_via_unified_loop(cfg, train_examples, val_examples, resume_ckpt)
    else:
        import torch

        torch.manual_seed(cfg.seed)
        model, real_tok = load_real_dory2_model_and_tokenizer(cfg)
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
            raise ValueError(
                "Nenhum exemplo de treino restou apos tokenizacao/filtragem de sequencias incompletas ("
                + encoding_discard_message(train_enc_stats)
                + ")"
            )
        loop_result = _run_real_gpu_via_unified_loop(
            cfg, model, real_tok, train_examples, val_examples, resume_ckpt
        )

    summary = {
        "model_id": cfg.model_id,
        "revision": cfg.revision,
        "nemo_automodel_revision": NEMO_AUTOMODEL_REVISION,
        "output_dir": str(out_dir),
        "exported_recipe_template_yaml": str(recipe_dest),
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
