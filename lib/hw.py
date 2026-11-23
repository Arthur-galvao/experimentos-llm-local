"""Hardware detection and profile configuration (Section 1.1 of docs/arquivo/ESPEC_ANTIGRAVITY.md)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any, Literal

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

ProfileName = Literal["a100_80", "a100_40", "t4_16"]

# Limiares de VRAM (GiB): >= 65 -> a100_80; >= 20 -> a100_40; abaixo disso (T4/V100/RTX 16 GB) -> t4_16.
VRAM_A100_80_MIN_GIB = 65.0
VRAM_A100_40_MIN_GIB = 20.0


def profile_for_vram(vram_gb: float) -> ProfileName:
    """Bucket de perfil por VRAM total (GiB). `0`/desconhecido NÃO passa por aqui (CPU cai em 'a100_40')."""
    if vram_gb >= VRAM_A100_80_MIN_GIB:
        return "a100_80"
    if vram_gb >= VRAM_A100_40_MIN_GIB:
        return "a100_40"
    return "t4_16"


def bf16_supported() -> bool:
    """True se a GPU atual suporta bf16 nativo (Ampere+, capability >= 8.0). Sem torch/CUDA devolve False.

    Usa a compute capability (T4/RTX 20xx = 7.x não têm bf16 nativo; `torch.cuda.is_bf16_supported()` devolve True
    por emulação nessas placas, o que não serve para escolher a precisão de treino).
    """
    if torch is None:
        return False
    try:
        if not torch.cuda.is_available():
            return False
        return int(torch.cuda.get_device_capability(0)[0]) >= 8
    except Exception:
        return False



@dataclass(frozen=True)
class HardwareInfo:
    profile: ProfileName
    gpu_name: str
    vram_gb: float
    cuda_available: bool


def _query_nvidia_smi() -> tuple[str, float] | None:
    """Query GPU name and total memory (in GiB) using nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                gpu_name = parts[0]
                mem_mib = float(parts[1])
                return gpu_name, mem_mib / 1024.0
    except Exception:
        pass
    return None


def detect_hardware_info() -> HardwareInfo:
    """Detect current GPU and determine PROFILE = 'a100_80' | 'a100_40' | 't4_16'.

    >= 65 GiB -> 'a100_80' (A100-80GB / H100-80GB); >= 20 GiB -> 'a100_40' (A100-40GB, L4 24GB, RTX 24GB);
    < 20 GiB -> 't4_16' (T4/V100/RTX 16 GB, que estourariam a memória com a config do 'a100_40').
    Sem GPU NVIDIA (CPU) mantém 'a100_40' por compatibilidade.

    Consulta primeiro o `nvidia-smi` (subprocesso, NÃO inicializa o CUDA no processo: importar `lib` não pode
    inutilizar o fork do vLLM); só cai no `torch.cuda` se o nvidia-smi não existir.
    """
    cuda_ok = False
    if torch is not None:
        try:
            cuda_ok = bool(torch.cuda.is_available())  # não cria contexto CUDA
        except Exception:
            cuda_ok = False

    smi = _query_nvidia_smi()
    if smi is not None:
        gpu_name, vram_gb = smi
        return HardwareInfo(
            profile=profile_for_vram(vram_gb),
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            cuda_available=cuda_ok,
        )

    if cuda_ok:  # sem nvidia-smi (ex.: ambiente restrito): único caminho que toca o runtime CUDA
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024.0**3)
        return HardwareInfo(
            profile=profile_for_vram(vram_gb),
            gpu_name=props.name,
            vram_gb=round(vram_gb, 2),
            cuda_available=True,
        )

    return HardwareInfo(
        profile="a100_40",
        gpu_name="CPU / No NVIDIA GPU detected",
        vram_gb=0.0,
        cuda_available=False,
    )


def detect_hardware_profile() -> ProfileName:
    """Return 'a100_80', 'a100_40' or 't4_16' based on detected GPU memory."""
    return detect_hardware_info().profile


PROFILE: ProfileName = detect_hardware_profile()


# `max_seq_length` do SFT vs traces do F1a: o F1a limita a geração a 8192 tokens (CoT + resposta) mais o prompt
# (<= 3500). O a100_80 (8192) cobre a maioria; a100_40 (4096) e t4_16 (2048) TRUNCAM os traces longos.
# `lib.f1a.check_sft_truncation` avisa quantos exemplos passam do limite; o rollout da F1c para em 4096.
SFT_MAX_SEQ_LENGTH_LOW_VRAM = 2048

_HW_CONFIGS: dict[ProfileName, dict[str, dict[str, Any]]] = {
    "a100_80": {
        "sft": {
            "precision": "bf16",
            "peft_type": "lora",
            "lora_r": 32,
            "lora_alpha": 64,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 8192,
            "gradient_checkpointing": True,
            "optim": "adamw_torch_fused",
        },
        "grpo": {
            "precision": "bf16",
            "peft_type": "lora",
            "lora_r": 32,
            "lora_alpha": 64,
            "num_generations": 8,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "max_prompt_length": 1024,
            "max_completion_length": 4096,
            "gradient_checkpointing": True,
        },
        "eval": {
            "batch_size": 8,
        },
    },
    # 16 GiB (T4/V100): sem bf16 nativo na T4, então fp16 por padrão (use `bf16_supported()` para escolher).
    "t4_16": {
        "sft": {
            "precision": "fp16",
            "peft_type": "lora",
            "lora_r": 8,
            "lora_alpha": 16,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 32,
            "max_seq_length": SFT_MAX_SEQ_LENGTH_LOW_VRAM,
            "gradient_checkpointing": True,
            "optim": "adamw_torch",
        },
        "grpo": {
            "precision": "fp16",
            "peft_type": "lora",
            "lora_r": 8,
            "lora_alpha": 16,
            "num_generations": 4,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_prompt_length": 1024,
            "max_completion_length": 2048,
            "gradient_checkpointing": True,
        },
        "eval": {
            "batch_size": 1,
        },
    },
    "a100_40": {
        "sft": {
            "precision": "bf16",
            "peft_type": "lora",
            "lora_r": 16,
            "lora_alpha": 32,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 16,
            "max_seq_length": 4096,
            "gradient_checkpointing": True,
            "optim": "adamw_torch_fused",
        },
        "grpo": {
            "precision": "bf16",
            "peft_type": "lora",
            "lora_r": 16,
            "lora_alpha": 32,
            "num_generations": 4,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_prompt_length": 1024,
            "max_completion_length": 3072,
            "gradient_checkpointing": True,
        },
        "eval": {
            "batch_size": 4,
        },
    },
}


def get_hw_config(
    task: Literal["sft", "grpo", "eval"] = "eval",
    profile: ProfileName | None = None,
) -> dict[str, Any]:
    """Return hardware-adjusted configuration dictionary for the given task.

    O `precision` de `t4_16` é 'fp16'; nos demais perfis é 'bf16' (se `bf16_supported()` for False, troque por fp16).
    """
    active_profile: ProfileName = profile if profile is not None else detect_hardware_profile()
    if active_profile not in _HW_CONFIGS:
        raise ValueError(f"Unknown hardware profile: {active_profile}")
    if task not in _HW_CONFIGS[active_profile]:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(_HW_CONFIGS[active_profile])}")
    return dict(_HW_CONFIGS[active_profile][task])


def print_hardware_summary() -> HardwareInfo:
    """Print detected GPU and active profile."""
    info = detect_hardware_info()
    print(
        f"[hw] GPU: {info.gpu_name} | VRAM: {info.vram_gb:.2f} GiB | "
        f"CUDA: {info.cuda_available} | bf16: {bf16_supported()} -> PROFILE = '{info.profile}'"
    )
    return info
