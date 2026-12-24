"""Planejamento e verificação de inferência local Dory2.0 em GPUs de 8 GB.

O caminho suportado é llama.cpp CUDA com GGUF BF16 e offload parcial via
``-ngl``.  O módulo é deliberadamente conservador: por padrão apenas monta e
imprime comandos; processos locais só são criados pelo modo explícito de
execução.  A redução de ``-ngl`` ocorre exclusivamente quando há evidência
textual de OOM CUDA/GGML no stderr ou erro retornado pelo servidor.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.dory2_budget import (
    GDP_CONV_STATE_BYTES_PER_SEQUENCE,
    GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE,
    MAX_GPU_LAYERS,
    NUM_HIDDEN_LAYERS,
    SAFETENSORS_INDEX_TOTAL_BYTES,
    InferenceInputs,
    estimate_inference as budget_estimate_inference,
    gdp_state_slots,
)
from lib.dory2_client import Dory2ClientError, generate, list_models
from lib.dory2_serve import (
    DEFAULT_ALIAS,
    DEFAULT_CTX_8GB,
    LLAMA_CPP_COMMIT,
    MODEL_GGUF_FILE,
    MODEL_GGUF_REV,
    MODEL_BF16_REV,
    VALID_LLAMA_GPU_BACKENDS,
    CommandSpec,
    ServeConfig,
    build_serve_command,
    get_pins,
)

SCHEMA_VERSION = "dory2_fit.v1"

# Números derivados de lib/dory2_budget.py e docs/dory2/8gb.md (fontes fixadas).
# As estimativas estáticas servem para triagem; as medidas reais são os picos de --execute.
PHYSICAL_LAYERS = NUM_HIDDEN_LAYERS
GGUF_TOTAL_BYTES = 8_243_634_912
GGUF_WEIGHT_BYTES = SAFETENSORS_INDEX_TOTAL_BYTES
GGUF_TOTAL_MIB = GGUF_TOTAL_BYTES / 1024**2
GGUF_WEIGHT_MIB = GGUF_WEIGHT_BYTES / 1024**2
CUDA_CONTEXT_MIB = 650.0
COMPUTE_RESERVE_MIB = 512.0
HOST_PROCESS_BASE_MIB = 1024.0
FULL_ATTENTION_SLOTS_LAST_LOOP = 6
KV_BYTES_PER_TOKEN_PER_SLOT_FP16 = 4096
GDP_CONV_STATE_MIB_PER_LAYER_SEQ = (
    GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE + GDP_CONV_STATE_BYTES_PER_SEQUENCE
) / 1024**2
DEFAULT_VRAM_TOTAL_MIB = 8192
DEFAULT_VRAM_USABLE_MIB = 7400
DEFAULT_NGL_LADDER = (32, 28, 24, 20, 16, 12, 8, 0)
DEFAULT_PROBE_PROMPT = "Responda apenas: ok"

OOM_PATTERNS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "cuda error out of memory",
    "cudamalloc failed",
    "cuda malloc failed",
    "failed to allocate",
    "cannot allocate memory",
    "memory allocation failure",
    "insufficient memory",
)

ERROR_OOM = "oom"
ERROR_CONTRACT = "contract_error"

Sampler = Callable[[], float | None]
SamplerFactory = Callable[[int, int], tuple[Sampler | None, list[str]]]
PopenFactory = Callable[..., Any]
ListModelsFn = Callable[..., list[str]]
GenerateFn = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class HardwareBudget:
    """Orçamento nominal da máquina alvo."""

    vram_total_mib: int = DEFAULT_VRAM_TOTAL_MIB
    vram_usable_mib: int = DEFAULT_VRAM_USABLE_MIB
    ram_total_mib: int = 24 * 1024
    gpu_label: str = "GPU 8 GB"
    compute_capability: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_total_mib": self.vram_total_mib,
            "vram_usable_mib": self.vram_usable_mib,
            "ram_total_mib": self.ram_total_mib,
            "gpu_label": self.gpu_label,
            "compute_capability": self.compute_capability,
        }


@dataclass(frozen=True)
class FitProfile:
    """Perfil de fallback para um alvo de hardware."""

    name: str
    description: str
    budget: HardwareBudget
    ngl_ladder: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "ngl_ladder": list(self.ngl_ladder),
        }


PROFILES: dict[str, FitProfile] = {
    "8gb_balanced": FitProfile(
        name="8gb_balanced",
        description="Perfil genérico conservador para 8 GB VRAM e pelo menos 24 GB RAM.",
        budget=HardwareBudget(ram_total_mib=24 * 1024, gpu_label="GPU 8 GB"),
        ngl_ladder=(28, 24, 20, 16, 12, 8, 0),
    ),
    "8gb_safe": FitProfile(
        name="8gb_safe",
        description="Começa com offload baixo para maximizar margem de VRAM.",
        budget=HardwareBudget(ram_total_mib=24 * 1024, gpu_label="GPU 8 GB"),
        ngl_ladder=(20, 16, 12, 8, 0),
    ),
    "8gb_rtx4060": FitProfile(
        name="8gb_rtx4060",
        description="RTX 4060 sm_89, 8 GB VRAM e 32 GB RAM.",
        budget=HardwareBudget(
            ram_total_mib=32 * 1024,
            gpu_label="RTX 4060",
            compute_capability="sm_89",
        ),
        ngl_ladder=(28, 24, 20, 16, 12, 8, 0),
    ),
    "8gb_rtx2060s": FitProfile(
        name="8gb_rtx2060s",
        description=(
            "RTX 2060 SUPER sm_75, 8 GB VRAM e orçamento conservador de 8 GB RAM; "
            "somente GGUF/llama.cpp CUDA com offload parcial, sem vLLM NVFP4/BF16 e sem fallback CPU-only."
        ),
        budget=HardwareBudget(
            ram_total_mib=8 * 1024,
            gpu_label="RTX 2060 SUPER",
            compute_capability="sm_75",
        ),
        ngl_ladder=(20, 16, 12, 8),
    ),
    "8gb_rtx5060ti": FitProfile(
        name="8gb_rtx5060ti",
        description="RTX 5060 Ti sm_120, 8 GB VRAM e 24 GB RAM.",
        budget=HardwareBudget(
            ram_total_mib=24 * 1024,
            gpu_label="RTX 5060 Ti",
            compute_capability="sm_120",
        ),
        ngl_ladder=DEFAULT_NGL_LADDER,
    ),
    "cpu_only": FitProfile(
        name="cpu_only",
        description="Fallback integral em CPU; útil para validar contrato sem usar VRAM.",
        budget=HardwareBudget(ram_total_mib=24 * 1024, gpu_label="CPU-only"),
        ngl_ladder=(0,),
    ),
}


@dataclass(frozen=True)
class FitConfig:
    """Configuração estável de protocolo/tarefa para todas as tentativas."""

    model_path: str = f"./{MODEL_GGUF_FILE}"
    profile: str = "8gb_balanced"
    ngl_ladder: tuple[int, ...] | None = None
    server: str | None = None
    host: str = "127.0.0.1"
    port: int = 8080
    gpu_index: int = 0
    loops: int = 2
    kv_mode: str = "last_loop"
    ctx_size: int = DEFAULT_CTX_8GB["llama"]
    parallel: int = 1
    max_tokens: int = 64
    seed: int = 42
    alias: str = DEFAULT_ALIAS
    llama_dir: str = "./llama.cpp-dory"
    build_dir: str = "build-cuda"
    llama_gpu_backend: str = "cuda"
    probe_prompt: str = DEFAULT_PROBE_PROMPT
    startup_timeout: float = 120.0
    request_timeout: float = 120.0
    attempt_timeout: float = 300.0


@dataclass(frozen=True)
class AttemptPlan:
    """Comando e estimativa estática para um valor de ``-ngl``."""

    ngl: int
    command: CommandSpec
    memory: dict[str, float | int | bool | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ngl": self.ngl,
            "argv": list(self.command.argv),
            "shell": self.command.to_shell(),
            "env": dict(self.command.env),
            "description": self.command.description,
            "memory_estimate": dict(self.memory),
        }


class FitError(RuntimeError):
    """Erro de configuração ou execução do plano de fit."""


class FitContractError(FitError):
    """Erro de contrato/configuração que nunca deve acionar fallback."""


def _positive_finite(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not float(value) > 0
    ):
        raise ValueError(f"{name} deve ser positivo e finito")


def parse_ngl_ladder(text: str) -> tuple[int, ...]:
    """Converte uma escada textual (``32,28,24``) em tupla de inteiros."""
    try:
        values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("--ngl-ladder deve ser uma lista separada por vírgulas") from exc
    if not values:
        raise ValueError("--ngl-ladder não pode ser vazio")
    return values


def resolve_profile(config: FitConfig) -> FitProfile:
    """Resolve o perfil nomeado, aplicando eventual escada customizada."""
    try:
        profile = PROFILES[config.profile]
    except KeyError as exc:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(f"Perfil inválido {config.profile!r}; válidos: {valid}") from exc
    if config.ngl_ladder is None:
        return profile
    return FitProfile(
        name=profile.name,
        description=profile.description,
        budget=profile.budget,
        ngl_ladder=tuple(config.ngl_ladder),
    )


def validate_fit_config(config: FitConfig) -> tuple[int, ...]:
    """Valida o contrato estático e retorna a escada efetiva de ``-ngl``."""
    ladder = tuple(resolve_profile(config).ngl_ladder)
    if not ladder:
        raise ValueError("A escada de -ngl não pode ser vazia")
    if any(type(item) is not int or item < 0 or item > MAX_GPU_LAYERS for item in ladder):
        raise ValueError(f"Cada -ngl deve ser inteiro entre 0 e {MAX_GPU_LAYERS}")
    if any(cur <= nxt for cur, nxt in zip(ladder, ladder[1:])):
        raise ValueError("A escada de -ngl deve ser estritamente decrescente")
    if isinstance(config.loops, bool) or config.loops not in (1, 2, 3, 4):
        raise ValueError("loops deve ser 1, 2, 3 ou 4")
    if config.kv_mode not in ("per_loop", "last_loop"):
        raise ValueError("kv_mode deve ser per_loop ou last_loop")
    if config.llama_gpu_backend not in VALID_LLAMA_GPU_BACKENDS:
        valid = ", ".join(VALID_LLAMA_GPU_BACKENDS)
        raise ValueError(f"llama_gpu_backend deve ser um de: {valid}")
    if isinstance(config.parallel, bool) or config.parallel != 1:
        raise ValueError("O caminho de fit em 8 GB exige parallel=1")
    if isinstance(config.port, bool) or not 1 <= config.port <= 65535:
        raise ValueError("port deve estar entre 1 e 65535")
    if isinstance(config.gpu_index, bool) or config.gpu_index < 0:
        raise ValueError("gpu_index não pode ser negativo")
    if isinstance(config.ctx_size, bool) or config.ctx_size <= 0:
        raise ValueError("ctx_size deve ser positivo")
    if isinstance(config.max_tokens, bool) or config.max_tokens <= 0:
        raise ValueError("max_tokens deve ser positivo")
    if config.max_tokens >= config.ctx_size:
        raise ValueError("max_tokens deve ser menor que ctx_size")
    if not config.alias:
        raise ValueError("alias não pode ser vazio")
    if not config.probe_prompt:
        raise ValueError("probe_prompt não pode ser vazio")
    _positive_finite(config.startup_timeout, "startup_timeout")
    _positive_finite(config.request_timeout, "request_timeout")
    _positive_finite(config.attempt_timeout, "attempt_timeout")
    if config.startup_timeout > config.attempt_timeout:
        raise ValueError("startup_timeout não pode exceder attempt_timeout")
    return ladder


def virtual_gdp_layers(loops: int) -> int:
    """Número de camadas GDP virtuais (delegado a ``lib.dory2_budget.gdp_state_slots``)."""
    return gdp_state_slots(loops, "last_loop")


def estimate_memory(
    *,
    ngl: int,
    ctx_size: int,
    loops: int,
    parallel: int = 1,
    kv_mode: str = "last_loop",
    vram_budget_mib: float = DEFAULT_VRAM_USABLE_MIB,
    ram_budget_mib: float | None = None,
) -> dict[str, float | int | bool | None]:
    """Estimativa conservadora de KV, estados GDP e offload delegada a ``lib.dory2_budget``.

    Reutiliza o inventário exato de pesos BF16, a convenção ``llama.cpp``
    (``i_gpu_start = max(53 - ngl, 0)``, ``lm_head`` como unidade ``+1``) e os
    estados GDP/convolução em FP32 por loop.
    """
    cuda_context_mib = 0.0 if ngl == 0 else CUDA_CONTEXT_MIB
    compute_reserve_mib = 0.0 if ngl == 0 else COMPUTE_RESERVE_MIB
    report = budget_estimate_inference(
        InferenceInputs(
            machine="custom",
            num_loops=loops,
            ctx=ctx_size,
            kv_mode=kv_mode,
            cache_type="f16",
            n_gpu_layers=ngl,
            parallel_sequences=parallel,
            embedding_on_gpu=False,
            lm_head_on_gpu=None,
            loop_modules_on_gpu=ngl > 0,
            compute_buffer_mib=compute_reserve_mib,
            gpu_runtime_overhead_mib=cuda_context_mib,
            host_process_overhead_mib=HOST_PROCESS_BASE_MIB,
            gguf_container_overhead_mib=0.0,
            gpu_os_slack_gib=0.0,
            ram_os_slack_gib=0.0,
            vram_gb=max(vram_budget_mib / 1024.0, 1e-3),
            ram_gb=max((ram_budget_mib or (24 * 1024)) / 1024.0, 1e-3),
        )
    )
    comps = {row["name"]: row for row in report["components"]}
    mib = 1024.0**2
    kv_mib = (
        comps["full_attention_kv_cache_gpu"]["bytes"]
        + comps["full_attention_kv_cache_host"]["bytes"]
    ) / mib
    gdp_mib = (
        comps["gdp_recurrent_states_gpu"]["bytes"]
        + comps["gdp_recurrent_states_host"]["bytes"]
        + comps["gdp_convolution_history_gpu"]["bytes"]
        + comps["gdp_convolution_history_host"]["bytes"]
    ) / mib
    weight_names = (
        "decoder_layers_on_gpu",
        "decoder_layers_on_host",
        "embedding",
        "lm_head",
        "loop_conditioning_and_final_norm",
    )
    gpu_weight_mib = sum(
        comps[name]["bytes"] for name in weight_names if comps[name]["location"] == "gpu"
    ) / mib
    cpu_weight_mib = sum(
        comps[name]["bytes"] for name in weight_names if comps[name]["location"] == "host"
    ) / mib
    estimated_vram_mib = (
        0.0
        if ngl == 0
        else sum(row["bytes"] for row in report["components"] if row["location"] == "gpu") / mib
    )
    estimated_ram_mib = (
        sum(row["bytes"] for row in report["components"] if row["location"] == "host") / mib
    )
    derived = report["derived"]
    return {
        "ngl": ngl,
        "physical_layers": PHYSICAL_LAYERS,
        "gpu_layers": derived["gpu_decoder_layers"],
        "cpu_layers": derived["host_decoder_layers"],
        "kv_slots": derived["full_attention_slots"],
        "kv_mib": round(kv_mib, 2),
        "gdp_conv_state_mib": round(gdp_mib, 2),
        "gpu_weight_mib": round(gpu_weight_mib, 2),
        "cpu_weight_mib": round(cpu_weight_mib, 2),
        "cuda_context_mib": round(cuda_context_mib, 2),
        "compute_reserve_mib": round(compute_reserve_mib, 2),
        "estimated_vram_mib": round(estimated_vram_mib, 2),
        "estimated_ram_mib": round(estimated_ram_mib, 2),
        "fits_static_vram_budget": estimated_vram_mib <= vram_budget_mib,
        "fits_static_ram_budget": (
            estimated_ram_mib <= ram_budget_mib if ram_budget_mib is not None else None
        ),
    }


def make_attempt_command(config: FitConfig, ngl: int) -> CommandSpec:
    """Gera um comando por meio de ``build_serve_command`` e aplica --server."""
    serve_cfg = ServeConfig(
        backend="llama",
        loops=config.loops,
        kv_mode=config.kv_mode,
        port=config.port,
        host=config.host,
        alias=config.alias,
        ctx_size=config.ctx_size,
        model_path=config.model_path,
        n_gpu_layers=ngl,
        parallel=config.parallel,
        llama_dir=config.llama_dir,
        build_dir=config.build_dir,
        llama_gpu_backend=config.llama_gpu_backend,
    )
    spec = build_serve_command(serve_cfg)
    argv = list(spec.argv)
    env = dict(spec.env)
    if config.server:
        # Mesma convenção de scripts/dory2_matrix.py: --server substitui apenas
        # o executável; ajustamos LD_LIBRARY_PATH ao diretório real do binário
        # (resolvendo via PATH quando informado sem separador de diretório).
        argv = [config.server, *argv[1:]]
        if os.name == "posix":
            resolved = _resolve_executable(config.server)
            if resolved:
                env["LD_LIBRARY_PATH"] = str(Path(resolved).resolve().parent)
            elif os.sep in config.server or (os.altsep and os.altsep in config.server):
                env["LD_LIBRARY_PATH"] = str(Path(config.server).resolve().parent)
            else:
                env.pop("LD_LIBRARY_PATH", None)
    if config.llama_gpu_backend == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_index)
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["GGML_VK_VISIBLE_DEVICES"] = str(config.gpu_index)
    return CommandSpec(
        argv=argv,
        env=env,
        cwd=spec.cwd,
        description=spec.description,
    )


def build_fit_plan(config: FitConfig) -> dict[str, Any]:
    """Constrói o plano completo sem validar arquivos locais nem executar nada."""
    ladder = validate_fit_config(config)
    profile = resolve_profile(config)
    attempts = []
    for ngl in ladder:
        attempts.append(
            AttemptPlan(
                ngl=ngl,
                command=make_attempt_command(config, ngl),
                memory=estimate_memory(
                    ngl=ngl,
                    ctx_size=config.ctx_size,
                    loops=config.loops,
                    parallel=config.parallel,
                    kv_mode=config.kv_mode,
                    vram_budget_mib=profile.budget.vram_usable_mib,
                    ram_budget_mib=profile.budget.ram_total_mib,
                ),
            )
        )
    protocol = {
        "model_path": config.model_path,
        "llama_gpu_backend": config.llama_gpu_backend,
        "loops": config.loops,
        "kv_mode": config.kv_mode,
        "ctx_size": config.ctx_size,
        "parallel": config.parallel,
        "max_tokens": config.max_tokens,
        "seed": config.seed,
        "alias": config.alias,
        "host": config.host,
        "port": config.port,
    }
    return {
        "protocol": protocol,
        "memory_model": {
            "budget_schema": "dory2_budget.v1",
            "gguf_total_mib": round(GGUF_TOTAL_MIB, 2),
            "gguf_weight_mib": round(GGUF_WEIGHT_MIB, 2),
            "physical_layers": PHYSICAL_LAYERS,
            "max_gpu_layers": MAX_GPU_LAYERS,
            "embedding_on_gpu": False,
            "kv_bytes_per_token_per_slot_fp16": KV_BYTES_PER_TOKEN_PER_SLOT_FP16,
            "full_attention_slots_last_loop": FULL_ATTENTION_SLOTS_LAST_LOOP,
            "gdp_conv_state_mib_per_layer_seq": GDP_CONV_STATE_MIB_PER_LAYER_SEQ,
        },
        "attempts": [attempt.to_dict() for attempt in attempts],
    }


def read_git_sha(repo_root: Path | None = None) -> str | None:
    """Lê o HEAD git sem criar subprocesso; retorna None fora de um checkout."""
    root = repo_root or Path(__file__).resolve().parents[1]
    git_dir = root / ".git"
    head_path = git_dir / "HEAD"
    try:
        head = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head if re.fullmatch(r"[0-9a-f]{40}", head) else None
    ref = head[4:].strip()
    try:
        value = (git_dir / ref).read_text(encoding="utf-8").strip()
        return value if re.fullmatch(r"[0-9a-f]{40}", value) else None
    except OSError:
        pass
    try:
        packed = (git_dir / "packed-refs").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in packed.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        sha, _, name = line.partition(" ")
        if name == ref:
            return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None
    return None


def static_limitations(
    print_only: bool,
    llama_gpu_backend: str = "cuda",
    compute_capability: str | None = None,
) -> list[str]:
    """Limitações inerentes ao caminho suportado."""
    if compute_capability in {"sm_75", "7.5"}:
        nvfp4_limit = (
            "vLLM NVFP4 não é caminho suportado em Turing sm_75: o checkpoint usa ativações BF16 e exige SM80+; use GGUF/llama.cpp com offload parcial."
        )
    else:
        nvfp4_limit = (
            "vLLM NVFP4 Marlin não é caminho suportado aqui: não está comprovado em RTX 4060 sm_89."
        )
    limitations = [
        nvfp4_limit,
        "As estimativas estáticas de VRAM/RAM são planejamento conservador, não prova de cabimento.",
        "GGUF BF16 de 7,68 GiB exige offload parcial; cpu_only é contrato/validação, não meta de desempenho.",
    ]
    if llama_gpu_backend == "cuda":
        limitations.append(
            "O binário llama.cpp CUDA precisa já existir com suporte à arquitetura alvo; esta ferramenta não compila o backend."
        )
    else:
        limitations.append(
            "O caminho Vulkan é explícito e experimental: o suporte Dory2 no fork llama.cpp ainda é draft/pendente, sem promessa de suporte nativo validado."
        )
    if print_only:
        limitations.append("Modo print-only: nenhum binário foi executado e nenhum pico real foi medido.")
    return limitations


def base_manifest(config: FitConfig, *, print_only: bool) -> dict[str, Any]:
    """Cria o manifesto sem tentativas, já com pins, perfil e plano."""
    profile = resolve_profile(config)
    pins = get_pins()
    pins.update(
        {
            "gguf_file": MODEL_GGUF_FILE,
            "gguf_revision": MODEL_GGUF_REV,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "config_revision": MODEL_BF16_REV,
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "git_sha": read_git_sha(),
        "pins": pins,
        "profile": profile.to_dict(),
        "hardware_budget": profile.budget.to_dict(),
        "plan": build_fit_plan(config),
        "attempts": [],
        "selected": None,
        "limitations": static_limitations(
            print_only,
            config.llama_gpu_backend,
            profile.budget.compute_capability,
        ),
    }


def classify_failure_text(*parts: str | None) -> str:
    """Classifica texto de falha como ``oom`` apenas com evidência explícita."""
    text = "\n".join(part for part in parts if part)
    lowered = text.lower()
    if any(pattern in lowered for pattern in OOM_PATTERNS):
        return ERROR_OOM
    failure_tokens = ("fail", "error", "oom", "unable", "cannot", "insufficient")
    for line in lowered.splitlines():
        if (
            "ggml_cuda" in line
            and ("alloc" in line or "memory" in line)
            and any(token in line for token in failure_tokens)
        ):
            return ERROR_OOM
    return ERROR_CONTRACT


def _trim_detail(text: str, limit: int = 1200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _new_attempt_record(ngl: int) -> dict[str, Any]:
    return {
        "ngl": ngl,
        "status": "not_started",
        "error_class": None,
        "error_detail": None,
        "gpu_peak_mib": None,
        "ram_peak_mib": None,
        "readiness_ok": False,
        "probe_ok": False,
        "probe_elapsed_s": None,
    }


def _finish_attempt(
    record: dict[str, Any],
    *,
    status: str,
    error_class: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    record["status"] = status
    record["error_class"] = error_class
    record["error_detail"] = _trim_detail(error_detail) if error_detail else None
    return record


def probe_port_available(host: str, port: int) -> None:
    """Confirma que a porta pode ser reservada, seguindo scripts/dory2_matrix.py."""
    try:
        with socket.socket() as probe:
            if os.name == "posix":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
    except OSError as exc:
        raise FitContractError(f"Porta {host}:{port} ocupada ou indisponível: {exc}") from exc


def _resolve_executable(argv0: str) -> str | None:
    if os.sep in argv0 or (os.altsep and os.altsep in argv0):
        path = Path(argv0)
        return str(path) if path.exists() else None
    return shutil.which(argv0)


def _child_env(
    spec: CommandSpec,
    gpu_index: int,
    llama_gpu_backend: str = "cuda",
) -> dict[str, str]:
    env = dict(os.environ)
    if llama_gpu_backend == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["GGML_VK_VISIBLE_DEVICES"] = str(gpu_index)
    for key, value in spec.env.items():
        if key == "LD_LIBRARY_PATH":
            continue
        if llama_gpu_backend == "vulkan" and key == "CUDA_VISIBLE_DEVICES":
            continue
        env[key] = value
    ld_parts: list[str] = []
    executable = _resolve_executable(spec.argv[0])
    if executable and os.name == "posix":
        ld_parts.append(str(Path(executable).resolve().parent))
    spec_ld = spec.env.get("LD_LIBRARY_PATH")
    if spec_ld:
        ld_parts.extend(part for part in spec_ld.split(os.pathsep) if part)
    current_ld = env.get("LD_LIBRARY_PATH")
    if current_ld:
        ld_parts.extend(part for part in current_ld.split(os.pathsep) if part)
    if ld_parts:
        deduped = list(dict.fromkeys(ld_parts))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(deduped)
    return env


def _read_stderr_file(stream: Any) -> str:
    try:
        stream.flush()
    except Exception:
        pass
    try:
        stream.seek(0)
        data = stream.read()
    except Exception:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _process_stderr_fallback(process: Any) -> str:
    value = getattr(process, "stderr_text", "")
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


def query_nvidia_smi_pid_memory_mib(gpu_index: int, pid: int) -> float | None:
    """Consulta memória usada pelo PID no índice de GPU via nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(
            [
                exe,
                "-i",
                str(gpu_index),
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    total = 0.0
    found = False
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            row_pid = int(parts[0])
            memory = float(parts[1])
        except ValueError:
            continue
        if row_pid == pid:
            total += memory
            found = True
    return total if found else None


def default_gpu_sampler_factory(gpu_index: int, pid: int) -> tuple[Sampler | None, list[str]]:
    """Cria sampler de VRAM; degrada para None quando nvidia-smi não existe."""
    if not shutil.which("nvidia-smi"):
        return None, ["nvidia-smi não encontrado: gpu_peak_mib será null."]

    def sample() -> float | None:
        return query_nvidia_smi_pid_memory_mib(gpu_index, pid)

    return sample, []


def read_proc_ram_mib(pid: int) -> float | None:
    """Lê VmHWM (preferido) ou VmRSS de /proc/<pid>/status em MiB."""
    status_path = Path("/proc") / str(pid) / "status"
    try:
        lines = status_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    values: dict[str, float] = {}
    for line in lines:
        if not line.startswith(("VmHWM:", "VmRSS:")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                values[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
            except ValueError:
                pass
    return values.get("VmHWM", values.get("VmRSS"))


def default_ram_sampler_factory(_gpu_index: int, pid: int) -> tuple[Sampler | None, list[str]]:
    """Cria sampler de RAM do processo filho em Linux/proc."""
    if not Path("/proc").exists():
        return None, ["/proc indisponível: ram_peak_mib será null."]

    def sample() -> float | None:
        return read_proc_ram_mib(pid)

    return sample, []


class ResourceMonitor:
    """Polling simples de pico de VRAM/RAM durante uma tentativa."""

    def __init__(
        self,
        gpu_sampler: Sampler | None,
        ram_sampler: Sampler | None,
        *,
        interval_s: float = 0.2,
    ) -> None:
        self.gpu_sampler = gpu_sampler
        self.ram_sampler = ram_sampler
        self.interval_s = interval_s
        self.gpu_peak_mib: float | None = None
        self.ram_peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> None:
        if self.gpu_sampler is not None:
            try:
                value = self.gpu_sampler()
            except Exception:
                value = None
            if value is not None:
                self.gpu_peak_mib = max(self.gpu_peak_mib or 0.0, float(value))
        if self.ram_sampler is not None:
            try:
                value = self.ram_sampler()
            except Exception:
                value = None
            if value is not None:
                self.ram_peak_mib = max(self.ram_peak_mib or 0.0, float(value))

    def start(self) -> None:
        self.sample_once()
        if self.gpu_sampler is None and self.ram_sampler is None:
            return

        def run() -> None:
            while not self._stop.wait(self.interval_s):
                self.sample_once()

        self._thread = threading.Thread(target=run, name="dory2-fit-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.sample_once()


def _validate_attempt_contract(config: FitConfig, command: CommandSpec) -> str | None:
    model_path = Path(config.model_path)
    if not model_path.is_file():
        return f"Arquivo GGUF inexistente: {config.model_path}"
    if _resolve_executable(command.argv[0]) is None:
        return f"Binário do servidor ausente ou fora do PATH: {command.argv[0]}"
    try:
        probe_port_available(config.host, config.port)
    except FitContractError as exc:
        return str(exc)
    return None


def _terminate_owned_child(process: Any) -> None:
    """Encerra somente o objeto Popen criado pela tentativa atual."""
    terminated = False
    try:
        if process.poll() is not None:
            return
        process.terminate()
        terminated = True
    except Exception:
        pass
    if terminated:
        try:
            process.wait(timeout=10)
            return
        except TypeError:
            try:
                process.wait()
                return
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
    try:
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=5)
            except TypeError:
                process.wait()
    except Exception:
        pass


def run_attempt(
    config: FitConfig,
    plan: Mapping[str, Any],
    *,
    popen_factory: PopenFactory | None = None,
    list_models_fn: ListModelsFn | None = None,
    generate_fn: GenerateFn | None = None,
    gpu_sampler_factory: SamplerFactory | None = None,
    ram_sampler_factory: SamplerFactory | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], list[str]]:
    """Executa uma tentativa e retorna seu registro mais limitações dinâmicas."""
    if popen_factory is None:
        popen_factory = subprocess.Popen
    if list_models_fn is None:
        list_models_fn = list_models
    if generate_fn is None:
        generate_fn = generate
    using_default_gpu_sampler = gpu_sampler_factory is None
    if gpu_sampler_factory is None:
        gpu_sampler_factory = default_gpu_sampler_factory
    if ram_sampler_factory is None:
        ram_sampler_factory = default_ram_sampler_factory
    ngl = int(plan["ngl"])
    record = _new_attempt_record(ngl)
    command = CommandSpec(
        argv=[str(item) for item in plan["argv"]],
        env={str(k): str(v) for k, v in dict(plan.get("env", {})).items()},
        description=str(plan.get("description", "")),
    )
    limitations: list[str] = []

    preflight_error = _validate_attempt_contract(config, command)
    if preflight_error:
        return (
            _finish_attempt(
                record,
                status="failed",
                error_class=ERROR_CONTRACT,
                error_detail=preflight_error,
            ),
            limitations,
        )

    stderr_file = tempfile.TemporaryFile(mode="w+b")
    process: Any = None
    monitor: ResourceMonitor | None = None
    failure: tuple[str, str, str] | None = None
    probe_elapsed_s: float | None = None

    try:
        env = _child_env(command, config.gpu_index, config.llama_gpu_backend)
        process = popen_factory(
            command.argv,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
            env=env,
            cwd=command.cwd,
        )
        pid = int(getattr(process, "pid", 0) or 0)
        if config.llama_gpu_backend == "vulkan" and using_default_gpu_sampler:
            gpu_sampler = None
            gpu_limits = [
                "Backend Vulkan explícito: sonda NVIDIA/nvidia-smi desativada; gpu_peak_mib será null."
            ]
        else:
            gpu_sampler, gpu_limits = gpu_sampler_factory(config.gpu_index, pid)
        ram_sampler, ram_limits = ram_sampler_factory(config.gpu_index, pid)
        limitations.extend(gpu_limits)
        limitations.extend(ram_limits)
        monitor = ResourceMonitor(gpu_sampler, ram_sampler)
        monitor.start()

        started = monotonic_fn()
        startup_deadline = started + config.startup_timeout
        attempt_deadline = started + config.attempt_timeout
        base_url = f"http://{config.host}:{config.port}/v1"

        while failure is None:
            now = monotonic_fn()
            if now >= min(startup_deadline, attempt_deadline):
                stderr_now = _read_stderr_file(stderr_file) or _process_stderr_fallback(process)
                failure = (
                    "timeout",
                    classify_failure_text(stderr_now),
                    "Tempo de inicialização esgotado sem alias de modelo pronto. " + stderr_now,
                )
                break
            returncode = process.poll()
            if returncode is not None:
                stderr_now = _read_stderr_file(stderr_file) or _process_stderr_fallback(process)
                failure = (
                    "failed",
                    classify_failure_text(stderr_now),
                    f"Servidor encerrou durante startup com código {returncode}. {stderr_now}",
                )
                break
            try:
                aliases = list_models_fn(base_url, timeout=min(2.0, max(0.1, startup_deadline - now)))
            except Dory2ClientError:
                aliases = []
            except Exception as exc:
                failure = (
                    "failed",
                    ERROR_CONTRACT,
                    f"Falha de contrato ao consultar /v1/models: {exc}",
                )
                break
            if config.alias in aliases:
                record["readiness_ok"] = True
                break
            if aliases:
                failure = (
                    "failed",
                    ERROR_CONTRACT,
                    f"Servidor respondeu sem alias {config.alias!r}: {aliases}",
                )
                break
            sleep_fn(0.25)

        if failure is None:
            now = monotonic_fn()
            remaining = min(config.request_timeout, max(0.0, attempt_deadline - now))
            if remaining <= 0:
                stderr_now = _read_stderr_file(stderr_file) or _process_stderr_fallback(process)
                failure = (
                    "timeout",
                    classify_failure_text(stderr_now),
                    "Tempo total da tentativa esgotado antes da requisição. " + stderr_now,
                )
            else:
                probe_started = monotonic_fn()
                try:
                    response = generate_fn(
                        config.probe_prompt,
                        base_url=base_url,
                        model=config.alias,
                        max_tokens=config.max_tokens,
                        seed=config.seed,
                        thinking=False,
                        timeout=remaining,
                    )
                except Exception as exc:
                    body = getattr(exc, "body", "")
                    detail = f"Erro na requisição de verificação: {exc} {body}"
                    stderr_now = _read_stderr_file(stderr_file) or _process_stderr_fallback(process)
                    failure = (
                        "failed",
                        classify_failure_text(str(exc), str(body), stderr_now),
                        detail + " " + stderr_now,
                    )
                else:
                    probe_elapsed_s = monotonic_fn() - probe_started
                    content = response.get("content") if isinstance(response, dict) else None
                    reasoning = response.get("reasoning") if isinstance(response, dict) else None
                    explicit_error = response.get("error") if isinstance(response, dict) else "resposta não é objeto"
                    empty_flag = bool(response.get("empty")) if isinstance(response, dict) else True
                    has_content = isinstance(content, str) and bool(content.strip()) and not empty_flag
                    has_reasoning = isinstance(reasoning, str) and bool(reasoning.strip())
                    if explicit_error:
                        stderr_now = _read_stderr_file(stderr_file) or _process_stderr_fallback(process)
                        detail = f"Resposta de verificação contém erro: {explicit_error}"
                        failure = (
                            "failed",
                            classify_failure_text(str(explicit_error), stderr_now),
                            detail + " " + stderr_now,
                        )
                    elif not (has_content or has_reasoning):
                        failure = (
                            "failed",
                            ERROR_CONTRACT,
                            f"Resposta de verificação vazia ou inválida: {response!r}",
                        )
                    else:
                        record["probe_ok"] = True
    finally:
        try:
            if monitor is not None:
                monitor.stop()
                record["gpu_peak_mib"] = (
                    round(monitor.gpu_peak_mib, 2) if monitor.gpu_peak_mib is not None else None
                )
                record["ram_peak_mib"] = (
                    round(monitor.ram_peak_mib, 2) if monitor.ram_peak_mib is not None else None
                )
        finally:
            try:
                if process is not None:
                    _terminate_owned_child(process)
            finally:
                try:
                    stderr_file.close()
                except Exception:
                    pass

    if probe_elapsed_s is not None:
        record["probe_elapsed_s"] = round(probe_elapsed_s, 3)
    if failure is not None:
        status, error_class, detail = failure
        return (
            _finish_attempt(record, status=status, error_class=error_class, error_detail=detail),
            limitations,
        )
    return _finish_attempt(record, status="success"), limitations


def execute_fit(
    config: FitConfig,
    *,
    popen_factory: PopenFactory | None = None,
    list_models_fn: ListModelsFn | None = None,
    generate_fn: GenerateFn | None = None,
    gpu_sampler_factory: SamplerFactory | None = None,
    ram_sampler_factory: SamplerFactory | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Executa a escada de fallback, parando imediatamente em erro de contrato."""
    manifest = base_manifest(config, print_only=False)
    selected: dict[str, Any] | None = None
    dynamic_limitations: list[str] = []
    saw_contract_error = False

    for item in manifest["plan"]["attempts"]:
        try:
            record, limitations = run_attempt(
                config,
                item,
                popen_factory=popen_factory,
                list_models_fn=list_models_fn,
                generate_fn=generate_fn,
                gpu_sampler_factory=gpu_sampler_factory,
                ram_sampler_factory=ram_sampler_factory,
                monotonic_fn=monotonic_fn,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            # Falha de spawn/configuração local é contrato, nunca evidência de VRAM.
            record = _finish_attempt(
                _new_attempt_record(int(item["ngl"])),
                status="failed",
                error_class=ERROR_CONTRACT,
                error_detail=f"Falha ao iniciar ou controlar o filho criado: {exc}",
            )
            limitations = []
        manifest["attempts"].append(record)
        for limitation in limitations:
            if limitation not in dynamic_limitations:
                dynamic_limitations.append(limitation)
        if record["status"] == "success":
            if (
                config.llama_gpu_backend == "cuda"
                and record["ngl"] > 0
                and record["gpu_peak_mib"] is None
            ):
                note = (
                    "nvidia-smi não retornou amostra de VRAM por PID nesta tentativa "
                    "(ex.: WDDM/WSL2 ou sonda curta): gpu_peak_mib ficou null."
                )
                if not any("gpu_peak_mib" in item for item in dynamic_limitations):
                    dynamic_limitations.append(note)
            selected = {
                "ngl": record["ngl"],
                "argv": list(item["argv"]),
                "env": dict(item.get("env", {})),
                "shell": item["shell"],
                "memory_estimate": dict(item["memory_estimate"]),
                "gpu_peak_mib": record["gpu_peak_mib"],
                "ram_peak_mib": record["ram_peak_mib"],
            }
            break
        if record["error_class"] != ERROR_OOM:
            saw_contract_error = True
            break

    manifest["selected"] = selected
    manifest["status"] = "success" if selected else ("contract_error" if saw_contract_error else "no_fit")
    for limitation in dynamic_limitations:
        if limitation not in manifest["limitations"]:
            manifest["limitations"].append(limitation)
    if not selected and not saw_contract_error:
        manifest["limitations"].append(
            "Toda a escada de -ngl falhou com evidência de OOM; nenhuma configuração coube nesta máquina."
        )
    return manifest


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> None:
    """Grava manifesto JSON de forma determinística."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output.write_text(text, encoding="utf-8")


def render_plan_text(manifest: Mapping[str, Any]) -> str:
    """Renderização humana do modo print-only."""
    plan = manifest["plan"]
    lines = [
        f"Perfil: {manifest['profile']['name']}",
        f"Hardware: {manifest['hardware_budget']['gpu_label']} / "
        f"{manifest['hardware_budget']['ram_total_mib'] // 1024} GB RAM / 8 GB VRAM",
        f"Protocolo fixo: K={plan['protocol']['loops']}, kv={plan['protocol']['kv_mode']}, "
        f"ctx={plan['protocol']['ctx_size']}, parallel={plan['protocol']['parallel']}, alias={plan['protocol']['alias']}",
        "Escada -ngl: " + ",".join(str(item["ngl"]) for item in plan["attempts"]),
        "",
    ]
    for item in plan["attempts"]:
        memory = item["memory_estimate"]
        lines.extend(
            [
                f"# -ngl {item['ngl']} | VRAM estimada {memory['estimated_vram_mib']} MiB | "
                f"RAM estimada {memory['estimated_ram_mib']} MiB",
                item["shell"],
                "",
            ]
        )
    lines.append("Print-only: use --execute para subir o servidor local e medir picos reais.")
    return "\n".join(lines)


def shell_join(argv: Sequence[str]) -> str:
    """Junta argv com quoting POSIX; auxiliar exposto para testes/docs."""
    return shlex.join([str(item) for item in argv])
