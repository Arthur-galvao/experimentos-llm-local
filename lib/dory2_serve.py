"""Gerador e executor de comandos de setup e serve local para Dory2.0-4B.

Suporta os backends vLLM e llama.cpp usados no setup local do model card da NVIDIA:
- llama.cpp do fork shan18/llama.cpp (branch nemotron-academia, commit pinado,
  suporte Dory2 ainda draft upstream) com GGUF BF16, backend CUDA padrao ou Vulkan
  explicito/experimental e offload parcial configuravel (-ngl) para GPUs de 8 GB VRAM.
- vLLM oficial Dory2 (branch dory2-rebase-20261103) com K=1..4, per_loop/last_loop
  e self-speculative decoding (loop_draft).

Nao baixa pesos, nao assume AutoModel HF, nao usa nGPT legado e nao inclui cliente HTTP.

Os comandos de build do fork sao gerados para Linux/WSL (Bash/CMake). Windows nativo
nao e um caminho de build validado aqui: use WSL2 ou informe um `server`
`llama-server.exe` precompilado que incorpore o suporte draft Dory2. Binarios upstream
sem esse patch nao servem como caminho Dory2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Callable, Mapping, Sequence

# Pins verificados a partir do model card oficial e da API da Hugging Face / Git.
MODEL_BF16_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
MODEL_BF16_REV = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"

MODEL_GGUF_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF"
MODEL_GGUF_REV = "a08b6fd522cfca5b2a5d63cb075073da944125c9"
MODEL_GGUF_FILE = "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"

MODEL_NVFP4_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4"
MODEL_NVFP4_REV = "f022d0a377748caa0442ee6b008d2b7f1113a7d2"

LLAMA_CPP_REPO = "https://github.com/shan18/llama.cpp.git"
LLAMA_CPP_BRANCH = "nemotron-academia"
LLAMA_CPP_COMMIT = "c7a2009584dce855eb7dece379010e89f1ceb521"
LLAMA_CPP_UI_VERSION = "b12110"
LLAMA_CPP_PR = "ggml-org/llama.cpp#32766"

VLLM_REPO = "https://github.com/fladhak/vllm.git"
VLLM_BRANCH = "dory2-rebase-20261103"
VLLM_COMMIT = "ff70447f1857821d232112f52091037130156fb5"
VLLM_PRECOMPILED_WHEEL_COMMIT = "0b5a44fe08c86883a71223ec2920865ca5c1a227"
VLLM_PR = "vllm-project/vllm#69214"

# Constantes arquiteturais verificadas em config.json (sha d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be).
DORY2_ARCHITECTURE = "Dory2ForCausalLM"
DORY2_MODEL_TYPE = "dory2"
DORY2_NUM_HIDDEN_LAYERS = 52
DORY2_INPUT_LAYERS = 14
DORY2_RECURRENT_LAYERS = 24
DORY2_OUTPUT_LAYERS = 14
DORY2_MAX_CONTEXT = 262144

VALID_BACKENDS = ("llama", "vllm")
VALID_LLAMA_GPU_BACKENDS = ("cuda", "vulkan")
VALID_LOOPS = (1, 2, 3, 4)
VALID_KV_MODES = ("per_loop", "last_loop")
VALID_CACHE_TYPES = ("f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1")
VALID_FLASH_ATTN = ("on", "off", "auto")
VALID_REASONING = ("on", "off")
VALID_VLLM_DTYPES = ("bfloat16", "auto", "float16")
VALID_VLLM_VARIANTS = ("bf16", "nvfp4", "custom")

DEFAULT_ALIAS = "dory"
DEFAULT_PORTS = {"llama": 8080, "vllm": 8000}
DEFAULT_CTX_8GB = {"llama": 4096, "vllm": 8192}
DEFAULT_LLAMA_NGL_8GB = 28

_CUDA_ARCH_RE = re.compile(r"^[0-9]{2,3}(;[0-9]{2,3})*$")


def _is_windows() -> bool:
    return os.name == "nt"


def _is_posix() -> bool:
    return os.name == "posix"


def _executable_path(path: str) -> str:
    """Acrescenta `.exe` em Windows quando o executável não tem extensão."""
    basename = re.split(r"[/\\]", path)[-1]
    if _is_windows() and not Path(basename).suffix:
        return f"{path}.exe"
    return path


def _shared_library_env(bin_dir: str) -> dict[str, str]:
    """`LD_LIBRARY_PATH` só existe no contrato POSIX usado pelo build Linux/WSL."""
    if _is_posix():
        return {"LD_LIBRARY_PATH": bin_dir}
    return {}


def get_pins() -> dict[str, Any]:
    """Retorna o mapa completo de pins oficiais para reprodutibilidade."""
    return {
        "model_bf16": {
            "repo": MODEL_BF16_REPO,
            "revision": MODEL_BF16_REV,
            "architecture": DORY2_ARCHITECTURE,
            "model_type": DORY2_MODEL_TYPE,
            "num_hidden_layers": DORY2_NUM_HIDDEN_LAYERS,
            "max_position_embeddings": DORY2_MAX_CONTEXT,
        },
        "model_gguf": {
            "repo": MODEL_GGUF_REPO,
            "revision": MODEL_GGUF_REV,
            "filename": MODEL_GGUF_FILE,
        },
        "model_nvfp4": {
            "repo": MODEL_NVFP4_REPO,
            "revision": MODEL_NVFP4_REV,
        },
        "llama_cpp": {
            "repo": LLAMA_CPP_REPO,
            "branch": LLAMA_CPP_BRANCH,
            "commit": LLAMA_CPP_COMMIT,
            "hf_ui_version": LLAMA_CPP_UI_VERSION,
            "pr": LLAMA_CPP_PR,
        },
        "vllm": {
            "repo": VLLM_REPO,
            "branch": VLLM_BRANCH,
            "commit": VLLM_COMMIT,
            "precompiled_wheel_commit": VLLM_PRECOMPILED_WHEEL_COMMIT,
            "pr": VLLM_PR,
        },
    }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class CommandSpec:
    """Representa um comando pronto para impressao em shell ou execucao via subprocess."""

    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    description: str = ""

    def to_shell(self) -> str:
        parts: list[str] = []
        for key, val in self.env.items():
            parts.append(f"{key}={shlex.quote(val)}")
        parts.append(shlex.join(self.argv))
        cmd = " ".join(parts)
        if self.cwd:
            return f"(cd {shlex.quote(self.cwd)} && {cmd})"
        return cmd

    def to_powershell(self) -> str:
        """Formata o comando para PowerShell em Windows nativo."""
        def quote(value: str) -> str:
            # PowerShell trata apóstrofos tipográficos como delimitadores.
            for single_quote in "'‘’‚‛":
                value = value.replace(single_quote, single_quote * 2)
            return f"'{value}'"

        invocation = "& " + " ".join(quote(part) for part in self.argv)
        if self.env:
            assignments = "; ".join(f"$env:{key}={quote(val)}" for key, val in self.env.items())
            invocation = f"{assignments}; {invocation}"
        if self.cwd:
            return (
                f"Push-Location {quote(self.cwd)}; "
                f"try {{ {invocation} }} finally {{ Pop-Location }}"
            )
        return invocation

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "cwd": self.cwd,
            "env": dict(self.env),
            "argv": list(self.argv),
            "shell": self.to_shell(),
        }


@dataclass(frozen=True)
class SetupConfig:
    """Configuracao de setup/compilacao do backend selecionado."""

    backend: str
    llama_dir: str = "./llama.cpp-dory"
    build_dir: str = "build-cuda"
    llama_gpu_backend: str = "cuda"
    cuda_arch: str | None = None
    parallel_jobs: int | None = None
    pin_vllm_commit: bool = True
    python_bin: str = "python3"


@dataclass(frozen=True)
class ServeConfig:
    """Configuracao de servidor local OpenAI-compat para Dory2.0-4B."""

    backend: str
    loops: int = 2
    kv_mode: str = "per_loop"
    port: int | None = None
    host: str = "127.0.0.1"
    alias: str = DEFAULT_ALIAS
    ctx_size: int | None = None
    loop_draft: bool = False
    draft_loops: int = 1
    num_speculative_tokens: int = 3

    # Opcoes especificas do llama.cpp (CUDA ou Vulkan)
    llama_dir: str = "./llama.cpp-dory"
    build_dir: str = "build-cuda"
    llama_gpu_backend: str = "cuda"
    server: str | None = None
    model_path: str = f"./{MODEL_GGUF_FILE}"
    n_gpu_layers: int = DEFAULT_LLAMA_NGL_8GB
    parallel: int = 1
    batch_size: int = 512
    ubatch_size: int = 512
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    flash_attn: str = "on"
    reasoning: str = "on"
    temp: float = 1.0
    top_p: float = 0.95

    # Opcoes especificas do vLLM
    model_variant: str = "bf16"
    vllm_model: str | None = None
    vllm_revision: str | None = None
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    attention_backend: str = "FLASH_ATTN"
    reasoning_parser: str = "nemotron_v3"
    tool_call_parser: str = "qwen3_coder"
    enable_auto_tool_choice: bool = True

    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        if self.backend in DEFAULT_PORTS:
            return DEFAULT_PORTS[self.backend]
        raise ValueError(f"Backend invalido: {self.backend!r}")

    def resolved_ctx_size(self) -> int:
        if self.ctx_size is not None:
            return self.ctx_size
        if self.backend in DEFAULT_CTX_8GB:
            return DEFAULT_CTX_8GB[self.backend]
        raise ValueError(f"Backend invalido: {self.backend!r}")

    def resolved_vllm_model(self) -> tuple[str, str | None]:
        if self.vllm_model:
            return self.vllm_model, self.vllm_revision
        if self.model_variant == "bf16":
            rev = MODEL_BF16_REV if self.vllm_revision is None else self.vllm_revision
            return MODEL_BF16_REPO, rev or None
        if self.model_variant == "nvfp4":
            rev = MODEL_NVFP4_REV if self.vllm_revision is None else self.vllm_revision
            return MODEL_NVFP4_REPO, rev or None
        raise ValueError(
            "Para model_variant='custom', informe vllm_model explicitamente."
        )


def validate_setup_config(cfg: SetupConfig) -> None:
    """Valida restricoes de configuracao de setup."""
    if cfg.backend not in VALID_BACKENDS:
        raise ValueError(
            f"backend deve ser um de {VALID_BACKENDS}, recebido: {cfg.backend!r}"
        )
    if not cfg.llama_dir or not cfg.llama_dir.strip():
        raise ValueError("llama_dir nao pode ser vazio")
    if not cfg.build_dir or not cfg.build_dir.strip():
        raise ValueError("build_dir nao pode ser vazio")
    if cfg.llama_gpu_backend not in VALID_LLAMA_GPU_BACKENDS:
        raise ValueError(
            f"llama_gpu_backend deve ser um de {VALID_LLAMA_GPU_BACKENDS}, "
            f"recebido: {cfg.llama_gpu_backend!r}"
        )
    if cfg.cuda_arch is not None:
        if cfg.llama_gpu_backend != "cuda":
            raise ValueError("cuda_arch so se aplica a llama_gpu_backend='cuda'")
        if not _CUDA_ARCH_RE.match(cfg.cuda_arch):
            raise ValueError(
                f"cuda_arch invalido: {cfg.cuda_arch!r} (ex.: '89', '120', '89;120')"
            )
    if cfg.parallel_jobs is not None:
        if not _is_strict_int(cfg.parallel_jobs) or cfg.parallel_jobs < 1:
            raise ValueError(
                f"parallel_jobs deve ser inteiro >= 1, recebido: {cfg.parallel_jobs!r}"
            )
    if not cfg.python_bin or not cfg.python_bin.strip():
        raise ValueError("python_bin nao pode ser vazio")


def validate_serve_config(cfg: ServeConfig) -> None:
    """Valida todas as restricoes oficiais de Dory2.0 para llama.cpp e vLLM."""
    if cfg.backend not in VALID_BACKENDS:
        raise ValueError(
            f"backend deve ser um de {VALID_BACKENDS}, recebido: {cfg.backend!r}"
        )
    if not _is_strict_int(cfg.loops) or cfg.loops not in VALID_LOOPS:
        raise ValueError(
            f"loops deve ser inteiro em {VALID_LOOPS}, recebido: {cfg.loops!r}"
        )
    if cfg.kv_mode not in VALID_KV_MODES:
        raise ValueError(
            f"kv_mode deve ser um de {VALID_KV_MODES}, recebido: {cfg.kv_mode!r}"
        )
    if cfg.llama_gpu_backend not in VALID_LLAMA_GPU_BACKENDS:
        raise ValueError(
            f"llama_gpu_backend deve ser um de {VALID_LLAMA_GPU_BACKENDS}, "
            f"recebido: {cfg.llama_gpu_backend!r}"
        )

    port = cfg.resolved_port()
    if not _is_strict_int(port) or not (1 <= port <= 65535):
        raise ValueError(f"port deve estar em 1..65535, recebido: {port!r}")

    if not cfg.host or any(ch.isspace() for ch in cfg.host):
        raise ValueError(f"host invalido: {cfg.host!r}")
    if not cfg.alias or any(ch.isspace() for ch in cfg.alias):
        raise ValueError(f"alias invalido: {cfg.alias!r}")

    ctx_size = cfg.resolved_ctx_size()
    if not _is_strict_int(ctx_size) or not (256 <= ctx_size <= DORY2_MAX_CONTEXT):
        raise ValueError(
            f"ctx_size deve ser inteiro em 256..{DORY2_MAX_CONTEXT}, recebido: {ctx_size!r}"
        )

    if cfg.backend == "llama":
        if cfg.loop_draft:
            raise ValueError(
                "loop_draft nao e suportado no backend 'llama'; use --backend vllm."
            )
        if cfg.server is not None and not cfg.server.strip():
            raise ValueError("server nao pode ser vazio no backend 'llama'")
        if not cfg.model_path or not cfg.model_path.strip():
            raise ValueError("model_path nao pode ser vazio no backend 'llama'")
        if not _is_strict_int(cfg.n_gpu_layers) or not (0 <= cfg.n_gpu_layers <= 999):
            raise ValueError(
                f"n_gpu_layers deve ser inteiro em 0..999, recebido: {cfg.n_gpu_layers!r}"
            )
        if not _is_strict_int(cfg.parallel) or cfg.parallel < 1:
            raise ValueError(
                f"parallel deve ser inteiro >= 1, recebido: {cfg.parallel!r}"
            )
        if not _is_strict_int(cfg.batch_size) or cfg.batch_size < 1:
            raise ValueError(
                f"batch_size deve ser inteiro >= 1, recebido: {cfg.batch_size!r}"
            )
        if not _is_strict_int(cfg.ubatch_size) or not (1 <= cfg.ubatch_size <= cfg.batch_size):
            raise ValueError(
                "ubatch_size deve ser inteiro em 1..batch_size, "
                f"recebido: {cfg.ubatch_size!r} (batch_size={cfg.batch_size!r})"
            )
        if cfg.cache_type_k not in VALID_CACHE_TYPES:
            raise ValueError(
                f"cache_type_k deve ser um de {VALID_CACHE_TYPES}, recebido: {cfg.cache_type_k!r}"
            )
        if cfg.cache_type_v not in VALID_CACHE_TYPES:
            raise ValueError(
                f"cache_type_v deve ser um de {VALID_CACHE_TYPES}, recebido: {cfg.cache_type_v!r}"
            )
        if cfg.flash_attn not in VALID_FLASH_ATTN:
            raise ValueError(
                f"flash_attn deve ser um de {VALID_FLASH_ATTN}, recebido: {cfg.flash_attn!r}"
            )
        if cfg.reasoning not in VALID_REASONING:
            raise ValueError(
                f"reasoning deve ser um de {VALID_REASONING}, recebido: {cfg.reasoning!r}"
            )
        if not (0.0 <= cfg.temp <= 2.0):
            raise ValueError(f"temp deve estar em 0.0..2.0, recebido: {cfg.temp!r}")
        if not (0.0 < cfg.top_p <= 1.0):
            raise ValueError(f"top_p deve estar em (0.0, 1.0], recebido: {cfg.top_p!r}")

    elif cfg.backend == "vllm":
        if cfg.model_variant not in VALID_VLLM_VARIANTS:
            raise ValueError(
                f"model_variant deve ser um de {VALID_VLLM_VARIANTS}, "
                f"recebido: {cfg.model_variant!r}"
            )
        cfg.resolved_vllm_model()
        if cfg.dtype not in VALID_VLLM_DTYPES:
            raise ValueError(
                f"dtype deve ser um de {VALID_VLLM_DTYPES}, recebido: {cfg.dtype!r}"
            )
        if not (0.1 <= cfg.gpu_memory_utilization <= 0.98):
            raise ValueError(
                "gpu_memory_utilization deve estar em 0.1..0.98, "
                f"recebido: {cfg.gpu_memory_utilization!r}"
            )
        if cfg.loop_draft:
            if not _is_strict_int(cfg.draft_loops) or cfg.draft_loops < 1:
                raise ValueError(
                    f"draft_loops deve ser inteiro >= 1, recebido: {cfg.draft_loops!r}"
                )
            if cfg.draft_loops >= cfg.loops:
                raise ValueError(
                    f"loop_draft exige draft_loops < loops (recebido draft_loops={cfg.draft_loops}, "
                    f"loops={cfg.loops}); use --loops >= 2."
                )
            if not _is_strict_int(cfg.num_speculative_tokens) or not (
                1 <= cfg.num_speculative_tokens <= 16
            ):
                raise ValueError(
                    "num_speculative_tokens deve ser inteiro em 1..16, "
                    f"recebido: {cfg.num_speculative_tokens!r}"
                )


def collect_hardware_warnings(cfg: ServeConfig) -> list[str]:
    """Retorna avisos operacionais para perfil tipico de 8 GB VRAM + 32 GB RAM."""
    warnings: list[str] = []
    ctx_size = cfg.resolved_ctx_size()

    if cfg.backend == "llama":
        if _is_windows():
            warnings.append(
                "Windows nativo: o build do fork gerado aqui e Linux/WSL; use WSL2 ou "
                "server apontando para llama-server.exe precompilado com o patch Dory2. "
                "Binarios upstream sem o PR draft nao sao caminho Dory2 validado."
            )
        if cfg.n_gpu_layers > 40:
            warnings.append(
                f"n_gpu_layers={cfg.n_gpu_layers} pode exceder 8 GB de VRAM com GGUF BF16 (~8 GB totais); "
                f"para RTX 4060/5060 Ti 8 GB comece em 24..32 e ajuste conforme o uso real."
            )
        if ctx_size > 8192 and cfg.kv_mode == "per_loop" and cfg.loops >= 3:
            warnings.append(
                f"ctx_size={ctx_size} com kv_mode=per_loop e loops={cfg.loops} aumenta bastante a memoria "
                "de KV cache (ate 2.5x em K=4); considere --kv-mode last_loop ou --ctx-size <= 8192."
            )
    elif cfg.backend == "vllm":
        model_id, _ = cfg.resolved_vllm_model()
        if cfg.model_variant == "bf16" and model_id == MODEL_BF16_REPO:
            warnings.append(
                "Dory2.0-4B-BF16 ocupa ~8 GB so de pesos e tende a dar OOM em GPUs de 8 GB VRAM no vLLM; "
                "em 8 GB considere --model-variant nvfp4 (em Blackwell, ex. RTX 5060 Ti) ou --backend llama com offload parcial."
            )
        if cfg.model_variant == "nvfp4":
            warnings.append(
                "NVFP4 (~3.5 GB) requer suporte a FP4/Blackwell para aceleracao nativa (ex. RTX 5060 Ti); "
                "em RTX 4060 (Ada sm_89) prefira --backend llama com GGUF BF16 e offload parcial."
            )
        if cfg.loop_draft and not cfg.enable_prefix_caching:
            warnings.append(
                "Com loop_draft ativo, o prefix caching fica desligado sem --enable-prefix-caching."
            )
    return warnings


def build_setup_commands(cfg: SetupConfig) -> list[CommandSpec]:
    """Gera a sequencia oficial de comandos de setup para llama.cpp CUDA ou vLLM Dory2."""
    validate_setup_config(cfg)

    if cfg.backend == "llama":
        gpu_backend = cfg.llama_gpu_backend
        cmake_argv = [
            "cmake",
            "-S",
            ".",
            "-B",
            cfg.build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if gpu_backend == "cuda":
            cmake_argv.extend(["-DGGML_CUDA=ON", "-DGGML_CUDA_GRAPHS=ON"])
        else:
            cmake_argv.extend(["-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON"])
        cmake_argv.extend(
            [
                "-DGGML_NATIVE=OFF",
                "-DLLAMA_BUILD_SERVER=ON",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_APP=OFF",
                "-DLLAMA_BUILD_UI=OFF",
                "-DLLAMA_USE_PREBUILT_UI=ON",
            ]
        )
        if cfg.cuda_arch:
            cmake_argv.append(f"-DCMAKE_CUDA_ARCHITECTURES={cfg.cuda_arch}")

        build_argv = [
            "cmake",
            "--build",
            cfg.build_dir,
            "--target",
            "llama-server",
            "llama-quantize",
            "--parallel",
        ]
        if cfg.parallel_jobs is not None:
            build_argv.append(str(cfg.parallel_jobs))

        bin_dir = str(Path(cfg.build_dir) / "bin")
        server_bin = str(Path(".") / cfg.build_dir / "bin" / _executable_path("llama-server"))
        return [
            CommandSpec(
                argv=[
                    "git",
                    "clone",
                    "--branch",
                    LLAMA_CPP_BRANCH,
                    LLAMA_CPP_REPO,
                    cfg.llama_dir,
                ],
                description=(
                    "Clonar fork shan18/llama.cpp com suporte draft a Dory2.0 "
                    "(build gerado para Linux/WSL; Windows nativo requer WSL2 ou "
                    "llama-server.exe precompilado compatível com o patch)"
                ),
            ),
            CommandSpec(
                argv=["git", "checkout", "--detach", LLAMA_CPP_COMMIT],
                cwd=cfg.llama_dir,
                description="Fixar commit pinado do fork llama.cpp para Dory2.0",
            ),
            CommandSpec(
                argv=cmake_argv,
                env={"HF_UI_VERSION": LLAMA_CPP_UI_VERSION},
                cwd=cfg.llama_dir,
                description=f"Configurar build {gpu_backend.upper()} do llama-server com UI prebuilt",
            ),
            CommandSpec(
                argv=build_argv,
                cwd=cfg.llama_dir,
                description=f"Compilar llama-server e llama-quantize com {gpu_backend.upper()}",
            ),
            CommandSpec(
                argv=[server_bin, "--list-devices"],
                env=_shared_library_env(bin_dir),
                cwd=cfg.llama_dir,
                description=f"Verificar deteccao de dispositivos {gpu_backend.upper()} pelo llama-server",
            ),
        ]

    vllm_ref = VLLM_COMMIT if cfg.pin_vllm_commit else VLLM_BRANCH
    return [
        CommandSpec(
            argv=[
                cfg.python_bin,
                "-m",
                "pip",
                "install",
                f"git+{VLLM_REPO}@{vllm_ref}",
            ],
            env={
                "VLLM_USE_PRECOMPILED": "1",
                "VLLM_PRECOMPILED_WHEEL_COMMIT": VLLM_PRECOMPILED_WHEEL_COMMIT,
            },
            description="Instalar vLLM oficial Dory2.0 reutilizando kernels CUDA precompilados",
        )
    ]


def build_serve_command(cfg: ServeConfig) -> CommandSpec:
    """Gera o comando de execucao local do servidor OpenAI-compat para Dory2.0."""
    validate_serve_config(cfg)
    port = cfg.resolved_port()
    ctx_size = cfg.resolved_ctx_size()

    if cfg.backend == "llama":
        if cfg.server:
            server_bin = _executable_path(cfg.server)
            bin_dir = os.path.dirname(server_bin) or None
        else:
            bin_dir = str(Path(cfg.llama_dir) / cfg.build_dir / "bin")
            server_bin = str(Path(bin_dir) / _executable_path("llama-server"))
        override_kv = (
            f"dory2.num_loops=int:{cfg.loops},"
            f"dory2.recurrent_kv_cache_mode=str:{cfg.kv_mode}"
        )
        argv = [
            server_bin,
            "-m",
            cfg.model_path,
            "--alias",
            cfg.alias,
            "--host",
            cfg.host,
            "--port",
            str(port),
            "-ngl",
            str(cfg.n_gpu_layers),
            "--ctx-size",
            str(ctx_size),
            "--parallel",
            str(cfg.parallel),
            "--batch-size",
            str(cfg.batch_size),
            "--ubatch-size",
            str(cfg.ubatch_size),
            "--cache-type-k",
            cfg.cache_type_k,
            "--cache-type-v",
            cfg.cache_type_v,
            "--flash-attn",
            cfg.flash_attn,
            "--no-context-shift",
            "--jinja",
            "--reasoning",
            cfg.reasoning,
            "--temp",
            f"{cfg.temp:g}",
            "--top-p",
            f"{cfg.top_p:g}",
            "--top-k",
            "0",
            "--min-p",
            "0",
            "--repeat-penalty",
            "1",
            "--override-kv",
            override_kv,
        ]
        return CommandSpec(
            argv=argv,
            env=_shared_library_env(bin_dir) if bin_dir else {},
            description=(
                f"Subir llama-server {cfg.llama_gpu_backend.upper()} Dory2.0 "
                f"(alias={cfg.alias}, K={cfg.loops}, kv={cfg.kv_mode}, "
                f"ngl={cfg.n_gpu_layers}, ctx={ctx_size})"
            ),
        )

    model_id, revision = cfg.resolved_vllm_model()
    hf_overrides = json.dumps(
        {
            "n_recurrent_loops": cfg.loops,
            "recurrent_kv_cache_mode": cfg.kv_mode,
        },
        separators=(",", ":"),
    )
    attn_config = json.dumps({"backend": cfg.attention_backend}, separators=(",", ":"))

    argv = [
        "vllm",
        "serve",
        model_id,
        "--served-model-name",
        cfg.alias,
        "--host",
        cfg.host,
        "--port",
        str(port),
        "--dtype",
        cfg.dtype,
        "--max-model-len",
        str(ctx_size),
        "--gpu-memory-utilization",
        f"{cfg.gpu_memory_utilization:g}",
        "--hf-overrides",
        hf_overrides,
    ]
    if revision:
        argv.extend(["--revision", revision])
    if cfg.loop_draft:
        spec_config = json.dumps(
            {
                "method": "loop_draft",
                "num_speculative_tokens": cfg.num_speculative_tokens,
                "draft_loops": cfg.draft_loops,
            },
            separators=(",", ":"),
        )
        argv.extend(["--speculative-config", spec_config])
    if cfg.enable_prefix_caching:
        argv.append("--enable-prefix-caching")
    argv.extend(
        [
            "--attention-config",
            attn_config,
            "--reasoning-parser",
            cfg.reasoning_parser,
            "--tool-call-parser",
            cfg.tool_call_parser,
        ]
    )
    if cfg.enable_auto_tool_choice:
        argv.append("--enable-auto-tool-choice")

    return CommandSpec(
        argv=argv,
        description=(
            f"Subir vLLM Dory2.0 (alias={cfg.alias}, K={cfg.loops}, "
            f"kv={cfg.kv_mode}, loop_draft={cfg.loop_draft}, ctx={ctx_size})"
        ),
    )


def render_shell_script(commands: Sequence[CommandSpec]) -> str:
    """Formata uma sequencia de CommandSpec como bloco copiavel do shell da plataforma."""
    windows = _is_windows()
    lines = [] if windows else ["set -euo pipefail"]
    for spec in commands:
        if spec.description:
            lines.append(f"# {spec.description}")
        lines.append(spec.to_powershell() if windows else spec.to_shell())
    return "\n".join(lines)


def execute_commands(
    commands: Sequence[CommandSpec],
    *,
    runner: Callable[..., Any] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> list[int]:
    """Executa os comandos em sequencia, propagando env e cwd e falhando em erro."""
    return_codes: list[int] = []
    env_source = os.environ if base_env is None else base_env
    for spec in commands:
        merged_env = dict(env_source)
        for key, val in spec.env.items():
            if key == "LD_LIBRARY_PATH" and merged_env.get("LD_LIBRARY_PATH"):
                if val not in merged_env["LD_LIBRARY_PATH"].split(os.pathsep):
                    merged_env[key] = f"{val}{os.pathsep}{merged_env['LD_LIBRARY_PATH']}"
            else:
                merged_env[key] = val
        result = runner(spec.argv, cwd=spec.cwd, env=merged_env, check=False)
        rc = int(getattr(result, "returncode", 0))
        return_codes.append(rc)
        if rc != 0:
            raise RuntimeError(
                f"Comando falhou com codigo {rc}: {spec.to_shell()}"
            )
    return return_codes


def config_to_dict(cfg: ServeConfig | SetupConfig) -> dict[str, Any]:
    """Serializa ServeConfig ou SetupConfig para dicionario."""
    return asdict(cfg)
