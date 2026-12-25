"""CLI para gerar e executar comandos de setup e serve local do Dory2.0-4B.

Uso rapido:
    python -m scripts.dory2_serve --backend llama --loops 2 --kv-mode per_loop --port 8080
    python -m scripts.dory2_serve --backend vllm --loops 4 --kv-mode last_loop --loop-draft --port 8000
    python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89
    python -m scripts.dory2_serve --action pins
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Sequence

from lib.dory2_serve import (
    DEFAULT_ALIAS,
    DEFAULT_LLAMA_NGL_8GB,
    MODEL_GGUF_FILE,
    VALID_BACKENDS,
    VALID_KV_MODES,
    VALID_LLAMA_GPU_BACKENDS,
    VALID_VLLM_VARIANTS,
    ServeConfig,
    SetupConfig,
    build_serve_command,
    build_setup_commands,
    collect_hardware_warnings,
    execute_commands,
    get_pins,
    render_shell_script,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_serve",
        description=(
            "Gera (modo somente imprimir) ou executa comandos oficiais de setup e serve "
            "para NVIDIA-Nemotron-Labs-Dory2.0-4B em llama.cpp CUDA ou vLLM."
        ),
    )
    parser.add_argument(
        "--action",
        choices=("serve", "setup", "pins"),
        default="serve",
        help="Acao: serve (padrao), setup (build/install) ou pins (reprodutibilidade).",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="llama",
        help="Backend de inferencia: llama (llama.cpp CUDA) ou vllm (vLLM Dory2).",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=2,
        help="Numero de loops recorrentes K (1..4; padrao: 2).",
    )
    parser.add_argument(
        "--kv-mode",
        choices=VALID_KV_MODES,
        default="per_loop",
        help="Modo de KV cache recorrente: per_loop ou last_loop (padrao: per_loop).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Porta local do servidor (padrao: 8080 para llama, 8000 para vllm).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host de bind local (padrao: 127.0.0.1).",
    )
    parser.add_argument(
        "--alias",
        default=DEFAULT_ALIAS,
        help=f"Alias/nome do modelo servido na API OpenAI-compat (padrao: {DEFAULT_ALIAS}).",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=None,
        help="Tamanho de contexto (padrao 8GB: 4096 para llama, 8192 para vllm; max 262144).",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--print-only",
        action="store_true",
        default=True,
        help="Apenas imprime os comandos sem executar (padrao).",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Executa os comandos gerados localmente via subprocess.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emite saida estruturada em JSON (commands, warnings, pins).",
    )

    # Opcoes self-speculative decoding (vLLM)
    parser.add_argument(
        "--loop-draft",
        action="store_true",
        default=False,
        help="Ativa self-speculative decoding loop_draft (suportado apenas no vLLM com loops >= 2).",
    )
    parser.add_argument(
        "--draft-loops",
        type=int,
        default=1,
        help="Numero de loops do rascunho em loop_draft (1 <= draft_loops < loops; padrao: 1).",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=3,
        help="Tokens especulativos por passo em loop_draft (1..16; padrao: 3).",
    )

    # Opcoes llama.cpp CUDA/Vulkan
    llama_grp = parser.add_argument_group("llama.cpp CUDA/Vulkan")
    llama_grp.add_argument(
        "--llama-dir",
        default="./llama.cpp-dory",
        help="Diretorio do clone llama.cpp-dory (padrao: ./llama.cpp-dory).",
    )
    llama_grp.add_argument(
        "--build-dir",
        default=None,
        help="Subdiretorio de build CMake (padrao: build-cuda para CUDA, build-vulkan para Vulkan).",
    )
    llama_grp.add_argument(
        "--llama-gpu-backend",
        choices=VALID_LLAMA_GPU_BACKENDS,
        default="cuda",
        help="Backend GPU do llama.cpp: cuda (padrao, preservado) ou vulkan (explicito, experimental).",
    )
    llama_grp.add_argument(
        "--server",
        default=None,
        help=(
            "Executável llama-server customizado (ex.: llama-server.exe precompilado no Windows); "
            "padrao: binário do build configurado."
        ),
    )
    llama_grp.add_argument(
        "--model-path",
        default=f"./{MODEL_GGUF_FILE}",
        help=f"Caminho local do arquivo GGUF BF16 (padrao: ./{MODEL_GGUF_FILE}).",
    )
    llama_grp.add_argument(
        "--n-gpu-layers",
        "--ngl",
        dest="n_gpu_layers",
        type=int,
        default=DEFAULT_LLAMA_NGL_8GB,
        help=(
            f"Camadas em GPU para offload parcial (0..999; padrao {DEFAULT_LLAMA_NGL_8GB}/52 "
            "para 8 GB VRAM + 32 GB RAM; 999 para offload total)."
        ),
    )
    llama_grp.add_argument("--parallel", type=int, default=1)
    llama_grp.add_argument("--batch-size", type=int, default=512)
    llama_grp.add_argument("--ubatch-size", type=int, default=512)
    llama_grp.add_argument("--cache-type-k", default="f16")
    llama_grp.add_argument("--cache-type-v", default="f16")
    llama_grp.add_argument("--flash-attn", default="on")
    llama_grp.add_argument("--reasoning", default="on")
    llama_grp.add_argument("--temp", type=float, default=1.0)
    llama_grp.add_argument("--top-p", type=float, default=0.95)
    llama_grp.add_argument(
        "--cuda-arch",
        default=None,
        help="CMAKE_CUDA_ARCHITECTURES no setup llama.cpp (ex.: 89 para RTX 4060, 120 para RTX 5060 Ti).",
    )
    llama_grp.add_argument(
        "--parallel-jobs",
        type=int,
        default=None,
        help="Numero de jobs paralelos no cmake --build (padrao: automatico).",
    )

    # Opcoes vLLM
    vllm_grp = parser.add_argument_group("vLLM Dory2")
    vllm_grp.add_argument(
        "--model-variant",
        choices=VALID_VLLM_VARIANTS,
        default="bf16",
        help="Variante oficial para vLLM: bf16, nvfp4 ou custom (padrao: bf16).",
    )
    vllm_grp.add_argument(
        "--vllm-model",
        default=None,
        help="Repo HF ou caminho local customizado para vLLM (sobrescreve --model-variant).",
    )
    vllm_grp.add_argument(
        "--vllm-revision",
        default=None,
        help="Revisao HF para vLLM (use '' para omitir --revision, ex.: checkpoint local).",
    )
    vllm_grp.add_argument("--dtype", default="bfloat16")
    vllm_grp.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    vllm_grp.add_argument(
        "--no-prefix-caching",
        action="store_true",
        default=False,
        help="Desativa --enable-prefix-caching no vLLM.",
    )
    vllm_grp.add_argument("--attention-backend", default="FLASH_ATTN")
    vllm_grp.add_argument("--reasoning-parser", default="nemotron_v3")
    vllm_grp.add_argument("--tool-call-parser", default="qwen3_coder")
    vllm_grp.add_argument(
        "--no-auto-tool-choice",
        action="store_true",
        default=False,
        help="Nao inclui --enable-auto-tool-choice no vLLM.",
    )
    vllm_grp.add_argument(
        "--use-vllm-branch",
        action="store_true",
        default=False,
        help="No setup vLLM, usa o nome da branch em vez do commit pinado.",
    )
    vllm_grp.add_argument(
        "--python-bin",
        default="python3",
        help="Executavel Python usado no pip install do setup vLLM (padrao: python3).",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[..., Any] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    build_dir = args.build_dir or (
        "build-vulkan" if args.llama_gpu_backend == "vulkan" else "build-cuda"
    )

    if args.action == "pins":
        print(json.dumps(get_pins(), indent=2, ensure_ascii=False))
        return 0

    try:
        warnings: list[str] = []
        if args.action == "setup":
            setup_cfg = SetupConfig(
                backend=args.backend,
                llama_dir=args.llama_dir,
                build_dir=build_dir,
                llama_gpu_backend=args.llama_gpu_backend,
                cuda_arch=args.cuda_arch,
                parallel_jobs=args.parallel_jobs,
                pin_vllm_commit=not args.use_vllm_branch,
                python_bin=args.python_bin,
            )
            commands = build_setup_commands(setup_cfg)
        else:
            serve_cfg = ServeConfig(
                backend=args.backend,
                loops=args.loops,
                kv_mode=args.kv_mode,
                port=args.port,
                host=args.host,
                alias=args.alias,
                ctx_size=args.ctx_size,
                loop_draft=args.loop_draft,
                draft_loops=args.draft_loops,
                num_speculative_tokens=args.num_speculative_tokens,
                llama_dir=args.llama_dir,
                build_dir=build_dir,
                llama_gpu_backend=args.llama_gpu_backend,
                server=args.server,
                model_path=args.model_path,
                n_gpu_layers=args.n_gpu_layers,
                parallel=args.parallel,
                batch_size=args.batch_size,
                ubatch_size=args.ubatch_size,
                cache_type_k=args.cache_type_k,
                cache_type_v=args.cache_type_v,
                flash_attn=args.flash_attn,
                reasoning=args.reasoning,
                temp=args.temp,
                top_p=args.top_p,
                model_variant=args.model_variant,
                vllm_model=args.vllm_model,
                vllm_revision=args.vllm_revision,
                dtype=args.dtype,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enable_prefix_caching=not args.no_prefix_caching,
                attention_backend=args.attention_backend,
                reasoning_parser=args.reasoning_parser,
                tool_call_parser=args.tool_call_parser,
                enable_auto_tool_choice=not args.no_auto_tool_choice,
            )
            commands = [build_serve_command(serve_cfg)]
            warnings = collect_hardware_warnings(serve_cfg)
    except ValueError as exc:
        print(f"Erro de validacao: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            "action": args.action,
            "backend": args.backend,
            "execute": args.execute,
            "commands": [cmd.to_dict() for cmd in commands],
            "warnings": warnings,
            "pins": get_pins(),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for warn in warnings:
            print(f"# AVISO: {warn}", file=sys.stderr)
        print(render_shell_script(commands))

    if args.execute:
        try:
            if runner is None:
                execute_commands(commands)
            else:
                execute_commands(commands, runner=runner)
        except (RuntimeError, OSError) as exc:
            print(f"Erro na execucao: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
