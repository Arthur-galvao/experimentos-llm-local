"""CLI print-only/execute para ajustar inferência Dory2.0 em GPUs de 8 GB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from lib.dory2_fit import (
    PROFILES,
    FitConfig,
    base_manifest,
    execute_fit,
    parse_ngl_ladder,
    render_plan_text,
    write_manifest,
)
from lib.dory2_serve import VALID_LLAMA_GPU_BACKENDS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=FitConfig.model_path, help="Caminho do GGUF BF16 local")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="8gb_balanced")
    parser.add_argument(
        "--ngl-ladder",
        default=None,
        help="Escada customizada separada por vírgulas, ex.: 32,28,24,20,16,12,8,0",
    )
    parser.add_argument("--server", default=None, help="Sobrescreve apenas o executável llama-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="Índice local exposto em CUDA_VISIBLE_DEVICES (CUDA) ou GGML_VK_VISIBLE_DEVICES (Vulkan)",
    )
    parser.add_argument("--loops", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="last_loop")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alias", default="dory")
    parser.add_argument("--llama-dir", default="./llama.cpp-dory")
    parser.add_argument(
        "--build-dir",
        default=None,
        help="Subdiretório de build (padrão: build-cuda para CUDA, build-vulkan para Vulkan)",
    )
    parser.add_argument(
        "--llama-gpu-backend",
        choices=VALID_LLAMA_GPU_BACKENDS,
        default="cuda",
        help="Backend GPU do llama.cpp: cuda (padrão) ou vulkan (explícito/experimental)",
    )
    parser.add_argument("--probe-prompt", default="Responda apenas: ok")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--attempt-timeout", type=float, default=300.0)
    parser.add_argument("--execute", action="store_true", help="Sobe processo local e mede picos reais")
    parser.add_argument("--json", action="store_true", help="Imprime manifesto JSON em stdout")
    parser.add_argument("--manifest", type=Path, help="Grava manifesto JSON no caminho indicado")
    return parser


def config_from_args(args: argparse.Namespace) -> FitConfig:
    ladder = parse_ngl_ladder(args.ngl_ladder) if args.ngl_ladder else None
    build_dir = args.build_dir or (
        "build-vulkan" if args.llama_gpu_backend == "vulkan" else "build-cuda"
    )
    return FitConfig(
        model_path=args.model_path,
        profile=args.profile,
        ngl_ladder=ladder,
        server=args.server,
        host=args.host,
        port=args.port,
        gpu_index=args.gpu,
        loops=args.loops,
        kv_mode=args.kv_mode,
        ctx_size=args.ctx_size,
        max_tokens=args.max_tokens,
        seed=args.seed,
        alias=args.alias,
        llama_dir=args.llama_dir,
        build_dir=build_dir,
        llama_gpu_backend=args.llama_gpu_backend,
        probe_prompt=args.probe_prompt,
        startup_timeout=args.startup_timeout,
        request_timeout=args.request_timeout,
        attempt_timeout=args.attempt_timeout,
    )


def render_execute_text(manifest: dict) -> str:
    lines = [f"Status: {manifest.get('status', 'desconhecido')}"]
    for attempt in manifest.get("attempts", []):
        lines.append(
            "- ngl {ngl}: {status} ({error_class}) gpu={gpu} MiB ram={ram} MiB".format(
                ngl=attempt.get("ngl"),
                status=attempt.get("status"),
                error_class=attempt.get("error_class") or "sem erro",
                gpu=attempt.get("gpu_peak_mib"),
                ram=attempt.get("ram_peak_mib"),
            )
        )
    selected = manifest.get("selected")
    if selected:
        lines.extend(["", "Comando selecionado:", selected["shell"]])
    if manifest.get("limitations"):
        lines.append("")
        lines.extend(f"Limitação: {item}" for item in manifest["limitations"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        manifest = execute_fit(config) if args.execute else base_manifest(config, print_only=True)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"erro: {exc}\n")

    if args.manifest:
        write_manifest(manifest, args.manifest)
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.execute:
        print(render_execute_text(manifest))
    else:
        print(render_plan_text(manifest))

    if not args.execute:
        return 0
    status = manifest.get("status")
    if status == "success":
        return 0
    return 2 if status == "contract_error" else 3


if __name__ == "__main__":
    sys.exit(main())
