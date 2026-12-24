"""CLI offline para estimativas analíticas de memória do Dory2.0-4B.

Não baixa pesos, não executa modelo, não mede GPU e não altera guardas de treino/inferência.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from lib.dory2_budget import (
    CACHE_TYPE_BYTES_PER_ELEMENT,
    LORA_TARGET_PRESETS,
    MACHINE_PROFILES,
    PRESETS,
    TRAINING_BASE_PRECISIONS,
    VALID_KV_MODES,
    VALID_LOOPS,
    InferenceInputs,
    TrainingInputs,
    estimate_inference,
    estimate_training,
    format_report,
    preset_names,
    run_preset,
)

MACHINE_CHOICES = (*sorted(MACHINE_PROFILES), "custom")


def _machine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--machine", choices=MACHINE_CHOICES, default="rtx4060-32gb")
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    parser.add_argument("--gpu-os-slack-gib", type=float, default=None)
    parser.add_argument("--ram-os-slack-gib", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_budget",
        description="Calculadora analítica offline de VRAM/RAM para Dory2.0-4B em PCs de 8 GiB VRAM.",
    )
    parser.add_argument("--json", action="store_true", help="Emite JSON reproduzível com chaves ordenadas.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inference = subparsers.add_parser("inference", help="Estima GGUF llama.cpp com offload parcial.")
    inference.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emite JSON reproduzível com chaves ordenadas.")
    _machine_args(inference)
    inference.add_argument("--loops", type=int, choices=VALID_LOOPS, default=2, dest="num_loops")
    inference.add_argument("--ctx", type=int, default=4096)
    inference.add_argument("--kv-mode", choices=VALID_KV_MODES, default="last_loop")
    inference.add_argument("--cache-type", choices=tuple(CACHE_TYPE_BYTES_PER_ELEMENT), default="f16")
    inference.add_argument("--ngl", type=int, default=28, dest="n_gpu_layers")
    inference.add_argument("--parallel-sequences", type=int, default=1)
    inference.add_argument("--embedding-on-gpu", action="store_true")
    inference.add_argument("--lm-head-on-host", action="store_true")
    inference.add_argument("--loop-modules-on-host", action="store_true")
    inference.add_argument("--compute-buffer-mib", type=float, default=512.0)
    inference.add_argument("--gpu-runtime-overhead-mib", type=float, default=384.0)
    inference.add_argument("--host-process-overhead-mib", type=float, default=512.0)
    inference.add_argument("--gguf-container-overhead-mib", type=float, default=64.0)

    training = subparsers.add_parser("training", help="Estima hipóteses de SFT LoRA/offload.")
    training.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emite JSON reproduzível com chaves ordenadas.")
    _machine_args(training)
    training.add_argument("--loops", type=int, choices=VALID_LOOPS, default=2, dest="num_loops")
    training.add_argument("--max-seq-len", type=int, default=1024)
    training.add_argument("--micro-batch-size", type=int, default=1)
    training.add_argument("--checkpoint-group-size", type=int, default=4)
    training.add_argument("--checkpoint-free-layers", type=int, default=0)
    training.add_argument("--lora-r", type=int, default=16)
    training.add_argument("--lora-target-preset", choices=tuple(LORA_TARGET_PRESETS), default="attn_gdp_mlp")
    training.add_argument("--base-precision", choices=tuple(TRAINING_BASE_PRECISIONS), default="bf16")
    training.add_argument("--base-offload-ratio", type=float, default=0.0)
    training.add_argument("--optimizer-offload-ratio", type=float, default=0.0)
    training.add_argument("--fragmentation-ratio", type=float, default=0.15)
    training.add_argument("--cuda-runtime-overhead-mib", type=float, default=768.0)
    training.add_argument("--host-process-overhead-mib", type=float, default=1024.0)

    preset = subparsers.add_parser("preset", help="Executa um preset reproduzível por máquina/fase.")
    preset.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emite JSON reproduzível com chaves ordenadas.")
    preset.add_argument("name", choices=tuple(PRESETS))

    list_presets = subparsers.add_parser("list-presets", help="Lista presets disponíveis.")
    list_presets.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emite JSON reproduzível com chaves ordenadas.")
    return parser


def _inference_inputs(args: argparse.Namespace) -> InferenceInputs:
    return InferenceInputs(
        machine=args.machine,
        num_loops=args.num_loops,
        ctx=args.ctx,
        kv_mode=args.kv_mode,
        cache_type=args.cache_type,
        n_gpu_layers=args.n_gpu_layers,
        parallel_sequences=args.parallel_sequences,
        embedding_on_gpu=args.embedding_on_gpu,
        lm_head_on_gpu=False if args.lm_head_on_host else None,
        loop_modules_on_gpu=False if args.loop_modules_on_host else None,
        compute_buffer_mib=args.compute_buffer_mib,
        gpu_runtime_overhead_mib=args.gpu_runtime_overhead_mib,
        host_process_overhead_mib=args.host_process_overhead_mib,
        gguf_container_overhead_mib=args.gguf_container_overhead_mib,
        gpu_os_slack_gib=args.gpu_os_slack_gib,
        ram_os_slack_gib=args.ram_os_slack_gib,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
    )


def _training_inputs(args: argparse.Namespace) -> TrainingInputs:
    return TrainingInputs(
        machine=args.machine,
        num_loops=args.num_loops,
        max_seq_len=args.max_seq_len,
        micro_batch_size=args.micro_batch_size,
        checkpoint_group_size=args.checkpoint_group_size,
        checkpoint_free_layers=args.checkpoint_free_layers,
        lora_r=args.lora_r,
        lora_target_preset=args.lora_target_preset,
        base_precision=args.base_precision,
        base_offload_ratio=args.base_offload_ratio,
        optimizer_offload_ratio=args.optimizer_offload_ratio,
        fragmentation_ratio=args.fragmentation_ratio,
        cuda_runtime_overhead_mib=args.cuda_runtime_overhead_mib,
        host_process_overhead_mib=args.host_process_overhead_mib,
        gpu_os_slack_gib=args.gpu_os_slack_gib,
        ram_os_slack_gib=args.ram_os_slack_gib,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
    )


def _emit_payload(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    elif isinstance(payload, dict) and "components" in payload:
        print(format_report(payload))
    elif isinstance(payload, list):
        print("\n".join(str(item) for item in payload))
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inference":
        result = estimate_inference(_inference_inputs(args))
    elif args.command == "training":
        result = estimate_training(_training_inputs(args))
    elif args.command == "preset":
        result = run_preset(args.name)
    elif args.command == "list-presets":
        result = preset_names()
    else:
        raise AssertionError(f"comando inesperado: {args.command}")
    _emit_payload(result, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
