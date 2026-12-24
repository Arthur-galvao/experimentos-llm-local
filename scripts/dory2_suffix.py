#!/usr/bin/env python3
"""CLI da frente suffix-only Dory2 (`python -m scripts.dory2_suffix`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_suffix import (
    HARDWARE_PROFILES,
    Dory2SuffixConfig,
    SuffixValidationError,
    build_dry_run_plan,
    run_real_suffix_pipeline,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_suffix",
        description="SFT LoRA apenas no sufixo Dory2 layers[38:52], com prefixo congelado/cacheado.",
    )
    p.add_argument("--mode", choices=("phase_a", "phase_b", "all"), default="all")
    p.add_argument("--execute", action="store_true", help="Executa de verdade; sem esta flag é sempre dry-run seguro.")
    p.add_argument("--data", dest="data_path", default="", help="JSONL SFT {task_id,prompt,completion}.")
    p.add_argument("--output-dir", default="outputs/dory2_suffix")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--model-path", default=None, help="Checkout local do checkpoint BF16 na LAN (sem download).")
    p.add_argument("--model-id", default="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
    p.add_argument("--revision", default="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be")
    p.add_argument("--allow-download", action="store_true", help="Permite snapshot_download explícito (nunca usado em testes).")
    p.add_argument("--split", choices=("train", "val", "all"), default="train")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--system-prompt", default="")
    p.add_argument("--normalize-missing-think", action="store_true")
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--target-modules", nargs="+", default=None)
    p.add_argument("--checkpoint-group-size", type=int, default=1)
    p.add_argument("--ce-chunk-size", type=int, default=256)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--backend-gdp", choices=("fla", "torch"), default="fla", help="Kernel GDP explícito; torch é apenas referência lenta/FP32.")
    p.add_argument("--prefix-streaming", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--hardware-profile", choices=tuple(HARDWARE_PROFILES), default="rtx5060ti-24gb")
    p.add_argument("--vram-gb", type=float, default=None, help="Override manual; padrão vem do hardware-profile.")
    p.add_argument("--ram-gb", type=float, default=None, help="Override manual; padrão vem do hardware-profile.")
    p.add_argument("--resume-adapter", default=None, help="checkpoint_latest.pt com adapter+otimizador+cursor para retomada exata.")
    p.add_argument("--save-every-steps", type=int, default=100, help="Intervalo de checkpoints retomáveis; 0 só grava o final.")
    p.add_argument("--no-strict-preflight", action="store_true")
    p.add_argument("-o", "--output", type=Path, default=None, help="Escreve resumo JSON em arquivo.")
    return p


def config_from_args(args: argparse.Namespace) -> Dory2SuffixConfig:
    kwargs = {}
    if args.target_modules:
        kwargs["target_modules"] = tuple(args.target_modules)
    profile = HARDWARE_PROFILES[args.hardware_profile]
    return Dory2SuffixConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir or str(Path(args.output_dir) / "prefix_cache"),
        model_path=args.model_path,
        model_id=args.model_id,
        revision=args.revision,
        split=args.split,
        val_ratio=args.val_ratio,
        seed=args.seed,
        system_prompt=args.system_prompt,
        normalize_missing_think=args.normalize_missing_think,
        num_loops=args.num_loops,
        max_seq_len=args.max_seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        checkpoint_group_size=args.checkpoint_group_size,
        ce_chunk_size=args.ce_chunk_size,
        dtype=args.dtype,
        backend_gdp=args.backend_gdp,
        prefix_streaming=args.prefix_streaming,
        device=args.device,
        hardware_profile=args.hardware_profile,
        vram_gb=args.vram_gb if args.vram_gb is not None else float(profile["vram_gb"]),
        ram_gb=args.ram_gb if args.ram_gb is not None else float(profile["ram_gb"]),
        resume_adapter=args.resume_adapter,
        save_every_steps=args.save_every_steps,
        strict_preflight=not args.no_strict_preflight,
        dry_run=not args.execute,
        allow_download=args.allow_download,
        **kwargs,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
        if not args.execute:
            result = build_dry_run_plan(cfg, mode=args.mode)
        else:
            result = run_real_suffix_pipeline(cfg, mode=args.mode)
            result["requested_mode"] = args.mode
    except (SuffixValidationError, RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"[dory2_suffix] ERRO: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
