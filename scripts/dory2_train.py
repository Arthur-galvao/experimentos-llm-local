#!/usr/bin/env python3
"""CLI para fine-tuning SFT LoRA do NVIDIA Dory2.0-4B via NeMo AutoModel.

Uso:
    # Dry-run em CPU (valida JSONL, mascara assistant-only, VRAM, template YAML, save/resume):
    python -m scripts.dory2_train --data data/train.jsonl --output-dir outputs/dry --dry-run

    # Treino real em GPU >= 16 GB VRAM (Linux + Python >= 3.11 + CUDA + nemo-automodel):
    python -m scripts.dory2_train --data data/train.jsonl --output-dir outputs/dory2_lora \
        --num-loops 2 --max-seq-len 1024 --lora-r 16 --checkpoint-group-size 2 --vram-gb 16 --resume auto
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from lib.dory2_train import (
    DEFAULT_EXCLUDE_MODULES,
    DORY2_HF_REVISION,
    DORY2_MODEL_ID,
    LORA_TARGET_PRESETS,
    VALID_ATTN_BACKENDS,
    VALID_GDP_BACKENDS,
    VALID_LINEAR_BACKENDS,
    Dory2TrainConfig,
    run_training,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_train",
        description="SFT LoRA para NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 via NeMo AutoModel.",
    )
    p.add_argument("--data", required=True, help="JSONL de treino padrao: {task_id, prompt, completion}.")
    p.add_argument("--val-data", default=None, help="JSONL de validacao opcional (mesmo schema).")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Fracao de validacao se --val-data nao for dado.")
    p.add_argument("--output-dir", default="outputs/dory2_sft_lora", help="Diretorio de checkpoints e metricas.")
    p.add_argument("--model", default=DORY2_MODEL_ID, help="Repo HF ou caminho local do checkpoint Dory2.")
    p.add_argument("--revision", default=DORY2_HF_REVISION, help="Revisao HF fixada (obrigatoria).")
    p.add_argument("--system-prompt", default="", help="Mensagem de sistema opcional.")

    # Loop & sequence
    p.add_argument("--num-loops", type=int, default=2, help="Loops recorrentes no treino (1..4).")
    p.add_argument(
        "--use-loop-schedule",
        action="store_true",
        help="Amostra profundidade mista 1..--num-loops por passo (Elastic Latent Recurrence).",
    )
    p.add_argument("--max-seq-len", type=int, default=2048, help="Comprimento maximo da sequencia.")

    # LoRA
    p.add_argument("--lora-r", type=int, default=16, help="Rank LoRA (PeftConfig.dim).")
    p.add_argument("--lora-alpha", type=int, default=32, help="Alpha LoRA (PeftConfig.alpha).")
    p.add_argument("--lora-dropout", type=float, default=0.0, help="Dropout LoRA.")
    p.add_argument(
        "--lora-preset",
        default="attn_gdp_mlp",
        choices=sorted(LORA_TARGET_PRESETS),
        help="Preset de projecoes lineares do Dory2 para LoRA.",
    )
    p.add_argument(
        "--target-modules",
        default=None,
        help="Lista separada por virgula sobrescrevendo --lora-preset.",
    )
    p.add_argument(
        "--exclude-modules",
        default=None,
        help=(
            "Lista separada por virgula para exclude_modules. Passe valor vazio para desativar; "
            "necessario ao usar --target-modules porque o Automodel rejeita target+exclude juntos."
        ),
    )
    p.add_argument(
        "--no-memory-efficient-lora",
        action="store_true",
        help="Desativa fused ReLU^2 LoRA MLP do NeMo AutoModel.",
    )
    p.add_argument("--use-triton-lora", action="store_true", help="Ativa kernel Triton LoRA (CUDA).")

    # Optimization
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate inicial (Adam betas 0.9/0.95).")
    p.add_argument("--min-lr", type=float, default=0.0, help="Learning rate minimo do decaimento cosseno.")
    p.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay (receita oficial Dory2 usa 0).")
    p.add_argument("--warmup-steps", type=int, default=0, help="Passos de warmup linear.")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="Clipping de norma de gradiente.")
    p.add_argument("--epochs", type=int, default=1, help="Numero de epocas.")
    p.add_argument("--max-steps", type=int, default=None, help="Limite maximo total de passos de otimizador.")
    p.add_argument("--micro-batch-size", type=int, default=1, help="Exemplos por micro-batch (com right-padding).")
    p.add_argument("--grad-accum", type=int, default=8, help="Micro-batches por passo de otimizador.")

    # Memory & backends
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"), help="Precisao dos pesos.")
    p.add_argument(
        "--checkpoint-group-size",
        type=int,
        default=2,
        help="Grouped activation checkpointing nativo do Dory2 (0 desativa).",
    )
    p.add_argument("--checkpoint-free-layers", type=int, default=0, help="Ultimas camadas sem checkpoint.")
    p.add_argument(
        "--quantization",
        default="none",
        help="Quantizacao de treino (apenas 'none' e suportado; '4bit' e rejeitado explicitamente).",
    )
    p.add_argument("--backend-attn", default="sdpa", choices=VALID_ATTN_BACKENDS)
    p.add_argument("--backend-linear", default="torch", choices=VALID_LINEAR_BACKENDS)
    p.add_argument("--backend-gdp", default="fla", choices=VALID_GDP_BACKENDS)
    p.add_argument("--compile-norm", action="store_true", help="Compila a norma com gate do GDP.")

    # Validation, save/resume, misc
    p.add_argument("--val-every", type=int, default=50, help="Frequencia de validacao em passos.")
    p.add_argument("--save-every", type=int, default=50, help="Frequencia de checkpoint em passos.")
    p.add_argument("--resume", default=None, help="'auto' (ultimo step-*) ou caminho de checkpoint.")
    p.add_argument("--vram-gb", type=float, default=8.0, help="VRAM da GPU alvo para diagnostico (default: 8.0).")
    p.add_argument("--seed", type=int, default=1111, help="Seed deterministica.")
    p.add_argument(
        "--export-nemo-yaml",
        default=None,
        help="Caminho opcional para exportar template de referencia YAML do NeMo AutoModel.",
    )
    p.add_argument("--normalize-missing-think", action="store_true", help="Prepend <think></think> se ausente.")
    p.add_argument("--allow-duplicate-task-ids", action="store_true", help="Permite task_id repetido no JSONL.")
    p.add_argument("--dry-run", action="store_true", help="Executa o loop unificado em CPU com modelo sintetico.")
    return p


def config_from_args(args: argparse.Namespace) -> Dory2TrainConfig:
    target_modules = (
        tuple(m.strip() for m in args.target_modules.split(",") if m.strip())
        if args.target_modules
        else None
    )
    exclude_modules = (
        tuple(m.strip() for m in args.exclude_modules.split(",") if m.strip())
        if args.exclude_modules is not None
        else DEFAULT_EXCLUDE_MODULES
    )
    return Dory2TrainConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        val_data_path=args.val_data,
        val_ratio=args.val_ratio,
        model_id=args.model,
        revision=args.revision,
        system_prompt=args.system_prompt,
        num_loops=args.num_loops,
        use_loop_schedule=args.use_loop_schedule,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_preset=args.lora_preset,
        target_modules=target_modules,
        exclude_modules=exclude_modules,
        use_memory_efficient_lora=not args.no_memory_efficient_lora,
        use_triton_lora=args.use_triton_lora,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        epochs=args.epochs,
        max_steps=args.max_steps,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum,
        dtype=args.dtype,
        checkpoint_group_size=args.checkpoint_group_size,
        checkpoint_free_layers=args.checkpoint_free_layers,
        quantization=args.quantization,
        backend_attn=args.backend_attn,
        backend_linear=args.backend_linear,
        backend_gdp=args.backend_gdp,
        compile_norm=args.compile_norm,
        val_every_steps=args.val_every,
        save_every_steps=args.save_every,
        resume=args.resume,
        vram_gb=args.vram_gb,
        seed=args.seed,
        dry_run=args.dry_run,
        normalize_missing_think=args.normalize_missing_think,
        allow_duplicate_task_ids=args.allow_duplicate_task_ids,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        summary = run_training(cfg, export_yaml_path=args.export_nemo_yaml)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[dory2_train] ERRO: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
