"""CLI para preparação de dataset SFT de autodestilação por profundidade (Dory2.0).

Exemplo:
    python -m scripts.dory2_data \\
        --rollouts results/rollouts_k1.jsonl results/rollouts_k2.jsonl results/rollouts_k4.jsonl \\
        --train-sources taco_train math_train \\
        --holdout data/eval_holdout.jsonl \\
        --exclude-nothink \\
        --out-dir data/dory2_sft
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from lib.dory2_data import BuildConfig, build_sft_dataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_data",
        description=(
            "Prepara dataset SFT de autodestilação por profundidade para Dory2.0 "
            "a partir de rollouts JSONL já gerados (sem gerar rollouts)."
        ),
    )
    p.add_argument(
        "--rollouts",
        nargs="+",
        type=Path,
        required=True,
        help="Um ou mais arquivos JSONL de rollouts (padrão de resultado + prompt, content, reasoning).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Diretório de saída para train.jsonl, val.jsonl e manifest.json.",
    )
    p.add_argument(
        "--train-sources",
        nargs="*",
        default=[],
        help="Lista branca de origens de treino permitidas no campo `benchmark`.",
    )
    p.add_argument(
        "--exclude-benchmarks",
        nargs="*",
        default=[],
        help="Benchmarks a excluir explicitamente.",
    )
    p.add_argument(
        "--holdout",
        nargs="*",
        type=Path,
        default=[],
        help="Arquivos JSONL (task_id/prompt) ou TXT (um task_id por linha) para anti-vazamento.",
    )
    p.add_argument(
        "--tasks",
        nargs="*",
        type=Path,
        default=[],
        help="Arquivos JSONL de tarefas ({task_id, prompt}) opcionais para preencher prompt ausente.",
    )
    p.add_argument(
        "--exclude-nothink",
        action="store_true",
        help="Rejeita rollouts sem raciocínio (reasoning vazio ou nulo).",
    )
    p.add_argument(
        "--selection-policy",
        choices=("min_tokens", "min_compute"),
        default="min_tokens",
        help="Critério de seleção econômica entre loops: min_tokens (padrão) ou min_compute (tokens × camadas efetivas).",
    )
    p.add_argument(
        "--min-loops",
        type=int,
        default=1,
        help="Número mínimo de loops aceito (padrão: 1).",
    )
    p.add_argument(
        "--max-loops",
        type=int,
        default=None,
        help="Número máximo de loops aceito (opcional; Dory2.0 suporta até 4).",
    )
    p.add_argument(
        "--max-completion-tokens",
        type=int,
        default=None,
        help="Teto opcional de completion_tokens por candidato.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fração estável destinada a val.jsonl (padrão: 0.1).",
    )
    p.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Semente do hash estável para o split train/val (padrão: 42).",
    )
    p.add_argument(
        "--ngram-size",
        type=int,
        default=13,
        help="Tamanho de n-grama de palavras para anti-vazamento por prompt (0 desativa; padrão: 13).",
    )
    p.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.3,
        help="Fração mínima de n-gramas em comum com holdout para rejeitar (padrão: 0.3).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Não imprime resumo JSON no stdout.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = BuildConfig(
        train_sources=tuple(args.train_sources),
        exclude_benchmarks=tuple(args.exclude_benchmarks),
        exclude_nothink=args.exclude_nothink,
        selection_policy=args.selection_policy,
        min_loops=args.min_loops,
        max_loops=args.max_loops,
        max_completion_tokens=args.max_completion_tokens,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        ngram_size=args.ngram_size,
        overlap_threshold=args.overlap_threshold,
    )
    manifest = build_sft_dataset(
        rollout_paths=args.rollouts,
        out_dir=args.out_dir,
        config=config,
        holdout_paths=args.holdout,
        tasks_paths=args.tasks,
    )
    if not args.quiet:
        summary = {
            "selected_total": manifest["counts"]["selected_total"],
            "train_count": manifest["counts"]["train_count"],
            "val_count": manifest["counts"]["val_count"],
            "rejected_by_reason": manifest["counts"]["rejected_by_reason"],
            "selected_by_loops": manifest["depth_distillation_stats"]["selected_by_loops"],
            "token_savings_pct": manifest["depth_distillation_stats"]["token_savings_pct"],
            "train_sha256": manifest["outputs"]["train"]["sha256"],
            "val_sha256": manifest["outputs"]["val"]["sha256"],
            "manifest": str(args.out_dir / "manifest.json"),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
