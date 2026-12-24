"""CLI para piloto SFT pareado (baseline vs sem nothink) sobre rollouts TACO.

Uso:
  python -m scripts.dory2_mix \
    --rollouts results/taco_rollouts.jsonl \
    --out-dir results/dory2_mix_pilot \
    --holdout data/holdout_eval.jsonl \
    --val-ratio 0.1 --split-seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from lib.dory2_data import BuildConfig
from lib.dory2_mix import build_paired_sft_mix


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_mix",
        description="Monta misturas SFT pareadas (baseline vs sem nothink) sobre os mesmos rollouts TACO.",
    )
    p.add_argument("--rollouts", type=Path, nargs="+", required=True, help="JSONL(s) brutos de rollouts TACO.")
    p.add_argument("--out-dir", type=Path, required=True, help="Diretório de saída (baseline/, no_nothink/, paired_report.json).")
    p.add_argument("--holdout", type=Path, nargs="*", default=(), help="JSONL/TXT de holdout para anti-vazamento.")
    p.add_argument("--tasks", type=Path, nargs="*", default=(), help="JSONL de tarefas (opcional, se prompt faltar no rollout).")
    p.add_argument("--train-sources", type=str, nargs="*", default=("taco",), help="Benchmarks permitidos (padrão: taco).")
    p.add_argument("--exclude-benchmarks", type=str, nargs="*", default=(), help="Benchmarks bloqueados.")
    p.add_argument("--selection-policy", choices=("min_tokens", "min_compute"), default="min_tokens")
    p.add_argument("--min-loops", type=int, default=1)
    p.add_argument("--max-loops", type=int, default=None)
    p.add_argument("--max-completion-tokens", type=int, default=None)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--ngram-size", type=int, default=13)
    p.add_argument("--overlap-threshold", type=float, default=0.3)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BuildConfig(
        train_sources=tuple(args.train_sources),
        exclude_benchmarks=tuple(args.exclude_benchmarks),
        selection_policy=args.selection_policy,
        min_loops=args.min_loops,
        max_loops=args.max_loops,
        max_completion_tokens=args.max_completion_tokens,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        ngram_size=args.ngram_size,
        overlap_threshold=args.overlap_threshold,
    )
    report = build_paired_sft_mix(
        args.rollouts,
        args.out_dir,
        config=cfg,
        holdout_paths=args.holdout,
        tasks_paths=args.tasks,
    )
    print(json.dumps(report["paired"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
