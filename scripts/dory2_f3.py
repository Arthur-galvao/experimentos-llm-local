"""CLI F3 básico (Dory2.0): compacta `<think>` para DSL, gera controle pareado e auditoria.

Exemplos:
    python -m scripts.dory2_f3 --demo --out-dir /tmp/dory2_f3_demo
    python -m scripts.dory2_f3 --input data/dory2_sft/train.jsonl --out-dir data/dory2_f3
    python -m scripts.dory2_f3 --input data/dory2_sft/train.jsonl --tokenizer dory2-official --out-dir data/dory2_f3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from lib.dory2_f3 import DEMO_RECORDS, F3BuildConfig, build_f3_corpus


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_f3",
        description=(
            "Constrói corpus F3 estrutural/DSL + controle sem compactação nos mesmos task_ids "
            "e audita custo de tokens e candidatos a novos tokens."
        ),
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Arquivo train.jsonl SFT ({task_id, prompt, completion}).")
    src.add_argument("--demo", action="store_true", help="Executa demo sintética em CPU sem arquivos externos.")
    p.add_argument("--out-dir", type=Path, required=True, help="Diretório de saída.")
    p.add_argument(
        "--tokenizer",
        default="proxy",
        help="Tokenizer: `proxy` (CPU offline), `dory2-official` (tokenizer.json fixado) ou caminho local.",
    )
    p.add_argument("--target-ratio", type=float, default=0.55, help="Fração alvo de caracteres do `<think>` (0.55).")
    p.add_argument("--drop-empty-cot", action="store_true", help="Descarta exemplos `<think></think>` em ambos splits.")
    p.add_argument("--min-candidate-freq", type=int, default=2, help="Frequência mínima para candidatos a novos tokens.")
    p.add_argument("--top-k-candidates", type=int, default=15, help="Quantidade máxima de candidatos reportados.")
    p.add_argument("--quiet", action="store_true", help="Suprime resumo JSON no stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        in_path = out_dir / "demo_input.jsonl"
        with in_path.open("w", encoding="utf-8") as fh:
            for row in DEMO_RECORDS:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        in_path = args.input

    cfg = F3BuildConfig(
        target_ratio=args.target_ratio,
        drop_empty_cot=args.drop_empty_cot,
        min_candidate_freq=args.min_candidate_freq,
        top_k_candidates=args.top_k_candidates,
        synthetic=args.demo,
        pilot_only=True,
    )
    audit = build_f3_corpus(
        in_path=in_path,
        out_dir=out_dir,
        config=cfg,
        tokenizer_spec=args.tokenizer,
    )
    if not args.quiet:
        summary = {
            "synthetic": args.demo,
            "pilot_only": True,
            "tokenizer_mode": audit["tokenizer"]["mode"],
            "paired_examples": audit["counts"]["paired_examples"],
            "paired_control_verified": audit["paired_control_verified"],
            "dsl_structured": audit["counts"]["dsl_structured"],
            "think_tokens_control_total": audit["think_tokens"]["control"]["total"],
            "think_tokens_f3_total": audit["think_tokens"]["f3"]["total"],
            "savings_pct": audit["think_tokens"]["savings_pct"],
            "top_new_token_candidates": audit["new_token_candidates"][:5],
            "audit": str(out_dir / "audit.json"),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
