"""CLI offline CPU para piloto F5 de poda vocabular do Dory 2.0.

Exemplos:
  python -m scripts.dory2_vocab --demo-fixture --output /tmp/dory2_vocab_demo.json
  python -m scripts.dory2_vocab --sft-jsonl sft.jsonl --tokenizer-json tokenizer.json --targets 32768,49152 --output plan.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_vocab import (
    DEFAULT_TARGETS,
    DORY2_VOCAB_SIZE,
    build_dory2_tokenizer_fixture,
    count_tokens_from_rows,
    export_pruned_tokenizer_artifacts,
    load_sft_jsonl,
    plan_vocab_pruning,
    split_train_val,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_vocab",
        description="Piloto offline CPU de poda vocabular (F5) para Dory 2.0, sem sobrescrever pesos.",
    )
    p.add_argument("--sft-jsonl", type=str, help="Corpus SFT JSONL ({task_id, prompt, completion} ou token_ids).")
    p.add_argument("--val-jsonl", type=str, default=None, help="Opcional: JSONL separado de validação.")
    p.add_argument("--val-ratio", type=float, default=0.2, help="Fração de validação quando --val-jsonl não é dado.")
    p.add_argument("--tokenizer-json", type=str, default=None, help="Caminho para tokenizer.json do Dory 2.0.")
    p.add_argument(
        "--targets",
        type=str,
        default=",".join(str(k) for k in DEFAULT_TARGETS),
        help="Tamanhos alvo de vocabulário separados por vírgula (padrão: 32768,49152).",
    )
    p.add_argument("--vocab-size", type=int, default=DORY2_VOCAB_SIZE, help="Tamanho do vocabulário no modo token_ids.")
    p.add_argument("--output", type=str, default=None, help="Arquivo JSON de saída (stdout se omitido).")
    p.add_argument(
        "--pruned-tokenizer-dir",
        type=str,
        default=None,
        help="Opcional: exporta tokenizer.json podado + old_to_new.json por alvo K (somente leitura nos originais).",
    )
    p.add_argument("--no-parity", action="store_true", help="Pula o teste de paridade de logits restritos.")
    p.add_argument("--include-keep-ids", action="store_true", help="Inclui lista completa keep_ids no JSON de saída.")
    p.add_argument("--demo-fixture", action="store_true", help="Executa piloto CPU autossuficiente com fixture BPE.")
    return p


def _parse_targets(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"--targets inválido: {raw!r}")
    return vals


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        targets = _parse_targets(args.targets)
    except ValueError as exc:
        sys.stderr.write(f"Erro: {exc}\n")
        return 1

    tok_path: Path | None = Path(args.tokenizer_json) if args.tokenizer_json else None
    tok_obj: dict | None = None

    if args.demo_fixture:
        tok_obj = build_dory2_tokenizer_fixture(extra_merges=80)
        demo_rows = [
            {"task_id": f"demo-{i}", "prompt": f"def solve(x): return x + {i}", "completion": "<think>for i in range(3): print(i)</think>\nreturn x"}
            for i in range(10)
        ]
        train_rows, val_rows = split_train_val(demo_rows, val_ratio=args.val_ratio)
        if args.targets == ",".join(str(k) for k in DEFAULT_TARGETS):
            targets = [290, 320]
    else:
        if not args.sft_jsonl:
            parser.error("Informe --sft-jsonl PATH (ou use --demo-fixture).")
        if tok_path is not None:
            tok_obj = json.loads(tok_path.read_text(encoding="utf-8"))
        all_rows = load_sft_jsonl(args.sft_jsonl)
        if args.val_jsonl:
            train_rows = all_rows
            val_rows = load_sft_jsonl(args.val_jsonl)
        else:
            train_rows, val_rows = split_train_val(all_rows, val_ratio=args.val_ratio)

    try:
        train_counter, enc_backend = count_tokens_from_rows(train_rows, tokenizer_json=tok_path, tok_obj=tok_obj)
        val_counter, _ = count_tokens_from_rows(val_rows, tokenizer_json=tok_path, tok_obj=tok_obj)
        report = plan_vocab_pruning(
            train_counter=train_counter,
            val_counter=val_counter,
            targets=targets,
            tok_obj=tok_obj,
            vocab_size=args.vocab_size,
            run_parity=not args.no_parity,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Erro no piloto F5: {exc}\n")
        return 1

    report["encoding_backend"] = enc_backend
    report["synthetic"] = args.demo_fixture
    report["pilot_only"] = True
    report["train_rows"] = len(train_rows)
    report["val_rows"] = len(val_rows)

    if args.pruned_tokenizer_dir and tok_obj is not None:
        base_dir = Path(args.pruned_tokenizer_dir)
        for plan in report["plans"]:
            k = plan["target_vocab"]
            plan["exported_artifacts"] = export_pruned_tokenizer_artifacts(
                tok_obj, plan["keep_ids"], base_dir / f"k{k}"
            )

    if not args.include_keep_ids:
        for plan in report["plans"]:
            plan.pop("keep_ids", None)

    out_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
