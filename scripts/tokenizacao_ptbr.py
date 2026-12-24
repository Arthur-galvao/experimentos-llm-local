"""CLI offline para o protótipo bilíngue PT-BR/EN de tokenização.

Exemplos:
  python -m scripts.tokenizacao_ptbr \
    --ptbr-corpus corpus_pt.txt --en-corpus corpus_en.txt \
    --budgets 32,64 --output /tmp/tokenizacao_ptbr.json

  python -m scripts.tokenizacao_ptbr \
    --instruction-tasks tasks.jsonl --instruction-responses responses.jsonl \
    --instruction-output /tmp/instrucoes_score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.tokenizacao_ptbr import (
    DEFAULT_BUDGETS,
    HFTokenizerAdapter,
    evaluate_instruction_response_file,
    load_jsonl,
    load_utf8_documents,
    run_bilingual_extension_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.tokenizacao_ptbr",
        description="Protótipo offline PT-BR/EN de extensão append-only de tokenização; não baixa nem executa modelos.",
    )
    parser.add_argument("--ptbr-corpus", action="append", default=[], help="Arquivo UTF-8 PT-BR; repita para múltiplos arquivos.")
    parser.add_argument("--en-corpus", action="append", default=[], help="Arquivo UTF-8 EN; repita para múltiplos arquivos.")
    parser.add_argument(
        "--split-mode",
        choices=("lines", "documents"),
        default="lines",
        help="Divide cada arquivo em linhas não vazias ou trata o arquivo inteiro como documento.",
    )
    parser.add_argument("--tokenizer-json", default=None, help="tokenizer.json local opcional; nunca faz download.")
    parser.add_argument("--model-config-json", default=None, help="config.json local opcional para verificar vocab_size/tie_word_embeddings sem carregar pesos.")
    parser.add_argument(
        "--no-stdlib-tokenizer-fallback",
        action="store_true",
        help="Falha se o pacote opcional 'tokenizers' estiver ausente em vez de usar fallback BPE simples.",
    )
    parser.add_argument("--budgets", default=",".join(str(x) for x in DEFAULT_BUDGETS), help="Budgets de extensão separados por vírgula.")
    parser.add_argument("--reference-vocab-size", type=int, default=1024, help="Tamanho do byte-BPE de referência quando não há tokenizer externo.")
    parser.add_argument("--special-token", action="append", default=[], help="Token especial literal do tokenizer de referência; repita se necessário.")
    parser.add_argument("--candidate-min-frequency", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=192)
    parser.add_argument("--marginal-pool-size", type=int, default=48)
    parser.add_argument("--max-token-bytes", type=int, default=32)
    parser.add_argument("--max-discovery-chars", type=int, default=250_000, help="Teto determinístico de caracteres do discovery PT-BR usado em candidatos/referência; 0 desativa.")
    parser.add_argument("--max-selection-chars", type=int, default=25_000, help="Teto determinístico de caracteres de validation usado na seleção greedy; 0 desativa.")
    parser.add_argument("--en-regression-tolerance", type=int, default=0, help="Tolerância em tokens para regressão EN; default conservador 0.")
    parser.add_argument("--min-candidate-gain", type=int, default=1, help="Ganho marginal mínimo em tokens PT-BR na validation para aceitar um token.")
    parser.add_argument("--min-ptbr-improvement", type=float, default=0.01, help="Ganho relativo mínimo PT-BR para recomendar extensão; default 0.01 (1%%).")
    parser.add_argument("--output", default=None, help="JSON de saída do experimento de tokenização (stdout se omitido).")

    parser.add_argument("--instruction-tasks", default=None, help="JSONL de tarefas pareadas de compreensão de instruções.")
    parser.add_argument("--instruction-responses", default=None, help="JSONL de respostas control/variant já gravadas; nenhum modelo é executado.")
    parser.add_argument("--instruction-output", default=None, help="JSON de saída do scoring de instruções.")
    return parser


def _parse_budgets(raw: str) -> list[int]:
    try:
        values = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    except ValueError as exc:
        raise ValueError(f"--budgets inválido: {raw!r}") from exc
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"--budgets inválido: {raw!r}")
    return values


def _write_json(payload: dict, output: str | None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ran = False
    if args.instruction_tasks or args.instruction_responses:
        if not args.instruction_tasks or not args.instruction_responses:
            parser.error("--instruction-tasks e --instruction-responses devem ser informados juntos.")
        try:
            report = evaluate_instruction_response_file(load_jsonl(args.instruction_tasks), load_jsonl(args.instruction_responses))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"Erro no piloto de instruções: {exc}\n")
            return 1
        _write_json(report, args.instruction_output)
        ran = True

    if args.ptbr_corpus or args.en_corpus:
        if not args.ptbr_corpus or not args.en_corpus:
            parser.error("Informe ao menos um --ptbr-corpus e um --en-corpus para o experimento bilíngue.")
        try:
            budgets = _parse_budgets(args.budgets)
            ptbr_docs = load_utf8_documents(args.ptbr_corpus, split_mode=args.split_mode)
            en_docs = load_utf8_documents(args.en_corpus, split_mode=args.split_mode)
            base = None
            if args.tokenizer_json:
                base = HFTokenizerAdapter.from_file(
                    args.tokenizer_json,
                    allow_stdlib_fallback=not args.no_stdlib_tokenizer_fallback,
                )
            model_config = None
            if args.model_config_json:
                model_config = json.loads(Path(args.model_config_json).read_text(encoding="utf-8"))
                if not isinstance(model_config, dict):
                    raise ValueError("--model-config-json deve conter um objeto JSON.")
            max_selection_chars = args.max_selection_chars if args.max_selection_chars > 0 else None
            report = run_bilingual_extension_experiment(
                ptbr_docs,
                en_docs,
                base_tokenizer=base,
                budgets=budgets,
                reference_vocab_size=args.reference_vocab_size,
                reference_special_tokens=args.special_token,
                candidate_min_frequency=args.candidate_min_frequency,
                max_candidates=args.max_candidates,
                marginal_pool_size=args.marginal_pool_size,
                max_token_bytes=args.max_token_bytes,
                max_discovery_chars=args.max_discovery_chars if args.max_discovery_chars > 0 else None,
                max_selection_chars=max_selection_chars,
                en_regression_tolerance=args.en_regression_tolerance,
                min_candidate_gain=args.min_candidate_gain,
                min_ptbr_improvement_ratio=args.min_ptbr_improvement,
                model_config=model_config,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"Erro no experimento de tokenização: {exc}\n")
            return 1
        _write_json(report, args.output)
        ran = True

    if not ran:
        parser.error("Informe corpora PT-BR/EN ou arquivos do piloto de instruções.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
