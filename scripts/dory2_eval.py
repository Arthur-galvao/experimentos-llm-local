"""CLI de avaliação do Dory2.0 (`python -m scripts.dory2_eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from lib.dory2_eval import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SUPPORTED_BENCHMARKS,
    VALID_KV_MODES,
    EvalConfig,
    InfraError,
    run_eval,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_eval",
        description=(
            "Executa avaliações HumanEval+, MBPP+ e custom_v4 contra um servidor "
            "OpenAI-compatível do Dory2.0, com sandbox, sharding determinístico e retomada íntegra."
        ),
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        help=f"Benchmark alvo ({', '.join(SUPPORTED_BENCHMARKS)}).",
    )
    parser.add_argument("--arm", default="default", help="Nome do braço experimental (padrão: default).")
    parser.add_argument("--seed", type=int, default=42, help="Semente de geração (padrão: 42).")
    parser.add_argument("--per-request-loops", action="store_true", help="Envia num_loops ao vLLM Dory2")
    parser.add_argument("--loops", type=int, default=2, help="Número de loops recorrentes do Dory2.0 (1..4, padrão: 2).")
    parser.add_argument(
        "--kv-mode",
        choices=VALID_KV_MODES,
        default="per_loop",
        help="Modo de KV cache recorrente (padrão: per_loop).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"URL base OpenAI-compatível incluindo /v1 (padrão: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Identificador do modelo (padrão: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Máximo de tokens gerados por tarefa (padrão: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument("--output", required=True, help="Caminho do arquivo JSONL de saída.")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Desativa o modo thinking/raciocínio (thinking=False).",
    )
    parser.add_argument("--shard-index", type=int, default=0, help="Índice do shard (0 <= index < num-shards).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total de shards determinísticos (padrão: 1).")
    parser.add_argument("--limit", type=int, default=None, help="Limita tarefas executadas após o sharding.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperatura de amostragem (padrão oficial Dory2.0: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Top-p de amostragem (padrão oficial Dory2.0: {DEFAULT_TOP_P}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Tentativas extras em falhas transitórias de rede/cliente (padrão: 2).",
    )
    parser.add_argument(
        "--retry-backoff",
        type=float,
        default=1.0,
        help="Espera base em segundos entre retentativas (padrão: 1.0).",
    )
    parser.add_argument(
        "--tasks-file",
        default=None,
        help="Arquivo JSONL opcional de tarefas ({task_id, prompt, ...}) no lugar do loader padrão.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = EvalConfig(
            benchmark=args.benchmark,
            arm=args.arm,
            seed=args.seed,
            loops=args.loops,
            per_request_loops=args.per_request_loops,
            kv_mode=args.kv_mode,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            thinking=not args.no_thinking,
            temperature=args.temperature,
            top_p=args.top_p,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            limit=args.limit,
            max_retries=args.max_retries,
            retry_backoff_s=args.retry_backoff,
        )
        summary = run_eval(config, args.output, tasks_file=args.tasks_file)
    except InfraError as exc:
        print(f"[dory2_eval] ERRO DE INFRAESTRUTURA: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[dory2_eval] ERRO DE CONFIGURAÇÃO: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
