"""CLI de avaliação do Dory2.0 (`python -m scripts.dory2_eval`)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Sequence

from lib.dory2_serve import VALID_CACHE_TYPES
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
    parser.add_argument(
        "--host",
        default=None,
        help="Alias anonimizado do host (ex.: PC-01); omitido quando indisponível, nunca hostname real.",
    )
    parser.add_argument("--gguf-sha256", default=None, help="SHA-256 do GGUF usado no servidor.")
    parser.add_argument("--ctx-size", type=int, default=None, help="Contexto configurado no servidor.")
    parser.add_argument("--gpu-layers", type=int, default=None, help="Offload `-ngl` configurado no servidor.")
    parser.add_argument("--cache-type-k", choices=VALID_CACHE_TYPES, default=None, help="Tipo de cache K configurado no servidor.")
    parser.add_argument("--cache-type-v", choices=VALID_CACHE_TYPES, default=None, help="Tipo de cache V configurado no servidor.")
    parser.add_argument("--git-sha", default=None, help="SHA git do manifesto/execução para auditoria.")
    parser.add_argument(
        "--loops-source",
        choices=("manual_cli", "matrix_server"),
        default="manual_cli",
        help="Origem da configuração de loops (manual na CLI vs servidor iniciado pela matrix).",
    )
    parser.add_argument(
        "--kv-mode-source",
        choices=("manual_cli", "matrix_server"),
        default="manual_cli",
        help="Origem da configuração de KV (manual na CLI vs servidor iniciado pela matrix).",
    )
    return parser


def _is_hex(value: str, *, length: int | None = None) -> bool:
    if length is not None and len(value) != length:
        return False
    return bool(value) and all(ch in "0123456789abcdef" for ch in value.lower())


def _extra_meta_from_args(args: argparse.Namespace) -> dict[str, object]:
    """Monta apenas os metadados explícitos permitidos pela CLI restrita."""
    meta: dict[str, object] = {
        "loops_source": args.loops_source,
        "kv_mode_source": args.kv_mode_source,
    }
    if args.host is not None:
        host = args.host.strip()
        if not host or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", host):
            raise ValueError("--host deve ser um alias anonimizado simples (ex.: PC-01), não hostname/IP")
        meta["host"] = host
    if args.gguf_sha256 is not None:
        if not _is_hex(args.gguf_sha256, length=64):
            raise ValueError("--gguf-sha256 deve ter 64 caracteres hexadecimais")
        meta["gguf_sha256"] = args.gguf_sha256.lower()
    if args.ctx_size is not None:
        if args.ctx_size <= 0:
            raise ValueError("--ctx-size deve ser positivo")
        meta["ctx_size"] = args.ctx_size
    if args.gpu_layers is not None:
        if args.gpu_layers < 0:
            raise ValueError("--gpu-layers deve ser >= 0")
        meta["gpu_layers"] = args.gpu_layers
    if args.cache_type_k is not None:
        meta["cache_type_k"] = args.cache_type_k
    if args.cache_type_v is not None:
        meta["cache_type_v"] = args.cache_type_v
    if args.git_sha is not None:
        if not (7 <= len(args.git_sha) <= 40) or not _is_hex(args.git_sha):
            raise ValueError("--git-sha deve ser hexadecimal com 7..40 caracteres")
        meta["git_sha"] = args.git_sha.lower()
    return meta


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
        summary = run_eval(config, args.output, tasks_file=args.tasks_file, extra_meta=_extra_meta_from_args(args))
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
