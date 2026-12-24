"""CLI para coleta de rollouts do Dory2.0 sobre TACO local.

Uso:
  python -m scripts.dory2_rollout \
    --taco-path data/f1a/problems_v3.jsonl \
    --output results/dory2_rollout_shard0.jsonl \
    --sft-output results/dory2_sft_shard0.jsonl \
    --base-url http://127.0.0.1:8080/v1 \
    --model dory --loops 2 --kv-mode last_loop \
    --arm dory2_L2_last --seed 42 --max-tokens 4096 \
    --shard-index 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from lib.dory2_data import load_holdout_index
from lib.dory2_rollout import (
    DEFAULT_BASE_URL,
    DEFAULT_BENCHMARK,
    DEFAULT_KV_MODE,
    DEFAULT_LOOPS,
    DEFAULT_MAX_MEMORY_MB,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_TESTS,
    DEFAULT_MODEL,
    DEFAULT_OVERLAP_THRESHOLD,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    DEFAULT_TOP_P,
    VALID_KV_MODES,
    VALID_LOOPS,
    export_sft_jsonl,
    load_exclude_ids,
    load_leakage_texts,
    load_local_taco,
    run_rollouts,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_rollout",
        description="Coleta rollouts verificados do Dory2.0 sobre TACO local com sharding, resume e anti-vazamento.",
    )
    p.add_argument("--taco-path", type=Path, help="Caminho para JSONL/JSON local do TACO (ex.: f1a/problems_v3.jsonl).")
    p.add_argument("--output", type=Path, required=True, help="JSONL de saída (Resultado padrão + prompt/content/reasoning).")
    p.add_argument("--sft-output", type=Path, default=None, help="JSONL opcional de Treino SFT ({task_id,prompt,completion}).")
    p.add_argument(
        "--export-sft-only",
        action="store_true",
        help="Não gera novos rollouts; apenas exporta --sft-output a partir de --output já existente.",
    )

    p.add_argument("--per-request-loops", action="store_true", help="Envia num_loops ao vLLM Dory2")
    p.add_argument("--loops", type=int, choices=VALID_LOOPS, default=DEFAULT_LOOPS, help="Número de loops recorrentes (1-4).")
    p.add_argument(
        "--kv-mode",
        type=str,
        choices=VALID_KV_MODES,
        default=DEFAULT_KV_MODE,
        help="Modo de KV cache recorrente do servidor (per_loop ou last_loop).",
    )
    p.add_argument("--arm", type=str, default="", help="Nome do braço experimental (padrão: dory2_L<loops>_<kv-mode>).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente base de amostragem.")
    p.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL, help="Endpoint OpenAI-compatível do servidor Dory2.0.")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Identificador do modelo no servidor (ex.: dory).")
    p.add_argument("--base-model-id", type=str, default=None, help="ID real do checkpoint base servido; gravado como proveniência.")
    p.add_argument("--base-model-revision", type=str, default=None, help="Revisão/commit real do checkpoint base servido.")
    p.add_argument("--policy-version", type=str, default=None, help="Versão externa da política/serviço gerador definida pelo operador.")
    p.add_argument("--adapter-id", type=str, default=None, help="ID do adapter da política geradora (use 'base' para política sem adapter).")
    p.add_argument("--adapter-revision", type=str, default=None, help="Revisão/versão do adapter da política geradora.")
    p.add_argument("--adapter-sha256", type=str, default=None, help="SHA-256 do arquivo de adapter inicial, quando houver.")
    p.add_argument("--quantization", type=str, default=None, help="Quantização real da política geradora (ex.: none); não é presumida.")
    p.add_argument("--tokenizer-id", type=str, default=None, help="ID real do tokenizer usado pela política geradora.")
    p.add_argument("--tokenizer-revision", type=str, default=None, help="Revisão real do tokenizer usado pela política geradora.")
    p.add_argument("--prompt-template-version", type=str, default=None, help="Versão do template/chat formatador de prompt, quando controlada externamente.")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Limite máximo de tokens gerados por rollout.")

    p.add_argument("--shard-index", type=int, default=0, help="Índice deste shard (0 <= shard-index < num-shards).")
    p.add_argument("--num-shards", type=int, default=1, help="Número total de shards/máquinas na coleta distribuída.")

    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Temperatura (README Dory2.0: 1.0).")
    p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P, help="Top-p (README Dory2.0: 0.95).")
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Habilita/desabilita raciocínio (<think>) no cliente Dory2.0.",
    )
    p.add_argument("--samples-per-task", type=int, default=1, help="Número de rollouts por tarefa (seeds seed..seed+k-1).")
    p.add_argument("--limit", type=int, default=None, help="Limita às N primeiras tarefas em cada shard.")
    p.add_argument("--benchmark", type=str, default=DEFAULT_BENCHMARK, help="Campo benchmark gravado no Resultado JSONL.")

    p.add_argument("--min-tests", type=int, default=DEFAULT_MIN_TESTS, help="Mínimo de pares I/O válidos por problema.")
    p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout (s) por execução no sandbox.")
    p.add_argument("--max-memory-mb", type=int, default=DEFAULT_MAX_MEMORY_MB, help="Limite de memória (MB) no sandbox.")

    p.add_argument(
        "--leakage-ref",
        type=Path,
        action="append",
        default=[],
        help="JSONL/JSON local de benchmark para filtro anti-vazamento 13-gram (pode repetir).",
    )
    p.add_argument(
        "--check-builtin-benchmarks",
        action="store_true",
        help="Inclui custom_bench e SciCode em cache local (lib.f1a) na dedup 13-gram.",
    )
    p.add_argument(
        "--check-hub-benchmarks",
        action="store_true",
        help="Inclui LCB v6, HumanEval+, MBPP+, custom_bench e SciCode via lib.f1a._bench_texts().",
    )
    p.add_argument(
        "--overlap-threshold",
        type=float,
        default=DEFAULT_OVERLAP_THRESHOLD,
        help="Limiar de sobreposição 13-gram para descarte por vazamento (padrão lib.f1a: 0.3).",
    )
    p.add_argument("--exclude-ids", type=Path, default=None, help="Arquivo texto/JSONL com task_ids a excluir.")
    p.add_argument(
        "--sft-holdout",
        type=Path,
        action="append",
        default=[],
        help="JSONL/TXT de holdout aplicado também à exportação --sft-output (pode repetir).",
    )
    p.add_argument(
        "--sft-ngram-size",
        type=int,
        default=13,
        help="Tamanho de n-grama de prompt para holdout da exportação SFT (0 desativa).",
    )
    p.add_argument("--keep-multi-answer", action="store_true", help="Não descarta problemas com múltiplas saídas válidas.")
    p.add_argument("--keep-functional", action="store_true", help="Não descarta problemas com fn_name (modo funcional).")
    p.add_argument("--no-resume", action="store_true", help="Sobrescreve --output em vez de retomar de onde parou.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    leakage_texts = load_leakage_texts(
        args.leakage_ref,
        include_builtin_local=args.check_builtin_benchmarks,
        include_hub_benchmarks=args.check_hub_benchmarks,
    )
    exclude_ids = load_exclude_ids(args.exclude_ids)
    sft_holdout = None
    if args.sft_holdout or exclude_ids:
        sft_holdout = load_holdout_index(
            args.sft_holdout,
            ngram_size=args.sft_ngram_size,
            extra_task_ids=exclude_ids,
        )

    if args.export_sft_only:
        if args.sft_output is None:
            parser.error("--export-sft-only exige --sft-output.")
        count = export_sft_jsonl(
            args.output,
            args.sft_output,
            holdout=sft_holdout,
            leakage_texts=leakage_texts or None,
            overlap_threshold=args.overlap_threshold,
            exclude_ids=exclude_ids or None,
        )
        print(json.dumps({"sft_exported": count, "sft_output": str(args.sft_output)}, ensure_ascii=False))
        return 0

    if args.taco_path is None:
        parser.error("--taco-path é obrigatório (exceto com --export-sft-only).")

    tasks = load_local_taco(args.taco_path)

    stats = run_rollouts(
        tasks,
        output_path=args.output,
        base_url=args.base_url,
        model=args.model,
        base_model_id=args.base_model_id,
        base_model_revision=args.base_model_revision,
        policy_version=args.policy_version,
        adapter_id=args.adapter_id,
        adapter_revision=args.adapter_revision,
        adapter_sha256=args.adapter_sha256,
        quantization=args.quantization,
        tokenizer_id=args.tokenizer_id,
        tokenizer_revision=args.tokenizer_revision,
        prompt_template_version=args.prompt_template_version,
        loops=args.loops,
        per_request_loops=args.per_request_loops,
        kv_mode=args.kv_mode,
        arm=args.arm,
        seed=args.seed,
        max_tokens=args.max_tokens,
        thinking=args.thinking,
        temperature=args.temperature,
        top_p=args.top_p,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        samples_per_task=args.samples_per_task,
        limit=args.limit,
        benchmark=args.benchmark,
        min_tests=args.min_tests,
        drop_functional=not args.keep_functional,
        drop_multi_answer=not args.keep_multi_answer,
        leakage_texts=leakage_texts or None,
        overlap_threshold=args.overlap_threshold,
        exclude_ids=exclude_ids or None,
        timeout_s=args.timeout_s,
        max_memory_mb=args.max_memory_mb,
        resume=not args.no_resume,
        sft_output_path=args.sft_output,
        sft_holdout=sft_holdout,
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
