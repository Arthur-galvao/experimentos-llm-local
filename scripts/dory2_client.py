"""CLI for Dory2.0 OpenAI-compatible client and throughput/latency benchmark.

Examples:
    python -m scripts.dory2_client models --base-url http://127.0.0.1:8080/v1
    python -m scripts.dory2_client generate --prompt "What is 17 * 23?"
    python -m scripts.dory2_client benchmark --concurrency 1,2,4 --requests 8 --max-tokens 256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lib.dory2_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    format_benchmark_report,
    generate,
    list_models,
    run_benchmark,
)

DEFAULT_BENCHMARK_PROMPTS = [
    "Compute 17 * 23 and explain briefly.",
    "Write a Python function to check if a string is a palindrome.",
    "Summarize why KV cache memory grows with context length in two sentences.",
    "Solve for x: 3x + 7 = 28.",
]


def parse_concurrency_list(spec: str) -> list[int]:
    """Parse a comma-separated list of positive integers (e.g. ``1,2,4``)."""
    values: list[int] = []
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        val = int(item)
        if val < 1:
            raise ValueError(f"concurrency must be >= 1, got {val}")
        values.append(val)
    if not values:
        raise ValueError("concurrency list cannot be empty")
    return values


def load_prompts_from_jsonl(path: Path) -> list[str]:
    """Load ``prompt`` strings from a shared-schema tasks JSONL file."""
    prompts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or "prompt" not in row:
                raise ValueError(f"{path}:{lineno} missing required 'prompt' field")
            prompts.append(str(row["prompt"]))
    if not prompts:
        raise ValueError(f"{path} contains no prompts")
    return prompts


def _add_common_server_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default="EMPTY",
        help="Bearer API key (default: EMPTY)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-request HTTP timeout in seconds (default: 300)",
    )


def _add_generation_args(parser: argparse.ArgumentParser, *, default_max_tokens: int) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model identifier / alias (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=default_max_tokens,
        help=f"Max completion tokens (default: {default_max_tokens})",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Sampling top_p (default: {DEFAULT_TOP_P})",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable reasoning via chat_template_kwargs.enable_thinking=false",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=None,
        choices=[1, 2, 3, 4],
        help="Per-request loop count via vllm_xargs.num_loops (vLLM only)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=0,
        help="Retries on transient HTTP/network errors (default: 0)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_client",
        description="Dory2.0 OpenAI-compatible stdlib HTTP client & latency/throughput benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List models from GET /v1/models")
    _add_common_server_args(p_models)
    p_models.add_argument("--json", action="store_true", help="Output JSON")

    p_gen = sub.add_parser("generate", help="Run a single chat completion request")
    _add_common_server_args(p_gen)
    _add_generation_args(p_gen, default_max_tokens=2048)
    p_gen.add_argument("--prompt", required=True, help="User prompt text")
    p_gen.add_argument("--system", default=None, help="Optional system prompt")
    p_gen.add_argument("--json", action="store_true", help="Output full result as JSON")

    p_bench = sub.add_parser(
        "benchmark",
        help="Measure throughput (tok/s) and latency (p50/p95) across concurrency levels",
    )
    _add_common_server_args(p_bench)
    _add_generation_args(p_bench, default_max_tokens=512)
    p_bench.add_argument(
        "--concurrency",
        default="1",
        help="Single concurrency or comma-separated sweep (e.g. 1,2,4; default: 1)",
    )
    p_bench.add_argument(
        "--requests",
        type=int,
        default=8,
        help="Number of requests per concurrency level (default: 8)",
    )
    p_bench.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Sequential warmup requests before each level (default: 0)",
    )
    p_bench.add_argument(
        "--prompts-jsonl",
        type=Path,
        default=None,
        help="Optional tasks JSONL file with {task_id, prompt} rows",
    )
    p_bench.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Custom prompt (repeatable); defaults to built-in short prompts",
    )
    p_bench.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save JSON benchmark report",
    )
    p_bench.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        models = list_models(args.base_url, timeout=args.timeout, api_key=args.api_key)
        if args.json:
            print(json.dumps({"models": models}, indent=2))
        else:
            for m in models:
                print(m)
        return 0

    if args.command == "generate":
        res = generate(
            args.prompt,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
            thinking=not args.no_thinking,
            temperature=args.temperature,
            top_p=args.top_p,
            system_prompt=args.system,
            num_loops=args.num_loops,
            timeout=args.timeout,
            api_key=args.api_key,
            retries=args.retries,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            if res["reasoning"]:
                print(f"[reasoning]\n{res['reasoning']}\n")
            print(f"[content]\n{res['content']}\n")
            print(
                f"tokens: prompt={res['prompt_tokens']} "
                f"completion={res['completion_tokens']} "
                f"reasoning={res['reasoning_tokens']} "
                f"elapsed={res['elapsed_s']:.3f}s "
                f"truncated={res['truncated']} empty={res['empty']}"
            )
        return 0

    if args.command == "benchmark":
        concurrencies = parse_concurrency_list(args.concurrency)
        if args.prompts_jsonl is not None:
            prompts = load_prompts_from_jsonl(args.prompts_jsonl)
        elif args.prompt:
            prompts = list(args.prompt)
        else:
            prompts = list(DEFAULT_BENCHMARK_PROMPTS)

        reports: list[dict[str, Any]] = []
        for conc in concurrencies:
            report = run_benchmark(
                prompts,
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                concurrency=conc,
                total_requests=args.requests,
                warmup=args.warmup,
                seed=args.seed,
                thinking=not args.no_thinking,
                temperature=args.temperature,
                top_p=args.top_p,
                num_loops=args.num_loops,
                timeout=args.timeout,
                api_key=args.api_key,
                retries=args.retries,
            )
            reports.append(report)

        payload: dict[str, Any] = {
            "base_url": reports[0]["base_url"],
            "model": args.model,
            "thinking": not args.no_thinking,
            "max_tokens": args.max_tokens,
            "reports": reports,
        }

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"Dory2 Benchmark | url={payload['base_url']} model={args.model} "
                f"thinking={payload['thinking']} max_tokens={args.max_tokens}"
            )
            print(format_benchmark_report(reports))
        total_requests = sum(int(report["total_requests"]) for report in reports)
        failed_requests = sum(int(report["failed"]) for report in reports)
        if total_requests > 0 and failed_requests == total_requests:
            return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
