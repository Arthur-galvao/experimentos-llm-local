"""CLI for LiveCodeBench v6 (`quick` / `full`) task export and sandbox scoring for Dory 2.0.

Usage:
    python -m scripts.dory2_lcb info
    python -m scripts.dory2_lcb export --split quick --out results/lcb_quick_tasks.jsonl
    python -m scripts.dory2_lcb score --tasks results/lcb_quick_tasks.jsonl \\
        --predictions results/lcb_preds.jsonl --out results/lcb_results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_lcb import (
    DEFAULT_MAX_MEMORY_MB,
    DEFAULT_QUICK_PATH,
    DEFAULT_QUICK_SIZE,
    DEFAULT_TIMEOUT_S,
    DEFAULT_VERSION_TAG,
    DORY2_OFFICIAL_LCB_V6_SCORES,
    DORY2_OFFICIAL_MODEL,
    LCB_PROTOCOL_ID,
    LCB_SCHEMA_VERSION,
    LCB_SPLITS,
    LCBIntegrityError,
    benchmark_name,
    export_tasks_jsonl,
    iter_tasks,
    load_jsonl,
    score_predictions_jsonl,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_lcb",
        description="LiveCodeBench v6 (quick/full) task export and sandbox scoring for Dory 2.0.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print LiveCodeBench v6 protocol and Dory 2.0 reference info.")

    p_exp = sub.add_parser("export", help="Export LCB v6 tasks to Tasks JSONL.")
    p_exp.add_argument("--split", choices=LCB_SPLITS, default="quick")
    p_exp.add_argument("--out", required=True, help="Output Tasks JSONL path.")
    p_exp.add_argument("--quick-path", default=str(DEFAULT_QUICK_PATH))
    p_exp.add_argument("--n-quick", type=int, default=DEFAULT_QUICK_SIZE)
    p_exp.add_argument("--version-tag", default=DEFAULT_VERSION_TAG)
    p_exp.add_argument("--force-rebuild", action="store_true")
    p_exp.add_argument("--limit", type=int, default=None)
    p_exp.add_argument("--difficulty", default=None, help="Optional filter: easy|medium|hard.")
    p_exp.add_argument("--require-tests", action=argparse.BooleanOptionalAction, default=True, help="Require valid tests (default; use --no-require-tests only for forensic inspection).")
    p_exp.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    p_exp.add_argument("--max-memory-mb", type=int, default=DEFAULT_MAX_MEMORY_MB)
    p_exp.add_argument(
        "--source-jsonl",
        default=None,
        help="Optional local JSONL of raw LCB items (bypasses Hugging Face Hub download).",
    )

    p_sc = sub.add_parser("score", help="Score Predictions JSONL against Tasks JSONL.")
    p_sc.add_argument("--tasks", required=True, help="Input Tasks JSONL path.")
    p_sc.add_argument("--predictions", required=True, help="Input Predictions JSONL path.")
    p_sc.add_argument("--out", required=True, help="Output Result JSONL path.")
    p_sc.add_argument("--arm", default="default")
    p_sc.add_argument("--seed", type=int, default=0)
    p_sc.add_argument("--model", default=DORY2_OFFICIAL_MODEL)
    p_sc.add_argument("--loops", type=int, default=2)
    p_sc.add_argument("--kv-mode", default="per_loop", choices=("per_loop", "last_loop"))
    p_sc.add_argument("--timeout-s", type=float, default=None)
    p_sc.add_argument("--max-memory-mb", type=int, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        payload = {
            "protocol_id": LCB_PROTOCOL_ID,
            "schema_version": LCB_SCHEMA_VERSION,
            "version_tag": DEFAULT_VERSION_TAG,
            "splits": {s: benchmark_name(s) for s in LCB_SPLITS},
            "default_quick_path": str(DEFAULT_QUICK_PATH),
            "default_quick_size": DEFAULT_QUICK_SIZE,
            "default_timeout_s": DEFAULT_TIMEOUT_S,
            "default_max_memory_mb": DEFAULT_MAX_MEMORY_MB,
            "dory2_official_model": DORY2_OFFICIAL_MODEL,
            "dory2_official_lcb_v6_scores": DORY2_OFFICIAL_LCB_V6_SCORES,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "export":
        preloaded = load_jsonl(Path(args.source_jsonl)) if args.source_jsonl else None
        tasks = iter_tasks(
            args.split,
            quick_path=args.quick_path,
            n_quick=args.n_quick,
            version_tag=args.version_tag,
            force_rebuild=args.force_rebuild,
            preloaded_items=preloaded,
            limit=args.limit,
            difficulty=args.difficulty,
            require_tests=args.require_tests,
            timeout_s=args.timeout_s,
            max_memory_mb=args.max_memory_mb,
        )
        try:
            n_written = export_tasks_jsonl(tasks, args.out)
        except LCBIntegrityError as exc:
            print(f"[dory2_lcb] ERRO DE INTEGRIDADE: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "split": args.split,
                    "benchmark": benchmark_name(args.split),
                    "n_tasks": n_written,
                    "out": str(args.out),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "score":
        try:
            summary = score_predictions_jsonl(
                args.tasks,
                args.predictions,
                args.out,
                arm=args.arm,
                seed=args.seed,
                model=args.model,
                loops=args.loops,
                kv_mode=args.kv_mode,
                timeout_s=args.timeout_s,
                max_memory_mb=args.max_memory_mb,
            )
        except LCBIntegrityError as exc:
            print(f"[dory2_lcb] ERRO DE INTEGRIDADE: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
