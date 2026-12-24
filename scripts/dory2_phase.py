"""CLI for Move 37 basic two-phase routing (L1 think -> L2 code) on Dory2.0."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from lib.dory2_client import DEFAULT_MODEL
from lib.dory2_eval import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SUPPORTED_BENCHMARKS,
    VALID_KV_MODES,
    EvalConfig,
)
from lib.dory2_phase import (
    DEFAULT_CODE_URL,
    DEFAULT_THINK_URL,
    PhaseConfig,
    compare_phase_vs_control,
    run_control_eval,
    run_phase_eval,
)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--benchmark", required=True, choices=SUPPORTED_BENCHMARKS)
    p.add_argument("--tasks-file", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-mode", default="per_loop", choices=VALID_KV_MODES)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.dory2_phase")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run Move 37 two-phase eval across two llama.cpp endpoints.")
    _add_common(p_run)
    p_run.add_argument("--think-url", default=DEFAULT_THINK_URL)
    p_run.add_argument("--code-url", default=DEFAULT_CODE_URL)
    p_run.add_argument("--think-loops", type=int, default=1)
    p_run.add_argument("--code-loops", type=int, default=2)
    p_run.add_argument("--think-model", default=DEFAULT_MODEL)
    p_run.add_argument("--code-model", default=DEFAULT_MODEL)
    p_run.add_argument("--think-max-tokens", type=int, default=None)
    p_run.add_argument("--min-code-tokens", type=int, default=128)
    p_run.add_argument("--phase-log", default=None)

    p_ctrl = sub.add_parser("control", help="Run single-phase control eval with canonical arm ID.")
    _add_common(p_ctrl)
    p_ctrl.add_argument("--base-url", default=DEFAULT_CODE_URL)
    p_ctrl.add_argument("--model", default=DEFAULT_MODEL)
    p_ctrl.add_argument("--loops", type=int, default=2)

    p_cmp = sub.add_parser("compare", help="Compare paired Move 37 and control Result JSONLs.")
    p_cmp.add_argument("--phase", required=True)
    p_cmp.add_argument("--control", required=True)
    p_cmp.add_argument("--phase-log", default=None)
    return parser


def _eval_cfg(args: argparse.Namespace, *, loops: int, base_url: str, model: str) -> EvalConfig:
    return EvalConfig(
        benchmark=args.benchmark,
        arm=args.arm,
        seed=args.seed,
        loops=loops,
        kv_mode=args.kv_mode,
        base_url=base_url,
        model=model,
        max_tokens=args.max_tokens,
        thinking=True,
        temperature=args.temperature,
        top_p=args.top_p,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        limit=args.limit,
        max_retries=args.max_retries,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        ec = _eval_cfg(args, loops=args.code_loops, base_url=args.code_url, model=args.code_model)
        pc = PhaseConfig(
            think_base_url=args.think_url,
            code_base_url=args.code_url,
            think_loops=args.think_loops,
            code_loops=args.code_loops,
            kv_mode=args.kv_mode,
            think_model=args.think_model,
            code_model=args.code_model,
            think_max_tokens=args.think_max_tokens,
            min_code_tokens=args.min_code_tokens,
        )
        res = run_phase_eval(ec, pc, args.out, phase_log_path=args.phase_log, tasks_file=args.tasks_file)
    elif args.command == "control":
        ec = _eval_cfg(args, loops=args.loops, base_url=args.base_url, model=args.model)
        res = run_control_eval(ec, args.out, tasks_file=args.tasks_file)
    else:
        res = compare_phase_vs_control(args.phase, args.control, phase_log_path=args.phase_log)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
