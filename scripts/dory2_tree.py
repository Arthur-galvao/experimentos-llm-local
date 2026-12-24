"""CLI para piloto de lateralizacao em arvore sem Think-Guard (`dory2_tree`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from lib.dory2_client import DEFAULT_BASE_URL, DEFAULT_MODEL
from lib.dory2_eval import (
    DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_P, SUPPORTED_BENCHMARKS, VALID_KV_MODES, EvalConfig,
)
from lib.dory2_tree import (
    TreeConfig, compare_tree_vs_linear, run_linear_eval, run_tree_eval, validate_tree_log_path,
)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--benchmark", required=True, choices=SUPPORTED_BENCHMARKS)
    p.add_argument("--tasks-file", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="default")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--kv-mode", default="per_loop", choices=VALID_KV_MODES)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--no-thinking", action="store_true", help="Desativa <think> na etapa final (alinhado entre run e linear).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.dory2_tree")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Executa lateralizacao em arvore (2 hipoteses + selecao + solucao).")
    _add_common(p_run)
    p_run.add_argument("--hyp-budget", type=int, default=96)
    p_run.add_argument("--select-budget", type=int, default=64)
    p_run.add_argument("--min-solve-budget", type=int, default=128)
    p_run.add_argument("--branch-thinking", action="store_true")
    p_run.add_argument("--tree-log", default=None)

    p_lin = sub.add_parser("linear", help="Executa controle linear sob o mesmo orcamento total.")
    _add_common(p_lin)

    p_cmp = sub.add_parser("compare", help="Compara JSONLs pareados de arvore vs controle linear.")
    p_cmp.add_argument("--tree", required=True)
    p_cmp.add_argument("--linear", required=True)
    p_cmp.add_argument("--tree-log", default=None)
    return parser


def _eval_cfg(args: argparse.Namespace) -> EvalConfig:
    return EvalConfig(
        benchmark=args.benchmark, arm=args.arm, seed=args.seed, loops=args.loops, kv_mode=args.kv_mode,
        base_url=args.base_url, model=args.model, max_tokens=args.max_tokens, thinking=not bool(args.no_thinking),
        temperature=args.temperature, top_p=args.top_p, shard_index=args.shard_index,
        num_shards=args.num_shards, limit=args.limit, max_retries=args.max_retries,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        if args.tree_log:
            validate_tree_log_path(args.out, args.tree_log)
        ec = _eval_cfg(args)
        tc = TreeConfig(
            hyp_budget=args.hyp_budget, select_budget=args.select_budget,
            min_solve_budget=args.min_solve_budget, branch_thinking=bool(args.branch_thinking),
            solve_thinking=ec.thinking, loops=args.loops, kv_mode=args.kv_mode,
        )
        res = run_tree_eval(ec, tc, args.out, tree_log_path=args.tree_log, tasks_file=args.tasks_file)
    elif args.command == "linear":
        res = run_linear_eval(_eval_cfg(args), args.out, tasks_file=args.tasks_file)
    else:
        res = compare_tree_vs_linear(args.tree, args.linear, tree_log_path=args.tree_log)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
