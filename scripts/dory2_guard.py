"""CLI do piloto Think-Guard 16 + prompt F3 telegrafico via llama.cpp nativo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from lib.dory2_eval import EvalConfig, run_eval
from lib.dory2_guard import ARMS, DEFAULT_NATIVE_URL, SYSTEM_PROMPT_MODES, GuardConfig, PostFn, make_generate_fn


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scripts.dory2_guard", description="Piloto Think-Guard 16 + F3 via llama.cpp nativo.")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--arm", default="guard16_k2", help=f"Presets: {', '.join(ARMS)} ou custom.")
    p.add_argument("--min-think-tokens", type=int, default=None)
    p.add_argument("--system-prompt-mode", choices=SYSTEM_PROMPT_MODES, default=None)
    p.add_argument("--base-url", default=DEFAULT_NATIVE_URL)
    p.add_argument("--model", default="dory")
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="per_loop")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--think-close-id", type=int, default=None)
    p.add_argument("--timeout-s", type=float, default=300.0)
    p.add_argument("--tasks-file", default=None)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--phase-log", default=None, help="JSONL opcional com custos por fase.")
    return p


def main(argv: Sequence[str] | None = None, *, post_fn: PostFn | None = None, tasks: list[dict[str, Any]] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preset_min, preset_mode = ARMS.get(args.arm, (0, "none"))
    guard_cfg = GuardConfig(
        min_think_tokens=preset_min if args.min_think_tokens is None else args.min_think_tokens,
        system_prompt_mode=preset_mode if args.system_prompt_mode is None else args.system_prompt_mode,
        think_close_id=args.think_close_id,
        timeout_s=args.timeout_s,
    )
    eval_cfg = EvalConfig(
        benchmark=args.benchmark, arm=args.arm, seed=args.seed, loops=args.loops, kv_mode=args.kv_mode,
        base_url=args.base_url, model=args.model, max_tokens=args.max_tokens, thinking=True,
        temperature=args.temperature, top_p=args.top_p, shard_index=args.shard_index,
        num_shards=args.num_shards, limit=args.limit, max_retries=args.max_retries,
    )
    phase_log: list[dict[str, Any]] = []
    gen_fn = make_generate_fn(
        guard_cfg, post_fn=post_fn, phase_log=phase_log,
        phase_log_path=Path(args.phase_log) if args.phase_log else None,
    )
    summary = run_eval(eval_cfg, args.output, tasks=tasks, tasks_file=args.tasks_file, generate_fn=gen_fn)
    summary["guard"] = {
        "min_think_tokens": guard_cfg.min_think_tokens,
        "system_prompt_mode": guard_cfg.system_prompt_mode,
        "phases_logged": len(phase_log),
        "phase1_tokens_total": sum(p["phase1_tokens"] for p in phase_log),
        "phase2_tokens_total": sum(p["phase2_tokens"] for p in phase_log),
        "eos_in_phase1_count": sum(1 for p in phase_log if p["eos_in_phase1"]),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
