"""CLI CPU/servidor do piloto Fathom Code para Dory2.0 (sem Think-Guard)."""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Sequence
from lib.dory2_eval import EvalConfig, run_eval
from lib.dory2_fathom import (
    ARMS,
    PLAN_EXTRACT_POLICY,
    FathomConfig,
    make_generate_fn,
    regenerate_phase_sidecar,
    validate_phase_log_path,
)
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scripts.dory2_fathom", description="Piloto Fathom Code sem Think-Guard.")
    p.add_argument("--benchmark", default=None)
    p.add_argument("--output", default=None, help="JSONL no modo normal; diretório-base no modo --demo.")
    p.add_argument("--arm", choices=tuple(ARMS), default="fathom_k2")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="dory")
    p.add_argument("--loops", type=int, default=2)
    p.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="per_loop")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--plan-max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks-file", default=None)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--phase-log", default=None, help="JSONL opcional com custos por fase.")
    p.add_argument("--demo", action="store_true", help="Validação offline CPU-only com doubles determinísticos.")
    return p
def _eval_config(args: argparse.Namespace, arm: str) -> EvalConfig:
    return EvalConfig(
        benchmark=args.benchmark or "custom_v4", arm=arm, seed=args.seed, loops=args.loops,
        kv_mode=args.kv_mode, base_url=args.base_url, model=args.model, max_tokens=args.max_tokens,
        thinking=True, temperature=args.temperature, top_p=args.top_p, shard_index=args.shard_index,
        num_shards=args.num_shards, limit=args.limit, max_retries=args.max_retries,
    )
def _extra_meta(fcfg: FathomConfig) -> dict[str, Any]:
    if fcfg.phases == 1:
        return {}
    return {
        "fathom_mode": fcfg.mode,
        "plan_max_tokens": fcfg.plan_max_tokens,
        "max_plan_chars": fcfg.max_plan_chars,
        "require_anchor": fcfg.require_anchor,
        "plan_extract_policy": PLAN_EXTRACT_POLICY,
    }
def demo_tasks() -> list[dict[str, Any]]:
    return [
        {"task_id": "demo_add", "prompt": "Implemente a função Python add(a, b) retornando a soma.",
         "entry_point": "add", "test_code": "def check(f):\n    assert f(2, 3) == 5\n    assert f(-1, 1) == 0"},
        {"task_id": "demo_even", "prompt": "Implemente a função Python is_even(n) retornando True para números pares.",
         "entry_point": "is_even", "test_code": "def check(f):\n    assert f(4) is True\n    assert f(5) is False"},
    ]
def _response(content: str, reasoning: str, prompt: str, system: str, completion: int) -> dict[str, Any]:
    return {
        "content": content, "reasoning": reasoning,
        "prompt_tokens": max(len(prompt.split()) + len(system.split()), 1),
        "completion_tokens": completion, "reasoning_tokens": len(reasoning.split()),
        "elapsed_s": 0.001, "truncated": False, "empty": not content.strip(),
    }
def demo_generate(prompt: str, **kw: Any) -> dict[str, Any]:
    """Double determinístico: valida integração/contabilização, não desempenho real."""
    system = str(kw.get("system_prompt") or "")
    fname, code = ("add", "def add(a, b):\n    return a + b\n") if "add(" in prompt else (
        "is_even", "def is_even(n):\n    return n % 2 == 0\n")
    if "PLAN ONLY" in system:
        plan = f"# SPEC {fname} conforme prompt\n# INV tipos inalterados\n# PLAN return expressao direta\n# EDGE zero/negativos"
        return _response(plan, "", prompt, system, 14)
    concise = f"# SPEC {fname}\n# PLAN expressao direta"
    compressed = "Fathom Code" in system or "# FATHOM PLAN" in prompt
    reasoning = concise if compressed else "Vamos analisar com calma. " * 12
    completion = 34 if compressed else 118
    return _response(f"```python\n{code}```", reasoning, prompt, system, completion)
def run_demo(args: argparse.Namespace, *, base_generate_fn: Any = None) -> dict[str, Any]:
    if args.plan_max_tokens >= args.max_tokens:
        raise SystemExit(
            f"plan_max_tokens ({args.plan_max_tokens}) deve ser menor que max_tokens ({args.max_tokens}) no modo de 2 fases"
        )
    parent = Path(args.output) if args.output else None
    if parent:
        parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="fathom_demo_", dir=str(parent) if parent else None))
    rows: dict[str, Any] = {}
    for arm in ARMS:
        fcfg = FathomConfig(arm=arm, plan_max_tokens=args.plan_max_tokens)
        gen = make_generate_fn(fcfg, base_generate_fn=base_generate_fn or demo_generate)
        demo_meta = {**_extra_meta(fcfg), "synthetic": True, "pilot_only": True}
        rows[arm] = run_eval(_eval_config(args, arm), root / f"{arm}.jsonl", tasks=demo_tasks(), generate_fn=gen, extra_meta=demo_meta)
    summary = {
        "mode": "demo_synthetic_cpu_doubles",
        "synthetic": True,
        "pilot_only": True,
        "warning": "Doubles determinísticos validam integração/contabilização; não são evidência de ganho do modelo real.",
        "output_dir": str(root),
        "arms": {arm: {"pass_rate": r["pass_rate"], "total_prompt_tokens": r["total_prompt_tokens"],
                       "total_completion_tokens": r["total_completion_tokens"], "total_elapsed_s": r["total_elapsed_s"]}
                 for arm, r in rows.items()},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
def main(argv: Sequence[str] | None = None, *, base_generate_fn: Any = None, tasks: list[dict[str, Any]] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo:
        run_demo(args, base_generate_fn=base_generate_fn)
        return 0
    if not args.benchmark or not args.output:
        raise SystemExit("--benchmark e --output são obrigatórios fora do modo --demo")
    if args.phase_log:
        try:
            validate_phase_log_path(args.output, args.phase_log)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    fcfg = FathomConfig(arm=args.arm, plan_max_tokens=args.plan_max_tokens)
    if fcfg.phases == 2 and fcfg.plan_max_tokens >= args.max_tokens:
        raise SystemExit(
            f"plan_max_tokens ({fcfg.plan_max_tokens}) deve ser menor que max_tokens ({args.max_tokens}) no modo de 2 fases"
        )
    phase_log: list[dict[str, Any]] = []
    gen = make_generate_fn(fcfg, base_generate_fn=base_generate_fn, phase_log=phase_log,
                           phase_log_path=Path(args.phase_log) if args.phase_log else None)
    summary = run_eval(
        _eval_config(args, args.arm), args.output, tasks=tasks, tasks_file=args.tasks_file,
        generate_fn=gen, extra_meta=_extra_meta(fcfg),
    )
    if args.phase_log:
        phase_count = regenerate_phase_sidecar(args.output, args.phase_log)
    else:
        phase_count = len(phase_log)
    summary["fathom"] = {"arm": args.arm, "phases": fcfg.phases, "plan_max_tokens": fcfg.plan_max_tokens,
                         "phases_logged": phase_count, "guard": "none"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
