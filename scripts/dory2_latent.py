"""CLI for Dory2.0 F4 (Coconut latent feedback) and F6 (orthogonal alignment/evolution) CPU prototypes.

Examples:
  python -m scripts.dory2_latent --mode demo --dim 64 --samples 32
  python -m scripts.dory2_latent --mode f4 --states states.npz --k-latent 4 --loops 2
  python -m scripts.dory2_latent --mode f6 --states pairs.npz --enforce-so --evolve
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_latent import (
    DORY2_4B,
    compare_f4_arms,
    evaluate_alignment_pair,
    load_state_pairs,
    make_synthetic_dory2_states,
    run_f6_evolution_demo,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_latent",
        description="CPU prototype for Dory2.0 F4 latent feedback (+ random/zero controls) and F6 orthogonal alignment/evolution.",
    )
    p.add_argument("--mode", choices=("demo", "f4", "f6"), default="demo")
    p.add_argument("--states", type=str, default=None, help="Exported states file (.npz or .jsonl).")
    p.add_argument("--dim", type=int, default=64, help="Synthetic demo dimension (Dory2.0 full hidden_size=3072).")
    p.add_argument("--samples", type=int, default=32, help="Synthetic demo sample count.")
    p.add_argument("--k-latent", type=int, default=4, help="F4 latent rollout steps.")
    p.add_argument("--loops", type=int, default=2, choices=(1, 2, 3, 4), help="Dory2.0 recurrent loop count for cost accounting.")
    p.add_argument("--kv-mode", choices=("last_loop", "per_loop"), default="last_loop")
    p.add_argument("--rank", type=int, default=16, help="Low-rank adapter/Cayley rank (Dory2.0 loop_adapter_rank=256).")
    p.add_argument("--enforce-so", action="store_true", help="Constrain Procrustes alignment to SO(d) (det=+1).")
    p.add_argument("--evolve", action="store_true", help="Run CPU Cayley SO(d) evolutionary search demo in F6.")
    p.add_argument("--generations", type=int, default=10, help="Evolution generations for --evolve.")
    p.add_argument("--train-frac", type=float, default=0.5, help="Deterministic F6 train fraction; remaining rows are held out.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-json", type=str, default=None, help="Optional JSON output path.")
    return p


def run_cli(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    if args.states:
        states_a, states_b = load_state_pairs(args.states)
    else:
        states_a, states_b = make_synthetic_dory2_states(n_samples=args.samples, dim=args.dim, seed=args.seed)

    report: dict = {
        "mode": args.mode,
        "source": args.states or "synthetic_demo",
        "synthetic": args.states is None,
        "pilot_only": True,
        "dory2_ref_hidden_size": DORY2_4B.hidden_size,
        "conditional_gate": "F4/F6 only enter after F1-F3 saturate",
    }

    if args.mode in ("demo", "f4"):
        report["f4"] = compare_f4_arms(
            states_a,
            k_latent=args.k_latent,
            loops=args.loops,
            kv_mode=args.kv_mode,
            rank=args.rank,
            seed=args.seed,
        )

    if args.mode in ("demo", "f6"):
        if states_b is None:
            raise ValueError("F6 mode requires paired states (states_a/states_b or h_in/h_out).")
        report["f6_alignment"] = evaluate_alignment_pair(
            states_a,
            states_b,
            enforce_so=args.enforce_so,
            seed=args.seed,
            train_frac=args.train_frac,
        )
        if args.mode == "demo" or args.evolve:
            report["f6_evolution"] = run_f6_evolution_demo(
                states_a,
                states_b,
                generations=args.generations,
                rank=min(args.rank, 8),
                seed=args.seed,
                train_frac=args.train_frac,
            )

    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
