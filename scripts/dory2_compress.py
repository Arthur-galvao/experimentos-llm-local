"""CLI for offline CPU Dory2.0 post-decode CoT compression pilots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_compress import ALL_ARMS, REDUNDANCIES, evaluate_samples, load_jsonl_samples, load_npy_sample, parse_ratio_or_fraction, sanitize_for_json, synthetic_grid


def _csv(text: str, cast=str) -> list: return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_compress",
        description="Offline CPU proxy interface for post-decode Dory2.0 CoT compression (no weights, no network).",
    )
    p.add_argument("--ratios", default="1:1,2:1,4:1", help="Ratios (1:1,2:1,4:1) or removal fractions (0,0.5,0.75).")
    p.add_argument("--seed", type=int, default=0, help="Base seed used when --seeds is omitted.")
    p.add_argument("--seeds", default=None, help="Comma-separated exact seeds, e.g. 7,19,42.")
    p.add_argument("--n-samples", type=int, default=None, help="Replicates per cell in synthetic mode (default: 1), or max samples in --input mode (default: all).")
    p.add_argument("--lengths", "--length", dest="lengths", default="48", help="Comma-separated synthetic CoT lengths.")
    p.add_argument("--redundancy", default="high", help="Comma-separated regimes: low,high.")
    p.add_argument("--permute-order", action="store_true", help="Apply deterministic row-order permutation control before paired evaluation.")
    p.add_argument("--dim", type=int, default=64, help="Synthetic/proxy state dimension.")
    p.add_argument("--loops", type=int, default=2, choices=(1, 2, 3, 4), help="Loop count only for KV accounting.")
    p.add_argument("--input", type=str, default=None, help="Optional light JSONL with completion containing <think>, or think/cot text.")
    p.add_argument("--strict-empty", action="store_true", help="Fail immediately on empty reasoning/think rows in --input JSONL instead of skipping with skipped_empty count.")
    p.add_argument("--output", type=str, default=None, help="Optional complete JSON report path.")
    p.add_argument("--summary", action="store_true", help="Print a compact human-readable aggregate table.")
    p.add_argument("--dry-run", action="store_true", help="Validate and print the planned grid without running any experimental battery.")
    return p


def _fmt(val: object, spec: str) -> str:
    return "nan" if val is None else format(float(val), spec)


def _print_summary(report: dict) -> None:
    skipped = f"  skipped_empty={report['skipped_empty']}" if report.get("skipped_empty") else ""
    print(f"proxy={report['proxy']}  samples={report['n_samples']}  loops={report['loops']}{skipped}")
    print("regime  L   perm  arm                  f     realized  rec[ci95]        unifΔ   cov%  KVKB  ms")
    for c in report["cells"]:
        print(f"{c['regime']:<7} {c['length']:<3} {str(c['permuted']):<5} {c['arm']:<22} {c['fraction']:.2f}  "
              f"{_fmt(c['realized_ratio'], '>7.2f')}  {_fmt(c['recovery'], '.3f')}[{_fmt(c['recovery_ci95_lo'], '.3f')},{_fmt(c['recovery_ci95_hi'], '.3f')}]  "
              f"{_fmt(c['uniform_delta'], '+.3f')}  {100*c['span_coverage']:>4.0f}  {c['kv_last_loop_after_bytes']/1024.0:>6.1f}  {c['compression_ms']:.3f}")
    agg = report.get("aggregate_cells") or []
    if agg and len(agg) < len(report["cells"]):
        print("--- aggregate (all lengths) ---")
        print("regime  n   perm  arm                  f     realized  rec[ci95]        unifΔ")
        for c in agg:
            print(f"{c['regime']:<7} {c['n']:<3} {str(c['permuted']):<5} {c['arm']:<22} {c['fraction']:.2f}  "
                  f"{_fmt(c['realized_ratio'], '>7.2f')}  {_fmt(c['recovery'], '.3f')}[{_fmt(c['recovery_ci95_lo'], '.3f')},{_fmt(c['recovery_ci95_hi'], '.3f')}]  "
                  f"{_fmt(c['uniform_delta'], '+.3f')}")
    print(report["decode_note"])
    print(report["gdp_note"])


def run_cli(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    fractions = [parse_ratio_or_fraction(x) for x in _csv(args.ratios)]
    seeds = _csv(args.seeds, int) if args.seeds else [args.seed]
    lengths = _csv(args.lengths, int)
    redundancies = _csv(args.redundancy, str)
    if not fractions or not seeds or not lengths or not redundancies: raise ValueError("ratios, seeds, lengths and redundancy must each contain at least one value")
    bad = sorted(set(redundancies) - set(REDUNDANCIES))
    if bad: raise ValueError(f"unsupported redundancy regimes: {bad}; use low,high")
    n_samples = args.n_samples if args.n_samples is not None else (None if args.input else 1)
    if (n_samples is not None and n_samples < 1) or args.dim < 1 or any(x < 1 for x in lengths) or any(not 0.0 <= f <= 1.0 for f in fractions): raise ValueError("n-samples/dim/lengths must be positive and ratios must map to fractions in [0,1]")
    if args.input and len(seeds) > 1:
        raise ValueError("--seeds with multiple values is incompatible with --input; pass a single --seed or single --seeds value")
    active_seed = seeds[0]
    used_seeds = [active_seed] if args.input else seeds
    if args.dry_run:
        if args.input:
            if Path(args.input).suffix == ".npy":
                input_units = 1
            else:
                total_lines = sum(1 for line in Path(args.input).open(encoding="utf-8") if line.strip())
                input_units = total_lines if n_samples is None else min(n_samples, total_lines)
        else:
            input_units = None
        units = input_units if input_units is not None else len(used_seeds) * len(lengths) * len(redundancies) * (n_samples or 1)
        plan = {
            "dry_run": True, "input": args.input, "seeds": used_seeds, "lengths": lengths, "redundancies": redundancies,
            "permute_order": args.permute_order, "strict_empty": args.strict_empty, "fractions": fractions, "paired_sample_units": units,
            "arms": list(ALL_ARMS), "planned_eval_records": units * len(fractions) * len(ALL_ARMS), "note": "validation only; no compression battery was run",
        }
        print(json.dumps(sanitize_for_json(plan), indent=2, sort_keys=True, allow_nan=False))
        return plan

    load_stats: dict[str, int] = {"skipped_empty": 0}
    if args.input and Path(args.input).suffix == ".npy":
        samples = load_npy_sample(args.input, active_seed, args.permute_order)
        source = str(args.input)
    elif args.input:
        samples = load_jsonl_samples(
            args.input, args.dim, active_seed, n_samples, args.permute_order,
            strict_empty=args.strict_empty, stats=load_stats,
        )
        source = str(args.input)
    else:
        samples = synthetic_grid(lengths, used_seeds, args.dim, redundancies, n_samples or 1, args.permute_order)
        source = "synthetic_deterministic_cpu"
    report = evaluate_samples(samples, fractions, seed=active_seed, loops=args.loops)
    report.update({
        "source": source, "synthetic": not args.input, "pilot_only": True,
        "seed": active_seed, "seeds": used_seeds, "lengths": lengths,
        "redundancies": redundancies, "ratios_requested": args.ratios,
        "skipped_empty": load_stats["skipped_empty"], "strict_empty": args.strict_empty,
    })
    clean_report = sanitize_for_json(report)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(clean_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if args.summary:
        _print_summary(clean_report)
    else:
        print(json.dumps({k: v for k, v in clean_report.items() if k != "records"}, indent=2, sort_keys=True, allow_nan=False))
    return clean_report


def main(argv: Sequence[str] | None = None) -> int: run_cli(argv); return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
