"""CLI for the offline CPU Dory2.0 post-decode CoT compression pilot.

Examples:
  python -m scripts.dory2_compress --summary
  python -m scripts.dory2_compress --ratios 1:1,2:1,4:1 --input traces.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_compress import evaluate_samples, load_jsonl_samples, parse_ratio_or_fraction, synthetic_samples


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_compress",
        description="Offline CPU proxy measurement of post-decode Dory2.0 CoT state compression (no weights, no network).",
    )
    p.add_argument("--ratios", default="1:1,2:1,4:1", help="Comma list as ratios (1:1,2:1,4:1) or removal fractions (0,0.5,0.75).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--length", type=int, default=48, help="Synthetic CoT length L.")
    p.add_argument("--dim", type=int, default=64, help="Synthetic/proxy state dimension.")
    p.add_argument("--loops", type=int, default=2, choices=(1, 2, 3, 4), help="Loop count only for KV accounting.")
    p.add_argument("--input", type=str, default=None, help="Optional light JSONL with completion containing <think>, or think/cot text.")
    p.add_argument("--output", type=str, default=None, help="Optional complete JSON report path.")
    p.add_argument("--summary", action="store_true", help="Print a compact human-readable aggregate table.")
    return p


def _print_summary(report: dict) -> None:
    print(f"proxy={report['proxy']}  samples={report['n_samples']}  loops={report['loops']}")
    print("arm                  f     ratio  recovery  loss    cov%  erankΔ  KVKB(last)  ms")
    for c in report["cells"]:
        kv_after = c["kv_last_loop_after_bytes"] / 1024.0
        erank_delta = c["effective_rank_before"] - c["effective_rank_after"]
        print(
            f"{c['arm']:<22} {c['fraction']:.2f}  {c['nominal_ratio']:>5.1f}:1  "
            f"{c['recovery']:>8.3f}  {c['loss']:.4f}  {100*c['span_coverage']:>4.0f}  "
            f"{erank_delta:>6.2f}  {kv_after:>9.1f}  {c['compression_ms']:.3f}"
        )
    print(report["decode_note"])
    print(report["gdp_note"])


def run_cli(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    fractions = [parse_ratio_or_fraction(x) for x in args.ratios.split(",") if x.strip()]
    if not fractions:
        raise ValueError("--ratios must contain at least one value")
    if args.input:
        samples = load_jsonl_samples(args.input, args.dim, args.seed, args.n_samples)
        source = str(args.input)
    else:
        samples = synthetic_samples(args.n_samples, args.length, args.dim, args.seed)
        source = "synthetic_deterministic_cpu"
    report = evaluate_samples(samples, fractions, seed=args.seed, loops=args.loops)
    report.update({"source": source, "seed": args.seed, "ratios_requested": args.ratios})
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.summary:
        _print_summary(report)
    else:
        slim = {k: v for k, v in report.items() if k != "records"}
        print(json.dumps(slim, indent=2, sort_keys=True))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    run_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
