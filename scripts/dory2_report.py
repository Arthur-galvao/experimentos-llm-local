#!/usr/bin/env python3
"""CLI for paired Dory2.0 JSONL evaluation reports.

Usage:
    python -m scripts.dory2_report --baseline ARMB --candidate ARMC inputs...
    python -m scripts.dory2_report --baseline k1 --candidate k2 -o report.json results/*.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from lib.dory2_report import (
    ReportValidationError,
    build_report_from_files,
    dumps_report_json,
)


def _fmt_opt(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    return format(val, fmt)


def _fmt_ci(stat: dict[str, Any], fmt: str = "+.4f") -> str:
    est = _fmt_opt(stat.get("estimate"), fmt)
    ci = stat.get("ci")
    if not ci:
        return f"{est} [n/a]"
    return f"{est} [{format(ci[0], fmt)}, {format(ci[1], fmt)}]"


def format_text_summary(report: dict[str, Any]) -> str:
    """Format a compact human-readable summary of a report dictionary."""
    base = report["baseline"]
    cand = report["candidate"]
    lines: list[str] = [
        f"Dory2.0 Paired Report: baseline={base} vs candidate={cand}",
        f"Benchmarks: {', '.join(report['benchmarks'])}",
    ]

    def _add_section(title: str, sec: dict[str, Any]) -> None:
        bs = sec["baseline_summary"]
        cs = sec["candidate_summary"]
        p = sec["paired"]
        mc = p["mcnemar"]
        pf_tok = sec["pareto"]["frontiers"]["pass_vs_completion_tokens"]
        pf_sec = sec["pareto"]["frontiers"]["pass_vs_elapsed_s"]
        lines.append(f"\n[{title}] n={p['n_pairs']}")
        lines.append(
            f"  pass@1:   base={_fmt_opt(bs['pass_at_1'])} cand={_fmt_opt(cs['pass_at_1'])} "
            f"delta={_fmt_ci(p['pass_at_1_delta'])} "
            f"McNemar(b={mc['baseline_only']},c={mc['candidate_only']},p={_fmt_opt(mc['p_value_exact'])})"
        )
        lines.append(
            f"  trunc:    base={_fmt_opt(bs['truncated_rate'])} cand={_fmt_opt(cs['truncated_rate'])} "
            f"empty: base={_fmt_opt(bs['empty_rate'])} cand={_fmt_opt(cs['empty_rate'])}"
        )
        lines.append(
            f"  tok/pass: base={_fmt_opt(bs['completion_tokens_per_pass'], '.1f')} "
            f"cand={_fmt_opt(cs['completion_tokens_per_pass'], '.1f')} "
            f"sec/pass: base={_fmt_opt(bs['seconds_per_pass'], '.3f')} "
            f"cand={_fmt_opt(cs['seconds_per_pass'], '.3f')}"
        )
        lines.append(
            f"  pareto:   tok={pf_tok['candidate_vs_baseline']} (frontier={pf_tok['frontier_arms']}) | "
            f"sec={pf_sec['candidate_vs_baseline']} (frontier={pf_sec['frontier_arms']})"
        )

    _add_section("OVERALL", report["overall"])
    for bench, sec in report["by_benchmark"].items():
        _add_section(f"BENCHMARK: {bench} (protocol={sec['protocol']})", sec)

    if report.get("warnings"):
        lines.append("\nWarnings:")
        for w in report["warnings"]:
            lines.append(f"  - {w}")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_report",
        description="Aggregate standard Dory2.0 Result JSONL files with strict paired statistics.",
    )
    parser.add_argument("--baseline", required=True, help="Baseline arm name (ARMB).")
    parser.add_argument("--candidate", required=True, help="Candidate arm name (ARMC).")
    parser.add_argument("inputs", nargs="+", help="One or more standard Result JSONL files.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output JSON file path. If omitted, JSON is written to stdout.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=2000,
        help="Number of paired bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=0.95,
        help="Bootstrap confidence interval level in (0, 1) (default: 0.95).",
    )
    parser.add_argument(
        "--boot-seed",
        type=int,
        default=0,
        help="Deterministic seed for bootstrap resampling (default: 0).",
    )
    parser.add_argument(
        "--strict-single-protocol",
        action="store_true",
        help="Fail if different benchmarks use different protocols.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a concise human-readable summary to stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = build_report_from_files(
            args.inputs,
            baseline=args.baseline,
            candidate=args.candidate,
            n_boot=args.n_boot,
            ci_level=args.ci_level,
            boot_seed=args.boot_seed,
            strict_single_protocol=args.strict_single_protocol,
        )
    except ReportValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = dumps_report_json(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)

    if args.summary:
        sys.stderr.write(format_text_summary(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
