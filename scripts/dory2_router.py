"""CLI for offline Dory2.0 depth-cascade simulation (F2).

Usage examples:
  python -m scripts.dory2_router --stage k1.jsonl --stage k2.jsonl --policy syntax_guard
  python -m scripts.dory2_router --stage k1.jsonl --stage k2.jsonl --stage k4.jsonl --audit-leakage
  python -m scripts.dory2_router --input all_loops.jsonl --stages 1,4 --output-json report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from lib.dory2_router import (
    POLICY_PRESETS,
    CascadePolicy,
    audit_no_leakage,
    format_report_markdown,
    load_jsonl,
    simulate_cascade,
    split_records_by_loops,
)


def _parse_stages(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) < 2:
        raise argparse.ArgumentTypeError("--stages requires at least 2 comma-separated ints (e.g. 1,2)")
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --stages value {spec!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_router",
        description=(
            "Offline Dory2.0 depth-cascade router simulation (K1 -> K2/K4) "
            "using strictly observable response signals (no ground-truth leakage)."
        ),
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--stage",
        action="append",
        dest="stage_files",
        metavar="JSONL",
        help="Stage result JSONL file in cascade order (pass 2+ times, e.g. K1 then K2/K4).",
    )
    src.add_argument(
        "--input",
        dest="combined_file",
        metavar="JSONL",
        help="Combined result JSONL containing multiple loop counts (use with --stages).",
    )
    parser.add_argument(
        "--stages",
        type=_parse_stages,
        default=None,
        help="Comma-separated loop order for --input (e.g. 1,2 or 1,4 or 1,2,4).",
    )
    parser.add_argument(
        "--policy",
        choices=sorted(POLICY_PRESETS.keys()),
        default="syntax_guard",
        help="Base observable routing policy preset (default: syntax_guard).",
    )
    parser.add_argument("--require-code-block", action="store_true", default=None)
    parser.add_argument("--no-require-code-block", dest="require_code_block", action="store_false")
    parser.add_argument("--require-valid-python", action="store_true", default=None)
    parser.add_argument("--no-require-valid-python", dest="require_valid_python", action="store_false")
    parser.add_argument("--require-python-def", action="store_true", default=None)
    parser.add_argument("--no-require-python-def", dest="require_python_def", action="store_false")
    parser.add_argument("--no-escalate-on-empty", dest="escalate_on_empty", action="store_false", default=None)
    parser.add_argument(
        "--no-escalate-on-truncated", dest="escalate_on_truncated", action="store_false", default=None
    )
    parser.add_argument("--min-answer-chars", type=int, default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=None)
    parser.add_argument("--max-reasoning-ratio", type=float, default=None)
    parser.add_argument("--max-elapsed-s", type=float, default=None)
    parser.add_argument(
        "--strict-pairing",
        action="store_true",
        help="Fail if any (benchmark, seed, task_id) is missing from one of the stages.",
    )
    parser.add_argument(
        "--audit-leakage",
        action="store_true",
        help="Run label-flip invariance audit to confirm passed never affects routing.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Write structured summary JSON report to this path.",
    )
    parser.add_argument(
        "--output-decisions",
        type=Path,
        default=None,
        help="Write per-(seed, task_id) cascade decisions as JSONL to this path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="stdout_json",
        help="Print JSON summary to stdout instead of Markdown.",
    )
    return parser


def _resolve_policy(args: argparse.Namespace) -> CascadePolicy:
    policy = POLICY_PRESETS[args.policy]
    overrides: dict[str, object] = {}
    for field in (
        "require_code_block",
        "require_valid_python",
        "require_python_def",
        "escalate_on_empty",
        "escalate_on_truncated",
        "min_answer_chars",
        "max_completion_tokens",
        "max_reasoning_ratio",
        "max_elapsed_s",
    ):
        val = getattr(args, field)
        if val is not None:
            overrides[field] = val
    if overrides:
        policy = replace(policy, **overrides)  # type: ignore[arg-type]
    return policy


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.stage_files is not None:
        if len(args.stage_files) < 2:
            parser.error("--stage must be provided at least twice (e.g. K1 and K2/K4)")
        stage_records = [load_jsonl(p) for p in args.stage_files]
    else:
        if args.stages is None:
            parser.error("--stages is required when using --input")
        combined = load_jsonl(args.combined_file)
        stage_records = split_records_by_loops(combined, args.stages)

    policy = _resolve_policy(args)
    report = simulate_cascade(stage_records, policy, strict_pairing=args.strict_pairing)

    leakage_result = None
    if args.audit_leakage:
        leakage_result = audit_no_leakage(stage_records, policy)
        report["leakage_audit"] = leakage_result
        if not leakage_result["passed"]:
            print(
                f"LEAKAGE AUDIT FAILED: {leakage_result['mismatches']}",
                file=sys.stderr,
            )
            return 2

    if args.output_decisions is not None:
        args.output_decisions.parent.mkdir(parents=True, exist_ok=True)
        with args.output_decisions.open("w", encoding="utf-8") as fh:
            for row in report["decisions"]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_payload = {k: v for k, v in report.items() if k != "decisions"}
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.stdout_json:
        print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    else:
        print(format_report_markdown(report))
        if leakage_result is not None:
            print(
                f"\n- Leakage audit: PASSED ({leakage_result['n_checked']} paired items checked)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
