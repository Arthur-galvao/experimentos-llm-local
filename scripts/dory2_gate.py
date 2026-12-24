#!/usr/bin/env python3
"""CLI do gate final Dory2.0 (`python -m scripts.dory2_gate`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from lib.dory2_gate import (
    DEFAULT_GATE_BENCHMARKS,
    GatePolicy,
    GateValidationError,
    evaluate_gate,
    load_report_and_rows,
)


def _parse_cap_overrides(items: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise GateValidationError(f"--cap inválido ({item!r}): use BENCH=CAP, ex.: custom_v4=81920")
        k, v = item.split("=", 1)
        try:
            cap = int(v)
        except ValueError as exc:
            raise GateValidationError(f"--cap inválido ({item!r}): cap deve ser inteiro") from exc
        if cap <= 0:
            raise GateValidationError(f"--cap inválido ({item!r}): cap deve ser > 0")
        out[k.strip()] = cap
    return out


def format_summary(gate: dict[str, Any]) -> str:
    lines = [f"Dory2.0 Gate: {gate['verdict']} (baseline={gate['baseline']} vs candidate={gate['candidate']})"]
    for bench, b in gate["benchmarks"].items():
        if not b.get("present"):
            lines.append(f"  - {bench}: AUSENTE (n={b.get('expected_n')}, cap={b.get('expected_cap')})")
            continue
        sav = "n/a" if b["token_savings"] is None else f"{b['token_savings'] * 100:.1f}%"
        dp = "n/a" if b["pass_at_1_delta"] is None else f"{b['pass_at_1_delta']:+.4f}"
        st = "PILOT" if b["is_pilot"] else ("PASS" if b["passed"] else "FAIL")
        lines.append(
            f"  - {bench}: {st} n={b['n_pairs']}/{b['expected_n']} cap={b.get('effective_cap', b['observed_cap'])}/{b['expected_cap']} "
            f"delta={dp} savings={sav} trunc={b['candidate_truncated_rate']:.3f} fails={b['failed_checks']}"
        )
    sc, af = gate["scicode_gap"], gate["overall_autofa"]
    lines.append(f"  - scicode_gap: {sc['status']} (n={sc['n_pairs']}/{sc['expected_subproblems']})")
    lines.append(
        f"  - autofa ({af['source']}): failed={af['n_failed']} harness={af['harness_bug_count']} "
        f"model={af['model_fault_count']} cats={af['by_category']}"
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scripts.dory2_gate", description="Gate final Dory2.0.")
    p.add_argument("--report", type=Path, default=None, help="JSON gerado por scripts.dory2_report.")
    p.add_argument("--baseline", default=None, help="Braço baseline (obrigatório sem --report).")
    p.add_argument("--candidate", default=None, help="Braço candidato (obrigatório sem --report).")
    p.add_argument("inputs", nargs="*", help="Arquivos JSONL pareados (pareamento e/ou AutoFA).")
    p.add_argument("-o", "--output", type=Path, default=None, help="Arquivo JSON de saída.")
    p.add_argument("--required-benchmarks", nargs="+", default=list(DEFAULT_GATE_BENCHMARKS))
    p.add_argument("--min-token-savings", type=float, default=0.50)
    p.add_argument("--acc-tol", type=float, default=0.0)
    p.add_argument("--max-ci-drop", type=float, default=0.05)
    p.add_argument("--max-trunc-rate", type=float, default=0.05)
    p.add_argument("--max-trunc-delta", type=float, default=0.02)
    p.add_argument("--max-empty-rate", type=float, default=0.05)
    p.add_argument("--strict-ci", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--require-scicode", action="store_true")
    p.add_argument("--cap", action="append", default=[], help="Cap conservador BENCH=CAP (repetível); nunca eleva o cap observado nem supre cap ausente.")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        caps = _parse_cap_overrides(args.cap)
        report, rows = load_report_and_rows(
            report_path=args.report, jsonl_paths=args.inputs,
            baseline=args.baseline, candidate=args.candidate,
            n_boot=args.n_boot, boot_seed=args.boot_seed,
        )
        policy = GatePolicy(
            required_benchmarks=tuple(args.required_benchmarks),
            min_token_savings=args.min_token_savings, acc_tol=args.acc_tol,
            max_ci_drop=args.max_ci_drop, max_trunc_rate=args.max_trunc_rate,
            max_trunc_delta=args.max_trunc_delta, max_empty_rate=args.max_empty_rate,
            strict_ci=args.strict_ci, pilot=args.pilot, require_scicode=args.require_scicode,
        )
        gate = evaluate_gate(report, policy=policy, raw_rows=rows, cap_overrides=caps)
    except GateValidationError as exc:
        print(f"[dory2_gate] ERRO: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(gate, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    if args.summary:
        sys.stderr.write(format_summary(gate))
    return 0 if gate["verdict"] == "PROMOTE" else (3 if gate["verdict"] == "PILOT_ONLY" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
