#!/usr/bin/env python3
"""Paired statistical report for Dory benchmark runs (stdlib only).

Aligns a baseline ``.jsonl`` eval file with one or more candidate files
strictly by problem id, then reports, overall and per tier:

* paired pass@1 contingency table and exact two-sided McNemar p-value,
* mean/median CoT and total tokens with % reduction and seeded paired
  bootstrap 95% CIs for the mean delta and the mean ratio,
* exact two-sided sign test on per-problem token deltas (ties excluded),
* truncation rate, spontaneous nothink (``empty_cot``) rate, and
  wall-clock speedup when timing fields are present.

No numpy/scipy: exact binomial sums use ``math.comb`` and the bootstrap
uses ``random.Random``.

Actual eval schema inspected in ``results/eval_out/*.jsonl``:
``task_id, tier, passed, n_cot_tokens, n_total_tokens, latency_s,
truncated, empty_cot``. Common aliases (``problem_id``, ``cot_tokens``,
``total_tokens``, ``wall_s``, ``difficulty``, ...) are also accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

TIER_ORDER = ("easy", "medium", "hard")

ID_ALIASES = ("task_id", "problem_id", "id", "problemId")
TIER_ALIASES = ("tier", "difficulty", "level")
PASSED_ALIASES = ("passed", "pass", "pass1", "is_pass")
COT_ALIASES = ("n_cot_tokens", "cot_tokens", "n_cot", "cot")
TOTAL_ALIASES = ("n_total_tokens", "total_tokens", "n_total", "total")
WALL_ALIASES = ("latency_s", "wall_s", "wall_time_s", "time_s", "latency", "duration_s")
TRUNCATED_ALIASES = ("truncated", "is_truncated")
EMPTY_COT_ALIASES = ("empty_cot", "is_empty_cot", "spontaneous_nothink")


# --------------------------------------------------------------------------
# Field extraction (alias-tolerant)
# --------------------------------------------------------------------------
def _first(row: dict, aliases: tuple[str, ...]):
    for name in aliases:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _as_bool(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "pass", "passed"):
            return True
        if low in ("false", "0", "no", "fail", "failed"):
            return False
    return None


def _as_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _infer_tier(row: dict, problem_id: str) -> str | None:
    tier = _first(row, TIER_ALIASES)
    if tier is not None and str(tier).strip():
        return str(tier).strip().lower()
    prefix = problem_id.split("/", 1)[0].strip().lower()
    return prefix or None


def normalize_row(row: dict) -> dict | None:
    """Return a normalized row, or None if it has no usable problem id."""
    raw_id = _first(row, ID_ALIASES)
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        return None
    problem_id = str(raw_id).strip()
    return {
        "id": problem_id,
        "tier": _infer_tier(row, problem_id) or "unknown",
        "passed": _as_bool(_first(row, PASSED_ALIASES)),
        "cot_tokens": _as_float(_first(row, COT_ALIASES)),
        "total_tokens": _as_float(_first(row, TOTAL_ALIASES)),
        "wall_s": _as_float(_first(row, WALL_ALIASES)),
        "truncated": _as_bool(_first(row, TRUNCATED_ALIASES)),
        "empty_cot": _as_bool(_first(row, EMPTY_COT_ALIASES)),
    }


def load_jsonl(path: Path, warnings: list[str]) -> dict[str, dict]:
    """Load rows keyed by problem id (first occurrence wins)."""
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"{path}: empty file")
    if stripped.startswith("["):
        raw_rows = json.loads(stripped)
        if not isinstance(raw_rows, list):
            raise ValueError(f"{path}: expected a JSON list")
    else:
        raw_rows = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc

    rows: dict[str, dict] = {}
    duplicates: list[str] = []
    skipped = 0
    for raw in raw_rows:
        if not isinstance(raw, dict):
            skipped += 1
            continue
        norm = normalize_row(raw)
        if norm is None:
            skipped += 1
            continue
        if norm["id"] in rows:
            duplicates.append(norm["id"])
            continue
        rows[norm["id"]] = norm
    if skipped:
        msg = f"{path}: skipped {skipped} row(s) without a usable problem id"
        warnings.append(msg)
        print(f"warning: {msg}", file=sys.stderr)
    if duplicates:
        msg = f"{path}: duplicate problem id(s) ignored after first: {sorted(set(duplicates))}"
        warnings.append(msg)
        print(f"warning: {msg}", file=sys.stderr)
    return rows


# --------------------------------------------------------------------------
# Exact tests (stdlib math.comb) and bootstrap
# --------------------------------------------------------------------------
def exact_two_sided_binomial_p(k_smaller: int, n: int) -> float:
    """Exact two-sided p for Binomial(n, 0.5): 2 * P(X <= k_smaller), capped at 1."""
    if n <= 0:
        return 1.0
    k = max(0, min(k_smaller, n))
    if n <= 300:
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    else:  # avoid overflow of huge math.comb ints; log-probabilities instead
        log2 = math.log(2.0)
        tail = sum(
            math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2)
            for i in range(k + 1)
        )
    return min(1.0, 2.0 * tail)


def sign_test(baseline_vals: list[float], candidate_vals: list[float]) -> dict:
    """Exact two-sided sign test on candidate-baseline deltas, ties excluded."""
    positive = negative = ties = 0
    for base, cand in zip(baseline_vals, candidate_vals):
        delta = cand - base
        if delta > 0:
            positive += 1
        elif delta < 0:
            negative += 1
        else:
            ties += 1
    n = positive + negative
    return {
        "n_nonzero": n,
        "n_positive": positive,
        "n_negative": negative,
        "n_ties": ties,
        "p_value": exact_two_sided_binomial_p(min(positive, negative), n),
    }


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 1]) of an ascending list."""
    if not sorted_vals:
        return math.nan
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_cis(
    baseline_vals: list[float],
    candidate_vals: list[float],
    n_boot: int,
    rng: random.Random,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Paired bootstrap 95% CIs for (mean delta candidate-baseline, mean ratio)."""
    n = len(baseline_vals)
    if n == 0 or n_boot <= 0:
        return None, None
    pairs = list(zip(baseline_vals, candidate_vals))
    deltas: list[float] = []
    ratios: list[float] = []
    for _ in range(n_boot):
        base_sum = 0.0
        cand_sum = 0.0
        for _ in range(n):
            base, cand = pairs[rng.randrange(n)]
            base_sum += base
            cand_sum += cand
        deltas.append((cand_sum - base_sum) / n)
        if base_sum != 0:
            ratios.append(cand_sum / base_sum)
    deltas.sort()
    ratios.sort()
    delta_ci = (_percentile(deltas, 0.025), _percentile(deltas, 0.975))
    ratio_ci = (_percentile(ratios, 0.025), _percentile(ratios, 0.975)) if ratios else None
    return delta_ci, ratio_ci


# --------------------------------------------------------------------------
# Per-scope statistics
# --------------------------------------------------------------------------
def _mean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def _median(vals: list[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


def _pct_reduction(base: float | None, cand: float | None) -> float | None:
    """Fraction reduction (0.5 == 50% fewer), or None if undefined."""
    if base is None or cand is None or base == 0:
        return None
    return (base - cand) / base


def _paired_vals(pairs: list[dict], key: str) -> tuple[list[float], list[float]]:
    base_vals: list[float] = []
    cand_vals: list[float] = []
    for pair in pairs:
        base = pair["baseline"][key]
        cand = pair["candidate"][key]
        if base is not None and cand is not None:
            base_vals.append(base)
            cand_vals.append(cand)
    return base_vals, cand_vals


def _rate(pairs: list[dict], side: str, key: str) -> tuple[float | None, int]:
    vals = [p[side][key] for p in pairs if p[side][key] is not None]
    if not vals:
        return None, 0
    return sum(1 for v in vals if v) / len(vals), len(vals)


def token_stats(
    pairs: list[dict], key: str, n_boot: int, rng: random.Random
) -> dict:
    base_vals, cand_vals = _paired_vals(pairs, key)
    base_mean, cand_mean = _mean(base_vals), _mean(cand_vals)
    base_med, cand_med = _median(base_vals), _median(cand_vals)
    delta_ci, ratio_ci = bootstrap_cis(base_vals, cand_vals, n_boot, rng)
    ratio = (cand_mean / base_mean) if (base_mean and cand_mean is not None) else None
    return {
        "n": len(base_vals),
        "baseline_mean": base_mean,
        "candidate_mean": cand_mean,
        "baseline_median": base_med,
        "candidate_median": cand_med,
        "mean_delta": (cand_mean - base_mean) if (base_mean is not None and cand_mean is not None) else None,
        "mean_pct_reduction": _pct_reduction(base_mean, cand_mean),
        "median_delta": (cand_med - base_med) if (base_med is not None and cand_med is not None) else None,
        "median_pct_reduction": _pct_reduction(base_med, cand_med),
        "ratio": ratio,
        "mean_delta_ci95": list(delta_ci) if delta_ci else None,
        "ratio_ci95": list(ratio_ci) if ratio_ci else None,
        "sign_test": sign_test(base_vals, cand_vals),
    }


def compute_scope(pairs: list[dict], n_boot: int, rng: random.Random) -> dict:
    both_pass = cand_only = base_only = both_fail = 0
    base_pass = cand_pass = 0
    for pair in pairs:
        base = bool(pair["baseline"]["passed"])
        cand = bool(pair["candidate"]["passed"])
        base_pass += base
        cand_pass += cand
        if base and cand:
            both_pass += 1
        elif cand:
            cand_only += 1
        elif base:
            base_only += 1
        else:
            both_fail += 1
    discordant = cand_only + base_only
    n = len(pairs)
    trunc_base, trunc_base_n = _rate(pairs, "baseline", "truncated")
    trunc_cand, trunc_cand_n = _rate(pairs, "candidate", "truncated")
    empty_base, empty_base_n = _rate(pairs, "baseline", "empty_cot")
    empty_cand, empty_cand_n = _rate(pairs, "candidate", "empty_cot")
    wall_base_vals, wall_cand_vals = _paired_vals(pairs, "wall_s")
    wall_base_mean, wall_cand_mean = _mean(wall_base_vals), _mean(wall_cand_vals)

    return {
        "n": n,
        "pass": {
            "baseline_pass": base_pass,
            "candidate_pass": cand_pass,
            "baseline_rate": (base_pass / n) if n else None,
            "candidate_rate": (cand_pass / n) if n else None,
            "delta_pp": ((cand_pass - base_pass) / n * 100.0) if n else None,
            "both_pass": both_pass,
            "cand_only": cand_only,
            "base_only": base_only,
            "both_fail": both_fail,
            "discordant": discordant,
            "mcnemar_p_value": exact_two_sided_binomial_p(min(cand_only, base_only), discordant),
        },
        "cot_tokens": token_stats(pairs, "cot_tokens", n_boot, rng),
        "total_tokens": token_stats(pairs, "total_tokens", n_boot, rng),
        "truncated": {
            "baseline_rate": trunc_base,
            "candidate_rate": trunc_cand,
            "baseline_n": trunc_base_n,
            "candidate_n": trunc_cand_n,
        },
        "empty_cot": {
            "baseline_rate": empty_base,
            "candidate_rate": empty_cand,
            "baseline_n": empty_base_n,
            "candidate_n": empty_cand_n,
        },
        "wall_s": {
            "available": bool(wall_base_vals),
            "n": len(wall_base_vals),
            "baseline_mean": wall_base_mean,
            "candidate_mean": wall_cand_mean,
            "baseline_median": _median(wall_base_vals),
            "candidate_median": _median(wall_cand_vals),
            "speedup": (wall_base_mean / wall_cand_mean)
            if (wall_base_mean is not None and wall_cand_mean) else None,
        },
    }


def ordered_scopes(pairs: list[dict]) -> list[str]:
    present = {p["tier"] for p in pairs}
    ordered = [t for t in TIER_ORDER if t in present]
    ordered += sorted(present - set(TIER_ORDER))
    return ordered


# --------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------
def _fmt_num(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _fmt_int_pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt_p(value) -> str:
    if value is None:
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _fmt_ci(ci, digits: int = 1) -> str:
    if not ci:
        return "n/a"
    return f"[{ci[0]:,.{digits}f}, {ci[1]:,.{digits}f}]"


def _fmt_ratio(ratio, ci) -> str:
    if ratio is None:
        return "n/a"
    if ci:
        return f"{ratio:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{ratio:.3f}"


def _fmt_reduction(frac) -> str:
    return "n/a" if frac is None else f"{frac * 100:+.1f}%"


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append("# Paired stats report")
    lines.append("")
    lines.append(
        f"- Baseline: `{report['baseline']}` ({report['baseline_n_rows']} rows)"
    )
    lines.append(f"- Bootstrap resamples: {report['n_boot']}, seed: {report['seed']}")
    lines.append(
        "- CIs: paired bootstrap 95% percentile CI. McNemar/sign: exact two-sided binomial."
    )
    lines.append(
        "- Token deltas/ratios are candidate - baseline (ratio = candidate / baseline)."
    )
    if report["warnings"]:
        lines.append("- Warnings:")
        for warning in report["warnings"]:
            lines.append(f"  - {warning}")
    lines.append("")

    header = (
        "| Candidate | Scope | n | Pass% base->cand | dPass pp | "
        "both/candOnly/baseOnly/bothFail | McNemar p | "
        "CoT mean base->cand (red.) | CoT mean d [95% CI] | CoT ratio [95% CI] | "
        "Total mean base->cand (red.) | Total mean d [95% CI] | Total ratio [95% CI] | "
        "Sign p CoT/Total | Trunc% base->cand | EmptyCoT% base->cand | Wall speedup |"
    )
    separator = "|" + "|".join(["---"] * 17) + "|"

    for cand in report["candidates"]:
        lines.append(f"## {cand['label']}")
        lines.append("")
        lines.append(f"- Candidate file: `{cand['candidate']}`")
        lines.append(
            f"- Paired n: {cand['n_paired']} "
            f"(baseline rows: {cand['n_baseline']}, candidate rows: {cand['n_candidate']})"
        )
        if cand["missing_in_candidate"]:
            lines.append(f"- Missing in candidate (excluded): {cand['missing_in_candidate']}")
        if cand["missing_in_baseline"]:
            lines.append(f"- Missing in baseline (excluded): {cand['missing_in_baseline']}")
        lines.append("")
        lines.append(header)
        lines.append(separator)
        for scope_name in cand["scope_order"]:
            s = cand["scopes"][scope_name]
            p = s["pass"]
            cot = s["cot_tokens"]
            tot = s["total_tokens"]
            cot_delta = "n/a" if cot["mean_delta"] is None else (
                f"{cot['mean_delta']:+,.1f} {_fmt_ci(cot['mean_delta_ci95'])}"
            )
            tot_delta = "n/a" if tot["mean_delta"] is None else (
                f"{tot['mean_delta']:+,.1f} {_fmt_ci(tot['mean_delta_ci95'])}"
            )
            wall = s["wall_s"]
            speedup = "n/a" if not wall["available"] else (
                f"{wall['speedup']:.2f}x" if wall["speedup"] is not None else "n/a"
            )
            cells = [
                cand["label"],
                scope_name,
                str(s["n"]),
                f"{_fmt_int_pct(p['baseline_rate'])}->{_fmt_int_pct(p['candidate_rate'])}",
                "n/a" if p["delta_pp"] is None else f"{p['delta_pp']:+.1f}",
                f"{p['both_pass']}/{p['cand_only']}/{p['base_only']}/{p['both_fail']}",
                _fmt_p(p["mcnemar_p_value"]),
                f"{_fmt_num(cot['baseline_mean'])}->{_fmt_num(cot['candidate_mean'])} "
                f"({_fmt_reduction(cot['mean_pct_reduction'])})",
                cot_delta,
                _fmt_ratio(cot["ratio"], cot["ratio_ci95"]),
                f"{_fmt_num(tot['baseline_mean'])}->{_fmt_num(tot['candidate_mean'])} "
                f"({_fmt_reduction(tot['mean_pct_reduction'])})",
                tot_delta,
                _fmt_ratio(tot["ratio"], tot["ratio_ci95"]),
                f"{_fmt_p(cot['sign_test']['p_value'])}/{_fmt_p(tot['sign_test']['p_value'])}",
                f"{_fmt_int_pct(s['truncated']['baseline_rate'])}"
                f"->{_fmt_int_pct(s['truncated']['candidate_rate'])}",
                f"{_fmt_int_pct(s['empty_cot']['baseline_rate'])}"
                f"->{_fmt_int_pct(s['empty_cot']['candidate_rate'])}",
                speedup,
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired statistical report for Dory benchmark runs (stdlib only)."
    )
    parser.add_argument("--baseline", required=True, help="Baseline eval .jsonl file")
    parser.add_argument(
        "--candidates", required=True, nargs="+", help="One or more candidate .jsonl files"
    )
    parser.add_argument("--output-md", default=None, help="Optional Markdown output path")
    parser.add_argument("--output-json", default=None, help="Optional JSON output path")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples (default 10000)")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default 42)")
    args = parser.parse_args(argv)

    if args.n_boot <= 0:
        parser.error("--n-boot must be positive")

    warnings: list[str] = []
    baseline_path = Path(args.baseline)
    try:
        baseline_rows = load_jsonl(baseline_path, warnings)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not baseline_rows:
        print(f"error: {baseline_path}: no usable rows", file=sys.stderr)
        return 2

    # Single seeded RNG consumed in a fixed order (candidate order as given,
    # then overall/easy/medium/hard/other tiers, CoT before total) so the
    # output is reproducible for a given seed.
    rng = random.Random(args.seed)
    candidate_reports: list[dict] = []

    for cand_arg in args.candidates:
        cand_path = Path(cand_arg)
        try:
            cand_rows = load_jsonl(cand_path, warnings)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not cand_rows:
            print(f"error: {cand_path}: no usable rows", file=sys.stderr)
            return 2

        base_ids = set(baseline_rows)
        cand_ids = set(cand_rows)
        missing_in_candidate = sorted(base_ids - cand_ids)
        missing_in_baseline = sorted(cand_ids - base_ids)
        if missing_in_candidate or missing_in_baseline:
            msg = (
                f"{cand_path.stem}: id mismatch - "
                f"{len(missing_in_candidate)} id(s) missing in candidate, "
                f"{len(missing_in_baseline)} missing in baseline; intersecting"
            )
            warnings.append(msg)
            print(f"warning: {msg}", file=sys.stderr)

        common = sorted(base_ids & cand_ids)
        if not common:
            print(f"error: {cand_path}: no problem ids in common with baseline", file=sys.stderr)
            return 2

        tier_mismatches: list[str] = []
        pairs: list[dict] = []
        for problem_id in common:
            base = baseline_rows[problem_id]
            cand = cand_rows[problem_id]
            if base["tier"] != cand["tier"]:
                tier_mismatches.append(problem_id)
            tier = base["tier"] if base["tier"] != "unknown" else cand["tier"]
            pairs.append({"id": problem_id, "tier": tier, "baseline": base, "candidate": cand})
        if tier_mismatches:
            msg = (
                f"{cand_path.stem}: tier mismatch for {len(tier_mismatches)} id(s) "
                f"(using baseline tier): {tier_mismatches[:10]}"
            )
            warnings.append(msg)
            print(f"warning: {msg}", file=sys.stderr)

        scope_order = ordered_scopes(pairs)
        scopes: dict[str, dict] = {}
        scopes["overall"] = compute_scope(pairs, args.n_boot, rng)
        for tier in scope_order:
            tier_pairs = [p for p in pairs if p["tier"] == tier]
            scopes[tier] = compute_scope(tier_pairs, args.n_boot, rng)

        candidate_reports.append(
            {
                "candidate": cand_arg,
                "label": cand_path.stem,
                "n_baseline": len(baseline_rows),
                "n_candidate": len(cand_rows),
                "n_paired": len(common),
                "missing_in_candidate": missing_in_candidate,
                "missing_in_baseline": missing_in_baseline,
                "scope_order": ["overall"] + scope_order,
                "scopes": scopes,
            }
        )

    report = {
        "baseline": args.baseline,
        "baseline_n_rows": len(baseline_rows),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "warnings": warnings,
        "candidate_paths": list(args.candidates),
        "candidates": candidate_reports,
    }

    markdown = render_markdown(report)
    print(markdown, end="")

    if args.output_md:
        out = Path(args.output_md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
