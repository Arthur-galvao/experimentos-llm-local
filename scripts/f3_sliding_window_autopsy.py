#!/usr/bin/env python
"""f3_sliding_window_autopsy.py -- empirical autopsy of the 1,024-token Sliding Window Hypothesis.

Context (lib/dory.py): Dory interleaves 3 sliding_attention + 1 full_attention blocks
(42 of 56 attention slots use `sliding_window = 1024`). Hypothesis: once CoT exceeds
1,024 tokens, early reasoning leaves local attention -> error rate rises, so CoT
compression (33-50%) could pull hard problems back inside the 1,024-token working memory.

This script only reads existing per-problem OOD JSONLs and prints a Markdown report.
It does not load a model, does not touch the GPU, and never modifies any eval file.

Usage:
    python scripts/f3_sliding_window_autopsy.py
    python scripts/f3_sliding_window_autopsy.py --json   # machine-readable dump
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterable
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_OUT = os.path.join(REPO_ROOT, "results", "eval_out")
DATE_ANCHOR = "2026-12-20"

WINDOW = 1024  # lib/dory.py default sliding_window

# (tag, path relative to results/eval_out)
ARMS: list[tuple[str, str]] = [
    ("f1c_guard16_he_plus", r"night1_ablations\f1c_guard16_he_plus.jsonl"),
    ("f1c_guard16_mbpp_plus", r"night1_ablations\f1c_guard16_mbpp_plus.jsonl"),
    ("f1b_ood_he_plus", r"night1_ablations\f1b_ood_he_plus.jsonl"),
    ("f1b_ood_mbpp_plus", r"night1_ablations\f1b_ood_mbpp_plus.jsonl"),
    ("f3_struct_ood_he_plus", r"night1_ablations\f3_struct_ood_he_plus.jsonl"),
    ("f3_struct_ood_mbpp_plus", r"night1_ablations\f3_struct_ood_mbpp_plus.jsonl"),
    ("vllm_f1c_he_plus", r"vllm_ood_f1c\he_plus.jsonl"),
    ("vllm_f1c_mbpp_plus", r"vllm_ood_f1c\mbpp_plus.jsonl"),
]

# Alternative names the brief may use -> actual file on disk.
ALIASES = {
    "f3_struct_he_plus.jsonl": "f3_struct_ood_he_plus.jsonl",
    "f3_struct_mbpp_plus.jsonl": "f3_struct_ood_mbpp_plus.jsonl",
}

BUCKETS: list[tuple[float, float, str]] = [
    (0, 512, "(0, 512]"),
    (512, 1024, "(512, 1024]"),
    (1024, 2048, "(1024, 2048]"),
    (2048, 4096, "(2048, 4096]"),
    (4096, math.inf, "(4096, inf)"),
]

COMPRESSIONS = (0.15, 0.33, 0.50)


# ----------------------------------------------------------------------------- io
def load_arm(rel_path: str) -> list[dict[str, Any]] | None:
    path = os.path.join(EVAL_OUT, rel_path)
    if not os.path.exists(path):
        return None
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_source"] = rel_path
            rows.append(row)
    return rows


def bench_of(tag: str) -> str:
    return "mbpp_plus" if "mbpp" in tag else "he_plus"


# ------------------------------------------------------------------------ buckets
def bucket_label(n: int) -> str:
    for lo, hi, label in BUCKETS:
        if n > lo and n <= hi:  # (lo, hi]
            return label
    return BUCKETS[-1][2]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bucket_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for lo, hi, label in BUCKETS:
        sub = [r for r in rows if lo < r["n_cot_tokens"] <= hi]
        n = len(sub)
        k = sum(1 for r in sub if r["passed"])
        lo_ci, hi_ci = wilson(k, n)
        out.append(
            {
                "bucket": label,
                "n": n,
                "passed": k,
                "pass1": (k / n) if n else float("nan"),
                "ci_lo": lo_ci,
                "ci_hi": hi_ci,
                "mean_cot": (sum(r["n_cot_tokens"] for r in sub) / n) if n else float("nan"),
            }
        )
    return out


# --------------------------------------------------------------------- fisher exact
def _hypergeom_pmf(a: int, row1: int, col1: int, total: int) -> float:
    return (
        math.comb(row1, a) * math.comb(total - row1, col1 - a) / math.comb(total, col1)
    )


def fisher_2x2(tab: list[list[int]]) -> tuple[float, float]:
    """Return (odds_ratio, two-sided p). Uses scipy when present, else a pure fallback."""
    (a, b), (c, d) = tab
    try:
        from scipy.stats import fisher_exact  # type: ignore

        res = fisher_exact(tab, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        pass
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2
    p_obs = _hypergeom_pmf(a, row1, col1, total)
    p = 0.0
    for x in range(max(0, col1 - row2), min(row1, col1) + 1):
        px = _hypergeom_pmf(x, row1, col1, total)
        if px <= p_obs * (1 + 1e-9):
            p += px
    or_ = (a * d) / (b * c) if b * c else float("inf")
    return or_, min(1.0, p)


def haldane_or(tab: list[list[int]]) -> float:
    (a, b), (c, d) = tab
    return ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))


def window_contrast(rows: list[dict[str, Any]]) -> dict[str, Any]:
    le = [r for r in rows if r["n_cot_tokens"] <= WINDOW]
    gt = [r for r in rows if r["n_cot_tokens"] > WINDOW]
    a = sum(1 for r in le if r["passed"])
    b = len(le) - a
    c = sum(1 for r in gt if r["passed"])
    d = len(gt) - c
    or_, p = fisher_2x2([[a, b], [c, d]])
    return {
        "n_le": len(le),
        "pass_le": (a / len(le)) if le else float("nan"),
        "n_gt": len(gt),
        "pass_gt": (c / len(gt)) if gt else float("nan"),
        "odds_ratio": or_,
        "odds_ratio_haldane": haldane_or([[a, b], [c, d]]),
        "p_two_sided": p,
        "table": [[a, b], [c, d]],
    }


# --------------------------------------------------------------------- compression
def compression_sim(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Simulate CoT token counts after uniform compression.

    Only token counts are compressed -- accuracy is NOT predicted (no per-token
    trace to replay). What we can measure is the population shift: how many
    problems currently >1024 would land inside the window, and what their
    current pass rate is (the pass rate of the pool that moves is the best
    available proxy for what gets pulled in, with the caveat that
    compression itself may add its own errors).
    """
    gt = [r for r in rows if r["n_cot_tokens"] > WINDOW]
    out = []
    for c in COMPRESSIONS:
        moved = [r for r in gt if r["n_cot_tokens"] * (1 - c) <= WINDOW]
        staying = [r for r in gt if r["n_cot_tokens"] * (1 - c) > WINDOW]
        out.append(
            {
                "compression": c,
                "n_gt": len(gt),
                "n_moved": len(moved),
                "frac_moved": (len(moved) / len(gt)) if gt else float("nan"),
                "moved_pass1": (sum(r["passed"] for r in moved) / len(moved)) if moved else float("nan"),
                "moved_fail": sum(1 for r in moved if not r["passed"]),
                "staying_pass1": (
                    sum(r["passed"] for r in staying) / len(staying) if staying else float("nan")
                ),
                "max_tokens_kept_inside": (
                    max((r["n_cot_tokens"] for r in moved), default=None)
                ),
            }
        )
    return out


# ------------------------------------------------------- boundary discontinuity
def boundary_discontinuity(rows: list[dict[str, Any]], bands: tuple[int, ...] = (128, 256)) -> list[dict[str, Any]]:
    """Compare pass@1 in (1024-band, 1024] vs (1024, 1024+band].

    If the 1,024 window is the mechanism, crossing it should show a step, not a
    smooth slope. If instead length is just a difficulty proxy, the two sides of
    the boundary should look alike.
    """
    out = []
    for band in bands:
        lo = [r for r in rows if WINDOW - band < r["n_cot_tokens"] <= WINDOW]
        hi = [r for r in rows if WINDOW < r["n_cot_tokens"] <= WINDOW + band]
        if not lo or not hi:
            continue
        a = sum(1 for r in lo if r["passed"])
        b = len(lo) - a
        c = sum(1 for r in hi if r["passed"])
        d = len(hi) - c
        or_, p = fisher_2x2([[a, b], [c, d]])
        out.append(
            {
                "band": band,
                "n_below": len(lo),
                "pass_below": a / len(lo),
                "n_above": len(hi),
                "pass_above": c / len(hi),
                "odds_ratio": or_,
                "odds_ratio_haldane": haldane_or([[a, b], [c, d]]),
                "p_two_sided": p,
            }
        )
    return out


# ------------------------------------------------------------------------ looping
def mwu(x: list[float], y: list[float]) -> tuple[float, float]:
    """Mann-Whitney U two-sided (scipy if available, else normal approximation)."""
    if not x or not y:
        return float("nan"), float("nan")
    try:
        from scipy.stats import mannwhitneyu  # type: ignore

        res = mannwhitneyu(x, y, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        pass
    nx, ny = len(x), len(y)
    u = sum(1 for a in x for b in y if a > b) + 0.5 * sum(1 for a in x for b in y if a == b)
    mu = nx * ny / 2
    sigma = math.sqrt(nx * ny * (nx + ny + 1) / 12)
    z = (u - mu) / sigma if sigma else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return u, p


def _median(xs: Iterable[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])


def loop_analysis(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Self-repetition signal.

    Only the vllm_ood_f1c JSONLs store `loop_score` (fraction of repeated n-grams
    computed by the eval harness). The night1_ablations JSONLs store no generated
    text at all, so n-gram repetition cannot be recomputed for them -- we say so
    instead of inventing a proxy.
    """
    scored = [r for r in rows if r.get("loop_score") is not None]
    if len(scored) < 8:
        return None
    le = [r["loop_score"] for r in scored if r["n_cot_tokens"] <= WINDOW]
    gt = [r["loop_score"] for r in scored if r["n_cot_tokens"] > WINDOW]
    gt_fail = [r["loop_score"] for r in scored if r["n_cot_tokens"] > WINDOW and not r["passed"]]
    gt_pass = [r["loop_score"] for r in scored if r["n_cot_tokens"] > WINDOW and r["passed"]]
    le_fail = [r["loop_score"] for r in scored if r["n_cot_tokens"] <= WINDOW and not r["passed"]]
    le_pass = [r["loop_score"] for r in scored if r["n_cot_tokens"] <= WINDOW and r["passed"]]
    _u1, p1 = mwu(gt, le)
    _u2, p2 = mwu(gt_fail, gt_pass)
    _u3, p3 = mwu(gt_fail, le)
    return {
        "n_scored": len(scored),
        "loop_le_mean": sum(le) / len(le) if le else float("nan"),
        "loop_le_median": _median(le),
        "loop_gt_mean": sum(gt) / len(gt) if gt else float("nan"),
        "loop_gt_median": _median(gt),
        "mwu_gt_vs_le_p": p1,
        "loop_gt_fail_median": _median(gt_fail),
        "loop_gt_pass_median": _median(gt_pass),
        "mwu_gtfail_vs_gtpass_p": p2,
        "loop_le_fail_median": _median(le_fail),
        "loop_le_pass_median": _median(le_pass),
        "mwu_gtfail_vs_le_p": p3,
        "n_gt_fail": len(gt_fail),
        "n_gt_pass": len(gt_pass),
    }


# ---------------------------------------------------------- difficulty confounder
def within_problem_paired(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired check: same task_id solved in one arm and not the other.

    If long CoT only reflects problem difficulty, then within the *same* problem
    a failing attempt should not be systematically longer than a passing one.
    If the sliding window hurts, failing attempts should be longer.
    """
    by_a = {r["task_id"]: r for r in rows_a}
    by_b = {r["task_id"]: r for r in rows_b}
    common = sorted(set(by_a) & set(by_b))
    diffs_fail = []  # length(fail) - length(pass) on same problem
    diffs_fail_in = []  # same, restricted to fail attempts >1024
    for tid in common:
        ra, rb = by_a[tid], by_b[tid]
        if ra["passed"] == rb["passed"]:
            continue
        fail, ok = (ra, rb) if not ra["passed"] else (rb, ra)
        d = fail["n_cot_tokens"] - ok["n_cot_tokens"]
        diffs_fail.append(d)
        if fail["n_cot_tokens"] > WINDOW:
            diffs_fail_in.append(d)
    n = len(diffs_fail)
    mean = sum(diffs_fail) / n if n else float("nan")
    sd = (
        math.sqrt(sum((d - mean) ** 2 for d in diffs_fail) / (n - 1)) if n > 1 else float("nan")
    )
    t = mean / (sd / math.sqrt(n)) if n > 1 and sd else float("nan")
    try:
        from scipy.stats import ttest_1samp  # type: ignore

        p = float(ttest_1samp(diffs_fail, 0.0).pvalue) if n > 2 else float("nan")
    except (ImportError, ValueError):
        p = float("nan")
    return {
        "n_common": len(common),
        "n_discordant": n,
        "mean_len_diff_fail_minus_pass": mean,
        "t": t,
        "p_two_sided": p,
        "n_discordant_fail_over_window": len(diffs_fail_in),
        "mean_len_diff_fail_over_window": (
            sum(diffs_fail_in) / len(diffs_fail_in) if diffs_fail_in else float("nan")
        ),
    }


# ------------------------------------------------------------------------- report
def fmt_pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.1f}%"


def fmt(x: float, nd: int = 3) -> str:
    if math.isnan(x):
        return "n/a"
    if x == float("inf"):
        return "inf"
    return f"{x:.{nd}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="dump machine-readable results")
    args = ap.parse_args(argv)

    arms: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for tag, rel in ARMS:
        rows = load_arm(rel)
        if rows is None:
            missing.append(rel)
        else:
            arms[tag] = rows

    result: dict[str, Any] = {"date": DATE_ANCHOR, "window": WINDOW, "arms": {}, "missing": missing}
    for tag, rows in arms.items():
        result["arms"][tag] = {
            "n": len(rows),
            "pass1": sum(r["passed"] for r in rows) / len(rows),
            "empty_cot_rate": sum(bool(r.get("empty_cot")) for r in rows) / len(rows),
            "cot_mean": sum(r["n_cot_tokens"] for r in rows) / len(rows),
            "cot_median": _median([r["n_cot_tokens"] for r in rows]),
            "buckets": bucket_table(rows),
            "window": window_contrast(rows),
            "boundary": boundary_discontinuity(rows),
            "compression": compression_sim(rows),
            "loop": loop_analysis(rows),
        }

    # paired, all-thinking arms only (empty_cot == 0 keeps the pairing clean)
    paired = {}
    pairs = [
        ("f1c_guard16_he_plus", "f3_struct_ood_he_plus"),
        ("f1c_guard16_mbpp_plus", "f3_struct_ood_mbpp_plus"),
        ("f1c_guard16_he_plus", "vllm_f1c_he_plus"),
        ("f1c_guard16_mbpp_plus", "vllm_f1c_mbpp_plus"),
    ]
    for a, b in pairs:
        if a in arms and b in arms:
            paired[f"{a} vs {b}"] = within_problem_paired(arms[a], arms[b])
    result["paired"] = paired

    if args.json:
        json.dump(result, sys.stdout, indent=2, default=str)
        print()
        return 0

    print(render_markdown(result))
    return 0


def render_markdown(res: dict[str, Any]) -> str:
    L: list[str] = []
    add = L.append
    add(f"# Sliding-window autopsy (window = {res['window']} tokens)")
    add("")
    add(f"Generated by `scripts/f3_sliding_window_autopsy.py` on {res['date']}.")
    add("")
    if res["missing"]:
        add("Missing inputs: " + ", ".join(f"`{m}`" for m in res["missing"]))
        add("")

    add("## Summary per arm")
    add("")
    add("| arm | n | pass@1 | empty_cot | CoT median | CoT mean | pass <=1024 | pass >1024 | OR | Fisher p |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for tag, a in res["arms"].items():
        w = a["window"]
        add(
            f"| {tag} | {a['n']} | {fmt_pct(a['pass1'])} | {fmt_pct(a['empty_cot_rate'])} | "
            f"{a['cot_median']:.0f} | {a['cot_mean']:.0f} | {fmt_pct(w['pass_le'])} (n={w['n_le']}) | "
            f"{fmt_pct(w['pass_gt'])} (n={w['n_gt']}) | {fmt(w['odds_ratio_haldane'], 2)} | {fmt(w['p_two_sided'])} |"
        )
    add("")

    for tag, a in res["arms"].items():
        add(f"### {tag} -- CoT-length buckets")
        add("")
        add("| CoT bucket | n | passed | pass@1 | 95% Wilson CI | mean CoT |")
        add("|---|---|---|---|---|---|")
        for b in a["buckets"]:
            add(
                f"| {b['bucket']} | {b['n']} | {b['passed']} | {fmt_pct(b['pass1'])} | "
                f"[{fmt_pct(b['ci_lo'])}, {fmt_pct(b['ci_hi'])}] | {b['mean_cot']:.0f} |"
            )
        add("")
        add("Boundary discontinuity across the 1,024 window (sharp-step test):")
        add("")
        add("| band | n below | pass below | n above | pass above | OR | Fisher p |")
        add("|---|---|---|---|---|---|---|")
        for bd in a["boundary"]:
            add(
                f"| +/-{bd['band']} | {bd['n_below']} | {fmt_pct(bd['pass_below'])} | {bd['n_above']} | "
                f"{fmt_pct(bd['pass_above'])} | {fmt(bd['odds_ratio_haldane'], 2)} | {fmt(bd['p_two_sided'])} |"
            )
        if not a["boundary"]:
            add("| - | - | - | - | - | - | - |")
        add("")
        add("Compression simulation (fraction of currently >1024 problems that land <=1024):")
        add("")
        add("| compression | moved / n>1024 | frac moved | pass@1 of moved pool | fails moved | pass@1 staying >1024 |")
        add("|---|---|---|---|---|---|")
        for c in a["compression"]:
            add(
                f"| {int(100 * c['compression'])}% | {c['n_moved']} / {c['n_gt']} | {fmt_pct(c['frac_moved'])} | "
                f"{fmt_pct(c['moved_pass1'])} | {c['moved_fail']} | {fmt_pct(c['staying_pass1'])} |"
            )
        add("")
        loop = a["loop"]
        if loop:
            add(
                f"Loop score: <=1024 median {fmt(loop['loop_le_median'])} vs >1024 median {fmt(loop['loop_gt_median'])} "
                f"(MWU p={fmt(loop['mwu_gt_vs_le_p'])}); >1024 fail median {fmt(loop['loop_gt_fail_median'])} "
                f"(n={loop['n_gt_fail']}) vs >1024 pass median {fmt(loop['loop_gt_pass_median'])} "
                f"(n={loop['n_gt_pass']}) MWU p={fmt(loop['mwu_gtfail_vs_gtpass_p'])}; "
                f">1024 fail vs <=1024 MWU p={fmt(loop['mwu_gtfail_vs_le_p'])}."
            )
        else:
            add("Loop score: `loop_score` not stored for this arm (no generated text in the JSONL) -- not computable.")
        add("")

    add("## Paired within-problem check (difficulty confounder control)")
    add("")
    add("| pair | common | discordant | mean len(fail) - len(pass) | t | p | discordant with fail >1024 | mean diff there |")
    add("|---|---|---|---|---|---|---|---|")
    for k, p in res["paired"].items():
        add(
            f"| {k} | {p['n_common']} | {p['n_discordant']} | {fmt(p['mean_len_diff_fail_minus_pass'], 1)} | "
            f"{fmt(p['t'], 2)} | {fmt(p['p_two_sided'])} | {p['n_discordant_fail_over_window']} | "
            f"{fmt(p['mean_len_diff_fail_over_window'], 1)} |"
        )
    add("")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
