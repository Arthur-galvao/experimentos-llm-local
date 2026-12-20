#!/usr/bin/env python3
"""Deterministic, 0-CU, 0-API-cost Automated Failure Analysis for Dory eval JSONLs.

Inspired by NVIDIA/AutoFA: bottom-up per-rollout detectors feed a top-down
failure taxonomy, efficiency breakdown (Pass vs Fail), and structured Failure
Cards. Python standard library only.

CLI:
    python scripts/dory_autofa.py \
        --inputs results/eval_out/vllm_ood_f1c/he_plus.jsonl \
                 results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl \
        --labels he_plus mbpp_plus \
        [--output-md docs/status/AUTOFA.md] [--output-json out.json]

Works on both the compact F1c OOD JSONLs (metadata only: passed, n_cot_tokens,
n_total_tokens, error_type, truncated, ...) and richer Night1/F3 JSONLs
(which may carry raw_output / answer / code / preview / text / finish_reason).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Detector registry
# --------------------------------------------------------------------------- #
HARNESS_CATEGORY = "harness_bug"
MODEL_CATEGORY = "model_fault"

# Order matters: for category assignment the first matching detector wins,
# harness detectors are listed before model detectors.
DETECTORS: list[dict[str, str]] = [
    {
        "id": "special_token_leak",
        "category": HARNESS_CATEGORY,
        "mechanism": "Chat/special tokens leak into the extracted code/answer",
        "intervention": "Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.",
    },
    {
        "id": "empty_code_extraction",
        "category": HARNESS_CATEGORY,
        "mechanism": "Non-empty raw output but extracted answer/code is empty",
        "intervention": "Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.",
    },
    {
        "id": "truncation",
        "category": HARNESS_CATEGORY,
        "mechanism": "Generation hit the token budget (truncated=True or finish_reason=length)",
        "intervention": "Raise max_new_tokens or add length control; ensure the answer fits the budget.",
    },
    {
        "id": "premature_nothink",
        "category": MODEL_CATEGORY,
        "mechanism": "Model skipped CoT entirely (n_cot_tokens == 0) before answering",
        "intervention": "Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.",
    },
    {
        "id": "ultra_short_cot",
        "category": MODEL_CATEGORY,
        "mechanism": "Model emitted only a tiny CoT (0 < n_cot_tokens < 16)",
        "intervention": "Penalize very short CoT / require minimum reasoning tokens during training or decoding.",
    },
    {
        "id": "repetition_4gram_loop",
        "category": MODEL_CATEGORY,
        "mechanism": "High 4-gram duplication ratio (> 0.35) indicates a degenerate loop",
        "intervention": "Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.",
    },
    {
        "id": "syntax_error",
        "category": MODEL_CATEGORY,
        "mechanism": "Extracted code fails Python parsing or grading reported SyntaxError/IndentationError",
        "intervention": "Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.",
    },
    {
        "id": "logic_or_runtime_fail",
        "category": MODEL_CATEGORY,
        "mechanism": "Failed tests without any other detected failure signature (residual logic/runtime bug)",
        "intervention": "Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.",
    },
]
DETECTOR_BY_ID: dict[str, dict[str, str]] = {d["id"]: d for d in DETECTORS}
DETECTOR_ORDER: list[str] = [d["id"] for d in DETECTORS]

SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<think>", "</think>")
ULTRA_SHORT_COT_MAX = 16
REPETITION_NGRAM = 4
REPETITION_MAX_DUP_RATIO = 0.35

_RAW_FIELDS = ("raw_output", "raw_text", "generated_text", "gen_text", "text", "output", "response")
_PREVIEW_FIELDS = ("preview", "text_preview", "output_preview")
_EXTRACTED_FIELDS = ("code", "extracted_code", "answer", "answer_text", "solution", "prediction", "candidate")
_ERROR_TEXT_FIELDS = ("error_type", "error_text", "error_message", "error", "traceback", "exception", "stderr")


# --------------------------------------------------------------------------- #
# Record field helpers
# --------------------------------------------------------------------------- #
def _first_str(rec: dict[str, Any], keys: Iterable[str]) -> tuple[str | None, str | None]:
    """Return (key, value) for the first key present with a string value."""
    for key in keys:
        if key in rec and isinstance(rec[key], str):
            return key, rec[key]
    return None, None


def _raw_text(rec: dict[str, Any]) -> str | None:
    _, val = _first_str(rec, _RAW_FIELDS)
    return val


def _extracted_text(rec: dict[str, Any]) -> str | None:
    _, val = _first_str(rec, _EXTRACTED_FIELDS)
    return val


def _repetition_text(rec: dict[str, Any]) -> str | None:
    for key in _PREVIEW_FIELDS + _RAW_FIELDS:
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _error_text(rec: dict[str, Any]) -> str:
    chunks: list[str] = []
    for key in _ERROR_TEXT_FIELDS:
        val = rec.get(key)
        if isinstance(val, str) and val:
            chunks.append(val)
    for key in ("failures", "errors"):
        val = rec.get(key)
        if isinstance(val, list):
            chunks.extend(str(x) for x in val)
    return "\n".join(chunks)


def _task_id(rec: dict[str, Any], index: int) -> str:
    for key in ("task_id", "item_id", "id", "problem_id"):
        val = rec.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return f"row:{index}"


def _passed(rec: dict[str, Any]) -> bool:
    return bool(rec.get("passed"))


def _n_cot(rec: dict[str, Any]) -> int | None:
    val = rec.get("n_cot_tokens")
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _n_total(rec: dict[str, Any]) -> int | None:
    val = rec.get("n_total_tokens")
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Bottom-up detectors (pure, deterministic)
# --------------------------------------------------------------------------- #
def duplicate_ngram_ratio(text: str, n: int = REPETITION_NGRAM) -> float:
    """1 - unique_ngrams / total_ngrams over whitespace tokens (0.0 if too short)."""
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def has_special_token_leak(text: str) -> bool:
    return any(tok in text for tok in SPECIAL_TOKENS)


def is_truncated(rec: dict[str, Any]) -> bool:
    if rec.get("truncated") is True:
        return True
    finish = rec.get("finish_reason")
    if isinstance(finish, str) and finish.strip().lower() == "length":
        return True
    return False


def is_empty_code_extraction(rec: dict[str, Any]) -> bool:
    extracted_present = any(key in rec and rec.get(key) is not None for key in _EXTRACTED_FIELDS)
    if not extracted_present:
        return False
    extracted = _extracted_text(rec)
    if extracted is None or extracted.strip():
        return False
    raw = _raw_text(rec)
    return raw is not None and bool(raw.strip())


def is_premature_nothink(rec: dict[str, Any]) -> bool:
    n_cot = _n_cot(rec)
    if n_cot is not None:
        return n_cot == 0
    # Fallback for schema variants that only carry empty_cot.
    return rec.get("empty_cot") is True


def is_ultra_short_cot(rec: dict[str, Any]) -> bool:
    n_cot = _n_cot(rec)
    return n_cot is not None and 0 < n_cot < ULTRA_SHORT_COT_MAX


def is_repetition_loop(rec: dict[str, Any]) -> bool:
    text = _repetition_text(rec)
    if not text:
        return False
    return duplicate_ngram_ratio(text) > REPETITION_MAX_DUP_RATIO


def is_syntax_error(rec: dict[str, Any]) -> bool:
    extracted = _extracted_text(rec)
    if extracted is not None and extracted.strip():
        try:
            ast.parse(extracted)
        except SyntaxError:
            return True
        except (ValueError, MemoryError, RecursionError):
            pass
    err = _error_text(rec)
    return ("SyntaxError" in err) or ("IndentationError" in err)


def detect_rollout(rec: dict[str, Any], *, failed: bool | None = None) -> list[str]:
    """Return all matching detector ids for a rollout (deterministic order)."""
    if failed is None:
        failed = not _passed(rec)
    hits: list[str] = []
    extracted = _extracted_text(rec)
    if extracted is not None and has_special_token_leak(extracted):
        hits.append("special_token_leak")
    if is_empty_code_extraction(rec):
        hits.append("empty_code_extraction")
    if is_truncated(rec):
        hits.append("truncation")
    if is_premature_nothink(rec):
        hits.append("premature_nothink")
    if is_ultra_short_cot(rec):
        hits.append("ultra_short_cot")
    if is_repetition_loop(rec):
        hits.append("repetition_4gram_loop")
    if is_syntax_error(rec):
        hits.append("syntax_error")
    if failed and not hits:
        hits.append("logic_or_runtime_fail")
    return hits


def primary_detector(hits: list[str]) -> str:
    """First hit in registry order (harness detectors take precedence)."""
    for det in DETECTOR_ORDER:
        if det in hits:
            return det
    return "logic_or_runtime_fail"


def primary_category(hits: list[str] | str) -> str:
    det = primary_detector(hits) if isinstance(hits, list) else hits
    return DETECTOR_BY_ID[det]["category"]


# --------------------------------------------------------------------------- #
# Exact two-sided Fisher test
# --------------------------------------------------------------------------- #
def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a,b],[c,d]].

    Uses integer combinatorial weights (math.comb) so the result has no
    floating-point accumulation error in the tail comparison. The p-value is
    the sum of probabilities of all tables with probability <= that observed.
    """
    for v in (a, b, c, d):
        if v < 0:
            raise ValueError("fisher_exact_two_sided requires non-negative counts")
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0
    denom = math.comb(total, col1)
    if denom == 0:
        return 1.0

    def weight(x: int) -> int:
        return math.comb(row1, x) * math.comb(row2, col1 - x)

    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    observed = weight(a)
    tail = 0
    for x in range(lo, hi + 1):
        w = weight(x)
        if w <= observed:
            tail += w
    return min(1.0, tail / denom)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _median(xs: list[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def _round(x: float | None, ndigits: int = 3) -> float | None:
    return round(x, ndigits) if x is not None else None


def _efficiency(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group, subset in (
        ("passed", [r for r in records if _passed(r)]),
        ("failed", [r for r in records if not _passed(r)]),
    ):
        cot = [float(v) for r in subset if (v := _n_cot(r)) is not None]
        tot = [float(v) for r in subset if (v := _n_total(r)) is not None]
        out[group] = {
            "n": len(subset),
            "n_cot_tokens_mean": _round(_mean(cot)),
            "n_cot_tokens_median": _round(_median(cot)),
            "n_total_tokens_mean": _round(_mean(tot)),
            "n_total_tokens_median": _round(_median(tot)),
            "n_with_cot_tokens": len(cot),
            "n_with_total_tokens": len(tot),
        }
    return out


def _fisher_not_think_vs_passed(records: list[dict[str, Any]]) -> dict[str, Any]:
    nothink_pass = nothink_fail = think_pass = think_fail = 0
    for rec in records:
        nothink = is_premature_nothink(rec)
        passed = _passed(rec)
        if nothink:
            if passed:
                nothink_pass += 1
            else:
                nothink_fail += 1
        else:
            if passed:
                think_pass += 1
            else:
                think_fail += 1
    nothink_n = nothink_pass + nothink_fail
    think_n = think_pass + think_fail
    p = fisher_exact_two_sided(nothink_pass, nothink_fail, think_pass, think_fail)
    return {
        "table": [[nothink_pass, nothink_fail], [think_pass, think_fail]],
        "nothink_pass_rate": (nothink_pass / nothink_n) if nothink_n else None,
        "think_pass_rate": (think_pass / think_n) if think_n else None,
        "n_nothink": nothink_n,
        "n_think": think_n,
        "p_value": p,
    }


def analyze_records(records: list[dict[str, Any]], label: str, source: str) -> dict[str, Any]:
    n = len(records)
    passed_records = [r for r in records if _passed(r)]
    failed_records = [r for r in records if not _passed(r)]
    n_pass = len(passed_records)
    n_fail = len(failed_records)

    # Per-rollout detections (all rollouts), and per-failure hits.
    fail_hits: list[list[str]] = []
    fail_ids: list[str] = []
    for idx, rec in enumerate(records):
        if _passed(rec):
            continue
        hits = detect_rollout(rec, failed=True)
        fail_hits.append(hits)
        fail_ids.append(_task_id(rec, idx))

    # Top-down taxonomy: primary detector (mutually exclusive buckets).
    primary_counts = {det: 0 for det in DETECTOR_ORDER}
    for hits in fail_hits:
        primary_counts[primary_detector(hits)] += 1
    category_counts = {HARNESS_CATEGORY: 0, MODEL_CATEGORY: 0}
    for det, cnt in primary_counts.items():
        category_counts[DETECTOR_BY_ID[det]["category"]] += cnt

    # Detector cards: multi-label coverage over failures, plus pass/fail split
    # for Fisher test (detector present vs absent across ALL rollouts).
    detector_stats: list[dict[str, Any]] = []
    for det in DETECTOR_ORDER:
        fail_cover = 0
        example_task_ids: list[str] = []
        present_pass = present_fail = absent_pass = absent_fail = 0
        for idx, rec in enumerate(records):
            passed = _passed(rec)
            hits = detect_rollout(rec, failed=not passed)
            present = det in hits
            if present:
                if passed:
                    present_pass += 1
                else:
                    present_fail += 1
            else:
                if passed:
                    absent_pass += 1
                else:
                    absent_fail += 1
            if not passed and present:
                fail_cover += 1
                if len(example_task_ids) < 5:
                    example_task_ids.append(_task_id(rec, idx))
        present_n = present_pass + present_fail
        absent_n = absent_pass + absent_fail
        p = fisher_exact_two_sided(present_pass, present_fail, absent_pass, absent_fail)
        detector_stats.append({
            "id": det,
            "category": DETECTOR_BY_ID[det]["category"],
            "mechanism": DETECTOR_BY_ID[det]["mechanism"],
            "intervention": DETECTOR_BY_ID[det]["intervention"],
            "failure_count": fail_cover,
            "failure_coverage_pct": (100.0 * fail_cover / n_fail) if n_fail else 0.0,
            "primary_failure_count": primary_counts[det],
            "present_n": present_n,
            "present_pass_rate": (present_pass / present_n) if present_n else None,
            "absent_n": absent_n,
            "absent_pass_rate": (absent_pass / absent_n) if absent_n else None,
            "pass_rate_split": {
                "present_pass": present_pass,
                "present_fail": present_fail,
                "absent_pass": absent_pass,
                "absent_fail": absent_fail,
            },
            "fisher_p_value": p,
            "example_task_ids": example_task_ids,
        })

    nothink_stats = _fisher_not_think_vs_passed(records)
    efficiency = _efficiency(records)

    return {
        "label": label,
        "source": source,
        "n": n,
        "n_passed": n_pass,
        "n_failed": n_fail,
        "pass_rate": (n_pass / n) if n else None,
        "categories": {
            HARNESS_CATEGORY: {
                "count": category_counts[HARNESS_CATEGORY],
                "pct_of_failures": (100.0 * category_counts[HARNESS_CATEGORY] / n_fail) if n_fail else 0.0,
            },
            MODEL_CATEGORY: {
                "count": category_counts[MODEL_CATEGORY],
                "pct_of_failures": (100.0 * category_counts[MODEL_CATEGORY] / n_fail) if n_fail else 0.0,
            },
        },
        "detectors_primary": [
            {
                "id": det,
                "category": DETECTOR_BY_ID[det]["category"],
                "count": primary_counts[det],
                "pct_of_failures": (100.0 * primary_counts[det] / n_fail) if n_fail else 0.0,
            }
            for det in DETECTOR_ORDER
        ],
        "detectors_multilabel": detector_stats,
        "efficiency": efficiency,
        "premature_nothink_vs_passed": nothink_stats,
    }


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def _fmt_rate(num: int, den: int) -> str:
    if den <= 0:
        return "n/a"
    return f"{num / den:.4f} ({num}/{den})"


def _fmt_pct(x: float) -> str:
    return f"{x:.1f}%"


def _fmt_num(x: float | None) -> str:
    if x is None:
        return "n/a"
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}"
    return f"{x:,.1f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def render_markdown(results: list[dict[str, Any]], inputs: list[str]) -> str:
    lines: list[str] = []
    lines.append("# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17")
    lines.append("")
    lines.append("**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in")
    lines.append("`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,")
    lines.append("Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.")
    lines.append("Harness detectors take precedence over model masks in the primary taxonomy.")
    lines.append("Detector coverage on Failure Cards is multi-label over failed rollouts.")
    lines.append("")
    lines.append("Inputs:")
    for r in results:
        lines.append(f"- `{r['source']}` (label `{r['label']}`, n={r['n']})")
    lines.append("")

    # Overall cross-input headline table
    lines.append("## 0. Headline across inputs")
    lines.append("")
    lines.append("| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
    for r in results:
        ns = r["premature_nothink_vs_passed"]
        lines.append(
            "| {lbl} | {n} | {pr} | {nf} | {h} ({hp}) | {m} ({mp}) | {np_}/{nn} vs {tp}/{tn} | {p} |".format(
                lbl=r["label"],
                n=r["n"],
                pr=_fmt_rate(r["n_passed"], r["n"]),
                nf=r["n_failed"],
                h=r["categories"][HARNESS_CATEGORY]["count"],
                hp=_fmt_pct(r["categories"][HARNESS_CATEGORY]["pct_of_failures"]),
                m=r["categories"][MODEL_CATEGORY]["count"],
                mp=_fmt_pct(r["categories"][MODEL_CATEGORY]["pct_of_failures"]),
                np_=ns["table"][0][0],
                nn=ns["n_nothink"],
                tp=ns["table"][1][0],
                tn=ns["n_think"],
                p=_fmt_p(ns["p_value"]),
            )
        )
    lines.append("")

    for r in results:
        label = r["label"]
        lines.append(f"## {label} — `{r['source']}`")
        lines.append("")
        lines.append(f"- Rollouts: **{r['n']}** | passed: **{r['n_passed']}** | failed: **{r['n_failed']}** | pass@1: **{_fmt_rate(r['n_passed'], r['n'])}**")
        lines.append("")

        # 1. Top-down taxonomy
        lines.append(f"### {label}.1 Top-down failure taxonomy (primary, mutually exclusive)")
        lines.append("")
        lines.append("| Category | Failures | % of failures |")
        lines.append("|---|---:|---:|")
        for cat in (HARNESS_CATEGORY, MODEL_CATEGORY):
            info = r["categories"][cat]
            lines.append(f"| `{cat}` | {info['count']} | {_fmt_pct(info['pct_of_failures'])} |")
        lines.append(f"| **Total** | **{r['n_failed']}** | **100.0%** |" if r["n_failed"] else "| **Total** | **0** | **n/a** |")
        lines.append("")
        lines.append("| Detector | Category | Failures | % of failures |")
        lines.append("|---|---|---:|---:|")
        for d in r["detectors_primary"]:
            lines.append(f"| `{d['id']}` | `{d['category']}` | {d['count']} | {_fmt_pct(d['pct_of_failures'])} |")
        lines.append("")

        # 2. Efficiency analysis
        eff = r["efficiency"]
        lines.append(f"### {label}.2 Efficiency analysis (Pass vs Fail)")
        lines.append("")
        lines.append("| Group | n | CoT mean | CoT median | Total mean | Total median |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for group in ("passed", "failed"):
            e = eff[group]
            lines.append(
                f"| {group} | {e['n']} | {_fmt_num(e['n_cot_tokens_mean'])} | {_fmt_num(e['n_cot_tokens_median'])} | "
                f"{_fmt_num(e['n_total_tokens_mean'])} | {_fmt_num(e['n_total_tokens_median'])} |"
            )
        lines.append("")
        ns = r["premature_nothink_vs_passed"]
        lines.append(
            "Exact two-sided Fisher test — `premature_nothink` vs `passed`: "
            f"table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = "
            f"[[{ns['table'][0][0]}, {ns['table'][0][1]}], [{ns['table'][1][0]}, {ns['table'][1][1]}]], "
            f"nothink pass-rate {_fmt_rate(ns['table'][0][0], ns['n_nothink'])} vs think pass-rate "
            f"{_fmt_rate(ns['table'][1][0], ns['n_think'])}, **p = {_fmt_p(ns['p_value'])}**."
        )
        lines.append("")

        # 3. Failure Cards
        lines.append(f"### {label}.3 Failure Cards")
        lines.append("")
        for d in r["detectors_multilabel"]:
            pres_n = d["present_n"]
            abs_n = d["absent_n"]
            lines.append(f"#### `{d['id']}` ({d['category']})")
            lines.append("")
            lines.append(f"- **Mechanism:** {d['mechanism']}")
            lines.append(
                f"- **Coverage of failures:** {_fmt_pct(d['failure_coverage_pct'])} "
                f"({d['failure_count']}/{r['n_failed']} failed rollouts; primary bucket: {d['primary_failure_count']})"
            )
            lines.append(
                f"- **Pass-rate split:** present {_fmt_rate(d['pass_rate_split']['present_pass'], pres_n)} vs "
                f"absent {_fmt_rate(d['pass_rate_split']['absent_pass'], abs_n)} — "
                f"Fisher p = {_fmt_p(d['fisher_p_value'])}"
            )
            examples = ", ".join(f"`{tid}`" for tid in d["example_task_ids"]) if d["example_task_ids"] else "none"
            lines.append(f"- **Example task_ids (failed):** {examples}")
            lines.append(f"- **Recommended intervention:** {d['intervention']}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# I/O + CLI
# --------------------------------------------------------------------------- #
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object, got {type(obj).__name__}")
            records.append(obj)
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministic 0-CU Automated Failure Analysis (AutoFA-style) for Dory eval JSONLs.",
    )
    p.add_argument("--inputs", nargs="+", required=True, help="one or more eval JSONL files")
    p.add_argument("--labels", nargs="+", required=True, help="label per input file (same order)")
    p.add_argument("--output-md", default=None, help="write Markdown report to this path")
    p.add_argument("--output-json", default=None, help="write structured JSON summary to this path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if len(args.inputs) != len(args.labels):
        raise SystemExit(
            f"[autofa] --inputs ({len(args.inputs)}) and --labels ({len(args.labels)}) must have the same length"
        )
    results: list[dict[str, Any]] = []
    for label, raw_path in zip(args.labels, args.inputs):
        path = Path(raw_path)
        if not path.is_file():
            raise SystemExit(f"[autofa] input not found: {path}")
        records = load_jsonl(path)
        results.append(analyze_records(records, label, str(raw_path)))
    md = render_markdown(results, list(args.inputs))
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"inputs": list(args.inputs), "results": results}, indent=2), encoding="utf-8")
    if not args.output_md and not args.output_json:
        sys.stdout.write(md)
    else:
        for r in results:
            print(
                f"[autofa] {r['label']}: n={r['n']} pass={r['n_passed']} fail={r['n_failed']} "
                f"harness={r['categories'][HARNESS_CATEGORY]['count']} "
                f"model={r['categories'][MODEL_CATEGORY]['count']} "
                f"fisher_p={r['premature_nothink_vs_passed']['p_value']:.3g}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
