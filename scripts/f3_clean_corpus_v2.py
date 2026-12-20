#!/usr/bin/env python3
"""Phase F3 v2 clean structural-telegraphic dataset (CPU-only, 0 CU).

Transforms data/f3/f3_structural_noempty_260.jsonl into
data/f3/f3_structural_clean_260.jsonl by deterministic cleaning only:

  1. Fenced-code leaks: removes true line-start fenced blocks, same-line
     closed inline fences, line-start fence-mention lines, and any remaining
     unclosed inline ``` tokens (the noempty corpus's 30 leaks are all inline
     mentions such as "wrapped in ```python ...", which the v1 builder's
     closed-pair-only regex missed). Prose after an unclosed mention is kept.
  2. Hesitation/filler phrases flagged by lib/f3_dsl.py are deleted longest-
     first (never translated), iterated until validate reports zero hits.
  3. Core-section completion WITHOUT fabricating reasoning: missing
     spec:/ALGO:/chk: sections are filled by MOVING existing sentences/units
     from donor sections (unlabeled/step/edge/case or surplus sentences of a
     core section; clause-split, then copy, only as last-resort guards).
     Sections are then emitted in canonical F3 order, one line per section.

Safety guards (abort, write nothing, on violation):
  - all 260 rows preserved; `answer` bit-identical 260/260;
  - 0 empty-CoT rows (a non-empty cot is never collapsed to empty);
  - every output row passes lib/f3_dsl.py::validate_f3_trace (ok=True).

Token counts are exact: Dory tokenizer.json from the HF cache (same loader as
scripts/build_f3_structural_sft.py), encode_batch(add_special_tokens=False).
Only `cot` (+ n_cot_tokens/n_total_tokens, updated to measured values) changes.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "f3" / "f3_structural_noempty_260.jsonl"
DEFAULT_OUT = ROOT / "data" / "f3" / "f3_structural_clean_260.jsonl"
DEFAULT_STATS = ROOT / "data" / "f3" / "stats_f3_clean.json"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
MIN_COT_TOKENS = 24

_spec = importlib.util.spec_from_file_location("f3_dsl", ROOT / "lib" / "f3_dsl.py")
f3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f3)

CANON_MARKER = {
    "spec": "spec:", "goal": "goal:", "inv": "inv:", "algo": "ALGO:",
    "edge": "edge:", "case": "CASE:", "chk": "chk:", "step": "step:",
}
CANON_ORDER = ["spec", "goal", "inv", "algo", "edge", "case", "chk", "step", "unlabeled"]
_MARKER_RE = re.compile(
    r"^\s*(spec|goal|inv|ALGO|algo|edge|CASE|case|chk|step)\s*:\s*(.*?)\s*$", re.IGNORECASE
)
CHK_LIKE_RE = re.compile(
    r"\b(verify|check|example|sample|test|ensure|edge case|empty|n\s*=\s*1|n\s*=\s*0)\b", re.IGNORECASE
)

counters: collections.Counter = collections.Counter()


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_tokenizer():
    """Dory tokenizer, same sources as build_f3_structural_sft.py."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        die("`tokenizers` package not installed; cannot measure Dory token counts. pip install tokenizers")
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = cache_root / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16" / "snapshots"
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if candidates:
        return Tokenizer.from_file(str(candidates[0])), str(candidates[0])
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
    except Exception as e:  # noqa: BLE001
        die(f"Dory tokenizer.json unavailable (cache miss, download failed: {type(e).__name__}: {e})")
    return Tokenizer.from_file(str(p)), str(p)


# --- step 1: fenced-code leaks ------------------------------------------------

_TRUE_BLOCK_RE = re.compile(
    r"^[ \t]*```[A-Za-z0-9_-]*[ \t]*\n.*?^[ \t]*```[^\n]*$", re.MULTILINE | re.DOTALL
)
_SAME_LINE_PAIR_RE = re.compile(r"```[^\n`]*?```")
_INLINE_TOKEN_RE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*(?:\.\.\.|…)?")


def remove_fences(text: str) -> str:
    before_occ = text.count("```")
    if not before_occ:
        return text
    # (a) true multi-line blocks: opening line is exactly ```lang, closing line-start fence.
    text, n = _TRUE_BLOCK_RE.subn("", text)
    counters["true_fenced_blocks_removed"] += n
    # (b) same-line closed inline pairs (never pair across paragraphs/lines,
    #     which would swallow the prose between two separate mentions).
    text, n = _SAME_LINE_PAIR_RE.subn("", text)
    counters["inline_fence_pairs_removed"] += n
    # (c) per remaining occurrence: line-start mention -> drop the whole line;
    #     inline unclosed mention -> drop only the ```lang token (+ ellipsis).
    out_lines: list[str] = []
    for line in text.splitlines():
        if "```" not in line:
            out_lines.append(line)
            continue
        if line.strip().startswith("```"):
            counters["linestart_fence_lines_removed"] += 1
            continue
        line, n = _INLINE_TOKEN_RE.subn("", line)
        counters["inline_fence_tokens_removed"] += n
        out_lines.append(line)
    text = "\n".join(out_lines)
    # (d) belt-and-braces: any straggler triple backticks.
    if "```" in text:
        text, n = re.subn(r"```[A-Za-z0-9_-]*", "", text)
        counters["straggler_fence_tokens_removed"] += n
    counters["fence_occurrences_removed"] += before_occ - text.count("```")
    return text


# --- step 2: hesitation / filler ----------------------------------------------

def remove_hesitation(text: str) -> str:
    for _ in range(4):
        hits_before = sum(f3.parse_f3_cot(text)["hesitation_detail"].values())
        if not hits_before:
            break
        text, n = f3._HESITATION_RE.subn("", text)
        counters["hesitation_phrases_removed"] += n
        # tidy punctuation/space left by deletions; drop punct-only lines.
        kept: list[str] = []
        for line in text.splitlines():
            line = re.sub(r"[ \t]{2,}", " ", line)
            line = re.sub(r"\s+([,.;:])", r"\1", line)
            line = re.sub(r"^(\s*(?:spec|goal|inv|ALGO|algo|edge|CASE|case|chk|step)\s*:)\s*[,;]\s*", r"\1 ", line, flags=re.IGNORECASE)
            line = re.sub(r"^\s*[,;:]\s*", "", line)
            if line.strip() and not re.search(r"[A-Za-z0-9]", line):
                continue
            kept.append(line.rstrip())
        text = "\n".join(kept)
    return text


# --- step 3: segmentation + core completion by moving existing units -----------

def split_units(line: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", line.strip())
    return [p.strip() for p in parts if p.strip() and re.search(r"[A-Za-z0-9]", p)]


def segment(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {k: [] for k in f3.ALL_SECTION_KEYS}
    current = "unlabeled"
    for raw in text.splitlines():
        line = raw.strip()
        if not line or not re.search(r"[A-Za-z0-9]", line):
            continue
        m = _MARKER_RE.match(raw)
        if m:
            current = m.group(1).lower()
            content = m.group(2).strip()
        else:
            content = line
        if content:
            sections[current].extend(split_units(content))
    return sections


def _clause_split(unit: str) -> tuple[str, str] | None:
    parts = [p.strip() for p in unit.split(";") if len(p.split()) >= 2]
    if len(parts) >= 2:
        return parts[0], "; ".join(parts[1:])
    return None


def _take(sections: dict[str, list[str]], key: str, where: str) -> str | None:
    """Pop first/last unit from a donor section, expanding sentences if needed."""
    units = sections.get(key) or []
    if len(units) < 2:
        return None
    return units.pop(0 if where == "first" else -1)


def _take_or_split(sections, key, where, keep_first: bool) -> str | None:
    unit = _take(sections, key, where)
    if unit is not None:
        return unit
    units = sections.get(key) or []
    if len(units) == 1:
        cs = _clause_split(units[0])
        if cs:
            counters["core_clause_splits"] += 1
            sections[key] = [cs[0] if keep_first else cs[1]]
            return cs[1] if keep_first else cs[0]
    return None


def _move_whole_if_single(sections, key) -> str | None:
    units = sections.get(key) or []
    if len(units) == 1:
        return units.pop(0)
    return None


def fill_core(sections: dict[str, list[str]], needed: str) -> bool:
    """Move existing content into `needed`; never invents new text."""
    if needed == "spec":
        u = _take(sections, "unlabeled", "first") or _move_whole_if_single(sections, "unlabeled")
        if u is None:
            u = _take_or_split(sections, "algo", "first", keep_first=False)
        if u is None:
            for donor in ("inv", "goal", "edge", "case", "chk", "step"):
                u = _take(sections, donor, "first") or _move_whole_if_single(sections, donor)
                if u is not None:
                    break
    elif needed == "algo":
        u = _take(sections, "unlabeled", "first") or _move_whole_if_single(sections, "unlabeled")
        if u is None:
            for donor in ("edge", "case", "step", "inv", "goal"):
                u = _take(sections, donor, "first") or _move_whole_if_single(sections, donor)
                if u is not None:
                    break
        if u is None:
            u = _take_or_split(sections, "spec", "last", keep_first=True)
        if u is None:
            u = _take_or_split(sections, "chk", "first", keep_first=False)
    else:  # chk
        # prefer a check-like unit (last occurring) in a non-core donor section.
        u = None
        for donor in ("step", "unlabeled", "edge", "case"):
            units = sections.get(donor) or []
            for idx in range(len(units) - 1, -1, -1):
                if CHK_LIKE_RE.search(units[idx]) and len(units) > 1:
                    u = units.pop(idx)
                    break
            if u is not None:
                break
        if u is None:
            for donor in ("step", "unlabeled", "edge", "case"):
                u = _take(sections, donor, "last") or _move_whole_if_single(sections, donor)
                if u is not None:
                    break
        if u is None:
            u = _take_or_split(sections, "algo", "last", keep_first=True)
        if u is None:
            u = _take_or_split(sections, "spec", "last", keep_first=True)
    if u is None:
        # last resort: copy (do not move) a surplus unit so the donor keeps its content.
        for donor in CANON_ORDER:
            if donor != needed and sections.get(donor):
                u = sections[donor][0]
                counters["core_copied_units"] += 1
                break
    if u is None:
        return False
    sections[needed] = [u]
    counters[f"core_filled_{needed}"] += 1
    return True


def clean_cot(cot: str) -> str:
    text = str(cot or "")
    text = f3._strip_think(text)
    text = remove_fences(text)
    text = remove_hesitation(text)
    sections = segment(text)
    total_units = sum(len(v) for v in sections.values())
    if total_units == 0:
        # salvage: original minus fence tokens + hesitation phrases only.
        salv = remove_hesitation(remove_fences(str(cot or "")))
        sections = segment(salv)
        total_units = sum(len(v) for v in sections.values())
        if total_units == 0:
            die("a non-empty cot collapsed to empty after cleaning; nothing written")
        counters["salvage_rows"] += 1
    for needed in f3.CORE_SECTIONS:  # spec, algo, chk
        if not sections.get(needed) and not fill_core(sections, needed):
            die(f"could not complete core section {needed!r} for a row; nothing written")
    lines: list[str] = []
    for key in CANON_ORDER:
        units = [re.sub(r"\s+", " ", u).strip() for u in sections.get(key) or []]
        units = [u for u in units if re.search(r"[A-Za-z0-9]", u)]
        if not units:
            continue
        joined = " ".join(units)
        lines.append(f"{CANON_MARKER[key]} {joined}" if key != "unlabeled" else joined)
    return "\n".join(lines)


def dist_stats(vals: list[int]) -> dict:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0, "min": 0, "max": 0, "total": 0}
    s = sorted(vals)
    k = (len(s) - 1) * 0.95
    f_, c_ = math.floor(k), math.ceil(k)
    p95 = float(s[int(k)]) if f_ == c_ else float(s[f_] + (s[c_] - s[f_]) * (k - f_))
    return {"mean": round(statistics.mean(s), 1), "median": statistics.median(s),
            "p95": round(p95, 1), "min": int(s[0]), "max": int(s[-1]), "total": int(sum(s))}


def compliance(rows: list[dict]) -> dict:
    verdicts = [f3.validate_f3_trace(r.get("cot"), r.get("answer")) for r in rows]
    issues = collections.Counter()
    for v in verdicts:
        for i in v["issues"]:
            issues[i.split(":")[0]] += 1
    parsed = [f3.parse_f3_cot(r.get("cot") or "") for r in rows]
    return {
        "ok_rows": sum(1 for v in verdicts if v["ok"]),
        "ok_pct": round(100.0 * sum(1 for v in verdicts if v["ok"]) / max(1, len(rows)), 2),
        "issue_rows": dict(sorted(issues.items())),
        "fenced_rows": sum(1 for p in parsed if p["metrics"]["fenced_code_blocks"] > 0),
        "fence_occurrences": sum((r.get("cot") or "").count("```") for r in rows),
        "hesitation_rows": sum(1 for p in parsed if p["metrics"]["hesitation_hits"] > 0),
        "hesitation_hits": sum(p["metrics"]["hesitation_hits"] for p in parsed),
        "empty_cot_rows": sum(1 for p in parsed if p["metrics"]["empty_cot"]),
        "missing_core_rows": sum(1 for v in verdicts if any(i.startswith("missing_core_sections") for i in v["issues"])),
        "mean_section_coverage_nonempty": round(
            statistics.mean([p["metrics"]["section_coverage"] for p in parsed if not p["metrics"]["empty_cot"]]) if rows else 0.0, 4),
    }, verdicts


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase F3 v2 clean corpus builder (CPU-only).")
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--stats", default=str(DEFAULT_STATS))
    args = ap.parse_args()
    in_path, out_path, stats_path = Path(args.input), Path(args.output), Path(args.stats)
    if not in_path.is_file():
        die(f"input not found: {in_path}")
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != 260:
        die(f"expected 260 input rows, got {len(rows)}; nothing written")

    tok, tok_src = load_tokenizer()
    before_comp, _ = compliance(rows)
    before_ids = tok.encode_batch([str(r.get("cot") or "") for r in rows], add_special_tokens=False)
    before_counts = [len(e.ids) for e in before_ids]

    new_cots: list[str] = []
    for row in rows:
        if not str(row.get("cot") or "").strip():
            die("input row has empty cot (expected the noempty 260 corpus); nothing written")
        new_cots.append(clean_cot(str(row["cot"])))

    after_ids = tok.encode_batch(new_cots, add_special_tokens=False)
    after_counts = [len(e.ids) for e in after_ids]

    out_rows: list[dict] = []
    for i, row in enumerate(rows):
        nr = dict(row)
        nr["cot"] = new_cots[i]
        if row.get("n_cot_tokens") is not None:
            nr["n_cot_tokens"] = after_counts[i]
        try:
            if row.get("n_total_tokens") is not None:
                nr["n_total_tokens"] = int(row["n_total_tokens"]) - (before_counts[i] - after_counts[i])
        except (TypeError, ValueError):
            pass
        out_rows.append(nr)

    # --- safety guards -------------------------------------------------------
    answer_identical = sum(1 for a, b in zip(rows, out_rows) if str(a.get("answer") or "") == str(b.get("answer") or "")
                           and (a.get("answer") or "") == (b.get("answer") or ""))
    # strict bit-identity on the raw values:
    answer_identical = sum(1 for a, b in zip(rows, out_rows) if a.get("answer") == b.get("answer"))
    empty_out = sum(1 for r in out_rows if not str(r.get("cot") or "").strip())
    after_comp, after_verdicts = compliance(out_rows)
    below_min = sum(1 for a, b in zip(rows, out_rows) if str(a.get("cot") or "").strip() and not str(b.get("cot") or "").strip())
    if answer_identical != 260:
        die(f"safety guard violated: answers bit-identical {answer_identical}/260; nothing written")
    if empty_out or below_min:
        die(f"safety guard violated: empty_out={empty_out} collapsed={below_min}; nothing written")
    if after_comp["ok_rows"] != 260:
        bad = [(i, v["issues"]) for i, v in enumerate(after_verdicts) if not v["ok"]][:5]
        die(f"safety guard violated: post-clean validate ok {after_comp['ok_rows']}/260, e.g. {bad}; nothing written")

    # --- write ---------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tb, ta = sum(before_counts), sum(after_counts)
    stats = {
        "phase": "F3-v2-clean",
        "builder": "scripts/f3_clean_corpus_v2.py",
        "input": str(in_path),
        "output": str(out_path),
        "tokenizer": tok_src,
        "n_rows_in": len(rows),
        "n_rows_out": len(out_rows),
        "answer_bit_identical_rows": answer_identical,
        "empty_cot_rows_in": before_comp["empty_cot_rows"],
        "empty_cot_rows_out": empty_out,
        "collapsed_to_empty": below_min,
        "min_cot_tokens_guard_note": MIN_COT_TOKENS,
        "rows_below_24_tokens_out": sum(1 for c in after_counts if c < MIN_COT_TOKENS),
        "compliance_before": before_comp,
        "compliance_after": after_comp,
        "before_tokens": dist_stats(before_counts),
        "after_tokens": dist_stats(after_counts),
        "total_tokens_before": tb,
        "total_tokens_after": ta,
        "reduction_tokens": tb - ta,
        "reduction_pct_vs_input_260": round(100.0 * (tb - ta) / tb, 2) if tb else 0.0,
        "cleaning_counters": dict(sorted(counters.items())),
        "notes": [
            "input is the 260 non-empty traces of data/f3/f3_structural_noempty_260.jsonl (338-corpus minus 78 empty-cot rows)",
            "fence leaks are inline mentions (```python ...), removed per f3_clean_corpus_v2.remove_fences; prose after unclosed mentions kept",
            "hesitation phrases deleted per lib/f3_dsl.py _HESITATION_RE, longest-match first",
            "missing spec/ALGO/chk filled only by moving/clause-splitting existing sentences (see cleaning_counters); no new reasoning text invented",
            "answer bit-identical; only cot (+n_cot_tokens/n_total_tokens) rewritten; token counts exact under Dory tokenizer.json",
        ],
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[f3-clean] rows {len(out_rows)}/260 | answers bit-identical {answer_identical}/260 | empty-cot out {empty_out}")
    print(f"[f3-clean] validate_f3_trace ok before={before_comp['ok_rows']}/260 after={after_comp['ok_rows']}/260")
    print(f"[f3-clean] fences occ before={before_comp['fence_occurrences']} after={after_comp['fence_occurrences']} | hesitation hits before={before_comp['hesitation_hits']} after={after_comp['hesitation_hits']}")
    print(f"[f3-clean] Dory cot tokens before={tb} after={ta} reduction={stats['reduction_pct_vs_input_260']}%")
    print(f"[f3-clean] wrote {out_path}")
    print(f"[f3-clean] wrote {stats_path}")


if __name__ == "__main__":
    main()
