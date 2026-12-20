#!/usr/bin/env python3
"""Merge + integrity-verify + statistically report the 4 Fathom-Code F3 shards.

Reads the F1a source of truth (``data/f1a/short_cot_sft_339.jsonl``) and the
distilled shards (``data/f3/fathom_code_shards/shard_{0..3}.jsonl``), then:

  1. STRICT integrity checks (nothing is written unless ALL pass):
       - exact row count == source; zero missing, zero duplicate task_ids
       - ``answer`` bit-for-bit identical to the source on every row
       - zero empty CoTs (``cot.strip()`` non-empty on 100% of rows)
       - zero fenced code blocks (```` ``` ````) leaked inside ``cot``
       - ``n_cot_tokens`` recounted exactly with Dory's local tokenizer.json
       - every merged row is accepted by the F1b SFT schema preflight
         (``scripts/f1b_sft_lora_colab.py::_row_to_messages``)
  2. Exact before-vs-after Dory token statistics: total, mean, median, p90,
     max, reduction % overall and on the originally-non-empty rows, plus the
     share of rows fitting a 1024-token sliding window, before vs after.
  3. Writes the merged JSONL, a JSON stats file and a Markdown report.

Token counts use Dory's real tokenizer.json only (no weights), loaded with the
same HF-cache-first pattern as ``scripts/f3_tokenizer_audit.py``:
``encode_batch(texts, add_special_tokens=False)``.

CPU-only, 0 CU. ``--check-only`` validates and reports without writing.

Usage:
    python scripts/merge_validate_fathom_code.py
    python scripts/merge_validate_fathom_code.py --check-only
    python scripts/merge_validate_fathom_code.py --source S --shards-dir D \
        --tokenizer-json tok.json --out-jsonl O --out-stats O.json --out-md O.md
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_SHARDS_DIR = ROOT / "data" / "f3" / "fathom_code_shards"
DEFAULT_OUT_JSONL = ROOT / "data" / "f3" / "fathom_code_sft_338.jsonl"
DEFAULT_OUT_STATS = ROOT / "data" / "f3" / "stats_fathom_code.json"
DEFAULT_OUT_MD = ROOT / "docs" / "f3" / "FATHOM_CODE_DATASET_REPORT_2026-12-20.md"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DATE = "2026-12-20"
SLIDING_WINDOW = 1024
DEFAULT_EXPECT_SHARDS = 4
FENCE_RE = re.compile(r"```")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ errors
class ValidationError(RuntimeError):
    """Strict integrity verification failed; nothing may be written."""


class TokenizerUnavailable(RuntimeError):
    """Dory tokenizer.json could neither be found locally nor downloaded."""


# ------------------------------------------------------------------ io
def iter_jsonl(path: Path) -> Iterable[tuple[int, Any]]:
    """Yield (1-based line number, parsed JSON) for every non-blank line."""
    with path.open(encoding="utf-8") as fh:
        for ln_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield ln_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{path}:{ln_no}: invalid JSON: {exc}") from exc


def read_jsonl(path: Path) -> list[Any]:
    return [row for _, row in iter_jsonl(path)]


# ------------------------------------------------------------------ tokenizer
def load_tokenizer(tokenizer_json: str | Path | None = None):
    """Return (Tokenizer, source_description).

    Same HF-cache-first loader pattern as scripts/f3_tokenizer_audit.py. An
    explicit ``tokenizer_json`` path (used by the unit tests) wins.
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise TokenizerUnavailable(
            "`tokenizers` package not installed; cannot measure Dory token counts. "
            "Install with: pip install tokenizers"
        ) from exc

    if tokenizer_json is not None:
        p = Path(tokenizer_json)
        if not p.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {p}")
        return Tokenizer.from_file(str(p)), str(p)

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = cache_root / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16" / "snapshots"
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if candidates:
        p = candidates[0]
        return Tokenizer.from_file(str(p)), str(p)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise TokenizerUnavailable(
            "tokenizer.json not in the HF cache and `huggingface_hub` is not installed."
        ) from exc
    try:
        p_tok = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
    except Exception as exc:
        raise TokenizerUnavailable(
            f"download of tokenizer.json from {REPO_ID} failed: {type(exc).__name__}: {exc}"
        ) from exc
    return Tokenizer.from_file(str(p_tok)), str(p_tok)


def count_tokens(tok: Any, texts: list[str]) -> list[int]:
    """Exact Dory token counts, standalone (no special tokens)."""
    return [len(enc.ids) for enc in tok.encode_batch(texts, add_special_tokens=False)]


# ------------------------------------------------------------------ stats
def percentile(sorted_vals: list[int], q: float) -> float:
    """Linear-interpolation percentile (same definition as the F3 audit)."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def dist_stats(vals: list[int], window: int = SLIDING_WINDOW) -> dict[str, Any]:
    if not vals:
        return {
            "n": 0,
            "total": 0,
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "max": 0,
            "min": 0,
            "window": window,
            "n_fit_window": 0,
            "fit_window_pct": 0.0,
        }
    s = sorted(vals)
    n_fit = sum(1 for v in vals if v <= window)
    return {
        "n": len(vals),
        "total": int(sum(vals)),
        "mean": round(statistics.fmean(vals), 2),
        "median": round(percentile(s, 0.5), 2),
        "p90": round(percentile(s, 0.9), 2),
        "max": int(s[-1]),
        "min": int(s[0]),
        "window": window,
        "n_fit_window": n_fit,
        "fit_window_pct": round(100.0 * n_fit / len(vals), 2),
    }


def reduction_pct(before: list[int], after: list[int]) -> float:
    tb, ta = sum(before), sum(after)
    return round(100.0 * (tb - ta) / tb, 2) if tb else 0.0


# ------------------------------------------------------------------ schema
def sft_schema_ok(row: dict) -> tuple[bool, str]:
    """Mirror scripts/f1b_sft_lora_colab.py::_row_to_messages acceptance rules."""
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        if not all(isinstance(m, dict) for m in msgs):
            return False, "`messages` contains a non-dict entry"
        if msgs[-1].get("role") != "assistant":
            return False, "`messages` does not end with an assistant turn"
        return True, "messages"
    if row.get("prompt") is not None and row.get("completion") is not None:
        return True, "prompt/completion"
    user = row.get("user") if row.get("user") is not None else row.get("problem")
    if user is not None and ("cot" in row or "answer" in row):
        return True, "user|problem + cot/answer"
    return False, "no messages, prompt/completion, or user|problem + cot/answer"


# ------------------------------------------------------------------ merge
def merge_and_validate(
    source_path: str | Path = DEFAULT_SOURCE,
    shards_dir: str | Path = DEFAULT_SHARDS_DIR,
    tokenizer_json: str | Path | None = None,
    expect_shards: int = DEFAULT_EXPECT_SHARDS,
    out_jsonl: str | Path | None = None,
    out_stats: str | Path | None = None,
    out_md: str | Path | None = None,
    check_only: bool = False,
) -> dict[str, Any]:
    """Validate the shards against the source and return {rows, stats, report}.

    Raises ValidationError on any strict failure, FileNotFoundError when the
    source or the shards directory is absent, TokenizerUnavailable when Dory's
    tokenizer cannot be obtained.
    """
    source_path = Path(source_path)
    shards_dir = Path(shards_dir)
    if not source_path.is_file():
        raise FileNotFoundError(f"source dataset not found: {source_path}")
    if not shards_dir.is_dir():
        raise FileNotFoundError(
            f"shards directory not found: {shards_dir} (are the 4 shard writers still running?)"
        )

    errors: list[str] = []
    source_rows = read_jsonl(source_path)
    if not source_rows:
        raise ValidationError(f"source dataset is empty: {source_path}")

    source_by_id: dict[Any, dict] = {}
    source_order: list[Any] = []
    for idx, row in enumerate(source_rows):
        if not isinstance(row, dict):
            errors.append(f"source row {idx}: not a JSON object")
            continue
        tid = row.get("task_id")
        if tid is None:
            errors.append(f"source row {idx}: missing task_id")
        elif tid in source_by_id:
            errors.append(f"source row {idx}: duplicate task_id {tid!r}")
        else:
            source_by_id[tid] = row
            source_order.append(tid)

    # Read every expected shard, collecting ALL problems (not just the first).
    seen: dict[Any, tuple[str, int, dict]] = {}
    shard_row_counts: dict[str, int] = {}
    fenced_blocks = 0
    for i in range(expect_shards):
        name = f"shard_{i}.jsonl"
        p = shards_dir / name
        if not p.is_file():
            errors.append(f"missing shard file: {p}")
            continue
        n = 0
        for ln_no, row in iter_jsonl(p):
            n += 1
            where = f"{name}:{ln_no}"
            if not isinstance(row, dict):
                errors.append(f"{where}: not a JSON object")
                continue
            tid = row.get("task_id")
            if tid is None:
                errors.append(f"{where}: missing task_id")
                continue
            if tid not in source_by_id:
                errors.append(f"{where}: task_id {tid!r} not present in source")
                continue
            if tid in seen:
                prev = seen[tid]
                errors.append(
                    f"{where}: duplicate task_id {tid!r} (already in {prev[0]}:{prev[1]})"
                )
                continue
            seen[tid] = (name, ln_no, row)

            if row.get("answer") != source_by_id[tid].get("answer"):
                errors.append(f"{where}: answer is not bit-identical to source ({tid!r})")

            cot = row.get("cot")
            if not isinstance(cot, str):
                errors.append(f"{where}: cot is not a string ({type(cot).__name__})")
                cot = ""
            if not cot.strip():
                errors.append(f"{where}: empty CoT ({tid!r})")
            hits = len(FENCE_RE.findall(cot))
            if hits:
                fenced_blocks += hits
                errors.append(f"{where}: {hits} fenced code block(s) leaked inside cot ({tid!r})")
        shard_row_counts[name] = n

    total_shard_rows = sum(shard_row_counts.values())
    missing = [tid for tid in source_order if tid not in seen]
    if total_shard_rows != len(source_rows):
        errors.append(
            f"row-count mismatch: {total_shard_rows} shard rows vs {len(source_rows)} source rows"
        )
    if missing:
        errors.append(
            f"{len(missing)} missing row(s): {[str(t) for t in missing[:10]]}"
            + (" ..." if len(missing) > 10 else "")
        )
    if len(seen) != len(source_rows):
        errors.append(f"unique merged rows {len(seen)} != source rows {len(source_rows)}")

    if errors:
        raise ValidationError("\n".join(f"  - {e}" for e in errors))

    # Structural checks passed: tokenize exactly with Dory's tokenizer.
    tok, tok_src = load_tokenizer(tokenizer_json)
    before_counts = count_tokens(tok, [str(source_by_id[t].get("cot") or "") for t in source_order])
    after_counts = count_tokens(tok, [str(seen[t][2].get("cot") or "") for t in source_order])

    merged_rows: list[dict] = []
    token_field_mismatches: list[dict[str, Any]] = []
    schema_kinds: dict[str, int] = {}
    for idx, tid in enumerate(source_order):
        shard_row = seen[tid][2]
        merged = dict(source_by_id[tid])
        merged.update(shard_row)
        merged["n_cot_tokens"] = after_counts[idx]
        old = shard_row.get("n_cot_tokens")
        if isinstance(old, int) and old != after_counts[idx]:
            token_field_mismatches.append(
                {"task_id": tid, "stored": old, "recounted": after_counts[idx]}
            )
        ok, kind = sft_schema_ok(merged)
        if not ok:
            errors.append(f"merged row {tid!r}: SFT schema incompatible: {kind}")
        schema_kinds[kind] = schema_kinds.get(kind, 0) + 1
        merged_rows.append(merged)

    if errors:
        raise ValidationError("\n".join(f"  - {e}" for e in errors))

    nonempty_idx = [i for i, c in enumerate(before_counts) if c > 0]
    before_nonempty = [before_counts[i] for i in nonempty_idx]
    after_nonempty = [after_counts[i] for i in nonempty_idx]
    before_all = dist_stats(before_counts)
    after_all = dist_stats(after_counts)

    stats: dict[str, Any] = {
        "phase": "F3",
        "dataset": "fathom_code",
        "date": DATE,
        "source": str(source_path),
        "shards_dir": str(shards_dir),
        "output_jsonl": None if check_only else (str(out_jsonl) if out_jsonl else None),
        "output_stats": None if check_only else (str(out_stats) if out_stats else None),
        "output_md": None if check_only else (str(out_md) if out_md else None),
        "tokenizer": tok_src,
        "verification": {
            "source_rows": len(source_rows),
            "shard_rows": total_shard_rows,
            "merged_rows": len(merged_rows),
            "unique_task_ids": len(seen),
            "missing_rows": 0,
            "duplicate_rows": 0,
            "answer_bit_identical_rows": len(merged_rows),
            "empty_cot_rows": 0,
            "fenced_code_rows": 0,
            "fenced_code_blocks": fenced_blocks,
            "sft_schema_compatible_rows": len(merged_rows),
            "sft_schema_kinds": schema_kinds,
            "n_cot_tokens_recounted_rows": len(merged_rows),
            "n_cot_tokens_field_mismatches_corrected": len(token_field_mismatches),
            "n_cot_tokens_field_mismatch_examples": token_field_mismatches[:10],
            "shard_row_counts": shard_row_counts,
        },
        "tokens": {
            "window": SLIDING_WINDOW,
            "before_all": before_all,
            "after_all": after_all,
            "before_nonempty": dist_stats(before_nonempty),
            "after_nonempty": dist_stats(after_nonempty),
            "n_originally_nonempty": len(nonempty_idx),
            "reduction_pct_all": reduction_pct(before_counts, after_counts),
            "reduction_pct_nonempty": reduction_pct(before_nonempty, after_nonempty),
            "fit_window_pct_before": before_all["fit_window_pct"],
            "fit_window_pct_after": after_all["fit_window_pct"],
        },
    }
    report = render_markdown(stats)
    return {"rows": merged_rows, "stats": stats, "report": report}


# ------------------------------------------------------------------ report
def fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def render_markdown(stats: dict[str, Any]) -> str:
    v = stats["verification"]
    t = stats["tokens"]
    b, a = t["before_all"], t["after_all"]
    bn, an = t["before_nonempty"], t["after_nonempty"]
    L: list[str] = []
    L.append(f"# Fathom-Code F3 dataset report ({stats['date']})")
    L.append("")
    L.append(
        "Merged and verified with `scripts/merge_validate_fathom_code.py` "
        "(CPU-only, 0 CU). Every number below is measured with Dory's real "
        "`tokenizer.json` (`encode_batch(..., add_special_tokens=False)`); nothing is estimated."
    )
    L.append("")
    L.append("## Provenance")
    L.append("")
    L.append(f"- Source of truth: `{stats['source']}` ({fmt(v['source_rows'])} rows).")
    L.append(f"- Distilled shards: `{stats['shards_dir']}` ({fmt(v['shard_rows'])} rows).")
    L.append(f"- Dory tokenizer: `{stats['tokenizer']}`.")
    if stats.get("output_jsonl"):
        L.append(f"- Merged dataset: `{stats['output_jsonl']}`.")
    L.append("")
    L.append("## Integrity verification (all strict checks passed)")
    L.append("")
    L.append("| check | result |")
    L.append("|---|---|")
    L.append(f"| source rows | {fmt(v['source_rows'])} |")
    L.append(f"| shard rows | {fmt(v['shard_rows'])} |")
    L.append(f"| merged rows | {fmt(v['merged_rows'])} |")
    L.append(f"| unique task_ids | {fmt(v['unique_task_ids'])} |")
    L.append(f"| missing rows | {fmt(v['missing_rows'])} |")
    L.append(f"| duplicate rows | {fmt(v['duplicate_rows'])} |")
    L.append(f"| `answer` bit-identical rows | {fmt(v['answer_bit_identical_rows'])} / {fmt(v['merged_rows'])} |")
    L.append(f"| empty CoTs | {fmt(v['empty_cot_rows'])} |")
    L.append(f"| rows with fenced code in `cot` | {fmt(v['fenced_code_rows'])} |")
    L.append(f"| `n_cot_tokens` recounted rows | {fmt(v['n_cot_tokens_recounted_rows'])} |")
    L.append(
        f"| stale `n_cot_tokens` fields corrected | {fmt(v['n_cot_tokens_field_mismatches_corrected'])} |"
    )
    L.append(f"| F1b SFT schema compatible rows | {fmt(v['sft_schema_compatible_rows'])} / {fmt(v['merged_rows'])} |")
    L.append("")
    L.append("Shard row counts: " + ", ".join(f"`{k}`={fmt(n)}" for k, n in v["shard_row_counts"].items()) + ".")
    L.append("")
    L.append("## Token statistics (Dory exact, before vs after)")
    L.append("")
    L.append("| stat | before (F1a source) | after (Fathom-Code) |")
    L.append("|---|---|---|")
    for key, label in (
        ("total", "total"),
        ("mean", "mean"),
        ("median", "median"),
        ("p90", "p90"),
        ("max", "max"),
        ("n_fit_window", f"rows <= {t['window']} tokens"),
        ("fit_window_pct", f"<= {t['window']} sliding-window fit %"),
    ):
        suffix = "%" if key == "fit_window_pct" else ""
        L.append(f"| {label} | {fmt(b[key])}{suffix} | {fmt(a[key])}{suffix} |")
    L.append("")
    L.append("## Reductions")
    L.append("")
    L.append("| subset | rows | before | after | reduction |")
    L.append("|---|---|---|---|---|")
    L.append(
        f"| all rows | {fmt(b['n'])} | {fmt(b['total'])} | {fmt(a['total'])} | **{t['reduction_pct_all']:.2f}%** |"
    )
    L.append(
        f"| originally non-empty | {fmt(t['n_originally_nonempty'])} | {fmt(bn['total'])} | {fmt(an['total'])} | "
        f"**{t['reduction_pct_nonempty']:.2f}%** |"
    )
    L.append("")
    L.append(
        f"- Sliding-window fit (`cot <= {t['window']}` tokens): "
        f"**{b['fit_window_pct']:.2f}% -> {a['fit_window_pct']:.2f}%**."
    )
    L.append(
        "- Reduction is computed on exact token totals; the non-empty subset is matched row-by-row "
        "on the rows whose source `cot` was non-empty."
    )
    L.append("")
    L.append("## Notes")
    L.append("")
    L.append(
        "- `answer` is never rewritten; only `cot` (and its exact `n_cot_tokens`) comes from the shards."
    )
    L.append(
        "- A shard row's stored `n_cot_tokens` is overwritten with the exact recount; stale values are "
        "listed in the JSON stats under `verification.n_cot_tokens_field_mismatch_examples`."
    )
    L.append(
        "- The 78 originally-empty F1a CoTs are expected to become non-empty distilled traces; the strict "
        "check rejects any empty CoT in the merged output."
    )
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ cli
def write_outputs(result: dict[str, Any], out_jsonl: Path, out_stats: Path, out_md: Path) -> None:
    for p in (out_jsonl, out_stats, out_md):
        p.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in result["rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    out_stats.write_text(json.dumps(result["stats"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(result["report"] + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge, strictly verify and statistically report the Fathom-Code F3 shards (CPU-only)."
    )
    ap.add_argument("--source", default=str(DEFAULT_SOURCE), help="F1a source-of-truth JSONL")
    ap.add_argument("--shards-dir", default=str(DEFAULT_SHARDS_DIR), help="directory with shard_0..N.jsonl")
    ap.add_argument("--expect-shards", type=int, default=DEFAULT_EXPECT_SHARDS)
    ap.add_argument(
        "--tokenizer-json",
        default=None,
        help="explicit tokenizer.json (default: Dory's HF cache, else download tokenizer.json only)",
    )
    ap.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    ap.add_argument("--out-stats", default=str(DEFAULT_OUT_STATS))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--check-only", action="store_true", help="validate and report, write nothing")
    args = ap.parse_args(argv)

    try:
        result = merge_and_validate(
            source_path=args.source,
            shards_dir=args.shards_dir,
            tokenizer_json=args.tokenizer_json,
            expect_shards=args.expect_shards,
            out_jsonl=args.out_jsonl,
            out_stats=args.out_stats,
            out_md=args.out_md,
            check_only=args.check_only,
        )
    except ValidationError as exc:
        print(f"VALIDATION FAILED (nothing written):\n{exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, TokenizerUnavailable) as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    st = result["stats"]
    v, t = st["verification"], st["tokens"]
    print(
        f"[fathom] OK rows={v['merged_rows']}/{v['source_rows']} answers_bit_identical="
        f"{v['answer_bit_identical_rows']} empty_cot={v['empty_cot_rows']} fenced={v['fenced_code_rows']} "
        f"schema_ok={v['sft_schema_compatible_rows']}"
    )
    print(
        f"[fathom] tokens {t['before_all']['total']} -> {t['after_all']['total']} "
        f"({t['reduction_pct_all']:.2f}% overall, {t['reduction_pct_nonempty']:.2f}% non-empty) | "
        f"median {t['before_all']['median']} -> {t['after_all']['median']} | "
        f"p90 {t['before_all']['p90']} -> {t['after_all']['p90']} | "
        f"<= {t['window']}: {t['fit_window_pct_before']:.2f}% -> {t['fit_window_pct_after']:.2f}%"
    )
    if args.check_only:
        print("[fathom] --check-only: nothing written")
    else:
        write_outputs(result, Path(args.out_jsonl), Path(args.out_stats), Path(args.out_md))
        print(f"[fathom] wrote {args.out_jsonl}")
        print(f"[fathom] wrote {args.out_stats}")
        print(f"[fathom] wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
