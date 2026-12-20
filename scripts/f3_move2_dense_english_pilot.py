#!/usr/bin/env python3
"""Move 2 pilot: exact Dory-token cost of natural ultra-dense CoT rewrites.

Reads data/f3/move2_pilot_24.jsonl: {bench, task_id, bucket, orig_cot, dense_cot}.
Measures with Dory's REAL tokenizer (tokenizer.json only, no weights):
  - exact token counts before/after per row
  - mean/median row reduction %, aggregate reduction %
  - per-bucket (short/medium/long) reductions
  - fraction of rows fitting Dory's 1024-token sliding window before/after
  - zero-empty-dense_cot check
CPU-only, no model weights.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "f3" / "move2_pilot_24.jsonl"
WINDOW = 1024
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
BUCKETS = ("short", "medium", "long")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_tokenizer():
    """Return (Tokenizer, source_description), same lookup as f3_tokenizer_audit.py."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        die("`tokenizers` package not installed; cannot measure Dory token counts.")

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = (
        cache_root
        / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
        / "snapshots"
    )
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if candidates:
        p = candidates[0]
        return Tokenizer.from_file(str(p)), f"HF cache ({p})"

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        die("tokenizer.json not in HF cache and `huggingface_hub` not installed.")
    try:
        p_tok = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
        hf_hub_download(repo_id=REPO_ID, filename="tokenizer_config.json")
    except Exception as e:  # noqa: BLE001
        die(f"download of tokenizer files from {REPO_ID} failed: {type(e).__name__}: {e}")
    return Tokenizer.from_file(str(p_tok)), f"downloaded tokenizer.json ({p_tok})"


def pct(orig: int, new: int) -> float:
    return 100.0 * (orig - new) / orig if orig else 0.0


def main() -> None:
    if not DATA.exists():
        die(f"missing input {DATA}")

    tok, source = load_tokenizer()
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        die("no rows in pilot file")

    required = {"bench", "task_id", "bucket", "orig_cot", "dense_cot"}
    for i, row in enumerate(rows, 1):
        missing = required - set(row)
        if missing:
            die(f"row {i} missing fields: {sorted(missing)}")

    empty_dense = [r["task_id"] for r in rows if not (r["dense_cot"] or "").strip()]
    if empty_dense:
        die(f"empty dense_cot for: {empty_dense}")

    per_row = []
    for r in rows:
        o = len(tok.encode(r["orig_cot"]).ids)
        d = len(tok.encode(r["dense_cot"]).ids)
        per_row.append(
            {
                "task_id": r["task_id"],
                "bench": r["bench"],
                "bucket": r["bucket"],
                "orig": o,
                "dense": d,
                "reduction": pct(o, d),
            }
        )

    orig_all = sum(x["orig"] for x in per_row)
    dense_all = sum(x["dense"] for x in per_row)
    reds = [x["reduction"] for x in per_row]

    print("Move 2 dense-English pilot (exact Dory tokenizer)")
    print(f"tokenizer: {source}")
    print(f"rows: {len(per_row)}")
    print(
        f"overall tokens: orig={orig_all} dense={dense_all} "
        f"aggregate_reduction={pct(orig_all, dense_all):.2f}% "
        f"mean_row_reduction={statistics.mean(reds):.2f}% "
        f"median_row_reduction={statistics.median(reds):.2f}%"
    )

    print("per bucket (row-level):")
    print(f"{'bucket':<7} {'n':>3} {'orig':>7} {'dense':>7} {'agg%':>7} {'mean%':>7} {'median%':>7}")
    for b in BUCKETS:
        xs = [x for x in per_row if x["bucket"] == b]
        if not xs:
            continue
        o = sum(x["orig"] for x in xs)
        d = sum(x["dense"] for x in xs)
        rr = [x["reduction"] for x in xs]
        print(
            f"{b:<7} {len(xs):>3} {o:>7} {d:>7} {pct(o, d):>7.2f} "
            f"{statistics.mean(rr):>7.2f} {statistics.median(rr):>7.2f}"
        )

    fit_before = sum(1 for x in per_row if x["orig"] <= WINDOW)
    fit_after = sum(1 for x in per_row if x["dense"] <= WINDOW)
    print(
        f"<= {WINDOW}-token sliding window: before={fit_before}/{len(per_row)} "
        f"({100.0 * fit_before / len(per_row):.1f}%) after={fit_after}/{len(per_row)} "
        f"({100.0 * fit_after / len(per_row):.1f}%)"
    )
    print(f"empty dense_cot: {len(empty_dense)}")

    if "--rows" in sys.argv:
        print("per row:")
        print(
            f"{'task_id':<12} {'bucket':<6} {'orig':>6} {'dense':>6} {'red%':>6} "
            f"{'fit<=' + str(WINDOW):>8}"
        )
        for x in per_row:
            print(
                f"{x['task_id']:<12} {x['bucket']:<6} {x['orig']:>6} {x['dense']:>6} "
                f"{x['reduction']:>6.2f} {x['dense'] <= WINDOW!s:>8}"
            )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # Downstream consumer (e.g. `Select-Object -First`) closed the pipe.
        os._exit(0)
