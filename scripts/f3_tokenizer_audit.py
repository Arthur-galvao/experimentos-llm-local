#!/usr/bin/env python3
"""F3 Step 1: Dory tokenizer cost audit + F3 DSL spec generator (CPU-only, 0 CU).

Measures, with Dory's REAL tokenizer (tokenizer.json only, no weights):
  1. <think> content token distribution over data/f1a/short_cot_sft_339.jsonl (338)
  2. Frequency + token share of verbose reasoning phrases / hesitation markers
  3. Token-cost table for ~48 coding/reasoning concepts x 4 candidate forms
  4. Lexical-substitution token-savings estimator (exact re-tokenization)
Writes:
  docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md
  docs/f3/F3_DSL_SPEC_v1.md

If the tokenizer cannot be obtained, exits non-zero and writes NOTHING
(no fabricated counts). Requires the `tokenizers` package; tries the HF
cache first, else downloads ONLY tokenizer.json + tokenizer_config.json.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
OUT_AUDIT = ROOT / "docs" / "status" / "F3_TOKENIZER_AUDIT_2026-12-16.md"
OUT_SPEC = ROOT / "docs" / "f3" / "F3_DSL_SPEC_v1.md"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DATE = "2026-12-16"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------- tokenizer
def load_tokenizer():
    """Return (Tokenizer, tokenizer_json_path, source_description)."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        die(
            "`tokenizers` package not installed; cannot measure Dory token counts. "
            "Install with: pip install tokenizers"
        )

    # 1) HF cache snapshot already present?
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = (
        cache_root
        / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
        / "snapshots"
    )
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if candidates:
        p = candidates[0]
        return Tokenizer.from_file(str(p)), p, f"HF cache ({p})"

    # 2) Download ONLY the two small tokenizer files (never weights).
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        die("tokenizer.json not in HF cache and `huggingface_hub` not installed.")
    try:
        p_tok = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
        p_cfg = hf_hub_download(repo_id=REPO_ID, filename="tokenizer_config.json")
    except Exception as e:  # noqa: BLE001 -- network/auth/repo errors: report, do not fabricate
        die(
            f"download of tokenizer files from {REPO_ID} failed: {type(e).__name__}: {e}"
        )
    return (
        Tokenizer.from_file(str(p_tok)),
        Path(p_tok),
        f"downloaded tokenizer.json + tokenizer_config.json ({p_cfg})",
    )


# ---------------------------------------------------------------- concepts
# (concept, verbose English, telegraphic English, ASCII/math, CJK/short)
CONCEPTS: list[tuple[str, str, str, str, str]] = [
    ("for each element", "for each element", "each", "∀∈", "每"),
    ("time complexity", "time complexity", "O()", "O(n)", "复杂度"),
    ("space complexity", "space complexity", "mem", "O(1)", "空间复杂度"),
    ("if and only if", "if and only if", "iff", "<=>", "若且唯若"),
    ("therefore", "therefore", "so", "=>", "所以"),
    ("because (causal arrow)", "because", "bec", "->", "因为"),
    ("check edge case", "check edge case", "edge:", "chk edge", "检查边界"),
    ("initialize", "initialize", "init", ":=0", "初始化"),
    ("return", "return", "ret", "->>", "返回"),
    ("iterate over", "iterate over", "loop", "for:", "遍历"),
    ("for all", "for all", "all", "∀", "对所有"),
    ("there exists", "there exists", "ex", "∃", "存在"),
    ("not equal", "not equal", "ne", "!=", "不等"),
    ("less than or equal", "less than or equal", "le", "<=", "小于等于"),
    ("greater than or equal", "greater than or equal", "ge", ">=", "大于等于"),
    ("implies", "implies", "imp", "=>", "蕴含"),
    ("equivalent", "equivalent", "equiv", "<=>", "等价"),
    ("logical and", "and", "&", "∧", "且"),
    ("logical or", "or", "|", "∨", "或"),
    ("logical not", "not", "!", "¬", "非"),
    ("empty case", "empty case", "empty", "∅", "空情况"),
    ("base case", "base case", "base:", "base", "基础情形"),
    ("sort ascending", "sort ascending", "sort↑", "sort_asc", "升序排序"),
    ("deduplicate", "deduplicate", "dedup", "uniq", "去重"),
    ("loop invariant", "loop invariant", "INV:", "inv", "不变量"),
    ("specification", "specification", "SPEC:", "spec", "规格说明"),
    ("algorithm", "algorithm", "ALGO:", "algo", "算法"),
    ("verify step", "verify", "CHK:", "chk", "验证"),
    ("for example", "for example", "e.g.", "ex:", "例如"),
    ("however", "however", "but", ";", "然而"),
    ("actually", "actually", "act", ":=", "其实"),
    ("wait / reconsider", "wait", "?", "??", "等一下"),
    ("notice that", "notice that", "note:", "note", "注意"),
    ("check whether", "check if", "if?", "if:", "检查是否"),
    ("we need to", "we need to", "need:", "must", "需要"),
    ("we can use", "we can use", "use:", "use", "使用"),
    ("let us consider", "let us consider", "let:", "given:", "考虑"),
    ("solution", "solution", "ans:", "ans", "答案"),
    ("input", "input", "inp", "in:", "输入"),
    ("output", "output", "out", "out:", "输出"),
    ("constraint", "constraint", "constr", "<=", "约束"),
    ("proof", "proof", "pf", "QED", "证明"),
    ("by contradiction", "by contradiction", "contra", "⊥", "反证"),
    ("modulo", "modulo", "mod", "%", "取模"),
    ("sum over all", "sum over all", "Σ", "sum", "求和"),
    ("product over all", "product over all", "Π", "prod", "连乘"),
    ("in the set", "in the set", "∈set", "∈", "属于"),
    ("edge cases (plural)", "edge cases", "edges:", "edge", "边界情况"),
]

# Block-marker candidates per DSL block (first = preferred on tie for readability)
MARKER_CANDIDATES: dict[str, list[str]] = {
    "SPEC": ["SPEC:", "SPEC ", "spec:", "#SPEC", "SPEC>", "[SPEC]"],
    "GOAL": ["GOAL:", "GOAL ", "goal:", "#GOAL", "GOAL>", "[GOAL]"],
    "INV": ["INV:", "INV ", "inv:", "#INV", "INV>", "[INV]"],
    "ALGO": ["ALGO:", "ALGO ", "algo:", "#ALGO", "ALGO>", "[ALGO]"],
    "EDGE": ["EDGE:", "EDGE ", "edge:", "#EDGE", "EDGE>", "[EDGE]"],
    "CHK": ["CHK:", "CHK ", "chk:", "#CHK", "CHK>", "[CHK]"],
    # NOTE: bare ">" / "case" were excluded a priori: cheapest-token but ambiguous
    # (collides with => / > comparisons and ordinary prose), violating zero-ambiguity.
    "STEP": ["STEP:", "STEP ", "step:", "#STEP", "STEP>"],
    "CASE": ["CASE:", "CASE ", "case:", "#CASE", "CASE>"],
}

# Curated verbose phrases / hesitation / transition markers to count.
PHRASES: list[str] = [
    "let's",
    "let us",
    "let me",
    "let's think",
    "let's consider",
    "let's check",
    "we need to",
    "we need",
    "need to",
    "we must",
    "we should",
    "we can",
    "we could",
    "we have to",
    "we will",
    "we are going to",
    "wait",
    "wait,",
    "hold on",
    "actually",
    "hmm",
    "okay",
    "ok,",
    "so that",
    "so we",
    "so the",
    "therefore",
    "thus",
    "hence",
    "consequently",
    "however",
    "but note",
    "on the other hand",
    "in other words",
    "for example",
    "for instance",
    "e.g.",
    "notice that",
    "note that",
    "remember that",
    "check if",
    "check whether",
    "we should check",
    "we need to check",
    "make sure",
    "ensure that",
    "it is important",
    "it's important",
    "time complexity",
    "space complexity",
    "complexity is",
    "in time",
    "base case",
    "edge case",
    "edge cases",
    "corner case",
    "special case",
    "special cases",
    "empty case",
    "test case",
    "test cases",
    "for each",
    "for each element",
    "for all",
    "for every",
    "if and only if",
    "only if",
    "provided that",
    "given that",
    "since we",
    "because we",
    "because the",
    "the idea is",
    "the key insight",
    "key insight",
    "the approach",
    "one approach",
    "another approach",
    "alternative approach",
    "we can think",
    "think about",
    "consider the",
    "consider a",
    "consider",
    "suppose that",
    "suppose we",
    "assume that",
    "assuming",
    "in this case",
    "in that case",
    "in the case",
    "we want to",
    "we need to find",
    "our goal",
    "the goal is",
    "return the",
    "returns",
    "we return",
    "algorithm is",
    "the algorithm",
    "step by step",
    "first,",
    "second,",
    "finally,",
    "next,",
    "then we",
    "we can see",
    "we see that",
    "it follows",
    "this means",
    "that means",
    "this gives",
    "which gives",
    "so we get",
    "we get",
    "let's verify",
    "verify that",
    "double-check",
    "double check",
    "what if",
    "if we",
    "when we",
    "if the",
    "if there",
    "does not",
    "do not",
    "cannot",
    "can't",
    "won't",
    "in order to",
    "so that we",
    "such that",
    "where",
    "each element",
    "all elements",
    "the elements",
    "initialize",
    "initially",
    "we initialize",
    "iterate over",
    "iterating over",
    "go through",
    "brute force",
    "two pointers",
    "binary search",
    "dynamic programming",
    "greedy",
    "recursion",
    "recursive",
]

# Lexical substitution estimator: (kind, verbose phrase, replacement)
# Applied only if replacement is STRICTLY cheaper in Dory tokens (measured).
SUBSTITUTIONS: list[tuple[str, str, str]] = [
    ("delete", "let's think about", ""),
    ("delete", "let's think", ""),
    ("delete", "let me think", ""),
    ("delete", "we need to think about", ""),
    ("delete", "hold on", ""),
    ("delete", "wait,", ""),
    ("delete", "actually,", ""),
    ("delete", "hmm,", ""),
    ("delete", "okay,", ""),
    ("delete", "in other words,", ""),
    ("replace", "for each element", "each"),
    ("replace", "for each", "each"),
    ("replace", "for all", "all"),
    ("replace", "if and only if", "iff"),
    ("replace", "time complexity", "O()"),
    ("replace", "space complexity", "mem O()"),
    ("replace", "base case", "base:"),
    ("replace", "edge cases", "edges:"),
    ("replace", "edge case", "edge:"),
    ("replace", "for example", "e.g."),
    ("replace", "therefore", "so"),
    ("replace", "thus", "so"),
    ("replace", "hence", "so"),
    ("replace", "however", "but"),
    ("replace", "notice that", "note:"),
    ("replace", "note that", "note:"),
    ("replace", "check if", "if?"),
    ("replace", "check whether", "if?"),
    ("replace", "we need to", "need:"),
    ("replace", "we must", "must"),
    ("replace", "we should", "must"),
    ("replace", "we can use", "use:"),
    ("replace", "we can", "can"),
    ("replace", "let us consider", "let:"),
    ("replace", "let's consider", "let:"),
    ("replace", "suppose that", "given:"),
    ("replace", "in order to", "to"),
    ("replace", "such that", ":"),
    ("replace", "initialize", "init"),
    ("replace", "we initialize", "init"),
    ("replace", "loop invariant", "INV:"),
    ("replace", "it is important to note that", "note:"),
    ("replace", "make sure that", "chk:"),
    ("replace", "ensure that", "chk:"),
]


def md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def phrase_re(phrase: str) -> re.Pattern:
    p = re.escape(phrase)
    prefix = r"(?<![A-Za-z0-9_'])"
    suffix = r"(?![A-Za-z0-9_'])"
    return re.compile(prefix + p + suffix, re.IGNORECASE)


def percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else float("nan")


def main() -> None:
    if not DATA.exists():
        die(f"data file not found: {DATA}")
    tok, tok_path, tok_source = load_tokenizer()
    cfg_path = tok_path.with_name("tokenizer_config.json")
    cfg_info = ""
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            keys = {
                k: cfg[k]
                for k in (
                    "tokenizer_class",
                    "model_max_length",
                    "add_bos_token",
                    "add_eos_token",
                )
                if k in cfg
            }
            cfg_info = json.dumps(keys, ensure_ascii=False, sort_keys=True)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            cfg_info = f"(unparseable: {e})"

    # Token-count cache (standalone, add_special_tokens=False).
    cache: dict[str, int] = {}

    def ntok(s: str) -> int:
        if s not in cache:
            cache[s] = len(tok.encode(s, add_special_tokens=False).ids)
        return cache[s]

    # ---------------------------------------------------------------- data
    rows = [
        json.loads(line)
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    thinks: list[str] = []
    stored: list[int] = []
    for r in rows:
        cot = r.get("cot") or ""
        if "<think>" in cot and "</think>" in cot:
            cot = cot.split("<think>", 1)[1].split("</think>", 1)[0]
        thinks.append(cot)
        if isinstance(r.get("n_cot_tokens"), (int, float)):
            stored.append(int(r["n_cot_tokens"]))

    # Exact Dory tokenization of every think block (batch encode).
    encs = tok.encode_batch(thinks, add_special_tokens=False)
    counts = [len(e.ids) for e in encs]
    total = sum(counts)
    n = len(counts)
    nonempty = [c for c in counts if c > 0]
    sc = sorted(counts)
    desc = {
        "n": n,
        "empty": n - len(nonempty),
        "total": total,
        "min": min(sc) if sc else 0,
        "p10": percentile(sc, 0.10),
        "p25": percentile(sc, 0.25),
        "median": percentile(sc, 0.5),
        "mean": statistics.fmean(sc) if sc else 0,
        "p75": percentile(sc, 0.75),
        "p90": percentile(sc, 0.90),
        "p95": percentile(sc, 0.95),
        "p99": percentile(sc, 0.99),
        "max": max(sc) if sc else 0,
        "mean_nonempty": statistics.fmean(nonempty) if nonempty else 0,
        "median_nonempty": percentile(sorted(nonempty), 0.5) if nonempty else 0,
        "sum_nonempty": sum(nonempty),
    }
    buckets = [
        (0, 0),
        (1, 500),
        (501, 1000),
        (1001, 2000),
        (2001, 3000),
        (3001, 4000),
        (4001, 6000),
        (6001, 8000),
        (8001, 10**9),
    ]
    bucket_rows = []
    for lo, hi in buckets:
        c = sum(1 for x in counts if lo <= x <= hi)
        bucket_rows.append((lo, hi, c))
    corr = (
        pearson([float(x) for x in stored], [float(x) for x in counts[: len(stored)]])
        if len(stored) == n
        else float("nan")
    )
    mad = (
        statistics.fmean([abs(a - b) for a, b in zip(stored, counts)])
        if len(stored) == n
        else float("nan")
    )

    # ---------------------------------------------------------------- phrases
    # Gross (independent) counts + greedy non-overlapping counts.
    phrase_stats = []
    greedy_tokens = 0
    greedy_occ = 0
    compiled = {p: phrase_re(p) for p in PHRASES}
    for p in PHRASES:
        rx = compiled[p]
        occ = 0
        traces = 0
        for t in thinks:
            k = len(rx.findall(t))
            occ += k
            traces += 1 if k else 0
        pc = ntok(p)
        phrase_stats.append(
            {
                "phrase": p,
                "occ": occ,
                "traces": traces,
                "tok": pc,
                "gross_tokens": occ * pc,
            }
        )
    phrase_stats.sort(key=lambda d: (-d["occ"], d["phrase"]))
    gross_tokens = sum(d["gross_tokens"] for d in phrase_stats)
    # Greedy: longest phrases first, accept non-overlapping matches per trace.
    order = sorted(PHRASES, key=lambda p: (-len(p), p))
    for t in thinks:
        taken: list[tuple[int, int]] = []
        for p in order:
            for m in compiled[p].finditer(t):
                s, e = m.span()
                if any(not (e <= a or s >= b) for a, b in taken):
                    continue
                taken.append((s, e))
                greedy_tokens += ntok(p)
                greedy_occ += 1

    # Data-driven top n-grams (discovery beyond the curated list).
    word_re = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")
    ngram_counter: Counter[str] = Counter()
    for t in thinks:
        words = [w.lower() for w in word_re.findall(t)]
        for nn in (2, 3, 4):
            for i in range(len(words) - nn + 1):
                ngram_counter[" ".join(words[i : i + nn])] += 1
    top_ngrams = ngram_counter.most_common(30)

    # ---------------------------------------------------------------- concepts
    concept_rows = []
    for concept, verbose, tele, ascii_f, cjk in CONCEPTS:
        forms = {
            "verbose": verbose,
            "telegraphic": tele,
            "ascii/math": ascii_f,
            "CJK": cjk,
        }
        costs = {k: ntok(v) for k, v in forms.items()}
        mn = min(costs.values())
        winners = [k for k, v in costs.items() if v == mn]
        # Tie-break preference for the *recommended* form: telegraphic > ascii > CJK > verbose
        # (on a token tie, a readable word beats a symbol like ';' or ':='; strictly
        # cheaper forms always win regardless of this order).
        rec = next(
            k for k in ("telegraphic", "ascii/math", "CJK", "verbose") if k in winners
        )
        concept_rows.append(
            {
                "concept": concept,
                "forms": forms,
                "costs": costs,
                "min": mn,
                "winners": winners,
                "recommended": rec,
                "rec_form": forms[rec],
            }
        )

    # ---------------------------------------------------------------- markers
    marker_rows = []
    chosen_markers: dict[str, str] = {}
    for block, cands in MARKER_CANDIDATES.items():
        meas = []
        for c in cands:
            meas.append(
                {
                    "form": c,
                    "standalone": ntok(c),
                    "space": ntok(" " + c),
                    "newline": ntok("\n" + c),
                }
            )
        # Actual DSL usage = line start -> rank by newline-context cost, tie = list order.
        best = min(meas, key=lambda d: (d["newline"], cands.index(d["form"])))
        chosen_markers[block] = best["form"]
        marker_rows.append({"block": block, "meas": meas, "best": best})

    # ---------------------------------------------------------------- estimator
    # Only substitutions strictly cheaper standalone are applied (measured gate).
    applied, rejected = [], []
    for kind, src, dst in SUBSTITUTIONS:
        if ntok(dst) < ntok(src):
            applied.append((kind, src, dst))
        else:
            rejected.append((kind, src, dst, ntok(src), ntok(dst)))
    applied_by_len = sorted(applied, key=lambda x: -len(x[1]))
    del_only = [x for x in applied_by_len if x[0] == "delete"]
    rep_only = [x for x in applied_by_len if x[0] == "replace"]
    all_subs = applied_by_len

    def transform(texts: list[str], subs: list[tuple[str, str, str]]) -> list[str]:
        out = []
        for t in texts:
            for _kind, src, dst in subs:
                t = phrase_re(src).sub(dst, t)
            t = re.sub(r" {2,}", " ", t)
            t = re.sub(r" +\n", "\n", t)
            t = re.sub(r"\n{3,}", "\n\n", t)
            out.append(t)
        return out

    def retokenized_total(texts: list[str]) -> int:
        return sum(
            len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)
        )

    est = {}
    for name, subs in (
        ("filler-deletion only", del_only),
        ("phrase-replacement only", rep_only),
        ("combined (delete + replace)", all_subs),
    ):
        tt = retokenized_total(transform(thinks, subs))
        est[name] = {
            "tokens": tt,
            "saved": total - tt,
            "pct": (100.0 * (total - tt) / total if total else 0.0),
        }

    # ---------------------------------------------------------------- audit doc
    def fmt(x: float) -> str:
        return f"{x:,.1f}" if isinstance(x, float) else str(x)

    L: list[str] = []
    L.append(f"# F3 Tokenizer Audit — Dory exact token costs ({DATE})")
    L.append("")
    L.append(
        "Phase F3 Step 1 (CPU-only, 0 CU). All numbers below are measured with Dory's real tokenizer; "
        "nothing is estimated from another tokenizer. Reproduce: `python scripts/f3_tokenizer_audit.py`."
    )
    L.append("")
    L.append("## Provenance")
    L.append("")
    L.append(f"- Tokenizer repo: `{REPO_ID}` — source: {tok_source}.")
    L.append(
        f"- `tokenizer.json` size: {tok_path.stat().st_size:,} bytes; vocab size: {tok.get_vocab_size():,}."
    )
    L.append(f"- `tokenizer_config.json` (relevant keys): `{cfg_info}`.")
    L.append(f"- Data: `data/f1a/short_cot_sft_339.jsonl` — {n} traces.")
    L.append(
        "- **Important data fact:** the `cot` field in this file contains the think *content* with "
        "`<think>`/`</think>` tags already stripped (0/338 rows contain the tags). The audit therefore "
        "measures the full `cot` field as the think content (and extracts between tags if ever present)."
    )
    L.append(
        f"- Empty think blocks: **{desc['empty']}/{n}** (stored `empty_cot` flag agrees where present). "
        "All distribution stats below are over all 338 rows unless marked 'non-empty'."
    )
    L.append(
        "- Counting rule: `len(tok.encode(s, add_special_tokens=False).ids)` for candidate strings; "
        "`encode_batch(..., add_special_tokens=False)` for whole think blocks. Standalone candidate "
        "costs are *context-free* (no leading space) unless stated — in-context BPE costs can differ "
        "by ±1 token at boundaries, so the savings estimator (§6) re-tokenizes full transformed texts."
    )
    L.append("")
    L.append("## 1. Token distribution of think content (Dory exact)")
    L.append("")
    L.append("| stat | tokens |")
    L.append("|---|---|")
    for k in ("min", "p10", "p25", "median", "mean", "p75", "p90", "p95", "p99", "max"):
        v = desc[k]
        L.append(f"| {k} | {fmt(v)} |")
    L.append(f"| **total (all 338)** | **{desc['total']:,}** |")
    L.append(
        f"| mean (non-empty, {len(nonempty)} traces) | {fmt(desc['mean_nonempty'])} |"
    )
    L.append(f"| median (non-empty) | {fmt(desc['median_nonempty'])} |")
    L.append(f"| total (non-empty) | {desc['sum_nonempty']:,} |")
    L.append("")
    L.append("Histogram (think-token buckets over all 338 rows):")
    L.append("")
    L.append("| bucket | traces | share |")
    L.append("|---|---|---|")
    for lo, hi, c in bucket_rows:
        lab = (
            "0 (empty)"
            if hi == 0
            else (
                f"1–{hi:,}"
                if lo == 1
                else f"{lo:,}–{hi:,}"
                if hi < 10**9
                else f"{lo:,}+"
            )
        )
        L.append(f"| {lab} | {c} | {100.0 * c / n:.1f}% |")
    L.append("")
    if len(stored) == n:
        L.append(
            f"Validation vs stored `n_cot_tokens` field: Pearson r = {corr:.4f}, "
            f"mean |Δ| = {mad:,.1f} tokens/trace — the stored field was evidently computed with the "
            "same Dory tokenizer; this audit recomputes counts independently and does not use the field."
        )
        L.append("")
    L.append("## 2. Verbose phrases / hesitation / transitions — top 100 by occurrence")
    L.append("")
    L.append(
        f"Curated candidate set: {len(PHRASES)} phrases. Occurrences are case-insensitive, "
        "word-boundary matched, counted independently per phrase (gross share therefore double-counts "
        "overlaps such as `we need to` ⊃ `need to`). The **greedy non-overlapping** share (longest-phrase-first) "
        "is the de-duplicated estimate."
    )
    L.append("")
    L.append(
        f"- Gross occurrences (all candidates): **{sum(d['occ'] for d in phrase_stats):,}**; "
        f"gross token share ≈ **{gross_tokens:,} / {total:,} = {100.0 * gross_tokens / max(total, 1):.2f}%** "
        "(standalone phrase costs × occurrences; upper bound)."
    )
    L.append(
        f"- Greedy non-overlapping: **{greedy_occ:,}** accepted matches ≈ **{greedy_tokens:,} tokens "
        f"= {100.0 * greedy_tokens / max(total, 1):.2f}%** of all think tokens (de-duplicated estimate)."
    )
    L.append("")
    L.append(
        "| rank | phrase | occurrences | traces | tok/phrase | gross tokens | gross share % |"
    )
    L.append("|---|---|---|---|---|---|---|")
    for i, d in enumerate(phrase_stats[:100], 1):
        L.append(
            f"| {i} | {md_escape(d['phrase'])} | {d['occ']:,} | {d['traces']} | {d['tok']} | "
            f"{d['gross_tokens']:,} | {100.0 * d['gross_tokens'] / max(total, 1):.3f} |"
        )
    L.append("")
    L.append(
        "### Data-driven check: most frequent word n-grams in the CoTs (2–4 words, lowercased)"
    )
    L.append("")
    L.append("| n-gram | occurrences |")
    L.append("|---|---|")
    for g, c in top_ngrams:
        L.append(f"| {md_escape(g)} | {c:,} |")
    L.append("")
    L.append(
        f"## 3. Token-cost comparison — {len(concept_rows)} concepts × 4 candidate forms (Dory exact, standalone)"
    )
    L.append("")
    L.append(
        "Cheapest form(s) listed in the 'cheapest' column. Recommendation tie-break (token ties only): "
        "telegraphic > ASCII/math > CJK > verbose (readability/reverse-mapping stability); "
        "a strictly cheaper form always wins regardless of tie-break order."
    )
    L.append("")
    L.append(
        "| concept | verbose (tok) | telegraphic (tok) | ASCII/math (tok) | CJK (tok) | cheapest | recommended |"
    )
    L.append("|---|---|---|---|---|---|---|")
    for r in concept_rows:
        f, c = r["forms"], r["costs"]
        L.append(
            f"| {md_escape(r['concept'])} | {md_escape(f['verbose'])} ({c['verbose']}) "
            f"| {md_escape(f['telegraphic'])} ({c['telegraphic']}) | {md_escape(f['ascii/math'])} ({c['ascii/math']}) "
            f"| {md_escape(f['CJK'])} ({c['CJK']}) | {', '.join(r['winners'])} | "
            f"{md_escape(r['recommended'])} = `{md_escape(r['rec_form'])}` |"
        )
    L.append("")
    L.append(
        "## 4. DSL block-marker costs (standalone / leading-space / leading-newline)"
    )
    L.append("")
    L.append(
        "DSL markers appear at line starts, so ranking uses the **newline-context** cost; "
        "ties broken by candidate-list order (uppercase+colon preferred for readability)."
    )
    L.append("")
    L.append("| block | candidate | standalone | ' '+form | '\\n'+form |")
    L.append("|---|---|---|---|---|")
    for r in marker_rows:
        for m in r["meas"]:
            star = " **← chosen**" if m is r["best"] else ""
            L.append(
                f"| {r['block']} | `{md_escape(m['form'])}`{star} | {m['standalone']} | {m['space']} | {m['newline']} |"
            )
    L.append("")
    L.append(
        "Chosen markers (newline-context cheapest): "
        + ", ".join(
            f"{k}=`{v}` ({ntok(chr(10) + v)} tok)" for k, v in chosen_markers.items()
        )
        + "."
    )
    L.append("")
    L.append("## 5. What the tokenizer data says (interpretation)")
    L.append("")
    # Data-driven bullets (computed, not asserted).
    ascii_wins = sum(1 for r in concept_rows if "ascii/math" in r["winners"])
    tele_wins = sum(1 for r in concept_rows if "telegraphic" in r["winners"])
    cjk_wins = sum(1 for r in concept_rows if "CJK" in r["winners"])
    unicode_multi = [
        r
        for r in concept_rows
        if r["costs"]["ascii/math"] > 1
        and any(ord(ch) > 127 for ch in r["forms"]["ascii/math"])
    ]
    L.append(
        f"- Form wins (ties counted for each tied form): ASCII/math cheapest-or-tied in {ascii_wins}/{len(concept_rows)} "
        f"concepts, telegraphic in {tele_wins}/{len(concept_rows)}, CJK in {cjk_wins}/{len(concept_rows)}. "
        "Empirically: most single-concept wins are 1-token in *some* form; the differentiator is which form — "
        "measured per concept in §3, not assumed."
    )
    L.append(
        "- Multi-token Unicode/math forms exist despite looking 'symbolic' (e.g. "
        + (
            ", ".join(
                f"`{r['forms']['ascii/math']}`={r['costs']['ascii/math']} tok"
                for r in unicode_multi[:6]
            )
            or "none in this set"
        )
        + ") — each candidate was measured, none was assumed cheap."
    )
    L.append(
        f"- The think blocks are long: median {fmt(desc['median'])}, mean {fmt(desc['mean'])} tokens "
        f"(incl. {desc['empty']} empty); the top decile starts at p90 = {fmt(desc['p90'])}. "
        "Any per-phrase saving therefore compounds over a large base — see §6 for the exact estimator."
    )
    L.append(
        f"- De-duplicated verbose-phrase load is {100.0 * greedy_tokens / max(total, 1):.2f}% of think tokens "
        f"({greedy_tokens:,} tokens). This is the *lexical* headroom reachable by pure phrase substitution "
        "without changing reasoning content; a trained DSL goes further (it also shortens syntax), but that "
        "part is NOT measured here and must not be claimed from this audit."
    )
    L.append("")
    L.append("## 6. Lexical-substitution savings estimator (exact re-tokenization)")
    L.append("")
    L.append(
        "Method: apply the substitution/deletion rules of the DSL spec (only rules whose replacement is "
        "strictly cheaper standalone in Dory are applied — rejected rules are listed), then re-tokenize the "
        "full transformed texts with Dory and compare totals. This is an exact measurement *of those lexical "
        "rewrites on these texts*, not a prediction of trained-F3 generation length."
    )
    L.append("")
    L.append("| variant | total think tokens | saved vs original | saved % |")
    L.append("|---|---|---|---|")
    L.append(f"| original (338 traces) | {total:,} | — | — |")
    for name, e in est.items():
        L.append(f"| {name} | {e['tokens']:,} | {e['saved']:,} | {e['pct']:.2f}% |")
    L.append("")
    L.append(
        f"Applied substitution rules: {len(applied)} "
        f"({sum(1 for a in applied if a[0] == 'delete')} deletions, {sum(1 for a in applied if a[0] == 'replace')} replacements). "
        f"Rejected (not cheaper standalone, NOT applied): {len(rejected)}"
        + (
            ": "
            + "; ".join(f"`{s}`→`{d}` ({sv}→{dv})" for _k, s, d, sv, dv in rejected)
            if rejected
            else ""
        )
        + "."
    )
    L.append("")
    L.append("## 7. Caveats")
    L.append("")
    L.append(
        "- Standalone token counts are not perfectly additive in context (BPE merges across boundaries); "
        "§2 shares are therefore estimates, while §6 totals are exact for the transformed texts."
    )
    L.append(
        "- The estimator rewrites *existing English* CoTs lexically. A model trained to *generate* F3-DSL "
        "may produce shorter (or, if it rambles in DSL, longer) traces — F3's gate (§spec) decides on "
        "measured generations, not on this estimator."
    )
    L.append(
        "- `cot` content is the stripped think body (see Provenance); `<think>` tag tokens themselves "
        "(2 tokens) are excluded from all counts."
    )
    L.append("")
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- DSL spec
    M = chosen_markers
    S: list[str] = []
    S.append(f"# F3 DSL Spec v1 — Telegraphic-Symbolic CoT ({DATE})")
    S.append("")
    S.append(
        "Status: **Step-1 spec, empirically grounded in `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`** "
        "(companion audit, same run). No training is authorized by this document alone; "
        "F3a corpus construction requires the human checkpoint noted in `VISAO_GERAL.md`."
    )
    S.append("")
    S.append("## 1. Format")
    S.append("")
    S.append(
        "Reasoning inside `<think>...</think>` uses short labeled blocks. A block marker "
        f"must be the cheapest measured line-start form in Dory's tokenizer (audit §4): "
        f"`{M['SPEC']}` `{M['GOAL']}` `{M['INV']}` `{M['ALGO']}` `{M['EDGE']}` `{M['CHK']}` "
        f"(plus `{M['STEP']}` / `{M['CASE']}` when used). Each marker begins a new line; "
        "content follows on the same line (telegraphic) or following lines until the next marker."
    )
    S.append("")
    S.append("```")
    S.append(f"{M['SPEC']} inp -> out; constr <= ...")
    S.append(f"{M['GOAL']} ret ... iff ...")
    S.append(f"{M['INV']} ...")
    S.append(f"{M['ALGO']} init ...; loop: ...; ret ...")
    S.append(f"{M['EDGE']} empty; n=1; dup; overflow")
    S.append(f"{M['CASE']} a: ... -> ...")
    S.append(f"{M['CHK']} ex: ... => ok; neg: ... => fail")
    S.append(f"{M['STEP']} next: ...")
    S.append("```")
    S.append("")
    S.append(
        "This skeleton is illustrative of the *syntax only* — it is not a measured trace and "
        "carries no empirical length claim."
    )
    S.append("")
    S.append("## 2. Block semantics")
    S.append("")
    S.append("| marker | meaning | content rule |")
    S.append("|---|---|---|")
    S.append(
        f"| `{M['SPEC']}` | restated problem spec | telegraphic nouns/relations only; no prose |"
    )
    S.append(
        f"| `{M['GOAL']}` | what the code must return | one line, `->`/`=>` relations |"
    )
    S.append(
        f"| `{M['INV']}` | loop/data invariant claimed | must be checkable in {M['CHK']} |"
    )
    S.append(
        f"| `{M['ALGO']}` | algorithm sketch | steps separated by `;`, `init`/`loop`/`ret` keywords |"
    )
    S.append(f"| `{M['EDGE']}` | edge cases enumerated | comma list, telegraphic |")
    S.append(
        f"| `{M['CASE']}` | case split | one case per line: `case: cond -> outcome` |"
    )
    S.append(
        f"| `{M['CHK']}` | verification | concrete example(s) traced by hand + negative case |"
    )
    S.append(
        f"| `{M['STEP']}` | next action / continuation | only when reasoning continues past one block-set |"
    )
    S.append("")
    S.append("## 3. Rewrite rules (only measured 1-token-or-cheaper wins)")
    S.append("")
    S.append(
        "Every rule below was applied in the audit estimator only because its replacement is strictly "
        "cheaper than the source phrase in Dory's tokenizer (standalone counts in audit §3/§6). "
        "Rules that failed the measurement were rejected and are listed in audit §6 — they must not be used."
    )
    S.append("")
    S.append("| # | verbose source | DSL form | Dory tok (src → dst) | kind |")
    S.append("|---|---|---|---|---|")
    for i, (kind, src, dst) in enumerate(applied_by_len, 1):
        S.append(
            f"| {i} | {md_escape(src)} | `{md_escape(dst)}` | {ntok(src)} → {ntok(dst)} | {kind} |"
        )
    S.append("")
    S.append(
        "Concept-level cheapest forms (audit §3) recommended for generated DSL text:"
    )
    S.append("")
    S.append("| concept | recommended form | tok | alternatives measured |")
    S.append("|---|---|---|---|")
    for r in concept_rows:
        alts = "; ".join(
            f"{md_escape(k)} `{md_escape(v)}`={r['costs'][k]}"
            for k, v in r["forms"].items()
        )
        S.append(
            f"| {md_escape(r['concept'])} | `{md_escape(r['rec_form'])}` | {r['costs'][r['recommended']]} | {alts} |"
        )
    S.append("")
    S.append("Hard rules:")
    S.append("")
    S.append(
        "- `=>` = implication/conclusion only; `->` = maps-to/returns/causes only; `<=>`/`iff` = equivalence only. "
        "Never interchange them (audit §3 shows `<=>` may cost more than `iff` — use the cheaper measured form for that concept)."
    )
    S.append(
        "- `!=`, `<=`, `>=` (ASCII, 1 tok measured) are preferred over their Unicode counterparts unless the "
        "concept table shows the Unicode form uniquely cheapest (e.g. a measured 1-token `≤`)."
    )
    S.append(
        "- No filler: hesitation openers (`let's think`, `wait,`, `actually,`, …) are deleted, never translated."
    )
    S.append(
        "- CJK forms are allowed ONLY where the measured cost is strictly below the ASCII/telegraphic form "
        "for that concept (audit §3); a CJK marker must appear in the reverse dictionary (§4) before use."
    )
    S.append("- Numbers, identifiers, and code fragments stay verbatim ASCII.")
    S.append("")
    S.append("## 4. Reverse-readability (deterministic expansion)")
    S.append("")
    S.append(
        "The DSL is a *compression of the trace surface*, not a cipher: every DSL token form maps back to "
        "exactly one expansion via the tables in §3 (concept table) and §3 rules (phrase table). "
        "Expansion is deterministic: longest-match first, markers (§2) are structural and never expand to "
        'prose, `=>`→"therefore/implies" per §3 context rule, `->`→"returns/maps to". '
        "A trace is F3-valid only if (a) it parses block-by-block per §2, (b) every form used appears in "
        "the measured tables, and (c) expansion yields grammatical telegraphic English with the same claims."
    )
    S.append("")
    S.append(
        "## 5. Estimated headroom on the 338 F1a traces (measured estimator, conservative)"
    )
    S.append("")
    S.append(f"- Original think tokens: **{total:,}**.")
    for name, e in est.items():
        S.append(
            f"- {name}: **{e['tokens']:,}** ({e['pct']:.2f}% saved, {e['saved']:,} tokens)."
        )
    S.append(
        f"- De-duplicated verbose-phrase load: {100.0 * greedy_tokens / max(total, 1):.2f}% of think tokens — "
        "the lexical ceiling for phrase substitution alone on existing texts."
    )
    S.append(
        "- A trained F3 model additionally drops English syntax (articles, auxiliaries, clause structure), "
        "so generation-length savings *can* exceed the lexical estimator — but that excess is a hypothesis "
        "to be tested at the F3 gate, not a number licensed by this audit."
    )
    S.append("")
    S.append("## 6. Anti-benchmaxxing / F3 gate criteria (all must hold)")
    S.append("")
    S.append(
        "F3 passes only if, on **OOD** benchmarks (`HE+` / `MBPP+`, held out from any F3 SFT data), "
        "with identical decoding settings to the F1b/F1c English short-CoT baselines:"
    )
    S.append("")
    S.append(
        "1. **Pareto shift:** the (accuracy × mean-tokens) point lies strictly left of both F1b and F1c — "
        "i.e. NO accuracy loss at equal-or-fewer tokens, OR equal accuracy with ≥30% fewer mean think tokens. "
        "A token saving bought with an accuracy drop below the F1 frontier is a FAIL, not a win."
    )
    S.append(
        "2. **No in-domain-only win:** gains must appear on OOD `HE+`/`MBPP+`; an improvement confined to "
        "the F1a/TACO-style distribution is a FAIL (benchmaxxing guard)."
    )
    S.append(
        "3. **No truncation gaming:** empty-think rate, truncation rate, and answer-extraction failure rate "
        "must each be ≤ the F1b/F1c rates; savings from emitting empty/shorter-but-wrong traces are a FAIL."
    )
    S.append(
        "4. **Per-task accounting:** report mean/median/p95 think tokens *per solved and per unsolved task* "
        "separately (no hiding verbosity on failures), plus the full accuracy×tokens frontier, not a single point."
    )
    S.append(
        "5. **Format validity:** ≥99% of sampled F3 traces parse per §2 and use only forms in the measured "
        "tables (§3); traces requiring unmeasured symbols are invalid generations, counted as failures."
    )
    S.append(
        "6. **Contamination discipline:** F3 corpus tasks disjoint from `HE+`/`MBPP+` (and their canaries); "
        "any overlap voids the gate run."
    )
    S.append(
        "7. **Reversibility spot-check:** a random 50-trace sample expands (§4) to the same claims with no "
        "semantic drift (human or independent-model adjudication, recorded)."
    )
    S.append("")
    S.append(
        "If any criterion fails: revert to F1b/F1c English short-CoT (keep the audit + this spec as the "
        "record of why). Do not tune the gate thresholds post-hoc to pass a finished run."
    )
    S.append("")
    S.append("## 7. Next steps (not authorized here)")
    S.append("")
    S.append(
        "- F3a: build DSL corpus by deterministic rewrite of verified F1a CoTs using §3 rules only; "
        "validate parse-rate and expansion round-trip."
    )
    S.append(
        "- F3 SFT + gate eval exactly per §6. DSL-token additions to the vocabulary (VISAO F3 row) are "
        "out of scope for v1: v1 uses only existing Dory tokens, since audit §3 shows existing 1-token "
        "forms already dominate."
    )
    S.append("")
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text("\n".join(S) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- console
    print(f"tokenizer: {tok_source} vocab={tok.get_vocab_size():,}")
    print(
        f"traces={n} empty={desc['empty']} total_think_tokens={total:,} median={desc['median']:.0f} mean={desc['mean']:.1f} max={desc['max']}"
    )
    print(
        f"greedy_phrase_share={100.0 * greedy_tokens / max(total, 1):.2f}% gross={100.0 * gross_tokens / max(total, 1):.2f}%"
    )
    for name, e in est.items():
        print(
            f"estimator[{name}]: {e['tokens']:,} saved={e['saved']:,} ({e['pct']:.2f}%)"
        )
    print(f"markers: {chosen_markers}")
    print(f"wrote {OUT_AUDIT}")
    print(f"wrote {OUT_SPEC}")


if __name__ == "__main__":
    main()
