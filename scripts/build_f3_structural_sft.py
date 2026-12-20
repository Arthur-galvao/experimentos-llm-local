#!/usr/bin/env python3
"""Phase F3 Structural-Telegraphic CoT Corpus Builder (CPU-only, 0 CU).

Builds data/f3/f3_structural_sft_338.jsonl from data/f1a/short_cot_sft_339.jsonl
by structural CoT distillation (deterministic, no LLM, no GPU):

  1. Strip fenced code drafts inside <think> (the verified code is in `answer`).
  2. Drop lines that appear verbatim inside `answer`, format-meta narration
     (backticks / delimiters / "final answer format" deliberation), long dry-run
     arithmetic traces, pure hesitation sentences, and tentative sentences in a
     paragraph that a later "Wait/Actually/Hold on" sentence supersedes.
  3. If the survivor still exceeds --target-ratio of the original character
     budget, greedily keep the highest-scoring sentences (spec / invariant /
     formula / algorithm keywords, numbers, operators; position bonuses;
     tentativeness and length penalties; near-duplicate suppression), then
     restore original order and paragraph boundaries.
  4. Label paragraph blocks with F3-v1 markers (spec:/inv:/ALGO:/edge:/chk:)
     and apply ONLY rewrites verified strictly cheaper under Dory's real
     tokenizer (standalone re-measurement at runtime; spec section 3 rules).

Safety guards:
  - `answer` bit-identical for every row (byte-for-byte from the source).
  - A non-empty `cot` is NEVER emptied: minimum 24 Dory tokens preserved
    (fallback = original sentences, lexical rewrites only). The 78 existing
    empty-`cot` rows pass through untouched unless --no-empty-cot drops them.
  - Only `cot` (+ its token-count fields n_cot_tokens/n_total_tokens, updated
    to the measured new values) changes; every other field is preserved, so
    the output is a drop-in dataset for scripts/f1b_sft_lora_colab.py
    (--dataset data/f3/f3_structural_sft_338.jsonl), whose
    _row_to_messages() reads user/problem + cot/answer (f1b lines 294-300).

Modes:
  --mode structural-prune   deterministic builder (default workhorse)
  --mode llm-distill        STUB: prints the teacher prompt template (F3 DSL
                            spec v1 sections 1-3) and exits; writes no dataset.
                            Reserved for a future OpenCode/teacher batch run.

Token counts are exact: Dory tokenizer.json from the HF cache (same source as
scripts/f3_tokenizer_audit.py), encode_batch(add_special_tokens=False).
If the tokenizer cannot be obtained, exits non-zero and writes NOTHING.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_OUT = ROOT / "data" / "f3" / "f3_structural_sft_338.jsonl"
DEFAULT_STATS = ROOT / "data" / "f3" / "stats_f3.json"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
MIN_COT_TOKENS = 24

# Spec section 3 lexical rules (candidate list; applied ONLY if the replacement
# is strictly cheaper standalone under Dory, re-measured at runtime).
SUBSTITUTIONS: list[tuple[str, str]] = [
    ("it is important to note that", "note:"),
    ("for each element", "each"),
    ("for each", "each"),
    ("for all", "all"),
    ("if and only if", "iff"),
    ("therefore", "so"),
    ("hence", "so"),
    ("however", "but"),
    ("we need to", "need:"),
    ("we must", "must"),
    ("we should", "must"),
    ("we can use", "use:"),
    ("we can", "can"),
    ("let us consider", "let:"),
    ("let's consider", "let:"),
    ("suppose that", "given:"),
    ("in order to", "to"),
    ("such that", ":"),
    ("we initialize", "init"),
    ("make sure that", "chk:"),
]
DELETE_PHRASES: list[str] = [
    "we need to think about",
    "let's think about",
    "let's think",
    "let me think",
    "in other words,",
    "actually,",
    "hold on",
    "wait,",
    "okay,",
    "hmm,",
]

# Format-meta narration: deliberation ABOUT the output envelope, not the problem.
META_RE = re.compile(
    r"(backticks?|delimiters?|triple backtick|code block only|enclose your code"
    r"|provided format|final answer format|format with backticks|code within"
    r"|final only code|user asks|final program|provide final|code only\?"
    r"|answer user|no extra text outside|we are in tool|in (the )?final channel"
    r"|when (the )?python program runs|reads? (the )?inputs? (and|,) )",
    re.IGNORECASE,
)
TRACE_RE = re.compile(r"(\d+\s*->\s*\d+|=>\s*\d+|\[\d+(,\s*\d+){2,}\])")
TENT_RE = re.compile(r"\b(maybe|probably|perhaps|presumably|might be|not sure|unclear)\b", re.IGNORECASE)
CORRECT_RE = re.compile(r"^\s*(wait|actually|hold on|let me rethink|no,|but actually|hmm)[,\.\s]", re.IGNORECASE)
HESIT_RE = re.compile(r"(let's think|let me think|^\s*(wait|actually|okay|hmm|hold on)\b)", re.IGNORECASE)
KEY_RE = re.compile(
    r"(invariant|iff|condition|must|return|<=|>=|!=|:=|->|=>|modulo|binary search"
    r"|greedy|recursion|sort|prefix|suffix|monotonic|complexity|edge|empty|duplicate"
    r"|overflow|constraint|initiali[sz]e|loop|iterate|count|sum|permutation|graph"
    r"|tree|dynamic programming)",
    re.IGNORECASE,
)
FENCED_RE = re.compile(r"```(?:python)?\n.*?```", re.DOTALL)


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_tokenizer():
    """Dory tokenizer, same sources as f3_tokenizer_audit.py (cache, else file-only download)."""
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


def phrase_re(phrase: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9_'])" + re.escape(phrase) + r"(?![A-Za-z0-9_'])", re.IGNORECASE)


def split_sents(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def sent_score(s: str, idx: int, n: int) -> float:
    sc = 1.5 * len(KEY_RE.findall(s))
    if re.search(r"\d", s):
        sc += 1.0
    if re.search(r"[=+\-*/%<>()\[\]{}]", s):
        sc += 0.7
    if idx < 3:
        sc += 1.0
    if n and idx >= n - 2:
        sc += 0.5
    if TENT_RE.search(s):
        sc -= 2.0
    sc -= len(s) / 250.0
    return sc


def label_para(txt: str, used: set[str], is_first: bool) -> str | None:
    """One F3-v1 marker per paragraph kind, each marker used at most once."""
    t = txt.lower()
    cand = None
    if "edge case" in t or "special case" in t:
        cand = "edge:"
    elif "invariant" in t:
        cand = "inv:"
    elif any(k in t for k in ("algorithm", "binary search", "greedy", "dynamic programming", "recursion", "iterate", "loop")):
        cand = "ALGO:"
    elif any(k in t for k in ("verify", "double-check", "double check")) or t.startswith("check"):
        cand = "chk:"
    if cand and cand not in used:
        used.add(cand)
        return cand
    if is_first and "spec:" not in used:
        used.add("spec:")
        return "spec:"
    return None


class Pruner:
    def __init__(self, tok) -> None:
        self.tok = tok
        self.counters = {
            "fenced_blocks_removed": 0,
            "meta_sentences_removed": 0,
            "answer_verbatim_sentences_removed": 0,
            "backtracked_sentences_removed": 0,
            "dryrun_trace_sentences_removed": 0,
            "hesitation_sentences_removed": 0,
            "budget_sentences_removed": 0,
            "near_dup_sentences_removed": 0,
        }
        # Verified-only lexical rules: strictly cheaper standalone under Dory.
        self.sub_res = []
        self.verified_subs: list[tuple[str, str, int, int]] = []
        self.rejected_subs: list[tuple[str, str, int, int]] = []
        for src, dst in SUBSTITUTIONS:
            cs, cd = self.ntok(src), self.ntok(dst)
            if cd < cs:
                self.sub_res.append((phrase_re(src), dst))
                self.verified_subs.append((src, dst, cs, cd))
            else:
                self.rejected_subs.append((src, dst, cs, cd))
        self.del_res = [phrase_re(p) for p in DELETE_PHRASES]

    def ntok(self, s: str) -> int:
        return len(self.tok.encode(s, add_special_tokens=False).ids) if s else 0

    def apply_lexical(self, txt: str) -> str:
        for rx in self.del_res:
            txt = rx.sub("", txt)
        for rx, dst in self.sub_res:
            txt = rx.sub(dst, txt)
        txt = re.sub(r"[ \t]{2,}", " ", txt)
        txt = re.sub(r" *\n *", "\n", txt)
        return re.sub(r"\n{3,}", "\n\n", txt).strip()

    def hard_prune(self, cot: str, answer: str) -> list[list[str]]:
        blocks = FENCED_RE.findall(cot)
        self.counters["fenced_blocks_removed"] += len(blocks)
        cot = FENCED_RE.sub("", cot)
        ans_lines = {" ".join(l.split()) for l in str(answer or "").splitlines() if len(" ".join(l.split())) > 8}
        out: list[list[str]] = []
        for para in re.split(r"\n\s*\n", cot):
            if not para.strip():
                continue
            sents = split_sents(para.replace("\n", " "))
            corr = [i for i, s in enumerate(sents) if CORRECT_RE.match(s)]
            drop_backtrack: set[int] = set()
            for ci in corr:
                for j in range(ci):
                    if TENT_RE.search(sents[j]):
                        drop_backtrack.add(j)
            kept: list[str] = []
            trace_seen = 0
            for i, s in enumerate(sents):
                if i in drop_backtrack:
                    self.counters["backtracked_sentences_removed"] += 1
                    continue
                if META_RE.search(s):
                    self.counters["meta_sentences_removed"] += 1
                    continue
                if " ".join(s.split()) in ans_lines:
                    self.counters["answer_verbatim_sentences_removed"] += 1
                    continue
                if TRACE_RE.search(s):
                    trace_seen += 1
                    if trace_seen > 2:
                        self.counters["dryrun_trace_sentences_removed"] += 1
                        continue
                probe = s
                for rx in self.del_res:
                    probe = rx.sub("", probe)
                if len(probe.split()) < 4 and HESIT_RE.search(s):
                    self.counters["hesitation_sentences_removed"] += 1
                    continue
                if len(s.split()) <= 2 and not KEY_RE.search(s) and not re.search(r"\d", s):
                    self.counters["hesitation_sentences_removed"] += 1
                    continue
                kept.append(s)
            if kept:
                out.append(kept)
        return out

    def prune(self, cot: str, answer: str, target_ratio: float) -> str:
        if not str(cot or "").strip():
            return cot or ""
        paras = self.hard_prune(str(cot), answer)
        flat: list[tuple[int, int, str]] = [(pi, si, s) for pi, ss in enumerate(paras) for si, s in enumerate(ss)]
        if not flat:
            return self._min_guard(cot)
        budget_chars = int(len(str(cot)) * target_ratio)
        approx = sum(len(s) + 1 for _, _, s in flat)
        if approx > budget_chars:
            scores = [sent_score(s, i, len(flat)) for i, (_, _, s) in enumerate(flat)]
            order = sorted(range(len(flat)), key=lambda i: (-scores[i], i))
            keep: set[int] = set()
            used_chars = 0
            for i in order:
                L = len(flat[i][2]) + 1
                if i == 0 or used_chars + L <= budget_chars or not keep:
                    keep.add(i)
                    used_chars += L
            self.counters["budget_sentences_removed"] += len(flat) - len(keep)
            final: list[tuple[int, int, str]] = []
            seen_word_sets: list[set[str]] = []
            for i in sorted(keep):
                words = set(re.findall(r"[a-z0-9_]+", flat[i][2].lower()))
                if any(words and ws and len(words & ws) / max(1, len(words | ws)) > 0.82 for ws in seen_word_sets):
                    self.counters["near_dup_sentences_removed"] += 1
                    continue
                final.append(flat[i])
                seen_word_sets.append(words)
            flat = final or [flat[0]]
        by_para: dict[int, list[str]] = {}
        for pi, _si, s in flat:
            by_para.setdefault(pi, []).append(s)
        used_labels: set[str] = set()
        out_paras: list[str] = []
        for rank, pi in enumerate(sorted(by_para)):
            txt = " ".join(by_para[pi])
            lab = label_para(txt, used_labels, is_first=(rank == 0))
            out_paras.append(f"{lab} {txt}" if lab else txt)
        new = self.apply_lexical("\n\n".join(out_paras))
        if self.ntok(new) < MIN_COT_TOKENS:
            return self._min_guard(cot, new)
        return new

    def _min_guard(self, cot: str, fallback: str = "") -> str:
        """Never collapse a non-empty cot below MIN_COT_TOKENS (no induced nothink)."""
        base = self.apply_lexical(str(cot)) if self.ntok(fallback or "") < MIN_COT_TOKENS else fallback
        if self.ntok(base) >= MIN_COT_TOKENS:
            return base
        acc = ""
        for s in split_sents(base.replace("\n", " ")):
            acc = (acc + " " + s).strip()
            if self.ntok(acc) >= MIN_COT_TOKENS:
                break
        return acc or str(cot).strip()


def dist_stats(vals: list[int]) -> dict:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0, "min": 0, "max": 0, "total": 0}
    s = sorted(vals)
    k = (len(s) - 1) * 0.95
    f, c = math.floor(k), math.ceil(k)
    p95 = float(s[int(k)]) if f == c else float(s[f] + (s[c] - s[f]) * (k - f))
    return {
        "mean": round(statistics.mean(s), 1),
        "median": statistics.median(s),
        "p95": round(p95, 1),
        "min": int(s[0]),
        "max": int(s[-1]),
        "total": int(sum(s)),
    }


LLM_DISTILL_TEMPLATE = """\
You are generating F3-v1 telegraphic CoT (F3_DSL_SPEC_v1.md sections 1-3) for ONE
coding problem. Output ONLY the think content (no <think> tags, no prose outside).

Rules (measured winners only — never invent symbols):
- Line-start blocks: spec: goal: inv: ALGO: edge: CASE: chk: step: (one block-set per trace).
- Keywords: -> maps-to/returns, => conclusion/implies, iff equivalence, <= >= !=, each, all, init, loop, ret, mem, O(), dedup, contra, given:
- DELETE hesitation outright (let's think / wait, / actually, / okay, / hmm,): never translate it.
- Numbers, identifiers and code fragments stay verbatim ASCII.
- No format deliberation (backticks/delimiters/final-answer envelope): the verified
  code goes in `answer`, so sketch the algorithm only — do not draft full code in think.
- Target: preserve every algorithmic claim of the source trace in <=50% of its tokens;
  reversibility: expanding each form via spec section 3 must recover the same claims.

Problem:
{problem}

Source trace (English, to be distilled — keep the logic, drop backtracking,
duplicate code drafts, dry-run traces and format meta-narration):
{cot}

Distilled F3 trace:
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase F3 structural-telegraphic CoT corpus builder (CPU-only).")
    ap.add_argument("--mode", choices=["structural-prune", "llm-distill"], default="structural-prune")
    ap.add_argument("--input", default=str(DEFAULT_IN), help="source F1a JSONL")
    ap.add_argument("--output", "--output-jsonl", dest="output", default=str(DEFAULT_OUT))
    ap.add_argument("--stats", "--output-stats", dest="stats", default=str(DEFAULT_STATS))
    ap.add_argument("--target-ratio", type=float, default=0.45,
                    help="character budget for surviving sentences, fraction of original cot chars")
    ap.add_argument("--no-empty-cot", action="store_true",
                    help="drop empty-cot rows (default: keep all 338, incl. 78 nothink rows)")
    args = ap.parse_args()

    if args.mode == "llm-distill":
        # Stub for a future teacher batch: prints the template, writes NOTHING.
        print("[f3] llm-distill STUB (no dataset written). Future OpenCode/teacher batch:")
        print("     for each row, send LLM_DISTILL_TEMPLATE.format(problem=row['problem'], cot=row['cot'])")
        print("     to the teacher, keep its trace as the new `cot`, keep `answer` bit-identical,")
        print("     then re-run this script's token accounting before training.\n")
        print(LLM_DISTILL_TEMPLATE.format(problem="<problem statement>", cot="<english cot>"))
        return

    in_path, out_path, stats_path = Path(args.input), Path(args.output), Path(args.stats)
    if not in_path.is_file():
        die(f"input not found: {in_path}")
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        die(f"input empty: {in_path}")

    tok, tok_src = load_tokenizer()
    pruner = Pruner(tok)

    cots = [str(r.get("cot") or "") for r in rows]
    enc_before = tok.encode_batch(cots, add_special_tokens=False)
    before = [len(e.ids) for e in enc_before]

    new_cots: list[str] = []
    for i, row in enumerate(rows):
        cot = cots[i]
        if not cot.strip():
            new_cots.append(cot)
        else:
            new_cots.append(pruner.prune(cot, str(row.get("answer") or ""), args.target_ratio))

    enc_after_all = tok.encode_batch(new_cots, add_special_tokens=False)
    after_all = [len(e.ids) for e in enc_after_all]

    kept_rows: list[dict] = []
    kept_orig_idx: list[int] = []
    kept_before: list[int] = []
    kept_after: list[int] = []
    collapsed = 0
    answer_identical = 0
    for i, row in enumerate(rows):
        if args.no_empty_cot and not cots[i].strip():
            continue
        if cots[i].strip() and not new_cots[i].strip():
            collapsed += 1
        new_row = dict(row)  # preserve every field; only cot (+ its counts) changes
        new_row["cot"] = new_cots[i]
        if str(new_row.get("answer") or "") == str(row.get("answer") or ""):
            answer_identical += 1
        if row.get("n_cot_tokens") is not None:
            new_row["n_cot_tokens"] = after_all[i]
        try:
            if row.get("n_total_tokens") is not None:
                new_row["n_total_tokens"] = int(row["n_total_tokens"]) - (before[i] - after_all[i])
        except (TypeError, ValueError):
            pass
        kept_rows.append(new_row)
        kept_orig_idx.append(i)
        kept_before.append(before[i])
        kept_after.append(after_all[i])

    if collapsed:
        die(f"safety guard violated: {collapsed} non-empty cots collapsed to empty; nothing written")
    if answer_identical != len(kept_rows):
        die("safety guard violated: an answer changed; nothing written")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    nonempty_pairs = [(b, a) for b, a in zip(kept_before, kept_after) if b > 0]
    tb, ta = sum(kept_before), sum(kept_after)
    example_idx = next((i for i, b in enumerate(kept_before) if b > 0), 0)
    ex_row = kept_rows[example_idx]
    stats = {
        "phase": "F3",
        "mode": "structural-prune",
        "builder": "scripts/build_f3_structural_sft.py",
        "input": str(in_path),
        "output": str(out_path),
        "tokenizer": tok_src,
        "target_ratio_chars": args.target_ratio,
        "min_cot_tokens_guard": MIN_COT_TOKENS,
        "n_rows_in": len(rows),
        "n_rows_out": len(kept_rows),
        "drop_empty_cot": bool(args.no_empty_cot),
        "n_empty_cot_dropped": len(rows) - len(kept_rows) if args.no_empty_cot else 0,
        "n_nonempty_cot_out": sum(1 for b in kept_before if b > 0),
        "n_empty_cot_out": sum(1 for b in kept_before if b == 0),
        "collapsed_to_empty": collapsed,
        "answer_bit_identical_rows": answer_identical,
        "before_tokens_all": dist_stats(kept_before),
        "after_tokens_all": dist_stats(kept_after),
        "before_tokens_nonempty": dist_stats([b for b, _ in nonempty_pairs]),
        "after_tokens_nonempty": dist_stats([a for _, a in nonempty_pairs]),
        "reduction_pct_all": round(100.0 * (tb - ta) / tb, 2) if tb else 0.0,
        "reduction_pct_nonempty": round(
            100.0 * (sum(b for b, _ in nonempty_pairs) - sum(a for _, a in nonempty_pairs)) / max(1, sum(b for b, _ in nonempty_pairs)), 2
        ),
        "prune_counters": pruner.counters,
        "lexical_rules_verified_strictly_cheaper": [
            {"src": s, "dst": d, "src_tok": cs, "dst_tok": cd} for s, d, cs, cd in pruner.verified_subs
        ],
        "lexical_rules_rejected_not_applied": [
            {"src": s, "dst": d, "src_tok": cs, "dst_tok": cd} for s, d, cs, cd in pruner.rejected_subs
        ],
        "example": {
            "task_id": ex_row.get("task_id"),
            "tokens_before": kept_before[example_idx],
            "tokens_after": kept_after[example_idx],
            "before_snippet": cots[kept_orig_idx[example_idx]][:600],
            "after_snippet": str(ex_row.get("cot") or "")[:600],
        },
        "notes": [
            "answer preserved bit-identical; only cot (+n_cot_tokens/n_total_tokens counts) rewritten",
            "schema preserved for scripts/f1b_sft_lora_colab.py _row_to_messages (user/problem + cot/answer)",
            "token counts exact under Dory tokenizer.json; tags <think></think> excluded as in the audit",
        ],
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[f3] rows {len(kept_rows)}/{len(rows)} | answers bit-identical {answer_identical}/{len(kept_rows)} | collapsed-to-empty {collapsed}")
    print(f"[f3] think tokens before={tb} after={ta} reduction={stats['reduction_pct_all']}% (non-empty {stats['reduction_pct_nonempty']}%)")
    print(f"[f3] mean {stats['before_tokens_all']['mean']}->{stats['after_tokens_all']['mean']} median {stats['before_tokens_all']['median']}->{stats['after_tokens_all']['median']}")
    print(f"[f3] wrote {out_path}")
    print(f"[f3] wrote {stats_path}")


if __name__ == "__main__":
    main()
