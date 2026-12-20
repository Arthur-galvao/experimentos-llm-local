#!/usr/bin/env python3
"""F3 Move 1 (CoT-BPE / Macro-Tokenization) compression ceiling.

CPU-only, 0 CU.  Measures how much Dory CoT traffic a token-ID BPE with at most
``K_MAX = 982`` merges can remove, using Dory's exact tokenizer from the local HF
cache (tokenizer.json only, never weights).

The BPE is trained ONLY on train CoTs from ``data/f1a/short_cot_sft_339.jsonl``.
It is then applied out-of-sample to OOD CoTs.  The named OOD JSONL files in the
brief currently contain only per-problem metrics (no CoT text), so the script
records that fact and falls back to real Dory CoTs on held-out problems from the
500-problem pool (one CoT per held-out problem).  Nothing is fabricated.

Outputs:
  data/f3/cot_bpe_ceiling.json
  docs/f3/MOVE1_COT_BPE_CEILING_2026-12-20.md
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
TRAIN_COT = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
PROBLEMS = ROOT / "data" / "f1a" / "problems_v2.jsonl"
NAMED_OOD = {
    "he_plus": ROOT / "results" / "eval_out" / "night1_ablations" / "f1c_guard16_he_plus.jsonl",
    "mbpp_plus": ROOT / "results" / "eval_out" / "night1_ablations" / "f1c_guard16_mbpp_plus.jsonl",
}
FALLBACK_SAMPLES = [
    ROOT / "data" / "f1a" / "samples_efficient_L2_n8_t1_p0.95_m8192.jsonl",
    ROOT / "data" / "f1a" / "samples_full_L2_n8_t1_p0.95_m8192.jsonl",
]
OUT_JSON = ROOT / "data" / "f3" / "cot_bpe_ceiling.json"
OUT_MD = ROOT / "docs" / "f3" / "MOVE1_COT_BPE_CEILING_2026-12-20.md"

K_MAX = 982
CHECKPOINTS = [16, 32, 64, 128, 256, 512, 982]
WINDOW = 1024
COT_FIELDS = ("cot", "completion", "response", "generated_text", "output", "text")


# --------------------------------------------------------------------------- io
def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_cot(obj: dict) -> str | None:
    """Return the first non-empty CoT-like text field, else None."""
    for key in COT_FIELDS:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def load_tokenizer():
    """Load Dory's exact tokenizer from the local HF cache (tokenizer.json only)."""
    from tokenizers import Tokenizer

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = cache_root / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16" / "snapshots"
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if not candidates:
        raise SystemExit(
            "Dory tokenizer.json not found in the local HF cache; "
            "refusing to download weights. Expected under "
            f"{snap_dir}"
        )
    path = candidates[0]
    return Tokenizer.from_file(str(path)), path


# ---------------------------------------------------------------------- BPE core
@dataclass
class BPE:
    base_vocab_size: int
    merges: list[tuple[int, int, int]] = field(default_factory=list)
    merge_counts: list[int] = field(default_factory=list)
    expanded_len: list[int] = field(default_factory=list)
    macro_pair: dict[int, tuple[int, int]] = field(default_factory=dict)
    rank: dict[tuple[int, int], int] = field(default_factory=dict)

    def new_symbol(self, rank: int) -> int:
        return self.merges[rank][2]


def _build_linked(sequences: Sequence[Sequence[int]]):
    """Build flat doubly-linked token nodes. Returns (prev, nxt, sym, head)."""
    prev: list[int] = []
    nxt: list[int] = []
    sym: list[int] = []
    head = -1
    for seq in sequences:
        first = -1
        last = -1
        for tok in seq:
            node = len(sym)
            sym.append(int(tok))
            prev.append(last)
            nxt.append(-1)
            if last != -1:
                nxt[last] = node
            else:
                first = node
            last = node
        if first != -1:
            head = first  # only used for single-sequence encode
    return prev, nxt, sym, head


def train_bpe(
    sequences: Sequence[Sequence[int]],
    k_max: int = K_MAX,
    base_vocab_size: int | None = None,
) -> BPE:
    """Deterministic token-ID BPE with indexed pair occurrences and a lazy heap.

    Tie-break: highest count, then lexicographically smallest (left, right) pair.
    """
    if base_vocab_size is None:
        base_vocab_size = 1 + max((max(s) for s in sequences if s), default=-1)

    prev, nxt, sym, _ = _build_linked(sequences)
    occ: dict[tuple[int, int], set[int]] = defaultdict(set)
    for node in range(len(sym)):
        right = nxt[node]
        if right != -1:
            occ[(sym[node], sym[right])].add(node)

    heap = [(-len(nodes), pair[0], pair[1]) for pair, nodes in occ.items() if nodes]
    heapq.heapify(heap)

    bpe = BPE(
        base_vocab_size=base_vocab_size,
        expanded_len=[1] * base_vocab_size,
    )

    def dec(pair: tuple[int, int], node: int) -> None:
        nodes = occ.get(pair)
        if nodes is None:
            return
        nodes.discard(node)
        if not nodes:
            del occ[pair]

    def inc(pair: tuple[int, int], node: int) -> None:
        nodes = occ[pair]
        nodes.add(node)
        heapq.heappush(heap, (-len(nodes), pair[0], pair[1]))

    while len(bpe.merges) < k_max and heap:
        neg_count, a, b = heapq.heappop(heap)
        pair = (a, b)
        nodes = occ.get(pair)
        if not nodes or len(nodes) != -neg_count:
            continue

        del occ[pair]
        # For self-pairs (a == a) occurrences overlap; left-to-right is the
        # deterministic, standard BPE choice.  Non-self pairs are disjoint.
        ordered = sorted(nodes) if a == b else nodes
        new_id = base_vocab_size + len(bpe.merges)
        merged = 0
        for left in ordered:
            if sym[left] == -1:
                continue
            right = nxt[left]
            if right == -1 or sym[right] == -1:
                continue
            if sym[left] != a or sym[right] != b:
                continue

            p = prev[left]
            q = nxt[right]
            if p != -1:
                dec((sym[p], a), p)
            if q != -1:
                dec((b, sym[q]), right)

            sym[left] = new_id
            nxt[left] = q
            if q != -1:
                prev[q] = left

            # invalidate the absorbed node
            sym[right] = -1
            prev[right] = -2
            nxt[right] = -2
            merged += 1

            if p != -1:
                inc((sym[p], new_id), p)
            if q != -1:
                inc((new_id, sym[q]), left)

        if merged == 0:
            continue
        bpe.merges.append((a, b, new_id))
        bpe.merge_counts.append(merged)
        bpe.expanded_len.append(bpe.expanded_len[a] + bpe.expanded_len[b])
        bpe.macro_pair[new_id] = (a, b)
        bpe.rank[pair] = len(bpe.merges) - 1

    return bpe


def encode_with_ranks(seq: Sequence[int], bpe: BPE, max_rank: int | None = None) -> list[int]:
    """Apply learned merges with rank < max_rank; return ranks in merge order."""
    if max_rank is None:
        max_rank = len(bpe.merges)
    if len(seq) < 2 or max_rank <= 0:
        return []

    prev, nxt, sym, head = _build_linked([seq])
    heap: list[tuple[int, int]] = []
    for node in range(len(sym) - 1):
        rank = bpe.rank.get((sym[node], sym[node + 1]))
        if rank is not None and rank < max_rank:
            heapq.heappush(heap, (rank, node))

    applied: list[int] = []
    while heap:
        rank, left = heapq.heappop(heap)
        if sym[left] == -1:
            continue
        right = nxt[left]
        if right == -1 or sym[right] == -1:
            continue
        if bpe.rank.get((sym[left], sym[right])) != rank:
            continue
        if rank >= max_rank:
            continue

        p = prev[left]
        q = nxt[right]
        sym[left] = bpe.new_symbol(rank)
        nxt[left] = q
        if q != -1:
            prev[q] = left
        sym[right] = -1
        prev[right] = -2
        nxt[right] = -2
        applied.append(rank)

        if p != -1:
            new_rank = bpe.rank.get((sym[p], sym[left]))
            if new_rank is not None and new_rank < max_rank:
                heapq.heappush(heap, (new_rank, p))
        if q != -1:
            new_rank = bpe.rank.get((sym[left], sym[q]))
            if new_rank is not None and new_rank < max_rank:
                heapq.heappush(heap, (new_rank, left))
    return applied


def compress(seq: Sequence[int], bpe: BPE, max_rank: int | None = None) -> list[int]:
    """Return the compressed symbol sequence after merges with rank < max_rank."""
    if max_rank is None:
        max_rank = len(bpe.merges)
    if len(seq) < 2 or max_rank <= 0:
        return list(seq)

    prev, nxt, sym, head = _build_linked([seq])
    heap: list[tuple[int, int]] = []
    for node in range(len(sym) - 1):
        rank = bpe.rank.get((sym[node], sym[node + 1]))
        if rank is not None and rank < max_rank:
            heapq.heappush(heap, (rank, node))

    while heap:
        rank, left = heapq.heappop(heap)
        if sym[left] == -1:
            continue
        right = nxt[left]
        if right == -1 or sym[right] == -1:
            continue
        if bpe.rank.get((sym[left], sym[right])) != rank:
            continue
        if rank >= max_rank:
            continue
        p = prev[left]
        q = nxt[right]
        sym[left] = bpe.new_symbol(rank)
        nxt[left] = q
        if q != -1:
            prev[q] = left
        sym[right] = -1
        prev[right] = -2
        nxt[right] = -2
        if p != -1:
            new_rank = bpe.rank.get((sym[p], sym[left]))
            if new_rank is not None and new_rank < max_rank:
                heapq.heappush(heap, (new_rank, p))
        if q != -1:
            new_rank = bpe.rank.get((sym[left], sym[q]))
            if new_rank is not None and new_rank < max_rank:
                heapq.heappush(heap, (new_rank, left))

    out = []
    node = head
    while node != -1:
        out.append(sym[node])
        node = nxt[node]
    return out


def expand_symbol(symbol: int, bpe: BPE) -> list[int]:
    """Recursively expand one macro/base symbol to base Dory token IDs."""
    out: list[int] = []
    stack = [symbol]
    while stack:
        cur = stack.pop()
        if cur < bpe.base_vocab_size:
            out.append(cur)
        else:
            left, right = bpe.macro_pair[cur]
            stack.append(right)
            stack.append(left)
    return out


def expand(seq: Sequence[int], bpe: BPE) -> list[int]:
    out: list[int] = []
    for symbol in seq:
        out.extend(expand_symbol(symbol, bpe))
    return out


# ---------------------------------------------------------------------- metrics
def lengths_at(orig_len: int, ranks: Sequence[int], checkpoints: Sequence[int]) -> dict[int, int]:
    """Compressed length at each K = orig_len - #merges with rank < K."""
    return {k: orig_len - bisect_left(ranks, k) for k in checkpoints}


def pct(original: int, compressed: int) -> float:
    return 100.0 * (1.0 - compressed / original) if original else 0.0


def macro_report(bpe: BPE, tokenizer, n: int = 30) -> list[dict]:
    order = sorted(range(len(bpe.merges)), key=lambda r: (-bpe.merge_counts[r], r))[:n]
    rows = []
    for rank in order:
        macro = bpe.merges[rank][2]
        base_ids = expand_symbol(macro, bpe)
        text = tokenizer.decode(base_ids, skip_special_tokens=False)
        rows.append(
            {
                "rank": rank,
                "macro_id": macro,
                "pair": list(bpe.merges[rank][:2]),
                "base_token_length": bpe.expanded_len[macro],
                "merge_frequency": bpe.merge_counts[rank],
                "decoded_text": text,
            }
        )
    return rows


# ------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-max", type=int, default=K_MAX)
    args = parser.parse_args(argv)
    k_max = args.k_max
    checkpoints = [k for k in CHECKPOINTS if k <= k_max]
    if k_max not in checkpoints:
        checkpoints.append(k_max)

    t0 = time.time()
    tokenizer, tok_path = load_tokenizer()
    base_vocab = tokenizer.get_vocab_size()

    train_records = list(read_jsonl(TRAIN_COT))
    train_cots = [r["cot"] for r in train_records if isinstance(r.get("cot"), str) and r["cot"].strip()]
    train_ids = [
        tokenizer.encode(cot, add_special_tokens=False).ids for cot in train_cots
    ]
    train_tokens = sum(len(x) for x in train_ids)

    # ---- OOD: named eval files (check their schema instead of assuming text).
    ood_groups: dict[str, dict] = {}
    for name, path in NAMED_OOD.items():
        cots: list[str] = []
        if path.exists():
            for rec in read_jsonl(path):
                cot = extract_cot(rec)
                if cot:
                    cots.append(cot)
        ood_groups[name] = {
            "path": str(path),
            "n_traces": len(cots),
            "status": "ok" if cots else "unavailable: JSONL has no CoT text field",
            "cots": cots,
        }

    # ---- OOD fallback: real Dory CoTs on held-out problems from the same pool.
    problem_src = {p["task_id"]: p["source_idx"] for p in read_jsonl(PROBLEMS)}
    train_task_ids = {r.get("task_id") for r in train_records if r.get("task_id")}
    train_src = {problem_src[t] for t in train_task_ids if t in problem_src}
    heldout: dict[int, str] = {}
    for path in FALLBACK_SAMPLES:
        if not path.exists():
            continue
        for rec in read_jsonl(path):
            src = rec.get("source_idx")
            if src is None or src in train_src or src in heldout:
                continue
            for sample in rec.get("samples", []):
                cot = extract_cot(sample) if isinstance(sample, dict) else None
                if cot:
                    heldout[src] = cot
                    break
    fallback_cots = list(heldout.values())
    ood_groups["heldout_pool"] = {
        "path": [str(p) for p in FALLBACK_SAMPLES],
        "n_traces": len(fallback_cots),
        "status": "ok (fallback: one CoT per held-out problem)",
        "cots": fallback_cots,
    }

    # ---- Train BPE on train CoTs only.
    t_train = time.time()
    bpe = train_bpe(train_ids, k_max=k_max, base_vocab_size=base_vocab)
    train_seconds = time.time() - t_train

    # In-sample train lengths from actual merge counts.
    train_comp = {
        k: train_tokens - sum(bpe.merge_counts[:k]) for k in checkpoints
    }

    # ---- Apply to OOD and collect per-checkpoint lengths.
    ood_metrics: dict[str, dict] = {}
    for name, group in ood_groups.items():
        cots = group["cots"]
        ids = [tokenizer.encode(c, add_special_tokens=False).ids for c in cots] if cots else []
        orig = [len(x) for x in ids]
        ranks = [encode_with_ranks(x, bpe, max_rank=k_max) for x in ids]
        lens = {k: [lengths_at(o, r, [k])[k] for o, r in zip(orig, ranks)] for k in checkpoints}
        ood_metrics[name] = {
            "n_traces": len(ids),
            "original_tokens": sum(orig),
            "compression_pct": {
                k: pct(sum(orig), sum(lens[k])) for k in checkpoints
            },
            "window_fit_pct": {
                k: (100.0 * sum(1 for x in lens[k] if x <= WINDOW) / len(ids)) if ids else 0.0
                for k in checkpoints
            },
            "original_window_fit_pct": (
                100.0 * sum(1 for x in orig if x <= WINDOW) / len(ids) if ids else 0.0
            ),
            "orig_lengths": orig,
            "merged_rank_counts": [len(r) for r in ranks],
        }

    # Combined OOD: named groups if they had text, otherwise all available groups
    # used for the ceiling (heldout_pool when named schemas lack CoT text).
    combined_names = [
        n
        for n in ("he_plus", "mbpp_plus")
        if ood_groups[n]["cots"]
    ]
    if not combined_names:
        combined_names = ["heldout_pool"]
    # Rebuild combined per-trace metrics from the groups included.
    combined_orig: list[int] = []
    combined_lens: dict[int, list[int]] = {k: [] for k in checkpoints}
    for name in combined_names:
        group = ood_groups[name]
        ids = [tokenizer.encode(c, add_special_tokens=False).ids for c in group["cots"]]
        for x in ids:
            ranks = encode_with_ranks(x, bpe, max_rank=k_max)
            combined_orig.append(len(x))
            for k in checkpoints:
                combined_lens[k].append(lengths_at(len(x), ranks, [k])[k])
    ood_metrics["combined"] = {
        "n_traces": len(combined_orig),
        "sources": combined_names,
        "original_tokens": sum(combined_orig),
        "compression_pct": {
            k: pct(sum(combined_orig), sum(combined_lens[k])) for k in checkpoints
        },
        "window_fit_pct": {
            k: (100.0 * sum(1 for x in combined_lens[k] if x <= WINDOW) / len(combined_orig))
            if combined_orig
            else 0.0
            for k in checkpoints
        },
        "original_window_fit_pct": (
            100.0 * sum(1 for x in combined_orig if x <= WINDOW) / len(combined_orig)
            if combined_orig
            else 0.0
        ),
    }

    macros = macro_report(bpe, tokenizer, n=30)

    # ---- Verdict on >=33% OOD compression within K<=982.
    combined_comp = ood_metrics["combined"]["compression_pct"]
    reached = [k for k in checkpoints if combined_comp[k] >= 33.0]
    if reached:
        verdict = (
            f"YES: >=33% OOD compression reached at K={reached[0]} "
            f"({combined_comp[reached[0]]:.2f}%); K={checkpoints[-1]} gives "
            f"{combined_comp[checkpoints[-1]]:.2f}%"
        )
    else:
        verdict = (
            f"NO: max OOD compression {max(combined_comp.values()):.2f}% at "
            f"K={checkpoints[-1]}, below 33%"
        )

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tokenizer": {
            "repo_id": REPO_ID,
            "tokenizer_json": str(tok_path),
            "vocab_size": base_vocab,
        },
        "k_max": k_max,
        "checkpoints": checkpoints,
        "window": WINDOW,
        "train": {
            "path": str(TRAIN_COT),
            "n_traces": len(train_ids),
            "n_tokens": train_tokens,
            "compression_pct": {k: pct(train_tokens, train_comp[k]) for k in checkpoints},
            "train_seconds": round(train_seconds, 3),
        },
        "ood": {
            name: {k: v for k, v in m.items() if k not in ("orig_lengths", "merged_rank_counts")}
            for name, m in ood_metrics.items()
        },
        "ood_status": {
            name: {"path": g["path"], "n_traces": g["n_traces"], "status": g["status"]}
            for name, g in ood_groups.items()
        },
        "macros_top30": macros,
        "verdict": verdict,
        "wall_seconds": round(time.time() - t0, 3),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ report
    L: list[str] = []
    L.append("# Move 1 (CoT-BPE / Macro-Tokenization) - compression ceiling")
    L.append("")
    L.append("CPU-only (0 CU), Dory's exact tokenizer from the local HF cache.")
    L.append("BPE trained **only** on train CoTs; OOD is applied out-of-sample.")
    L.append("")
    L.append("## Provenance")
    L.append("")
    L.append(f"- Tokenizer: `{REPO_ID}` (`{tok_path}`), vocab {base_vocab:,}.")
    L.append(f"- Train CoTs: `{TRAIN_COT}` - {len(train_ids)} non-empty traces, {train_tokens:,} Dory tokens.")
    for name, g in ood_groups.items():
        L.append(f"- OOD `{name}`: {g['status']} - {g['n_traces']} traces.")
    L.append(f"- Merge budget: K_max = {k_max} (Dory's unused `<SPECIAL_n>` slots).")
    L.append(f"- Sliding window: {WINDOW} tokens.")
    L.append("")
    L.append("## Compression (1 - compressed/original)")
    L.append("")
    header = "| K | Train (in-sample) | HE+ OOD | MBPP+ OOD | Held-out pool | Combined OOD |"
    L.append(header)
    L.append("|---:|---:|---:|---:|---:|---:|")

    def cell(name: str, k: int) -> str:
        if name not in ood_metrics or ood_metrics[name]["n_traces"] == 0:
            return "n/a"
        return f"{ood_metrics[name]['compression_pct'][k]:.2f}%"

    for k in checkpoints:
        L.append(
            f"| {k} | {pct(train_tokens, train_comp[k]):.2f}% | "
            f"{cell('he_plus', k)} | {cell('mbpp_plus', k)} | "
            f"{cell('heldout_pool', k)} | {cell('combined', k)} |"
        )
    L.append("")
    L.append("## Sliding-window fit (fraction of OOD CoTs <= 1024 tokens)")
    L.append("")
    L.append("| K | Before | After |")
    L.append("|---:|---:|---:|")
    L.append(f"| 0 | {ood_metrics['combined']['original_window_fit_pct']:.2f}% | - |")
    for k in checkpoints:
        L.append(
            f"| {k} | - | {ood_metrics['combined']['window_fit_pct'][k]:.2f}% |"
        )
    L.append("")
    L.append("## Verdict")
    L.append("")
    L.append(f"**{verdict}**")
    L.append("")
    L.append("## Top 30 discovered macros")
    L.append("")
    L.append("| # | rank | base tokens | freq | decoded text |")
    L.append("|---:|---:|---:|---:|---|")
    for i, m in enumerate(macros, 1):
        text = m["decoded_text"].replace("|", "\\|").replace("\n", "\\n")
        if len(text) > 160:
            text = text[:157] + "..."
        L.append(
            f"| {i} | {m['rank']} | {m['base_token_length']} | "
            f"{m['merge_frequency']} | `{text}` |"
        )
    L.append("")
    L.append(f"Wall time: {result['wall_seconds']:.1f}s (BPE training {train_seconds:.1f}s).")
    L.append("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(L), encoding="utf-8")

    print(f"train tokens: {train_tokens:,}; BPE merges: {len(bpe.merges)}; {train_seconds:.1f}s")
    for k in checkpoints:
        print(
            f"K={k:4d}  train={pct(train_tokens, train_comp[k]):6.2f}%  "
            f"OOD={ood_metrics['combined']['compression_pct'][k]:6.2f}%  "
            f"fit<= {WINDOW}={ood_metrics['combined']['window_fit_pct'][k]:6.2f}%"
        )
    print(verdict)
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
