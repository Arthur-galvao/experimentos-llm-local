#!/usr/bin/env python3
"""Move 37 Spherical Pareto Sweep v3: bottom-up compression at exact ratios.

Exp B v3 fixes the hyper-token count *ratio* instead of the count: for a CoT of
``L`` tokens and a block size ``m`` the CoT is partitioned into contiguous
blocks of exactly ``m`` tokens (the final remainder block may be shorter), so
the compressed length is ``ceil(L / m)`` and the compression ratio is exactly
``m:1`` (up to the remainder).  The sweep ``m in {2, 4, 8, 16, 32}`` maps the
accuracy/compression Pareto frontier.

Conditions
----------
Shared (once per prompt):
    C0_full           uncompressed full CoT (oracle, dNLL == 0)
    C8_drop_cot       CoT removed entirely (anti-ceiling check)
Per ratio ``m``:
    C4_salience       directional-salience weighted spherical mean per
                      ``m``-token block, rescaled to ``rho = median_norm(block)``
    C_keep_top1       pure token pruning: keep the single highest-salience
                      real token verbatim (hidden AND embedding, no averaging)
    C1_block_last     last real token of each block verbatim (recency baseline)
    C6_cross_shuffled C4_salience over ANOTHER prompt's CoT, length-matched to
                      ``ceil(L / m)`` blocks (negative control at ratio ``m``)

Metrics per (ratio, condition): ``n``, ``mean_compressed_cot_tokens``,
``effective_ratio``, ``top1``, ``top5``, ``kl_median``, ``kl_p95``,
``delta_nll_code`` and ``gap_recovery_pct`` (fraction of the C6 gap recovered).
At every ratio a paired, prompt-clustered bootstrap 95% CI of
``dNLL(C4_salience) - dNLL(C_keep_top1)`` decides AVERAGING_WINS / PRUNING_WINS
/ TIE.

Modes
-----
``--mode dry-run``  full synthetic end-to-end pipeline on CPU (0 CU, no torch)
``--mode run``      lazy ``import torch``; Dory via ``lib.dory.load_dory``

Examples (from the repo root)
-----------------------------
    python scripts/eval_move37_spherical_pareto_v3.py --mode dry-run
    python scripts/eval_move37_spherical_pareto_v3.py --mode run \
        --output-dir artifacts/f3/move37_spherical_pareto_v3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
MACRO_TOKEN_ID = 0  # placeholder id; embedding/hidden rows are overwritten per condition
DEFAULT_DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_RATIOS = "2,4,8,16,32"

SHARED_CONDITIONS: tuple[str, ...] = ("C0_full", "C8_drop_cot")
PER_RATIO_CONDITIONS: tuple[str, ...] = (
    "C4_salience",
    "C_keep_top1",
    "C1_block_last",
    "C6_cross_shuffled",
)
FULL_CONDITION = "C0_full"
DROP_COT_CONDITION = "C8_drop_cot"
SALIENCE_CONDITION = "C4_salience"
PRUNE_CONDITION = "C_keep_top1"
BLOCK_LAST_CONDITION = "C1_block_last"
CROSS_SHUFFLED_CONDITION = "C6_cross_shuffled"

AVERAGING_WINS = "AVERAGING_WINS"
PRUNING_WINS = "PRUNING_WINS"
TIE = "TIE"
NOT_APPLICABLE = "N/A"

ANTI_CEILING_MIN_DELTA_NLL = 0.10
PARETO_KNEE_THRESHOLDS = (75.0, 50.0)
SALIENCE_EPS = 1e-6


# ---------------------------------------------------------------------------
# NumPy math reused verbatim from v2 (CPU-testable, no torch)
# ---------------------------------------------------------------------------
def _as_vector_matrix(vecs: Iterable[Sequence[float]]) -> np.ndarray:
    """Strict (n, d) float64 matrix from an iterable of vectors."""
    arr = np.asarray(list(vecs), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"expected a sequence of vectors, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("empty vector set")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors must be finite")
    return arr


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < eps:
        raise ValueError("cannot normalize a zero/non-finite vector")
    return v / norm


def _weights(n: int, weights: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"weights has {w.shape[0]} entries, expected {n}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and non-negative")
    total = float(w.sum())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return w / total


def chordal_spherical_mean(
    vecs: Iterable[Sequence[float]],
    weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Extrinsic mean on S^{d-1}: ``justnorm(sum_i w_i h_i)`` (unit-norm output)."""
    arr = _as_vector_matrix(vecs)
    w = _weights(arr.shape[0], weights)
    return _unit(w @ arr)


def unit_rows(vecs: Iterable[Sequence[float]]) -> np.ndarray:
    """Row-normalize a (n, d) matrix to unit vectors."""
    arr = _as_vector_matrix(vecs)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("cannot normalize a zero vector")
    return arr / norms


def salience_weights(vecs: Iterable[Sequence[float]], eps: float = SALIENCE_EPS) -> np.ndarray:
    """Directional novelty ``w_i = 1 - <u_i, m> + eps``, normalized to sum 1."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    u = unit_rows(vecs)
    m = _unit(u.mean(axis=0))
    w = np.maximum(1.0 - u @ m + eps, eps)
    return w / w.sum()


def salience_spherical_mean(vecs: Iterable[Sequence[float]], eps: float = SALIENCE_EPS) -> np.ndarray:
    arr = _as_vector_matrix(vecs)
    return chordal_spherical_mean(arr, weights=salience_weights(arr, eps=eps))


def scale_to_rho(vec: Sequence[float] | np.ndarray, rho: float) -> np.ndarray:
    """Rescale ``vec`` to norm ``rho`` keeping its direction (nGPT norm rule)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(v)):
        raise ValueError("vector must be finite")
    rho = float(rho)
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("cannot rescale a zero vector")
    return v * (rho / norm)


def block_rho(embeddings: Iterable[Sequence[float]]) -> float:
    """``rho = median embedding norm`` of a block (v1's nGPT scale)."""
    arr = _as_vector_matrix(embeddings)
    norms = np.linalg.norm(arr, axis=1)
    rho = float(np.median(norms))
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("degenerate embedding block (rho <= 0)")
    return rho


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.shape[-1] == 0:
        raise ValueError("empty logits")
    if np.any(np.isnan(x)) or np.any(x == np.inf):
        raise ValueError("logits contain NaN or +inf")
    m = np.max(x, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    shifted = x - m
    with np.errstate(divide="ignore"):
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def kl_divergence_from_logits(
    p_logits: Sequence[float] | np.ndarray,
    q_logits: Sequence[float] | np.ndarray,
) -> float | np.ndarray:
    """Exact ``KL(softmax(p) || softmax(q))`` in float64, stable via log-softmax."""
    p = np.asarray(p_logits, dtype=np.float64)
    q = np.asarray(q_logits, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    if p.ndim == 0:
        raise ValueError("logits need a vocabulary axis")
    lp = _log_softmax(p)
    lq = _log_softmax(q)
    with np.errstate(invalid="ignore", over="ignore"):
        kl = np.sum(np.exp(lp) * (lp - lq), axis=-1)
    kl = np.maximum(kl, 0.0)
    if np.ndim(kl) == 0:
        return float(kl)
    return kl


def _topk_agreement(ref_logits: np.ndarray, cond_logits: np.ndarray) -> tuple[float, float]:
    cond_top5 = {int(i) for i in np.argsort(cond_logits)[::-1][:5]}
    top1 = 1.0 if int(np.argmax(ref_logits)) == int(np.argmax(cond_logits)) else 0.0
    top5 = 1.0 if int(np.argmax(ref_logits)) in cond_top5 else 0.0
    return top1, top5


def _nll_delta(ref_logits: np.ndarray, cond_logits: np.ndarray, targets: Sequence[int]) -> float:
    """Mean teacher-forced NLL difference over the continuation tokens."""
    if not targets:
        return 0.0
    ref = np.asarray(ref_logits, dtype=np.float64)
    cond = np.asarray(cond_logits, dtype=np.float64)
    idx = np.arange(len(targets))
    tgt = np.asarray(targets, dtype=np.int64)
    ref_lp = (
        ref[idx, tgt]
        - np.log(np.sum(np.exp(ref[idx] - ref[idx].max(axis=1, keepdims=True)), axis=1))
        - ref[idx].max(axis=1)
    )
    cond_lp = (
        cond[idx, tgt]
        - np.log(np.sum(np.exp(cond[idx] - cond[idx].max(axis=1, keepdims=True)), axis=1))
        - cond[idx].max(axis=1)
    )
    return float(np.mean(-cond_lp - (-ref_lp)))


def bootstrap_clustered_ci(
    values_by_cluster: Mapping[Any, Sequence[float]],
    stat: Any = np.mean,
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI resampling *clusters* (prompts), not spans."""
    clusters = [np.asarray(v, dtype=np.float64) for v in values_by_cluster.values() if len(v)]
    if not clusters:
        raise ValueError("no clusters")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    n = len(clusters)
    stats = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        stats[i] = float(stat(np.concatenate([clusters[j] for j in idx])))
    lo, hi = np.percentile(stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Fixed-ratio block partitioning and compressors
# ---------------------------------------------------------------------------
def parse_ratios(spec: str | Sequence[int]) -> list[int]:
    """Parse ``"2,4,8"`` (or an int sequence) into sorted, unique, positive ints."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        raw = [int(p) for p in parts]
    else:
        raw = [int(p) for p in spec]
    if not raw:
        raise ValueError("at least one ratio is required")
    if any(r <= 0 for r in raw):
        raise ValueError("ratios must be positive integers")
    return sorted(set(raw))


def fixed_blocks(n_tokens: int, m: int) -> list[tuple[int, int]]:
    """Partition ``[0, n_tokens)`` into contiguous blocks of size ``m``.

    The final remainder block (when ``n_tokens % m != 0``) is shorter but still
    compresses to one slot, so the block count is ``ceil(n_tokens / m)``.
    """
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if m <= 0:
        raise ValueError("m must be positive")
    return [(a, min(a + int(m), int(n_tokens))) for a in range(0, int(n_tokens), int(m))]


def partition_k_blocks(n_tokens: int, k: int) -> list[tuple[int, int]]:
    """Split ``n_tokens`` into ``min(k, n_tokens)`` contiguous, near-equal blocks."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(int(k), int(n_tokens))
    base, rem = divmod(int(n_tokens), k)
    blocks: list[tuple[int, int]] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        blocks.append((start, start + size))
        start += size
    return blocks


def length_matched_blocks(source: np.ndarray, k: int) -> list[np.ndarray]:
    """Partition ``source`` into exactly ``k`` blocks, tiling it if it is short."""
    arr = np.asarray(source, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("source must be a non-empty (n, d) matrix")
    if k <= 0:
        raise ValueError("k must be positive")
    if arr.shape[0] < k:
        reps = math.ceil(k / arr.shape[0])
        arr = np.tile(arr, (reps, 1))[:k]
    return [arr[a:b] for a, b in partition_k_blocks(arr.shape[0], k)]


def block_salience_vector(block: Iterable[Sequence[float]], rho: float) -> np.ndarray:
    """Directional-salience spherical mean of a block, rescaled to ``rho``."""
    return scale_to_rho(salience_spherical_mean(block), float(rho))


def block_top1_salience_vector(block: Iterable[Sequence[float]]) -> np.ndarray:
    """Pure pruning: the highest-salience real token, verbatim (no averaging)."""
    arr = _as_vector_matrix(block)
    w = salience_weights(arr)
    return arr[int(np.argmax(w))].copy()


def block_top1_salience_index(block: Iterable[Sequence[float]]) -> int:
    """Index of the highest-salience real token within a block."""
    arr = _as_vector_matrix(block)
    return int(np.argmax(salience_weights(arr)))


def block_last_vector(block: Iterable[Sequence[float]]) -> np.ndarray:
    """Recency baseline: the last real token, verbatim."""
    arr = _as_vector_matrix(block)
    return arr[-1].copy()


# ---------------------------------------------------------------------------
# Metrics, Pareto analysis and the averaging-vs-pruning CI
# ---------------------------------------------------------------------------
def gap_recovery_pct(delta_nll: float, c6_delta_nll: float) -> float:
    """``100 * (1 - dNLL / dNLL(C6))``; NaN when the C6 gap is not positive."""
    c6 = float(c6_delta_nll)
    if not math.isfinite(c6) or c6 <= 0.0:
        return float("nan")
    return 100.0 * (1.0 - float(delta_nll) / c6)


def averaging_vs_pruning_verdict(ci: Sequence[float] | None) -> str:
    """Paired CI of ``dNLL(salience) - dNLL(prune)`` -> who wins."""
    if ci is None:
        return TIE
    lo, hi = float(ci[0]), float(ci[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return TIE
    if hi < 0.0:
        return AVERAGING_WINS
    if lo > 0.0:
        return PRUNING_WINS
    return TIE


def pareto_knee(recovery_by_ratio: Mapping[int, float], threshold: float) -> int | None:
    """Highest ratio whose recovery still meets ``threshold`` (or None)."""
    knee: int | None = None
    for m in sorted(recovery_by_ratio):
        value = recovery_by_ratio[m]
        if math.isfinite(value) and value >= float(threshold):
            knee = int(m)
    return knee


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate one (ratio, condition) cell."""
    empty = {
        "n": 0,
        "mean_cot_tokens": float("nan"),
        "mean_compressed_cot_tokens": float("nan"),
        "effective_ratio": None,
        "top1": float("nan"),
        "top5": float("nan"),
        "kl_median": float("nan"),
        "kl_p95": float("nan"),
        "delta_nll_code": float("nan"),
    }
    if not records:
        return empty
    kl = np.asarray([float(r["kl"]) for r in records], dtype=np.float64)
    cot = float(np.mean([float(r["cot_tokens"]) for r in records]))
    comp = float(np.mean([float(r["compressed_cot_tokens"]) for r in records]))
    return {
        "n": int(kl.size),
        "mean_cot_tokens": cot,
        "mean_compressed_cot_tokens": comp,
        "effective_ratio": (cot / comp) if comp > 0 else None,
        "top1": float(np.mean([float(r["top1"]) for r in records])),
        "top5": float(np.mean([float(r["top5"]) for r in records])),
        "kl_median": float(np.median(kl)),
        "kl_p95": float(np.percentile(kl, 95)),
        "delta_nll_code": float(np.mean([float(r["delta_nll"]) for r in records])),
    }


def _cell_key(ratio: int, condition: str) -> str:
    return f"{condition}@{int(ratio)}"


def build_pareto_table(
    records: Sequence[Mapping[str, Any]], ratios: Sequence[int]
) -> list[dict[str, Any]]:
    """Per (ratio, condition) metrics with ``gap_recovery_pct`` vs C6 at that ratio."""
    cells: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for rec in records:
        cells.setdefault((int(rec["ratio"]), str(rec["condition"])), []).append(rec)
    rows: list[dict[str, Any]] = []
    for cid in SHARED_CONDITIONS:
        summary = summarize_records(cells.get((0, cid), []))
        rows.append({"ratio": None, "condition": cid, "gap_recovery_pct": None, **summary})
    for m in ratios:
        c6_delta = summarize_records(cells.get((int(m), CROSS_SHUFFLED_CONDITION), []))[
            "delta_nll_code"
        ]
        for cid in PER_RATIO_CONDITIONS:
            summary = summarize_records(cells.get((int(m), cid), []))
            rows.append(
                {
                    "ratio": int(m),
                    "condition": cid,
                    "gap_recovery_pct": gap_recovery_pct(summary["delta_nll_code"], c6_delta),
                    **summary,
                }
            )
    return rows


def paired_ci_salience_minus_prune(
    records: Sequence[Mapping[str, Any]],
    ratio: int,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Paired, prompt-clustered bootstrap CI of dNLL(salience) - dNLL(prune)."""
    sal: dict[str, float] = {}
    prune: dict[str, float] = {}
    for rec in records:
        if int(rec["ratio"]) != int(ratio):
            continue
        pid = str(rec["prompt_id"])
        if rec["condition"] == SALIENCE_CONDITION:
            sal[pid] = float(rec["delta_nll"])
        elif rec["condition"] == PRUNE_CONDITION:
            prune[pid] = float(rec["delta_nll"])
    diffs = {pid: [sal[pid] - prune[pid]] for pid in sal if pid in prune}
    if not diffs:
        return None
    return bootstrap_clustered_ci(diffs, stat=np.mean, n_resamples=n_resamples, seed=seed)


def _best_recovery_by_ratio(
    table: Sequence[Mapping[str, Any]], ratios: Sequence[int]
) -> dict[int, float]:
    lookup = {(r["ratio"], r["condition"]): r for r in table}
    out: dict[int, float] = {}
    for m in ratios:
        values = [
            float(lookup[(int(m), cid)]["gap_recovery_pct"])
            for cid in (SALIENCE_CONDITION, PRUNE_CONDITION, BLOCK_LAST_CONDITION)
            if (int(m), cid) in lookup
        ]
        values = [v for v in values if math.isfinite(v)]
        out[int(m)] = max(values) if values else float("-inf")
    return out


def build_summary(
    table: Sequence[Mapping[str, Any]],
    cis: Mapping[int, Sequence[float] | None],
    ratios: Sequence[int],
) -> dict[str, Any]:
    """Anti-ceiling flags, Pareto knees, averaging-vs-pruning verdicts, verdict."""
    lookup = {(r["ratio"], r["condition"]): r for r in table}
    c8 = float(lookup[(None, DROP_COT_CONDITION)]["delta_nll_code"])
    c6_deltas = {
        int(m): float(lookup[(int(m), CROSS_SHUFFLED_CONDITION)]["delta_nll_code"])
        for m in ratios
    }
    recovery = _best_recovery_by_ratio(table, ratios)

    def _avp(m: int) -> str:
        if int(m) not in cis:
            return NOT_APPLICABLE
        return averaging_vs_pruning_verdict(cis[int(m)])

    summary: dict[str, Any] = {
        "anti_ceiling_c8_pass": bool(c8 >= ANTI_CEILING_MIN_DELTA_NLL),
        "anti_ceiling_c6_pass": bool(
            all(v >= ANTI_CEILING_MIN_DELTA_NLL for v in c6_deltas.values())
        ),
        "c8_delta_nll": c8,
        "c6_delta_nll_by_ratio": c6_deltas,
        "best_gap_recovery_pct_by_ratio": recovery,
        "pareto_knee_75pct": pareto_knee(recovery, PARETO_KNEE_THRESHOLDS[0]),
        "pareto_knee_50pct": pareto_knee(recovery, PARETO_KNEE_THRESHOLDS[1]),
        "averaging_vs_pruning_at_m2": _avp(2),
        "averaging_vs_pruning_at_m4": _avp(4),
        "averaging_vs_pruning_by_ratio": {int(m): _avp(m) for m in ratios},
        "paired_ci95_salience_minus_prune": {
            int(m): (list(cis[int(m)]) if cis.get(int(m)) is not None else None) for m in ratios
        },
    }
    summary["overall_verdict"] = _overall_verdict(summary)
    return summary


def _overall_verdict(summary: Mapping[str, Any]) -> str:
    if not summary.get("anti_ceiling_c8_pass") or not summary.get("anti_ceiling_c6_pass"):
        return (
            "CEILING INVALID: the negative controls do not break the code "
            f"(C8={summary.get('c8_delta_nll'):.4f}, C6={summary.get('c6_delta_nll_by_ratio')}); "
            "any apparent recovery is uninformative."
        )
    knee50 = summary.get("pareto_knee_50pct")
    knee75 = summary.get("pareto_knee_75pct")
    avp = summary.get("averaging_vs_pruning_by_ratio", {})
    avg_ratios = [m for m, v in avp.items() if v == AVERAGING_WINS]
    prune_ratios = [m for m, v in avp.items() if v == PRUNING_WINS]
    if knee50 is None:
        return (
            "NO SIGNAL: no ratio recovers >= 50% of the C6 gap; spherical "
            "compression does not track the full-CoT function at these ratios."
        )
    parts = [
        f"Pareto knee at m={knee50} (>=50% gap recovery)",
    ]
    if knee75 is not None:
        parts.append(f"and m={knee75} (>=75%)")
    parts.append(
        "salience-averaging strictly wins at "
        + (f"m={avg_ratios}" if avg_ratios else "no ratio")
        + ", pure pruning strictly wins at "
        + (f"m={prune_ratios}" if prune_ratios else "no ratio")
    )
    return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (0 CU, no torch)
# ---------------------------------------------------------------------------
def _synthetic_cot(
    rng: np.random.Generator, signal: np.ndarray, dim: int, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic ``h_in`` CoT states and their embeddings for one prompt."""
    if length < 2:
        raise ValueError("length must be >= 2")
    base = _unit(signal * 0.3 + rng.normal(size=dim))
    vecs = [_unit(base + 0.3 * rng.normal(size=dim)) for _ in range(length - 1)]
    vecs.append(_unit(signal + 0.2 * rng.normal(size=dim)))
    rng.shuffle(vecs)
    hidden = np.stack(vecs, axis=0)
    norm_scale = rng.uniform(0.5, 1.5, size=(length, 1))
    emb = hidden * norm_scale + 0.1 * rng.normal(size=hidden.shape)
    return hidden, emb


def _compress_blocks(
    hidden_blocks: Sequence[np.ndarray],
    embed_blocks: Sequence[np.ndarray],
    method: str,
) -> np.ndarray:
    """Per-block compressor returning one vector per block (dry-run readout)."""
    out: list[np.ndarray] = []
    for blk_h, blk_e in zip(hidden_blocks, embed_blocks, strict=True):
        rho = block_rho(blk_e)
        if method == SALIENCE_CONDITION:
            out.append(block_salience_vector(blk_h, rho))
        elif method == PRUNE_CONDITION:
            out.append(block_top1_salience_vector(blk_h))
        elif method == BLOCK_LAST_CONDITION:
            out.append(block_last_vector(blk_h))
        elif method == CROSS_SHUFFLED_CONDITION:
            out.append(block_salience_vector(blk_h, rho))
        else:
            raise ValueError(f"unknown method: {method}")
    return np.stack(out, axis=0)


def run_dry_run(
    *,
    n_prompts: int = 16,
    dim: int = 16,
    vocab: int = 64,
    code_nll_tokens: int = 4,
    ratios: Sequence[int] | None = None,
    seed: int = 0,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising blocks -> compressors -> Pareto."""
    if n_prompts < 2:
        raise ValueError("n_prompts must be >= 2 for the cross-shuffled control")
    ratio_list = parse_ratios(ratios if ratios is not None else DEFAULT_RATIOS)
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(vocab, dim)) / math.sqrt(dim)
    scale = 8.0
    signals = [_unit(rng.normal(size=dim)) for _ in range(n_prompts)]
    lengths = [int(x) for x in rng.integers(32, 65, size=n_prompts)]
    cots = [_synthetic_cot(rng, signals[p], dim, lengths[p]) for p in range(n_prompts)]
    code_ctx = rng.normal(size=(code_nll_tokens, vocab)) * 0.5

    records: list[dict[str, Any]] = []
    for p in range(n_prompts):
        hidden, emb = cots[p]
        cross_hidden, cross_emb = cots[(p + 1) % n_prompts]
        length = hidden.shape[0]
        ref_vec = _unit(signals[p])

        def _readout(vec: np.ndarray) -> np.ndarray:
            norm = float(np.linalg.norm(vec))
            direction = _unit(vec) if norm > 1e-12 else np.asarray(vec, dtype=np.float64)
            return np.stack(
                [scale * (projection @ direction) + code_ctx[t] for t in range(code_nll_tokens)],
                axis=0,
            )

        ref_logits = _readout(ref_vec)
        targets = [
            int(rng.choice(vocab, p=np.exp(_log_softmax(ref_logits[t]))))
            for t in range(code_nll_tokens)
        ]

        def _record(
            cid: str,
            ratio: int,
            vec: np.ndarray,
            n_comp: int,
            *,
            ref_logits: np.ndarray = ref_logits,
            targets: list[int] = targets,
            prompt_id: str = f"syn-{p:03d}",
            length: int = length,
        ) -> None:
            logits = _readout(vec)
            kl = float(kl_divergence_from_logits(ref_logits[0], logits[0]))
            top1, top5 = _topk_agreement(ref_logits[0], logits[0])
            records.append(
                {
                    "prompt_id": prompt_id,
                    "ratio": int(ratio),
                    "condition": cid,
                    "cot_tokens": int(length),
                    "compressed_cot_tokens": int(n_comp),
                    "kl": kl,
                    "top1": top1,
                    "top5": top5,
                    "delta_nll": _nll_delta(ref_logits, logits, targets),
                }
            )

        _record(FULL_CONDITION, 0, ref_vec, length)
        _record(DROP_COT_CONDITION, 0, np.zeros(dim), 0)
        for m in ratio_list:
            blocks = fixed_blocks(length, m)
            hidden_blocks = [hidden[a:b] for a, b in blocks]
            embed_blocks = [emb[a:b] for a, b in blocks]
            k = len(blocks)
            cross_hidden_blocks = length_matched_blocks(cross_hidden, k)
            cross_embed_blocks = length_matched_blocks(cross_emb, k)
            for cid in PER_RATIO_CONDITIONS:
                src_h = cross_hidden_blocks if cid == CROSS_SHUFFLED_CONDITION else hidden_blocks
                src_e = cross_embed_blocks if cid == CROSS_SHUFFLED_CONDITION else embed_blocks
                block_vecs = _compress_blocks(src_h, src_e, cid)
                _record(cid, m, np.mean(block_vecs, axis=0), k)

    table = build_pareto_table(records, ratio_list)
    cis = {
        m: paired_ci_salience_minus_prune(
            records, m, n_resamples=n_bootstrap, seed=seed
        )
        for m in ratio_list
    }
    summary = build_summary(table, cis, ratio_list)
    return {
        "mode": "dry-run",
        "synthetic": True,
        "compute_units": 0.0,
        "torch_used": False,
        "config": {
            "n_prompts": n_prompts,
            "dim": dim,
            "vocab": vocab,
            "code_nll_tokens": code_nll_tokens,
            "ratios": ratio_list,
            "seed": seed,
        },
        "pareto_table": table,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Real run helpers (torch imported lazily inside run_real)
# ---------------------------------------------------------------------------
def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer(text, add_special_tokens=False)
    return [int(x) for x in enc["input_ids"]]


def _prepare_prompts(
    rows: Iterable[tuple[str, dict[str, Any]]],
    tokenizer: Any,
    *,
    limit: int,
    code_nll_tokens: int,
    min_cot_tokens: int,
    max_cot_tokens: int,
    max_seq_tokens: int,
) -> list[dict[str, Any]]:
    """Rows with a CoT in ``[min, max]`` tokens, a code answer and a fitting sequence."""
    prompts: list[dict[str, Any]] = []
    for prompt_id, row in rows:
        cot = str(row.get("cot") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not cot or not answer:
            continue
        system = str(row.get("system") or "").strip()
        user = str(row.get("user") or "").strip()
        head_text = f"{system}\n\n{user}".strip() if system else user
        head_ids = _token_ids(tokenizer, head_text)
        cot_ids = _token_ids(tokenizer, cot)
        if len(cot_ids) < min_cot_tokens or len(cot_ids) > max_cot_tokens:
            continue
        close_ids = _token_ids(tokenizer, "\n</think>\n")
        code_ids = _token_ids(tokenizer, answer)
        if len(code_ids) < 1:
            continue
        if len(head_ids) + len(cot_ids) + len(close_ids) + len(code_ids) > max_seq_tokens:
            continue
        prompts.append(
            {
                "prompt_id": prompt_id,
                "head_ids": head_ids,
                "cot_ids": cot_ids,
                "close_ids": close_ids,
                "code_ids": code_ids[:code_nll_tokens],
            }
        )
        if len(prompts) >= limit:
            break
    return prompts


def _forward(
    model: Any,
    input_ids: Sequence[int],
    *,
    n_loops: int,
    position_ids: Sequence[int] | None = None,
    macro_positions: Sequence[int] | None = None,
    macro_embeddings: Sequence[np.ndarray] | None = None,
    boundary_vectors: Sequence[np.ndarray] | None = None,
    logits_from: int | None = None,
) -> np.ndarray:
    """Full-sequence Dory forward replicating DoryModel.forward (v1 integration)."""
    import torch

    from lib.dory import justnorm

    positions = list(macro_positions or [])
    if positions and boundary_vectors is not None and len(positions) != len(boundary_vectors):
        raise ValueError("macro_positions and boundary_vectors length mismatch")
    if positions and macro_embeddings is not None and len(positions) != len(macro_embeddings):
        raise ValueError("macro_positions and macro_embeddings length mismatch")

    backbone = model.backbone
    n_in = int(backbone.config.n_input_layers)
    n_rec = int(backbone.config.n_recurrent_layers)
    device = next(model.parameters()).device
    ids = torch.as_tensor([list(input_ids)], dtype=torch.long, device=device)
    h = backbone.embeddings(ids)
    if positions and macro_embeddings is not None:
        h = h.clone()
        for pos, emb in zip(positions, macro_embeddings, strict=True):
            h[0, pos] = torch.as_tensor(emb, dtype=h.dtype, device=device)
    if position_ids is None:
        pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    else:
        pos = torch.as_tensor([list(position_ids)], dtype=torch.long, device=device)

    for layer in backbone.layers[:n_in]:
        h = layer(h, pos, None, 0, True, 0, None)
    if positions and boundary_vectors is not None:
        h = h.clone()
        for pos_i, vec in zip(positions, boundary_vectors, strict=True):
            h[0, pos_i] = torch.as_tensor(vec, dtype=h.dtype, device=device)
    input_h = h
    state = input_h
    for loop_idx in range(int(n_loops)):
        h = justnorm(state.float() + input_h.float()).to(state.dtype)
        for layer in backbone.layers[n_in : n_in + n_rec]:
            h = layer(h, pos, None, loop_idx, loop_idx == int(n_loops) - 1, 0, None)
        state = justnorm(h)
    for layer in backbone.layers[n_in + n_rec :]:
        h = layer(h, pos, None, 0, True, 0, None)
    if logits_from is not None:
        h = h[:, int(logits_from) :, :]
    logits = model.lm_head(h)
    return logits[0].detach().float().cpu().numpy()


def _input_block_states(model: Any, input_ids: Sequence[int]) -> np.ndarray:
    """Hidden states after Dory's input block, as float64 NumPy (the h_in boundary)."""
    import torch

    backbone = model.backbone
    n_in = int(backbone.config.n_input_layers)
    device = next(model.parameters()).device
    ids = torch.as_tensor([list(input_ids)], dtype=torch.long, device=device)
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    h = backbone.embeddings(ids)
    for layer in backbone.layers[:n_in]:
        h = layer(h, pos, None, 0, True, 0, None)
    return h[0].detach().float().cpu().numpy()


def _condition_macro_and_boundary(
    cid: str,
    hidden_blocks: Sequence[np.ndarray],
    embed_blocks: Sequence[np.ndarray],
    rhos: Sequence[float],
    cross_hidden_blocks: Sequence[np.ndarray],
    cross_embed_blocks: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return ``(macro_embeddings, boundary_vectors)`` for one ratio condition."""
    macros: list[np.ndarray] = []
    boundary: list[np.ndarray] = []
    if cid == SALIENCE_CONDITION:
        for blk_h, blk_e, rho in zip(hidden_blocks, embed_blocks, rhos, strict=True):
            macros.append(scale_to_rho(blk_e.mean(axis=0), rho))
            boundary.append(block_salience_vector(blk_h, rho))
    elif cid == PRUNE_CONDITION:
        for blk_h, blk_e in zip(hidden_blocks, embed_blocks, strict=True):
            idx = block_top1_salience_index(blk_h)
            macros.append(blk_e[idx].copy())
            boundary.append(blk_h[idx].copy())
    elif cid == BLOCK_LAST_CONDITION:
        for blk_h, blk_e in zip(hidden_blocks, embed_blocks, strict=True):
            macros.append(blk_e[-1].copy())
            boundary.append(blk_h[-1].copy())
    elif cid == CROSS_SHUFFLED_CONDITION:
        for blk_h, blk_e, rho in zip(
            cross_hidden_blocks, cross_embed_blocks, rhos, strict=True
        ):
            macros.append(scale_to_rho(blk_e.mean(axis=0), rho))
            boundary.append(block_salience_vector(blk_h, rho))
    else:
        raise ValueError(f"unknown ratio condition: {cid}")
    return macros, boundary


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Colab arm: bottom-up fixed-ratio Pareto sweep over the full CoT."""
    import torch  # lazy: dry-run and tests never need it

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    ratios = parse_ratios(ns.ratios)
    model, tokenizer = load_dory(
        ns.model,
        n_loops=ns.n_loops,
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    torch.manual_seed(ns.seed)

    rows: list[tuple[str, dict[str, Any]]] = []
    for path_str in ns.data:
        path = Path(path_str)
        if not path.exists():
            print(f"[warn] missing data file, skipping: {path}", file=sys.stderr)
            continue
        for idx, row in enumerate(_read_jsonl(path)):
            rows.append((f"{path.stem}:{row.get('task_id', idx)}", row))
    if not rows:
        raise SystemExit("no data rows found in --data")
    prompts = _prepare_prompts(
        rows,
        tokenizer,
        limit=ns.limit_prompts,
        code_nll_tokens=ns.code_nll_tokens,
        min_cot_tokens=ns.min_cot_tokens,
        max_cot_tokens=ns.max_cot_tokens,
        max_seq_tokens=ns.max_seq_tokens,
    )
    if not prompts:
        raise SystemExit(
            f"no usable prompts (need a CoT of {ns.min_cot_tokens}-{ns.max_cot_tokens} "
            "tokens and a code answer)"
        )

    embed_weight = model.backbone.embeddings.weight
    device = embed_weight.device
    records: list[dict[str, Any]] = []
    prev_cot: tuple[np.ndarray, np.ndarray] | None = None

    with torch.inference_mode():
        for p_idx, prompt in enumerate(prompts, start=1):
            head_ids = prompt["head_ids"]
            cot_ids = prompt["cot_ids"]
            close_ids = prompt["close_ids"]
            code = prompt["code_ids"]
            n_code = len(code)
            length = len(cot_ids)

            full_prefix = head_ids + cot_ids + close_ids
            ref_logits = _forward(
                model,
                full_prefix + code,
                n_loops=ns.n_loops,
                logits_from=len(full_prefix) - 1,
            )
            ref_code = ref_logits[:n_code]

            h_in = _input_block_states(model, head_ids + cot_ids)
            cot_hidden = h_in[len(head_ids) : len(head_ids) + length]
            cot_embed = (
                embed_weight[torch.as_tensor(cot_ids, device=device)]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            if prev_cot is None:
                cross_hidden, cross_embed = cot_hidden[::-1].copy(), cot_embed[::-1].copy()
            else:
                cross_hidden, cross_embed = prev_cot

            records.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "ratio": 0,
                    "condition": FULL_CONDITION,
                    "cot_tokens": length,
                    "compressed_cot_tokens": length,
                    "kl": 0.0,
                    "top1": 1.0,
                    "top5": 1.0,
                    "delta_nll": 0.0,
                }
            )

            for m in ratios:
                blocks = fixed_blocks(length, m)
                hidden_blocks = [cot_hidden[a:b] for a, b in blocks]
                embed_blocks = [cot_embed[a:b] for a, b in blocks]
                k = len(blocks)
                rhos = [block_rho(e) for e in embed_blocks]
                cross_hidden_blocks = length_matched_blocks(cross_hidden, k)
                cross_embed_blocks = length_matched_blocks(cross_embed, k)
                macro_positions = list(range(len(head_ids), len(head_ids) + k))
                comp_prefix = head_ids + [MACRO_TOKEN_ID] * k + close_ids

                for cid in PER_RATIO_CONDITIONS:
                    macros, boundary = _condition_macro_and_boundary(
                        cid,
                        hidden_blocks,
                        embed_blocks,
                        rhos,
                        cross_hidden_blocks,
                        cross_embed_blocks,
                    )
                    cond_logits = _forward(
                        model,
                        comp_prefix + code,
                        n_loops=ns.n_loops,
                        macro_positions=macro_positions,
                        macro_embeddings=macros,
                        boundary_vectors=boundary,
                        logits_from=len(comp_prefix) - 1,
                    )
                    cond_code = cond_logits[:n_code]
                    top1, top5 = _topk_agreement(ref_logits[0], cond_logits[0])
                    records.append(
                        {
                            "prompt_id": prompt["prompt_id"],
                            "ratio": int(m),
                            "condition": cid,
                            "cot_tokens": length,
                            "compressed_cot_tokens": k,
                            "kl": float(kl_divergence_from_logits(ref_logits[0], cond_logits[0])),
                            "top1": top1,
                            "top5": top5,
                            "delta_nll": _nll_delta(ref_code, cond_code, code),
                        }
                    )

            drop_prefix = head_ids + close_ids
            drop_logits = _forward(
                model,
                drop_prefix + code,
                n_loops=ns.n_loops,
                logits_from=len(drop_prefix) - 1,
            )
            top1, top5 = _topk_agreement(ref_logits[0], drop_logits[0])
            records.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "ratio": 0,
                    "condition": DROP_COT_CONDITION,
                    "cot_tokens": length,
                    "compressed_cot_tokens": 0,
                    "kl": float(kl_divergence_from_logits(ref_logits[0], drop_logits[0])),
                    "top1": top1,
                    "top5": top5,
                    "delta_nll": _nll_delta(ref_code, drop_logits[:n_code], code),
                }
            )
            prev_cot = (cot_hidden, cot_embed)
            print(
                f"[{p_idx}/{len(prompts)}] {prompt['prompt_id']} L={length} "
                f"ratios={ratios}",
                flush=True,
            )
            del h_in

    table = build_pareto_table(records, ratios)
    cis = {
        m: paired_ci_salience_minus_prune(records, m, n_resamples=ns.bootstrap, seed=ns.seed)
        for m in ratios
    }
    summary = build_summary(table, cis, ratios)
    return {
        "mode": "run",
        "synthetic": False,
        "model": ns.model,
        "n_loops": ns.n_loops,
        "kv_cache_mode": "per_loop",
        "n_prompts": len(prompts),
        "ratios": ratios,
        "code_nll_tokens": ns.code_nll_tokens,
        "pareto_table": table,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _fmt(value: Any, spec: str = ".4f") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "n/a"
        return format(float(value), spec)
    return str(value)


def render_markdown(result: Mapping[str, Any]) -> str:
    table = result.get("pareto_table", [])
    summary = result.get("summary", {})
    lines = [
        "# Move 37 spherical Pareto sweep v3",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- verdict: {summary.get('overall_verdict')}",
    ]
    if "model" in result:
        lines.append(f"- model: `{result['model']}`")
    if "ratios" in result:
        lines.append(
            f"- prompts: {result['n_prompts']} | ratios: {result['ratios']} | "
            f"code NLL tokens: {result['code_nll_tokens']} | loops: {result['n_loops']}"
        )
    lines += [
        "",
        "## Pareto table",
        "",
        (
            "| m | condition | n | compressed | eff. ratio | top-1 | top-5 | KL median | "
            "KL p95 | dNLL(code) | gap recovery % |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        lines.append(
            "| {m} | {cond} | {n} | {comp} | {eff} | {top1} | {top5} | {klm} | {klp} | "
            "{dnll} | {gap} |".format(
                m=_fmt(row.get("ratio")),
                cond=row.get("condition"),
                n=_fmt(row.get("n")),
                comp=_fmt(row.get("mean_compressed_cot_tokens"), ".2f"),
                eff=_fmt(row.get("effective_ratio"), ".2f"),
                top1=_fmt(row.get("top1")),
                top5=_fmt(row.get("top5")),
                klm=_fmt(row.get("kl_median")),
                klp=_fmt(row.get("kl_p95")),
                dnll=_fmt(row.get("delta_nll_code"), "+.4f"),
                gap=_fmt(row.get("gap_recovery_pct"), ".1f"),
            )
        )
    lines += [
        "",
        "## Averaging vs pruning (paired CI of dNLL(salience) - dNLL(prune))",
        "",
        "| m | 95% CI | verdict |",
        "|---:|---|---|",
    ]
    for m, ci in summary.get("paired_ci95_salience_minus_prune", {}).items():
        ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else "n/a"
        verdict = summary.get("averaging_vs_pruning_by_ratio", {}).get(m, TIE)
        lines.append(f"| {m} | {ci_txt} | {verdict} |")
    lines += [
        "",
        "## Summary",
        "",
        (
            f"- anti-ceiling C8: {_fmt(summary.get('anti_ceiling_c8_pass'))} "
            f"(dNLL={_fmt(summary.get('c8_delta_nll'), '+.4f')})"
        ),
        f"- anti-ceiling C6 (all ratios): {_fmt(summary.get('anti_ceiling_c6_pass'))}",
        f"- Pareto knee >=75%: {_fmt(summary.get('pareto_knee_75pct'))}",
        f"- Pareto knee >=50%: {_fmt(summary.get('pareto_knee_50pct'))}",
        f"- averaging vs pruning at m=2: {summary.get('averaging_vs_pruning_at_m2')}",
        f"- averaging vs pruning at m=4: {summary.get('averaging_vs_pruning_at_m4')}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move 37 spherical Pareto sweep v3 (exact fixed-ratio compression).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratios", default=DEFAULT_RATIOS, help="comma-separated block sizes")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory for pareto_v3.json and pareto_v3.md (stdout otherwise)",
    )
    # run-only
    parser.add_argument("--model", default=DORY_REPO)
    parser.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA)])
    parser.add_argument("--limit-prompts", type=int, default=32)
    parser.add_argument("--code-nll-tokens", type=int, default=64)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--min-cot-tokens", type=int, default=64)
    parser.add_argument("--max-cot-tokens", type=int, default=2048)
    parser.add_argument("--max-seq-tokens", type=int, default=8192)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    return parser


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _emit(result: Mapping[str, Any], output_dir: Path | None) -> None:
    safe = _json_safe(result)
    text = json.dumps(safe, indent=2, ensure_ascii=False)
    markdown = render_markdown(safe)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "pareto_v3.json").write_text(text + "\n", encoding="utf-8")
        (output_dir / "pareto_v3.md").write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {output_dir / 'pareto_v3.json'} and {output_dir / 'pareto_v3.md'}")
    else:
        print(text)
    print(f"\nVERDICT: {safe['summary']['overall_verdict']}")


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    ratios = parse_ratios(ns.ratios)
    if ns.mode == "dry-run":
        result = run_dry_run(
            seed=ns.seed,
            ratios=ratios,
            code_nll_tokens=ns.code_nll_tokens,
        )
        _emit(result, ns.output_dir)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
