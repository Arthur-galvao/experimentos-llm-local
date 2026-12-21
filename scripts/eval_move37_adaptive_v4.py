#!/usr/bin/env python3
"""Move 37 Adaptive Surprise/Angular Compression v4.

Three pre-registered hypothesis tests in one report:

T1  Adaptive irreducible (1:1) anchors + "bullshit" span merging vs hard token
    dropping vs the v3 fixed-block compressor.
T2  Recurrent loop depth vs superposition: does more loop compute buy back the
    gap lost by compression?
T3  Vertical loops replacing dropped low-surprise filler: after deleting a
    filler span, do extra loops recover the NLL of the following tokens?

The loop count is a runtime argument everywhere (``_forward(..., n_loops=L)``;
``DoryForCausalLM.set_loops`` / ``lib.dory.set_dory_loops`` only mutate the
config), so T2/T3 sweep ``n_loops in {1, 2, 4, 6}`` without reloading weights
from disk.

Modes
-----
``--mode dry-run``  full synthetic pipeline on CPU (0 CU, no torch)
``--mode run``      lazy ``import torch``; Dory through ``lib.dory.load_dory``

Examples (from the repo root)
-----------------------------
    python scripts/eval_move37_adaptive_v4.py --mode dry-run
    python scripts/eval_move37_adaptive_v4.py --mode run \
        --output-dir artifacts/f3/move37_adaptive_v4 --tests 1,2,3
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
MACRO_TOKEN_ID = 0  # placeholder id; embedding/hidden rows are overwritten per slot
DEFAULT_DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_RATIOS = "2,4,8,16"
DEFAULT_DEPTH_RATIOS = "4,8"
DEFAULT_DEPTHS = "1,2,4"
DEFAULT_FILLER_LOOPS = "2,4,6"
DEFAULT_TESTS = "1,2,3"

SIGNALS: tuple[str, ...] = ("surprise", "angle", "hybrid")

C0_FULL = "C0_full"
C8_DROP_COT = "C8_drop_cot"
C6_CROSS = "C6_cross_shuffled"
C_FIXED = "C_fixed_v3"
A_MERGE = "A_sphere_merge"
B_DROP = "B_hard_drop"

GO = "GO"
NO_GO = "NO-GO"

T1_MIN_GAP = 85.0
T2_MIN_JUMP = 5.0
T3_MIN_RECOVERY = 0.5
T3_MIN_HIDDEN = 5
HIDDEN_COMPUTE_MIN = 0.02

SALIENCE_EPS = 1e-6
ZERO_STD_EPS = 1e-12


# ---------------------------------------------------------------------------
# NumPy math reused verbatim from v3 (CPU-testable, no torch)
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


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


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


def _mean_nll(logits: np.ndarray, targets: Sequence[int]) -> float:
    """Mean teacher-forced NLL of ``targets`` under ``logits``."""
    if not targets:
        raise ValueError("targets must be non-empty")
    lp = _log_softmax(np.asarray(logits, dtype=np.float64))
    idx = np.arange(len(targets))
    tgt = np.asarray(targets, dtype=np.int64)
    vals = -lp[idx, tgt]
    if not np.all(np.isfinite(vals)):
        raise ValueError("non-finite NLL")
    return float(np.mean(vals))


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


def gap_recovery_pct(delta_nll: float, reference_delta_nll: float) -> float:
    """``100 * (1 - dNLL / dNLL(ref))``; NaN when the reference gap is not positive."""
    ref = float(reference_delta_nll)
    if not math.isfinite(ref) or ref <= 0.0:
        return float("nan")
    return 100.0 * (1.0 - float(delta_nll) / ref)


# ---------------------------------------------------------------------------
# CLI-ish parsing helpers
# ---------------------------------------------------------------------------
def parse_ratios(spec: str | Sequence[int]) -> list[int]:
    """Parse ``"2,4,8"`` (or an int sequence) into sorted, unique, positive ints."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        raw = [int(p) for p in parts]
    else:
        raw = [int(p) for p in spec]
    if not raw:
        raise ValueError("at least one value is required")
    if any(r <= 0 for r in raw):
        raise ValueError("values must be positive integers")
    return sorted(set(raw))


def parse_tests(spec: str | Sequence[int]) -> list[int]:
    """Parse ``--tests`` into a sorted subset of ``{1, 2, 3}``."""
    vals = parse_ratios(spec)
    if any(v not in (1, 2, 3) for v in vals):
        raise ValueError("tests must be a subset of 1,2,3")
    return vals


def budget_for_ratio(n_tokens: int, ratio: int) -> int:
    """Compressed budget ``B = ceil(L / R)``."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    return math.ceil(int(n_tokens) / int(ratio))


# ---------------------------------------------------------------------------
# Token-importance scores (no regex, no hand rules)
# ---------------------------------------------------------------------------
def surprise_scores(log_probs: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """``S_surp(t) = -log p(x_t | x_<t)`` from a teacher-forced forward pass."""
    lp = np.asarray(log_probs, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
    if lp.ndim != 2:
        raise ValueError(f"log_probs must be 2-D, got shape {lp.shape}")
    if lp.shape[0] != tgt.shape[0]:
        raise ValueError(f"{lp.shape[0]} log_prob rows for {tgt.shape[0]} targets")
    if tgt.size == 0:
        raise ValueError("empty target sequence")
    if np.any(tgt < 0) or np.any(tgt >= lp.shape[1]):
        raise ValueError("target id out of vocabulary range")
    idx = np.arange(tgt.size)
    vals = -lp[idx, tgt]
    if not np.all(np.isfinite(vals)):
        raise ValueError("non-finite surprise (target log-prob is -inf/NaN)")
    return vals


def angle_scores(hidden_states: Iterable[Sequence[float]]) -> np.ndarray:
    """``S_ang(t) = 1 - cos(h_t, h_{t-1})``; token 0 gets the max value.

    Token 0 has no predecessor but is the CoT boundary, so it is assigned the
    maximum of the other scores.  Ties are broken by original index in
    ``ranked_top`` (stable sort), so token 0 always survives a top-B cut.
    """
    arr = _as_vector_matrix(hidden_states)
    n = arr.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    u = unit_rows(arr)
    cos = np.clip(np.sum(u[1:] * u[:-1], axis=1), -1.0, 1.0)
    scores = np.empty(n, dtype=np.float64)
    scores[1:] = 1.0 - cos
    scores[0] = float(np.max(scores[1:]))
    return scores


def zscore(values: Sequence[float]) -> np.ndarray:
    """Per-sequence z-score; a constant sequence maps to zeros (zero-std safe)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("empty score sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must be finite")
    std = float(arr.std())
    if std < ZERO_STD_EPS:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def hybrid_scores(surprise: Sequence[float], angle: Sequence[float]) -> np.ndarray:
    """``z(S_surp) + z(S_ang)`` per CoT."""
    s = np.asarray(surprise, dtype=np.float64).reshape(-1)
    a = np.asarray(angle, dtype=np.float64).reshape(-1)
    if s.shape != a.shape:
        raise ValueError(f"score length mismatch: {s.shape} vs {a.shape}")
    return zscore(s) + zscore(a)


def ranked_top(scores: Sequence[float], budget: int) -> np.ndarray:
    """Indices of the ``budget`` highest scores, best first (stable tie-break)."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("empty score sequence")
    if budget <= 0:
        raise ValueError("budget must be positive")
    order = np.argsort(-arr, kind="stable")
    return order[: min(int(budget), arr.size)]


# ---------------------------------------------------------------------------
# Slots: the compressed CoT as ordered anchors + merged spans
# ---------------------------------------------------------------------------
Slot = tuple[str, int, int]  # ("anchor" | "merge", start, end)


def slots_for_anchors(n_tokens: int, anchors: Iterable[int]) -> list[Slot]:
    """Ordered slots: each anchor is 1:1, each maximal non-anchor run is merged."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    anchor_set = {int(a) for a in anchors}
    if any(a < 0 or a >= n_tokens for a in anchor_set):
        raise ValueError("anchor index out of range")
    slots: list[Slot] = []
    i = 0
    while i < n_tokens:
        if i in anchor_set:
            slots.append(("anchor", i, i + 1))
            i += 1
        else:
            j = i
            while j < n_tokens and j not in anchor_set:
                j += 1
            slots.append(("merge", i, j))
            i = j
    return slots


def n_slots(n_tokens: int, anchors: Iterable[int]) -> int:
    return len(slots_for_anchors(n_tokens, anchors))


def hard_drop_slots(scores: Sequence[float], budget: int) -> list[Slot]:
    """Keep exactly ``budget`` top-scoring tokens verbatim, in original order.

    Non-anchor tokens are discarded entirely (no merging), so the slot count is
    exactly ``min(budget, L)``.
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    b = min(int(budget), arr.size)
    anchors = sorted(int(i) for i in ranked_top(arr, b))
    return [("anchor", i, i + 1) for i in anchors]


def adaptive_merge_slots(scores: Sequence[float], budget: int) -> list[Slot]:
    """Largest ``K_irred <= B`` anchors whose anchors + merged bullshit spans fit ``B``.

    ``slots_for_anchors`` is non-decreasing in ``K`` (adding an anchor adds one
    slot and can only split a span), so a binary search over ``K in [0, B]``
    finds the largest feasible count exactly.
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = arr.size
    if budget <= 0:
        raise ValueError("budget must be positive")
    b = min(int(budget), n)
    if b >= n:
        return [("anchor", i, i + 1) for i in range(n)]
    order = ranked_top(arr, b)
    lo, hi = 0, b
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        anchors = sorted(int(i) for i in order[:mid])
        if len(slots_for_anchors(n, anchors)) <= b:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    anchors = sorted(int(i) for i in order[:best])
    return slots_for_anchors(n, anchors)


def fixed_slots(n_tokens: int, block: int) -> list[Slot]:
    """Exp B v3 fixed contiguous blocks of size ``block`` (remainder short)."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if block <= 0:
        raise ValueError("block must be positive")
    return [("merge", a, min(a + int(block), int(n_tokens))) for a in range(0, int(n_tokens), int(block))]


def compress_slots(
    slots: Sequence[Slot],
    hidden: Iterable[Sequence[float]],
    embed: Iterable[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-slot ``(hidden, embed)`` vectors.

    Anchors stay verbatim (both spaces).  A merged span becomes one
    directional-salience spherical vector rescaled to ``rho = median_norm(span)``
    for the hidden boundary, and the mean embedding rescaled to the same ``rho``
    (the v3 ``C4_salience`` rule).
    """
    h = _as_vector_matrix(hidden)
    e = _as_vector_matrix(embed)
    if h.shape[0] != e.shape[0]:
        raise ValueError(f"hidden/embed length mismatch: {h.shape[0]} vs {e.shape[0]}")
    n = h.shape[0]
    out_h: list[np.ndarray] = []
    out_e: list[np.ndarray] = []
    for kind, a, b in slots:
        if not (0 <= a < b <= n):
            raise ValueError(f"bad slot ({kind}, {a}, {b}) for {n} tokens")
        if kind == "anchor":
            if b - a != 1:
                raise ValueError("anchor slots must be single tokens")
            out_h.append(h[a].copy())
            out_e.append(e[a].copy())
        elif kind == "merge":
            rho = block_rho(e[a:b])
            out_h.append(scale_to_rho(salience_spherical_mean(h[a:b]), rho))
            out_e.append(scale_to_rho(e[a:b].mean(axis=0), rho))
        else:
            raise ValueError(f"unknown slot kind: {kind}")
    return np.stack(out_h, axis=0), np.stack(out_e, axis=0)


def _tile_to_length(arr: Iterable[Sequence[float]], n_tokens: int) -> np.ndarray:
    """Tile/truncate ``arr`` to exactly ``n_tokens`` rows (cross-shuffled control)."""
    base = _as_vector_matrix(arr)
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if base.shape[0] >= n_tokens:
        return base[:n_tokens].copy()
    reps = math.ceil(n_tokens / base.shape[0])
    return np.tile(base, (reps, 1))[:n_tokens]


# ---------------------------------------------------------------------------
# Test 3: filler span detection
# ---------------------------------------------------------------------------
def detect_filler_spans(
    surprise: Sequence[float],
    *,
    min_len: int = 4,
    low_pct: float = 40.0,
    high_pct: float = 60.0,
    tail: int = 16,
    max_spans: int = 2,
) -> list[tuple[int, int]]:
    """Contiguous low-surprise filler spans worth deleting.

    A span ``[a, b)`` qualifies when ``b - a >= min_len``, every token in it is
    strictly below the ``low_pct`` percentile of ``S_surp``, at least ``tail``
    CoT tokens remain after it, and the first token after it is at or above the
    ``high_pct`` percentile (i.e. real reasoning resumes).  Up to ``max_spans``
    are kept, longest first, returned in original order.
    """
    arr = np.asarray(surprise, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        raise ValueError("empty surprise sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("surprise must be finite")
    if min_len <= 0 or tail < 0 or max_spans <= 0:
        raise ValueError("invalid span parameters")
    low = float(np.percentile(arr, low_pct))
    high = float(np.percentile(arr, high_pct))
    candidates: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if arr[i] < low:
            j = i
            while j < n and arr[j] < low:
                j += 1
            if j - i >= min_len and j + tail <= n and arr[j] >= high:
                candidates.append((i, j))
            i = j
        else:
            i += 1
    candidates.sort(key=lambda ab: (-(ab[1] - ab[0]), ab[0]))
    return sorted(candidates[: int(max_spans)])


def recovery_fraction(nll_full: float, nll_drop: float, nll_more: float) -> float:
    """``(NLL(drop) - NLL(more loops)) / (NLL(drop) - NLL(full))``."""
    loss = float(nll_drop) - float(nll_full)
    if not math.isfinite(loss) or loss <= 0.0:
        return float("nan")
    return (float(nll_drop) - float(nll_more)) / loss


# ---------------------------------------------------------------------------
# Metrics aggregation
# ---------------------------------------------------------------------------
def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    empty = {
        "n": 0,
        "mean_cot_tokens": float("nan"),
        "mean_compressed_cot_tokens": float("nan"),
        "effective_ratio": None,
        "top1": float("nan"),
        "kl_median": float("nan"),
        "mean_code_nll_delta": float("nan"),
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
        "kl_median": float(np.median(kl)),
        "mean_code_nll_delta": float(np.mean([float(r["delta_nll"]) for r in records])),
    }


def paired_ci(
    records: Sequence[Mapping[str, Any]],
    cond_a: str,
    cond_b: str,
    *,
    ratio: int | None = None,
    depth: int | None = None,
    signal: str | None = None,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Paired, prompt-clustered bootstrap CI of ``dNLL(A) - dNLL(B)``."""
    a: dict[str, float] = {}
    b: dict[str, float] = {}
    for rec in records:
        if ratio is not None and int(rec.get("ratio") or 0) != int(ratio):
            continue
        if depth is not None and int(rec.get("depth") or 0) != int(depth):
            continue
        if signal is not None and rec.get("signal") != signal:
            continue
        pid = str(rec["prompt_id"])
        if rec["condition"] == cond_a:
            a[pid] = float(rec["delta_nll"])
        elif rec["condition"] == cond_b:
            b[pid] = float(rec["delta_nll"])
    diffs = {pid: [a[pid] - b[pid]] for pid in a if pid in b}
    if not diffs:
        return None
    return bootstrap_clustered_ci(diffs, stat=np.mean, n_resamples=n_resamples, seed=seed)


# ---------------------------------------------------------------------------
# Verdicts (pre-registered decision rules)
# ---------------------------------------------------------------------------
def verdict_t1(
    table: Sequence[Mapping[str, Any]],
    cis: Mapping[str, Sequence[float] | None],
    ratio: int = 4,
) -> dict[str, Any]:
    """GO iff the best adaptive at ``ratio`` reaches the gap and beats C_fixed."""
    candidates = []
    for row in table:
        if row.get("ratio") != ratio:
            continue
        if row.get("condition") not in (A_MERGE, B_DROP):
            continue
        gap = row.get("gap_recovery_pct")
        if gap is None or not math.isfinite(float(gap)):
            continue
        key = f"{row['condition']}|{row['signal']}"
        candidates.append((float(gap), row["condition"], row["signal"], cis.get(key)))
    if not candidates:
        return {"verdict": NO_GO, "reason": f"no adaptive result at R={ratio}"}
    gap, cond, sig, ci = max(candidates, key=lambda c: c[0])
    ci_ok = ci is not None and float(ci[1]) < 0.0
    go = gap >= T1_MIN_GAP and ci_ok
    return {
        "verdict": GO if go else NO_GO,
        "best_adaptive": f"{cond}|{sig}",
        "gap_recovery_pct": gap,
        "ci95_vs_fixed": list(ci) if ci is not None else None,
        "min_gap_required": T1_MIN_GAP,
        "reason": (
            f"best adaptive {cond}/{sig} at R={ratio}: gap={gap:.2f}% "
            f"(need >= {T1_MIN_GAP}), CI upper={ci[1]:+.4f} (need < 0)"
            if ci is not None
            else f"best adaptive {cond}/{sig} at R={ratio} has no paired CI"
        ),
    }


def verdict_t2(table: Sequence[Mapping[str, Any]], ratio: int = 4) -> dict[str, Any]:
    """GO iff gap recovery strictly grows with depth and jumps >= 5 pp at L=4."""
    series: dict[str, dict[int, float]] = {}
    for row in table:
        if row.get("ratio") != ratio:
            continue
        if row.get("condition") not in (C_FIXED, A_MERGE):
            continue
        gap = row.get("gap_recovery_pct")
        depth = row.get("depth")
        if gap is None or depth is None or not math.isfinite(float(gap)):
            continue
        series.setdefault(str(row["condition"]), {})[int(depth)] = float(gap)
    best: dict[str, Any] | None = None
    for method, vals in series.items():
        if not all(d in vals for d in (1, 2, 4)):
            continue
        g1, g2, g4 = vals[1], vals[2], vals[4]
        if g4 > g2 > g1 and (g4 - g2) >= T2_MIN_JUMP:
            best = {"method": method, "gaps": [g1, g2, g4], "jump": g4 - g2}
            break
    detail = {
        m: [v.get(1), v.get(2), v.get(4)] for m, v in series.items()
    }
    return {
        "verdict": GO if best is not None else NO_GO,
        "gaps_by_method_L1_L2_L4": detail,
        "winning_method": best["method"] if best else None,
        "jump_L4_minus_L2": best["jump"] if best else None,
        "min_jump_required": T2_MIN_JUMP,
        "reason": (
            f"{best['method']}: gap(L=4)-gap(L=2)={best['jump']:.2f} pp >= {T2_MIN_JUMP}"
            if best
            else "no method has gap(L=4) > gap(L=2) > gap(L=1) with a >= 5 pp jump"
        ),
    }


def verdict_t3(
    n_hidden_compute: int,
    recovery_by_loop: Mapping[int, float],
    ci_by_loop: Mapping[int, Sequence[float] | None],
) -> dict[str, Any]:
    """GO iff >= 5 hidden-compute spans and best recovery >= 50% with CI < 0."""
    finite = {int(k): float(v) for k, v in recovery_by_loop.items() if math.isfinite(float(v))}
    if not finite:
        return {"verdict": NO_GO, "reason": "no finite recovery estimate"}
    best_loop = max(finite, key=lambda k: finite[k])
    best = finite[best_loop]
    ci = ci_by_loop.get(best_loop)
    ci_ok = ci is not None and float(ci[1]) < 0.0
    go = n_hidden_compute >= T3_MIN_HIDDEN and best >= T3_MIN_RECOVERY and ci_ok
    return {
        "verdict": GO if go else NO_GO,
        "n_hidden_compute_spans": int(n_hidden_compute),
        "best_recovery_loop": best_loop,
        "best_recovery": best,
        "ci95_drop_minus_baseline": list(ci) if ci is not None else None,
        "min_hidden_compute_spans": T3_MIN_HIDDEN,
        "min_recovery": T3_MIN_RECOVERY,
        "reason": (
            f"n_hidden={n_hidden_compute} (need >= {T3_MIN_HIDDEN}), "
            f"best recovery={best:.3f} at L={best_loop} (need >= {T3_MIN_RECOVERY}), "
            f"CI upper={ci[1]:+.4f} (need < 0)"
            if ci is not None
            else f"n_hidden={n_hidden_compute}, best recovery={best:.3f}, no paired CI"
        ),
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_test1_table(
    records: Sequence[Mapping[str, Any]], ratios: Sequence[int], signals: Sequence[str]
) -> list[dict[str, Any]]:
    cells: dict[tuple[int, Any, str], list[Mapping[str, Any]]] = {}
    for rec in records:
        key = (int(rec["ratio"]), rec.get("signal"), str(rec["condition"]))
        cells.setdefault(key, []).append(rec)
    rows: list[dict[str, Any]] = []
    for cid in (C0_FULL, C8_DROP_COT):
        rows.append(
            {"ratio": None, "signal": None, "condition": cid, "gap_recovery_pct": None, **summarize_records(cells.get((0, None, cid), []))}
        )
    for m in ratios:
        c6 = summarize_records(cells.get((int(m), None, C6_CROSS), []))
        c6_delta = c6["mean_code_nll_delta"]
        rows.append(
            {"ratio": int(m), "signal": None, "condition": C6_CROSS, "gap_recovery_pct": gap_recovery_pct(c6_delta, c6_delta), **c6}
        )
        for sig in signals:
            for cid in (C_FIXED, A_MERGE, B_DROP):
                summary = summarize_records(cells.get((int(m), sig, cid), []))
                rows.append(
                    {
                        "ratio": int(m),
                        "signal": sig,
                        "condition": cid,
                        "gap_recovery_pct": gap_recovery_pct(summary["mean_code_nll_delta"], c6_delta),
                        **summary,
                    }
                )
    return rows


def build_test2_table(
    records: Sequence[Mapping[str, Any]], depths: Sequence[int], ratios: Sequence[int]
) -> list[dict[str, Any]]:
    cells: dict[tuple[int, int, str], list[Mapping[str, Any]]] = {}
    for rec in records:
        key = (int(rec["depth"]), int(rec["ratio"]), str(rec["condition"]))
        cells.setdefault(key, []).append(rec)
    rows: list[dict[str, Any]] = []
    for depth in depths:
        for cid in (C0_FULL, C8_DROP_COT):
            rows.append(
                {"depth": int(depth), "ratio": None, "condition": cid, "gap_recovery_pct": None, **summarize_records(cells.get((int(depth), 0, cid), []))}
            )
        c8_delta = summarize_records(cells.get((int(depth), 0, C8_DROP_COT), []))["mean_code_nll_delta"]
        for m in ratios:
            for cid in (C_FIXED, A_MERGE):
                summary = summarize_records(cells.get((int(depth), int(m), cid), []))
                rows.append(
                    {
                        "depth": int(depth),
                        "ratio": int(m),
                        "condition": cid,
                        "gap_recovery_pct": gap_recovery_pct(summary["mean_code_nll_delta"], c8_delta),
                        **summary,
                    }
                )
    return rows


def build_test3_span_records(
    raw: Sequence[Mapping[str, Any]],
    filler_loops: Sequence[int],
    *,
    n_resamples: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate spans with ``loss_from_drop`` / per-loop recovery, then summarize."""
    loops = sorted({int(x) for x in filler_loops})
    if not loops:
        raise ValueError("empty filler loops")
    base = loops[0]
    rest = loops[1:]
    records: list[dict[str, Any]] = []
    for row in raw:
        rec = dict(row)
        full = float(rec[f"nll_full_L{base}"])
        drop = float(rec[f"nll_drop_L{base}"])
        rec["loss_from_drop"] = drop - full
        for loop in rest:
            rec[f"recovery_L{loop}"] = recovery_fraction(full, drop, float(rec[f"nll_drop_L{loop}"]))
        records.append(rec)
    hidden = [r for r in records if float(r["loss_from_drop"]) > HIDDEN_COMPUTE_MIN]
    recovery = {
        loop: float(np.mean([float(r[f"recovery_L{loop}"]) for r in hidden])) if hidden else float("nan")
        for loop in rest
    }
    cis: dict[int, tuple[float, float] | None] = {}
    for loop in rest:
        clusters: dict[str, list[float]] = {}
        for r in hidden:
            clusters.setdefault(str(r["prompt_id"]), []).append(
                float(r[f"nll_drop_L{loop}"]) - float(r[f"nll_drop_L{base}"])
            )
        cis[loop] = (
            bootstrap_clustered_ci(clusters, stat=np.mean, n_resamples=n_resamples, seed=seed)
            if clusters
            else None
        )
    summary = {
        "n_spans": len(records),
        "n_hidden_compute_spans": len(hidden),
        "filler_base_loops": base,
        "recovery_loops": rest,
        "mean_recovery_by_loop": recovery,
        "paired_ci95_drop_minus_baseline_by_loop": {
            loop: (list(ci) if ci is not None else None) for loop, ci in cis.items()
        },
        "hidden_compute_threshold": HIDDEN_COMPUTE_MIN,
    }
    return records, summary


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (0 CU, no torch)
# ---------------------------------------------------------------------------
def _dry_prompt(
    rng: np.random.Generator, dim: int, vocab: int, length: int
) -> dict[str, Any]:
    """Synthetic h_in states, embeddings, teacher-forced log-probs and targets."""
    if length < 8:
        raise ValueError("length must be >= 8")
    signal = _unit(rng.normal(size=dim))
    base = _unit(0.5 * signal + rng.normal(size=dim))
    vecs = [_unit(base + 0.4 * rng.normal(size=dim)) for _ in range(length)]
    for idx in rng.choice(length, size=min(4, length), replace=False):
        vecs[int(idx)] = _unit(signal + 0.15 * rng.normal(size=dim))
    hidden = np.stack(vecs, axis=0)
    scales = rng.uniform(0.5, 1.5, size=(length, 1))
    embed = hidden * scales + 0.1 * rng.normal(size=hidden.shape)

    log_probs = rng.normal(-3.0, 0.5, size=(length, vocab))
    targets = rng.integers(0, vocab, size=length)
    log_probs[np.arange(length), targets] = rng.normal(-2.6, 0.4, size=length)
    # one planted low-surprise filler run, still leaving >= 16 tokens after it
    run = int(rng.integers(4, 6))
    max_start = length - 16 - run
    if max_start >= 1:
        a = int(rng.integers(1, max_start + 1))
        b = a + run
        log_probs[np.arange(a, b), targets[a:b]] = rng.uniform(-0.6, -0.05, size=run)
    return {"signal": signal, "hidden": hidden, "embed": embed, "log_probs": log_probs, "targets": targets}


def _dry_readout(
    vec: np.ndarray,
    signal: np.ndarray,
    projection: np.ndarray,
    code_ctx: np.ndarray,
    *,
    gamma: float = 0.0,
    scale: float = 8.0,
) -> np.ndarray:
    """Synthetic code-token logits for one compressed CoT representation."""
    v = np.asarray(vec, dtype=np.float64)
    if float(np.linalg.norm(v)) < 1e-12:
        direction = np.zeros_like(v)
    else:
        direction = _unit(v + gamma * signal) if gamma else _unit(v)
    return np.stack([scale * (projection @ direction) + code_ctx[t] for t in range(code_ctx.shape[0])], axis=0)


def _dry_code_targets(
    rng: np.random.Generator, ref_logits: np.ndarray, vocab: int
) -> list[int]:
    probs = _softmax(ref_logits)
    return [int(rng.choice(vocab, p=probs[t])) for t in range(ref_logits.shape[0])]


def _record(
    store: list[dict[str, Any]],
    *,
    prompt_id: str,
    condition: str,
    ref_logits: np.ndarray,
    logits: np.ndarray,
    targets: Sequence[int],
    cot_tokens: int,
    compressed_tokens: int,
    ratio: int = 0,
    signal: str | None = None,
    depth: int | None = None,
) -> None:
    top1, _ = _topk_agreement(ref_logits[0], logits[0])
    store.append(
        {
            "prompt_id": prompt_id,
            "ratio": int(ratio),
            "depth": depth,
            "signal": signal,
            "condition": condition,
            "cot_tokens": int(cot_tokens),
            "compressed_cot_tokens": int(compressed_tokens),
            "kl": float(kl_divergence_from_logits(ref_logits[0], logits[0])),
            "top1": top1,
            "delta_nll": _nll_delta(ref_logits, logits, targets),
        }
    )


def run_dry_run(
    *,
    n_prompts: int = 16,
    dim: int = 16,
    vocab: int = 64,
    code_nll_tokens: int = 4,
    ratios: Sequence[int] | None = None,
    depth_ratios: Sequence[int] | None = None,
    depths: Sequence[int] | None = None,
    filler_loops: Sequence[int] | None = None,
    tests: Sequence[int] | None = None,
    seed: int = 42,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising every v4 code path."""
    if n_prompts < 2:
        raise ValueError("n_prompts must be >= 2 for the cross-shuffled control")
    ratio_list = parse_ratios(ratios if ratios is not None else DEFAULT_RATIOS)
    depth_ratio_list = parse_ratios(depth_ratios if depth_ratios is not None else DEFAULT_DEPTH_RATIOS)
    depth_list = parse_ratios(depths if depths is not None else DEFAULT_DEPTHS)
    loop_list = parse_ratios(filler_loops if filler_loops is not None else DEFAULT_FILLER_LOOPS)
    test_set = set(tests if tests is not None else parse_tests(DEFAULT_TESTS))
    if not test_set:
        raise ValueError("at least one test is required")

    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(vocab, dim)) / math.sqrt(dim)
    prompts = []
    for _ in range(n_prompts):
        length = int(rng.integers(24, 49))
        prompt = _dry_prompt(rng, dim, vocab, length)
        prompt["code_ctx"] = rng.normal(size=(code_nll_tokens, vocab)) * 0.5
        prompts.append(prompt)

    t1: list[dict[str, Any]] = []
    t2: list[dict[str, Any]] = []
    t3_raw: list[dict[str, Any]] = []
    for p, prompt in enumerate(prompts):
        pid = f"syn-{p:03d}"
        hidden, embed = prompt["hidden"], prompt["embed"]
        signal = prompt["signal"]
        length = hidden.shape[0]
        scores = {
            "surprise": surprise_scores(prompt["log_probs"], prompt["targets"]),
            "angle": angle_scores(hidden),
        }
        scores["hybrid"] = hybrid_scores(scores["surprise"], scores["angle"])
        full_vec = hidden.mean(axis=0)
        ref = _dry_readout(full_vec, signal, projection, prompt["code_ctx"])
        targets = _dry_code_targets(rng, ref, vocab)
        zero = np.zeros(dim)

        if 1 in test_set:
            _record(t1, prompt_id=pid, condition=C0_FULL, ref_logits=ref, logits=ref, targets=targets, cot_tokens=length, compressed_tokens=length)
            _record(t1, prompt_id=pid, condition=C8_DROP_COT, ref_logits=ref, logits=_dry_readout(zero, signal, projection, prompt["code_ctx"]), targets=targets, cot_tokens=length, compressed_tokens=0)
            cross = prompts[(p + 1) % n_prompts]
            cross_h = _tile_to_length(cross["hidden"], length)
            cross_e = _tile_to_length(cross["embed"], length)
            for m in ratio_list:
                slots = fixed_slots(length, m)
                cross_vec = compress_slots(slots, cross_h, cross_e)[0].mean(axis=0)
                _record(t1, prompt_id=pid, condition=C6_CROSS, ref_logits=ref, logits=_dry_readout(cross_vec, signal, projection, prompt["code_ctx"]), targets=targets, cot_tokens=length, compressed_tokens=len(slots), ratio=m)
                budget = budget_for_ratio(length, m)
                for sig in SIGNALS:
                    variants = {
                        C_FIXED: slots,
                        A_MERGE: adaptive_merge_slots(scores[sig], budget),
                        B_DROP: hard_drop_slots(scores[sig], budget),
                    }
                    for cid, sl in variants.items():
                        vec = compress_slots(sl, hidden, embed)[0].mean(axis=0)
                        _record(t1, prompt_id=pid, condition=cid, signal=sig, ref_logits=ref, logits=_dry_readout(vec, signal, projection, prompt["code_ctx"]), targets=targets, cot_tokens=length, compressed_tokens=len(sl), ratio=m)

        if 2 in test_set:
            hybrid = scores["hybrid"]
            for depth in depth_list:
                gamma = 0.3 * (depth - 1)
                ref_d = _dry_readout(full_vec, signal, projection, prompt["code_ctx"], gamma=gamma)
                drop_d = _dry_readout(zero, signal, projection, prompt["code_ctx"])
                _record(t2, prompt_id=pid, condition=C0_FULL, ref_logits=ref_d, logits=ref_d, targets=targets, cot_tokens=length, compressed_tokens=length, depth=depth)
                _record(t2, prompt_id=pid, condition=C8_DROP_COT, ref_logits=ref_d, logits=drop_d, targets=targets, cot_tokens=length, compressed_tokens=0, depth=depth)
                for m in depth_ratio_list:
                    budget = budget_for_ratio(length, m)
                    for cid, sl in ((C_FIXED, fixed_slots(length, m)), (A_MERGE, adaptive_merge_slots(hybrid, budget))):
                        vec = compress_slots(sl, hidden, embed)[0].mean(axis=0)
                        logits = _dry_readout(vec, signal, projection, prompt["code_ctx"], gamma=gamma)
                        _record(t2, prompt_id=pid, condition=cid, ref_logits=ref_d, logits=logits, targets=targets, cot_tokens=length, compressed_tokens=len(sl), ratio=m, depth=depth)

        if 3 in test_set:
            spans = detect_filler_spans(scores["surprise"])
            base = loop_list[0]
            for a, b in spans:
                effect = float(rng.uniform(0.03, 0.25))
                full_base = 1.0 + 0.05 * float(rng.normal())
                row: dict[str, Any] = {
                    "prompt_id": pid,
                    "span_start": int(a),
                    "span_end": int(b),
                    "span_len": int(b - a),
                }
                for loop in loop_list:
                    if loop == base:
                        row[f"nll_full_L{loop}"] = full_base
                        row[f"nll_drop_L{loop}"] = full_base + effect
                    else:
                        row[f"nll_full_L{loop}"] = full_base + 0.02 * abs(float(rng.normal()))
                        row[f"nll_drop_L{loop}"] = full_base + effect * float(rng.uniform(0.1, 0.5))
                t3_raw.append(row)

    result: dict[str, Any] = {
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
            "depth_ratios": depth_ratio_list,
            "depths": depth_list,
            "filler_loops": loop_list,
            "tests": sorted(test_set),
            "seed": seed,
            "bootstrap": n_bootstrap,
        },
        "summary": {},
    }

    if 1 in test_set:
        table = build_test1_table(t1, ratio_list, SIGNALS)
        cis = {
            f"{cid}|{sig}": paired_ci(t1, cid, C_FIXED, ratio=4, signal=sig, n_resamples=n_bootstrap, seed=seed)
            for cid in (A_MERGE, B_DROP)
            for sig in SIGNALS
        }
        cis[f"{A_MERGE}|{B_DROP}|hybrid"] = paired_ci(t1, A_MERGE, B_DROP, ratio=4, signal="hybrid", n_resamples=n_bootstrap, seed=seed)
        result["test1"] = {"table": table, "paired_ci95_at_R4": {k: (list(v) if v is not None else None) for k, v in cis.items()}, "verdict": verdict_t1(table, cis)}
        result["summary"]["T1"] = result["test1"]["verdict"]["verdict"]

    if 2 in test_set:
        table2 = build_test2_table(t2, depth_list, depth_ratio_list)
        result["test2"] = {"table": table2, "verdict": verdict_t2(table2)}
        result["summary"]["T2"] = result["test2"]["verdict"]["verdict"]

    if 3 in test_set:
        spans, summary3 = build_test3_span_records(t3_raw, loop_list, n_resamples=n_bootstrap, seed=seed)
        summary3["verdict"] = verdict_t3(summary3["n_hidden_compute_spans"], summary3["mean_recovery_by_loop"], summary3["paired_ci95_drop_minus_baseline_by_loop"])
        result["test3"] = {"spans": spans, **summary3}
        result["summary"]["T3"] = summary3["verdict"]["verdict"]

    return result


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


def _compressed_prefix_forward(
    model: Any,
    head_ids: Sequence[int],
    close_ids: Sequence[int],
    code: Sequence[int],
    slots: Sequence[Slot],
    hidden: np.ndarray,
    embed: np.ndarray,
    *,
    n_loops: int,
) -> np.ndarray:
    """Forward of ``head + [macro]*k + close + code`` with slot macro/boundary vectors."""
    h_vecs, e_vecs = compress_slots(slots, hidden, embed)
    k = len(slots)
    prefix = list(head_ids) + [MACRO_TOKEN_ID] * k + list(close_ids)
    positions = list(range(len(head_ids), len(head_ids) + k))
    logits = _forward(
        model,
        prefix + list(code),
        n_loops=n_loops,
        macro_positions=positions,
        macro_embeddings=[e for e in e_vecs],
        boundary_vectors=[h for h in h_vecs],
        logits_from=len(prefix) - 1,
    )
    return logits[: len(code)]


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Colab arm: T1/T2/T3 on Dory, loop count switched at runtime."""
    import torch  # lazy: dry-run and tests never need it

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    ratios = parse_ratios(ns.ratios)
    depth_ratios = parse_ratios(ns.depth_ratios)
    depths = parse_ratios(ns.depths)
    filler_loops = parse_ratios(ns.filler_loops)
    test_set = set(parse_tests(ns.tests))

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
    # An empty head (no system/user text) has no position that predicts CoT token 0.
    prompts = [p for p in prompts if p["head_ids"]]
    if not prompts:
        raise SystemExit("no usable prompts with a non-empty head (system/user text)")

    embed_weight = model.backbone.embeddings.weight
    device = embed_weight.device
    t1: list[dict[str, Any]] = []
    t2: list[dict[str, Any]] = []
    t3_raw: list[dict[str, Any]] = []
    prev_cot: tuple[np.ndarray, np.ndarray] | None = None
    tail = 16

    with torch.inference_mode():
        for p_idx, prompt in enumerate(prompts, start=1):
            head_ids = prompt["head_ids"]
            cot_ids = prompt["cot_ids"]
            close_ids = prompt["close_ids"]
            code = prompt["code_ids"]
            n_code = len(code)
            length = len(cot_ids)

            full_prefix = head_ids + cot_ids + close_ids
            ref_logits = _forward(model, full_prefix + code, n_loops=ns.n_loops, logits_from=len(full_prefix) - 1)

            h_in = _input_block_states(model, head_ids + cot_ids)
            cot_hidden = h_in[len(head_ids) : len(head_ids) + length]
            cot_embed = embed_weight[torch.as_tensor(cot_ids, device=device)].detach().float().cpu().numpy()
            if prev_cot is None:
                cross_hidden, cross_embed = cot_hidden[::-1].copy(), cot_embed[::-1].copy()
            else:
                cross_hidden, cross_embed = prev_cot

            start = len(head_ids) - 1
            raw = _forward(model, head_ids + cot_ids, n_loops=ns.n_loops, logits_from=max(start, 0))
            if start < 0:
                surprise = np.full(length, np.nan, dtype=np.float64)
                if length > 1:
                    surprise[1:] = surprise_scores(_log_softmax(raw[: length - 1]), cot_ids[1:])
                    surprise[0] = float(np.nanmax(surprise[1:]))
                else:
                    surprise[0] = 0.0
            else:
                surprise = surprise_scores(_log_softmax(raw[:length]), cot_ids)
            angle = angle_scores(cot_hidden)
            scores = {"surprise": surprise, "angle": angle, "hybrid": hybrid_scores(surprise, angle)}

            if 1 in test_set:
                _record(t1, prompt_id=prompt["prompt_id"], condition=C0_FULL, ref_logits=ref_logits, logits=ref_logits, targets=code, cot_tokens=length, compressed_tokens=length)
                for m in ratios:
                    budget = budget_for_ratio(length, m)
                    cross_h = _tile_to_length(cross_hidden, length)
                    cross_e = _tile_to_length(cross_embed, length)
                    fixed = fixed_slots(length, m)
                    logits = _compressed_prefix_forward(model, head_ids, close_ids, code, fixed, cross_h, cross_e, n_loops=ns.n_loops)
                    _record(t1, prompt_id=prompt["prompt_id"], condition=C6_CROSS, ref_logits=ref_logits, logits=logits, targets=code, cot_tokens=length, compressed_tokens=len(fixed), ratio=m)
                    fixed_logits = _compressed_prefix_forward(model, head_ids, close_ids, code, fixed, cot_hidden, cot_embed, n_loops=ns.n_loops)
                    for sig in SIGNALS:
                        _record(t1, prompt_id=prompt["prompt_id"], condition=C_FIXED, signal=sig, ref_logits=ref_logits, logits=fixed_logits, targets=code, cot_tokens=length, compressed_tokens=len(fixed), ratio=m)
                        for cid, sl in ((A_MERGE, adaptive_merge_slots(scores[sig], budget)), (B_DROP, hard_drop_slots(scores[sig], budget))):
                            logits = _compressed_prefix_forward(model, head_ids, close_ids, code, sl, cot_hidden, cot_embed, n_loops=ns.n_loops)
                            _record(t1, prompt_id=prompt["prompt_id"], condition=cid, signal=sig, ref_logits=ref_logits, logits=logits, targets=code, cot_tokens=length, compressed_tokens=len(sl), ratio=m)

            if 2 in test_set:
                for depth in depths:
                    ref_d = _forward(model, full_prefix + code, n_loops=depth, logits_from=len(full_prefix) - 1)
                    drop_prefix = head_ids + close_ids
                    drop_d = _forward(model, drop_prefix + code, n_loops=depth, logits_from=len(drop_prefix) - 1)
                    _record(t2, prompt_id=prompt["prompt_id"], condition=C0_FULL, ref_logits=ref_d, logits=ref_d, targets=code, cot_tokens=length, compressed_tokens=length, depth=depth)
                    _record(t2, prompt_id=prompt["prompt_id"], condition=C8_DROP_COT, ref_logits=ref_d, logits=drop_d[:n_code], targets=code, cot_tokens=length, compressed_tokens=0, depth=depth)
                    for m in depth_ratios:
                        budget = budget_for_ratio(length, m)
                        for cid, sl in ((C_FIXED, fixed_slots(length, m)), (A_MERGE, adaptive_merge_slots(scores["hybrid"], budget))):
                            logits = _compressed_prefix_forward(model, head_ids, close_ids, code, sl, cot_hidden, cot_embed, n_loops=depth)
                            _record(t2, prompt_id=prompt["prompt_id"], condition=cid, ref_logits=ref_d, logits=logits, targets=code, cot_tokens=length, compressed_tokens=len(sl), ratio=m, depth=depth)

            if 3 in test_set:
                spans = detect_filler_spans(surprise, tail=tail)
                base = min(filler_loops)
                for a, b in spans:
                    if b + tail > length:
                        continue
                    targets = cot_ids[b : b + tail]
                    spans_row: dict[str, Any] = {"prompt_id": prompt["prompt_id"], "span_start": int(a), "span_end": int(b), "span_len": int(b - a)}
                    for loop in filler_loops:
                        full_pref = head_ids + cot_ids[:b]
                        nll_full = _mean_nll(_forward(model, full_pref + targets, n_loops=loop, logits_from=len(full_pref) - 1)[:tail], targets)
                        drop_pref = head_ids + cot_ids[:a]
                        nll_drop = _mean_nll(_forward(model, drop_pref + targets, n_loops=loop, logits_from=len(drop_pref) - 1)[:tail], targets)
                        spans_row[f"nll_full_L{loop}"] = nll_full
                        spans_row[f"nll_drop_L{loop}"] = nll_drop
                    t3_raw.append(spans_row)
                if spans:
                    print(f"[{p_idx}/{len(prompts)}] {prompt['prompt_id']} L={length} spans={spans} base_loops={base}", flush=True)

            prev_cot = (cot_hidden, cot_embed)
            print(f"[{p_idx}/{len(prompts)}] {prompt['prompt_id']} L={length}", flush=True)
            del h_in

    result: dict[str, Any] = {
        "mode": "run",
        "synthetic": False,
        "model": ns.model,
        "n_loops": ns.n_loops,
        "kv_cache_mode": "per_loop",
        "n_prompts": len(prompts),
        "ratios": ratios,
        "depth_ratios": depth_ratios,
        "depths": depths,
        "filler_loops": filler_loops,
        "code_nll_tokens": ns.code_nll_tokens,
        "summary": {},
    }

    if 1 in test_set:
        table = build_test1_table(t1, ratios, SIGNALS)
        cis = {
            f"{cid}|{sig}": paired_ci(t1, cid, C_FIXED, ratio=4, signal=sig, n_resamples=ns.bootstrap, seed=ns.seed)
            for cid in (A_MERGE, B_DROP)
            for sig in SIGNALS
        }
        cis[f"{A_MERGE}|{B_DROP}|hybrid"] = paired_ci(t1, A_MERGE, B_DROP, ratio=4, signal="hybrid", n_resamples=ns.bootstrap, seed=ns.seed)
        result["test1"] = {"table": table, "paired_ci95_at_R4": {k: (list(v) if v is not None else None) for k, v in cis.items()}, "verdict": verdict_t1(table, cis)}
        result["summary"]["T1"] = result["test1"]["verdict"]["verdict"]

    if 2 in test_set:
        table2 = build_test2_table(t2, depths, depth_ratios)
        result["test2"] = {"table": table2, "verdict": verdict_t2(table2)}
        result["summary"]["T2"] = result["test2"]["verdict"]["verdict"]

    if 3 in test_set:
        spans, summary3 = build_test3_span_records(t3_raw, filler_loops, n_resamples=ns.bootstrap, seed=ns.seed)
        summary3["verdict"] = verdict_t3(summary3["n_hidden_compute_spans"], summary3["mean_recovery_by_loop"], summary3["paired_ci95_drop_minus_baseline_by_loop"])
        result["test3"] = {"spans": spans, **summary3}
        result["summary"]["T3"] = summary3["verdict"]["verdict"]

    return result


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


def _render_t1(test: Mapping[str, Any]) -> list[str]:
    lines = [
        "## T1 - adaptive anchors + bullshit merging vs hard drop vs fixed v3",
        "",
        "| R | signal | condition | n | compressed | eff. ratio | top-1 | KL median | dNLL | gap % |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in test.get("table", []):
        lines.append(
            "| {r} | {sig} | {cond} | {n} | {comp} | {eff} | {top1} | {kl} | {dnll} | {gap} |".format(
                r=_fmt(row.get("ratio")),
                sig=row.get("signal") or "-",
                cond=row.get("condition"),
                n=_fmt(row.get("n")),
                comp=_fmt(row.get("mean_compressed_cot_tokens"), ".2f"),
                eff=_fmt(row.get("effective_ratio"), ".2f"),
                top1=_fmt(row.get("top1")),
                kl=_fmt(row.get("kl_median")),
                dnll=_fmt(row.get("mean_code_nll_delta"), "+.4f"),
                gap=_fmt(row.get("gap_recovery_pct"), ".1f"),
            )
        )
    lines += ["", "Paired 95% CI at R=4:", "", "| comparison | 95% CI |", "|---|---|"]
    for key, ci in test.get("paired_ci95_at_R4", {}).items():
        ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else "n/a"
        lines.append(f"| {key} | {ci_txt} |")
    verdict = test.get("verdict", {})
    lines += ["", f"**T1 verdict: {verdict.get('verdict')}** - {verdict.get('reason', '')}", ""]
    return lines


def _render_t2(test: Mapping[str, Any]) -> list[str]:
    lines = [
        "## T2 - recurrent loop depth vs superposition",
        "",
        "| L | R | method | n | compressed | dNLL | gap % |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in test.get("table", []):
        lines.append(
            "| {d} | {r} | {cond} | {n} | {comp} | {dnll} | {gap} |".format(
                d=row.get("depth"),
                r=_fmt(row.get("ratio")),
                cond=row.get("condition"),
                n=_fmt(row.get("n")),
                comp=_fmt(row.get("mean_compressed_cot_tokens"), ".2f"),
                dnll=_fmt(row.get("mean_code_nll_delta"), "+.4f"),
                gap=_fmt(row.get("gap_recovery_pct"), ".1f"),
            )
        )
    verdict = test.get("verdict", {})
    lines += ["", f"**T2 verdict: {verdict.get('verdict')}** - {verdict.get('reason', '')}", ""]
    return lines


def _render_t3(test: Mapping[str, Any]) -> list[str]:
    loops = test.get("recovery_loops", [])
    lines = [
        "## T3 - vertical loops replacing dropped filler",
        "",
        f"- spans: {_fmt(test.get('n_spans'))} | hidden-compute spans: {_fmt(test.get('n_hidden_compute_spans'))}",
        f"- baseline loops: {_fmt(test.get('filler_base_loops'))} | recovery loops: {loops}",
        "",
        "| recovery L | mean recovery | 95% CI (drop - baseline) |",
        "|---:|---:|---|",
    ]
    for loop in loops:
        rec = test.get("mean_recovery_by_loop", {}).get(loop)
        ci = test.get("paired_ci95_drop_minus_baseline_by_loop", {}).get(loop)
        ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else "n/a"
        lines.append(f"| {loop} | {_fmt(rec, '.3f')} | {ci_txt} |")
    verdict = test.get("verdict", {})
    lines += ["", f"**T3 verdict: {verdict.get('verdict')}** - {verdict.get('reason', '')}", ""]
    return lines


def render_markdown(result: Mapping[str, Any]) -> str:
    summary = result.get("summary", {})
    lines = [
        "# Move 37 adaptive v4 (surprise/angle + depth + vertical loops)",
        "",
        f"- mode: `{result.get('mode')}`",
        "- verdicts: "
        + ", ".join(f"{k}={v}" for k, v in summary.items())
        if summary
        else "- verdicts: none",
    ]
    if "model" in result:
        lines.append(f"- model: `{result['model']}`")
    if "n_prompts" in result:
        lines.append(f"- prompts: {result['n_prompts']} | loops: {result.get('n_loops')}")
    lines.append("")
    if "test1" in result:
        lines += _render_t1(result["test1"])
    if "test2" in result:
        lines += _render_t2(result["test2"])
    if "test3" in result:
        lines += _render_t3(result["test3"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move 37 adaptive v4 (T1 adaptive merge, T2 loop depth, T3 vertical loops).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--ratios", default=DEFAULT_RATIOS, help="T1 compression ratios")
    parser.add_argument("--depth-ratios", default=DEFAULT_DEPTH_RATIOS, help="T2 compression ratios")
    parser.add_argument("--depths", default=DEFAULT_DEPTHS, help="T2 recurrent loop counts")
    parser.add_argument("--filler-loops", default=DEFAULT_FILLER_LOOPS, help="T3 loop counts")
    parser.add_argument("--tests", default=DEFAULT_TESTS, help="subset of 1,2,3")
    parser.add_argument("--output-dir", type=Path, default=None, help="directory for adaptive_v4.json/.md")
    # shared with the run arm
    parser.add_argument("--model", default=DORY_REPO)
    parser.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA)])
    parser.add_argument("--limit-prompts", type=int, default=32)
    parser.add_argument("--code-nll-tokens", type=int, default=64)
    parser.add_argument("--n-loops", type=int, default=2, help="baseline loop count for the run arm")
    parser.add_argument("--min-cot-tokens", type=int, default=64)
    parser.add_argument("--max-cot-tokens", type=int, default=2048)
    parser.add_argument("--max-seq-tokens", type=int, default=8192)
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
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _emit(result: Mapping[str, Any], output_dir: Path | None) -> None:
    safe = _json_safe(result)
    text = json.dumps(safe, indent=2, ensure_ascii=False)
    markdown = render_markdown(safe)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "adaptive_v4.json").write_text(text + "\n", encoding="utf-8")
        (output_dir / "adaptive_v4.md").write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {output_dir / 'adaptive_v4.json'} and {output_dir / 'adaptive_v4.md'}")
    else:
        print(text)
    print("\nVERDICT: " + ", ".join(f"{k}={v}" for k, v in safe["summary"].items()))


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    tests = parse_tests(ns.tests)
    if ns.mode == "dry-run":
        result = run_dry_run(
            code_nll_tokens=ns.code_nll_tokens,
            ratios=parse_ratios(ns.ratios),
            depth_ratios=parse_ratios(ns.depth_ratios),
            depths=parse_ratios(ns.depths),
            filler_loops=parse_ratios(ns.filler_loops),
            tests=tests,
            seed=ns.seed,
            n_bootstrap=ns.bootstrap,
        )
        _emit(result, ns.output_dir)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
