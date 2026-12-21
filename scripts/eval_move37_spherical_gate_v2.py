#!/usr/bin/env python3
"""Move 37 Spherical Hyper-Token Gate v2: multi-span full-CoT compression.

v1 (``eval_move37_spherical_gate.py``) compressed one short span in the middle
of a long CoT and measured next-token KL there, which hit a ceiling. v2 fixes
both the test design and the aggregator:

* compress the ENTIRE CoT (``len(cot) >= 128`` tokens) into ``K`` contiguous
  hyper-tokens (``--k-hyper``, default 16), i.e. 100% coverage;
* measure teacher-forced ``delta NLL`` over the first ``--code-nll-tokens``
  tokens of the final code answer AFTER ``</think>`` (plus boundary
  KL / top-1 / top-5 on the first code token);
* compare conditions on the exact same prompt prefix + ``</think>`` + code
  suffix.

Conditions (all share the same code suffix)
-------------------------------------------
C0_full            uncompressed full CoT (oracle, dNLL == 0)
C1_block_last      K raw last-token hidden states (1 per block, no averaging)
C4_chordal         K uniform chordal spherical means
C4_salience        K directional-salience weighted spherical means
C4_recency         K linearly recency-weighted spherical means
C5_karcher         K Karcher/Frechet spherical means
C6_cross_shuffled  K chordal means taken from ANOTHER problem's CoT
C7_random_unit     K random unit vectors (absolute negative control)
C8_drop_cot        CoT completely removed (`` </think> `` only), measures how
                   much the CoT actually helps the code

Pre-registered anti-ceiling verdict (``evaluate_v2_verdict``)
-------------------------------------------------------------
ANTI_CEILING  mean dNLL(C6) >= 0.10 AND mean dNLL(C8) >= 0.10
GO            anti-ceiling AND best spherical ratio <= 0.50 AND paired
              bootstrap 95% CI of (best - C1) has hi < 0
PARTIAL_SIGNAL  anti-ceiling AND ratio <= 0.75 (25%-50% of the gap recovered,
              or 50%+ without a CI excluding zero)
NO_GO         anti-ceiling AND ratio > 0.75
CEILING_INVALID  anti-ceiling fails

Norm scaling reuses v1's nGPT ``rho`` rule: a direction is scaled to
``rho = median embedding norm`` of its block (``scale_to_rho``).

Modes
-----
``--mode dry-run``  full synthetic end-to-end pipeline on CPU (0 CU, no torch)
``--mode run``      lazy ``import torch``; Dory via ``lib.dory.load_dory``

Examples (from the repo root)
----------------------------
    python scripts/eval_move37_spherical_gate_v2.py --mode dry-run
    python scripts/eval_move37_spherical_gate_v2.py --mode run \
        --output-dir artifacts/f3/move37_spherical_gate_v2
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
MIN_COT_TOKENS = 128
DEFAULT_DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"

CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("C0_full", "full CoT (oracle)", "uncompressed"),
    ("C1_block_last", "last token per block", "hidden"),
    ("C4_chordal", "uniform chordal mean", "hidden"),
    ("C4_salience", "directional-salience weighted mean", "hidden"),
    ("C4_recency", "recency-weighted mean", "hidden"),
    ("C5_karcher", "Karcher mean", "hidden"),
    ("C6_cross_shuffled", "another problem's CoT", "hidden"),
    ("C7_random_unit", "random unit vector", "hidden"),
    ("C8_drop_cot", "CoT removed", "none"),
)
CONDITION_IDS: tuple[str, ...] = tuple(c[0] for c in CONDITIONS)
SPHERICAL_METHODS: tuple[str, ...] = ("C4_chordal", "C4_salience", "C4_recency", "C5_karcher")
FULL_CONDITION = "C0_full"
BLOCK_LAST_CONDITION = "C1_block_last"
CROSS_SHUFFLED_CONDITION = "C6_cross_shuffled"
DROP_COT_CONDITION = "C8_drop_cot"

ANTI_CEILING_MIN_DELTA_NLL = 0.10
GO_RECOVERY_MAX = 0.50
PARTIAL_RECOVERY_MAX = 0.75
SALIENCE_EPS = 1e-6


# ---------------------------------------------------------------------------
# NumPy math reused verbatim from v1 (CPU-testable, no torch)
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


def karcher_spherical_mean(
    vecs: Iterable[Sequence[float]],
    n_iters: int = 10,
    weights: Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-10,
) -> np.ndarray:
    """Intrinsic (Frechet/Karcher) mean on S^{d-1}, initialized at the chordal mean."""
    if n_iters < 0:
        raise ValueError("n_iters must be >= 0")
    arr = _as_vector_matrix(vecs)
    arr = np.stack([_unit(row) for row in arr], axis=0)
    w = _weights(arr.shape[0], weights)
    x = _unit(w @ arr)
    for _ in range(int(n_iters)):
        cos = np.clip(arr @ x, -1.0, 1.0)
        theta = np.arccos(cos)
        sin_theta = np.sin(theta)
        small = theta < 1e-8
        ratio = np.empty_like(theta)
        ratio[small] = 1.0 + theta[small] ** 2 / 6.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio[~small] = theta[~small] / sin_theta[~small]
        ratio = np.nan_to_num(ratio, nan=1.0, posinf=1e6, neginf=-1e6)
        ratio = np.clip(ratio, -1e6, 1e6)
        step = w @ (ratio[:, None] * arr)
        norm = float(np.linalg.norm(step))
        if not math.isfinite(norm) or norm < 1e-12:
            break
        x_new = step / norm
        delta = float(np.linalg.norm(x_new - x))
        x = x_new
        if delta < tol:
            break
    return x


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
# Block partitioning and spherical aggregators
# ---------------------------------------------------------------------------
def partition_blocks(n_tokens: int, k: int) -> list[tuple[int, int]]:
    """Split ``n_tokens`` into ``min(k, n_tokens)`` contiguous, near-equal blocks.

    Every token belongs to exactly one block (100% coverage). The first
    ``n_tokens % k`` blocks get one extra token.
    """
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


def unit_rows(vecs: Iterable[Sequence[float]]) -> np.ndarray:
    """Row-normalize a (n, d) matrix to unit vectors."""
    arr = _as_vector_matrix(vecs)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("cannot normalize a zero vector")
    return arr / norms


def salience_weights(vecs: Iterable[Sequence[float]], eps: float = SALIENCE_EPS) -> np.ndarray:
    """Directional novelty ``w_i = 1 - <u_i, m> + eps``, normalized to sum 1.

    ``m`` is the block's chordal mean. Tokens that diverge from the block's
    dominant (syntactic filler) direction get more weight; identical vectors
    get uniform weight.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    u = unit_rows(vecs)
    m = _unit(u.mean(axis=0))
    w = np.maximum(1.0 - u @ m + eps, eps)
    return w / w.sum()


def recency_weights(n: int) -> np.ndarray:
    """Linear recency weights ``(i + 1) / sum_j (j + 1)``."""
    if n <= 0:
        raise ValueError("n must be positive")
    w = np.arange(1, n + 1, dtype=np.float64)
    return w / w.sum()


def salience_spherical_mean(vecs: Iterable[Sequence[float]], eps: float = SALIENCE_EPS) -> np.ndarray:
    arr = _as_vector_matrix(vecs)
    return chordal_spherical_mean(arr, weights=salience_weights(arr, eps=eps))


def recency_spherical_mean(vecs: Iterable[Sequence[float]]) -> np.ndarray:
    arr = _as_vector_matrix(vecs)
    return chordal_spherical_mean(arr, weights=recency_weights(arr.shape[0]))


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


def block_hyper_tokens(
    blocks: Sequence[Sequence[Sequence[float]]],
    method: str,
    *,
    rhos: Sequence[float] | None = None,
    karcher_iters: int = 10,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """One hyper-token vector per contiguous block for ``method``.

    Spherical methods return unit vectors, or vectors of norm ``rho`` when
    ``rhos`` is given. ``C1_block_last`` returns the raw unit last-token state
    (never rescaled). ``C8_drop_cot`` returns ``[]``.
    """
    if method == DROP_COT_CONDITION:
        return []
    block_arrs = [_as_vector_matrix(b) for b in blocks]
    if not block_arrs:
        raise ValueError("no blocks")
    if rhos is not None:
        rho_arr = np.asarray(rhos, dtype=np.float64).reshape(-1)
        if rho_arr.shape[0] != len(block_arrs):
            raise ValueError(f"rhos has {rho_arr.shape[0]} entries, expected {len(block_arrs)}")
    else:
        rho_arr = np.full(len(block_arrs), np.nan)
    if method == "C7_random_unit" and rng is None:
        raise ValueError("C7_random_unit needs an rng")
    out: list[np.ndarray] = []
    for block, rho in zip(block_arrs, rho_arr, strict=True):
        if method == BLOCK_LAST_CONDITION:
            out.append(_unit(block[-1]))
            continue
        if method == "C4_chordal":
            v = chordal_spherical_mean(block)
        elif method == "C4_salience":
            v = salience_spherical_mean(block)
        elif method == "C4_recency":
            v = recency_spherical_mean(block)
        elif method == "C5_karcher":
            v = karcher_spherical_mean(block, n_iters=karcher_iters)
        elif method == CROSS_SHUFFLED_CONDITION:
            v = chordal_spherical_mean(block)
        elif method == "C7_random_unit":
            v = _unit(rng.normal(size=block.shape[1]))
        else:
            raise ValueError(f"unknown method: {method}")
        if not math.isnan(float(rho)):
            v = scale_to_rho(v, float(rho))
        out.append(v)
    return out


# ---------------------------------------------------------------------------
# Metric aggregation and the v2 verdict
# ---------------------------------------------------------------------------
def _records_by_condition(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {cid: [] for cid in CONDITION_IDS}
    for rec in records:
        out.setdefault(str(rec["condition"]), []).append(rec)
    return out


def summarize_condition(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean top-1/top-5/dNLL and median/p95/mean KL for one condition."""
    if not records:
        return {
            "n": 0,
            "top1": float("nan"),
            "top5": float("nan"),
            "kl_mean": float("nan"),
            "kl_median": float("nan"),
            "kl_p95": float("nan"),
            "kl_max": float("nan"),
            "delta_nll": float("nan"),
        }
    kl = np.asarray([float(r["kl"]) for r in records], dtype=np.float64)
    return {
        "n": int(kl.size),
        "top1": float(np.mean([float(r["top1"]) for r in records])),
        "top5": float(np.mean([float(r["top5"]) for r in records])),
        "kl_mean": float(kl.mean()),
        "kl_median": float(np.median(kl)),
        "kl_p95": float(np.percentile(kl, 95)),
        "kl_max": float(kl.max()),
        "delta_nll": float(np.mean([float(r["delta_nll"]) for r in records])),
    }


def condition_table(by_condition: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for cid, name, boundary in CONDITIONS:
        summary = summarize_condition(by_condition.get(cid, []))
        rows.append({"id": cid, "condition": name, "boundary": boundary, **summary})
    return rows


def build_v2_metrics(
    by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-condition means plus the paired (best spherical - C1) bootstrap CI."""
    summaries = {cid: summarize_condition(by_condition.get(cid, [])) for cid in CONDITION_IDS}
    mean_delta = {cid: float(summaries[cid]["delta_nll"]) for cid in CONDITION_IDS}

    missing = [cid for cid in SPHERICAL_METHODS if summaries[cid]["n"] == 0]
    if missing:
        raise ValueError(f"no records for spherical conditions: {missing}")
    if summaries[BLOCK_LAST_CONDITION]["n"] == 0:
        raise ValueError("no records for C1_block_last")

    best = min(SPHERICAL_METHODS, key=lambda cid: mean_delta[cid])

    best_by_prompt = {
        str(r["prompt_id"]): float(r["delta_nll"]) for r in by_condition.get(best, [])
    }
    diffs_by_prompt: dict[str, list[float]] = {}
    for rec in by_condition.get(BLOCK_LAST_CONDITION, []):
        pid = str(rec["prompt_id"])
        if pid in best_by_prompt:
            diffs_by_prompt.setdefault(pid, []).append(best_by_prompt[pid] - float(rec["delta_nll"]))
    diffs = [x for vals in diffs_by_prompt.values() for x in vals]
    ci = (
        bootstrap_clustered_ci(diffs_by_prompt, stat=np.mean, n_resamples=n_bootstrap, seed=seed)
        if diffs_by_prompt
        else None
    )

    c6 = mean_delta[CROSS_SHUFFLED_CONDITION]
    ratio = (mean_delta[best] / c6) if c6 > 0 else None

    return {
        "mean_delta_nll": mean_delta,
        "kl_median": {cid: float(summaries[cid]["kl_median"]) for cid in CONDITION_IDS},
        "top1": {cid: float(summaries[cid]["top1"]) for cid in CONDITION_IDS},
        "top5": {cid: float(summaries[cid]["top5"]) for cid in CONDITION_IDS},
        "best_spherical": best,
        "recovery_ratio": ratio,
        "paired_ci95_best_minus_block_last": list(ci) if ci is not None else None,
        "paired_diff_mean": float(np.mean(diffs)) if diffs else None,
        "n_prompts": len(diffs_by_prompt),
    }


def evaluate_v2_verdict(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered anti-ceiling / GO / PARTIAL / NO_GO rules."""
    if "mean_delta_nll" not in metrics:
        raise ValueError("metrics missing 'mean_delta_nll'")
    mean = metrics["mean_delta_nll"]
    required = (*SPHERICAL_METHODS, BLOCK_LAST_CONDITION, CROSS_SHUFFLED_CONDITION, DROP_COT_CONDITION)
    missing = [cid for cid in required if cid not in mean]
    if missing:
        raise ValueError(f"mean_delta_nll missing conditions: {missing}")
    values = {cid: float(mean[cid]) for cid in required}
    if any(not math.isfinite(v) for v in values.values()):
        raise ValueError("mean_delta_nll values must be finite")

    c6 = values[CROSS_SHUFFLED_CONDITION]
    c8 = values[DROP_COT_CONDITION]
    anti_ceiling = c6 >= ANTI_CEILING_MIN_DELTA_NLL and c8 >= ANTI_CEILING_MIN_DELTA_NLL

    best = min(SPHERICAL_METHODS, key=lambda cid: values[cid])
    best_delta = values[best]
    ratio = (best_delta / c6) if c6 > 0 else float("inf")

    ci = metrics.get("paired_ci95_best_minus_block_last")
    ci_lo: float | None = None
    ci_hi: float | None = None
    if ci is not None:
        ci_lo, ci_hi = float(ci[0]), float(ci[1])
    ci_beats_block_last = ci_hi is not None and ci_hi < 0.0

    checks: list[dict[str, Any]] = [
        {
            "id": "ANTI-CEILING-1",
            "kind": "anti-ceiling",
            "name": "cross-shuffled CoT breaks the code",
            "value": c6,
            "threshold": f">= {ANTI_CEILING_MIN_DELTA_NLL}",
            "passed": c6 >= ANTI_CEILING_MIN_DELTA_NLL,
        },
        {
            "id": "ANTI-CEILING-2",
            "kind": "anti-ceiling",
            "name": "dropping the CoT breaks the code",
            "value": c8,
            "threshold": f">= {ANTI_CEILING_MIN_DELTA_NLL}",
            "passed": c8 >= ANTI_CEILING_MIN_DELTA_NLL,
        },
        {
            "id": "V2-1",
            "kind": "go",
            "name": f"best spherical ({best}) recovers >= 50% of the C6 gap",
            "value": {"best": best, "delta_nll": best_delta, "ratio": ratio},
            "threshold": f"ratio <= {GO_RECOVERY_MAX}",
            "passed": ratio <= GO_RECOVERY_MAX,
        },
        {
            "id": "V2-2",
            "kind": "go",
            "name": "best spherical beats C1_block_last (paired CI excludes 0)",
            "value": {"ci95": [ci_lo, ci_hi]},
            "threshold": "CI hi < 0",
            "passed": ci_beats_block_last,
        },
    ]

    if not anti_ceiling:
        verdict = "CEILING_INVALID"
        reason = (
            f"anti-ceiling failed: mean dNLL(C6)={c6:.4f}, mean dNLL(C8)={c8:.4f}, "
            f"both must be >= {ANTI_CEILING_MIN_DELTA_NLL}"
        )
    elif ratio <= GO_RECOVERY_MAX and ci_beats_block_last:
        verdict = "GO"
        reason = (
            f"{best} recovers >= 50% of the C6 gap (ratio {ratio:.3f}) and its paired "
            f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}] excludes 0 vs C1"
        )
    elif ratio <= PARTIAL_RECOVERY_MAX:
        verdict = "PARTIAL_SIGNAL"
        if ratio <= GO_RECOVERY_MAX:
            reason = (
                f"{best} recovers >= 50% of the C6 gap (ratio {ratio:.3f}) but the paired "
                "95% CI vs C1 includes 0"
            )
        else:
            reason = (
                f"{best} recovers 25%-50% of the C6 gap (ratio {ratio:.3f}); evidence for "
                "spherical warm-start + micro-training, not zero-train"
            )
    else:
        verdict = "NO_GO"
        reason = f"{best} recovers < 25% of the C6 gap (ratio {ratio:.3f})"

    return {
        "verdict": verdict,
        "reason": reason,
        "anti_ceiling": anti_ceiling,
        "best_spherical": best,
        "recovery_ratio": ratio if math.isfinite(ratio) else None,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (0 CU, no torch)
# ---------------------------------------------------------------------------
def _synthetic_block(
    rng: np.random.Generator, signal: np.ndarray, dim: int, block_tokens: int
) -> np.ndarray:
    """Filler tokens around a syntactic direction plus one decision token."""
    if block_tokens < 2:
        raise ValueError("block_tokens must be >= 2")
    syntactic = _unit(signal * 0.25 + rng.normal(size=dim))
    vecs = [_unit(syntactic + 0.25 * rng.normal(size=dim)) for _ in range(block_tokens - 1)]
    decision = _unit(signal + 0.15 * rng.normal(size=dim))
    vecs.append(decision)
    rng.shuffle(vecs)
    return np.stack(vecs, axis=0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(logits))


def run_dry_run(
    *,
    n_prompts: int = 16,
    block_tokens: int = 6,
    dim: int = 32,
    vocab: int = 128,
    k_hyper: int = 16,
    code_nll_tokens: int = 8,
    seed: int = 0,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising blocks -> means -> dNLL -> verdict."""
    if n_prompts < 2:
        raise ValueError("n_prompts must be >= 2 for the cross-shuffled control")
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(vocab, dim)) / math.sqrt(dim)
    scale = 3.0
    signals = [_unit(rng.normal(size=dim)) for _ in range(n_prompts)]
    all_blocks = [
        [_synthetic_block(rng, signals[p], dim, block_tokens) for _ in range(k_hyper)]
        for p in range(n_prompts)
    ]
    code_ctx = rng.normal(size=(code_nll_tokens, vocab)) * 0.5

    records: list[dict[str, Any]] = []
    for p in range(n_prompts):
        blocks = all_blocks[p]
        cross_blocks = all_blocks[(p + 1) % n_prompts]
        rhos = [float(rng.uniform(0.5, 1.5)) for _ in blocks]
        ref_vec = signals[p]

        def _readout(vec: np.ndarray) -> np.ndarray:
            return np.stack(
                [scale * (projection @ vec) + code_ctx[t] for t in range(code_nll_tokens)],
                axis=0,
            )

        ref_logits = _readout(ref_vec)
        targets = [
            int(rng.choice(vocab, p=_softmax(ref_logits[t]))) for t in range(code_nll_tokens)
        ]

        def _mean_vector(
            method: str,
            source_blocks: Sequence[Any],
            *,
            rhos: Sequence[float] = rhos,
            rng: np.random.Generator = rng,
        ) -> np.ndarray:
            vecs = block_hyper_tokens(source_blocks, method, rhos=rhos, rng=rng)
            return _unit(np.mean(np.stack(vecs, axis=0), axis=0))

        cond_vectors = {
            FULL_CONDITION: ref_vec,
            BLOCK_LAST_CONDITION: _mean_vector(BLOCK_LAST_CONDITION, blocks),
            "C4_chordal": _mean_vector("C4_chordal", blocks),
            "C4_salience": _mean_vector("C4_salience", blocks),
            "C4_recency": _mean_vector("C4_recency", blocks),
            "C5_karcher": _mean_vector("C5_karcher", blocks),
            CROSS_SHUFFLED_CONDITION: _mean_vector("C4_chordal", cross_blocks),
            "C7_random_unit": _mean_vector("C7_random_unit", blocks),
            DROP_COT_CONDITION: np.zeros(dim),
        }
        for cid, vec in cond_vectors.items():
            logits = _readout(vec)
            kl = float(kl_divergence_from_logits(ref_logits[0], logits[0]))
            top1, top5 = _topk_agreement(ref_logits[0], logits[0])
            records.append(
                {
                    "condition": cid,
                    "prompt_id": f"syn-{p:03d}",
                    "kl": kl,
                    "top1": top1,
                    "top5": top5,
                    "delta_nll": _nll_delta(ref_logits, logits, targets),
                }
            )

    by_condition = _records_by_condition(records)
    metrics = build_v2_metrics(by_condition, n_bootstrap=n_bootstrap, seed=seed)
    verdict = evaluate_v2_verdict(metrics)
    return {
        "mode": "dry-run",
        "synthetic": True,
        "compute_units": 0.0,
        "torch_used": False,
        "config": {
            "n_prompts": n_prompts,
            "block_tokens": block_tokens,
            "dim": dim,
            "vocab": vocab,
            "k_hyper": k_hyper,
            "code_nll_tokens": code_nll_tokens,
            "seed": seed,
        },
        "conditions": condition_table(by_condition),
        "gate_metrics": metrics,
        "verdict": verdict,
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
    max_seq_tokens: int,
) -> list[dict[str, Any]]:
    """Rows with a full CoT (>= 128 tokens), a code answer and a fitting sequence."""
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
        if len(cot_ids) < MIN_COT_TOKENS:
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


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Colab arm: full-CoT compression into K hyper-tokens, post-</think> code NLL."""
    import torch  # lazy: dry-run and tests never need it

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    model, tokenizer = load_dory(
        ns.model,
        n_loops=ns.n_loops,
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    torch.manual_seed(ns.seed)
    rng = np.random.default_rng(ns.seed)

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
        max_seq_tokens=ns.max_seq_tokens,
    )
    if not prompts:
        raise SystemExit(
            f"no usable prompts (need a CoT of >= {MIN_COT_TOKENS} tokens and a code answer)"
        )

    embed_weight = model.backbone.embeddings.weight
    device = embed_weight.device
    records: list[dict[str, Any]] = []
    prev_blocks: list[np.ndarray] | None = None

    with torch.inference_mode():
        for prompt in prompts:
            head_ids = prompt["head_ids"]
            cot_ids = prompt["cot_ids"]
            close_ids = prompt["close_ids"]
            code = prompt["code_ids"]
            n_code = len(code)

            full_prefix = head_ids + cot_ids + close_ids
            ref_logits = _forward(
                model,
                full_prefix + code,
                n_loops=ns.n_loops,
                logits_from=len(full_prefix) - 1,
            )
            ref_code = ref_logits[:n_code]

            h_in = _input_block_states(model, head_ids + cot_ids)
            cot_hidden = h_in[len(head_ids) : len(head_ids) + len(cot_ids)]
            block_index = partition_blocks(len(cot_ids), ns.k_hyper)
            blocks = [cot_hidden[a:b] for a, b in block_index]
            with torch.no_grad():
                block_embeds = [
                    embed_weight[torch.as_tensor(cot_ids[a:b], device=device)]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                    for a, b in block_index
                ]
            rhos = [block_rho(e) for e in block_embeds]
            macro_embeds = [
                scale_to_rho(e.mean(axis=0), rho) for e, rho in zip(block_embeds, rhos, strict=True)
            ]

            cross_blocks = prev_blocks if prev_blocks is not None else blocks[::-1]
            k = len(blocks)
            macro_positions = list(range(len(head_ids), len(head_ids) + k))

            cond_vectors: dict[str, list[np.ndarray]] = {
                BLOCK_LAST_CONDITION: block_hyper_tokens(blocks, BLOCK_LAST_CONDITION),
                "C4_chordal": block_hyper_tokens(blocks, "C4_chordal", rhos=rhos),
                "C4_salience": block_hyper_tokens(blocks, "C4_salience", rhos=rhos),
                "C4_recency": block_hyper_tokens(blocks, "C4_recency", rhos=rhos),
                "C5_karcher": block_hyper_tokens(
                    blocks, "C5_karcher", rhos=rhos, karcher_iters=ns.karcher_iters
                ),
                CROSS_SHUFFLED_CONDITION: block_hyper_tokens(
                    cross_blocks, CROSS_SHUFFLED_CONDITION, rhos=rhos
                ),
                "C7_random_unit": block_hyper_tokens(blocks, "C7_random_unit", rhos=rhos, rng=rng),
            }

            records.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "condition": FULL_CONDITION,
                    "kl": 0.0,
                    "top1": 1.0,
                    "top5": 1.0,
                    "delta_nll": 0.0,
                }
            )
            for cid, vectors in cond_vectors.items():
                comp_prefix = head_ids + [MACRO_TOKEN_ID] * k + close_ids
                cond_logits = _forward(
                    model,
                    comp_prefix + code,
                    n_loops=ns.n_loops,
                    macro_positions=macro_positions,
                    macro_embeddings=macro_embeds,
                    boundary_vectors=vectors,
                    logits_from=len(comp_prefix) - 1,
                )
                cond_code = cond_logits[:n_code]
                top1, top5 = _topk_agreement(ref_logits[0], cond_logits[0])
                records.append(
                    {
                        "prompt_id": prompt["prompt_id"],
                        "condition": cid,
                        "kl": float(kl_divergence_from_logits(ref_logits[0], cond_logits[0])),
                        "top1": top1,
                        "top5": top5,
                        "delta_nll": _nll_delta(ref_code, cond_code, code),
                    }
                )

            comp_prefix = head_ids + close_ids
            drop_logits = _forward(
                model,
                comp_prefix + code,
                n_loops=ns.n_loops,
                logits_from=len(comp_prefix) - 1,
            )
            top1, top5 = _topk_agreement(ref_logits[0], drop_logits[0])
            records.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "condition": DROP_COT_CONDITION,
                    "kl": float(kl_divergence_from_logits(ref_logits[0], drop_logits[0])),
                    "top1": top1,
                    "top5": top5,
                    "delta_nll": _nll_delta(ref_code, drop_logits[:n_code], code),
                }
            )
            prev_blocks = blocks
            del h_in

    by_condition = _records_by_condition(records)
    metrics = build_v2_metrics(by_condition, n_bootstrap=ns.bootstrap, seed=ns.seed)
    verdict = evaluate_v2_verdict(metrics)
    return {
        "mode": "run",
        "synthetic": False,
        "model": ns.model,
        "n_loops": ns.n_loops,
        "kv_cache_mode": "per_loop",
        "n_prompts": len(prompts),
        "k_hyper": ns.k_hyper,
        "code_nll_tokens": ns.code_nll_tokens,
        "conditions": condition_table(by_condition),
        "gate_metrics": metrics,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_markdown(result: Mapping[str, Any]) -> str:
    conds = result.get("conditions", [])
    metrics = result.get("gate_metrics", {})
    verdict = result.get("verdict", {})
    lines = [
        "# Move 37 spherical hyper-token gate v2",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- verdict: **{verdict.get('verdict')}** -- {verdict.get('reason')}",
    ]
    if "model" in result:
        lines.append(f"- model: `{result['model']}`")
    if "k_hyper" in result:
        lines.append(
            f"- prompts: {result['n_prompts']} | K hyper-tokens: {result['k_hyper']} | "
            f"code NLL tokens: {result['code_nll_tokens']} | loops: {result['n_loops']}"
        )
    lines += [
        "",
        "| cond | name | boundary | n | top-1 | top-5 | KL median | KL p95 | dNLL(code) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in conds:
        lines.append(
            "| {id} | {condition} | {boundary} | {n} | {top1:.4f} | {top5:.4f} | "
            "{kl_median:.4f} | {kl_p95:.4f} | {delta_nll:+.4f} |".format(**row)
        )
    lines += ["", "## Pre-registered checks", ""]
    for check in verdict.get("checks", []):
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"- [{mark}] `{check['id']}` {check['name']} = {check['value']} "
            f"(threshold {check['threshold']})"
        )
    if metrics.get("paired_ci95_best_minus_block_last"):
        lo, hi = metrics["paired_ci95_best_minus_block_last"]
        lines.append(
            f"- paired 95% bootstrap CI of mean dNLL(best spherical - C1), clustered by prompt: "
            f"[{lo:+.4f}, {hi:+.4f}]"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move 37 spherical hyper-token gate v2 (full-CoT compression).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="directory for gate_v2.json and gate_v2.md (stdout otherwise)")
    # run-only
    parser.add_argument("--model", default=DORY_REPO)
    parser.add_argument("--data", nargs="+", default=[str(DEFAULT_DATA)])
    parser.add_argument("--limit-prompts", type=int, default=48)
    parser.add_argument("--k-hyper", type=int, default=16)
    parser.add_argument("--code-nll-tokens", type=int, default=64)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--max-seq-tokens", type=int, default=8192)
    parser.add_argument("--karcher-iters", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    return parser


def _emit(result: Mapping[str, Any], output_dir: Path | None) -> None:
    text = json.dumps(result, indent=2, ensure_ascii=False)
    markdown = render_markdown(result)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "gate_v2.json").write_text(text + "\n", encoding="utf-8")
        (output_dir / "gate_v2.md").write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {output_dir / 'gate_v2.json'} and {output_dir / 'gate_v2.md'}")
    else:
        print(text)
    print(f"\nVERDICT: {result['verdict']['verdict']} -- {result['verdict']['reason']}")


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.mode == "dry-run":
        result = run_dry_run(
            seed=ns.seed, k_hyper=ns.k_hyper, code_nll_tokens=ns.code_nll_tokens
        )
        _emit(result, ns.output_dir)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
