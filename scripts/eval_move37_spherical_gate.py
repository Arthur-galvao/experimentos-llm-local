#!/usr/bin/env python3
"""Move 37 zero-train falsification gate: do spherical hyper-token means carry span information?

Implements the ~0.5 CU gate of ``docs/f3/MOVE37_HYPER_TOKENS_SPEC.md`` section 4.

Two modes
---------
``--mode dry-run`` (default)
    Full synthetic end-to-end pipeline on CPU: 0 CU, no torch import. Builds a
    realistic 7-condition table from synthetic unit vectors, runs the same
    aggregation / bootstrap / verdict code as the real run, prints JSON and the
    GO / NO-GO verdict.

``--mode run`` (Colab L4)
    Lazy ``import torch``; loads Dory through ``lib.dory.load_dory`` and runs
    64 held-out CoT prefixes x 5 spans x 7 conditions at ``n_loops=2``,
    ``kv_cache_mode=per_loop``. Writes the full JSON + Markdown summary with
    the automatic verdict.

Conditions (one forward each except C7, see ``--random-draws``)
----------------------------------------------------------------
C0 baseline_full_span  uncompressed prefix (the reference itself; KL == 0)
C1 last_token          span -> x_b
C2 first_token         span -> x_a
C4 chordal_mean        justnorm(mean) of the span's input-block states (primary)
C5 karcher_mean        intrinsic Frechet mean (curvature ablation)
C6 shuffled_mean       query-weighted mean with the weight/vector pairing shuffled
C7 random_unit         random unit vector, norm-matched (chance floor)

The primary comparison is C4 against C1 (strongest trivial baseline) and C6
(correspondence control); C0/C2/C5/C7 contextualise it.

Span injection
--------------
The span is replaced by one macro position. Its raw embedding is the mean of
the span's token embeddings (the input block reads raw embeddings), then the
input-block output at the macro position is overwritten with the condition
vector (the hidden boundary). The suffix is kept and positions are renumbered
by default (``--position-mode preserved`` isolates the RoPE shift).

Pre-registered thresholds (section 4.4)
---------------------------------------
GO requires all of: top-1 >= 0.90 and top-5 >= 0.98; median KL <= 0.05 and p95
KL <= 0.25; mean dNLL(32) <= 0.05; C4 beats C1 (bootstrap CI of the paired
difference excludes 0); median KL(C4) <= 0.5 * median KL(C6); >= 4 of the 5
block types with median KL <= 0.10.
NO-GO if top-1 < 0.80, median KL > 0.15, or C4 does not beat C1.
INCONCLUSIVE otherwise.

Examples (from the repo root)
-----------------------------
    python scripts/eval_move37_spherical_gate.py --mode dry-run
    python scripts/eval_move37_spherical_gate.py --mode run \
        --output-dir artifacts/f3/move37_spherical_gate
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
MACRO_TOKEN_ID = 0  # placeholder id; its embedding/hidden row is overwritten per condition

# ---------------------------------------------------------------------------
# Pre-registered thresholds (docs/f3/MOVE37_HYPER_TOKENS_SPEC.md section 4.4)
# ---------------------------------------------------------------------------
GO_TOP1_MIN = 0.90
GO_TOP5_MIN = 0.98
GO_KL_MEDIAN_MAX = 0.05
GO_KL_P95_MAX = 0.25
GO_DELTA_NLL_MAX = 0.05
GO_EFFECT_RATIO_MAX = 0.5
GO_BLOCK_TYPES_MIN = 4
GO_BLOCK_KL_MAX = 0.10

NOGO_TOP1_MAX = 0.80
NOGO_KL_MEDIAN_MAX = 0.15

BLOCK_TYPES: tuple[str, ...] = ("spec", "ALGO", "inv", "edge/CASE", "chk")

BLOCK_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("spec", re.compile(r"^[ \t]*spec[ \t]*:", re.MULTILINE)),
    ("ALGO", re.compile(r"^[ \t]*ALGO[ \t]*:", re.MULTILINE)),
    ("inv", re.compile(r"^[ \t]*inv[ \t]*:", re.MULTILINE)),
    ("edge/CASE", re.compile(r"^[ \t]*(?:edge|CASE)[ \t]*:", re.MULTILINE | re.IGNORECASE)),
    ("chk", re.compile(r"^[ \t]*chk[ \t]*:", re.MULTILINE)),
)

CONDITIONS: tuple[tuple[str, str, str], ...] = (
    # (id, name, boundary description)
    ("C0", "baseline_full_span", "uncompressed"),
    ("C1", "last_token", "hidden"),
    ("C2", "first_token", "hidden"),
    ("C4", "chordal_mean", "hidden"),
    ("C5", "karcher_mean", "hidden"),
    ("C6", "shuffled_mean", "hidden"),
    ("C7", "random_unit", "hidden"),
)

PRIMARY_CONDITION = "C4"
LAST_TOKEN_CONDITION = "C1"
SHUFFLED_CONDITION = "C6"


# ---------------------------------------------------------------------------
# Pure-Python / NumPy math utilities (CPU-testable, no torch)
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
    """Intrinsic (Frechet/Karcher) mean on S^{d-1}, initialized at the chordal mean.

    Fixed point ``x <- justnorm(sum_i w_i (theta_i / sin theta_i) h_i)`` with
    ``theta_i = arccos(<h_i, x>)``; ``theta -> 0`` uses ``1 + theta^2 / 6`` and
    near-antipodal terms are clamped so the iteration stays finite.
    """
    if n_iters < 0:
        raise ValueError("n_iters must be >= 0")
    arr = _as_vector_matrix(vecs)
    # Karcher mean is defined on the sphere; project inputs first.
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
    """Exact ``KL(softmax(p) || softmax(q))`` in float64, stable via log-softmax.

    Returns a float for 1-D inputs and an array for batched (..., V) inputs.
    ``-inf`` entries in ``q`` give ``+inf`` exactly where ``p`` has mass, as they should.
    """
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
    kl = np.maximum(kl, 0.0)  # kill -1e-17 round-off
    if np.ndim(kl) == 0:
        return float(kl)
    return kl


def _beats_ci(value: Mapping[str, Any]) -> bool:
    ci = value.get("paired_diff_ci95")
    if ci is not None:
        lo, hi = float(ci[0]), float(ci[1])
        return hi < 0.0 and lo <= hi
    return float(value["kl_spherical_median"]) < float(value["kl_last_token_median"])


def evaluate_gate_verdict(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the exact pre-registered GO / NO-GO / INCONCLUSIVE rules.

    Required keys: ``top1``, ``top5``, ``kl_median``, ``kl_p95``,
    ``delta_nll_32``, ``kl_spherical_median``, ``kl_last_token_median``,
    ``kl_shuffled_median``. Optional: ``paired_diff_ci95`` (lo, hi) and
    ``block_type_median_kl`` (mapping). The block-type check is only GO-binding
    when the mapping is supplied.
    """
    required = (
        "top1",
        "top5",
        "kl_median",
        "kl_p95",
        "delta_nll_32",
        "kl_spherical_median",
        "kl_last_token_median",
        "kl_shuffled_median",
    )
    missing = [k for k in required if k not in metrics]
    if missing:
        raise ValueError(f"metrics missing required keys: {missing}")
    values = {k: float(metrics[k]) for k in required}
    if any(not math.isfinite(v) for v in values.values()):
        raise ValueError("metrics must be finite")

    top1 = values["top1"]
    top5 = values["top5"]
    kl_median = values["kl_median"]
    kl_p95 = values["kl_p95"]
    delta_nll = values["delta_nll_32"]
    c4 = values["kl_spherical_median"]
    c1 = values["kl_last_token_median"]
    c6 = values["kl_shuffled_median"]

    beats_last_point = float(metrics["kl_spherical_median"]) < float(
        metrics["kl_last_token_median"]
    )
    beats_last_ci = _beats_ci(metrics)

    no_go_reasons: list[str] = []
    if top1 < NOGO_TOP1_MAX:
        no_go_reasons.append(f"top-1 {top1:.4f} < {NOGO_TOP1_MAX}")
    if kl_median > NOGO_KL_MEDIAN_MAX:
        no_go_reasons.append(f"median KL {kl_median:.4f} > {NOGO_KL_MEDIAN_MAX}")
    if not beats_last_point:
        no_go_reasons.append("spherical mean does not beat last-token")

    checks: list[dict[str, Any]] = [
        {
            "id": "GO-1a",
            "kind": "go",
            "name": "top-1 agreement",
            "value": top1,
            "threshold": f">= {GO_TOP1_MIN}",
            "passed": top1 >= GO_TOP1_MIN,
        },
        {
            "id": "GO-1b",
            "kind": "go",
            "name": "top-5 agreement",
            "value": top5,
            "threshold": f">= {GO_TOP5_MIN}",
            "passed": top5 >= GO_TOP5_MIN,
        },
        {
            "id": "GO-2a",
            "kind": "go",
            "name": "median KL",
            "value": kl_median,
            "threshold": f"<= {GO_KL_MEDIAN_MAX}",
            "passed": kl_median <= GO_KL_MEDIAN_MAX,
        },
        {
            "id": "GO-2b",
            "kind": "go",
            "name": "p95 KL",
            "value": kl_p95,
            "threshold": f"<= {GO_KL_P95_MAX}",
            "passed": kl_p95 <= GO_KL_P95_MAX,
        },
        {
            "id": "GO-3",
            "kind": "go",
            "name": "mean dNLL(32)",
            "value": delta_nll,
            "threshold": f"<= {GO_DELTA_NLL_MAX}",
            "passed": delta_nll <= GO_DELTA_NLL_MAX,
        },
        {
            "id": "GO-4",
            "kind": "go",
            "name": "C4 beats C1 (paired CI excludes 0)",
            "value": {"C4_median": c4, "C1_median": c1, "ci95": metrics.get("paired_diff_ci95")},
            "threshold": "CI hi < 0",
            "passed": bool(beats_last_ci),
        },
        {
            "id": "GO-5",
            "kind": "go",
            "name": "effect size vs shuffled mean",
            "value": {"C4_median": c4, "C6_median": c6, "ratio": (c4 / c6 if c6 > 0 else None)},
            "threshold": f"median KL(C4) <= {GO_EFFECT_RATIO_MAX} * median KL(C6)",
            "passed": c4 <= GO_EFFECT_RATIO_MAX * c6,
        },
    ]

    block_medians = metrics.get("block_type_median_kl")
    if block_medians:
        n_pass = sum(1 for v in block_medians.values() if float(v) <= GO_BLOCK_KL_MAX)
        checks.append(
            {
                "id": "GO-6",
                "kind": "go",
                "name": "block-type coverage",
                "value": {"n_passing": n_pass, "medians": dict(block_medians)},
                "threshold": f">= {GO_BLOCK_TYPES_MIN} block types with median KL <= {GO_BLOCK_KL_MAX}",
                "passed": n_pass >= GO_BLOCK_TYPES_MIN,
            }
        )

    checks.append(
        {
            "id": "NOGO-1",
            "kind": "no-go",
            "name": "top-1 floor",
            "value": top1,
            "threshold": f">= {NOGO_TOP1_MAX}",
            "passed": top1 >= NOGO_TOP1_MAX,
        }
    )
    checks.append(
        {
            "id": "NOGO-2",
            "kind": "no-go",
            "name": "median KL ceiling",
            "value": kl_median,
            "threshold": f"<= {NOGO_KL_MEDIAN_MAX}",
            "passed": kl_median <= NOGO_KL_MEDIAN_MAX,
        }
    )
    checks.append(
        {
            "id": "NOGO-3",
            "kind": "no-go",
            "name": "C4 beats C1",
            "value": {"C4_median": c4, "C1_median": c1},
            "threshold": "C4 < C1",
            "passed": bool(beats_last_point),
        }
    )

    if no_go_reasons:
        verdict = "NO-GO"
        reason = "; ".join(no_go_reasons)
    else:
        failed = [c["id"] for c in checks if c["kind"] == "go" and not c["passed"]]
        if failed:
            verdict = "INCONCLUSIVE"
            reason = "GO criteria not met: " + ", ".join(failed)
        else:
            verdict = "GO"
            reason = "all pre-registered GO criteria met"

    return {
        "verdict": verdict,
        "reason": reason,
        "no_go_reasons": no_go_reasons,
        "failed_go_checks": [c["id"] for c in checks if c["kind"] == "go" and not c["passed"]],
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Aggregation / statistics shared by dry-run and run
# ---------------------------------------------------------------------------
def _records_by_condition(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {cid: [] for cid, _, _ in CONDITIONS}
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
            "delta_nll_32": float("nan"),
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
        "delta_nll_32": float(np.mean([float(r["delta_nll"]) for r in records])),
    }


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


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank, normal approximation with tie correction."""
    d = np.asarray([float(x) for x in diffs if float(x) != 0.0], dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n": 0}
    ranks = np.empty(n)
    order = np.argsort(np.abs(d), kind="mergesort")
    abs_sorted = np.abs(d)[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_sorted[j + 1] == abs_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    stat = min(w_plus, w_minus)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    # tie correction
    _, counts = np.unique(np.abs(d), return_counts=True)
    var -= float(np.sum(counts**3 - counts)) / 48.0
    if var <= 0:
        return {"statistic": stat, "p_value": 1.0, "n": n}
    z = (stat - mean) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"statistic": stat, "p_value": float(min(1.0, p)), "n": n}


def build_gate_metrics(
    by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Turn per-span records into the exact metric bundle consumed by the verdict."""
    c4_records = list(by_condition.get(PRIMARY_CONDITION, []))
    if not c4_records:
        raise ValueError("no records for the primary condition C4")

    def _kl(rec: Mapping[str, Any]) -> float:
        return float(rec["kl"])

    c4_summary = summarize_condition(c4_records)
    c1_summary = summarize_condition(by_condition.get(LAST_TOKEN_CONDITION, []))
    c6_summary = summarize_condition(by_condition.get(SHUFFLED_CONDITION, []))

    # Paired C4 - C1 on the same (prompt, span).
    index: dict[tuple[str, int], float] = {}
    for rec in c4_records:
        index[(str(rec["prompt_id"]), int(rec["span_idx"]))] = _kl(rec)
    diffs_by_prompt: dict[str, list[float]] = {}
    for rec in by_condition.get(LAST_TOKEN_CONDITION, []):
        key = (str(rec["prompt_id"]), int(rec["span_idx"]))
        if key in index:
            diffs_by_prompt.setdefault(key[0], []).append(index[key] - _kl(rec))
    diffs = [x for vals in diffs_by_prompt.values() for x in vals]
    ci = (
        bootstrap_clustered_ci(diffs_by_prompt, stat=np.mean, n_resamples=n_bootstrap, seed=seed)
        if diffs_by_prompt
        else None
    )

    block_medians: dict[str, float] = {}
    for block in BLOCK_TYPES:
        vals = [_kl(r) for r in c4_records if r.get("block_type") == block]
        if vals:
            block_medians[block] = float(np.median(vals))

    return {
        "top1": c4_summary["top1"],
        "top5": c4_summary["top5"],
        "kl_median": c4_summary["kl_median"],
        "kl_p95": c4_summary["kl_p95"],
        "delta_nll_32": c4_summary["delta_nll_32"],
        "kl_spherical_median": c4_summary["kl_median"],
        "kl_last_token_median": c1_summary["kl_median"],
        "kl_shuffled_median": c6_summary["kl_median"],
        "paired_diff_ci95": list(ci) if ci is not None else None,
        "paired_diff_mean": float(np.mean(diffs)) if diffs else None,
        "wilcoxon_c4_vs_c1": wilcoxon_signed_rank(diffs) if diffs else None,
        "block_type_median_kl": block_medians,
        "n_spans": len(c4_records),
    }


def condition_table(by_condition: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for cid, name, boundary in CONDITIONS:
        summary = summarize_condition(by_condition.get(cid, []))
        rows.append({"id": cid, "condition": name, "boundary": boundary, **summary})
    return rows


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (0 CU, no torch)
# ---------------------------------------------------------------------------
def _synthetic_logits(direction: np.ndarray, projection: np.ndarray, scale: float) -> np.ndarray:
    return scale * (projection @ direction)


def run_dry_run(
    *,
    n_prompts: int = 64,
    spans_per_prompt: int = 5,
    dim: int = 32,
    vocab: int = 128,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising mean -> KL -> aggregate -> verdict."""
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(vocab, dim)) / math.sqrt(dim)
    scale = 3.0
    records: list[dict[str, Any]] = []
    for prompt_idx in range(n_prompts):
        for span_idx in range(spans_per_prompt):
            block = BLOCK_TYPES[(prompt_idx + span_idx) % len(BLOCK_TYPES)]
            base = _unit(rng.normal(size=dim))
            trend = _unit(rng.normal(size=dim))
            trend = _unit(trend - (trend @ base) * base)  # orthogonal per-position signal
            m = int(rng.choice([4, 8, 16]))
            centred = np.linspace(-0.5, 0.5, m)
            span = np.stack(
                [
                    _unit(base + 0.8 * c * trend + 0.15 * rng.normal(size=dim))
                    for c in centred
                ],
                axis=0,
            )
            q = _unit(base + trend)
            raw_w = np.exp(8.0 * (span @ q))
            weights = raw_w / raw_w.sum()
            shuffled_weights = weights[rng.permutation(m)]

            cond_vectors = {
                "C0": base,
                "C1": _unit(span[-1]),
                "C2": _unit(span[0]),
                "C4": chordal_spherical_mean(span),
                "C5": karcher_spherical_mean(span, n_iters=10),
                "C6": chordal_spherical_mean(span, weights=shuffled_weights),
                "C7": _unit(rng.normal(size=dim)),
            }
            ref_logits = _synthetic_logits(base, projection, scale)
            anchor = int(np.argmax(ref_logits))
            ref_logits = ref_logits.copy()
            ref_logits[anchor] += 6.0  # a dominant next token: realistic peaked distribution
            ref_top5 = np.argsort(ref_logits)[::-1][:5]
            ref_top1 = int(ref_top5[0])
            for cid, vec in cond_vectors.items():
                logits = _synthetic_logits(vec, projection, scale)
                logits = logits.copy()
                logits[anchor] += 6.0
                kl = float(kl_divergence_from_logits(ref_logits, logits))
                top5 = np.argsort(logits)[::-1][:5]
                records.append(
                    {
                        "condition": cid,
                        "prompt_id": f"syn-{prompt_idx:03d}",
                        "span_idx": span_idx,
                        "block_type": block,
                        "m": m,
                        "kl": kl,
                        "top1": 1.0 if int(np.argmax(logits)) == ref_top1 else 0.0,
                        "top5": 1.0 if ref_top1 in set(int(i) for i in top5) else 0.0,
                        # E[NLL_cond - NLL_ref] under samples from p_ref is exactly KL.
                        "delta_nll": kl,
                    }
                )

    by_condition = _records_by_condition(records)
    metrics = build_gate_metrics(by_condition, n_bootstrap=2_000, seed=seed)
    verdict = evaluate_gate_verdict(metrics)
    return {
        "mode": "dry-run",
        "synthetic": True,
        "compute_units": 0.0,
        "torch_used": False,
        "config": {
            "n_prompts": n_prompts,
            "spans_per_prompt": spans_per_prompt,
            "dim": dim,
            "vocab": vocab,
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


def _load_prompts(
    data_paths: Sequence[Path],
    tokenizer: Any,
    *,
    max_prefix_tokens: int,
    min_prefix_tokens: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Held-out CoT prefixes, round-robin across files so both pools appear."""
    rows: list[tuple[Path, dict[str, Any]]] = []
    for path in data_paths:
        if path.exists():
            rows.extend((path, row) for row in _read_jsonl(path))
        else:
            print(f"[warn] missing data file, skipping: {path}", file=sys.stderr)
    if not rows:
        return []
    by_file: dict[Path, list[dict[str, Any]]] = {}
    for path, row in rows:
        by_file.setdefault(path, []).append(row)
    order = list(by_file)
    queues = {p: list(by_file[p]) for p in order}
    prompts: list[dict[str, Any]] = []
    cursor = 0
    while len(prompts) < limit and any(queues[p] for p in order):
        path = order[cursor % len(order)]
        cursor += 1
        if not queues[path]:
            continue
        row = queues[path].pop(0)
        cot = str(row.get("cot") or "")
        if not cot:
            continue
        enc = tokenizer(cot, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        if len(ids) < min_prefix_tokens + 8:
            continue
        prefix_len = min(len(ids) - 1, max_prefix_tokens)
        prompts.append(
            {
                "prompt_id": f"{path.stem}:{row.get('task_id', len(prompts))}",
                "text": cot,
                "ids": ids,
                "prefix_len": prefix_len,
                "offsets": [(int(a), int(b)) for a, b in enc["offset_mapping"]],
            }
        )
    return prompts


def select_block_spans(
    text: str,
    offsets: Sequence[tuple[int, int]],
    prefix_len: int,
    *,
    spans_per_prompt: int = 5,
    allowed_lengths: Sequence[int] = (4, 8, 16),
) -> list[dict[str, Any]]:
    """One whole-block span per F3 block type, centred, length in {4,8,16}."""
    markers: list[tuple[int, str]] = []
    for name, pattern in BLOCK_MARKERS:
        for match in pattern.finditer(text):
            markers.append((match.start(), name))
    markers.sort()
    fence_positions = [m.start() for m in re.finditer(r"```", text)]
    spans: list[dict[str, Any]] = []
    for pos, (start_char, name) in enumerate(markers):
        end_char = markers[pos + 1][0] if pos + 1 < len(markers) else len(text)
        # Never cross a code fence.
        inside = [f for f in fence_positions if start_char <= f < end_char]
        if inside:
            end_char = inside[0]
        if any(f < start_char for f in fence_positions) and (
            len([f for f in fence_positions if f < start_char]) % 2 == 1
        ):
            continue  # marker itself inside a fence
        tok_idx = [
            i
            for i, (a, b) in enumerate(offsets[:prefix_len])
            if b > a and a >= start_char and b <= end_char
        ]
        if len(tok_idx) < min(allowed_lengths):
            continue
        m = max(a for a in allowed_lengths if a <= len(tok_idx))
        first = tok_idx[0]
        centre = tok_idx[len(tok_idx) // 2]
        start = max(first, centre - m // 2)
        start = min(start, tok_idx[-1] - m + 1)
        end = start + m
        if end >= prefix_len:
            continue  # keep a suffix so both sequences end on the same token
        spans.append(
            {
                "block_type": name,
                "start": int(start),
                "end": int(end),
                "m": int(m),
                "block_tokens": len(tok_idx),
            }
        )
        if len(spans) >= spans_per_prompt:
            break
    return spans


def _query_weights(q: np.ndarray, vecs: np.ndarray, temperature: float = 8.0) -> np.ndarray:
    logits = temperature * (vecs @ q)
    logits -= logits.max()
    w = np.exp(logits)
    return w / w.sum()


def _topk_agreement(ref_logits: np.ndarray, cond_logits: np.ndarray) -> tuple[float, float]:
    ref_top5 = set(int(i) for i in np.argsort(ref_logits)[::-1][:5])
    cond_top5 = set(int(i) for i in np.argsort(cond_logits)[::-1][:5])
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
    ref_lp = ref[idx, tgt] - np.log(np.sum(np.exp(ref[idx] - ref[idx].max(axis=1, keepdims=True)), axis=1)) - ref[idx].max(axis=1)
    cond_lp = cond[idx, tgt] - np.log(np.sum(np.exp(cond[idx] - cond[idx].max(axis=1, keepdims=True)), axis=1)) - cond[idx].max(axis=1)
    return float(np.mean(-cond_lp - (-ref_lp)))


def _prepare_model_forward(model: Any, input_ids: Sequence[int], *, position_ids: Sequence[int] | None = None,
                           n_loops: int, override_pos: int | None = None,
                           boundary: str | None = None, vector: np.ndarray | None = None,
                           macro_embedding: np.ndarray | None = None,
                           logits_from: int | None = None) -> np.ndarray:
    """Full-sequence Dory forward replicating DoryModel.forward, returning fp32 logits.

    ``logits_from`` slices the hidden states before the 131k-vocab head, so a
    1,024-token pass never materializes a 0.5 GB logits tensor.
    """
    import torch

    from lib.dory import justnorm

    backbone = model.backbone
    config = backbone.config
    n_in = int(config.n_input_layers)
    n_rec = int(config.n_recurrent_layers)
    device = next(model.parameters()).device
    ids = torch.as_tensor([list(input_ids)], dtype=torch.long, device=device)
    h = backbone.embeddings(ids)
    if override_pos is not None and macro_embedding is not None:
        h = h.clone()
        h[0, override_pos] = torch.as_tensor(
            macro_embedding, dtype=h.dtype, device=device
        )
    if position_ids is None:
        pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    else:
        pos = torch.as_tensor([list(position_ids)], dtype=torch.long, device=device)

    for layer in backbone.layers[:n_in]:
        h = layer(h, pos, None, 0, True, 0, None)
    if override_pos is not None and boundary == "hidden" and vector is not None:
        h = h.clone()
        h[0, override_pos] = torch.as_tensor(vector, dtype=h.dtype, device=device)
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


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Colab L4 arm: real Dory prefixes, 7 conditions, JSON + Markdown + verdict."""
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

    data_paths = [Path(p) for p in ns.data]
    prompts = _load_prompts(
        data_paths,
        tokenizer,
        max_prefix_tokens=ns.max_prefix_tokens,
        min_prefix_tokens=ns.min_prefix_tokens,
        limit=ns.limit_prompts,
    )
    if not prompts:
        raise SystemExit("no usable prompts found in --data")

    records: list[dict[str, Any]] = []
    n_spans_total = 0
    with torch.inference_mode():
        for prompt in prompts:
            ids: list[int] = prompt["ids"]
            prefix_len: int = prompt["prefix_len"]
            prefix_ids = ids[:prefix_len]
            cont_ids = ids[prefix_len : prefix_len + ns.nll_tokens]
            ref_seq = prefix_ids + cont_ids
            ref_logits_all = _prepare_model_forward(
                model, ref_seq, n_loops=ns.n_loops, logits_from=prefix_len - 1
            )
            ref_final = ref_logits_all[0]
            ref_cont = ref_logits_all[: len(cont_ids)]

            spans = select_block_spans(
                prompt["text"],
                prompt["offsets"],
                prefix_len,
                spans_per_prompt=ns.spans_per_prompt,
            )
            # Input-block states of the uncompressed prefix: the hidden boundary.
            h_in = _input_block_states(model, prefix_ids)
            embed_weight = model.backbone.embeddings.weight

            for span_idx, span in enumerate(spans):
                start, end = span["start"], span["end"]
                span_hidden = h_in[start:end]
                q = h_in[prefix_len - 1]
                weights = _query_weights(q, span_hidden)
                shuffled = weights[rng.permutation(weights.size)]
                with torch.no_grad():
                    span_embed = (
                        embed_weight[
                            torch.as_tensor(prefix_ids[start:end], device=embed_weight.device)
                        ]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                # Spec 2.3: match the hidden mean's direction but keep the span's
                # magnitude statistics (rho = median embedding norm).
                raw_mean = span_embed.mean(axis=0)
                rho = float(np.median(np.linalg.norm(span_embed, axis=1)))
                norm = float(np.linalg.norm(raw_mean))
                macro_embed = raw_mean * (rho / norm) if norm > 0 else raw_mean

                cond_vectors: dict[str, tuple[str, np.ndarray]] = {
                    "C1": ("hidden", _unit(span_hidden[-1])),
                    "C2": ("hidden", _unit(span_hidden[0])),
                    "C4": ("hidden", chordal_spherical_mean(span_hidden)),
                    "C5": ("hidden", karcher_spherical_mean(span_hidden, n_iters=ns.karcher_iters)),
                    "C6": ("hidden", chordal_spherical_mean(span_hidden, weights=shuffled)),
                }
                for draw in range(max(1, ns.random_draws)):
                    vec = _unit(rng.normal(size=span_hidden.shape[1]))
                    cond_vectors[f"C7#{draw}"] = ("hidden", vec)

                comp_prefix = prefix_ids[:start] + [MACRO_TOKEN_ID] + prefix_ids[end:]
                macro_pos = start
                if ns.position_mode == "preserved":
                    pos_ids = (
                        list(range(0, start))
                        + [start]
                        + list(range(end, prefix_len))
                        + list(range(prefix_len, prefix_len + len(cont_ids)))
                    )
                else:
                    pos_ids = None
                comp_seq = comp_prefix + cont_ids
                comp_final_idx = len(comp_prefix) - 1

                per_cond_metrics: dict[str, list[dict[str, float]]] = {}
                for cid, (boundary, vec) in cond_vectors.items():
                    logits_all = _prepare_model_forward(
                        model,
                        comp_seq,
                        position_ids=pos_ids,
                        n_loops=ns.n_loops,
                        override_pos=macro_pos,
                        boundary=boundary,
                        vector=vec,
                        macro_embedding=macro_embed,
                        logits_from=comp_final_idx,
                    )
                    final_logits = logits_all[0]
                    cont_logits = logits_all[: len(cont_ids)]
                    kl = float(kl_divergence_from_logits(ref_final, final_logits))
                    top1, top5 = _topk_agreement(ref_final, final_logits)
                    dnll = _nll_delta(ref_cont, cont_logits, cont_ids)
                    per_cond_metrics.setdefault(cid, []).append(
                        {"kl": kl, "top1": top1, "top5": top5, "delta_nll": dnll}
                    )

                base = {
                    "prompt_id": prompt["prompt_id"],
                    "span_idx": span_idx,
                    "block_type": span["block_type"],
                    "m": span["m"],
                }
                records.append(
                    {**base, "condition": "C0", "kl": 0.0, "top1": 1.0, "top5": 1.0, "delta_nll": 0.0}
                )
                for cid, vals in per_cond_metrics.items():
                    out_id = "C7" if cid.startswith("C7#") else cid
                    records.append(
                        {
                            **base,
                            "condition": out_id,
                            "kl": float(np.mean([v["kl"] for v in vals])),
                            "top1": float(np.mean([v["top1"] for v in vals])),
                            "top5": float(np.mean([v["top5"] for v in vals])),
                            "delta_nll": float(np.mean([v["delta_nll"] for v in vals])),
                        }
                    )
                n_spans_total += 1
            del h_in

    by_condition = _records_by_condition(records)
    metrics = build_gate_metrics(by_condition, n_bootstrap=ns.bootstrap, seed=ns.seed)
    verdict = evaluate_gate_verdict(metrics)
    return {
        "mode": "run",
        "synthetic": False,
        "model": ns.model,
        "n_loops": ns.n_loops,
        "kv_cache_mode": "per_loop",
        "position_mode": ns.position_mode,
        "n_prompts": len(prompts),
        "n_spans": n_spans_total,
        "nll_tokens": ns.nll_tokens,
        "conditions": condition_table(by_condition),
        "gate_metrics": metrics,
        "verdict": verdict,
    }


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


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_markdown(result: Mapping[str, Any]) -> str:
    conds = result.get("conditions", [])
    metrics = result.get("gate_metrics", {})
    verdict = result.get("verdict", {})
    lines = [
        "# Move 37 spherical hyper-token gate",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- verdict: **{verdict.get('verdict')}** -- {verdict.get('reason')}",
    ]
    if "model" in result:
        lines.append(f"- model: `{result['model']}`")
    if "n_prompts" in result:
        lines.append(
            f"- prompts: {result['n_prompts']} | spans: {result['n_spans']} | "
            f"loops: {result['n_loops']} | positions: {result['position_mode']}"
        )
    lines += [
        "",
        "| cond | name | boundary | n | top-1 | top-5 | KL median | KL p95 | KL mean | dNLL(32) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in conds:
        lines.append(
            "| {id} | {condition} | {boundary} | {n} | {top1:.4f} | {top5:.4f} | "
            "{kl_median:.4f} | {kl_p95:.4f} | {kl_mean:.4f} | {delta_nll_32:+.4f} |".format(**row)
        )
    lines += ["", "## Pre-registered checks", ""]
    for check in verdict.get("checks", []):
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"- [{mark}] `{check['id']}` {check['name']} = {check['value']} "
            f"(threshold {check['threshold']})"
        )
    if metrics.get("paired_diff_ci95"):
        lines.append(
            f"- bootstrap 95% CI of mean paired KL(C4-C1), clustered by prompt: "
            f"[{metrics['paired_diff_ci95'][0]:+.4f}, {metrics['paired_diff_ci95'][1]:+.4f}]"
        )
    if metrics.get("wilcoxon_c4_vs_c1"):
        w = metrics["wilcoxon_c4_vs_c1"]
        lines.append(f"- Wilcoxon signed-rank C4 vs C1: W={w['statistic']:.1f}, p={w['p_value']:.4g}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Move 37 zero-train spherical hyper-token falsification gate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None,
                        help="dry-run: optional JSON path (stdout otherwise)")
    # run-only
    parser.add_argument("--model", default=DORY_REPO)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="run: directory for gate.json and gate.md")
    parser.add_argument(
        "--data",
        nargs="+",
        default=[
            str(ROOT / "data" / "f3" / "f3_structural_noempty_260.jsonl"),
            str(ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"),
        ],
    )
    parser.add_argument("--limit-prompts", type=int, default=64)
    parser.add_argument("--spans-per-prompt", type=int, default=5)
    parser.add_argument("--nll-tokens", type=int, default=32)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--max-prefix-tokens", type=int, default=1024)
    parser.add_argument("--min-prefix-tokens", type=int, default=64)
    parser.add_argument("--position-mode", choices=("renumbered", "preserved"), default="renumbered")
    parser.add_argument("--random-draws", type=int, default=1,
                        help="C7 draws (spec uses 5; 1 keeps the gate at ~0.5 CU)")
    parser.add_argument("--karcher-iters", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.mode == "dry-run":
        result = run_dry_run(seed=ns.seed)
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if ns.output is not None:
            ns.output.parent.mkdir(parents=True, exist_ok=True)
            ns.output.write_text(text + "\n", encoding="utf-8")
            print(f"wrote {ns.output}")
        else:
            print(text)
        print(f"\nVERDICT: {result['verdict']['verdict']} -- {result['verdict']['reason']}")
        return 0

    result = run_real(ns)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    markdown = render_markdown(result)
    if ns.output_dir is not None:
        ns.output_dir.mkdir(parents=True, exist_ok=True)
        (ns.output_dir / "gate.json").write_text(text + "\n", encoding="utf-8")
        (ns.output_dir / "gate.md").write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {ns.output_dir / 'gate.json'} and {ns.output_dir / 'gate.md'}")
    else:
        print(text)
    print(f"\nVERDICT: {result['verdict']['verdict']} -- {result['verdict']['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
