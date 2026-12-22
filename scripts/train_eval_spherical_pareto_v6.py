#!/usr/bin/env python3
"""Exp B v6: frozen-Dory selective spherical compression Pareto sweep.

The Dory backbone is 100% frozen (zero LoRA, 0% benchmaxx).  Only two small
heads are trained:

``PairCombiner`` (``w_head``)
    Per adjacent CoT pair, predicts the spherical merge weight ``w`` (the left
    token's share).  Its final layer is zero-initialized so ``w == 0.5`` exactly.

``GateHead``
    Per adjacent CoT pair, predicts the collapse probability ``p`` conditioned
    on the target removed fraction ``f``.  It sees a residual depthwise
    ``Conv1d`` context over the token axis (zero-initialized, so the context is
    an exact identity at init).

Training is fully differentiable and never censors one side unilaterally:
the left slot becomes ``(1 - p) * left + p * merged`` (spherical direction and
interpolated norm) while the right slot receives an additive attention bias
``log(max(1 - p, 1e-4))``.  At ``p -> 0`` this is exactly the 1:1 sequence; at
``p -> 1`` the right slot is effectively removed from every future softmax,
including the code readout.

Evaluation performs a TRUE PHYSICAL collapse of exactly ``k`` pairs per
``(prompt, f)`` for four arms::

    uniform_preserved     k evenly spaced pairs, w = 0.5, RoPE preserved
    uniform_renumbered    same pairs, RoPE renumbered to arange(seq_len)
    salience_zero_train   k most redundant pairs (highest adjacent cosine)
    learned_gate_frozen   top-k by the trained gate, learned w

Modes
-----
``--mode dry-run``  synthetic CPU pipeline (stdlib + NumPy, never imports torch)
``--mode run``      lazy ``import torch``; Dory via ``lib.dory.load_dory``

Examples (from the repo root)
-----------------------------
    python scripts/train_eval_spherical_pareto_v6.py --mode dry-run
    python scripts/train_eval_spherical_pareto_v6.py --mode run \
        --output-dir results/eval_out/wave9_v6 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DEFAULT_DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_FRACTIONS = "0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50"

ARM_UNIFORM_PRESERVED = "uniform_preserved"
ARM_UNIFORM_RENUMBERED = "uniform_renumbered"
ARM_SALIENCE = "salience_zero_train"
ARM_LEARNED = "learned_gate_frozen"
ARMS: tuple[str, ...] = (
    ARM_UNIFORM_PRESERVED,
    ARM_UNIFORM_RENUMBERED,
    ARM_SALIENCE,
    ARM_LEARNED,
)

COND_FULL = "C0_full"
COND_DROP = "C8_drop_cot"

OUTPUT_JSON = "pareto_v6.json"
OUTPUT_MD = "pareto_v6.md"
EVAL_RECORDS = "eval_records.jsonl"
TRAIN_LOG = "train_log.jsonl"
VAL_EPOCH_LOG = "val_epoch_log.jsonl"
CHECKPOINT_DIR = "checkpoints"

EPS = 1e-12
KNEE_THRESHOLDS: tuple[float, ...] = (99.0, 97.0, 95.0, 90.0)
MAX_SEQ_TOKENS = 16384
SOFT_MASK_FLOOR = 1e-4
MIN_RIGHT_BIAS = math.log(SOFT_MASK_FLOOR)  # -9.2103...
GO_FRACTION = 0.25
GO_RECOVERY_PCT = 90.0
PARTIAL_RECOVERY_PCT = 50.0


# ---------------------------------------------------------------------------
# Fraction parsing and elementary NumPy geometry
# ---------------------------------------------------------------------------
def parse_fractions(spec: str | Sequence[float]) -> list[float]:
    """Parse ``"0.05,0.25"`` (or a float sequence) into sorted, unique fractions."""
    if isinstance(spec, str):
        raw = [float(part) for part in (p.strip() for p in spec.split(",")) if part]
    else:
        raw = [float(part) for part in spec]
    if not raw:
        raise ValueError("at least one fraction is required")
    if any(not math.isfinite(f) or f <= 0.0 or f > 1.0 for f in raw):
        raise ValueError("fractions must be finite and in (0, 1]")
    return sorted(set(raw))


def n_collapse_pairs(cot_len: int, fraction: float) -> int:
    """Number of adjacent pairs to merge: ``min(m, max(1, round(f * L)))``."""
    length = int(cot_len)
    if length <= 0:
        return 0
    m = length // 2
    if m == 0:
        return 0
    wanted = round(float(fraction) * float(length))
    return max(0, min(m, max(1, wanted)))


def _as_matrix(vecs: Iterable[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(
        list(vecs) if not isinstance(vecs, np.ndarray) else vecs, dtype=np.float64
    )
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"expected a non-empty (n, d) matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors must be finite")
    return arr


def unit(vec: Sequence[float] | np.ndarray, eps: float = EPS) -> np.ndarray:
    """L2-normalize one vector (raises on a zero / non-finite vector)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < eps:
        raise ValueError("cannot normalize a zero/non-finite vector")
    return v / norm


def unit_rows(vecs: Iterable[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Row-normalize a (n, d) matrix to unit vectors."""
    arr = _as_matrix(vecs)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < EPS):
        raise ValueError("cannot normalize a zero row")
    return arr / norms


def pair_rho(left: Sequence[float], right: Sequence[float]) -> float:
    """Mean norm of a pair (the nGPT rescale factor)."""
    nl = float(np.linalg.norm(np.asarray(left, dtype=np.float64)))
    nr = float(np.linalg.norm(np.asarray(right, dtype=np.float64)))
    rho = 0.5 * (nl + nr)
    if not math.isfinite(rho) or rho <= EPS:
        raise ValueError("degenerate pair (rho <= 0)")
    return rho


def pair_features(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    """``3*d + 1`` features: ``[u_l, u_r, u_l * u_r, cos(u_l, u_r)]``."""
    ul = unit(left)
    ur = unit(right)
    return np.concatenate([ul, ur, ul * ur, np.array([float(ul @ ur)])])


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def merge_pair(left: Sequence[float], right: Sequence[float], w: float) -> np.ndarray:
    """Spherical merge ``unit(w*u_l + (1-w)*u_r) * rho_pair`` (norm == rho)."""
    w = float(min(max(float(w), 0.0), 1.0))
    ul = unit(left)
    ur = unit(right)
    direction = unit(w * ul + (1.0 - w) * ur)
    return direction * pair_rho(left, right)


# ---------------------------------------------------------------------------
# Pair selection (exactly ``k`` pairs, deterministic under ties)
# ---------------------------------------------------------------------------
def evenly_spaced_indices(m: int, k: int) -> list[int]:
    """``k`` evenly spaced, unique indices in ``[0, m - 1]`` (sorted)."""
    m = int(m)
    k = int(k)
    if m <= 0 or k <= 0:
        return []
    if k >= m:
        return list(range(m))
    raw = np.linspace(0.0, float(m - 1), k)
    chosen: list[int] = []
    seen: set[int] = set()
    for value in raw:
        idx = min(max(round(float(value)), 0), m - 1)
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    while len(chosen) < k:
        ideal = float(raw[min(len(chosen), k - 1)])
        candidates = [j for j in range(m) if j not in seen]
        best = min(candidates, key=lambda j: (abs(j - ideal), j))
        chosen.append(best)
        seen.add(best)
    return sorted(chosen)


def top_score_indices(scores: Sequence[float] | np.ndarray, k: int) -> list[int]:
    """Indices of the ``k`` highest scores (stable, ascending output order)."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must be finite")
    m = int(arr.size)
    k = int(k)
    if k < 0 or k > m:
        raise ValueError(f"k={k} outside [0, {m}]")
    if k == 0:
        return []
    order = np.argsort(-arr, kind="stable")
    return sorted(int(i) for i in order[:k])


def salience_indices(hidden: Sequence[Sequence[float]] | np.ndarray, k: int) -> list[int]:
    """Indices of the ``k`` most redundant adjacent pairs (highest cosine)."""
    arr = _as_matrix(hidden)
    m = arr.shape[0] // 2
    if m == 0 or int(k) <= 0:
        return []
    rowwise = unit_rows(arr[: 2 * m])
    cosine = np.sum(rowwise[0 : 2 * m : 2] * rowwise[1 : 2 * m : 2], axis=1)
    return top_score_indices(cosine, k)


def pair_mask(m: int, indices: Sequence[int]) -> np.ndarray:
    """Boolean mask of length ``m`` with ``indices`` set."""
    mask = np.zeros(int(m), dtype=bool)
    for idx in indices:
        idx = int(idx)
        if idx < 0 or idx >= int(m):
            raise ValueError(f"pair index {idx} outside [0, {m})")
        mask[idx] = True
    return mask


# ---------------------------------------------------------------------------
# Preserved RoPE positions and physical collapse
# ---------------------------------------------------------------------------
def preserved_position_ids(
    head_len: int, cot_len: int, tail_len: int, mask: Sequence[bool] | np.ndarray
) -> np.ndarray:
    """Positions of the physically collapsed sequence with RoPE preserved.

    Kept pair ``j`` emits ``(H + 2j, H + 2j + 1)``; merged pair ``j`` emits a
    single slot at ``H + 2j`` (the left slot, exactly where soft training put
    its merged representation).  An odd trailing CoT token stays at
    ``H + L - 1`` and the tail is always bit-identical to the original
    ``H + L .. H + L + T - 1``.
    """
    head_len = int(head_len)
    cot_len = int(cot_len)
    tail_len = int(tail_len)
    m = cot_len // 2
    flags = np.asarray(mask, dtype=bool).reshape(-1)
    if flags.size != m:
        raise ValueError(f"mask must have {m} entries, got {flags.size}")
    positions = list(range(head_len))
    for j in range(m):
        positions.append(head_len + 2 * j)
        if not flags[j]:
            positions.append(head_len + 2 * j + 1)
    if cot_len % 2:
        positions.append(head_len + cot_len - 1)
    positions.extend(range(head_len + cot_len, head_len + cot_len + tail_len))
    out = np.asarray(positions, dtype=np.int64)
    if out.size > 1 and np.any(np.diff(out) <= 0):
        raise ValueError("preserved positions must be strictly increasing")
    return out


def renumbered_position_ids(seq_len: int) -> np.ndarray:
    """Dense ``arange(seq_len)`` positions (quantifies the RoPE-preservation gain)."""
    return np.arange(int(seq_len), dtype=np.int64)


def physical_collapse(
    hidden: Sequence[Sequence[float]] | np.ndarray,
    mask: Sequence[bool] | np.ndarray,
    w: float | Sequence[float] = 0.5,
) -> np.ndarray:
    """True physical collapse: merged pairs emit one slot, kept pairs emit two."""
    arr = _as_matrix(hidden)
    n = arr.shape[0]
    m = n // 2
    flags = np.asarray(mask, dtype=bool).reshape(-1)
    if flags.size != m:
        raise ValueError(f"mask must have {m} entries, got {flags.size}")
    weights = np.asarray(w, dtype=np.float64)
    if weights.ndim == 0:
        weights = np.full(m, float(weights))
    weights = weights.reshape(-1)
    if weights.size != m:
        raise ValueError(f"w must have {m} entries, got {weights.size}")
    out: list[np.ndarray] = []
    for j in range(m):
        if flags[j]:
            out.append(merge_pair(arr[2 * j], arr[2 * j + 1], float(weights[j])))
        else:
            out.append(arr[2 * j].copy())
            out.append(arr[2 * j + 1].copy())
    if n % 2:
        out.append(arr[-1].copy())
    return np.stack(out, axis=0)


def effective_ratio(n_tokens: int, slots: int) -> float:
    """Realized compression ``n_tokens / slots`` (``inf`` for zero slots)."""
    if int(slots) <= 0:
        return float("inf")
    return float(n_tokens) / float(slots)


def target_pair_frac(fraction: float) -> float:
    """Pair-collapse target ``min(1, 2f)``: collapsing ``2f`` of pairs removes ``f``."""
    return min(1.0, 2.0 * float(fraction))


# ---------------------------------------------------------------------------
# Pure-NumPy mirror of the differentiable soft attention mask
# ---------------------------------------------------------------------------
def soft_left_and_bias(
    p: float,
    left: Sequence[float],
    right: Sequence[float],
    merged: Sequence[float],
) -> tuple[np.ndarray, float]:
    """Soft left slot and right-slot additive bias for one pair at probability ``p``."""
    del right  # only the left slot and the bias depend on p
    p = float(min(max(p, 0.0), 1.0))
    u_left = unit(left)
    u_merged = unit(merged)
    direction = unit((1.0 - p) * u_left + p * u_merged)
    rho = (1.0 - p) * float(np.linalg.norm(left)) + p * float(np.linalg.norm(merged))
    soft_left = direction * rho
    bias = math.log(max(1.0 - p, SOFT_MASK_FLOOR))
    return soft_left, bias


def softmax(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a 1-D score vector."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("empty scores")
    shifted = arr - float(np.max(arr))
    exp = np.exp(shifted)
    return exp / float(np.sum(exp))


def soft_right_prob(
    p: float,
    left: Sequence[float],
    right: Sequence[float],
    merged: Sequence[float],
    query: Sequence[float],
) -> tuple[float, np.ndarray, float]:
    """Right-slot attention mass under ``[soft_left, right + bias]`` keys."""
    soft_left, bias = soft_left_and_bias(p, left, right, merged)
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    probs = softmax(np.array([float(q @ soft_left), float(q @ right) + bias]))
    return float(probs[1]), soft_left, bias


def soft_pair_loss(
    p: float,
    left: Sequence[float],
    right: Sequence[float],
    merged: Sequence[float],
    query: Sequence[float],
) -> float:
    """``-log P(right slot)``: a scalar readout exercising both p pathways."""
    prob, _, _ = soft_right_prob(p, left, right, merged, query)
    return -math.log(max(prob, 1e-12))


# ---------------------------------------------------------------------------
# Metrics, Pareto knees, paired bootstrap CI and verdict
# ---------------------------------------------------------------------------
def gap_recovery_pct(delta_nll: float, gap_nll: float) -> float:
    """``100 * (1 - dNLL / gap)``; NaN when the drop-CoT gap is not positive."""
    gap = float(gap_nll)
    if not math.isfinite(gap) or gap <= 0.0:
        return float("nan")
    return 100.0 * (1.0 - float(delta_nll) / gap)


def bootstrap_clustered_ci(
    values_by_cluster: Mapping[Any, Sequence[float]],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI resampling whole clusters (prompts), not spans."""
    clusters = [
        np.asarray(v, dtype=np.float64) for v in values_by_cluster.values() if len(v)
    ]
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
    lo, hi = np.percentile(
        stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return float(lo), float(hi)


def fraction_key(fraction: float) -> str:
    """Stable JSON key for a fraction (``0.05`` -> ``"0.05"``)."""
    return f"{float(fraction):.2f}"


def record_key(record: Mapping[str, Any]) -> str:
    return (
        f"{record['arm']}:{float(record['fraction']):.6f}:{record['prompt_id']}"
    )


def _same_fraction(a: Any, b: Any) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def paired_ci(
    records: Sequence[Mapping[str, Any]],
    arm_a: str,
    arm_b: str,
    fraction: float,
    *,
    n_resamples: int = 500,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Paired, prompt-clustered CI of ``NLL(arm_a) - NLL(arm_b)`` at one fraction."""
    a: dict[str, float] = {}
    b: dict[str, float] = {}
    for rec in records:
        if not _same_fraction(rec["fraction"], fraction):
            continue
        pid = str(rec["prompt_id"])
        if rec["arm"] == arm_a:
            a[pid] = float(rec["nll"])
        elif rec["arm"] == arm_b:
            b[pid] = float(rec["nll"])
    diffs = {pid: [a[pid] - b[pid]] for pid in a if pid in b}
    if not diffs:
        return None
    return bootstrap_clustered_ci(diffs, n_resamples=n_resamples, seed=seed)


def arm_cell(
    records: Sequence[Mapping[str, Any]],
    arm: str,
    fraction: float,
    c0_by_prompt: Mapping[str, float],
    gap_nll: float,
) -> dict[str, Any]:
    """Aggregate one (arm, fraction) cell into the schema's five fields."""
    recs = [
        r
        for r in records
        if r["arm"] == arm
        and _same_fraction(r["fraction"], fraction)
        and str(r["prompt_id"]) in c0_by_prompt
    ]
    if not recs:
        return {
            "dNLL": float("nan"),
            "gap_recovery_pct": float("nan"),
            "eff_ratio": None,
            "mean_slots": float("nan"),
            "n": 0,
        }
    deltas = [
        float(r["nll"]) - float(c0_by_prompt[str(r["prompt_id"])]) for r in recs
    ]
    mean_delta = float(np.mean(deltas))
    return {
        "dNLL": mean_delta,
        "gap_recovery_pct": gap_recovery_pct(mean_delta, gap_nll),
        "eff_ratio": float(np.mean([float(r["eff_ratio"]) for r in recs])),
        "mean_slots": float(np.mean([float(r["slots"]) for r in recs])),
        "n": len(recs),
    }


def pareto_knee(
    recovery_by_fraction: Mapping[Any, float], threshold: float
) -> float | None:
    """Highest fraction whose gap recovery still reaches ``threshold``."""
    best: float | None = None
    for key in sorted(recovery_by_fraction, key=float):
        value = float(recovery_by_fraction[key])
        if math.isfinite(value) and value >= float(threshold):
            best = float(key)
    return best


def pareto_knee_summary(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, float | None]]:
    """Per-arm ``max_fraction_at_{99,97,95,90}pct`` table."""
    summary: dict[str, dict[str, float | None]] = {}
    for arm, cells in arms.items():
        recovery = {
            key: float(cell.get("gap_recovery_pct", float("nan")))
            for key, cell in cells.items()
        }
        summary[arm] = {
            f"max_fraction_at_{int(th)}pct": pareto_knee(recovery, th)
            for th in KNEE_THRESHOLDS
        }
    return summary


def build_verdict(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
    knees: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    """GO when the learned arm keeps >=90% recovery at f >= 0.25, else PARTIAL/NO-GO."""
    learned = arms.get(ARM_LEARNED, {})
    best90 = knees.get(ARM_LEARNED, {}).get("max_fraction_at_90pct")
    finite = [
        float(cell.get("gap_recovery_pct", float("nan")))
        for cell in learned.values()
        if math.isfinite(float(cell.get("gap_recovery_pct", float("nan"))))
    ]
    peak = max(finite) if finite else float("nan")
    if best90 is not None and float(best90) >= GO_FRACTION:
        status = "GO"
        reason = (
            f"learned gate keeps >={GO_RECOVERY_PCT:.0f}% recovery up to "
            f"f={float(best90):.2f} (peak {peak:.1f}%)."
        )
    elif math.isfinite(peak) and peak >= PARTIAL_RECOVERY_PCT:
        status = "PARTIAL"
        if best90 is None:
            reason = (
                f"learned gate peaks at {peak:.1f}% recovery but never reaches "
                f"{GO_RECOVERY_PCT:.0f}%."
            )
        else:
            reason = (
                f"learned gate peaks at {peak:.1f}% recovery but reaches "
                f"{GO_RECOVERY_PCT:.0f}% only at f={float(best90):.2f}."
            )
    else:
        status = "NO-GO"
        reason = (
            f"learned gate peaks at {peak:.1f}% recovery, below "
            f"{PARTIAL_RECOVERY_PCT:.0f}%."
        )
    return {"status": status, "best_fraction_ge90": best90, "reason": reason}


def build_result(
    *,
    mode: str,
    model: str,
    fractions: Sequence[float],
    n_train: int,
    n_val: int,
    records: Sequence[Mapping[str, Any]],
    c0_by_prompt: Mapping[str, float],
    c8_by_prompt: Mapping[str, float],
    train_summary: Mapping[str, Any],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Assemble the exact ``pareto_v6.json`` schema."""
    fraction_list = [float(f) for f in fractions]
    c0_mean = (
        float(np.mean(list(c0_by_prompt.values()))) if c0_by_prompt else float("nan")
    )
    c8_mean = (
        float(np.mean(list(c8_by_prompt.values()))) if c8_by_prompt else float("nan")
    )
    gap = c8_mean - c0_mean
    arms = {
        arm: {
            fraction_key(f): arm_cell(records, arm, f, c0_by_prompt, gap)
            for f in fraction_list
        }
        for arm in ARMS
    }
    comparisons = {
        "learned_minus_uniform": (ARM_LEARNED, ARM_UNIFORM_PRESERVED),
        "learned_minus_salience": (ARM_LEARNED, ARM_SALIENCE),
        "salience_minus_uniform": (ARM_SALIENCE, ARM_UNIFORM_PRESERVED),
        "preserved_minus_renumbered": (
            ARM_UNIFORM_PRESERVED,
            ARM_UNIFORM_RENUMBERED,
        ),
    }
    paired = {
        name: {
            fraction_key(f): paired_ci(
                records, arm_a, arm_b, f, n_resamples=n_bootstrap, seed=seed
            )
            for f in fraction_list
        }
        for name, (arm_a, arm_b) in comparisons.items()
    }
    knees = pareto_knee_summary(arms)
    return {
        "mode": mode,
        "model": model,
        "fractions": fraction_list,
        "knee_thresholds": list(KNEE_THRESHOLDS),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "c0_full_nll": c0_mean,
        "c8_drop_cot_nll": c8_mean,
        "arms": arms,
        "paired_ci95": paired,
        "pareto_knee": knees,
        "train_summary": dict(train_summary),
        "verdict": build_verdict(arms, knees),
    }


# ---------------------------------------------------------------------------
# Incremental JSONL persistence and --resume
# ---------------------------------------------------------------------------
class JsonlWriter:
    """Append-only JSONL writer that flushes (and optionally fsyncs) every record."""

    def __init__(self, path: str | Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fsync = bool(fsync)
        self._handle = self.path.open("a", encoding="utf-8")

    def append(self, record: Mapping[str, Any]) -> None:
        self._handle.write(json.dumps(_json_safe(record), ensure_ascii=False) + "\n")
        self._handle.flush()
        if self._fsync:
            os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """All well-formed records in a JSONL file (empty when the file is missing)."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    out: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_done_keys(path: str | Path) -> set[str]:
    """Resume set of ``(arm, fraction, prompt_id)`` keys already on disk."""
    return {record_key(rec) for rec in read_jsonl(path)}


def append_if_new(writer: JsonlWriter, done: set[str], record: Mapping[str, Any]) -> bool:
    """Append ``record`` unless its key is already recorded; returns whether it wrote."""
    key = record_key(record)
    if key in done:
        return False
    writer.append(record)
    done.add(key)
    return True


# ---------------------------------------------------------------------------
# Data preparation (shared by dry-run tests and the real run)
# ---------------------------------------------------------------------------
def _token_ids(tokenizer: Any, text: str) -> list[int]:
    enc = tokenizer(text, add_special_tokens=False)
    return [int(x) for x in enc["input_ids"]]


def prepare_prompts(
    rows: Iterable[tuple[str, Mapping[str, Any]]],
    tokenizer: Any,
    *,
    limit: int | None = None,
    code_nll_tokens: int,
    min_cot_tokens: int,
    max_cot_tokens: int,
    max_seq_tokens: int = MAX_SEQ_TOKENS,
) -> list[dict[str, Any]]:
    """Keep rows whose CoT fits ``[min, max]`` tokens: filter, NEVER truncate a CoT.

    ``limit=None`` collects the whole eligible pool, which is required before
    shuffling: truncating first would make the ``val`` split depend on
    ``--train-prompts``.
    """
    if min_cot_tokens < 1 or max_cot_tokens < min_cot_tokens:
        raise ValueError("need 1 <= min_cot_tokens <= max_cot_tokens")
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
        if not code_ids:
            continue
        if len(head_ids) + len(cot_ids) + len(close_ids) + len(code_ids) > max_seq_tokens:
            continue
        prompts.append(
            {
                "prompt_id": prompt_id,
                "head_ids": head_ids,
                "cot_ids": cot_ids,
                "close_ids": close_ids,
                "code_ids": code_ids[: int(code_nll_tokens)],
            }
        )
        if limit is not None and len(prompts) >= int(limit):
            break
    return prompts


def split_prompts(
    prompts: Sequence[Any], n_train: int, n_val: int, seed: int = 42
) -> tuple[list[Any], list[Any]]:
    """Seeded, strictly disjoint train/val split (val first, then train)."""
    n_train = int(n_train)
    n_val = int(n_val)
    if n_train < 0 or n_val < 0:
        raise ValueError("split sizes must be non-negative")
    if n_train + n_val > len(prompts):
        raise ValueError(
            f"need {n_train + n_val} prompts for the split, only {len(prompts)} available"
        )
    order = np.random.default_rng(int(seed)).permutation(len(prompts))
    val_idx = order[:n_val]
    train_idx = order[n_val : n_val + n_train]
    return [prompts[int(i)] for i in train_idx], [prompts[int(i)] for i in val_idx]


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (CPU, no torch)
# ---------------------------------------------------------------------------
def _synthetic_prompt(
    rng: np.random.Generator, dim: int, prompt_id: str
) -> dict[str, Any]:
    signal = unit(rng.normal(size=dim))
    length = int(rng.integers(40, 97))
    hidden = np.stack(
        [unit(0.2 * signal + rng.normal(size=dim)) for _ in range(length)], axis=0
    )
    hidden[-1] = unit(signal + 0.05 * rng.normal(size=dim))
    return {"prompt_id": prompt_id, "signal": signal, "hidden": hidden}


def _dry_arm_quality() -> dict[str, tuple[float, float]]:
    """Synthetic ``(recovered fraction at f=0, decay per f)`` per arm."""
    return {
        ARM_UNIFORM_PRESERVED: (0.95, 0.60),
        ARM_UNIFORM_RENUMBERED: (0.85, 0.60),
        ARM_SALIENCE: (0.94, 0.50),
        ARM_LEARNED: (1.00, 0.35),
    }


def run_dry_run(
    *,
    n_prompts: int = 12,
    n_val: int = 4,
    dim: int = 16,
    fractions: Sequence[float] | None = None,
    seed: int = 0,
    n_bootstrap: int = 500,
    val_every_epoch: bool = False,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising selection, collapse and CIs."""
    fraction_list = parse_fractions(
        fractions if fractions is not None else DEFAULT_FRACTIONS
    )
    if n_prompts < 2 or not 0 < n_val < n_prompts:
        raise ValueError("need n_prompts >= 2 and 0 < n_val < n_prompts")
    rng = np.random.default_rng(seed)
    prompts = [
        _synthetic_prompt(rng, dim, f"syn-{i:03d}") for i in range(int(n_prompts))
    ]
    train_prompts, val_prompts = split_prompts(prompts, n_prompts - n_val, n_val, seed)
    arm_quality = _dry_arm_quality()

    records: list[dict[str, Any]] = []
    c0_by_prompt: dict[str, float] = {}
    c8_by_prompt: dict[str, float] = {}
    for prompt in val_prompts:
        pid = str(prompt["prompt_id"])
        signal = prompt["signal"]
        hidden = prompt["hidden"]
        length = int(hidden.shape[0])
        m = length // 2
        c0 = float(0.4 + 0.05 * rng.random())
        c0_by_prompt[pid] = c0
        gap = float(1.2 + 0.4 * rng.random())
        c8_by_prompt[pid] = c0 + gap
        p_scores = np.asarray(sigmoid(3.0 * (unit_rows(hidden) @ signal)))
        for fraction in fraction_list:
            k = n_collapse_pairs(length, fraction)
            selections = {
                ARM_UNIFORM_PRESERVED: evenly_spaced_indices(m, k),
                ARM_UNIFORM_RENUMBERED: evenly_spaced_indices(m, k),
                ARM_SALIENCE: salience_indices(hidden, k),
                ARM_LEARNED: top_score_indices(p_scores[:m], k),
            }
            for arm, indices in selections.items():
                compressed = physical_collapse(hidden, pair_mask(m, indices), 0.5)
                cosine = float(
                    np.max(unit_rows(compressed) @ signal)
                )
                intercept, decay = arm_quality[arm]
                quality = max(0.0, intercept - decay * fraction)
                nll = c0 + gap * (1.0 - quality) + 0.02 * rng.random()
                slots = int(compressed.shape[0])
                records.append(
                    {
                        "arm": arm,
                        "fraction": float(fraction),
                        "prompt_id": pid,
                        "nll": float(nll),
                        "cosine": cosine,
                        "cot_tokens": length,
                        "slots": slots,
                        "k": int(k),
                        "eff_ratio": effective_ratio(length, slots),
                    }
                )

    train_summary: dict[str, Any] = {
        ARM_LEARNED: {
            "steps": 8 * len(fraction_list),
            "final_loss": 0.66,
            "final_ce": 0.63,
            "final_budget_loss": 0.003,
            "zero_lora": True,
            "trainable": "gate_head+pair_combiner",
        }
    }
    if val_every_epoch:
        c0_mean = float(np.mean(list(c0_by_prompt.values())))
        c8_mean = float(np.mean(list(c8_by_prompt.values())))
        gap = c8_mean - c0_mean
        val_fractions = [f for f in (0.10, 0.25) if f in fraction_list]
        if not val_fractions:
            val_fractions = fraction_list[:1]
        epochs: list[dict[str, Any]] = []
        for epoch in range(2):
            for fraction in val_fractions:
                delta = gap * (0.20 + 0.05 * epoch + 0.05 * fraction)
                epochs.append(
                    {
                        "arm": ARM_LEARNED,
                        "epoch": epoch,
                        "fraction": float(fraction),
                        "val_nll": c0_mean + delta,
                        "gap_recovery_pct": gap_recovery_pct(delta, gap),
                    }
                )
        train_summary[ARM_LEARNED]["val_epochs"] = epochs
    return build_result(
        mode="dry-run",
        model="synthetic",
        fractions=fraction_list,
        n_train=len(train_prompts),
        n_val=len(val_prompts),
        records=records,
        c0_by_prompt=c0_by_prompt,
        c8_by_prompt=c8_by_prompt,
        train_summary=train_summary,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Torch components (defined lazily so importing this module never needs torch)
# ---------------------------------------------------------------------------
def _torch_components() -> SimpleNamespace:
    """Build torch modules and differentiable helpers on demand."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class PairCombiner(nn.Module):
        """``3*d + 1 -> hidden -> 1`` SiLU MLP producing ``w in (0, 1)``."""

        def __init__(self, in_dim: int, hidden: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1)
            )
            self.reset()

        def reset(self) -> None:
            """Zero the output layer so ``w == 0.5`` exactly at init."""
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.net(features)).squeeze(-1)

    class GateHead(nn.Module):
        """Per-pair collapse probability conditioned on the target fraction ``f``.

        Includes a lightweight residual depthwise ``Conv1d`` along the token
        axis so each pair decision sees its local neighbourhood.  The conv is
        zero-initialized, so ``encode_context(x) == x`` exactly at init.
        """

        def __init__(
            self,
            in_dim: int,
            token_dim: int,
            hidden: int = 128,
            context_kernel: int = 5,
        ) -> None:
            super().__init__()
            if context_kernel % 2 != 1:
                raise ValueError("context_kernel must be odd")
            if 3 * token_dim + 1 != in_dim:
                raise ValueError("in_dim must be 3 * token_dim + 1")
            self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU())
            self.fraction_proj = nn.Linear(1, hidden)
            self.out = nn.Linear(hidden, 1)
            self.token_dim = int(token_dim)
            self.context_kernel = int(context_kernel)
            self.context_conv = nn.Conv1d(
                token_dim,
                token_dim,
                kernel_size=self.context_kernel,
                padding=self.context_kernel // 2,
                groups=token_dim,
            )
            self.reset_context()

        def reset_context(self) -> None:
            """Restore exact identity context at init (zero residual branch)."""
            nn.init.zeros_(self.context_conv.weight)
            nn.init.zeros_(self.context_conv.bias)

        def encode_context(self, x: torch.Tensor) -> torch.Tensor:
            """Residual local context over token rows: ``(n, d) -> (n, d)``."""
            if x.shape[0] == 0:
                return x.to(
                    dtype=self.context_conv.weight.dtype,
                    device=self.context_conv.weight.device,
                )
            residual = self.context_conv(x.T.unsqueeze(0)).squeeze(0).T
            return x + residual

        def forward(self, features: torch.Tensor, fraction: float) -> torch.Tensor:
            fraction_t = torch.full(
                (features.shape[0], 1),
                float(fraction),
                dtype=features.dtype,
                device=features.device,
            )
            z = self.trunk(features) + self.fraction_proj(fraction_t)
            return torch.sigmoid(self.out(z)).squeeze(-1)

    def pair_features_torch(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ul = F.normalize(left.float(), dim=-1)
        ur = F.normalize(right.float(), dim=-1)
        cosine = (ul * ur).sum(dim=-1, keepdim=True)
        return torch.cat([ul, ur, ul * ur, cosine], dim=-1)

    def merge_pairs(
        left: torch.Tensor, right: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        ul = F.normalize(left.float(), dim=-1)
        ur = F.normalize(right.float(), dim=-1)
        weight = w.float().reshape(-1)
        direction = F.normalize(
            weight[:, None] * ul + (1.0 - weight)[:, None] * ur, dim=-1
        )
        rho = 0.5 * (left.float().norm(dim=-1) + right.float().norm(dim=-1))
        return (direction * rho[:, None]).to(left.dtype)

    def physical_merge(
        cot: torch.Tensor, mask: Any, w: Any
    ) -> torch.Tensor:
        """Physical collapse of the masked pairs (merged emits one slot)."""
        n = int(cot.shape[0])
        m = n // 2
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=cot.device).reshape(-1)
        if int(mask_t.numel()) != m:
            raise ValueError(f"mask must have {m} entries")
        if m == 0:
            return cot.clone()
        left = cot[0 : 2 * m : 2]
        right = cot[1 : 2 * m : 2]
        if isinstance(w, torch.Tensor):
            weight = w.to(device=cot.device, dtype=torch.float32).reshape(-1)
            if int(weight.numel()) == 1:
                weight = weight.expand(m)
        else:
            weight = torch.full(
                (m,), float(w), dtype=torch.float32, device=cot.device
            )
        if int(weight.numel()) != m:
            raise ValueError(f"w must have {m} entries")
        merged = merge_pairs(left, right, weight)
        keep = ~mask_t
        values = torch.stack([left, right, merged], dim=1)
        select = torch.stack([keep, keep, mask_t], dim=1)
        out = values[select]
        if n % 2:
            out = torch.cat([out, cot[-1:]], dim=0)
        return out

    def soft_merge(
        cot: torch.Tensor,
        w_head: Any,
        gate_head: Any,
        fraction: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable soft collapse: returns ``(soft_cot, cot_bias, p)``.

        ``soft_cot`` keeps the original length ``L`` and ``cot_bias`` is a
        length-``L`` additive attention bias (0 on left slots, ``log(1-p)`` on
        right slots) that the caller pads with head/tail zeros.
        """
        n = int(cot.shape[0])
        m = n // 2
        if m == 0:
            zeros = torch.zeros(n, dtype=cot.dtype, device=cot.device)
            empty = torch.zeros(0, dtype=cot.dtype, device=cot.device)
            return cot, zeros, empty
        left = cot[0 : 2 * m : 2]
        right = cot[1 : 2 * m : 2]
        w = w_head(pair_features_torch(left, right))
        context = gate_head.encode_context(cot)
        gate_features = pair_features_torch(
            context[0 : 2 * m : 2], context[1 : 2 * m : 2]
        )
        p = gate_head(gate_features, fraction)
        merged = merge_pairs(left, right, w)
        u_left = F.normalize(left.float(), dim=-1)
        u_merged = F.normalize(merged.float(), dim=-1)
        soft_dir = F.normalize(
            (1.0 - p)[:, None] * u_left + p[:, None] * u_merged, dim=-1
        )
        soft_rho = (1.0 - p) * left.float().norm(dim=-1) + p * merged.float().norm(
            dim=-1
        )
        soft_left = (soft_dir * soft_rho[:, None]).to(left.dtype)
        soft_cot = torch.stack([soft_left, right], dim=1).reshape(
            -1, left.shape[-1]
        )
        if n % 2:
            soft_cot = torch.cat([soft_cot, cot[-1:]], dim=0)
        bias = torch.zeros(n, dtype=cot.dtype, device=cot.device)
        bias[1 : 2 * m : 2] = torch.log(
            (1.0 - p).clamp(min=SOFT_MASK_FLOOR)
        ).to(cot.dtype)
        return soft_cot, bias, p

    def run_from_hidden(
        model: Any,
        hidden: torch.Tensor,
        n_loops: int,
        pos: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Recurrent + output blocks from precomputed post-input-block states."""
        from lib.dory import justnorm

        backbone = model.backbone
        n_in = int(backbone.config.n_input_layers)
        n_rec = int(backbone.config.n_recurrent_layers)
        param = next(model.parameters())
        h = hidden.to(device=param.device, dtype=param.dtype).unsqueeze(0)
        pos = pos.to(device=param.device)
        mask = None if attn_mask is None else attn_mask.to(device=param.device)
        input_h = h
        state = input_h
        use_ckpt = torch.is_grad_enabled()

        def run_layer(
            layer: Any, cur: torch.Tensor, loop_idx: int, is_last: bool
        ) -> torch.Tensor:
            if not use_ckpt:
                return layer(cur, pos, None, loop_idx, is_last, 0, mask)
            if mask is None:
                return torch.utils.checkpoint.checkpoint(
                    lambda _h, _l=layer, _li=loop_idx, _il=is_last: _l(
                        _h, pos, None, _li, _il, 0, None
                    ),
                    cur,
                    use_reentrant=False,
                )
            return torch.utils.checkpoint.checkpoint(
                lambda _h, _am, _l=layer, _li=loop_idx, _il=is_last: _l(
                    _h, pos, None, _li, _il, 0, _am
                ),
                cur,
                mask,
                use_reentrant=False,
            )

        for loop_idx in range(int(n_loops)):
            h = justnorm(state.float() + input_h.float()).to(state.dtype)
            is_last = loop_idx == int(n_loops) - 1
            for layer in backbone.layers[n_in : n_in + n_rec]:
                h = run_layer(layer, h, loop_idx, is_last)
            state = justnorm(h)
        h = state
        for layer in backbone.layers[n_in + n_rec :]:
            h = run_layer(layer, h, 0, True)
        return h[0]

    def code_nll(
        model: Any, hidden: torch.Tensor, code_ids: torch.Tensor
    ) -> torch.Tensor:
        """Selective ``lm_head``: only the ``len(code)`` readout positions."""
        logits = model.lm_head(hidden[-int(code_ids.shape[0]) :])
        return F.cross_entropy(logits.float(), code_ids.to(logits.device))

    return SimpleNamespace(
        torch=torch,
        F=F,
        PairCombiner=PairCombiner,
        GateHead=GateHead,
        pair_features=pair_features_torch,
        merge_pairs=merge_pairs,
        physical_merge=physical_merge,
        soft_merge=soft_merge,
        run_from_hidden=run_from_hidden,
        code_nll=code_nll,
    )


# ---------------------------------------------------------------------------
# Real run
# ---------------------------------------------------------------------------
def _read_rows(path: Path) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append((f"{path.stem}:{row.get('task_id', idx)}", row))
    return rows


def precompute_h_in(
    model: Any,
    prompts: Sequence[Mapping[str, Any]],
    *,
    torch: Any,
) -> dict[str, dict[str, Any]]:
    """Run the frozen input block ONCE per prompt; store CPU tensors for training.

    ``tail_h`` holds the post-input-block states of ``close_ids + code_ids[:-1]``,
    i.e. exactly the readout positions that predict the code answer, so the
    selective ``lm_head`` never sees the CoT prefix.
    """
    backbone = model.backbone
    n_in = int(backbone.config.n_input_layers)
    device = next(model.parameters()).device
    store: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for prompt in prompts:
            head_ids = list(prompt["head_ids"])
            cot_ids = list(prompt["cot_ids"])
            close_ids = list(prompt["close_ids"])
            code_ids = list(prompt["code_ids"])
            seq = head_ids + cot_ids + close_ids + code_ids
            ids = torch.as_tensor([seq], dtype=torch.long, device=device)
            pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
            h = backbone.embeddings(ids)
            for layer in backbone.layers[:n_in]:
                h = layer(h, pos, None, 0, True, 0, None)
            h = h[0].detach().float().cpu()
            head_len = len(head_ids)
            cot_len = len(cot_ids)
            tail_len = len(close_ids) + max(0, len(code_ids) - 1)
            cot_h = h[head_len : head_len + cot_len].clone()
            store[str(prompt["prompt_id"])] = {
                "head_h": h[:head_len].clone(),
                "cot_h": cot_h,
                "cot_norms": cot_h.norm(dim=-1),
                "tail_h": h[
                    head_len + cot_len : head_len + cot_len + tail_len
                ].clone(),
                "code_ids": torch.as_tensor(code_ids, dtype=torch.long),
            }
    return store


def _checkpoint_path(output_dir: Path, arm: str) -> Path:
    return output_dir / CHECKPOINT_DIR / f"{arm}_latest.pt"


def _load_checkpoint(output_dir: Path, arm: str) -> dict[str, Any] | None:
    import torch

    path = _checkpoint_path(output_dir, arm)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_checkpoint(
    output_dir: Path, arm: str, payload: Mapping[str, Any]
) -> Path:
    import torch

    path = _checkpoint_path(output_dir, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), path)
    return path


def _eval_arm(
    *,
    comps: SimpleNamespace,
    model: Any,
    stored: Mapping[str, Any],
    indices: Sequence[int],
    weights: Any,
    renumber: bool,
    n_loops: int,
) -> dict[str, Any]:
    """Evaluate one physically collapsed arm for one prompt."""
    torch = comps.torch
    device = next(model.parameters()).device
    cot = stored["cot_h"].to(device)
    length = int(cot.shape[0])
    head_len = int(stored["head_h"].shape[0])
    tail_len = int(stored["tail_h"].shape[0])
    m = length // 2
    mask = pair_mask(m, indices)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
    collapsed = comps.physical_merge(cot, mask_t, weights)
    slots = int(collapsed.shape[0])
    if renumber:
        pos = torch.arange(head_len + slots + tail_len, device=device).unsqueeze(0)
    else:
        pos = torch.as_tensor(
            preserved_position_ids(head_len, length, tail_len, mask),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
    hidden = torch.cat(
        [
            stored["head_h"].to(device),
            collapsed,
            stored["tail_h"].to(device),
        ],
        dim=0,
    )
    with torch.inference_mode():
        out = comps.run_from_hidden(model, hidden, int(n_loops), pos, None)
        nll = comps.code_nll(model, out, stored["code_ids"])
    return {
        "nll": float(nll.item()),
        "cot_tokens": length,
        "slots": slots,
        "k": int(mask.sum()),
        "eff_ratio": effective_ratio(length, slots),
    }


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Train the frozen-backbone gate and evaluate the four Pareto arms."""
    import torch  # lazy: dry-run and tests never need torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    comps = _torch_components()
    torch.manual_seed(int(ns.seed))
    fractions = parse_fractions(ns.fractions)
    output_dir = (
        Path(ns.output_dir)
        if ns.output_dir is not None
        else Path("results/eval_out/wave9_spherical_pareto_v6")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_dory(
        ns.model,
        n_loops=ns.n_loops,
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    # Zero LoRA: the backbone is 100% frozen.
    for param in model.parameters():
        param.requires_grad_(False)

    rows = _read_rows(Path(ns.data))
    if not rows:
        raise SystemExit(f"no data rows found in --data {ns.data}")
    prompts = prepare_prompts(
        rows,
        tokenizer,
        limit=None,  # whole eligible pool: val must not depend on --train-prompts
        code_nll_tokens=int(ns.code_nll_tokens),
        min_cot_tokens=int(ns.min_cot_tokens),
        max_cot_tokens=int(ns.max_cot_tokens),
    )
    if not prompts:
        raise SystemExit(
            f"no usable prompts (CoT must fit {ns.min_cot_tokens}-{ns.max_cot_tokens} "
            "tokens, with a code answer; rows are filtered, never truncated)"
        )
    train_prompts, val_prompts = split_prompts(
        prompts, int(ns.train_prompts), int(ns.val_prompts), int(ns.seed)
    )
    print(
        f"[split] train={len(train_prompts)} val={len(val_prompts)} "
        f"fractions={fractions}",
        flush=True,
    )
    stored = precompute_h_in(model, train_prompts + val_prompts, torch=torch)

    eval_path = output_dir / EVAL_RECORDS
    done = load_done_keys(eval_path) if ns.resume else set()
    eval_writer = JsonlWriter(eval_path)
    train_writer = JsonlWriter(output_dir / TRAIN_LOG)
    val_writer = (
        JsonlWriter(output_dir / VAL_EPOCH_LOG) if ns.val_every_epoch else None
    )
    val_epochs: list[dict[str, Any]] = (
        read_jsonl(output_dir / VAL_EPOCH_LOG)
        if (ns.resume and ns.val_every_epoch)
        else []
    )

    device = next(model.parameters()).device
    d_head = int(model.config.hidden_size)
    w_head = comps.PairCombiner(3 * d_head + 1).to(device)
    gate_head = comps.GateHead(3 * d_head + 1, token_dim=d_head).to(device)

    def record_eval(
        arm: str, fraction: float, prompt_id: str, payload: Mapping[str, Any]
    ) -> None:
        record = {
            "arm": arm,
            "fraction": float(fraction),
            "prompt_id": prompt_id,
            **payload,
        }
        append_if_new(eval_writer, done, record)

    c0_mem: dict[str, float] = {}
    c8_mem: dict[str, float] = {}

    def eval_shared() -> None:
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            stored_p = stored[pid]
            code_ids = stored_p["code_ids"]
            head_tail = torch.cat([stored_p["head_h"], stored_p["tail_h"]], dim=0)
            full_hidden = torch.cat(
                [stored_p["head_h"], stored_p["cot_h"], stored_p["tail_h"]], dim=0
            )
            with torch.inference_mode():
                full_pos = torch.arange(
                    full_hidden.shape[0], device=device
                ).unsqueeze(0)
                drop_pos = torch.arange(
                    head_tail.shape[0], device=device
                ).unsqueeze(0)
                full_nll = comps.code_nll(
                    model,
                    comps.run_from_hidden(
                        model, full_hidden, int(ns.n_loops), full_pos, None
                    ),
                    code_ids,
                )
                drop_nll = comps.code_nll(
                    model,
                    comps.run_from_hidden(
                        model, head_tail, int(ns.n_loops), drop_pos, None
                    ),
                    code_ids,
                )
            c0_mem[pid] = float(full_nll.item())
            c8_mem[pid] = float(drop_nll.item())
            record_eval(COND_FULL, 0.0, pid, {"nll": c0_mem[pid]})
            record_eval(COND_DROP, 0.0, pid, {"nll": c8_mem[pid]})

    def selections(
        stored_p: Mapping[str, Any], fraction: float
    ) -> dict[str, dict[str, Any]]:
        cot = stored_p["cot_h"].to(device)
        length = int(cot.shape[0])
        m = length // 2
        k = n_collapse_pairs(length, fraction)
        uniform = evenly_spaced_indices(m, k)
        learned: list[int] = []
        learned_w: Any = 0.5
        if m:
            with torch.no_grad():
                left = cot[0 : 2 * m : 2]
                right = cot[1 : 2 * m : 2]
                w_all = w_head(comps.pair_features(left, right))
                context = gate_head.encode_context(cot)
                gate_features = comps.pair_features(
                    context[0 : 2 * m : 2], context[1 : 2 * m : 2]
                )
                p_all = gate_head(gate_features, fraction)
            learned = top_score_indices(p_all.float().cpu().numpy(), k)
            learned_w = w_all.detach()
        return {
            ARM_UNIFORM_PRESERVED: {
                "indices": uniform,
                "weights": 0.5,
                "renumber": False,
            },
            ARM_UNIFORM_RENUMBERED: {
                "indices": uniform,
                "weights": 0.5,
                "renumber": True,
            },
            ARM_SALIENCE: {
                "indices": salience_indices(cot.float().cpu().numpy(), k),
                "weights": 0.5,
                "renumber": False,
            },
            ARM_LEARNED: {
                "indices": learned,
                "weights": learned_w,
                "renumber": False,
            },
        }

    def eval_fraction(fraction: float) -> None:
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            for arm, choice in selections(stored[pid], fraction).items():
                if record_key(
                    {"arm": arm, "fraction": fraction, "prompt_id": pid}
                ) in done:
                    continue
                payload = _eval_arm(
                    comps=comps,
                    model=model,
                    stored=stored[pid],
                    indices=choice["indices"],
                    weights=choice["weights"],
                    renumber=bool(choice["renumber"]),
                    n_loops=int(ns.n_loops),
                )
                record_eval(arm, fraction, pid, payload)
                print(
                    f"[eval] {arm} f={fraction:.2f} {pid} nll={payload['nll']:.4f} "
                    f"slots={payload['slots']} eff={payload['eff_ratio']:.2f}",
                    flush=True,
                )

    def validate_epoch(epoch: int) -> None:
        if val_writer is None:
            return
        c0_mean = float(np.mean(list(c0_mem.values()))) if c0_mem else float("nan")
        c8_mean = float(np.mean(list(c8_mem.values()))) if c8_mem else float("nan")
        gap = c8_mean - c0_mean
        val_fractions = [f for f in (0.10, 0.25) if f in fractions]
        if not val_fractions:
            val_fractions = fractions[:1]
        entries: list[dict[str, Any]] = []
        for fraction in val_fractions:
            nlls: list[float] = []
            slots: list[int] = []
            for prompt in val_prompts:
                pid = str(prompt["prompt_id"])
                choice = selections(stored[pid], fraction)[ARM_LEARNED]
                payload = _eval_arm(
                    comps=comps,
                    model=model,
                    stored=stored[pid],
                    indices=choice["indices"],
                    weights=choice["weights"],
                    renumber=False,
                    n_loops=int(ns.n_loops),
                )
                nlls.append(float(payload["nll"]))
                slots.append(int(payload["slots"]))
            val_nll = float(np.mean(nlls)) if nlls else float("nan")
            entry = {
                "arm": ARM_LEARNED,
                "epoch": int(epoch),
                "fraction": float(fraction),
                "val_nll": val_nll,
                "c0_nll": c0_mean,
                "c8_nll": c8_mean,
                "gap_recovery_pct": gap_recovery_pct(val_nll - c0_mean, gap),
                "mean_slots": float(np.mean(slots)) if slots else float("nan"),
            }
            val_writer.append(entry)
            entries.append(entry)
        val_epochs.extend(entries)
        print(
            f"[val] epoch {epoch + 1} "
            + " ".join(
                f"f={e['fraction']:.2f} nll={e['val_nll']:.4f} "
                f"rec={e['gap_recovery_pct']:.1f}%"
                for e in entries
            ),
            flush=True,
        )

    eval_shared()

    optimizer = torch.optim.AdamW(
        list(w_head.parameters()) + list(gate_head.parameters()),
        lr=float(ns.lr_gate),
    )
    start_epoch = 0
    global_step = 0
    resume_state = _load_checkpoint(output_dir, ARM_LEARNED) if ns.resume else None
    if resume_state is not None:
        w_head.load_state_dict(resume_state["w_head"])
        gate_head.load_state_dict(resume_state["gate_head"])
        optimizer.load_state_dict(resume_state["optimizer"])
        start_epoch = int(resume_state.get("epoch", 0)) + 1
        global_step = int(resume_state.get("step", 0))
        print(f"[resume] from epoch {start_epoch} step {global_step}", flush=True)

    accum = max(1, int(ns.grad_accum))
    params = list(w_head.parameters()) + list(gate_head.parameters())

    def _grad_norm(module: Any) -> float:
        squares = [
            float(param.grad.detach().float().pow(2).sum())
            for param in module.parameters()
            if param.grad is not None
        ]
        return math.sqrt(sum(squares)) if squares else 0.0

    for epoch in range(start_epoch, int(ns.epochs)):
        optimizer.zero_grad(set_to_none=True)
        # Rotate the fraction every step, so shuffle each epoch: otherwise a
        # prompt only ever sees fractions congruent to its index (gcd(106, 8) = 2).
        order = np.random.default_rng(int(ns.seed) + 1000 + epoch).permutation(
            len(train_prompts)
        )
        epoch_prompts = [train_prompts[int(i)] for i in order]
        for step, prompt in enumerate(epoch_prompts):
            fraction = fractions[(global_step + step) % len(fractions)]
            stored_p = stored[str(prompt["prompt_id"])]
            cot = stored_p["cot_h"].to(device)
            soft_cot, bias, p = comps.soft_merge(
                cot, w_head, gate_head, fraction
            )
            head_len = int(stored_p["head_h"].shape[0])
            tail_len = int(stored_p["tail_h"].shape[0])
            hidden = torch.cat(
                [
                    stored_p["head_h"].to(device),
                    soft_cot,
                    stored_p["tail_h"].to(device),
                ],
                dim=0,
            )
            total = head_len + int(soft_cot.shape[0]) + tail_len
            pos = torch.arange(total, device=device).unsqueeze(0)
            attn_mask = torch.zeros(
                (1, 1, 1, total), dtype=soft_cot.dtype, device=device
            )
            attn_mask[:, :, :, head_len : head_len + int(bias.shape[0])] = bias
            out = comps.run_from_hidden(
                model, hidden, int(ns.n_loops), pos, attn_mask
            )
            ce = comps.code_nll(model, out, stored_p["code_ids"])
            budget = float(ns.budget_weight) * (
                p.mean() - target_pair_frac(fraction)
            ) ** 2
            loss = (ce + budget) / accum
            loss.backward()
            if epoch == 0 and step == 0:
                print(
                    f"[smoke] step=0 ce={float(ce.item()):.4f} "
                    f"gate_grad_norm={_grad_norm(gate_head):.4e} "
                    f"w_grad_norm={_grad_norm(w_head):.4e}",
                    flush=True,
                )
            record = {
                "arm": ARM_LEARNED,
                "epoch": epoch,
                "step": global_step + step,
                "fraction": float(fraction),
                "ce": float(ce.item()),
                "budget_loss": float(budget.item()),
                "loss": float((ce + budget).item()),
                "p_mean": float(p.mean().detach().item()),
                "target_pair_frac": target_pair_frac(fraction),
            }
            train_writer.append(record)
            if (step + 1) % accum == 0 or step + 1 == len(train_prompts):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        global_step += len(train_prompts)
        _save_checkpoint(
            output_dir,
            ARM_LEARNED,
            {
                "epoch": epoch,
                "step": global_step,
                "w_head": w_head.state_dict(),
                "gate_head": gate_head.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
        )
        print(f"[train] epoch {epoch + 1}/{ns.epochs} done", flush=True)
        validate_epoch(epoch)

    for fraction in fractions:
        eval_fraction(fraction)

    eval_writer.close()
    train_writer.close()
    if val_writer is not None:
        val_writer.close()

    records = read_jsonl(eval_path)
    c0_by_prompt = {
        str(r["prompt_id"]): float(r["nll"])
        for r in records
        if r["arm"] == COND_FULL
    }
    c8_by_prompt = {
        str(r["prompt_id"]): float(r["nll"])
        for r in records
        if r["arm"] == COND_DROP
    }
    train_records = read_jsonl(output_dir / TRAIN_LOG)
    train_summary: dict[str, Any] = {}
    if train_records:
        train_summary[ARM_LEARNED] = {
            "steps": len(train_records),
            "final_loss": float(train_records[-1]["loss"]),
            "best_loss": float(min(r["loss"] for r in train_records)),
            "final_ce": float(train_records[-1]["ce"]),
            "final_budget_loss": float(train_records[-1]["budget_loss"]),
            "zero_lora": True,
            "trainable": "gate_head+pair_combiner",
        }
        if ns.val_every_epoch:
            train_summary[ARM_LEARNED]["val_epochs"] = val_epochs
    return build_result(
        mode="run",
        model=ns.model,
        fractions=fractions,
        n_train=len(train_prompts),
        n_val=len(val_prompts),
        records=records,
        c0_by_prompt=c0_by_prompt,
        c8_by_prompt=c8_by_prompt,
        train_summary=train_summary,
        n_bootstrap=int(ns.bootstrap),
        seed=int(ns.seed),
    )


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
    lines = [
        "# Exp B v6 - frozen-Dory spherical compression Pareto",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- model: `{result.get('model')}`",
        f"- prompts: train {result.get('n_train')} | val {result.get('n_val')}",
        f"- removed fractions: {result.get('fractions')}",
        f"- C0 full NLL: {_fmt(result.get('c0_full_nll'))}",
        f"- C8 drop-CoT NLL: {_fmt(result.get('c8_drop_cot_nll'))}",
        "",
        "## Arms (dNLL vs C0 full, gap recovery vs C8)",
        "",
        "| arm | f | dNLL | gap recovery % | eff. ratio | slots | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, cells in result.get("arms", {}).items():
        for fraction, cell in cells.items():
            lines.append(
                f"| {arm} | {fraction} | {_fmt(cell.get('dNLL'), '+.4f')} | "
                f"{_fmt(cell.get('gap_recovery_pct'), '.1f')} | "
                f"{_fmt(cell.get('eff_ratio'), '.2f')} | "
                f"{_fmt(cell.get('mean_slots'), '.2f')} | {_fmt(cell.get('n'))} |"
            )
    lines += [
        "",
        "## Pareto knees (highest f still reaching a recovery threshold)",
        "",
        "| arm | 99% | 97% | 95% | 90% |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, knees in result.get("pareto_knee", {}).items():
        lines.append(
            f"| {arm} | {_fmt(knees.get('max_fraction_at_99pct'), '.2f')} | "
            f"{_fmt(knees.get('max_fraction_at_97pct'), '.2f')} | "
            f"{_fmt(knees.get('max_fraction_at_95pct'), '.2f')} | "
            f"{_fmt(knees.get('max_fraction_at_90pct'), '.2f')} |"
        )
    lines += [
        "",
        "## Paired 95% CI (bootstrap over prompts)",
        "",
        "| comparison | f | 95% CI |",
        "|---|---:|---|",
    ]
    for name, cells in result.get("paired_ci95", {}).items():
        for fraction, ci in cells.items():
            ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else "n/a"
            lines.append(f"| {name} | {fraction} | {ci_txt} |")
    lines += ["", "## Train summary", ""]
    for arm, summary in result.get("train_summary", {}).items():
        lines.append(f"- `{arm}`: {json.dumps(summary, ensure_ascii=False)}")
    verdict = result.get("verdict", {})
    lines += [
        "",
        "## Verdict",
        "",
        f"- status: **{verdict.get('status')}**",
        (
            f"- best fraction with >=90% recovery: "
            f"{_fmt(verdict.get('best_fraction_ge90'), '.2f')}"
        ),
        f"- reason: {verdict.get('reason')}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON sanitising and CLI
# ---------------------------------------------------------------------------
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


def _write_val_epoch_log(output_dir: Path, result: Mapping[str, Any]) -> Path | None:
    """Persist the per-epoch validation records embedded in ``train_summary``."""
    records = [
        rec
        for summary in result.get("train_summary", {}).values()
        for rec in summary.get("val_epochs", [])
    ]
    if not records:
        return None
    path = Path(output_dir) / VAL_EPOCH_LOG
    if path.exists():
        path.unlink()
    with JsonlWriter(path) as writer:
        for rec in records:
            writer.append(rec)
    return path


def _emit(result: Mapping[str, Any], output_dir: Path | None) -> None:
    safe = _json_safe(result)
    text = json.dumps(safe, indent=2, ensure_ascii=False)
    markdown = render_markdown(safe)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / OUTPUT_JSON).write_text(text + "\n", encoding="utf-8")
        (output_dir / OUTPUT_MD).write_text(markdown + "\n", encoding="utf-8")
        print(f"wrote {output_dir / OUTPUT_JSON} and {output_dir / OUTPUT_MD}")
    else:
        print(text)
    print(f"\nVERDICT: {safe['verdict']['status']} - {safe['verdict']['reason']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Exp B v6: frozen-Dory selective spherical compression Pareto sweep."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--fractions", default=DEFAULT_FRACTIONS)
    parser.add_argument("--min-cot-tokens", type=int, default=64)
    parser.add_argument("--max-cot-tokens", type=int, default=4096)
    parser.add_argument("--train-prompts", type=int, default=106)
    parser.add_argument("--val-prompts", type=int, default=40)
    parser.add_argument("--code-nll-tokens", type=int, default=256)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr-gate", type=float, default=1e-3)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--budget-weight", type=float, default=0.5)
    parser.add_argument("--val-every-epoch", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/eval_out/wave9_spherical_pareto_v6"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DORY_REPO)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    fractions = parse_fractions(ns.fractions)
    if ns.mode == "dry-run":
        result = run_dry_run(
            fractions=fractions,
            seed=int(ns.seed),
            n_bootstrap=int(ns.bootstrap),
            val_every_epoch=bool(ns.val_every_epoch),
        )
        _emit(result, ns.output_dir)
        if ns.val_every_epoch and ns.output_dir is not None:
            _write_val_epoch_log(Path(ns.output_dir), result)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    # In run mode `val_writer` already persisted every epoch incrementally and
    # rewrites here would wipe prior epochs on --resume.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
