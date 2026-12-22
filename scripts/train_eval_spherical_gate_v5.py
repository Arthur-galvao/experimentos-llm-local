#!/usr/bin/env python3
"""Exp B v5: learned hierarchical spherical merging vs uniform vs zero-train.

Three arms are compared at the exact compression ratios ``2, 4, 8, 16, 32``:

``zero_train_uniform``
    Untrained bottom-up spherical averaging: every adjacent pair is merged with
    ``w = 0.5`` and the result is rescaled to the pair's median norm ``rho``.

``uniform_trained`` (fair control)
    The same uniform pairwise schedule, but the merge weight comes from a
    trainable ``w_head`` and a lightweight LoRA on Dory's recurrent/output
    projections.  Trained on the code-token NLL.

``learned_gate_trained`` (Arthur's idea)
    ``w_head`` plus a ``gate_head`` that predicts, per adjacent pair, whether to
    collapse it (2:1) or keep both tokens (1:1).  Nothing is ever hard-dropped:
    a kept pair contributes BOTH hidden states.  At evaluation time a per-round
    quantile threshold matches the target budget ``ceil(L / R)`` so the Pareto
    comparison against ``uniform_trained`` is apples-to-apples.

Modes
-----
``--mode dry-run``  full synthetic pipeline on CPU (stdlib + NumPy, no torch)
``--mode run``      lazy ``import torch``; Dory via ``lib.dory.load_dory``

Examples (from the repo root)
----------------------------
    python scripts/train_eval_spherical_gate_v5.py --mode dry-run
    python scripts/train_eval_spherical_gate_v5.py --mode run \
        --output-dir results/eval_out/wave7_v5 --resume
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
DEFAULT_RATIOS = "2,4,8,16,32"

ARM_ZERO = "zero_train_uniform"
ARM_UNIFORM = "uniform_trained"
ARM_GATE = "learned_gate_trained"
ARMS: tuple[str, ...] = (ARM_ZERO, ARM_UNIFORM, ARM_GATE)

COND_FULL = "C0_full"
COND_DROP = "C8_drop_cot"

OUTPUT_JSON = "spherical_gate_v5.json"
OUTPUT_MD = "spherical_gate_v5.md"
EVAL_RECORDS = "eval_records.jsonl"
TRAIN_LOG = "train_log.jsonl"
VAL_EPOCH_LOG = "val_epoch_log.jsonl"
CHECKPOINT_DIR = "checkpoints"

MAX_ROUNDS = 5
EPS = 1e-12
GO_RECOVERY_PCT = 90.0
PARTIAL_RECOVERY_PCT = 50.0
MAX_SEQ_TOKENS = 16384


# ---------------------------------------------------------------------------
# Ratio parsing and elementary NumPy geometry
# ---------------------------------------------------------------------------
def parse_ratios(spec: str | Sequence[int]) -> list[int]:
    """Parse ``"2,4,8"`` (or an int sequence) into sorted, unique, positive ints."""
    if isinstance(spec, str):
        raw = [int(p) for p in (part.strip() for part in spec.split(",")) if p]
    else:
        raw = [int(p) for p in spec]
    if not raw:
        raise ValueError("at least one ratio is required")
    if any(r <= 0 for r in raw):
        raise ValueError("ratios must be positive integers")
    return sorted(set(raw))


def n_rounds(ratio: int) -> int:
    """Number of halving rounds needed to reach ``ratio``: ``ceil(log2(ratio))``."""
    ratio = int(ratio)
    if ratio <= 1:
        return 0
    return int((ratio - 1).bit_length())


def _as_matrix(vecs: Iterable[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(list(vecs) if not isinstance(vecs, np.ndarray) else vecs, dtype=np.float64)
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
    """Median norm of a pair (the nGPT rescale factor); equals their mean."""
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


def merge_pair(
    left: Sequence[float], right: Sequence[float], w: float
) -> np.ndarray:
    """Spherical merge ``unit(w*u_l + (1-w)*u_r) * rho_pair`` (norm == rho)."""
    w = float(min(max(float(w), 0.0), 1.0))
    ul = unit(left)
    ur = unit(right)
    direction = unit(w * ul + (1.0 - w) * ur)
    return direction * pair_rho(left, right)


# ---------------------------------------------------------------------------
# Uniform bottom-up merging
# ---------------------------------------------------------------------------
def uniform_round(hidden: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Merge every adjacent pair with ``w = 0.5``; an odd tail token is kept."""
    arr = _as_matrix(hidden)
    n = arr.shape[0]
    out: list[np.ndarray] = [
        merge_pair(arr[i], arr[i + 1], 0.5) for i in range(0, n - 1, 2)
    ]
    if n % 2:
        out.append(arr[-1].copy())
    return np.stack(out, axis=0)


def uniform_merge(
    hidden: Sequence[Sequence[float]] | np.ndarray, ratio: int
) -> np.ndarray:
    """``n_rounds(ratio)`` halving rounds; length is ``ceil(L / ratio)`` up to remainders."""
    cur = _as_matrix(hidden)
    for _ in range(n_rounds(ratio)):
        if cur.shape[0] <= 1:
            break
        cur = uniform_round(cur)
    return cur


# ---------------------------------------------------------------------------
# Zero-hard-drop gated merging with budget-matched quantile selection
# ---------------------------------------------------------------------------
def budget_round_target(n: int, final_target: int, rounds_left: int) -> int:
    """Interpolated length target for one round, capped by the 2:1 merge limit.

    Never below ``final_target`` and never below ``ceil(n / 2)`` (a round can
    collapse at most half of the tokens).
    """
    n = int(n)
    final_target = max(1, int(final_target))
    rounds_left = max(1, int(rounds_left))
    if rounds_left == 1 or n <= final_target:
        return max(final_target, math.ceil(n / 2), 1)
    factor = (final_target / n) ** (1.0 / rounds_left)
    target = math.ceil(n * factor)
    target = max(target, math.ceil(n / 2))
    return max(final_target, min(target, n))


def _round_collapse_budget(
    cur_len: int, target: int, rounds: int, round_idx: int
) -> int:
    """Heterogeneous per-round collapse budget for free-rounds gate allocation.

    ``target`` is the final budget ``B = target_slots(orig_len, ratio)`` and
    ``round_idx`` is the 0-based index of the round being planned.  The number of
    pairs that may collapse is spread geometrically so the final round lands
    exactly on ``B`` instead of collapsing everything early (which would leave
    no rounds at a 1:1 allocation).
    """
    cur_len = int(cur_len)
    target = max(1, int(target))
    rounds = max(1, int(rounds))
    round_idx = max(0, int(round_idx))
    rem_rounds = max(1, rounds - round_idx)
    n_pairs = cur_len // 2
    if cur_len <= target or n_pairs == 0:
        return 0
    room = cur_len - target
    if rem_rounds == 1:
        return min(n_pairs, room)
    desired = math.ceil(
        cur_len * (1.0 - (target / cur_len) ** (1.0 / rem_rounds))
    )
    return max(1, min(n_pairs, room, desired))


def choose_tau(p: Sequence[float] | np.ndarray, n_collapse: int) -> tuple[float, np.ndarray]:
    """Pick exactly ``n_collapse`` pairs to collapse by descending ``p``.

    Returns ``(tau, mask)`` where ``tau`` is the boundary score (1.0 when nothing
    is collapsed, 0.0 when everything is).  ``mask`` is authoritative under ties.
    """
    scores = np.asarray(p, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        if int(n_collapse) != 0:
            raise ValueError("cannot collapse pairs from an empty score vector")
        return 1.0, np.zeros(0, dtype=bool)
    if not np.all(np.isfinite(scores)):
        raise ValueError("gate scores must be finite")
    m = int(scores.size)
    k = int(n_collapse)
    if k < 0 or k > m:
        raise ValueError(f"n_collapse={k} outside [0, {m}]")
    mask = np.zeros(m, dtype=bool)
    if k == 0:
        return 1.0, mask
    if k == m:
        mask[:] = True
        return 0.0, mask
    order = np.argsort(-scores, kind="stable")
    mask[order[:k]] = True
    return float(scores[order[k - 1]]), mask


def gate_round(
    hidden: Sequence[Sequence[float]] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    n_collapse: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """One zero-hard-drop round: collapse selected pairs, keep both tokens otherwise."""
    arr = _as_matrix(hidden)
    n = arr.shape[0]
    m = n // 2
    scores = np.asarray(p, dtype=np.float64).reshape(-1)
    if scores.size < m:
        raise ValueError(f"need {m} pair scores, got {scores.size}")
    tau, mask = choose_tau(scores[:m], n_collapse)
    out: list[np.ndarray] = []
    for i in range(m):
        left = arr[2 * i]
        right = arr[2 * i + 1]
        if mask[i]:
            out.append(merge_pair(left, right, 0.5))
        else:
            out.append(left.copy())
            out.append(right.copy())
    if n % 2:
        out.append(arr[-1].copy())
    return np.stack(out, axis=0), mask, tau


def learned_gate_merge(
    hidden: Sequence[Sequence[float]] | np.ndarray,
    score_fn: Callable[[np.ndarray], Sequence[float]],
    ratio: int,
    *,
    max_rounds: int = MAX_ROUNDS,
    gate_max_rounds: int = 0,
    gate_extra_rounds: int = 0,
) -> dict[str, Any]:
    """Multi-round gated compression with a per-round budget target.

    ``score_fn`` receives the current hidden matrix and returns one merge
    probability per adjacent pair.  With ``gate_max_rounds > 0`` the merge runs
    ``max(n_rounds(ratio), gate_max_rounds)`` rounds and spreads the collapse
    budget geometrically (free-rounds heterogeneous allocation); otherwise the
    original v5 schedule is kept, plus ``gate_extra_rounds`` extra rounds when
    requested (per-ratio round cap: ``n_rounds(ratio) + gate_extra_rounds``).
    Returns the compressed matrix plus the per-round ``taus``, ``masks``,
    ``slot_counts``, ``collapse_fracs`` and the effective ratio.
    """
    cur = _as_matrix(hidden)
    n0 = cur.shape[0]
    free_rounds = int(gate_max_rounds) > 0
    extra_rounds = int(gate_extra_rounds)
    if free_rounds:
        rounds = max(n_rounds(ratio), int(gate_max_rounds))
    elif extra_rounds > 0:
        rounds = n_rounds(ratio) + extra_rounds
    else:
        rounds = min(max(1, n_rounds(ratio)), int(max_rounds))
    target = max(1, math.ceil(n0 / int(ratio)))
    rounds_left = rounds
    round_idx = 0
    masks: list[np.ndarray] = []
    taus: list[float] = []
    slot_counts: list[int] = [n0]
    collapsed: list[int] = []
    collapse_fracs: list[float] = []
    while rounds_left > 0 and cur.shape[0] > target:
        n = cur.shape[0]
        m = n // 2
        if m == 0:
            break
        scores = np.asarray(score_fn(cur), dtype=np.float64).reshape(-1)[:m]
        if int(gate_max_rounds) > 0:
            n_collapse = max(
                0, min(m, _round_collapse_budget(n, target, rounds, round_idx))
            )
        else:
            tgt = budget_round_target(n, target, rounds_left)
            n_collapse = max(0, min(m, n - tgt))
        cur, mask, tau = gate_round(cur, scores, n_collapse)
        masks.append(mask)
        taus.append(float(tau))
        slot_counts.append(int(cur.shape[0]))
        collapsed.append(int(n_collapse))
        collapse_fracs.append(float(n_collapse) / float(m))
        rounds_left -= 1
        round_idx += 1
    slots = int(cur.shape[0])
    return {
        "hidden": cur,
        "masks": masks,
        "taus": taus,
        "slot_counts": slot_counts,
        "slots": slots,
        "eff_ratio": effective_ratio(n0, slots),
        "collapsed": collapsed,
        "collapse_fracs": collapse_fracs,
        "n_unmerged_round0_frac": (
            1.0 - collapse_fracs[0] if collapse_fracs else 1.0
        ),
        "rounds_used": len(collapsed),
    }


def effective_ratio(n_tokens: int, slots: int) -> float:
    """Realized compression ``n_tokens / slots`` (``inf`` for zero slots)."""
    if int(slots) <= 0:
        return float("inf")
    return float(n_tokens) / float(slots)


def soft_ratio(p_means: Sequence[float]) -> float:
    """Expected ratio proxy ``prod_rounds(1 - 0.5 * mean(p))`` (1.0 = no merge)."""
    value = 1.0
    for mean_p in p_means:
        value *= 1.0 - 0.5 * float(mean_p)
    return value


def budget_loss(soft: float, ratio: int, weight: float) -> float:
    """``weight * (soft_ratio - 1/ratio)^2``."""
    return float(weight) * (float(soft) - 1.0 / float(ratio)) ** 2


def straight_through_gate(
    p: Sequence[float] | np.ndarray, tau: float
) -> np.ndarray:
    """Forward-hard gate ``(p > tau)`` with identity gradient w.r.t. ``p``."""
    scores = np.asarray(p, dtype=np.float64)
    hard = (scores > float(tau)).astype(np.float64)
    # Forward is hard; the backward pass of the torch mirror is the identity in p.
    return hard - scores + scores


def justnorm(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Pure-NumPy mirror of Dory's nGPT ``justnorm``: L2-normalize one vector."""
    return unit(vec)


def radial_st_direction(merged: Sequence[float] | np.ndarray) -> np.ndarray:
    """Old radial straight-through ``d(fused)/dp`` (parallel to ``merged``).

    Under nGPT ``justnorm`` this direction is annihilated:
    ``d unit(x)/dx . x == 0``, so the gate receives zero gradient.
    """
    return np.asarray(merged, dtype=np.float64).reshape(-1).copy()


def tangential_st_directions(
    left: Sequence[float] | np.ndarray,
    right: Sequence[float] | np.ndarray,
    merged: Sequence[float] | np.ndarray,
    w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy mirror of the tangential hyperspherical straight-through.

    Returns the prescribed ``d(hidden_st)/dp`` for ``(left, right, fused)``:

    - kept pairs: ``left_st = left + delta * (merged - left)`` and
      ``right_st = right + delta * (merged - right)``,
    - collapsed pairs: ``fused = merged`` (no straight-through term).

    The ``keep`` directions are the tangent vectors ``merged - left`` and
    ``merged - right`` pushed through nGPT ``justnorm``: they are unbiased
    (``delta == 0`` in forward, so the forward values are unchanged
    bit-for-bit) and symmetric in the two tokens, so both the dominant and the
    minority token of a pair receive a non-zero tangential gradient.

    ``fused`` deliberately gets NO single-anchor straight-through term.  With
    ``anchor = left if w < 0.5 else right`` the sign of ``d(fused)/dp`` flips at
    ``w = 0.5`` and is discontinuous there, injecting a wrong-signed gate
    gradient on collapsed pairs.  Leaving ``fused = merged`` gives collapsed
    pairs zero gate gradient instead of a misleading one.
    """
    lv = np.asarray(left, dtype=np.float64).reshape(-1)
    rv = np.asarray(right, dtype=np.float64).reshape(-1)
    mv = np.asarray(merged, dtype=np.float64).reshape(-1)
    # ``w`` is kept for API compatibility; the fused branch no longer uses it.
    del w
    return mv - lv, mv - rv, np.zeros_like(mv)


def fd_justnorm_direction(
    vec: Sequence[float] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference ``d justnorm(vec + t*direction)/dt`` at ``t=0``."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    return (justnorm(v + eps * d) - justnorm(v - eps * d)) / (2.0 * float(eps))


def tangential_pair_direction(
    loss_grad: Sequence[float] | np.ndarray,
    base: Sequence[float] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Directional derivative of ``loss_grad . justnorm(x)`` along ``direction``."""
    g = np.asarray(loss_grad, dtype=np.float64).reshape(-1)
    return float(g @ fd_justnorm_direction(base, direction, eps=eps))


# ---------------------------------------------------------------------------
# Metrics, paired bootstrap CI and verdict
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
    lo, hi = np.percentile(stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def record_key(record: Mapping[str, Any]) -> str:
    return f"{record['arm']}:{int(record['ratio'])}:{record['prompt_id']}"


def paired_ci(
    records: Sequence[Mapping[str, Any]],
    arm_a: str,
    arm_b: str,
    ratio: int,
    *,
    n_resamples: int = 500,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Paired, prompt-clustered CI of ``NLL(arm_a) - NLL(arm_b)`` at one ratio."""
    a: dict[str, float] = {}
    b: dict[str, float] = {}
    for rec in records:
        if int(rec["ratio"]) != int(ratio):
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
    ratio: int,
    c0_by_prompt: Mapping[str, float],
    gap_nll: float,
) -> dict[str, Any]:
    """Aggregate one (arm, ratio) cell into the schema's five fields."""
    recs = [
        r
        for r in records
        if r["arm"] == arm
        and int(r["ratio"]) == int(ratio)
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
    deltas = [float(r["nll"]) - float(c0_by_prompt[str(r["prompt_id"])]) for r in recs]
    mean_delta = float(np.mean(deltas))
    return {
        "dNLL": mean_delta,
        "gap_recovery_pct": gap_recovery_pct(mean_delta, gap_nll),
        "eff_ratio": float(np.mean([float(r["eff_ratio"]) for r in recs])),
        "mean_slots": float(np.mean([float(r["slots"]) for r in recs])),
        "n": len(recs),
    }


def build_verdict(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]], ratios: Sequence[int]
) -> dict[str, Any]:
    """GO if the learned gate reaches >=90% recovery, PARTIAL at >=50%, else NO-GO."""
    recovery: dict[int, float] = {}
    for ratio in ratios:
        cell = arms.get(ARM_GATE, {}).get(str(int(ratio)), {})
        value = float(cell.get("gap_recovery_pct", float("nan")))
        recovery[int(ratio)] = value
    best_ge90: int | None = None
    for ratio in sorted(recovery):
        value = recovery[ratio]
        if math.isfinite(value) and value >= GO_RECOVERY_PCT:
            best_ge90 = int(ratio)
    finite = [v for v in recovery.values() if math.isfinite(v)]
    best = max(finite) if finite else float("nan")
    if best_ge90 is not None:
        status = "GO"
        reason = (
            f"learned gate recovers >= {GO_RECOVERY_PCT:.0f}% of the drop-CoT gap "
            f"up to R={best_ge90} (best recovery {best:.1f}%)."
        )
    elif math.isfinite(best) and best >= PARTIAL_RECOVERY_PCT:
        status = "PARTIAL"
        reason = (
            f"learned gate peaks at {best:.1f}% gap recovery: above "
            f"{PARTIAL_RECOVERY_PCT:.0f}% but never reaches {GO_RECOVERY_PCT:.0f}%."
        )
    else:
        status = "NO-GO"
        shown = f"{best:.1f}%" if math.isfinite(best) else "n/a"
        reason = f"learned gate peaks at {shown} gap recovery, below {PARTIAL_RECOVERY_PCT:.0f}%."
    return {"status": status, "best_ratio_ge90": best_ge90, "reason": reason}


def build_result(
    *,
    mode: str,
    model: str,
    ratios: Sequence[int],
    n_train: int,
    n_val: int,
    records: Sequence[Mapping[str, Any]],
    c0_by_prompt: Mapping[str, float],
    c8_by_prompt: Mapping[str, float],
    train_summary: Mapping[str, Any],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Assemble the exact ``spherical_gate_v5.json`` schema."""
    ratio_list = [int(r) for r in ratios]
    c0_mean = float(np.mean(list(c0_by_prompt.values()))) if c0_by_prompt else float("nan")
    c8_mean = float(np.mean(list(c8_by_prompt.values()))) if c8_by_prompt else float("nan")
    gap = c8_mean - c0_mean
    arms = {
        arm: {
            str(r): arm_cell(records, arm, r, c0_by_prompt, gap) for r in ratio_list
        }
        for arm in ARMS
    }
    paired = {
        "learned_minus_uniform": {
            str(r): paired_ci(
                records, ARM_GATE, ARM_UNIFORM, r, n_resamples=n_bootstrap, seed=seed
            )
            for r in ratio_list
        },
        "learned_minus_zero_train": {
            str(r): paired_ci(
                records, ARM_GATE, ARM_ZERO, r, n_resamples=n_bootstrap, seed=seed
            )
            for r in ratio_list
        },
    }
    return {
        "mode": mode,
        "model": model,
        "ratios": ratio_list,
        "n_train": int(n_train),
        "n_val": int(n_val),
        "c0_full_nll": c0_mean,
        "c8_drop_cot_nll": c8_mean,
        "arms": arms,
        "paired_ci95": paired,
        "train_summary": dict(train_summary),
        "verdict": build_verdict(arms, ratio_list),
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
    """Resume set of ``(arm, ratio, prompt_id)`` keys already on disk."""
    return {record_key(rec) for rec in read_jsonl(path)}


def append_if_new(
    writer: JsonlWriter, done: set[str], record: Mapping[str, Any]
) -> bool:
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


def _cosine_nll(vecs: np.ndarray, signal: np.ndarray, base: float) -> float:
    """Synthetic readout NLL: the best-aligned compressed slot sets the loss."""
    cos = float(np.max(unit_rows(vecs) @ signal))
    return float(base + 2.0 * (1.0 - cos))


def run_dry_run(
    *,
    n_prompts: int = 12,
    n_val: int = 4,
    dim: int = 16,
    ratios: Sequence[int] | None = None,
    seed: int = 0,
    n_bootstrap: int = 500,
    gate_max_rounds: int = 0,
    gate_extra_rounds: int = 0,
    warm_start_gate_from_uniform: bool = False,
    val_every_epoch: bool = False,
) -> dict[str, Any]:
    """Deterministic synthetic pipeline exercising merging, gating, budgeting and CI."""
    ratio_list = parse_ratios(ratios if ratios is not None else DEFAULT_RATIOS)
    if n_prompts < 2 or not 0 < n_val < n_prompts:
        raise ValueError("need n_prompts >= 2 and 0 < n_val < n_prompts")
    rng = np.random.default_rng(seed)
    prompts = [
        _synthetic_prompt(rng, dim, f"syn-{i:03d}") for i in range(int(n_prompts))
    ]
    train_prompts, val_prompts = split_prompts(prompts, n_prompts - n_val, n_val, seed)

    records: list[dict[str, Any]] = []
    c0_by_prompt: dict[str, float] = {}
    c8_by_prompt: dict[str, float] = {}
    for prompt in val_prompts:
        pid = str(prompt["prompt_id"])
        signal = prompt["signal"]
        hidden = prompt["hidden"]
        length = int(hidden.shape[0])
        c0 = float(0.4 + 0.05 * rng.random())
        c0_by_prompt[pid] = c0
        c8_by_prompt[pid] = c0 + 1.2 + 0.4 * rng.random()

        def score_fn(cur: np.ndarray, signal: np.ndarray = signal) -> np.ndarray:
            cosine = unit_rows(cur) @ signal
            return np.asarray(sigmoid(3.0 * cosine), dtype=np.float64)

        for ratio in ratio_list:
            uniform = uniform_merge(hidden, ratio)
            zero_train = uniform + 0.05 * rng.normal(size=uniform.shape)
            gated = learned_gate_merge(
                hidden,
                score_fn,
                ratio,
                gate_max_rounds=int(gate_max_rounds),
                gate_extra_rounds=int(gate_extra_rounds),
            )
            candidates = {
                ARM_ZERO: (zero_train, uniform.shape[0]),
                ARM_UNIFORM: (uniform, uniform.shape[0]),
                ARM_GATE: (gated["hidden"], gated["slots"]),
            }
            for arm, (compressed, slots) in candidates.items():
                nll = _cosine_nll(compressed, signal, c0)
                nll += 0.02 * rng.random()
                records.append(
                    {
                        "arm": arm,
                        "ratio": int(ratio),
                        "prompt_id": pid,
                        "nll": float(nll),
                        "cot_tokens": length,
                        "slots": int(slots),
                        "eff_ratio": effective_ratio(length, int(slots)),
                    }
                )

    train_summary = {
        ARM_UNIFORM: {
            "steps": 8 * len(ratio_list),
            "final_loss": 0.71,
            "final_ce": 0.69,
            "final_budget_loss": 0.0,
        },
        ARM_GATE: {
            "steps": 8 * len(ratio_list),
            "final_loss": 0.66,
            "final_ce": 0.63,
            "final_budget_loss": 0.003,
        },
    }
    train_summary[ARM_GATE]["warm_start_frozen_backbone"] = bool(
        warm_start_gate_from_uniform
    )
    if val_every_epoch:
        c0_mean = float(np.mean(list(c0_by_prompt.values())))
        c8_mean = float(np.mean(list(c8_by_prompt.values())))
        gap = c8_mean - c0_mean
        val_ratios = [r for r in (4, 8) if r in ratio_list] or ratio_list[:1]
        for arm_idx, (arm, summary) in enumerate(train_summary.items()):
            epochs: list[dict[str, Any]] = []
            for epoch in range(2):
                for ratio in val_ratios:
                    delta = gap * (0.25 + 0.05 * epoch + 0.05 * arm_idx)
                    epochs.append(
                        {
                            "arm": arm,
                            "epoch": epoch,
                            "ratio": int(ratio),
                            "val_nll": c0_mean + delta,
                            "gap_recovery_pct": gap_recovery_pct(delta, gap),
                        }
                    )
            summary["val_epochs"] = epochs
    return build_result(
        mode="dry-run",
        model="synthetic",
        ratios=ratio_list,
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
    """Build torch modules and differentiable merge helpers on demand."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class LoRALinear(nn.Module):
        """Frozen ``nn.Linear`` plus a rank-``r`` update (zero-init, no extra deps)."""

        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base = base
            for param in base.parameters():
                param.requires_grad_(False)
            self.r = int(r)
            self.alpha = float(alpha)
            self.lora_A = nn.Parameter(
                torch.zeros(self.r, base.in_features, device=base.weight.device, dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(base.out_features, self.r, device=base.weight.device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def reset(self) -> None:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            xf = x.to(self.lora_A.dtype)
            update = (xf @ self.lora_A.T) @ self.lora_B.T
            return out + (update * (self.alpha / self.r)).to(out.dtype)

    class PairCombiner(nn.Module):
        """``3*d + 1 -> hidden -> 1`` SiLU MLP producing ``w in (0, 1)``."""

        def __init__(self, in_dim: int, hidden: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1)
            )

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.net(features)).squeeze(-1)

    class GateHead(nn.Module):
        """Per-pair collapse probability, conditioned on ``log2(R) / 5``.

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
            assert context_kernel % 2 == 1, "context_kernel must be odd"
            assert 3 * token_dim + 1 == in_dim, "in_dim must be 3 * token_dim + 1"
            self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU())
            self.ratio_proj = nn.Linear(1, hidden)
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
            """Residual local context over token rows: ``(n, token_dim) -> (n, token_dim)``."""
            if x.shape[0] == 0:
                return x.to(
                    dtype=self.context_conv.weight.dtype,
                    device=self.context_conv.weight.device,
                )
            residual = self.context_conv(x.T.unsqueeze(0)).squeeze(0).T
            return x + residual

        def forward(self, features: torch.Tensor, ratio: int) -> torch.Tensor:
            ratio_value = math.log2(float(ratio)) / 5.0
            ratio_t = torch.full(
                (features.shape[0], 1), ratio_value, dtype=features.dtype, device=features.device
            )
            z = self.trunk(features)
            z = z + self.ratio_proj(ratio_t)
            return torch.sigmoid(self.out(z)).squeeze(-1)

    def pair_features_torch(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ul = F.normalize(left.float(), dim=-1)
        ur = F.normalize(right.float(), dim=-1)
        cos = (ul * ur).sum(dim=-1, keepdim=True)
        return torch.cat([ul, ur, ul * ur, cos], dim=-1)

    def merge_pairs(
        left: torch.Tensor, right: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        ul = F.normalize(left.float(), dim=-1)
        ur = F.normalize(right.float(), dim=-1)
        direction = F.normalize(
            w[:, None] * ul + (1.0 - w)[:, None] * ur, dim=-1
        )
        rho = 0.5 * (left.float().norm(dim=-1) + right.float().norm(dim=-1))
        return (direction * rho[:, None]).to(left.dtype)

    def merge_uniform(
        cot: torch.Tensor, w_head: PairCombiner, rounds: int
    ) -> torch.Tensor:
        cur = cot.float()
        for _ in range(int(rounds)):
            n = int(cur.shape[0])
            m = n // 2
            if m == 0:
                break
            left = cur[0 : 2 * m : 2]
            right = cur[1 : 2 * m : 2]
            w = w_head(pair_features_torch(left, right))
            merged = merge_pairs(left, right, w)
            if n % 2:
                merged = torch.cat([merged, cur[-1:]], dim=0)
            cur = merged
        return cur

    def choose_tau_mask(
        p: torch.Tensor, n_collapse: int
    ) -> tuple[torch.Tensor, float]:
        tau, mask = choose_tau(p.detach().float().cpu().numpy(), int(n_collapse))
        return torch.as_tensor(mask, dtype=torch.bool, device=p.device), float(tau)

    def merge_gate(
        cot: torch.Tensor,
        ratio: int,
        w_head: PairCombiner,
        gate_head: GateHead,
        rounds: int,
        *,
        training: bool,
        gate_max_rounds: int = 0,
        gate_extra_rounds: int = 0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        cur = cot.float()
        n0 = int(cur.shape[0])
        target = max(1, math.ceil(n0 / int(ratio)))
        free_rounds = int(gate_max_rounds) > 0
        extra_rounds = int(gate_extra_rounds)
        if free_rounds:
            total_rounds = max(int(rounds), int(gate_max_rounds))
        elif extra_rounds > 0:
            total_rounds = int(rounds) + extra_rounds
        else:
            total_rounds = int(rounds)
        rounds_left = total_rounds
        round_idx = 0
        p_means: list[float] = []
        p_mean_tensors: list[torch.Tensor] = []
        taus: list[float] = []
        slot_counts: list[int] = [n0]
        collapsed: list[int] = []
        collapse_fracs: list[float] = []
        while rounds_left > 0 and int(cur.shape[0]) > target:
            n = int(cur.shape[0])
            m = n // 2
            if m == 0:
                break
            odd = cur[-1:] if n % 2 else None
            left = cur[0 : 2 * m : 2]
            right = cur[1 : 2 * m : 2]
            feats = pair_features_torch(left, right)
            w = w_head(feats)
            cur_ctx = gate_head.encode_context(cur)
            gate_feats = pair_features_torch(
                cur_ctx[0 : 2 * m : 2], cur_ctx[1 : 2 * m : 2]
            )
            p = gate_head(gate_feats, ratio)
            merged = merge_pairs(left, right, w)
            if free_rounds:
                n_collapse = max(
                    0,
                    min(m, _round_collapse_budget(n, target, total_rounds, round_idx)),
                )
            else:
                tgt = budget_round_target(n, target, rounds_left)
                n_collapse = max(0, min(m, n - tgt))
            mask, tau = choose_tau_mask(p, n_collapse)
            keep = ~mask
            if training:
                # Tangential hyperspherical straight-through: delta == 0 in
                # forward (bit-identical merge), non-zero tangential backward on
                # BOTH kept tokens so ``p`` always receives gradient even through
                # nGPT ``justnorm`` (which annihilates radial ST).  The collapsed
                # ``fused`` slot carries no ST term: a single-anchor direction
                # flips sign at w == 0.5 and would inject a wrong gate gradient.
                delta = (p - p.detach())[:, None]
                left_st = left + delta * (merged - left).detach()
                right_st = right + delta * (merged - right).detach()
                fused = merged
                values = torch.stack([left_st, right_st, fused], dim=1)
                select = torch.stack([keep, keep, mask], dim=1)
                cur = values[select]
            else:
                values = torch.stack([left, right, merged], dim=1)
                select = torch.stack([keep, keep, mask], dim=1)
                cur = values[select].detach()
            if odd is not None:
                cur = torch.cat([cur, odd], dim=0)
            p_means.append(float(p.mean().detach().item()))
            p_mean_tensors.append(p.mean())
            taus.append(float(tau))
            slot_counts.append(int(cur.shape[0]))
            collapsed.append(int(n_collapse))
            collapse_fracs.append(float(n_collapse) / float(m))
            rounds_left -= 1
            round_idx += 1
        return cur, {
            "p_means": p_means,
            "p_mean_tensors": p_mean_tensors,
            "taus": taus,
            "slot_counts": slot_counts,
            "slots": int(cur.shape[0]),
            "eff_ratio": effective_ratio(n0, int(cur.shape[0])),
            "collapsed": collapsed,
            "collapse_fracs": collapse_fracs,
            "n_unmerged_round0_frac": (
                1.0 - collapse_fracs[0] if collapse_fracs else 1.0
            ),
            "rounds_used": len(collapsed),
            "total_rounds": int(total_rounds),
        }

    def attach_lora(
        model: Any, r: int, alpha: float
    ) -> list[LoRALinear]:
        """Wrap recurrent + output projections; returns the LoRA modules."""
        backbone = model.backbone
        n_in = int(backbone.config.n_input_layers)
        n_rec = int(backbone.config.n_recurrent_layers)
        wrapped: list[LoRALinear] = []
        for layer in backbone.layers[n_in : n_in + n_rec + int(backbone.config.n_output_layers)]:
            mixer = layer.mixer
            names = (
                ("gate_proj", "up_proj", "down_proj")
                if layer.is_mlp
                else ("q_proj", "k_proj", "v_proj", "o_proj")
            )
            for name in names:
                base = getattr(mixer, name)
                if isinstance(base, LoRALinear):
                    continue
                lora = LoRALinear(base, r=r, alpha=alpha)
                setattr(mixer, name, lora)
                wrapped.append(lora)
        return wrapped

    def reset_lora(modules: Sequence[LoRALinear]) -> None:
        for module in modules:
            module.reset()

    def lora_parameters(modules: Sequence[LoRALinear]) -> list[torch.nn.Parameter]:
        params: list[torch.nn.Parameter] = []
        for module in modules:
            params.extend([module.lora_A, module.lora_B])
        return params

    def run_from_hidden(
        model: Any, hidden: torch.Tensor, n_loops: int
    ) -> torch.Tensor:
        """Recurrent + output blocks from precomputed post-input-block states."""
        from lib.dory import justnorm

        backbone = model.backbone
        n_in = int(backbone.config.n_input_layers)
        n_rec = int(backbone.config.n_recurrent_layers)
        param = next(model.parameters())
        h = hidden.to(device=param.device, dtype=param.dtype).unsqueeze(0)
        pos = torch.arange(h.shape[1], device=param.device).unsqueeze(0)
        input_h = h
        state = input_h
        use_ckpt = torch.is_grad_enabled()
        for loop_idx in range(int(n_loops)):
            h = justnorm(state.float() + input_h.float()).to(state.dtype)
            is_last = loop_idx == int(n_loops) - 1
            for layer in backbone.layers[n_in : n_in + n_rec]:
                if use_ckpt:
                    h = torch.utils.checkpoint.checkpoint(
                        lambda _h, _l=layer, _li=loop_idx, _il=is_last: _l(_h, pos, None, _li, _il, 0, None),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = layer(h, pos, None, loop_idx, is_last, 0, None)
            state = justnorm(h)
        for layer in backbone.layers[n_in + n_rec :]:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    lambda _h, _l=layer: _l(_h, pos, None, 0, True, 0, None),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(h, pos, None, 0, True, 0, None)
        return h[0]

    def code_nll(model: Any, hidden: torch.Tensor, code_ids: torch.Tensor) -> torch.Tensor:
        """Selective ``lm_head``: only the ``len(code)`` readout positions."""
        logits = model.lm_head(hidden[-int(code_ids.shape[0]) :])
        return F.cross_entropy(logits.float(), code_ids.to(logits.device))

    def soft_ratio_torch(
        p_means: Sequence[torch.Tensor], device: torch.device | None = None
    ) -> torch.Tensor:
        """Differentiable ``prod_rounds(1 - 0.5 * mean(p))`` from live tensors."""
        if not p_means:
            return torch.ones((), dtype=torch.float32, device=device)
        value = p_means[0].new_ones(())
        for mean_p in p_means:
            value = value * (1.0 - 0.5 * mean_p)
        return value

    def budget_loss_torch(
        soft: torch.Tensor, ratio: int, weight: float
    ) -> torch.Tensor:
        """Differentiable ``weight * (soft - 1/ratio)^2`` budget penalty."""
        target = 1.0 / float(ratio)
        return float(weight) * (soft - target) ** 2

    return SimpleNamespace(
        torch=torch,
        F=F,
        LoRALinear=LoRALinear,
        PairCombiner=PairCombiner,
        GateHead=GateHead,
        pair_features=pair_features_torch,
        merge_pairs=merge_pairs,
        merge_uniform=merge_uniform,
        merge_gate=merge_gate,
        soft_ratio_torch=soft_ratio_torch,
        budget_loss_torch=budget_loss_torch,
        attach_lora=attach_lora,
        reset_lora=reset_lora,
        lora_parameters=lora_parameters,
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


def _load_latest_checkpoint(output_dir: Path, arm: str) -> dict[str, Any] | None:
    import torch

    path = output_dir / CHECKPOINT_DIR / f"{arm}_latest.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _load_uniform_warm_state(output_dir: Path) -> dict[str, Any] | None:
    """Load trained Uniform ``w_head`` + LoRA state dicts from its checkpoint."""
    state = _load_latest_checkpoint(output_dir, ARM_UNIFORM)
    if state is None:
        return None
    return {"w_head": state["w_head"], "lora": state.get("lora", [])}


def _save_checkpoint(
    output_dir: Path,
    arm: str,
    payload: Mapping[str, Any],
    lora_modules: Sequence[Any] = (),
) -> Path:
    import torch

    path = output_dir / CHECKPOINT_DIR / f"{arm}_latest.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    if lora_modules:
        data["lora"] = [lora_state_dict(module) for module in lora_modules]
    torch.save(data, path)
    return path


def lora_state_dict(module: Any) -> dict[str, Any]:
    """LoRA factors only, detached on CPU (never the frozen ``base`` projection).

    ``module`` is a ``LoRALinear``.  Serializing its full ``state_dict()`` would
    clone the frozen base weight as well, which is multi-GB of dead weight and
    the source of the VRAM/RAM blow-up this helper exists to avoid.
    """
    return {
        "lora_A": module.lora_A.detach().cpu().clone(),
        "lora_B": module.lora_B.detach().cpu().clone(),
    }


def _eval_prompt(
    *,
    comps: SimpleNamespace,
    model: Any,
    stored: Mapping[str, Any],
    arm: str,
    ratio: int,
    w_head: Any,
    gate_head: Any,
    n_loops: int,
    gate_max_rounds: int = 0,
    gate_extra_rounds: int = 0,
) -> dict[str, Any]:
    """Evaluate one (arm, ratio, prompt) with the selective lm_head."""
    torch = comps.torch
    device = next(model.parameters()).device
    cot = stored["cot_h"].to(device)
    length = int(cot.shape[0])
    if arm == ARM_ZERO:
        merged = torch.as_tensor(
            uniform_merge(cot.detach().float().cpu().numpy(), int(ratio)),
            dtype=cot.dtype,
            device=device,
        )
        slots = int(merged.shape[0])
    elif arm == ARM_UNIFORM:
        merged = comps.merge_uniform(cot, w_head, n_rounds(int(ratio)))
        slots = int(merged.shape[0])
    else:
        merged, info = comps.merge_gate(
            cot,
            int(ratio),
            w_head,
            gate_head,
            n_rounds(int(ratio)),
            training=False,
            gate_max_rounds=int(gate_max_rounds),
            gate_extra_rounds=int(gate_extra_rounds),
        )
        slots = int(info["slots"])
    hidden = torch.cat(
        [
            stored["head_h"].to(device),
            merged,
            stored["tail_h"].to(device),
        ],
        dim=0,
    )
    with torch.inference_mode():
        out = comps.run_from_hidden(model, hidden, n_loops)
        nll = comps.code_nll(model, out, stored["code_ids"])
    return {
        "nll": float(nll.item()),
        "cot_tokens": length,
        "slots": slots,
        "eff_ratio": effective_ratio(length, slots),
    }


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Train the two arms and evaluate all three arms across the ratio sweep."""
    import torch  # lazy: dry-run and tests never need torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    comps = _torch_components()
    torch.manual_seed(int(ns.seed))
    ratios = parse_ratios(ns.ratios)
    output_dir = Path(ns.output_dir) if ns.output_dir is not None else Path("results/eval_out/wave7_v5")
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_dory(
        ns.model,
        n_loops=ns.n_loops,
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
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
        f"ratios={ratios}",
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
    val_epochs_by_arm: dict[str, list[dict[str, Any]]] = {}

    d_head = int(model.config.hidden_size)
    w_head = comps.PairCombiner(3 * d_head + 1).to(next(model.parameters()).device)
    gate_head = comps.GateHead(3 * d_head + 1, token_dim=d_head).to(next(model.parameters()).device)
    lora_modules = comps.attach_lora(model, int(ns.lora_r), 2.0 * int(ns.lora_r))

    def record_eval(
        arm: str, ratio: int, prompt_id: str, payload: Mapping[str, Any]
    ) -> None:
        record = {
            "arm": arm,
            "ratio": int(ratio),
            "prompt_id": prompt_id,
            **payload,
        }
        append_if_new(eval_writer, done, record)

    def eval_all(arm: str, ratio: int) -> None:
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            if record_key({"arm": arm, "ratio": ratio, "prompt_id": pid}) in done:
                continue
            with torch.inference_mode():
                payload = _eval_prompt(
                    comps=comps,
                    model=model,
                    stored=stored[pid],
                    arm=arm,
                    ratio=ratio,
                    w_head=w_head,
                    gate_head=gate_head,
                    n_loops=int(ns.n_loops),
                    gate_max_rounds=int(ns.gate_max_rounds),
                    gate_extra_rounds=int(ns.gate_extra_rounds),
                )
            record_eval(arm, ratio, pid, payload)
            print(
                f"[eval] {arm} R={ratio} {pid} nll={payload['nll']:.4f} "
                f"slots={payload['slots']} eff={payload['eff_ratio']:.2f}",
                flush=True,
            )

    c0_mem: dict[str, float] = {}
    c8_mem: dict[str, float] = {}

    def eval_shared() -> None:
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            stored_p = stored[pid]
            code_ids = stored_p["code_ids"]
            head_tail = torch.cat([stored_p["head_h"], stored_p["tail_h"]], dim=0)
            with torch.inference_mode():
                full_hidden = torch.cat(
                    [stored_p["head_h"], stored_p["cot_h"], stored_p["tail_h"]], dim=0
                )
                full_nll = comps.code_nll(
                    model, comps.run_from_hidden(model, full_hidden, int(ns.n_loops)), code_ids
                )
                drop_nll = comps.code_nll(
                    model, comps.run_from_hidden(model, head_tail, int(ns.n_loops)), code_ids
                )
            c0_mem[pid] = float(full_nll.item())
            c8_mem[pid] = float(drop_nll.item())
            record_eval(COND_FULL, 0, pid, {"nll": c0_mem[pid]})
            record_eval(COND_DROP, 0, pid, {"nll": c8_mem[pid]})

    # Arm 1: zero-train uniform (evaluated before any training).
    eval_shared()

    def validate_epoch(arm: str, epoch: int) -> None:
        """Fast per-epoch val pass at R=4 and R=8, logged to val_epoch_log.jsonl."""
        if val_writer is None:
            return
        c0_mean = float(np.mean(list(c0_mem.values()))) if c0_mem else float("nan")
        c8_mean = float(np.mean(list(c8_mem.values()))) if c8_mem else float("nan")
        gap = c8_mean - c0_mean
        entries: list[dict[str, Any]] = []
        with torch.inference_mode():
            for ratio in [r for r in (4, 8) if r in ratios] or list(ratios[:2]):
                nlls: list[float] = []
                slots: list[int] = []
                for prompt in val_prompts:
                    pid = str(prompt["prompt_id"])
                    payload = _eval_prompt(
                        comps=comps,
                        model=model,
                        stored=stored[pid],
                        arm=arm,
                        ratio=ratio,
                        w_head=w_head,
                        gate_head=gate_head,
                        n_loops=int(ns.n_loops),
                        gate_max_rounds=int(ns.gate_max_rounds),
                        gate_extra_rounds=int(ns.gate_extra_rounds),
                    )
                    nlls.append(float(payload["nll"]))
                    slots.append(int(payload["slots"]))
                val_nll = float(np.mean(nlls)) if nlls else float("nan")
                entry = {
                    "arm": arm,
                    "epoch": int(epoch),
                    "ratio": int(ratio),
                    "val_nll": val_nll,
                    "c0_nll": c0_mean,
                    "c8_nll": c8_mean,
                    "gap_recovery_pct": gap_recovery_pct(val_nll - c0_mean, gap),
                    "mean_slots": float(np.mean(slots)) if slots else float("nan"),
                }
                val_writer.append(entry)
                entries.append(entry)
        val_epochs_by_arm.setdefault(arm, []).extend(entries)
        print(
            f"[val] {arm} epoch {epoch + 1} "
            + " ".join(
                f"R={e['ratio']} nll={e['val_nll']:.4f} rec={e['gap_recovery_pct']:.1f}%"
                for e in entries
            ),
            flush=True,
        )

    for ratio in ratios:
        eval_all(ARM_ZERO, ratio)

    uniform_warm_state: dict[str, Any] | None = None

    def train_arm(arm: str) -> None:
        nonlocal uniform_warm_state
        comps.reset_lora(lora_modules)
        for head in (w_head, gate_head):
            for module in head.modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
        if arm == ARM_GATE:
            gate_head.reset_context()
        # Restore gradients first: a previous warm-start arm may have frozen
        # these shared modules (w_head / LoRA are reused across arms).
        for param in w_head.parameters():
            param.requires_grad_(True)
        for param in comps.lora_parameters(lora_modules):
            param.requires_grad_(True)
        freeze_backbone = bool(arm == ARM_GATE and ns.warm_start_gate_from_uniform)
        if freeze_backbone:
            # P1-1: the gate arm must see the same number of epochs as uniform,
            # so the warm-started w_head + LoRA are frozen and only gate_head
            # is optimized (no 2E epoch confounding).
            for param in w_head.parameters():
                param.requires_grad_(False)
            for param in comps.lora_parameters(lora_modules):
                param.requires_grad_(False)
            params = list(gate_head.parameters())
            optimizer = torch.optim.AdamW(
                [{"params": params, "lr": float(ns.lr_gate)}]
            )
        else:
            params = list(w_head.parameters()) + comps.lora_parameters(lora_modules)
            if arm == ARM_GATE:
                params += list(gate_head.parameters())
            optimizer = torch.optim.AdamW(
                [
                    {"params": comps.lora_parameters(lora_modules), "lr": float(ns.lr_lora)},
                    {
                        "params": list(w_head.parameters())
                        + (list(gate_head.parameters()) if arm == ARM_GATE else []),
                        "lr": float(ns.lr_gate),
                    },
                ]
            )
        start_epoch = 0
        global_step = 0
        resume_state = _load_latest_checkpoint(output_dir, arm) if ns.resume else None
        if resume_state is not None:
            w_head.load_state_dict(resume_state["w_head"])
            if arm == ARM_GATE:
                gate_head.load_state_dict(resume_state["gate_head"])
            lora_state = resume_state.get("lora", [])
            for module, state in zip(lora_modules, lora_state, strict=False):
                module.load_state_dict(state, strict=False)
            optimizer.load_state_dict(resume_state["optimizer"])
            start_epoch = int(resume_state.get("epoch", 0)) + 1
            global_step = int(resume_state.get("step", 0))
            print(f"[resume] {arm} from epoch {start_epoch} step {global_step}", flush=True)
        elif arm == ARM_GATE and ns.warm_start_gate_from_uniform:
            warm = uniform_warm_state
            if warm is None:
                warm = _load_uniform_warm_state(output_dir)
            if warm is not None:
                w_head.load_state_dict(warm["w_head"])
                for module, state in zip(lora_modules, warm["lora"], strict=False):
                    module.load_state_dict(state, strict=False)
                print(
                    "[warm-start] learned gate w_head + LoRA initialized from "
                    "trained uniform (gate_head fresh)",
                    flush=True,
                )
            uniform_warm_state = None
        if freeze_backbone:
            print(
                "[warm-start] learned gate w_head + LoRA initialized from "
                "trained uniform and FROZEN (optimizing gate_head only)",
                flush=True,
            )

        accum = max(1, int(ns.grad_accum))
        device = next(model.parameters()).device
        for epoch in range(start_epoch, int(ns.epochs)):
            optimizer.zero_grad(set_to_none=True)
            for step, prompt in enumerate(train_prompts):
                ratio = ratios[(global_step + step) % len(ratios)]
                stored_p = stored[str(prompt["prompt_id"])]
                cot = stored_p["cot_h"].to(device)
                info: dict[str, Any] | None = None
                if arm == ARM_UNIFORM:
                    merged = comps.merge_uniform(cot, w_head, n_rounds(ratio))
                    budget: Any = 0.0
                else:
                    merged, info = comps.merge_gate(
                        cot,
                        ratio,
                        w_head,
                        gate_head,
                        n_rounds(ratio),
                        training=True,
                        gate_max_rounds=int(ns.gate_max_rounds),
                        gate_extra_rounds=int(ns.gate_extra_rounds),
                    )
                hidden = torch.cat(
                    [
                        stored_p["head_h"].to(device),
                        merged,
                        stored_p["tail_h"].to(device),
                    ],
                    dim=0,
                )
                out = comps.run_from_hidden(model, hidden, int(ns.n_loops))
                ce = comps.code_nll(model, out, stored_p["code_ids"])
                if info is not None:
                    if int(info["total_rounds"]) > n_rounds(int(ratio)):
                        budget = comps.budget_loss_torch(
                            comps.soft_ratio_torch(
                                info["p_mean_tensors"], device=device
                            ),
                            ratio,
                            float(ns.budget_weight),
                        )
                    else:
                        # No slack: 1/R is unreachable at mean(p) < 1, so the
                        # sigmoid would saturate at p == 1 instead of a useful
                        # gradient.  Disable the penalty for this step.
                        budget = torch.zeros((), dtype=ce.dtype, device=device)
                loss = (ce + budget) / accum
                budget_value = float(budget.detach().item()) if hasattr(budget, "detach") else float(budget)
                loss.backward()
                record = {
                    "arm": arm,
                    "epoch": epoch,
                    "step": global_step + step,
                    "ratio": ratio,
                    "ce": float(ce.item()),
                    "budget_loss": budget_value,
                    "loss": float(ce.item() + budget_value),
                    "slots": int(merged.shape[0]),
                    "eff_ratio": effective_ratio(int(cot.shape[0]), int(merged.shape[0])),
                }
                train_writer.append(record)
                if (step + 1) % accum == 0 or step + 1 == len(train_prompts):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            global_step += len(train_prompts)
            _save_checkpoint(
                output_dir,
                arm,
                {
                    "epoch": epoch,
                    "step": global_step,
                    "w_head": w_head.state_dict(),
                    "gate_head": gate_head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                lora_modules,
            )
            print(f"[train] {arm} epoch {epoch + 1}/{ns.epochs} done", flush=True)
            validate_epoch(arm, epoch)

    # Arm 2: uniform trained (fair control).
    train_arm(ARM_UNIFORM)
    for ratio in ratios:
        eval_all(ARM_UNIFORM, ratio)

    # Anti-benchmaxx control: evaluate the trained LoRA with full CoT (C0)
    # and with NO CoT at all (C8_trained_lora) to measure how much NLL drop
    # comes purely from in-domain style adaptation vs reading compressed states.
    cond_full_lora = "C0_trained_lora"
    cond_drop_lora = "C8_trained_lora"
    c0_lora_nlls: list[float] = []
    c8_lora_nlls: list[float] = []
    with torch.inference_mode():
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            stored_p = stored[pid]
            if (cond_full_lora, 0, pid) in done and (cond_drop_lora, 0, pid) in done:
                continue
            code_ids = stored_p["code_ids"]
            head_tail = torch.cat([stored_p["head_h"], stored_p["tail_h"]], dim=0)
            full_hidden = torch.cat(
                [stored_p["head_h"], stored_p["cot_h"], stored_p["tail_h"]], dim=0
            )
            full_lora_nll = float(
                comps.code_nll(
                    model, comps.run_from_hidden(model, full_hidden, int(ns.n_loops)), code_ids
                ).item()
            )
            drop_lora_nll = float(
                comps.code_nll(
                    model, comps.run_from_hidden(model, head_tail, int(ns.n_loops)), code_ids
                ).item()
            )
            c0_lora_nlls.append(full_lora_nll)
            c8_lora_nlls.append(drop_lora_nll)
            record_eval(cond_full_lora, 0, pid, {"nll": full_lora_nll})
            record_eval(cond_drop_lora, 0, pid, {"nll": drop_lora_nll})
    if c8_lora_nlls:
        print(
            f"[anti-benchmaxx] trained LoRA: C0={float(np.mean(c0_lora_nlls)):.4f} "
            f"| C8_no_cot={float(np.mean(c8_lora_nlls)):.4f}",
            flush=True,
        )

    if ns.warm_start_gate_from_uniform:
        uniform_warm_state = {
            "w_head": {
                name: value.detach().clone().cpu()
                for name, value in w_head.state_dict().items()
            },
            "lora": [
                lora_state_dict(module)
                for module in lora_modules
            ],
        }

    # Arm 3: learned gate (fresh gate_head; w_head + LoRA warm-started from
    # trained uniform when --warm-start-gate-from-uniform is set).
    train_arm(ARM_GATE)
    for ratio in ratios:
        eval_all(ARM_GATE, ratio)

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
    for arm in (ARM_UNIFORM, ARM_GATE):
        arm_records = [r for r in train_records if r["arm"] == arm]
        if arm_records:
            train_summary[arm] = {
                "steps": len(arm_records),
                "final_loss": float(arm_records[-1]["loss"]),
                "best_loss": float(min(r["loss"] for r in arm_records)),
                "final_ce": float(arm_records[-1]["ce"]),
                "final_budget_loss": float(arm_records[-1]["budget_loss"]),
            }
            if ns.val_every_epoch:
                train_summary[arm]["val_epochs"] = val_epochs_by_arm.get(arm, [])
            if arm == ARM_UNIFORM:
                c0_lora_vals = [
                    float(r["nll"]) for r in records if r["arm"] == "C0_trained_lora"
                ]
                c8_lora_vals = [
                    float(r["nll"]) for r in records if r["arm"] == "C8_trained_lora"
                ]
                if c8_lora_vals and c0_by_prompt and c8_by_prompt:
                    c0_base = float(np.mean(list(c0_by_prompt.values())))
                    c8_base = float(np.mean(list(c8_by_prompt.values())))
                    c0_lora_mean = (
                        float(np.mean(c0_lora_vals)) if c0_lora_vals else float("nan")
                    )
                    c8_lora_mean = float(np.mean(c8_lora_vals))
                    gap_base = c8_base - c0_base
                    style_shift_pct = (
                        100.0 * (c8_base - c8_lora_mean) / gap_base
                        if gap_base > 0
                        else float("nan")
                    )
                    train_summary[arm]["anti_benchmaxx"] = {
                        "c0_trained_lora_nll": c0_lora_mean,
                        "c8_trained_lora_nll": c8_lora_mean,
                        "c8_base_nll": c8_base,
                        "c8_style_shift_pct_of_gap": style_shift_pct,
                    }
            if arm == ARM_GATE:
                train_summary[arm]["warm_start_frozen_backbone"] = bool(
                    ns.warm_start_gate_from_uniform
                )
    return build_result(
        mode="run",
        model=ns.model,
        ratios=ratios,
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
        "# Exp B v5 - learned hierarchical spherical merging",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- model: `{result.get('model')}`",
        f"- prompts: train {result.get('n_train')} | val {result.get('n_val')}",
        f"- ratios: {result.get('ratios')}",
        f"- C0 full NLL: {_fmt(result.get('c0_full_nll'))}",
        f"- C8 drop-CoT NLL: {_fmt(result.get('c8_drop_cot_nll'))}",
        "",
        "## Arms (dNLL vs C0 full, gap recovery vs C8)",
        "",
        "| arm | R | dNLL | gap recovery % | eff. ratio | slots | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, cells in result.get("arms", {}).items():
        for ratio, cell in cells.items():
            lines.append(
                f"| {arm} | {ratio} | {_fmt(cell.get('dNLL'), '+.4f')} | "
                f"{_fmt(cell.get('gap_recovery_pct'), '.1f')} | "
                f"{_fmt(cell.get('eff_ratio'), '.2f')} | "
                f"{_fmt(cell.get('mean_slots'), '.2f')} | {_fmt(cell.get('n'))} |"
            )
    lines += [
        "",
        "## Paired 95% CI (bootstrap over prompts)",
        "",
        "| comparison | R | 95% CI |",
        "|---|---:|---|",
    ]
    for name, cells in result.get("paired_ci95", {}).items():
        for ratio, ci in cells.items():
            ci_txt = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci is not None else "n/a"
            lines.append(f"| {name} | {ratio} | {ci_txt} |")
    lines += ["", "## Train summary", ""]
    for arm, summary in result.get("train_summary", {}).items():
        lines.append(f"- `{arm}`: {json.dumps(summary, ensure_ascii=False)}")
    verdict = result.get("verdict", {})
    lines += [
        "",
        "## Verdict",
        "",
        f"- status: **{verdict.get('status')}**",
        f"- best ratio with >=90% recovery: {_fmt(verdict.get('best_ratio_ge90'))}",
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
        description="Exp B v5: learned hierarchical spherical merging vs uniform vs zero-train.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--ratios", default=DEFAULT_RATIOS)
    parser.add_argument("--min-cot-tokens", type=int, default=64)
    parser.add_argument("--max-cot-tokens", type=int, default=3072)
    parser.add_argument("--val-prompts", type=int, default=24)
    parser.add_argument("--train-prompts", type=int, default=80)
    parser.add_argument("--code-nll-tokens", type=int, default=64)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr-gate", type=float, default=1e-3)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--budget-weight", type=float, default=0.2)
    parser.add_argument("--gate-max-rounds", type=int, default=0)
    parser.add_argument("--gate-extra-rounds", type=int, default=None)
    parser.add_argument("--warm-start-gate-from-uniform", action="store_true")
    parser.add_argument("--val-every-epoch", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DORY_REPO)
    return parser


def resolve_gate_rounds(
    gate_max_rounds: int, gate_extra_rounds: int | None
) -> tuple[int, int]:
    """Resolve the gate round budget, never silently defaulting to zero slack.

    - explicit conflict (both positive) is an error;
    - ``None`` means "not given": 0 with ``--gate-max-rounds`` (it already
      controls the schedule) or 1 extra round otherwise;
    - an explicit ``0`` with ``gate_max_rounds == 0`` is honoured but warned,
      because ``gate_head`` then gets no slack and zero gradient.
    """
    max_rounds = int(gate_max_rounds)
    extra = None if gate_extra_rounds is None else int(gate_extra_rounds)
    if max_rounds > 0 and extra is not None and extra > 0:
        raise ValueError(
            "--gate-max-rounds and --gate-extra-rounds are mutually exclusive; "
            "set at most one of them"
        )
    if extra is None:
        extra = 0 if max_rounds > 0 else 1
    if max_rounds == 0 and extra == 0:
        print(
            "[warn] gate_max_rounds=0 and gate_extra_rounds=0: "
            "gate_head has zero slack and receives zero gradient",
            flush=True,
        )
    return max_rounds, extra


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    ratios = parse_ratios(ns.ratios)
    ns.gate_max_rounds, ns.gate_extra_rounds = resolve_gate_rounds(
        ns.gate_max_rounds, ns.gate_extra_rounds
    )
    if ns.mode == "dry-run":
        result = run_dry_run(
            ratios=ratios,
            seed=int(ns.seed),
            n_bootstrap=int(ns.bootstrap),
            gate_max_rounds=int(ns.gate_max_rounds),
            gate_extra_rounds=int(ns.gate_extra_rounds),
            warm_start_gate_from_uniform=bool(ns.warm_start_gate_from_uniform),
            val_every_epoch=bool(ns.val_every_epoch),
        )
        _emit(result, ns.output_dir)
        if ns.val_every_epoch and ns.output_dir is not None:
            _write_val_epoch_log(Path(ns.output_dir), result)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
