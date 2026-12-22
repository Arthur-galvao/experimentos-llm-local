#!/usr/bin/env python3
"""Exp B wave 10: real OOD ``pass@1`` Pareto validation of spherical CoT compression.

Question
--------
Does zero-train spherical CoT compression (``uniform_preserved`` + float32
center-of-mass RoPE) hold up on *real autoregressive* ``pass@1`` over
HumanEval+ (``n=164``) across a full Pareto grid -- BEFORE spending CU on
v8 KL self-distillation?

Two stages (``--mode run``)
--------------------------
1. **Phase-1 CoT generation** (vLLM, Base Dory L2): one CoT per problem with
   ``temperature=0.6``, ``top_p=0.95``, ``seed=42``, ``max_think_tokens=16000``
   (so nothing is silently truncated), stopping at ``</think>``.  Cached in
   ``phase1_cots.jsonl`` (``--resume`` skips cached ``task_id``s; ``--phase1-cots``
   reuses an existing file).  The vLLM engine is destroyed before stage 2.
2. **Phase-2 batched autoregressive code generation** (``lib/dory.py``, BF16):
   per problem the input block runs once on ``[head | cot | tail]``; every
   pending fraction compresses the CoT hidden states (``0.0`` = ``C0_full``,
   ``1.00`` = ``C8_drop_cot``, intermediate = ``uniform_preserved``), the
   batches are left-padded and decoded greedily through the recurrent block with
   the exact ``DoryModel.forward`` ``justnorm`` recurrence.  Each generated code
   is graded with the official EvalPlus grader (``lib/evals.py``).

Everything heavy (``torch``, ``vllm``, ``lib.*``) is imported lazily inside
``run_real``; ``--mode dry-run`` and the unit tests run on CPU with NumPy only.

Examples (repo root)
--------------------
    python scripts/eval_spherical_ood_pass1_pareto.py --mode dry-run
    python scripts/eval_spherical_ood_pass1_pareto.py --mode run --resume \
        --output-dir results/eval_out/wave10_ood_pass1_pareto
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DEFAULT_FRACTIONS = "0.0,0.20,0.40,0.50,0.60,0.70,0.75,1.00"

COND_FULL = "C0_full"
COND_DROP = "C8_drop_cot"

OUTPUT_JSON = "ood_pass1_pareto.json"
OUTPUT_MD = "ood_pass1_pareto.md"
EVAL_RECORDS = "eval_ood_pass1_records.jsonl"
PHASE1_COTS = "phase1_cots.jsonl"

EPS = 1e-12

# Pre-registered decision thresholds (fixed before seeing any number).
GO_GAP = 0.10
GO_ALPHA = 0.05
GO_FRACTION = 0.40
GO_RETENTION_PCT = 90.0
GO_DELTA_PP = -3.0
PARTIAL_RETENTION_LOW = 70.0
PARTIAL_RETENTION_HIGH = 90.0
PARTIAL_FRACTION = 0.20

THINK_CLOSE = "</think>"


# ---------------------------------------------------------------------------
# Fractions / keys
# ---------------------------------------------------------------------------
def parse_fractions(raw: str | Sequence[float]) -> tuple[float, ...]:
    """Parse ``"0.0,0.5,1.0"`` (or a sequence) into ordered unique floats in [0, 1]."""
    if isinstance(raw, str):
        values = [float(tok) for tok in raw.split(",") if tok.strip()]
    else:
        values = [float(v) for v in raw]
    out: list[float] = []
    for value in values:
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"fraction must be finite and in [0, 1], got {value!r}")
        if not any(abs(value - seen) < 1e-9 for seen in out):
            out.append(value)
    if not out:
        raise ValueError("no fractions given")
    return tuple(out)


def fraction_key(fraction: float) -> str:
    """Stable, lossless JSON key (``0.20 -> "0.2"``, ``0.75 -> "0.75"``)."""
    return f"{float(fraction):.6f}".rstrip("0").rstrip(".")


def same_fraction(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-9


# ---------------------------------------------------------------------------
# Compression: balanced blocks + spherical mean with preserved RoPE
# ---------------------------------------------------------------------------
def _to_numpy(vecs: Any) -> np.ndarray:
    """Accept a NumPy array or a torch tensor (detached to CPU float64)."""
    if isinstance(vecs, np.ndarray):
        return np.asarray(vecs, dtype=np.float64)
    if hasattr(vecs, "detach"):
        return vecs.detach().float().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(vecs, dtype=np.float64)


def balanced_blocks(length: int, slots: int) -> list[np.ndarray]:
    """``slots`` non-empty contiguous blocks covering ``range(length)`` in order.

    The first ``length % slots`` blocks hold one extra index, so every block
    size is ``floor(L / B)`` or ``ceil(L / B)`` and no block is ever empty.
    """
    length = int(length)
    slots = int(slots)
    if length <= 0:
        raise ValueError("length must be positive")
    if not 1 <= slots <= length:
        raise ValueError(f"slots must be in [1, {length}], got {slots}")
    base, rem = divmod(length, slots)
    sizes = [base + (1 if i < rem else 0) for i in range(slots)]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    return [np.arange(bounds[i], bounds[i + 1]) for i in range(slots)]


def uniform_preserved(
    cot: Any, slots: int, head_len: int = 0
) -> dict[str, Any]:
    """Spherical block mean with the block's span-center RoPE position preserved.

    Each block direction is the unit-norm mean of the block's unit rows, rescaled
    to the block's *median* row norm; its position is ``head_len + mean(indices)``
    in float64 (float32 on the RoPE side), so ``head < cot < tail`` stays strictly
    increasing.  ``slots >= L`` is the exact identity.
    """
    arr = _to_numpy(cot)
    length = int(arr.shape[0])
    slots = int(slots)
    if length <= 0:
        raise ValueError("cot must have at least one row")
    if slots < 1:
        raise ValueError(f"slots must be >= 1, got {slots}")
    head_len = int(head_len)
    if slots >= length:
        return {
            "vec": arr.copy(),
            "pos": float(head_len) + np.arange(length, dtype=np.float64),
            "slots": length,
            "eff_ratio": 1.0,
        }
    rho = np.linalg.norm(arr, axis=1)
    if np.any(rho < EPS):
        raise ValueError("cannot normalize a zero row")
    unit = arr / rho[:, None]
    blocks = balanced_blocks(length, slots)
    vecs = np.empty((slots, arr.shape[1]), dtype=np.float64)
    poss = np.empty(slots, dtype=np.float64)
    for b, idx in enumerate(blocks):
        direction = unit[idx].sum(axis=0)
        norm = float(np.linalg.norm(direction))
        if norm < EPS:  # exactly cancelling block: keep its first direction
            direction = unit[idx[0]].copy()
            norm = 1.0
        vecs[b] = direction / norm * float(np.median(rho[idx]))
        poss[b] = float(head_len) + float(idx.mean())
    return {
        "vec": vecs,
        "pos": poss,
        "slots": slots,
        "eff_ratio": float(length) / float(slots),
    }


def cot_slots(cot_len: int, fraction: float) -> int:
    """Kept CoT slots: ``0`` at ``f >= 1``, else ``min(L, max(1, round(L (1 - f))))``."""
    length = int(cot_len)
    if length <= 0:
        raise ValueError("cot_len must be positive")
    frac = float(fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if frac >= 1.0:
        return 0
    slots = round(length * (1.0 - frac))
    return max(1, min(length, slots))


def assemble_positions(
    head_len: int,
    cot_len: int,
    cot_pos: Any,
    tail_len: int,
) -> np.ndarray:
    """Full float ``position_ids``: head ``0..H-1``, CoT, tail at ``H+L .. S-1``."""
    head_len = int(head_len)
    cot_len = int(cot_len)
    tail_len = int(tail_len)
    cot_pos = np.asarray(cot_pos, dtype=np.float64).reshape(-1)
    if cot_pos.size:
        if float(cot_pos[0]) < head_len - 1e-9:
            raise ValueError("CoT positions must start at or after the head")
        if float(cot_pos[-1]) >= head_len + cot_len - 1e-9:
            raise ValueError("CoT positions must stay before the tail")
    positions = np.concatenate(
        [
            np.arange(head_len, dtype=np.float64),
            cot_pos,
            np.arange(
                head_len + cot_len,
                head_len + cot_len + tail_len,
                dtype=np.float64,
            ),
        ]
    )
    if positions.size > 1 and np.any(np.diff(positions) <= 0):
        raise ValueError("preserved positions must be strictly increasing")
    return positions


def empty_cot_plan(head_len: int, tail_len: int, dim: int = 0) -> dict[str, Any]:
    """Plan for an empty CoT: every fraction is ``[head | tail]`` with 0 slots."""
    return {
        "vec": np.empty((0, int(dim))),
        "pos": assemble_positions(head_len, 0, np.empty(0), tail_len),
        "slots": 0,
        "eff_ratio": math.inf,
    }


def plan_fraction(
    cot: Any,
    fraction: float,
    *,
    head_len: int,
    tail_len: int,
) -> dict[str, Any]:
    """One fraction's compressed CoT vectors and the full preserved position ids.

    ``f = 0`` keeps every CoT row untouched (exact ``C0`` identity), ``f >= 1``
    drops the CoT entirely (``C8``), and intermediate values use
    ``uniform_preserved``.  The tail always keeps its exact ``H+L .. S-1``
    positions, bit-identical to ``C0``.
    """
    arr = _to_numpy(cot)
    length = int(arr.shape[0])
    frac = float(fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if frac <= 0.0:
        vec = arr.copy()
        cot_pos = float(head_len) + np.arange(length, dtype=np.float64)
        slots = length
    elif frac >= 1.0:
        vec = np.empty((0, arr.shape[1]), dtype=np.float64)
        cot_pos = np.empty(0, dtype=np.float64)
        slots = 0
    else:
        slots = cot_slots(length, frac)
        comp = uniform_preserved(arr, slots, head_len=head_len)
        vec = comp["vec"]
        cot_pos = comp["pos"]
    pos = assemble_positions(head_len, length, cot_pos, tail_len)
    eff_ratio = float(length) / float(slots) if slots else math.inf
    return {"vec": vec, "pos": pos, "slots": slots, "eff_ratio": eff_ratio}


# ---------------------------------------------------------------------------
# Left padding for the batched decode
# ---------------------------------------------------------------------------
def left_pad_batch(
    hiddens: Sequence[Any], positions: Sequence[Any]
) -> dict[str, Any]:
    """Left-pad ``[(n_i, d) hidden, (n_i,) pos]`` to ``(B, S_max)``.

    Returns ``hidden`` (zeros on pad), ``pos`` (``0.0`` on pad) and ``mask``
    (``1`` valid, ``0`` pad) so the cache's first ``S_max - n_i`` slots are pads
    that attention masks out.  Works for NumPy arrays and torch tensors alike
    (dispatch on ``new_zeros``) without importing torch.
    """
    if len(hiddens) != len(positions):
        raise ValueError("hiddens and positions must have the same length")
    if not hiddens:
        raise ValueError("need at least one sequence to pad")
    seq_lens = [int(h.shape[0]) for h in hiddens]
    max_len = max(seq_lens)
    dim = int(hiddens[0].shape[1]) if len(hiddens[0].shape) > 1 else 0
    batch = len(hiddens)
    if hasattr(hiddens[0], "new_zeros"):
        hidden = hiddens[0].new_zeros((batch, max_len, dim))
        pos = positions[0].new_zeros((batch, max_len))
        mask = positions[0].new_zeros((batch, max_len))
    else:
        hidden = np.zeros((batch, max_len, dim), dtype=np.asarray(hiddens[0]).dtype)
        pos = np.zeros((batch, max_len), dtype=np.asarray(positions[0]).dtype)
        mask = np.zeros((batch, max_len), dtype=np.float64)
    for i, (h, p) in enumerate(zip(hiddens, positions)):
        n = int(h.shape[0])
        if n != int(p.shape[0]):
            raise ValueError(f"hidden/pos length mismatch at row {i}: {n} vs {p.shape[0]}")
        if n:
            hidden[i, max_len - n :] = h
            pos[i, max_len - n :] = p
            mask[i, max_len - n :] = 1
    return {
        "hidden": hidden,
        "pos": pos,
        "mask": mask,
        "seq_lens": seq_lens,
        "max_len": max_len,
    }


# ---------------------------------------------------------------------------
# Decode bookkeeping / micro-batching (pure NumPy, unit-tested on CPU)
# ---------------------------------------------------------------------------
MICRO_BATCH_BUDGET = 16384


def plan_micro_batches(
    lengths: Sequence[int], budget: int = MICRO_BATCH_BUDGET
) -> list[list[int]]:
    """Greedy micro-batches sorted by length so ``len(chunk) * max_len <= budget``.

    One sequence per chunk is always allowed (minimum 1), even if it alone
    exceeds the budget, so every index lands in exactly one chunk.
    """
    order = sorted(range(len(lengths)), key=lambda i: (int(lengths[i]), i))
    chunks: list[list[int]] = []
    current: list[int] = []
    for idx in order:
        candidate = current + [idx]
        max_len = max(int(lengths[j]) for j in candidate)
        if current and len(candidate) * max_len > int(budget):
            chunks.append(current)
            current = [idx]
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def build_in_attn_mask(
    head_len: int, cot_len: int, s_orig: int, step: int, batch: int
) -> np.ndarray:
    """``(batch, S_orig + step + 1)`` mask with the uncompressed CoT span zeroed.

    Positions ``[head_len : head_len + cot_len]`` are ``0`` (never attended by
    ``layers[:n_in]``), every head / tail / generated-code position is ``1``.
    """
    total = int(s_orig) + int(step) + 1
    mask = np.ones((int(batch), total), dtype=np.float64)
    mask[:, int(head_len) : int(head_len) + int(cot_len)] = 0.0
    return mask


def lane_code_truncated(
    finished: Sequence[bool], gen_lens: Sequence[int], max_code_tokens: int
) -> list[bool]:
    """Truncated only when the lane is still unfinished at the token budget."""
    return [
        bool((not bool(fin)) and int(n) >= int(max_code_tokens))
        for fin, n in zip(finished, gen_lens)
    ]


def active_lane_lengths(
    finished: Sequence[bool], gen_lens: Sequence[int]
) -> list[int]:
    """Advance ``gen_lens`` by one only for unfinished lanes (post-EOS isolation)."""
    return [int(n) + (0 if bool(fin) else 1) for fin, n in zip(finished, gen_lens)]


def feed_tokens(
    next_tokens: Sequence[int], finished: Sequence[bool], eos_id: int
) -> list[int]:
    """Clamp finished lanes to ``eos_id`` so they never feed invalid ids back."""
    return [
        int(eos_id) if bool(fin) else int(tok)
        for tok, fin in zip(next_tokens, finished)
    ]


# ---------------------------------------------------------------------------
# Statistics: exact McNemar, retention, cells
# ---------------------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> tuple[int, int, float]:
    """Exact two-sided McNemar p-value from discordant counts ``b`` and ``c``.

    ``p = min(1, 2 * sum_{k<=min(b,c)} C(n,k) 0.5^n)`` with ``n = b + c``;
    ``b + c == 0`` is ``p = 1.0`` (no evidence either way).
    """
    b = int(b)
    c = int(c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0")
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    p = min(1.0, 2.0 * tail * (0.5**n))
    return b, c, float(p)


def mcnemar_from_pairs(pairs: Sequence[tuple[bool, bool]]) -> tuple[int, int, float]:
    """``(b, c, p)`` from ``(base_pass, variant_pass)`` pairs."""
    b = sum(1 for base, var in pairs if base and not var)
    c = sum(1 for base, var in pairs if not base and var)
    return mcnemar_exact(b, c)


def delta_pp(pass_f: float | None, pass_c0: float | None) -> float | None:
    """Percentage-point delta of a fraction's pass@1 vs ``C0_full``."""
    if pass_f is None or pass_c0 is None:
        return None
    return 100.0 * (float(pass_f) - float(pass_c0))


def retention_pct(
    pass_f: float | None, pass_c0: float | None, pass_c8: float | None
) -> float | None:
    """``100 (pass_f - pass_c8) / (pass_c0 - pass_c8)``; undefined when the gap <= 0."""
    if pass_f is None or pass_c0 is None or pass_c8 is None:
        return None
    gap = float(pass_c0) - float(pass_c8)
    if gap <= 1e-12:
        return None
    return 100.0 * (float(pass_f) - float(pass_c8)) / gap


def _mean_or_none(values: Sequence[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def fraction_cell(
    records: Sequence[Mapping[str, Any]],
    fraction: float,
    *,
    c0_by_task: Mapping[str, bool],
    c8_by_task: Mapping[str, bool],
) -> dict[str, Any]:
    """Aggregate one fraction: pass@1, retention, flips and paired McNemar p-values."""
    recs = [r for r in records if same_fraction(r["fraction"], fraction)]
    n = len(recs)
    passed = sum(1 for r in recs if bool(r["passed"]))
    pass1 = (passed / n) if n else None
    c0_pass1 = _mean_or_none([1.0 if v else 0.0 for v in c0_by_task.values()])
    c8_pass1 = _mean_or_none([1.0 if v else 0.0 for v in c8_by_task.values()])

    def flip_counts(base: Mapping[str, bool]) -> tuple[int, int, float]:
        pairs = [
            (bool(base[str(r["task_id"])]), bool(r["passed"]))
            for r in recs
            if str(r["task_id"]) in base
        ]
        return mcnemar_from_pairs(pairs)

    b0, c0, p0 = flip_counts(c0_by_task)
    _b8, _c8, p8 = flip_counts(c8_by_task)
    return {
        "n": n,
        "passed": passed,
        "pass1": pass1,
        "delta_pp_vs_c0": delta_pp(pass1, c0_pass1),
        "retention_pct": retention_pct(pass1, c0_pass1, c8_pass1),
        "mean_cot_slots": _mean_or_none([r.get("slots") for r in recs]),
        "effective_ratio": _mean_or_none([r.get("eff_ratio") for r in recs]),
        "mean_code_tokens": _mean_or_none([r.get("n_code_tokens") for r in recs]),
        "code_truncated_rate": _mean_or_none(
            [1.0 if r.get("code_truncated") else 0.0 for r in recs if "code_truncated" in r]
        ),
        "flips_c0_pass_f_fail": b0,
        "flips_c0_fail_f_pass": c0,
        "mcnemar_p_vs_c0": p0,
        "mcnemar_p_vs_c8": p8,
    }


# ---------------------------------------------------------------------------
# Pre-registered verdict
# ---------------------------------------------------------------------------
def pre_registered_verdict(
    cells: Mapping[str, Mapping[str, Any]],
    *,
    c0_pass1: float | None,
    c8_pass1: float | None,
    c0_vs_c8_p: float | None,
) -> dict[str, Any]:
    """GO / PARTIAL / NO_GO exactly as pre-registered before the run."""
    eligible = [
        (float(key), float(cell["retention_pct"]))
        for key, cell in cells.items()
        if GO_FRACTION <= float(key) < 1.0 and cell.get("retention_pct") is not None
    ]
    best_f, best_ret = (None, None)
    if eligible:
        best_f, best_ret = max(eligible, key=lambda item: (item[1], item[0]))

    delta_ok = any(
        float(key) >= GO_FRACTION
        and float(key) < 1.0
        and cell.get("delta_pp_vs_c0") is not None
        and float(cell["delta_pp_vs_c0"]) >= GO_DELTA_PP
        and cell.get("mcnemar_p_vs_c0") is not None
        and float(cell["mcnemar_p_vs_c0"]) >= GO_ALPHA
        for key, cell in cells.items()
    )
    retention_ok = best_ret is not None and best_ret >= GO_RETENTION_PCT
    significant_gap = (
        c0_pass1 is not None
        and c8_pass1 is not None
        and c0_vs_c8_p is not None
        and float(c0_vs_c8_p) < GO_ALPHA
    )
    gap = (
        float(c0_pass1) - float(c8_pass1)
        if c0_pass1 is not None and c8_pass1 is not None
        else None
    )

    if gap is not None and gap >= GO_GAP and significant_gap and (retention_ok or delta_ok):
        status = "GO"
        reason = (
            f"C0-C8 gap {gap:+.3f} is significant (McNemar p={float(c0_vs_c8_p):.4f}) "
            f"and f={best_f} keeps {best_ret:.1f}% retention"
            if retention_ok
            else f"C0-C8 gap {gap:+.3f} is significant and some f>=0.4 "
            f"stays within {abs(GO_DELTA_PP):.0f} pp of C0 without significance"
        )
    elif gap is not None and gap > 0.0 and (
        (best_ret is not None and PARTIAL_RETENTION_LOW <= best_ret < PARTIAL_RETENTION_HIGH)
        or _retention_at(cells, PARTIAL_FRACTION) >= GO_RETENTION_PCT
    ):
        status = "PARTIAL"
        reason = (
            f"C0 beats C8 (+{gap:.3f}) but the best f>=0.4 retention is "
            f"{best_ret if best_ret is not None else float('nan'):.1f}% "
            f"(or f=0.2 reaches {_retention_at(cells, PARTIAL_FRACTION):.1f}%)"
        )
    else:
        status = "NO_GO"
        reason = (
            "C0-C8 gap is not significant or no f>=0.4 keeps enough retention "
            f"(gap={gap}, best f>=0.4 retention={best_ret})"
        )
    return {
        "status": status,
        "reason": reason,
        "c0_minus_c8": gap,
        "c0_vs_c8_mcnemar_p": c0_vs_c8_p,
        "best_fraction_ge40": best_f,
        "best_fraction_ge40_retention_pct": best_ret,
    }


def _retention_at(cells: Mapping[str, Mapping[str, Any]], fraction: float) -> float:
    cell = cells.get(fraction_key(fraction))
    if cell is None or cell.get("retention_pct") is None:
        return float("-inf")
    return float(cell["retention_pct"])


# ---------------------------------------------------------------------------
# Result assembly
# ---------------------------------------------------------------------------
def _phase1_summary(phase1: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    if not phase1:
        return {"n": 0, "mean_cot_tokens": None, "think_truncated_rate": None}
    rows = list(phase1.values())
    return {
        "n": len(rows),
        "mean_cot_tokens": _mean_or_none([r.get("n_cot_tokens") for r in rows]),
        "think_truncated_rate": _mean_or_none(
            [1.0 if r.get("think_truncated") else 0.0 for r in rows]
        ),
    }


def build_result(
    *,
    mode: str,
    model: str,
    fractions: Sequence[float],
    records: Sequence[Mapping[str, Any]],
    phase1: Mapping[str, Mapping[str, Any]] | None = None,
    n_loops: int = 2,
    config: Mapping[str, Any] | None = None,
    benchmark: str = "humaneval+",
) -> dict[str, Any]:
    """Assemble the exact ``ood_pass1_pareto.json`` schema (verdict included)."""
    fraction_list = [float(f) for f in fractions]
    c0_by_task = {
        str(r["task_id"]): bool(r["passed"])
        for r in records
        if same_fraction(r["fraction"], 0.0)
    }
    c8_by_task = {
        str(r["task_id"]): bool(r["passed"])
        for r in records
        if same_fraction(r["fraction"], 1.0)
    }
    cells = {
        fraction_key(f): fraction_cell(
            records, f, c0_by_task=c0_by_task, c8_by_task=c8_by_task
        )
        for f in fraction_list
    }
    c0_pass1 = _mean_or_none([1.0 if v else 0.0 for v in c0_by_task.values()])
    c8_pass1 = _mean_or_none([1.0 if v else 0.0 for v in c8_by_task.values()])
    c0_vs_c8_p = cells.get(fraction_key(0.0), {}).get("mcnemar_p_vs_c8")
    verdict = pre_registered_verdict(
        cells,
        c0_pass1=c0_pass1,
        c8_pass1=c8_pass1,
        c0_vs_c8_p=c0_vs_c8_p,
    )
    return {
        "mode": mode,
        "benchmark": benchmark,
        "model": model,
        "n_problems": len({str(r["task_id"]) for r in records}),
        "n_loops": int(n_loops),
        "fractions": fraction_list,
        "config": dict(config or {}),
        "phase1": _phase1_summary(phase1),
        "c0_full_pass1": c0_pass1,
        "c8_drop_cot_pass1": c8_pass1,
        "c0_minus_c8": (
            float(c0_pass1) - float(c8_pass1)
            if c0_pass1 is not None and c8_pass1 is not None
            else None
        ),
        "c0_vs_c8_mcnemar_p": c0_vs_c8_p,
        "per_fraction": cells,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# JSON / Markdown rendering
# ---------------------------------------------------------------------------
def json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars and non-finite floats (-> ``None``)."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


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
    """Concise summary table plus the pre-registered verdict."""
    lines = [
        "# Exp B wave 10 - OOD pass@1 Pareto validation",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- benchmark: `{result.get('benchmark')}` ({result.get('n_problems')} problems)",
        f"- model: `{result.get('model')}` | n_loops: {result.get('n_loops')}",
        f"- fractions: {result.get('fractions')}",
        (
            f"- phase-1 CoTs: {result.get('phase1', {}).get('n')} "
            f"(mean tokens {_fmt(result.get('phase1', {}).get('mean_cot_tokens'), '.1f')}, "
            f"truncated {_fmt(result.get('phase1', {}).get('think_truncated_rate'), '.3f')})"
        ),
        f"- C0 full pass@1: {_fmt(result.get('c0_full_pass1'))}",
        f"- C8 drop-CoT pass@1: {_fmt(result.get('c8_drop_cot_pass1'))}",
        (
            f"- C0 - C8: {_fmt(result.get('c0_minus_c8'), '+.4f')} "
            f"(McNemar p={_fmt(result.get('c0_vs_c8_mcnemar_p'), '.4f')})"
        ),
        "",
        "## Pareto grid",
        "",
        (
            "| f | pass@1 | delta pp vs C0 | retention % | eff. ratio | CoT slots "
            "| code tokens | truncated | b | c | McNemar p vs C0 | McNemar p vs C8 |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, cell in result.get("per_fraction", {}).items():
        lines.append(
            f"| {key} | {_fmt(cell.get('pass1'))} | "
            f"{_fmt(cell.get('delta_pp_vs_c0'), '+.2f')} | "
            f"{_fmt(cell.get('retention_pct'), '.1f')} | "
            f"{_fmt(cell.get('effective_ratio'), '.2f')} | "
            f"{_fmt(cell.get('mean_cot_slots'), '.2f')} | "
            f"{_fmt(cell.get('mean_code_tokens'), '.1f')} | "
            f"{_fmt(cell.get('code_truncated_rate'), '.3f')} | "
            f"{_fmt(cell.get('flips_c0_pass_f_fail'))} | "
            f"{_fmt(cell.get('flips_c0_fail_f_pass'))} | "
            f"{_fmt(cell.get('mcnemar_p_vs_c0'), '.4f')} | "
            f"{_fmt(cell.get('mcnemar_p_vs_c8'), '.4f')} |"
        )
    verdict = result.get("verdict", {})
    lines += [
        "",
        "## Verdict (pre-registered)",
        "",
        f"- status: **{verdict.get('status')}**",
        (
            f"- best f>=0.4: {_fmt(verdict.get('best_fraction_ge40'), '.2f')} "
            f"(retention {_fmt(verdict.get('best_fraction_ge40_retention_pct'), '.1f')}%)"
        ),
        f"- reason: {verdict.get('reason')}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSONL persistence (fsync per line) and resume
# ---------------------------------------------------------------------------
class JsonlWriter:
    """Append-only JSONL writer that fsyncs every line (crash-safe resume)."""

    def __init__(self, path: str | Path, mode: str = "a") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open(mode, encoding="utf-8")

    def append(self, record: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(json_safe(record), ensure_ascii=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.flush()
            try:
                os.fsync(self._fh.fileno())
            except OSError:  # pragma: no cover - closed pipe on exotic FS
                pass
            self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file (missing file -> empty list, blank lines skipped)."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def record_key(record: Mapping[str, Any]) -> str:
    """Resume key: ``task_id`` alone for phase-1 rows, ``task_id|f`` for phase-2."""
    task_id = str(record["task_id"])
    if "fraction" in record:
        return f"{task_id}|{fraction_key(record['fraction'])}"
    return task_id


def load_done_keys(path: str | Path) -> set[str]:
    """Set of ``record_key``s already persisted in a JSONL file."""
    return {record_key(row) for row in read_jsonl(path)}


def append_if_new(
    writer: JsonlWriter, done: set[str], record: Mapping[str, Any]
) -> bool:
    """Persist ``record`` unless its key is already done; update ``done``."""
    key = record_key(record)
    if key in done:
        return False
    writer.append(record)
    done.add(key)
    return True


def prepare_records_path(path: str | Path, resume: bool) -> Path:
    """Unlink an old records file unless resuming, so re-runs never duplicate rows."""
    p = Path(path)
    if not resume and p.exists():
        p.unlink()
    return p


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (CPU, NumPy only)
# ---------------------------------------------------------------------------
def run_dry_run(
    *,
    n_problems: int = 12,
    fractions: Sequence[float] | None = None,
    seed: int = 0,
    max_code_tokens: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic synthetic Pareto sweep exercising every CPU code path."""
    rng = np.random.default_rng(int(seed))
    fraction_list = parse_fractions(
        DEFAULT_FRACTIONS if fractions is None else fractions
    )
    if n_problems < 2:
        raise ValueError("need n_problems >= 2")
    phase1: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for i in range(int(n_problems)):
        task_id = f"HumanEval/{i}"
        cot_len = int(rng.integers(6, 25))
        head_len = int(rng.integers(3, 7))
        tail_len = 2
        cot = rng.normal(size=(cot_len, 8))
        p0 = float(rng.uniform(0.40, 0.95))
        p8 = p0 * float(rng.uniform(0.05, 0.35))
        # One latent score per problem keeps the synthetic pass sets nested, so
        # pass@1 is monotone non-increasing along the fraction grid.
        score = float(rng.random())
        phase1[task_id] = {
            "task_id": task_id,
            "prompt_text": f"prompt {i}",
            "cot_text": "synthetic chain of thought",
            "n_cot_tokens": cot_len,
            "think_truncated": False,
            "phase1_wall_s": 0.0,
        }
        for fraction in fraction_list:
            plan = plan_fraction(
                cot, fraction, head_len=head_len, tail_len=tail_len
            )
            if fraction <= 0.0:
                prob = p0
            elif fraction >= 1.0:
                prob = p8
            else:
                prob = p0 + (p8 - p0) * (float(fraction) ** 3.0)
            passed = bool(score < prob)
            n_code = int(rng.integers(8, max_code_tokens + 1))
            records.append(
                {
                    "task_id": task_id,
                    "fraction": float(fraction),
                    "passed": passed,
                    "error_type": None if passed else "wrong_answer",
                    "slots": int(plan["slots"]),
                    "cot_tokens": cot_len,
                    "eff_ratio": float(plan["eff_ratio"]),
                    "n_code_tokens": n_code,
                    "code_truncated": bool(n_code >= max_code_tokens),
                    "code": "def f():\n    pass\n",
                }
            )
    result = build_result(
        mode="dry-run",
        model="synthetic",
        fractions=fraction_list,
        records=records,
        phase1=phase1,
        n_loops=2,
        config={"seed": int(seed), "max_code_tokens": int(max_code_tokens)},
    )
    return result, records


# ---------------------------------------------------------------------------
# Real run helpers (all heavy imports stay inside run_real)
# ---------------------------------------------------------------------------
def _ensure_repo_on_path() -> None:
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def _grade(problem: Mapping[str, Any], candidate: str) -> tuple[bool, str | None]:
    """Official EvalPlus grading (problem ``grader`` when present)."""
    grader = problem.get("grader")
    if grader is not None:
        sb, _extra = grader(candidate, lambda _tid: None)
        return bool(sb.passed), sb.error_type
    _ensure_repo_on_path()
    from lib.sandbox import check_solution  # lazy

    sb = check_solution(
        candidate,
        test_code=problem.get("test_code"),
        entry_point=problem.get("entry_point"),
    )
    return bool(sb.passed), sb.error_type


def _repeat_loop_cache(cache: Any, repeats: int, torch: Any) -> Any:
    """Clone a batch-1 ``DoryLoopCache`` to batch ``repeats`` (KV tensors repeated)."""
    from lib.dory import DoryLoopCache

    new = DoryLoopCache(mode=cache.mode)
    for slot, (k, v) in cache._store.items():
        new._store[slot] = (
            k.repeat(repeats, 1, 1, 1),
            v.repeat(repeats, 1, 1, 1),
        )
    for slot, length in cache._slot_true_lens.items():
        new._slot_true_lens[slot] = int(length)
    new._seen_tokens = int(cache.seen_tokens)
    return new


def _official_sampling(model_name: str) -> dict[str, Any]:
    """Official Dory sampling (top_k / presence_penalty) for vLLM parity."""
    _ensure_repo_on_path()
    try:
        from lib.dory import official_sampling

        return dict(official_sampling(model_name))
    except Exception:  # noqa: BLE001 - CPU fallback keeps the Dory defaults
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0}


def _think_close_token_id(tokenizer: Any) -> int:
    """Resolve the ``</think>`` id with ``eval_ood_ablations_vllm``'s helper."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_ood_ablations_vllm import resolve_think_close_token_id  # lazy

    return int(resolve_think_close_token_id(tokenizer)[0])


def _build_vllm_engine(ns: argparse.Namespace) -> Any:
    _ensure_repo_on_path()
    try:
        from lib.gen import _get_or_create_vllm_engine, build_dory_hf_overrides

        return _get_or_create_vllm_engine(
            ns.model,
            n_loops=int(ns.n_loops),
            recurrent_kv_cache_mode="per_loop",
            hf_overrides=build_dory_hf_overrides(
                n_loops=int(ns.n_loops), recurrent_kv_cache_mode="per_loop"
            ),
            limit_mm_per_prompt=None,
            seed=int(ns.seed),
            max_model_len=int(ns.max_think_tokens) + 4096,
        )
    except ImportError:
        from vllm import LLM  # lazy

        return LLM(
            model=ns.model,
            trust_remote_code=True,
            dtype="bfloat16",
            seed=int(ns.seed),
            gpu_memory_utilization=0.90,
            hf_overrides={
                "n_recurrent_loops": int(ns.n_loops),
                "recurrent_kv_cache_mode": "per_loop",
            },
            max_model_len=int(ns.max_think_tokens) + 4096,
        )


def _destroy_engine(engine: Any, torch: Any) -> None:
    """Shut down vLLM and release its GPU memory before loading PyTorch Dory.

    Uses ``lib.gen._release_vllm_engine`` (fallback: the vLLM engine-core
    shutdown) and clears ``lib.gen._CACHED_VLLM_ENGINE`` so the next
    ``_get_or_create_vllm_engine`` cannot hand back a dead engine.
    """
    import gc

    released = False
    gen_mod = None
    try:
        import lib.gen as gen_mod  # lazy

        release = getattr(gen_mod, "_release_vllm_engine", None)
        if callable(release):
            release(engine)
            released = True
    except Exception:  # noqa: BLE001 - best effort teardown
        gen_mod = None
    if not released:
        try:
            engine.llm_engine.engine_core.shutdown()
            released = True
        except Exception:  # noqa: BLE001, S110 - versions of vLLM differ
            pass
    if gen_mod is not None:
        gen_mod._CACHED_VLLM_ENGINE = None  # type: ignore[attr-defined]
    del engine
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 - broken CUDA context is fine here
        pass


def _phase1_generate(
    ns: argparse.Namespace,
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    phase1_path: Path,
    torch: Any,
) -> dict[str, dict[str, Any]]:
    """Stage 1: cache one CoT per problem with vLLM (resumable, fsync per line)."""
    from lib.gen import THINK_CLOSE as GEN_THINK_CLOSE
    from lib.gen import format_chat_prompt

    cached = {str(r["task_id"]): r for r in read_jsonl(phase1_path)}
    # Cache semantics: an existing CoT is always reused (never duplicated);
    # --resume additionally reuses the phase-2 records file.
    pending = [p for p in problems if str(p["task_id"]) not in cached]
    if not pending:
        print(f"[phase1] all {len(cached)} CoTs cached in {phase1_path}", flush=True)
        return cached
    from vllm import SamplingParams  # lazy

    print(f"[phase1] generating {len(pending)}/{len(problems)} CoTs ...", flush=True)
    engine = _build_vllm_engine(ns)
    prompts = [
        format_chat_prompt(tokenizer, str(p["prompt"]), enable_thinking=True)
        for p in pending
    ]
    official = _official_sampling(ns.model)
    top_k = int(official.get("top_k", 0) or 0)
    think_close_id = _think_close_token_id(tokenizer)
    sp = SamplingParams(
        n=1,
        temperature=float(ns.temperature),
        top_p=float(ns.top_p),
        top_k=top_k if top_k > 0 else -1,
        presence_penalty=float(official.get("presence_penalty", 0.0) or 0.0),
        seed=int(ns.seed),
        max_tokens=int(ns.max_think_tokens),
        stop=[GEN_THINK_CLOSE],
        stop_token_ids=[think_close_id],
        skip_special_tokens=False,
    )
    start = time.perf_counter()
    chunk_size = max(1, int(getattr(ns, "phase1_chunk_size", 24) or 24))
    n_chunks = (len(pending) + chunk_size - 1) // chunk_size
    try:
        with JsonlWriter(phase1_path) as writer:
            for ci in range(n_chunks):
                lo = ci * chunk_size
                hi = min(len(pending), lo + chunk_size)
                c_probs = pending[lo:hi]
                c_prompts = prompts[lo:hi]
                c_start = time.perf_counter()
                outputs = engine.generate(c_prompts, sp)
                c_wall = time.perf_counter() - c_start
                per_sample = c_wall / max(1, len(c_probs))
                for problem, prompt, out in zip(c_probs, c_prompts, outputs):
                    sample = out.outputs[0]
                    cot_text = str(sample.text)
                    if THINK_CLOSE in cot_text:  # defensive: never keep the marker
                        cot_text = cot_text.split(THINK_CLOSE, 1)[0]
                    truncated = getattr(sample, "finish_reason", "length") == "length"
                    cot_ids = _encode(tokenizer, cot_text)
                    record = {
                        "task_id": str(problem["task_id"]),
                        "prompt_text": prompt,
                        "cot_text": cot_text,
                        "n_cot_tokens": len(cot_ids),
                        "think_truncated": bool(truncated),
                        "phase1_wall_s": round(float(per_sample), 4),
                    }
                    writer.append(record)
                    cached[str(problem["task_id"])] = record
                print(
                    f"[phase1] chunk {ci + 1}/{n_chunks} ({len(cached)}/{len(problems)} cached) in {c_wall:.1f}s",
                    flush=True,
                )
    finally:
        _destroy_engine(engine, torch)
    wall = time.perf_counter() - start
    print(f"[phase1] done in {wall:.1f}s -> {phase1_path}", flush=True)
    return cached


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Two-stage real OOD pass@1 Pareto validation on HumanEval+."""
    # Spawned vLLM workers avoid fork-after-CUDA deadlocks; must precede torch.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    import torch  # lazy: dry-run and tests never need torch

    _ensure_repo_on_path()
    import lib.dory as dory_mod  # lazy: _causal_mask cache eviction
    from lib.dory import (  # lazy
        DoryLoopCache,
        justnorm,
        load_dory,
        load_dory_tokenizer,
    )
    from lib.evals import _load_evalplus_problems  # lazy
    from lib.gen import THINK_CLOSE  # lazy

    fractions = parse_fractions(ns.fractions)
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(ns.seed))

    tokenizer = load_dory_tokenizer(ns.model)
    problems = _load_evalplus_problems("humaneval+")  # HumanEval+ (n=164)
    if not problems:
        raise SystemExit("[ood] no HumanEval+ problems loaded")

    phase1_path = (
        Path(ns.phase1_cots) if ns.phase1_cots else output_dir / PHASE1_COTS
    )
    if not ns.phase1_cots and not ns.resume and phase1_path.exists():
        phase1_path.unlink()
    phase1 = _phase1_generate(ns, problems, tokenizer, phase1_path, torch)

    records_path = prepare_records_path(output_dir / EVAL_RECORDS, bool(ns.resume))
    done = load_done_keys(records_path) if ns.resume else set()

    model, _ = load_dory(
        ns.model,
        n_loops=int(ns.n_loops),
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    backbone = model.model
    device = next(model.parameters()).device
    config = backbone.config
    n_in = int(config.n_input_layers)
    n_rec = int(config.n_recurrent_layers)
    n_loops = int(ns.n_loops)
    embed = backbone.embeddings
    eos_ids: set[int] = set()
    for eos in (tokenizer.eos_token_id,):
        if eos is not None:
            eos_ids.add(int(eos))
    for token in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = int(tokenizer.convert_tokens_to_ids(token))
        except (TypeError, ValueError):
            continue
        unk = getattr(tokenizer, "unk_token_id", None)
        if tid >= 0 and (unk is None or tid != int(unk)):
            eos_ids.add(tid)
    tail_ids = _encode(tokenizer, THINK_CLOSE + "\n")

    writer = JsonlWriter(records_path)
    try:
        for p_idx, problem in enumerate(problems):
            task_id = str(problem["task_id"])
            pending = [f for f in fractions if record_key({"task_id": task_id, "fraction": f}) not in done]
            if not pending:
                continue
            phase1_row = phase1.get(task_id)
            if phase1_row is None:
                raise SystemExit(f"[ood] missing phase-1 CoT for {task_id}")
            prompt_text = str(phase1_row["prompt_text"])
            head_ids = _encode(tokenizer, prompt_text)
            cot_ids = _encode(tokenizer, str(phase1_row["cot_text"]))
            head_len, cot_len, tail_len = len(head_ids), len(cot_ids), len(tail_ids)
            s_orig = head_len + cot_len + tail_len
            if cot_len == 0:
                # No CoT to compress: evaluate every fraction cleanly as [head | tail]
                # (slots=0) so n_problems stays exact instead of silently dropping it.
                print(
                    f"[ood] {task_id}: empty CoT, evaluating [head | tail] for every fraction",
                    flush=True,
                )

            input_ids = torch.tensor(
                [head_ids + cot_ids + tail_ids], device=device, dtype=torch.long
            )
            pos_in = torch.arange(
                s_orig, device=device, dtype=torch.float32
            ).unsqueeze(0)
            in_cache = DoryLoopCache(mode="per_loop")
            with torch.inference_mode():
                hidden = embed(input_ids)
                for layer in backbone.layers[:n_in]:
                    hidden = layer(hidden, pos_in, in_cache, 0, True, 0, None)
                h_in = hidden
                in_cache.seen_tokens = s_orig

            head_h = h_in[0, :head_len]
            cot_h = h_in[0, head_len : head_len + cot_len]
            tail_h = h_in[0, head_len + cot_len :]
            cot_np = cot_h.float().cpu().numpy()

            # [head | tail] prefill: the C8 arm (and empty CoTs) must never put a
            # single CoT KV entry in its input cache.
            if cot_len > 0 and any(f >= 1.0 for f in pending):
                drop_ids = torch.tensor(
                    [head_ids + tail_ids], device=device, dtype=torch.long
                )
                drop_pos = torch.tensor(
                    [list(range(head_len)) + list(range(head_len + cot_len, s_orig))],
                    device=device,
                    dtype=torch.float32,
                )
                in_cache_drop = DoryLoopCache(mode="per_loop")
                with torch.inference_mode():
                    hidden = embed(drop_ids)
                    for layer in backbone.layers[:n_in]:
                        hidden = layer(hidden, drop_pos, in_cache_drop, 0, True, 0, None)
                    h_drop = hidden
                    in_cache_drop.seen_tokens = head_len + tail_len
                head_h_drop = h_drop[0, :head_len]
                tail_h_drop = h_drop[0, head_len:]
            else:
                in_cache_drop = in_cache
                head_h_drop = head_h
                tail_h_drop = tail_h

            plans: dict[float, dict[str, Any]] = {}
            for fraction in pending:
                if cot_len == 0:
                    plans[fraction] = empty_cot_plan(
                        head_len,
                        tail_len,
                        cot_np.shape[-1] if cot_np.ndim == 2 else 0,
                    )
                else:
                    plans[fraction] = plan_fraction(
                        cot_np, fraction, head_len=head_len, tail_len=tail_len
                    )

            groups: list[tuple[str, list[float]]] = []
            if cot_len == 0:
                groups.append(("drop", list(pending)))
            else:
                full = [f for f in pending if f <= 0.0]
                mid = [f for f in pending if 0.0 < f < 1.0]
                drop = [f for f in pending if f >= 1.0]
                # mid first: it reuses in_cache via _repeat_loop_cache, so the
                # final C0 arm can consume in_cache in place without a copy.
                if mid:
                    groups.append(("mid", mid))
                if full:
                    groups.append(("full", full))
                if drop:
                    groups.append(("drop", drop))

            for kind, group_fractions in groups:
                if kind == "mid":
                    lengths = [
                        head_len + int(plans[f]["slots"]) + tail_len
                        for f in group_fractions
                    ]
                    index_chunks = plan_micro_batches(lengths)
                else:
                    index_chunks = [[i] for i in range(len(group_fractions))]
                single_chunk = len(index_chunks) == 1
                for chunk_idx in index_chunks:
                    chunk_fractions = [group_fractions[i] for i in chunk_idx]
                    hiddens: list[Any] = []
                    poss: list[Any] = []
                    for fraction in chunk_fractions:
                        plan = plans[fraction]
                        if kind == "drop":
                            seq = torch.cat([head_h_drop, tail_h_drop], dim=0)
                        else:
                            vec = torch.as_tensor(
                                plan["vec"], dtype=h_in.dtype, device=device
                            )
                            seq = torch.cat([head_h, vec, tail_h], dim=0)
                        hiddens.append(seq)
                        poss.append(
                            torch.as_tensor(
                                plan["pos"], dtype=torch.float32, device=device
                            )
                        )
                    batch = left_pad_batch(hiddens, poss)
                    hidden_b = batch["hidden"]
                    pos_b = batch["pos"]
                    mask_b = batch["mask"]
                    batch_size = int(hidden_b.shape[0])
                    s_max = int(batch["max_len"])
                    # B=1 has zero padding waste: no mask at all.
                    attn_mask = mask_b if batch_size > 1 else None

                    rec_cache = DoryLoopCache(mode="per_loop")
                    with torch.inference_mode():
                        input_h = hidden_b
                        state = input_h
                        for loop_idx in range(n_loops):
                            is_last = loop_idx == n_loops - 1
                            h = justnorm(state.float() + input_h.float()).to(state.dtype)
                            for layer in backbone.layers[n_in : n_in + n_rec]:
                                h = layer(
                                    h, pos_b, rec_cache, loop_idx, is_last, 0, attn_mask
                                )
                            state = justnorm(h)
                            h = state
                        for layer in backbone.layers[n_in + n_rec :]:
                            h = layer(h, pos_b, rec_cache, 0, True, 0, attn_mask)
                        rec_cache.seen_tokens = s_max
                        logits = model.lm_head(h[:, -1:, :])

                    if kind == "drop":
                        in_base = in_cache_drop
                        in_base_len = head_len + tail_len
                    else:
                        in_base = in_cache
                        in_base_len = s_orig
                    if single_chunk and batch_size == 1 and kind in ("full", "drop"):
                        decode_cache = in_base
                    else:
                        decode_cache = _repeat_loop_cache(in_base, batch_size, torch)
                    next_tokens = logits[:, -1, :].argmax(dim=-1)
                    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    generated = torch.zeros(
                        (batch_size, int(ns.max_code_tokens)),
                        dtype=torch.long,
                        device=device,
                    )
                    gen_lens = torch.zeros(batch_size, dtype=torch.long, device=device)
                    eos_id = min(eos_ids) if eos_ids else 0
                    for step in range(int(ns.max_code_tokens)):
                        active = ~finished
                        generated[active, step] = next_tokens[active]
                        gen_lens += active.long()
                        if eos_ids:
                            for eos in eos_ids:
                                finished |= (next_tokens == eos) & active
                        if bool(finished.all()) or step + 1 >= int(ns.max_code_tokens):
                            break
                        # Finished lanes re-feed EOS, never their post-EOS garbage.
                        feed = torch.where(
                            active,
                            next_tokens,
                            torch.full_like(next_tokens, int(eos_id)),
                        )
                        pos_step = torch.full(
                            (batch_size, 1),
                            float(s_orig + step),
                            device=device,
                            dtype=torch.float32,
                        )
                        token_emb = embed(feed.unsqueeze(1))
                        mask_b = torch.cat(
                            [
                                mask_b,
                                torch.ones(
                                    (batch_size, 1),
                                    device=device,
                                    dtype=mask_b.dtype,
                                ),
                            ],
                            dim=1,
                        )
                        step_mask = mask_b if batch_size > 1 else None
                        in_attn_mask = None
                        if kind == "mid":
                            # Zero the uncompressed CoT span: layers[:n_in] see
                            # only head, tail and generated code, so 100% of the
                            # CoT signal comes from the compressed rec_cache.
                            in_attn_mask = torch.as_tensor(
                                build_in_attn_mask(
                                    head_len, cot_len, s_orig, step, batch_size
                                ),
                                dtype=torch.float32,
                                device=device,
                            )
                        with torch.inference_mode():
                            h = token_emb
                            for layer in backbone.layers[:n_in]:
                                h = layer(
                                    h,
                                    pos_step,
                                    decode_cache,
                                    0,
                                    True,
                                    in_base_len + step,
                                    in_attn_mask,
                                )
                            input_h = h
                            state = input_h
                            for loop_idx in range(n_loops):
                                is_last = loop_idx == n_loops - 1
                                h = justnorm(
                                    state.float() + input_h.float()
                                ).to(state.dtype)
                                for layer in backbone.layers[n_in : n_in + n_rec]:
                                    h = layer(
                                        h,
                                        pos_step,
                                        rec_cache,
                                        loop_idx,
                                        is_last,
                                        s_max + step,
                                        step_mask,
                                    )
                                state = justnorm(h)
                                h = state
                            for layer in backbone.layers[n_in + n_rec :]:
                                h = layer(
                                    h, pos_step, rec_cache, 0, True, s_max + step, step_mask
                                )
                            logits = model.lm_head(h)
                        next_tokens = logits[:, -1, :].argmax(dim=-1)
                        decode_cache.seen_tokens = in_base_len + step + 1
                        rec_cache.seen_tokens = s_max + step + 1

                    truncated_flags = lane_code_truncated(
                        finished.tolist(),
                        gen_lens.tolist(),
                        int(ns.max_code_tokens),
                    )
                    for row, fraction in enumerate(chunk_fractions):
                        token_ids = generated[row, : int(gen_lens[row])].tolist()
                        # EvalPlus extracts the code itself (extract_python_code).
                        candidate = tokenizer.decode(
                            token_ids, skip_special_tokens=True
                        )
                        passed, error_type = _grade(problem, candidate)
                        plan = plans[fraction]
                        record = {
                            "task_id": task_id,
                            "fraction": float(fraction),
                            "passed": bool(passed),
                            "error_type": error_type,
                            "slots": int(plan["slots"]),
                            "cot_tokens": cot_len,
                            "eff_ratio": (
                                float(plan["eff_ratio"])
                                if math.isfinite(float(plan["eff_ratio"]))
                                else None
                            ),
                            "n_code_tokens": int(gen_lens[row]),
                            "code_truncated": bool(truncated_flags[row]),
                            "think_truncated": bool(phase1_row.get("think_truncated")),
                            "code": candidate,
                        }
                        append_if_new(writer, done, record)
                        print(
                            f"[ood] {task_id} f={fraction:g} passed={int(passed)} "
                            f"slots={record['slots']} code_tokens={record['n_code_tokens']}",
                            flush=True,
                        )
                    del decode_cache, rec_cache, hidden_b, h, logits
                    del generated, gen_lens, finished, next_tokens, pos_b, mask_b

            del in_cache, in_cache_drop
            del h_in, cot_h, head_h, tail_h, head_h_drop, tail_h_drop
            # Large [1, 1, S, S] GPU masks must never stay pinned in the LRU cache.
            dory_mod._causal_mask.cache_clear()
            if p_idx % 8 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        writer.close()

    records = read_jsonl(records_path)
    return build_result(
        mode="run",
        model=ns.model,
        fractions=fractions,
        records=records,
        phase1=phase1,
        n_loops=int(ns.n_loops),
        config={
            "temperature": float(ns.temperature),
            "top_p": float(ns.top_p),
            "seed": int(ns.seed),
            "max_think_tokens": int(ns.max_think_tokens),
            "max_code_tokens": int(ns.max_code_tokens),
            "phase1_cots": str(phase1_path),
            "records": str(records_path),
            "decode": "greedy (T=0)",
        },
    )


# ---------------------------------------------------------------------------
# Emission and CLI
# ---------------------------------------------------------------------------
def _emit(
    result: Mapping[str, Any],
    output_dir: Path | None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    safe = json_safe(result)
    text = json.dumps(safe, indent=2, ensure_ascii=False)
    markdown = render_markdown(safe)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / OUTPUT_JSON).write_text(text + "\n", encoding="utf-8")
        (output_dir / OUTPUT_MD).write_text(markdown + "\n", encoding="utf-8")
        if records is not None:
            path = prepare_records_path(output_dir / EVAL_RECORDS, resume=False)
            with JsonlWriter(path, mode="w") as writer:
                for record in records:
                    writer.append(record)
        print(f"wrote {output_dir / OUTPUT_JSON} and {output_dir / OUTPUT_MD}")
    else:
        print(text)
    verdict = safe.get("verdict", {})
    print(f"\nVERDICT: {verdict.get('status')} - {verdict.get('reason')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Exp B wave 10: real OOD pass@1 Pareto validation of spherical CoT "
            "compression on HumanEval+ (two-stage, frozen Dory L2)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--model", default=DORY_REPO)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument("--fractions", default=DEFAULT_FRACTIONS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/eval_out/wave10_ood_pass1_pareto"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--phase1-cots",
        default=None,
        help="existing phase1_cots.jsonl to reuse (default: <output-dir>/phase1_cots.jsonl)",
    )
    parser.add_argument(
        "--phase1-chunk-size",
        type=int,
        default=24,
        help="prompts per vLLM generate() chunk in Stage 1 (fsynced to phase1_cots.jsonl after each chunk)",
    )
    parser.add_argument("--max-think-tokens", type=int, default=16000)
    parser.add_argument("--max-code-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.mode == "dry-run":
        result, records = run_dry_run(
            fractions=parse_fractions(ns.fractions), seed=int(ns.seed)
        )
        _emit(result, Path(ns.output_dir), records)
        return 0
    result = run_real(ns)
    _emit(result, Path(ns.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
