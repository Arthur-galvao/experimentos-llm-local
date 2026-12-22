#!/usr/bin/env python3
"""Exp B v7: zero-train iterative greedy cosine-merge limit sweep (10% .. 93.75%).

Frozen Dory: ``0`` training, ``0`` LoRA, ``0%`` benchmaxx.  Every arm is a pure
inference-time physical collapse of the CoT states to the *same* slot count

    B(f) = min(L, max(1, L - round(f * L)))

so the four arms differ only in *which* tokens survive and *how* they are fused:

``greedy_cosine_mass``
    Iterative mass-weighted spherical merge (the main hypothesis).  A max-heap
    over adjacent pairs always merges the most cosine-redundant neighbours:
    ``unit = normalize(m_i u_i + m_j u_j)``, ``rho = (m_i r_i + m_j r_j) / m``,
    ``pos = (m_i p_i + m_j p_j) / m`` (mass-weighted span center).  Because only
    adjacent spans merge, the preserved positions stay strictly increasing --
    and ``DoryRotaryEmbedding`` natively accepts them as float ``position_ids``.

``greedy_cosine_drop``
    The crucial ablation: identical greedy order, but the redundant neighbour is
    *dropped* instead of averaged (the heavier cluster survives verbatim).

``uniform_preserved``
    ``B`` contiguous equal-size blocks, spherical block mean, RoPE preserved.

``uniform_renumbered``
    Same block vectors, but positions renumbered to ``arange`` (RoPE ablation).

Conventions (fixed val-first split, prompt preparation, JSONL persistence,
Dory recurrence) are imported verbatim from ``train_eval_spherical_pareto_v6`` so
``C0_full`` and ``C8_drop_cot`` are bit-comparable on the exact same 40 prompts.

Modes
-----
``--mode dry-run``  synthetic CPU pipeline (stdlib + NumPy, never imports torch)
``--mode run``      lazy ``import torch``; Dory via ``lib.dory.load_dory``

Examples (from the repo root)
----------------------------
    python scripts/eval_spherical_greedy_limit_v7.py --mode dry-run
    python scripts/eval_spherical_greedy_limit_v7.py --mode run \
        --output-dir results/eval_out/wave9_spherical_limit_v7 --resume
"""

from __future__ import annotations

import argparse
import heapq
import importlib.util
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V6_MODULE_NAME = "train_eval_spherical_pareto_v6"
V6_SCRIPT = Path(__file__).resolve().parent / "train_eval_spherical_pareto_v6.py"

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DEFAULT_DATA = ROOT / "data" / "f1a" / "short_cot_sft_339.jsonl"
DEFAULT_FRACTIONS = (
    "0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.75,0.80,0.875,0.9375"
)

ARM_GREEDY_MASS = "greedy_cosine_mass"
ARM_GREEDY_DROP = "greedy_cosine_drop"
ARM_UNIFORM_PRESERVED = "uniform_preserved"
ARM_UNIFORM_RENUMBERED = "uniform_renumbered"
ARMS: tuple[str, ...] = (
    ARM_GREEDY_MASS,
    ARM_GREEDY_DROP,
    ARM_UNIFORM_PRESERVED,
    ARM_UNIFORM_RENUMBERED,
)

COND_FULL = "C0_full"
COND_DROP = "C8_drop_cot"

OUTPUT_JSON = "limit_v7.json"
OUTPUT_MD = "limit_v7.md"
EVAL_RECORDS = "eval_records.jsonl"

EPS = 1e-12
KNEE_THRESHOLDS: tuple[float, ...] = (99.0, 97.0, 95.0, 90.0, 80.0)
GO_FRACTION = 0.50
GO_RECOVERY_PCT = 90.0
PARTIAL_RECOVERY_PCT = 50.0

COMPARISONS: dict[str, tuple[str, str]] = {
    "greedy_mass_minus_uniform_pres": (ARM_GREEDY_MASS, ARM_UNIFORM_PRESERVED),
    "greedy_mass_minus_greedy_drop": (ARM_GREEDY_MASS, ARM_GREEDY_DROP),
    "uniform_pres_minus_uniform_renum": (
        ARM_UNIFORM_PRESERVED,
        ARM_UNIFORM_RENUMBERED,
    ),
    "greedy_drop_minus_uniform_pres": (ARM_GREEDY_DROP, ARM_UNIFORM_PRESERVED),
}


def load_v6() -> Any:
    """Load ``train_eval_spherical_pareto_v6`` from this directory exactly once."""
    if V6_MODULE_NAME in sys.modules:
        return sys.modules[V6_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(V6_MODULE_NAME, V6_SCRIPT)
    if spec is None or spec.loader is None:  # pragma: no cover - broken checkout
        raise ImportError(f"cannot load {V6_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[V6_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Slot budget (pushed to the limit: 10% -> 93.75% removed)
# ---------------------------------------------------------------------------
def target_slots(cot_len: int, fraction: float) -> int:
    """Target slots ``B = min(L, max(1, L - round(f * L)))`` (always ``1 <= B <= L``)."""
    length = int(cot_len)
    if length <= 0:
        raise ValueError("cot_len must be positive")
    frac = float(fraction)
    if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    slots = length - round(frac * length)
    return max(1, min(length, slots))


def slots_table(cot_len: int, fractions: Sequence[float]) -> dict[float, int]:
    """``f -> B`` for every fraction (multiple fractions may share a slot count)."""
    return {float(f): target_slots(cot_len, f) for f in fractions}


# ---------------------------------------------------------------------------
# Input normalisation and elementary geometry
# ---------------------------------------------------------------------------
def _to_numpy(vecs: Any) -> np.ndarray:
    """Accept a NumPy array or a torch tensor (detached to CPU float64)."""
    if isinstance(vecs, np.ndarray):
        return np.asarray(vecs, dtype=np.float64)
    if hasattr(vecs, "detach"):
        return vecs.detach().float().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(vecs, dtype=np.float64)


def _matrix(vecs: Any) -> np.ndarray:
    """Validated ``(n, d)`` float64 matrix (reuses v6's checks)."""
    return load_v6()._as_matrix(_to_numpy(vecs))


def _unit_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit rows plus their norms (raises on a zero row)."""
    rho = np.linalg.norm(arr, axis=1)
    if np.any(rho < EPS):
        raise ValueError("cannot normalize a zero row")
    return arr / rho[:, None], rho


# ---------------------------------------------------------------------------
# Greedy cosine selection: O(L log L) heap, one pass snapshots every B
# ---------------------------------------------------------------------------
def greedy_snapshots(
    cot: Any,
    slot_targets: Sequence[int],
    *,
    mode: str = "mass",
) -> dict[int, dict[str, Any]]:
    """Iteratively merge adjacent CoT clusters; snapshot at every target slot count.

    ``mode="mass"`` merges on the hypersphere with mass weights; ``mode="drop"``
    keeps the heavier neighbour verbatim.  Both use the same rule: at each step
    merge the alive adjacent pair with the highest ``cos(unit_i, unit_j)``,
    ties broken by the smaller left index.  The heap is lazily invalidated by
    per-node version counters, so the whole ``L -> 1`` run is ``O(L log L)``
    (times the vector dimension) and every target is captured in one pass.
    """
    if mode not in ("mass", "drop"):
        raise ValueError("mode must be 'mass' or 'drop'")
    arr = _matrix(cot)
    length = int(arr.shape[0])
    targets = sorted({int(b) for b in slot_targets})
    if not targets:
        return {}
    if any(b < 1 or b > length for b in targets):
        raise ValueError(f"slot targets must be in [1, {length}]")

    vec = arr.copy()
    unit_v, rho = _unit_rows(vec)
    mass = np.ones(length, dtype=np.float64)
    pos = np.arange(length, dtype=np.float64)
    prev = np.arange(-1, length - 1, dtype=np.int64)
    nxt = np.arange(1, length + 1, dtype=np.int64)
    nxt[-1] = -1
    alive = np.ones(length, dtype=bool)
    version = np.zeros(length, dtype=np.int64)
    heap: list[tuple[float, int, int, int, int]] = []

    def cosine(i: int, j: int) -> float:
        return float(np.clip(unit_v[i] @ unit_v[j], -1.0, 1.0))

    def push(left: int, right: int) -> None:
        if (
            left >= 0
            and right >= 0
            and alive[left]
            and alive[right]
            and int(nxt[left]) == right
        ):
            heapq.heappush(
                heap,
                (
                    -cosine(left, right),
                    int(left),
                    int(right),
                    int(version[left]),
                    int(version[right]),
                ),
            )

    for i in range(length - 1):
        push(i, i + 1)

    wanted = sorted(targets, reverse=True)
    snaps: dict[int, dict[str, Any]] = {}
    count = length
    min_cos = float("nan")

    def snapshot() -> dict[str, Any]:
        idx = np.flatnonzero(alive)
        return {
            "vec": vec[idx].copy(),
            "pos": pos[idx].copy(),
            "mass": mass[idx].copy(),
            "min_merged_cos": float(min_cos),
        }

    cursor = 0
    while cursor < len(wanted) and wanted[cursor] == count:
        snaps[count] = snapshot()
        cursor += 1
    while count > 1 and cursor < len(wanted):
        entry: tuple[float, int, int] | None = None
        while heap:
            neg_cos, i, j, v_i, v_j = heapq.heappop(heap)
            if (
                alive[i]
                and alive[j]
                and int(nxt[i]) == j
                and int(prev[j]) == i
                and int(version[i]) == v_i
                and int(version[j]) == v_j
            ):
                entry = (float(-neg_cos), int(i), int(j))
                break
        if entry is None:  # pragma: no cover - the linked list is always connected
            raise RuntimeError("greedy heap exhausted with live clusters remaining")
        pair_cos, i, j = entry
        min_cos = pair_cos if not math.isfinite(min_cos) else min(min_cos, pair_cos)
        total = float(mass[i] + mass[j])
        if mode == "mass":
            direction = mass[i] * unit_v[i] + mass[j] * unit_v[j]
            norm = float(np.linalg.norm(direction))
            if norm < EPS:  # exactly antipodal equal-mass pair: keep the left one
                direction = unit_v[i].copy()
                norm = 1.0
            unit_v[i] = direction / norm
            rho[i] = (mass[i] * rho[i] + mass[j] * rho[j]) / total
            vec[i] = unit_v[i] * rho[i]
            pos[i] = (mass[i] * pos[i] + mass[j] * pos[j]) / total
        else:  # drop: survivor keeps its vector/position verbatim (tie: left)
            keep = i if mass[i] >= mass[j] else j
            if keep != i:
                unit_v[i] = unit_v[j].copy()
                rho[i] = rho[j]
                vec[i] = vec[j].copy()
                pos[i] = pos[j]
        mass[i] = total
        alive[j] = False
        right = int(nxt[j])
        left = int(prev[i])
        nxt[i] = right
        if right >= 0:
            prev[right] = i
        # Only the two merged endpoints change; their old heap entries die and
        # the two new adjacent pairs are re-pushed below.  Neighbours keep their
        # versions so their *other* pair entries stay valid.
        version[i] += 1
        version[j] += 1
        count -= 1
        push(left, i)
        push(i, right)
        while cursor < len(wanted) and wanted[cursor] == count:
            snaps[count] = snapshot()
            cursor += 1
    if cursor < len(wanted):  # pragma: no cover - targets are clamped to >= 1
        raise RuntimeError("greedy pass ended before every target slot count")
    return snaps


# ---------------------------------------------------------------------------
# Uniform contiguous blocks (fair control)
# ---------------------------------------------------------------------------
def uniform_block_indices(length: int, slots: int) -> list[np.ndarray]:
    """``slots`` non-empty contiguous blocks (first ``L % B`` blocks one longer)."""
    length = int(length)
    slots = int(slots)
    if length <= 0:
        raise ValueError("length must be positive")
    if not 1 <= slots <= length:
        raise ValueError(f"slots must be in [1, {length}]")
    base, rem = divmod(length, slots)
    sizes = [base + (1 if i < rem else 0) for i in range(slots)]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    return [np.arange(bounds[i], bounds[i + 1]) for i in range(slots)]


def uniform_compress(cot: Any, slots: int, head_len: int = 0) -> dict[str, Any]:
    """Spherical block mean with its preserved span-center position."""
    arr = _matrix(cot)
    length = int(arr.shape[0])
    unit_v, rho = _unit_rows(arr)
    blocks = uniform_block_indices(length, slots)
    vecs = np.empty((slots, arr.shape[1]), dtype=np.float64)
    poss = np.empty(slots, dtype=np.float64)
    for b, idx in enumerate(blocks):
        direction = unit_v[idx].sum(axis=0)
        norm = float(np.linalg.norm(direction))
        if norm < EPS:  # exactly cancelling block: keep its first direction
            direction = unit_v[idx[0]].copy()
            norm = 1.0
        vecs[b] = direction / norm * float(rho[idx].mean())
        poss[b] = float(head_len) + float(idx.mean())
    return {"vec": vecs, "pos": poss, "min_merged_cos": float("nan")}


# ---------------------------------------------------------------------------
# Position assembly (preserved vs renumbered RoPE)
# ---------------------------------------------------------------------------
def assemble_positions(
    head_len: int,
    cot_len: int,
    cot_pos: Any,
    tail_len: int,
    *,
    renumber: bool = False,
) -> np.ndarray:
    """Full float ``position_ids``: head ``0..H-1``, CoT, tail at ``H+L ..``.

    Preserved arms keep the tail bit-identical to ``C0``.  Renumbered arms use
    the dense ``arange(H + B + T)``.  Every preserved CoT position must stay in
    ``[H, H + L)`` so ``head < cot < tail`` is strictly increasing.
    """
    head_len = int(head_len)
    cot_len = int(cot_len)
    tail_len = int(tail_len)
    cot_pos = np.asarray(cot_pos, dtype=np.float64).reshape(-1)
    if renumber:
        return np.arange(head_len + cot_pos.size + tail_len, dtype=np.float64)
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


# ---------------------------------------------------------------------------
# One arm at one fraction
# ---------------------------------------------------------------------------
def compress(
    cot: Any,
    fraction: float,
    arm: str,
    *,
    head_len: int,
    tail_len: int,
    snapshots: Mapping[str, Mapping[int, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Collapse ``cot`` to ``B(f)`` slots for ``arm`` with the right positions."""
    arr = _to_numpy(cot)
    length = int(arr.shape[0])
    slots = target_slots(length, fraction)
    renumber = arm == ARM_UNIFORM_RENUMBERED
    if arm in (ARM_GREEDY_MASS, ARM_GREEDY_DROP):
        mode = "mass" if arm == ARM_GREEDY_MASS else "drop"
        snap = None if snapshots is None else snapshots.get(mode, {}).get(slots)
        if snap is None:
            snap = greedy_snapshots(arr, [slots], mode=mode)[slots]
        vec = snap["vec"]
        cot_pos = snap["pos"] + float(head_len)
        min_cos = float(snap["min_merged_cos"])
    elif arm in (ARM_UNIFORM_PRESERVED, ARM_UNIFORM_RENUMBERED):
        snap = None if snapshots is None else snapshots.get("uniform", {}).get(slots)
        if snap is None:
            snap = uniform_compress(arr, slots, head_len)
        vec = snap["vec"]
        cot_pos = snap["pos"]
        min_cos = float("nan")
    else:
        raise ValueError(f"unknown arm {arm!r}")
    pos = assemble_positions(
        head_len, length, cot_pos, tail_len, renumber=renumber
    )
    return {
        "vec": vec,
        "pos": pos,
        "slots": slots,
        "min_merged_cos": min_cos,
        "eff_ratio": float(length) / float(slots),
    }


def plan_prompt(
    cot: Any,
    fractions: Sequence[float],
    *,
    head_len: int,
    tail_len: int,
) -> dict[float, dict[str, dict[str, Any]]]:
    """All ``(arm, f)`` compressions for one prompt from two heap passes total."""
    arr = _to_numpy(cot)
    targets = [target_slots(arr.shape[0], f) for f in fractions]
    uniform: dict[int, dict[str, Any]] = {
        slots: uniform_compress(arr, slots, head_len)
        for slots in {target_slots(arr.shape[0], f) for f in fractions}
    }
    snaps: dict[str, dict[int, dict[str, Any]]] = {
        "mass": greedy_snapshots(arr, targets, mode="mass"),
        "drop": greedy_snapshots(arr, targets, mode="drop"),
        "uniform": uniform,
    }
    plans: dict[float, dict[str, dict[str, Any]]] = {}
    for fraction in fractions:
        plans[float(fraction)] = {
            arm: compress(
                arr,
                fraction,
                arm,
                head_len=head_len,
                tail_len=tail_len,
                snapshots=snaps,
            )
            for arm in ARMS
        }
    return plans


# ---------------------------------------------------------------------------
# Metrics, knees, paired CIs
# ---------------------------------------------------------------------------
def fraction_key(fraction: float) -> str:
    """Stable, lossless JSON key (``0.9375`` stays ``"0.9375"``)."""
    return f"{float(fraction):.6f}".rstrip("0").rstrip(".")


def arm_cell(
    records: Sequence[Mapping[str, Any]],
    arm: str,
    fraction: float,
    c0_by_prompt: Mapping[str, float],
    gap_nll: float,
) -> dict[str, Any]:
    """Aggregate one ``(arm, f)`` cell including the greedy merge-cosine diagnostic."""
    v6 = load_v6()
    recs = [
        r
        for r in records
        if r["arm"] == arm
        and v6._same_fraction(r["fraction"], fraction)
        and str(r["prompt_id"]) in c0_by_prompt
    ]
    if not recs:
        return {
            "dNLL": float("nan"),
            "gap_recovery_pct": float("nan"),
            "eff_ratio": None,
            "mean_slots": float("nan"),
            "n": 0,
            "mean_min_merged_cos": float("nan"),
        }
    deltas = [
        float(r["nll"]) - float(c0_by_prompt[str(r["prompt_id"])]) for r in recs
    ]
    mean_delta = float(np.mean(deltas))
    min_cos = [
        float(r["min_merged_cos"])
        for r in recs
        if r.get("min_merged_cos") is not None
        and math.isfinite(float(r["min_merged_cos"]))
    ]
    return {
        "dNLL": mean_delta,
        "gap_recovery_pct": v6.gap_recovery_pct(mean_delta, gap_nll),
        "eff_ratio": float(np.mean([float(r["eff_ratio"]) for r in recs])),
        "mean_slots": float(np.mean([float(r["slots"]) for r in recs])),
        "n": len(recs),
        "mean_min_merged_cos": float(np.mean(min_cos)) if min_cos else float("nan"),
    }


def pareto_knee_summary(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
    thresholds: Sequence[float] = KNEE_THRESHOLDS,
) -> dict[str, dict[str, float | None]]:
    """Per-arm ``max_fraction_at_{99,97,95,90,80}pct`` table."""
    v6 = load_v6()
    summary: dict[str, dict[str, float | None]] = {}
    for arm, cells in arms.items():
        recovery = {
            key: float(cell.get("gap_recovery_pct", float("nan")))
            for key, cell in cells.items()
        }
        summary[arm] = {
            f"max_fraction_at_{int(th)}pct": v6.pareto_knee(recovery, th)
            for th in thresholds
        }
    return summary


def build_verdict(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
    knees: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    """GO when the main greedy-merge arm keeps >=90% recovery at f >= 0.50."""
    main = arms.get(ARM_GREEDY_MASS, {})
    best90 = knees.get(ARM_GREEDY_MASS, {}).get("max_fraction_at_90pct")
    finite = [
        float(cell.get("gap_recovery_pct", float("nan")))
        for cell in main.values()
        if math.isfinite(float(cell.get("gap_recovery_pct", float("nan"))))
    ]
    peak = max(finite) if finite else float("nan")
    if best90 is not None and float(best90) >= GO_FRACTION:
        status = "GO"
        reason = (
            f"greedy cosine merge keeps >={GO_RECOVERY_PCT:.0f}% recovery up to "
            f"f={float(best90):.2f} (peak {peak:.1f}%)."
        )
    elif math.isfinite(peak) and peak >= PARTIAL_RECOVERY_PCT:
        status = "PARTIAL"
        reason = (
            f"greedy cosine merge peaks at {peak:.1f}% recovery but reaches "
            f"{GO_RECOVERY_PCT:.0f}% only up to f={best90}."
        )
    else:
        status = "NO-GO"
        reason = (
            f"greedy cosine merge peaks at {peak:.1f}% recovery, below "
            f"{PARTIAL_RECOVERY_PCT:.0f}%."
        )
    return {"status": status, "best_fraction_ge90": best90, "reason": reason}


def build_result(
    *,
    mode: str,
    model: str,
    fractions: Sequence[float],
    n_val: int,
    records: Sequence[Mapping[str, Any]],
    c0_by_prompt: Mapping[str, float],
    c8_by_prompt: Mapping[str, float],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Assemble the exact ``limit_v7.json`` schema."""
    v6 = load_v6()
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
    paired = {
        name: {
            fraction_key(f): v6.paired_ci(
                records, arm_a, arm_b, f, n_resamples=n_bootstrap, seed=seed
            )
            for f in fraction_list
        }
        for name, (arm_a, arm_b) in COMPARISONS.items()
    }
    knees = pareto_knee_summary(arms)
    return {
        "mode": mode,
        "model": model,
        "zero_train": True,
        "lora": False,
        "benchmaxx_pct": 0,
        "fractions": fraction_list,
        "knee_thresholds": [float(th) for th in KNEE_THRESHOLDS],
        "n_train": 0,
        "n_val": int(n_val),
        "c0_full_nll": c0_mean,
        "c8_drop_cot_nll": c8_mean,
        "arms": arms,
        "paired_ci95": paired,
        "pareto_knee": knees,
        "verdict": build_verdict(arms, knees),
    }


# ---------------------------------------------------------------------------
# Dry-run: synthetic end-to-end pipeline (CPU, no torch)
# ---------------------------------------------------------------------------
def _dry_arm_quality() -> dict[str, tuple[float, float]]:
    """Synthetic ``(recovered fraction at f=0, decay per f)`` per arm."""
    return {
        ARM_GREEDY_MASS: (1.00, 0.22),
        ARM_GREEDY_DROP: (0.97, 0.42),
        ARM_UNIFORM_PRESERVED: (0.95, 0.55),
        ARM_UNIFORM_RENUMBERED: (0.85, 0.60),
    }


def run_dry_run(
    *,
    n_prompts: int = 12,
    n_val: int = 4,
    dim: int = 16,
    fractions: Sequence[float] | None = None,
    seed: int = 0,
    n_bootstrap: int = 500,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic synthetic sweep exercising compression, knees and CIs."""
    v6 = load_v6()
    fraction_list = v6.parse_fractions(
        fractions if fractions is not None else DEFAULT_FRACTIONS
    )
    if n_prompts < 2 or not 0 < n_val < n_prompts:
        raise ValueError("need n_prompts >= 2 and 0 < n_val < n_prompts")
    rng = np.random.default_rng(seed)
    prompts = [
        v6._synthetic_prompt(rng, dim, f"syn-{i:03d}") for i in range(int(n_prompts))
    ]
    _, val_prompts = v6.split_prompts(prompts, n_prompts - n_val, n_val, seed)
    quality = _dry_arm_quality()

    records: list[dict[str, Any]] = []
    c0_by_prompt: dict[str, float] = {}
    c8_by_prompt: dict[str, float] = {}
    for prompt in val_prompts:
        pid = str(prompt["prompt_id"])
        hidden = prompt["hidden"]
        signal = prompt["signal"]
        length = int(hidden.shape[0])
        c0 = float(0.4 + 0.05 * rng.random())
        gap = float(1.2 + 0.4 * rng.random())
        c0_by_prompt[pid] = c0
        c8_by_prompt[pid] = c0 + gap
        records.append(
            {"arm": COND_FULL, "fraction": 0.0, "prompt_id": pid, "nll": c0}
        )
        records.append(
            {"arm": COND_DROP, "fraction": 0.0, "prompt_id": pid, "nll": c0 + gap}
        )
        plans = plan_prompt(hidden, fraction_list, head_len=0, tail_len=0)
        for fraction in fraction_list:
            for arm, plan in plans[float(fraction)].items():
                cosine = float(np.max(_unit_rows(plan["vec"])[0] @ signal))
                intercept, decay = quality[arm]
                recovered = max(0.0, intercept - decay * float(fraction))
                nll = c0 + gap * (1.0 - recovered) + 0.02 * rng.random()
                records.append(
                    {
                        "arm": arm,
                        "fraction": float(fraction),
                        "prompt_id": pid,
                        "nll": float(nll),
                        "cosine": cosine,
                        "cot_tokens": length,
                        "slots": int(plan["slots"]),
                        "eff_ratio": float(plan["eff_ratio"]),
                        "min_merged_cos": plan["min_merged_cos"],
                    }
                )
    return (
        build_result(
            mode="dry-run",
            model="synthetic",
            fractions=fraction_list,
            n_val=len(val_prompts),
            records=records,
            c0_by_prompt=c0_by_prompt,
            c8_by_prompt=c8_by_prompt,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        records,
    )


# ---------------------------------------------------------------------------
# Real run (lazy torch)
# ---------------------------------------------------------------------------
def _eval_arm(
    *,
    comps: Any,
    model: Any,
    stored: Mapping[str, Any],
    vec: np.ndarray,
    pos: np.ndarray,
    n_loops: int,
) -> dict[str, Any]:
    """Run the frozen recurrence on one compressed prompt and score the code."""
    torch = comps.torch
    device = next(model.parameters()).device
    cot = stored["cot_h"]
    vec_t = torch.as_tensor(np.asarray(vec), dtype=cot.dtype, device=device)
    pos_t = (
        torch.as_tensor(np.asarray(pos), dtype=torch.float32, device=device)
        .unsqueeze(0)
    )
    hidden = torch.cat(
        [stored["head_h"].to(device), vec_t, stored["tail_h"].to(device)], dim=0
    )
    with torch.inference_mode():
        out = comps.run_from_hidden(model, hidden, int(n_loops), pos_t, None)
        nll = comps.code_nll(model, out, stored["code_ids"])
    length = int(cot.shape[0])
    slots = int(vec_t.shape[0])
    return {
        "nll": float(nll.item()),
        "cot_tokens": length,
        "slots": slots,
        "eff_ratio": float(length) / float(slots),
    }


def run_real(ns: argparse.Namespace) -> dict[str, Any]:
    """Evaluate the four zero-train arms across the fraction sweep on frozen Dory."""
    import torch  # lazy: dry-run and tests never need torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lib.dory import load_dory

    v6 = load_v6()
    comps = v6._torch_components()
    torch.manual_seed(int(ns.seed))
    fractions = v6.parse_fractions(ns.fractions)
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_dory(
        ns.model,
        n_loops=ns.n_loops,
        kv_cache_mode="per_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    # Zero training, zero LoRA: the backbone is 100% frozen.
    for param in model.parameters():
        param.requires_grad_(False)

    rows = v6._read_rows(Path(ns.data))
    if not rows:
        raise SystemExit(f"no data rows found in --data {ns.data}")
    prompts = v6.prepare_prompts(
        rows,
        tokenizer,
        limit=None,  # whole eligible pool: val must not depend on a train size
        code_nll_tokens=int(ns.code_nll_tokens),
        min_cot_tokens=int(ns.min_cot_tokens),
        max_cot_tokens=int(ns.max_cot_tokens),
    )
    if not prompts:
        raise SystemExit(
            f"no usable prompts (CoT must fit {ns.min_cot_tokens}-{ns.max_cot_tokens} "
            "tokens, with a code answer; rows are filtered, never truncated)"
        )
    # Zero-train: only the val split is materialised, but it is the exact same
    # val-first split as v5c/v6 (n_train does not influence val).
    _, val_prompts = v6.split_prompts(
        prompts, 0, int(ns.val_prompts), int(ns.seed)
    )
    print(f"[split] val={len(val_prompts)} fractions={fractions}", flush=True)
    stored = v6.precompute_h_in(model, val_prompts, torch=torch)

    eval_path = output_dir / EVAL_RECORDS
    if not ns.resume and eval_path.exists():
        eval_path.unlink()
    done = v6.load_done_keys(eval_path) if ns.resume else set()
    writer = v6.JsonlWriter(eval_path)
    device = next(model.parameters()).device

    def record_eval(
        arm: str, fraction: float, prompt_id: str, payload: Mapping[str, Any]
    ) -> None:
        v6.append_if_new(
            writer,
            done,
            {"arm": arm, "fraction": float(fraction), "prompt_id": prompt_id, **payload},
        )

    def eval_shared() -> None:
        for prompt in val_prompts:
            pid = str(prompt["prompt_id"])
            stored_p = stored[pid]
            if (
                v6.record_key({"arm": COND_FULL, "fraction": 0.0, "prompt_id": pid})
                in done
                and v6.record_key(
                    {"arm": COND_DROP, "fraction": 0.0, "prompt_id": pid}
                )
                in done
            ):
                continue
            code_ids = stored_p["code_ids"]
            head_tail = torch.cat(
                [stored_p["head_h"], stored_p["tail_h"]], dim=0
            )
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
            record_eval(COND_FULL, 0.0, pid, {"nll": float(full_nll.item())})
            record_eval(COND_DROP, 0.0, pid, {"nll": float(drop_nll.item())})
            print(
                f"[eval] {COND_FULL} {pid} nll={float(full_nll.item()):.4f} | "
                f"{COND_DROP} nll={float(drop_nll.item()):.4f}",
                flush=True,
            )

    def eval_prompt(prompt: Mapping[str, Any]) -> None:
        pid = str(prompt["prompt_id"])
        stored_p = stored[pid]
        cot_np = stored_p["cot_h"].float().cpu().numpy()
        head_len = int(stored_p["head_h"].shape[0])
        tail_len = int(stored_p["tail_h"].shape[0])
        plans = plan_prompt(
            cot_np, fractions, head_len=head_len, tail_len=tail_len
        )
        for fraction in fractions:
            for arm in ARMS:
                key = v6.record_key(
                    {"arm": arm, "fraction": fraction, "prompt_id": pid}
                )
                if key in done:
                    continue
                plan = plans[float(fraction)][arm]
                payload = _eval_arm(
                    comps=comps,
                    model=model,
                    stored=stored_p,
                    vec=plan["vec"],
                    pos=plan["pos"],
                    n_loops=int(ns.n_loops),
                )
                payload["min_merged_cos"] = plan["min_merged_cos"]
                record_eval(arm, fraction, pid, payload)
                print(
                    f"[eval] {arm} f={fraction:g} {pid} nll={payload['nll']:.4f} "
                    f"slots={payload['slots']} eff={payload['eff_ratio']:.2f}",
                    flush=True,
                )

    eval_shared()
    for prompt in val_prompts:
        eval_prompt(prompt)
    writer.close()

    records = v6.read_jsonl(eval_path)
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
    return build_result(
        mode="run",
        model=ns.model,
        fractions=fractions,
        n_val=len(val_prompts),
        records=records,
        c0_by_prompt=c0_by_prompt,
        c8_by_prompt=c8_by_prompt,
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
        "# Exp B v7 - zero-train greedy cosine-merge limit sweep",
        "",
        f"- mode: `{result.get('mode')}`",
        f"- model: `{result.get('model')}`",
        (
            f"- zero training: {_fmt(result.get('zero_train'))} | "
            f"LoRA: {_fmt(result.get('lora'))} | "
            f"benchmaxx: {_fmt(result.get('benchmaxx_pct'))}%"
        ),
        f"- prompts: val {result.get('n_val')} (train 0)",
        f"- removed fractions: {result.get('fractions')}",
        f"- C0 full NLL: {_fmt(result.get('c0_full_nll'))}",
        f"- C8 drop-CoT NLL: {_fmt(result.get('c8_drop_cot_nll'))}",
        "",
        "## Arms (dNLL vs C0 full, gap recovery vs C8)",
        "",
        (
            "| arm | f | dNLL | gap recovery % | eff. ratio | slots | "
            "min merged cos | n |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, cells in result.get("arms", {}).items():
        for fraction, cell in cells.items():
            lines.append(
                f"| {arm} | {fraction} | {_fmt(cell.get('dNLL'), '+.4f')} | "
                f"{_fmt(cell.get('gap_recovery_pct'), '.1f')} | "
                f"{_fmt(cell.get('eff_ratio'), '.2f')} | "
                f"{_fmt(cell.get('mean_slots'), '.2f')} | "
                f"{_fmt(cell.get('mean_min_merged_cos'), '.4f')} | "
                f"{_fmt(cell.get('n'))} |"
            )
    lines += [
        "",
        "## Pareto knees (highest f still reaching a recovery threshold)",
        "",
        "| arm | 99% | 97% | 95% | 90% | 80% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, knees in result.get("pareto_knee", {}).items():
        cells = " | ".join(
            _fmt(knees.get(f"max_fraction_at_{int(th)}pct"), ".2f")
            for th in KNEE_THRESHOLDS
        )
        lines.append(f"| {arm} | {cells} |")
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
# Emission and CLI
# ---------------------------------------------------------------------------
def _emit(
    result: Mapping[str, Any],
    output_dir: Path | None,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    v6 = load_v6()
    safe = v6._json_safe(result)
    text = json.dumps(safe, indent=2, ensure_ascii=False)
    markdown = render_markdown(safe)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / OUTPUT_JSON).write_text(text + "\n", encoding="utf-8")
        (output_dir / OUTPUT_MD).write_text(markdown + "\n", encoding="utf-8")
        if records is not None:
            path = output_dir / EVAL_RECORDS
            if path.exists():
                path.unlink()
            with v6.JsonlWriter(path) as writer:
                for rec in records:
                    writer.append(rec)
        print(f"wrote {output_dir / OUTPUT_JSON} and {output_dir / OUTPUT_MD}")
    else:
        print(text)
    print(f"\nVERDICT: {safe['verdict']['status']} - {safe['verdict']['reason']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Exp B v7: zero-train greedy cosine-merge limit sweep on frozen Dory."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--fractions", default=DEFAULT_FRACTIONS)
    parser.add_argument("--min-cot-tokens", type=int, default=64)
    parser.add_argument("--max-cot-tokens", type=int, default=4096)
    parser.add_argument("--val-prompts", type=int, default=40)
    parser.add_argument("--code-nll-tokens", type=int, default=256)
    parser.add_argument("--n-loops", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/eval_out/wave9_spherical_limit_v7"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DORY_REPO)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.mode == "dry-run":
        fractions = load_v6().parse_fractions(ns.fractions)
        result, records = run_dry_run(
            fractions=fractions,
            seed=int(ns.seed),
            n_bootstrap=int(ns.bootstrap),
        )
        _emit(result, ns.output_dir, records)
        return 0
    result = run_real(ns)
    _emit(result, ns.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
