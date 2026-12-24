"""Offline CPU interfaces for post-decode Dory2.0 CoT state compression pilots."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lib.dory2_f3 import ProxyTokenizer, split_completion
from lib.dory2_latent import DORY2_4B, effective_rank

EPS = 1e-12
C0_FULL, C8_DROP = "C0_full", "C8_drop_cot"
COMPRESS_ARMS, CONTROL_ARMS = ("greedy_cosine_mass", "greedy_cosine_drop", "uniform_preserved"), ("random_drop", "truncate_tail")
ALL_ARMS = (C0_FULL, C8_DROP) + COMPRESS_ARMS + CONTROL_ARMS
REDUNDANCIES = ("low", "high")


def _require(condition: bool, message: str) -> None:
    if not condition: raise ValueError(message)


def target_slots(cot_len: int, fraction: float) -> int:
    """Historical Exp-B-v7 budget ``B(f)=min(L,max(1,L-round(f*L)))``."""
    length, frac = int(cot_len), float(fraction)
    _require(length > 0, "cot_len must be positive")
    _require(math.isfinite(frac) and 0.0 <= frac <= 1.0, "fraction must be finite and in [0, 1]")
    return min(length, max(1, length - round(frac * length)))


def parse_ratio_or_fraction(text: str) -> float:
    """Parse ``1:1``/``2:1``/``4:1`` or a direct removal fraction in ``[0, 1)``.

    Scalar ``1`` / ``1.0`` is explicitly rejected as ambiguous between ``1:1``
    (fraction ``0.0``) and 100% removal (use ``1:1``/``0`` or the ``C8_drop_cot`` control).
    """
    item = str(text).strip()
    if ":" in item:
        left, right = item.split(":", 1)
        num, den = float(left), float(right)
        _require(
            math.isfinite(num) and math.isfinite(den) and den > 0.0 and num >= den,
            f"invalid compression ratio {item!r}: denominator must be > 0 and ratio >= 1:1",
        )
        return 1.0 - den / num
    value = float(item)
    _require(math.isfinite(value), f"non-finite ratio or fraction {item!r}")
    _require(
        value != 1.0,
        f"ambiguous scalar {item!r}: use '1:1' (or '0') for no compression; full drop is covered by C8_drop_cot",
    )
    _require(value >= 0.0, f"invalid ratio or fraction {item!r}: must be >= 0")
    return 1.0 - 1.0 / value if value > 1.0 else value


def _matrix(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    _require(arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 1, f"expected a non-empty (L, d) matrix, got {arr.shape}")
    return arr


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1)
    _require(not np.any(norms < EPS), "zero rows cannot be compared by cosine")
    return x / norms[:, None]


def _row_rms(x: np.ndarray) -> np.ndarray: return np.sqrt(np.mean(x * x, axis=1))


def _rms_preserving_mean(a: np.ndarray, b: np.ndarray, ma: float, mb: float) -> np.ndarray:
    total, mixed = ma + mb, (ma * a + mb * b) / (ma + mb)
    src = a if ma >= mb else b
    target = (ma * float(np.sqrt(np.mean(a * a))) + mb * float(np.sqrt(np.mean(b * b)))) / total
    current = float(np.sqrt(np.mean(mixed * mixed)))
    return mixed * (target / current) if current > EPS else src * (target / max(float(np.sqrt(np.mean(src * src))), EPS))


def greedy_compress(x: np.ndarray, slots: int, mode: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    _require(mode in ("mass", "drop"), "mode must be mass|drop")
    clusters = [{"v": row.copy(), "pos": float(i), "mass": 1.0, "covered": 1.0, "verbatim": 1.0} for i, row in enumerate(x)]
    while len(clusters) > slots:
        units = _unit_rows(np.stack([c["v"] for c in clusters]))
        cosine = [float(units[i] @ units[i + 1]) for i in range(len(clusters) - 1)]
        i = int(np.argmax(cosine))
        a, b = clusters[i], clusters[i + 1]
        total = a["mass"] + b["mass"]
        if mode == "mass":
            merged = {"v": _rms_preserving_mean(a["v"], b["v"], a["mass"], b["mass"]), "pos": (a["mass"] * a["pos"] + b["mass"] * b["pos"]) / total,
                      "mass": total, "covered": a["covered"] + b["covered"], "verbatim": 0.0}
        else:
            keep = a if a["mass"] >= b["mass"] else b
            merged = {"v": keep["v"].copy(), "pos": keep["pos"], "mass": total, "covered": keep["covered"], "verbatim": keep["verbatim"]}
        clusters[i : i + 2] = [merged]
    vec = np.stack([c["v"] for c in clusters])
    pos = np.asarray([c["pos"] for c in clusters], dtype=np.float64)
    return vec, pos, sum(c["covered"] for c in clusters) / len(x), sum(c["verbatim"] for c in clusters) / len(x)


def uniform_compress(x: np.ndarray, slots: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    length = len(x); base, rem = divmod(length, slots)
    bounds = np.concatenate([[0], np.cumsum([base + (i < rem) for i in range(slots)])])
    vecs, poss, singletons = [], [], 0
    for i in range(slots):
        block = x[int(bounds[i]) : int(bounds[i + 1])]
        singletons += int(len(block) == 1)
        mean = block.mean(axis=0)
        target = float(_row_rms(block).mean())
        current = float(np.sqrt(np.mean(mean * mean)))
        if current <= EPS:
            fallback = int(np.argmax(np.linalg.norm(block, axis=1))); mean, current = block[fallback].copy(), float(np.sqrt(np.mean(block[fallback] ** 2)))
        vecs.append(mean * (target / max(current, EPS)))
        poss.append(float(np.arange(int(bounds[i]), int(bounds[i + 1])).mean()))
    return np.stack(vecs), np.asarray(poss), 1.0, float(slots if slots == length else singletons) / float(length)


def compress_states(x: np.ndarray, slots: int, arm: str, seed: int = 0) -> dict[str, Any]:
    arr = _matrix(x)
    length = len(arr)
    slots = int(slots)
    _require(1 <= slots <= length, f"slots must be in [1, {length}]")
    if arm == C8_DROP:
        vec, pos, covered, verbatim = np.empty((0, arr.shape[1])), np.empty(0), 0.0, 0.0
    elif arm == C0_FULL or slots == length:
        vec, pos, covered, verbatim = arr.copy(), np.arange(length, dtype=np.float64), 1.0, 1.0
    elif arm == "greedy_cosine_mass":
        vec, pos, covered, verbatim = greedy_compress(arr, slots, "mass")
    elif arm == "greedy_cosine_drop":
        vec, pos, covered, verbatim = greedy_compress(arr, slots, "drop")
    elif arm == "uniform_preserved":
        vec, pos, covered, verbatim = uniform_compress(arr, slots)
    elif arm in CONTROL_ARMS:
        idx = np.sort(np.random.default_rng(seed).choice(length, size=slots, replace=False)) if arm == "random_drop" else np.arange(slots)
        vec, pos = arr[idx].copy(), idx.astype(np.float64)
        covered = verbatim = float(slots) / float(length)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return {"vec": vec, "pos": pos, "span_coverage": float(covered), "verbatim_position_coverage": float(verbatim)}


def reconstruction_loss(x: np.ndarray, memory: np.ndarray, positions: np.ndarray, beta: float = 12.0, pos_weight: float = 0.35) -> float:
    """Deterministic offline CPU proxy: cosine-attention reconstruction MSE, not pass@1."""
    arr = _matrix(x)
    if len(memory) == 0:
        pred = np.repeat(arr.mean(axis=0, keepdims=True), len(arr), axis=0)
    else:
        queries, keys = _unit_rows(arr), _unit_rows(memory)
        original_pos = np.arange(len(arr), dtype=np.float64)[:, None]
        logits = beta * (queries @ keys.T) - pos_weight * np.abs(original_pos - positions[None, :])
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        pred = weights @ memory
    return float(np.mean((arr - pred) ** 2))


def synthetic_cot_sample(length: int, dim: int, seed: int, redundancy: str = "high") -> np.ndarray:
    _require(redundancy in REDUNDANCIES, f"redundancy must be one of {REDUNDANCIES}")
    rng = np.random.default_rng(seed)
    width = 12 if redundancy == "high" else 3
    n_segments = max(2, math.ceil(length / width))
    centers = rng.normal(0.0, 1.0, size=(n_segments, dim))
    labels = np.floor(np.linspace(0, n_segments - EPS, length)).astype(int)
    noise = rng.normal(0.0, 0.10 if redundancy == "high" else 0.35, size=(length, dim))
    if redundancy == "high":
        for i in range(1, length):
            noise[i] += 0.55 * noise[i - 1]
    scale = rng.uniform(0.75, 1.55, size=(length, 1))
    return (centers[labels] + noise) * scale


def permute_sample(sample: dict[str, Any] | np.ndarray) -> dict[str, Any]:
    meta = dict(sample) if isinstance(sample, dict) else {"vec": sample, "seed": 0, "replicate": 0, "regime": "manual"}
    x = _matrix(meta["vec"])
    seed = int(meta.get("seed", 0)) + 7919 + int(meta.get("replicate", 0))
    idx = np.random.default_rng(seed).permutation(len(x))
    meta.update({"vec": x[idx].copy(), "permuted": True, "permutation": idx.tolist()})
    return meta


def synthetic_grid(lengths: Sequence[int], seeds: Sequence[int], dim: int, redundancies: Sequence[str], n_samples: int = 1, permute_order: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for regime in redundancies:
        for length in lengths:
            for seed in seeds:
                for replicate in range(int(n_samples)):
                    gen_seed = int(seed) + 1009 * replicate
                    sample = {"vec": synthetic_cot_sample(int(length), dim, gen_seed, regime), "seed": int(seed), "replicate": replicate,
                              "regime": regime, "length": int(length), "permuted": False}
                    out.append(permute_sample(sample) if permute_order else sample)
    return out


def _token_vector(token: str, dim: int, seed: int) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}:{token}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.normal(0.0, 1.0, size=dim) * rng.uniform(0.8, 1.3)


def embed_think_text(text: str, dim: int, seed: int) -> np.ndarray:
    tokens = ProxyTokenizer().encode(text, add_special_tokens=False).ids
    _require(bool(tokens), "empty think span")
    emb = np.stack([_token_vector(str(t), dim, seed) for t in tokens])
    for i in range(1, len(emb)):
        emb[i] = 0.78 * emb[i] + 0.22 * emb[i - 1]
    return emb


def load_npy_sample(path: str | Path, seed: int = 0, permute_order: bool = False) -> list[dict[str, Any]]:
    try: arr = np.load(path, allow_pickle=False)
    except Exception as exc: raise ValueError(f"invalid .npy state matrix {path}: {exc}") from exc
    valid = arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 1 and np.issubdtype(arr.dtype, np.number) and np.isrealobj(arr) and bool(np.all(np.isfinite(arr)))
    _require(valid, f".npy input must be a finite real 2D matrix, got shape {arr.shape} and dtype {arr.dtype}")
    vec = np.asarray(arr, dtype=np.float64)
    sample = {"vec": vec, "seed": int(seed), "replicate": 0, "regime": "npy", "length": len(vec), "permuted": False}
    return [permute_sample(sample) if permute_order else sample]


def load_jsonl_samples(
    path: str | Path,
    dim: int,
    seed: int,
    n_samples: int | None = None,
    permute_order: bool = False,
    *,
    strict_empty: bool = False,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    skipped_empty = 0
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            if not line.strip():
                continue
            rec = json.loads(line)
            raw_comp = rec.get("completion")
            if isinstance(raw_comp, str) and raw_comp.strip():
                text, _ = split_completion(raw_comp)
            else:
                text = str(rec.get("think") or rec.get("cot") or rec.get("reasoning") or "")
            try:
                vec = embed_think_text(text, dim, seed + line_no)
            except ValueError as exc:
                if "empty think span" not in str(exc) or strict_empty:
                    raise ValueError(f"{path}:{line_no + 1}: {exc}") from exc
                skipped_empty += 1
                continue
            sample = {"vec": vec, "seed": int(seed), "replicate": line_no, "regime": "input", "length": len(vec), "permuted": False}
            rows.append(permute_sample(sample) if permute_order else sample)
            if n_samples is not None and len(rows) >= n_samples:
                break
    if stats is not None:
        stats["skipped_empty"] = skipped_empty
    _require(bool(rows), f"no usable samples in {path} (skipped_empty={skipped_empty})")
    return rows


def _sample_parts(sample: dict[str, Any] | np.ndarray, index: int) -> tuple[np.ndarray, dict[str, Any]]:
    if isinstance(sample, dict):
        return _matrix(sample["vec"]), sample
    x = _matrix(sample)
    return x, {"seed": 0, "replicate": index, "regime": "manual", "length": len(x), "permuted": False}


def _mean(values: Sequence[float]) -> float: return float(np.nanmean(np.asarray(values, dtype=np.float64))) if len(values) else float("nan")


def _interval(values: Sequence[float]) -> tuple[float, float, float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        nan = float("nan")
        return nan, nan, nan, nan, nan
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    half = 1.96 * sd / math.sqrt(vals.size)
    return mean, mean - half, mean + half, float(vals.min()), float(vals.max())


def evaluate_samples(samples: Sequence[dict[str, Any] | np.ndarray], fractions: Sequence[float], seed: int = 0, loops: int = 2) -> dict[str, Any]:
    """Paired offline proxy evaluation grouped by regime, length, order control, arm and fraction."""
    _require(bool(samples), "at least one sample is required")
    records: list[dict[str, Any]] = []
    geom = DORY2_4B
    for sample_i, sample in enumerate(samples):
        x, meta = _sample_parts(sample, sample_i)
        length, dim = x.shape
        empty_vec, empty_pos = np.empty((0, dim)), np.empty(0)
        loss_full = reconstruction_loss(x, x, np.arange(length, dtype=np.float64))
        loss_drop = reconstruction_loss(x, empty_vec, empty_pos)
        gap = loss_drop - loss_full
        rank_before = effective_rank(x)
        kv_last0 = geom.full_attn_kv_bytes(length, loops, "last_loop")
        kv_loop0 = geom.full_attn_kv_bytes(length, loops, "per_loop")
        for fraction in fractions:
            frac = float(fraction)
            slots = target_slots(length, frac)
            for arm in ALL_ARMS:
                t0 = time.perf_counter()
                packed = compress_states(x, slots, arm, seed + 31 * sample_i)
                compress_ms = (time.perf_counter() - t0) * 1000.0
                vec, pos = packed["vec"], packed["pos"]
                loss = reconstruction_loss(x, vec, pos)
                recovery = 1.0 if arm == C0_FULL else 0.0 if arm == C8_DROP else (loss_drop - loss) / gap if gap > EPS else float("nan")
                effective = len(vec)
                records.append({
                    "sample": sample_i, "arm": arm, "fraction": frac, "loss": loss, "recovery": float(recovery), "regime": str(meta.get("regime", "manual")),
                    "seed": int(meta.get("seed", 0)), "replicate": int(meta.get("replicate", sample_i)), "permuted": bool(meta.get("permuted", False)),
                    "L": length, "slots_target": slots, "slots_effective": effective, "realized_ratio": float(length / max(effective, 1)),
                    "span_coverage": packed["span_coverage"], "verbatim_position_coverage": packed["verbatim_position_coverage"],
                    "positions_monotonic": bool(len(pos) < 2 or bool(np.all(np.diff(pos) > 0.0))), "position_min": float(pos.min()) if len(pos) else None,
                    "position_max": float(pos.max()) if len(pos) else None, "effective_rank_before": rank_before, "effective_rank_after": effective_rank(vec) if len(vec) else 0.0,
                    "rms_before": float(_row_rms(x).mean()), "rms_after": float(_row_rms(vec).mean()) if len(vec) else 0.0,
                    "kv_last_loop_before_bytes": kv_last0, "kv_last_loop_after_bytes": geom.full_attn_kv_bytes(effective, loops, "last_loop"),
                    "kv_per_loop_before_bytes": kv_loop0, "kv_per_loop_after_bytes": geom.full_attn_kv_bytes(effective, loops, "per_loop"),
                    "gdp_state_bytes_delta": 0, "decode_think_tokens": length, "decode_think_tokens_saved": 0, "compression_ms": compress_ms,
                })
    uniform_base = {(r["regime"], r["L"], r["permuted"], r["fraction"], r["sample"]): r["recovery"] for r in records if r["arm"] == "uniform_preserved"}
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in records:
        key = (row["regime"], row["L"], row["permuted"], row["arm"], row["fraction"])
        groups.setdefault(key, []).append(row)
    cells = []
    skip = {"sample", "fraction", "seed", "replicate", "permuted"}
    for (regime, length, permuted, arm, frac), rows in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2], kv[0][3], kv[0][4])):
        numeric = {k: _mean([r[k] for r in rows]) for k in rows[0] if isinstance(rows[0].get(k), (int, float)) and not isinstance(rows[0].get(k), bool) and k not in skip}
        rec_mean, rec_lo, rec_hi, rec_min, rec_max = _interval([r["recovery"] for r in rows])
        deltas = []
        for r in rows:
            base = uniform_base.get((regime, length, permuted, frac, r["sample"]))
            if base is not None and math.isfinite(base) and math.isfinite(r["recovery"]):
                deltas.append(r["recovery"] - base)
        d_mean, d_lo, d_hi, d_min, d_max = _interval(deltas)
        numeric.update({
            "arm": arm, "fraction": frac, "regime": regime, "length": length, "permuted": permuted, "n": len(rows),
            "positions_monotonic_all": all(r["positions_monotonic"] for r in rows), "nominal_ratio": 1.0 / max(1.0 - frac, EPS), "recovery": rec_mean,
            "recovery_ci95_lo": rec_lo, "recovery_ci95_hi": rec_hi, "recovery_min": rec_min, "recovery_max": rec_max,
            "uniform_delta": d_mean, "uniform_delta_ci95_lo": d_lo, "uniform_delta_ci95_hi": d_hi,
            "uniform_delta_min": d_min, "uniform_delta_max": d_max, "paired_n": len(deltas),
        })
        cells.append(numeric)
    agg_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in records:
        agg_key = (row["regime"], row["permuted"], row["arm"], row["fraction"])
        agg_groups.setdefault(agg_key, []).append(row)
    aggregate_cells = []
    for (regime, permuted, arm, frac), rows in sorted(agg_groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2], kv[0][3])):
        numeric = {k: _mean([r[k] for r in rows]) for k in rows[0] if isinstance(rows[0].get(k), (int, float)) and not isinstance(rows[0].get(k), bool) and k not in skip}
        rec_mean, rec_lo, rec_hi, rec_min, rec_max = _interval([r["recovery"] for r in rows])
        deltas = []
        for r in rows:
            base = uniform_base.get((regime, r["L"], permuted, frac, r["sample"]))
            if base is not None and math.isfinite(base) and math.isfinite(r["recovery"]):
                deltas.append(r["recovery"] - base)
        d_mean, d_lo, d_hi, d_min, d_max = _interval(deltas)
        lengths_seen = [int(r["L"]) for r in rows]
        numeric.update({
            "arm": arm, "fraction": frac, "regime": regime, "permuted": permuted, "n": len(rows),
            "length_min": min(lengths_seen), "length_max": max(lengths_seen), "length_mean": float(np.mean(lengths_seen)),
            "positions_monotonic_all": all(r["positions_monotonic"] for r in rows), "nominal_ratio": 1.0 / max(1.0 - frac, EPS),
            "recovery": rec_mean, "recovery_ci95_lo": rec_lo, "recovery_ci95_hi": rec_hi, "recovery_min": rec_min, "recovery_max": rec_max,
            "uniform_delta": d_mean, "uniform_delta_ci95_lo": d_lo, "uniform_delta_ci95_hi": d_hi,
            "uniform_delta_min": d_min, "uniform_delta_max": d_max, "paired_n": len(deltas),
        })
        aggregate_cells.append(numeric)
    return sanitize_for_json({
        "proxy": "offline_cpu_cosine_attention_reconstruction_mse_not_pass@1", "geometry": "Dory2.0 Euclidean/RMSNorm hybrid GDP+GQA (not nGPT unit hypersphere)",
        "n_samples": len(samples), "fractions": [float(f) for f in fractions], "loops": loops, "cells": cells, "aggregate_cells": aggregate_cells, "records": records,
        "interval_note": "ci95 uses a normal approximation over paired sample/seed replicates; min/max are also reported",
        "decode_note": "post-CoT compression cannot reduce decode tokens already generated inside <think>; it reduces later KV/prefill/attention context only",
        "gdp_note": "Gated DeltaProduct recurrent state size is constant in sequence length; measured KV deltas apply to full-attention slots only",
    })


def sanitize_for_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_json(v) for v in obj]
    return obj
