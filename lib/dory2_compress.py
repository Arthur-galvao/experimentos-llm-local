"""Offline CPU pilot for post-decode Dory2.0 CoT state compression.

Euclidean/RMSNorm geometry: cosine is used only as a redundancy criterion; output
states are *not* projected onto the nGPT unit hypersphere.  Fractional positions
are span centers and remain RoPE-compatible.
"""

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
C0_FULL = "C0_full"
C8_DROP = "C8_drop_cot"
COMPRESS_ARMS = ("greedy_cosine_mass", "greedy_cosine_drop", "uniform_preserved")
CONTROL_ARMS = ("random_drop", "truncate_tail")
ALL_ARMS = (C0_FULL, C8_DROP) + COMPRESS_ARMS + CONTROL_ARMS


def target_slots(cot_len: int, fraction: float) -> int:
    """Historical Exp-B-v7 budget ``B(f)=min(L,max(1,L-round(f*L)))``."""
    length = int(cot_len)
    frac = float(fraction)
    if length <= 0:
        raise ValueError("cot_len must be positive")
    if not math.isfinite(frac) or not 0.0 <= frac <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    return min(length, max(1, length - round(frac * length)))


def parse_ratio_or_fraction(text: str) -> float:
    """Parse ``1:1``/``2:1``/``4:1`` or a direct removal fraction in ``[0,1]``."""
    item = str(text).strip()
    if ":" in item:
        left, right = item.split(":", 1)
        ratio = float(left) / float(right)
        if ratio < 1.0:
            raise ValueError(f"invalid compression ratio {item!r}")
        return 1.0 - 1.0 / ratio
    value = float(item)
    return 1.0 - 1.0 / value if value > 1.0 else value


def _matrix(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"expected a non-empty (L, d) matrix, got {arr.shape}")
    return arr


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms < EPS):
        raise ValueError("zero rows cannot be compared by cosine")
    return x / norms[:, None]


def _row_rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x * x, axis=1))


def _rms_preserving_mean(a: np.ndarray, b: np.ndarray, ma: float, mb: float) -> np.ndarray:
    total = ma + mb
    mixed = (ma * a + mb * b) / total
    src = a if ma >= mb else b
    target = (ma * float(np.sqrt(np.mean(a * a))) + mb * float(np.sqrt(np.mean(b * b)))) / total
    current = float(np.sqrt(np.mean(mixed * mixed)))
    return mixed * (target / current) if current > EPS else src * (target / max(float(np.sqrt(np.mean(src * src))), EPS))


def _empty_like(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    return np.empty((0, x.shape[1])), np.empty(0), 0.0, 0.0


def greedy_compress(x: np.ndarray, slots: int, mode: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Greedy adjacent cosine collapse in Euclidean space with fractional span centers."""
    if mode not in ("mass", "drop"):
        raise ValueError("mode must be mass|drop")
    clusters = [
        {"v": row.copy(), "pos": float(i), "mass": 1.0, "covered": 1.0, "verbatim": 1.0}
        for i, row in enumerate(x)
    ]
    while len(clusters) > slots:
        units = _unit_rows(np.stack([c["v"] for c in clusters]))
        cosine = [float(units[i] @ units[i + 1]) for i in range(len(clusters) - 1)]
        i = int(np.argmax(cosine))
        a, b = clusters[i], clusters[i + 1]
        total = a["mass"] + b["mass"]
        if mode == "mass":
            merged = {
                "v": _rms_preserving_mean(a["v"], b["v"], a["mass"], b["mass"]),
                "pos": (a["mass"] * a["pos"] + b["mass"] * b["pos"]) / total,
                "mass": total,
                "covered": a["covered"] + b["covered"],
                "verbatim": 0.0,
            }
        else:
            keep = a if a["mass"] >= b["mass"] else b
            merged = {"v": keep["v"].copy(), "pos": keep["pos"], "mass": total, "covered": keep["covered"], "verbatim": keep["verbatim"]}
        clusters[i : i + 2] = [merged]
    vec = np.stack([c["v"] for c in clusters])
    pos = np.asarray([c["pos"] for c in clusters], dtype=np.float64)
    return vec, pos, sum(c["covered"] for c in clusters) / len(x), sum(c["verbatim"] for c in clusters) / len(x)


def uniform_compress(x: np.ndarray, slots: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Contiguous equal-size blocks, RMS-preserving Euclidean means, span-center positions."""
    length = len(x)
    base, rem = divmod(length, slots)
    bounds = np.concatenate([[0], np.cumsum([base + (i < rem) for i in range(slots)])])
    vecs, poss, singletons = [], [], 0
    for i in range(slots):
        block = x[int(bounds[i]) : int(bounds[i + 1])]
        singletons += int(len(block) == 1)
        mean = block.mean(axis=0)
        target = float(_row_rms(block).mean())
        current = float(np.sqrt(np.mean(mean * mean)))
        vecs.append(mean * (target / max(current, EPS)))
        poss.append(float(np.arange(int(bounds[i]), int(bounds[i + 1])).mean()))
    return np.stack(vecs), np.asarray(poss), 1.0, float(singletons) / float(length)


def compress_states(x: np.ndarray, slots: int, arm: str, seed: int = 0) -> dict[str, Any]:
    """Compress rows of ``x`` to ``slots`` with one supported arm/control."""
    arr = _matrix(x)
    length = len(arr)
    slots = int(slots)
    if not 1 <= slots <= length:
        raise ValueError(f"slots must be in [1, {length}]")
    if arm == C8_DROP:
        vec, pos, covered, verbatim = _empty_like(arr)
    elif arm == C0_FULL or slots == length:
        vec, pos, covered, verbatim = arr.copy(), np.arange(length, dtype=np.float64), 1.0, 1.0
    elif arm == "greedy_cosine_mass":
        vec, pos, covered, verbatim = greedy_compress(arr, slots, "mass")
    elif arm == "greedy_cosine_drop":
        vec, pos, covered, verbatim = greedy_compress(arr, slots, "drop")
    elif arm == "uniform_preserved":
        vec, pos, covered, verbatim = uniform_compress(arr, slots)
    elif arm in CONTROL_ARMS:
        if arm == "random_drop":
            idx = np.sort(np.random.default_rng(seed).choice(length, size=slots, replace=False))
        else:  # truncate_tail: preserve the head, discard the tail
            idx = np.arange(slots)
        vec, pos = arr[idx].copy(), idx.astype(np.float64)
        covered = verbatim = float(slots) / float(length)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return {"vec": vec, "pos": pos, "span_coverage": float(covered), "verbatim_position_coverage": float(verbatim)}


def reconstruction_loss(x: np.ndarray, memory: np.ndarray, positions: np.ndarray, beta: float = 12.0, pos_weight: float = 0.35) -> float:
    """Deterministic offline CPU proxy: cosine-attention reconstruction MSE.

    This is a Gaussian-NLL-equivalent reconstruction surrogate up to an additive
    constant and positive scale; it is not a model pass@1 or OOD metric.
    """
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


def synthetic_cot_sample(length: int, dim: int, seed: int) -> np.ndarray:
    """Deterministic temporally structured Euclidean CoT-state surrogate."""
    rng = np.random.default_rng(seed)
    n_segments = max(2, min(6, length // 8))
    centers = rng.normal(0.0, 1.0, size=(n_segments, dim))
    labels = np.floor(np.linspace(0, n_segments - EPS, length)).astype(int)
    noise = rng.normal(0.0, 0.10, size=(length, dim))
    for i in range(1, length):
        noise[i] += 0.45 * noise[i - 1]
    scale = rng.uniform(0.75, 1.55, size=(length, 1))
    return (centers[labels] + noise) * scale


def synthetic_samples(n_samples: int, length: int, dim: int, seed: int) -> list[np.ndarray]:
    return [synthetic_cot_sample(length, dim, seed + 1009 * i) for i in range(n_samples)]


def _token_vector(token: str, dim: int, seed: int) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}:{token}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.normal(0.0, 1.0, size=dim) * rng.uniform(0.8, 1.3)


def embed_think_text(text: str, dim: int, seed: int) -> np.ndarray:
    """Deterministic hashed-token CPU surrogate for a textual ``<think>`` span."""
    tokens = ProxyTokenizer().encode(text, add_special_tokens=False).ids
    if not tokens:
        raise ValueError("empty think span")
    emb = np.stack([_token_vector(str(t), dim, seed) for t in tokens])
    for i in range(1, len(emb)):
        emb[i] = 0.78 * emb[i] + 0.22 * emb[i - 1]
    return emb


def load_jsonl_samples(path: str | Path, dim: int, seed: int, n_samples: int | None = None) -> list[np.ndarray]:
    """Load light JSONL rows with ``completion`` (``<think>``) or ``think``/``cot`` text."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "completion" in rec:
                text, _ = split_completion(str(rec["completion"]))
            else:
                text = str(rec.get("think", rec.get("cot", "")))
            rows.append(embed_think_text(text, dim, seed + line_no))
            if n_samples is not None and len(rows) >= n_samples:
                break
    if not rows:
        raise ValueError(f"no usable samples in {path}")
    return rows


def _mean(values: Sequence[float]) -> float:
    vals = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(vals)) if vals.size else float("nan")


def evaluate_samples(samples: Sequence[np.ndarray], fractions: Sequence[float], seed: int = 0, loops: int = 2) -> dict[str, Any]:
    """Run paired offline proxy evaluation and aggregate per ``(arm, fraction)``."""
    if not samples:
        raise ValueError("at least one sample is required")
    records: list[dict[str, Any]] = []
    geom = DORY2_4B
    for sample_i, sample in enumerate(samples):
        x = _matrix(sample)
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
                recovery = (loss_drop - loss) / gap if gap > EPS else float("nan")
                effective = len(vec)
                records.append({
                    "sample": sample_i, "arm": arm, "fraction": frac, "loss": loss, "recovery": float(recovery),
                    "L": length, "slots_target": slots, "slots_effective": effective,
                    "effective_ratio": float(length / max(effective, 1)), "span_coverage": packed["span_coverage"],
                    "verbatim_position_coverage": packed["verbatim_position_coverage"],
                    "positions_monotonic": bool(len(pos) < 2 or bool(np.all(np.diff(pos) > 0.0))),
                    "position_min": float(pos.min()) if len(pos) else None, "position_max": float(pos.max()) if len(pos) else None,
                    "effective_rank_before": rank_before, "effective_rank_after": effective_rank(vec) if len(vec) else 0.0,
                    "rms_before": float(_row_rms(x).mean()), "rms_after": float(_row_rms(vec).mean()) if len(vec) else 0.0,
                    "kv_last_loop_before_bytes": kv_last0, "kv_last_loop_after_bytes": geom.full_attn_kv_bytes(effective, loops, "last_loop"),
                    "kv_per_loop_before_bytes": kv_loop0, "kv_per_loop_after_bytes": geom.full_attn_kv_bytes(effective, loops, "per_loop"),
                    "gdp_state_bytes_delta": 0, "decode_think_tokens": length, "decode_think_tokens_saved": 0,
                    "compression_ms": compress_ms,
                })
    cells = []
    for arm in ALL_ARMS:
        for fraction in fractions:
            rows = [r for r in records if r["arm"] == arm and r["fraction"] == float(fraction)]
            if not rows:
                continue
            numeric = {k: _mean([r[k] for r in rows]) for k in rows[0] if isinstance(rows[0].get(k), (int, float)) and k not in ("sample", "fraction")}
            numeric.update({
                "arm": arm, "fraction": float(fraction), "n": len(rows),
                "positions_monotonic_all": all(r["positions_monotonic"] for r in rows),
                "nominal_ratio": 1.0 / max(1.0 - float(fraction), EPS),
            })
            cells.append(numeric)
    return {
        "proxy": "offline_cpu_cosine_attention_reconstruction_mse_not_pass@1",
        "geometry": "Dory2.0 Euclidean/RMSNorm hybrid GDP+GQA (not nGPT unit hypersphere)",
        "n_samples": len(samples), "fractions": [float(f) for f in fractions], "loops": loops, "cells": cells, "records": records,
        "decode_note": "post-CoT compression cannot reduce decode tokens already generated inside <think>; it reduces later KV/prefill/attention context only",
        "gdp_note": "Gated DeltaProduct recurrent state size is constant in sequence length; measured KV deltas apply to full-attention slots only",
    }
