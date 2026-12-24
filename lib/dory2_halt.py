"""Trainable post-output halting head for Dory2.0-4B (F2, CPU).

Trains an L2-regularized logistic head on post-output token features to predict
whether shallow loop depth ``k_low`` already agrees with deeper ``k_high``:
``y = 1[argmax(logits_low) == argmax(logits_high)]``.

Dory2.0 layer accounting (config.json SHA d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be):
  effective_layers(K) = 14 + 24*K + 14 = 28 + 24*K  (K in {1, 2, 3, 4}).
Layer savings are a structural proxy, NOT real GPU wall-clock inference savings.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DORY2_N_IN = 14
DORY2_N_REC = 24
DORY2_N_OUT = 14
DORY2_VALID_LOOPS = (1, 2, 3, 4)
VALID_COST_MODELS = ("loop_delta", "probe_wasted")
VALID_SUPERVISIONS = ("argmax", "gain")


def effective_layers(loops: int) -> int:
    if loops not in DORY2_VALID_LOOPS:
        raise ValueError(f"loops must be in {DORY2_VALID_LOOPS}, got {loops!r}")
    return DORY2_N_IN + DORY2_N_REC * loops + DORY2_N_OUT


def expected_effective_layers(
    exit_rate: float,
    k_low: int = 1,
    k_high: int = 2,
    cost_model: str = "loop_delta",
) -> float:
    """Expected Dory2.0 layers/token when ``exit_rate`` of tokens halt at ``k_low``."""
    if not (0.0 <= exit_rate <= 1.0):
        raise ValueError(f"exit_rate must be in [0, 1], got {exit_rate}")
    if k_low not in DORY2_VALID_LOOPS or k_high not in DORY2_VALID_LOOPS or k_low >= k_high:
        raise ValueError(f"Require 1 <= k_low < k_high <= 4, got ({k_low}, {k_high})")
    l_low = effective_layers(k_low)
    delta = effective_layers(k_high) - l_low
    if cost_model == "loop_delta":
        extra = delta
    elif cost_model == "probe_wasted":
        extra = delta + DORY2_N_OUT
    else:
        raise ValueError(f"Unknown cost_model={cost_model!r}; expected {VALID_COST_MODELS}")
    return float(l_low + extra * (1.0 - exit_rate))


def layer_savings_vs_high(
    exit_rate: float,
    k_low: int = 1,
    k_high: int = 2,
    cost_model: str = "loop_delta",
) -> float:
    """Theoretical fraction of ``k_high`` layers saved (structural proxy only)."""
    l_high = effective_layers(k_high)
    return float((l_high - expected_effective_layers(exit_rate, k_low, k_high, cost_model)) / l_high)


@dataclass
class HaltHead:
    """Serializable post-output logistic halting head with train-only normalization."""

    weights: list[float]
    bias: float
    mean: list[float]
    std: list[float]
    k_low: int = 1
    k_high: int = 2
    threshold: float = 0.5
    train_pos_rate: float = 0.5
    supervision: str = "argmax"

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.std, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        z = np.clip(((x - mu) / sd) @ w + self.bias, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HaltHead":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _valid_binary(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value in (0, 1)


def _validate_supervision(supervision: str) -> None:
    if supervision not in VALID_SUPERVISIONS:
        raise ValueError(f"Unknown supervision={supervision!r}; expected {VALID_SUPERVISIONS}")


def gain_halt_label(record: Mapping[str, Any]) -> int:
    """TaH2 gain target: 0 when scaling fixes a shallow error, otherwise 1 (safe to halt)."""
    if "correct_low" not in record or "correct_high" not in record:
        raise ValueError("gain supervision requires correct_low and correct_high")
    low = record["correct_low"]
    high = record["correct_high"]
    if not _valid_binary(low) or not _valid_binary(high):
        raise ValueError("correct_low and correct_high must be 0 or 1")
    return 0 if int(low) == 0 and int(high) == 1 else 1


def _validate_feature_vector(value: Any, *, where: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: features must be a non-empty list of finite numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in value):
        raise ValueError(f"{where}: features must be a non-empty list of finite numbers")
    return [float(v) for v in value]


def load_traces_jsonl(path: str | Path, *, supervision: str = "argmax") -> list[dict[str, Any]]:
    _validate_supervision(supervision)
    rows: list[dict[str, Any]] = []
    feature_dim: int | None = None
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            where = f"{path}:{line_no}"
            required = ("task_id", "features", "label") if supervision == "argmax" else ("task_id", "features")
            if any(k not in obj for k in required):
                raise ValueError(f"{where}: require {', '.join(required)}")
            if obj["task_id"] is None or str(obj["task_id"]) == "":
                raise ValueError(f"{where}: task_id must be non-empty")
            if "label" in obj:
                if not _valid_binary(obj["label"]):
                    raise ValueError(f"{where}: label must be 0 or 1")
                obj["label"] = int(obj["label"])
            elif supervision == "argmax":
                raise ValueError(f"{where}: require task_id, features, label")
            for key in ("correct_low", "correct_high"):
                if key in obj:
                    if not _valid_binary(obj[key]):
                        raise ValueError(f"{where}: {key} must be 0 or 1")
                    obj[key] = int(obj[key])
                elif supervision == "gain":
                    raise ValueError(f"{where}: gain supervision requires correct_low and correct_high")
            features = _validate_feature_vector(obj["features"], where=where)
            if feature_dim is None:
                feature_dim = len(features)
            elif len(features) != feature_dim:
                raise ValueError(f"{where}: inconsistent feature dimension")
            obj["features"] = features
            rows.append(obj)
    return rows


def split_by_task(
    records: Sequence[Mapping[str, Any]],
    *,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Group-preserving split by ``task_id`` so no task leaks across train/val/test."""
    if not (0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0 and val_frac + test_frac < 1.0):
        raise ValueError("Require val_frac >= 0, test_frac >= 0, val_frac + test_frac < 1")
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_task.setdefault(str(rec["task_id"]), []).append(dict(rec))
    task_ids = sorted(by_task.keys())
    if len(task_ids) < 3:
        raise ValueError(f"Need at least 3 distinct task_ids to split, got {len(task_ids)}")
    rng = random.Random(seed)
    rng.shuffle(task_ids)

    n = len(task_ids)
    n_test = max(1, int(round(n * test_frac))) if test_frac > 0 else 0
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    if n_test + n_val >= n:
        n_test = 1 if test_frac > 0 else 0
        n_val = 1 if val_frac > 0 and n - n_test > 1 else 0

    test_ids = set(task_ids[:n_test])
    val_ids = set(task_ids[n_test : n_test + n_val])
    train_ids = set(task_ids[n_test + n_val :])

    return {
        "train": [r for tid in sorted(train_ids) for r in by_task[tid]],
        "val": [r for tid in sorted(val_ids) for r in by_task[tid]],
        "test": [r for tid in sorted(test_ids) for r in by_task[tid]],
    }


def _to_xy(records: Sequence[Mapping[str, Any]], *, supervision: str = "argmax") -> tuple[np.ndarray, np.ndarray]:
    _validate_supervision(supervision)
    if not records:
        raise ValueError("Empty record split")
    try:
        x = np.asarray([r["features"] for r in records], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Features must form a rectangular numeric matrix") from exc
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty feature matrix, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Features must be finite numbers")
    if supervision == "gain":
        labels = [gain_halt_label(r) for r in records]
    else:
        labels = [r.get("label") for r in records]
        if any(not _valid_binary(v) for v in labels):
            raise ValueError("Labels must be 0 or 1")
    y = np.asarray(labels, dtype=np.float64)
    return x, y


def fit_halt_head(
    train_records: Sequence[Mapping[str, Any]],
    *,
    k_low: int = 1,
    k_high: int = 2,
    lr: float = 0.2,
    l2: float = 1e-2,
    epochs: int = 300,
    supervision: str = "argmax",
) -> HaltHead:
    """Fit L2-regularized logistic halting head on CPU using train split only."""
    _validate_supervision(supervision)
    x, y = _to_xy(train_records, supervision=supervision)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xn = (x - mu) / sd

    w = np.zeros(xn.shape[1], dtype=np.float64)
    b = 0.0
    n = float(len(y))
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(xn @ w + b, -40.0, 40.0)))
        diff = p - y
        w -= lr * ((xn.T @ diff) / n + l2 * w)
        b -= lr * float(diff.mean())

    return HaltHead(
        weights=w.tolist(),
        bias=float(b),
        mean=mu.tolist(),
        std=sd.tolist(),
        k_low=k_low,
        k_high=k_high,
        threshold=0.5,
        train_pos_rate=float(y.mean()),
        supervision=supervision,
    )


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    s = [float(v) for v in scores]
    y = [int(v) for v in labels]
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(s)), key=lambda i: s[i])
    ranks = [0.0] * len(s)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return float((sum(r for r, yi in zip(ranks, y) if yi == 1) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    return float(sum((float(p) - int(y)) ** 2 for p, y in zip(probs, labels)) / len(labels)) if labels else 0.0


def log_loss(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-12) -> float:
    if not labels:
        return 0.0
    total = 0.0
    for p, y in zip(probs, labels):
        q = min(1.0 - eps, max(eps, float(p)))
        total += -(int(y) * math.log(q) + (1 - int(y)) * math.log(1.0 - q))
    return float(total / len(labels))


def ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    if not labels:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        pf = min(1.0, max(0.0, float(p)))
        bins[min(n_bins - 1, int(pf * n_bins))].append((pf, int(y)))
    return float(
        sum(
            (len(b) / len(labels)) * abs(sum(y for _, y in b) / len(b) - sum(p for p, _ in b) / len(b))
            for b in bins
            if b
        )
    )


def threshold_sweep(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    k_low: int = 1,
    k_high: int = 2,
    cost_model: str = "loop_delta",
    n_thresholds: int = 21,
) -> list[dict[str, Any]]:
    p = [float(v) for v in probs]
    y = [int(v) for v in labels]
    n = len(y)
    rows: list[dict[str, Any]] = []
    for i in range(n_thresholds):
        th = i / float(n_thresholds - 1)
        exited = [idx for idx, pi in enumerate(p) if pi >= th]
        exit_rate = len(exited) / float(n)
        prec = (sum(y[idx] for idx in exited) / float(len(exited))) if exited else None
        agree = 1.0 if not exited else (1.0 - exit_rate) + exit_rate * float(prec)
        rows.append(
            {
                "threshold": th,
                "exit_rate": exit_rate,
                "exit_precision": prec,
                "answer_agreement": agree,
                "accuracy_drop": 1.0 - agree,
                "expected_layers": expected_effective_layers(exit_rate, k_low, k_high, cost_model),
                "layer_savings_vs_high": layer_savings_vs_high(exit_rate, k_low, k_high, cost_model),
            }
        )
    return rows


def select_threshold(
    val_records: Sequence[Mapping[str, Any]],
    head: HaltHead,
    *,
    min_agreement: float = 0.95,
    cost_model: str = "loop_delta",
) -> float:
    """Pick threshold on ``val`` maximizing theoretical layer savings under ``min_agreement``."""
    x, y = _to_xy(val_records, supervision=head.supervision)
    probs = head.predict_proba(x).tolist()
    sweep = threshold_sweep(
        probs, y.astype(int).tolist(), k_low=head.k_low, k_high=head.k_high, cost_model=cost_model, n_thresholds=101
    )
    feasible = [r for r in sweep if r["answer_agreement"] >= min_agreement]
    best = max(feasible, key=lambda r: (r["layer_savings_vs_high"], r["threshold"])) if feasible else sweep[-1]
    return float(best["threshold"])


def evaluate_head(
    records: Sequence[Mapping[str, Any]],
    head: HaltHead,
    *,
    cost_model: str = "loop_delta",
) -> dict[str, Any]:
    """Offline evaluation of ``head`` vs constant-prior control on ``records``."""
    x, y_f = _to_xy(records, supervision=head.supervision)
    y = y_f.astype(int).tolist()
    probs = head.predict_proba(x).tolist()
    prior_probs = [head.train_pos_rate] * len(y)

    exited = [i for i, pi in enumerate(probs) if pi >= head.threshold]
    exit_rate = len(exited) / float(len(y))
    prec = (sum(y[i] for i in exited) / float(len(exited))) if exited else None
    agree = 1.0 if not exited else (1.0 - exit_rate) + exit_rate * float(prec)
    sweep = threshold_sweep(probs, y, k_low=head.k_low, k_high=head.k_high, cost_model=cost_model)

    correctness_metrics: dict[str, Any] = {}
    if all("correct_low" in r and "correct_high" in r for r in records):
        raw_correctness = [r["correct_low"] for r in records] + [r["correct_high"] for r in records]
        if any(not _valid_binary(v) for v in raw_correctness):
            raise ValueError("correct_low and correct_high must be 0 or 1")
        lows = [int(r["correct_low"]) for r in records]
        highs = [int(r["correct_high"]) for r in records]
        halt_correct = [lows[i] if probs[i] >= head.threshold else highs[i] for i in range(len(y))]
        gain_cases = [i for i in range(len(y)) if lows[i] == 0 and highs[i] == 1]
        captured = [i for i in gain_cases if probs[i] < head.threshold]
        accuracy_low = sum(lows) / float(len(lows))
        accuracy_high = sum(highs) / float(len(highs))
        halt_accuracy = sum(halt_correct) / float(len(halt_correct))
        correctness_metrics = {
            "accuracy_low": accuracy_low,
            "accuracy_high": accuracy_high,
            "halt_accuracy": halt_accuracy,
            "accuracy_delta_vs_low": halt_accuracy - accuracy_low,
            "accuracy_delta_vs_high": halt_accuracy - accuracy_high,
            "gain_capture_rate": (len(captured) / float(len(gain_cases))) if gain_cases else None,
        }

    return {
        "n_tokens": len(y),
        "n_tasks": len({str(r["task_id"]) for r in records}),
        "pos_rate": sum(y) / float(len(y)),
        "k_low": head.k_low,
        "k_high": head.k_high,
        "cost_model": cost_model,
        "threshold": head.threshold,
        "auroc": auroc(probs, y),
        "brier": brier_score(probs, y),
        "log_loss": log_loss(probs, y),
        "ece": ece(probs, y),
        "control_prior_brier": brier_score(prior_probs, y),
        "control_prior_log_loss": log_loss(prior_probs, y),
        "at_threshold": {
            "exit_rate": exit_rate,
            "exit_precision": prec,
            "answer_agreement": agree,
            "accuracy_drop": 1.0 - agree,
            "expected_layers_loop_delta": expected_effective_layers(exit_rate, head.k_low, head.k_high, "loop_delta"),
            "layer_savings_loop_delta": layer_savings_vs_high(exit_rate, head.k_low, head.k_high, "loop_delta"),
            "expected_layers_probe_wasted": expected_effective_layers(exit_rate, head.k_low, head.k_high, "probe_wasted"),
            "layer_savings_probe_wasted": layer_savings_vs_high(exit_rate, head.k_low, head.k_high, "probe_wasted"),
        },
        "sweep": sweep,
        **correctness_metrics,
    }


def make_synthetic_traces(
    *,
    n_tasks: int = 30,
    tokens_per_task: int = 16,
    dim: int = 8,
    seed: int = 0,
    include_correctness: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic synthetic per-token post-output traces for CPU demos/tests."""
    rng = np.random.default_rng(seed)
    correctness_rng = np.random.default_rng(seed + 1_000_003)
    true_w = rng.normal(0.0, 1.0, size=dim)
    rows: list[dict[str, Any]] = []
    for t in range(n_tasks):
        task_bias = float(rng.normal(0.0, 0.4))
        for tok in range(tokens_per_task):
            feat = rng.normal(0.0, 1.0, size=dim)
            logit = float(feat @ true_w) + task_bias + float(rng.normal(0.0, 0.5))
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            label = int(rng.random() < prob)
            row = {
                "task_id": f"synth_task_{t:03d}",
                "token_idx": tok,
                "features": [round(float(v), 5) for v in feat],
                "label": label,
            }
            if include_correctness:
                correct_high = int(correctness_rng.random() < min(0.95, max(0.05, prob)))
                row["correct_low"] = int(correct_high and correctness_rng.random() < 0.72)
                row["correct_high"] = correct_high
            rows.append(row)
    return rows
