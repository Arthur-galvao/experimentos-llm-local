"""Phase F2 v2: a trained per-token stopping decider on post-output-block states.

Motivation
----------
The zero-shot F2 probes were refuted on Dory 1.0 4B: ``lm_head(h_loop1)`` top-1
agreement with L2 was 0.0% (mean cos 0.036-0.038). ``h_loop1`` is the state
*before* the output block, so it is not in the space ``lm_head`` was trained to
read. The 2026 looped-LM literature (Think-at-Hard, TaH2, LoopFormer, InfiLoop)
says adaptive depth pays only when the decider is *trained*.

This prototype therefore trains on the state *after* the output block:
``h_out(L1)`` = hidden state produced by the 16 output sublayers after one loop.
Per-token label: ``y = 1[argmax(lm_head(h_out(L1))) == argmax(L2 logits)]``, i.e.
"L1 already agrees with L2". At inference the head exits after L1 when
``P(y=1) >= threshold``, otherwise it pays for loop 2.

Layer accounting (DoryConfig defaults n_in=16, n_rec=40, n_out=16):
  L1 = 16 + 40 + 16 =  72 sublayers
  L2 = 16 + 80 + 16 = 112 sublayers
  E[layers](exit_rate) = 72 + (112 - 72) * (1 - exit_rate)   # cost_model=loop_delta
with a ``probe_wasted`` sensitivity model that charges the re-run output block
(72 + (40+16) * (1 - exit_rate)), matching f2_adaptive_loops_bench.py's
output-probe accounting. lm_head MACs are excluded from the layer count (same
convention as the F2 bench).

Modes
-----
  collect        torch: run Dory L1/L2, dump per-token h_out(L1) features + label
  train          torch: fit a linear or 2-layer MLP head on the dumped features
  eval           torch: score a checkpoint, report AUROC/ECE/sweep/Pareto
  dry-run-sweep  stdlib only: exercise the metric + sweep code on synthetic scores

The metrics/sweep half of this module is pure stdlib and runs on CPU without
torch; only the three torch modes import torch, lazily.

Examples
--------
  python scripts/f2_train_post_output_decider.py --mode dry-run-sweep
  python scripts/f2_train_post_output_decider.py --mode collect \
      --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --prompt-limit 4 \
      --output-jsonl results/f2_decider_features.jsonl
  python scripts/f2_train_post_output_decider.py --mode train \
      --features-jsonl results/f2_decider_features.jsonl --arch mlp \
      --checkpoint results/f2_decider_head.pt
  python scripts/f2_train_post_output_decider.py --mode eval \
      --features-jsonl results/f2_decider_features.jsonl \
      --checkpoint results/f2_decider_head.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Dory 1.0 4B dimensions (same defaults as f2_adaptive_loops_bench.py)
# ---------------------------------------------------------------------------

DEFAULT_DIMS = {
    "n_in": 16,
    "n_rec": 40,
    "n_out": 16,
    "vocab_size": 131072,
    "hidden_size": 2560,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "intermediate_size": 7168,
}

VALID_MODES = ("collect", "train", "eval", "dry-run-sweep")
VALID_ARCHS = ("linear", "mlp")
VALID_CONF_FEATURES = ("none", "margin_entropy", "top1_margin_entropy")
VALID_COST_MODELS = ("loop_delta", "probe_wasted")


def fixed_sublayers(loops: int, dims: dict | None = None) -> int:
    """Sublayers executed per token for a fixed loop count (lm_head excluded)."""
    d = dims or DEFAULT_DIMS
    return int(d["n_in"] + int(loops) * d["n_rec"] + d["n_out"])


def expected_effective_layers(
    exit_rate: float, dims: dict | None = None, cost_model: str = "loop_delta"
) -> float:
    """Expected sublayers/token for an L1/L2 stopping decider.

    ``exit_rate`` is the fraction of tokens that accept L1.
    ``loop_delta`` (default): escalation costs only L2 - L1 = n_rec, so
    E = L1 + n_rec * (1 - exit_rate) and E(0)=72, E(1)=112.
    ``probe_wasted``: the L1 output block is thrown away on escalation, so
    E = L1 + (n_rec + n_out) * (1 - exit_rate) (the F2 bench's output probe).
    """
    if not 0.0 <= float(exit_rate) <= 1.0:
        raise ValueError(f"exit_rate must be in [0, 1], got {exit_rate}")
    d = dims or DEFAULT_DIMS
    l1 = fixed_sublayers(1, d)
    if cost_model == "loop_delta":
        extra = fixed_sublayers(2, d) - l1
    elif cost_model == "probe_wasted":
        extra = int(d["n_rec"] + d["n_out"])
    else:
        raise ValueError(f"unknown cost_model {cost_model!r}; valid: {VALID_COST_MODELS}")
    return float(l1 + extra * (1.0 - float(exit_rate)))


def compute_savings_vs_l2(
    exit_rate: float, dims: dict | None = None, cost_model: str = "loop_delta"
) -> float:
    """Fraction of fixed-L2 sublayers saved, ``(L2 - E) / L2``."""
    d = dims or DEFAULT_DIMS
    l2 = fixed_sublayers(2, d)
    return float((l2 - expected_effective_layers(exit_rate, d, cost_model)) / l2)


# ---------------------------------------------------------------------------
# Metrics (pure stdlib; CPU; no torch)
# ---------------------------------------------------------------------------

def _validate_pairs(scores, labels) -> tuple[list[float], list[int]]:
    s = [float(x) for x in scores]
    y = [int(v) for v in labels]
    if len(s) != len(y):
        raise ValueError(f"scores/labels length mismatch: {len(s)} vs {len(y)}")
    for v in y:
        if v not in (0, 1):
            raise ValueError(f"labels must be 0/1, got {v}")
    return s, y


def auroc(scores, labels) -> float | None:
    """Area under the ROC curve with tie-aware (average) ranks.

    Scores are oriented so that a *higher* score means label 1. Returns ``None``
    when only one class is present (AUROC is undefined).
    """
    s, y = _validate_pairs(scores, labels)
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
        avg_rank = (i + j) / 2.0 + 1.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(r for r, label in zip(ranks, y) if label == 1)
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(probs, labels) -> float:
    """Mean squared error of probabilities against 0/1 labels."""
    p, y = _validate_pairs(probs, labels)
    if not p:
        return 0.0
    return float(sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(p))


def log_loss(probs, labels, eps: float = 1e-12) -> float:
    """Binary cross-entropy of probabilities (clipped to ``[eps, 1-eps]``)."""
    p, y = _validate_pairs(probs, labels)
    if not p:
        return 0.0
    total = 0.0
    for pi, yi in zip(p, y):
        q = min(1.0 - eps, max(eps, pi))
        total += -(yi * math.log(q) + (1 - yi) * math.log(1.0 - q))
    return float(total / len(p))


def ece(probs, labels, n_bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    p, y = _validate_pairs(probs, labels)
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    for pi in p:
        if not 0.0 <= pi <= 1.0:
            raise ValueError(f"probabilities must be in [0, 1], got {pi}")
    if not p:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for pi, yi in zip(p, y):
        bins[min(n_bins - 1, int(pi * n_bins))].append((pi, yi))
    err = 0.0
    for bucket in bins:
        if not bucket:
            continue
        conf = sum(pi for pi, _ in bucket) / len(bucket)
        acc = sum(yi for _, yi in bucket) / len(bucket)
        err += (len(bucket) / len(p)) * abs(acc - conf)
    return float(err)


def confidence_features(probs) -> dict:
    """Top-1 prob, top1-top2 margin and entropy from a probability vector."""
    vals = [float(p) for p in probs]
    top2 = sorted(vals, reverse=True)[:2]
    p1 = top2[0] if top2 else 0.0
    p2 = top2[1] if len(top2) > 1 else 0.0
    entropy = -sum(p * math.log(p) for p in vals if p > 0.0)
    return {"top1_prob": float(p1), "margin": float(p1 - p2), "entropy": float(entropy)}


# ---------------------------------------------------------------------------
# Threshold sweep / Pareto frontier (pure stdlib)
# ---------------------------------------------------------------------------

def default_thresholds(n_thresholds: int = 101) -> list[float]:
    if n_thresholds < 2:
        raise ValueError(f"n_thresholds must be >= 2, got {n_thresholds}")
    return [i / (n_thresholds - 1) for i in range(n_thresholds)]


def threshold_sweep(
    scores,
    labels,
    thresholds=None,
    *,
    n_thresholds: int = 101,
    dims: dict | None = None,
    cost_model: str = "loop_delta",
) -> list[dict]:
    """Exit at L1 iff ``score >= threshold``; one row per threshold (descending).

    Row fields:
      exit_rate                fraction of tokens that accept L1
      exit_precision           P(y=1 | exit); ``None`` when nothing exits
      agree_recall             exited-and-agree / all agreeing tokens
      answer_agreement_vs_l2   final answer equals L2's: (1-r) + r*precision
      accuracy_drop_vs_l2      ``1 - answer_agreement_vs_l2``
      effective_layers_per_token, compute_savings_vs_l2
    """
    s, y = _validate_pairs(scores, labels)
    if not s:
        raise ValueError("threshold_sweep needs at least one token")
    d = dims or DEFAULT_DIMS
    ths = list(thresholds) if thresholds is not None else default_thresholds(n_thresholds)
    n = len(s)
    n_pos = sum(y)
    rows: list[dict] = []
    for t in ths:
        t = float(t)
        exited = [i for i, si in enumerate(s) if si >= t]
        n_exit = len(exited)
        exit_rate = n_exit / n
        correct = sum(y[i] for i in exited)
        precision = (correct / n_exit) if n_exit else None
        agreement = 1.0 if n_exit == 0 else (1.0 - exit_rate) + exit_rate * precision
        eff = expected_effective_layers(exit_rate, d, cost_model)
        rows.append({
            "threshold": t,
            "n_exit": n_exit,
            "exit_rate": float(exit_rate),
            "exit_precision": (float(precision) if precision is not None else None),
            "agree_recall": (float(correct / n_pos) if n_pos else None),
            "answer_agreement_vs_l2": float(agreement),
            "accuracy_drop_vs_l2": float(1.0 - agreement),
            "effective_layers_per_token": eff,
            "compute_savings_vs_l2": compute_savings_vs_l2(exit_rate, d, cost_model),
        })
    rows.sort(key=lambda r: -r["threshold"])
    return rows


def pareto_frontier(
    rows: list[dict],
    *,
    savings_key: str = "compute_savings_vs_l2",
    drop_key: str = "accuracy_drop_vs_l2",
) -> list[dict]:
    """Non-dominated rows: maximise savings while minimising accuracy drop."""
    if not rows:
        return []
    frontier: list[dict] = []
    for r in rows:
        dominated = False
        for o in rows:
            at_least_as_good = o[savings_key] >= r[savings_key] and o[drop_key] <= r[drop_key]
            strictly_better = o[savings_key] > r[savings_key] or o[drop_key] < r[drop_key]
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(r)
    # de-duplicate identical (savings, drop) points, keeping the highest threshold
    seen: set[tuple[float, float]] = set()
    unique: list[dict] = []
    for r in sorted(frontier, key=lambda x: (x[savings_key], -x[drop_key])):
        key = (round(r[savings_key], 9), round(r[drop_key], 9))
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def pick_operating_point(
    rows: list[dict], max_accuracy_drop: float = 0.01
) -> dict | None:
    """Best-savings row whose accuracy drop is within budget (else least drop)."""
    if not rows:
        return None
    feasible = [r for r in rows if r["accuracy_drop_vs_l2"] <= max_accuracy_drop]
    pool = feasible or rows
    return max(pool, key=lambda r: (r["compute_savings_vs_l2"], -r["threshold"]))


# ---------------------------------------------------------------------------
# Dry-run sweep: pure stdlib end-to-end demo (no torch, no model, no data)
# ---------------------------------------------------------------------------

def synthetic_scores(
    n: int = 4096, pos_rate: float = 0.7, seed: int = 42
) -> tuple[list[float], list[int]]:
    """Deterministic, overlapping score distributions for a plausible decider."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if not 0.0 < pos_rate < 1.0:
        raise ValueError(f"pos_rate must be in (0, 1), got {pos_rate}")
    rng = random.Random(int(seed))
    scores: list[float] = []
    labels: list[int] = []
    for _ in range(n):
        y = 1 if rng.random() < pos_rate else 0
        raw = rng.gauss(0.74 if y else 0.36, 0.17)
        scores.append(min(1.0, max(0.0, raw)))
        labels.append(y)
    return scores, labels


def dry_run_sweep(
    *,
    n: int = 4096,
    pos_rate: float = 0.7,
    seed: int = 42,
    n_thresholds: int = 21,
    max_accuracy_drop: float = 0.01,
    cost_model: str = "loop_delta",
    dims: dict | None = None,
) -> dict:
    scores, labels = synthetic_scores(n=n, pos_rate=pos_rate, seed=seed)
    rows = threshold_sweep(
        scores, labels, n_thresholds=n_thresholds, dims=dims, cost_model=cost_model
    )
    frontier = pareto_frontier(rows)
    best = pick_operating_point(rows, max_accuracy_drop=max_accuracy_drop)
    return {
        "mode": "dry-run-sweep",
        "n": n,
        "positive_rate": sum(labels) / len(labels),
        "seed": seed,
        "cost_model": cost_model,
        "auroc": auroc(scores, labels),
        "ece": ece(scores, labels),
        "brier": brier_score(scores, labels),
        "log_loss": log_loss(scores, labels),
        "fixed_layers": {"L1": fixed_sublayers(1, dims), "L2": fixed_sublayers(2, dims)},
        "sweep": rows,
        "pareto": frontier,
        "operating_point": best,
    }


# ---------------------------------------------------------------------------
# Feature I/O (stdlib)
# ---------------------------------------------------------------------------

def load_feature_rows(path: str | Path) -> list[dict]:
    """Read a JSONL dump of ``{"features": [...], "label": 0|1, ...}`` rows."""
    rows: list[dict] = []
    dim = None
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            feats = obj.get("features")
            label = obj.get("label")
            if not isinstance(feats, list) or not feats:
                raise ValueError(f"{path}:{lineno}: missing non-empty 'features' list")
            if dim is None:
                dim = len(feats)
            elif len(feats) != dim:
                raise ValueError(f"{path}:{lineno}: feature dim {len(feats)} != {dim}")
            if label not in (0, 1):
                raise ValueError(f"{path}:{lineno}: 'label' must be 0/1, got {label!r}")
            rows.append({**obj, "features": [float(v) for v in feats], "label": int(label)})
    if not rows:
        raise ValueError(f"{path}: no feature rows")
    return rows


def _split_indices(n: int, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    if not 0.0 <= val_frac < 1.0:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")
    idx = list(range(n))
    random.Random(int(seed)).shuffle(idx)
    n_val = int(round(n * val_frac))
    return idx[n_val:], idx[:n_val]  # train, val


# ---------------------------------------------------------------------------
# Torch path (lazy imports so --help and dry-run-sweep work without torch)
# ---------------------------------------------------------------------------

def _import_torch():
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "PyTorch is required for --mode collect/train/eval (not for dry-run-sweep)."
        ) from exc
    return torch


def _import_dory():
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    torch = _import_torch()
    from lib import dory as dory_mod

    _ = torch
    return dory_mod


PROMPTS = [
    "Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number (0-indexed).",
    "Write a Python function `two_sum(nums, target)` that returns the indices of two numbers adding up to `target`.",
    "Write a Python function `is_palindrome(s)` that checks whether `s` is a palindrome ignoring non-alphanumeric characters.",
    "Write a Python function `binary_search(arr, x)` that returns the index of `x` in sorted `arr` or -1.",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` pairs.",
    "Explain dynamic programming in two sentences, then give the recurrence for edit distance.",
]


def encode_prompt(tokenizer, text: str) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:  # noqa: BLE001 - template may not accept enable_thinking
            pass
    if callable(getattr(tokenizer, "__call__", None)):
        try:
            ids = tokenizer(text, return_tensors="pt")["input_ids"].tolist()[0]
        except Exception:  # noqa: BLE001
            ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(x) for x in ids]


def _conf_feature_vector(probs_row, conf_features: str) -> list[float]:
    """probs_row is a 1-D torch tensor of vocabulary probabilities."""
    torch = _import_torch()
    top2 = torch.topk(probs_row, k=2)
    p1 = float(top2.values[0].item())
    p2 = float(top2.values[1].item())
    margin = p1 - p2
    if conf_features == "none":
        return []
    if conf_features == "margin_entropy":
        entropy = float(-(probs_row * probs_row.clamp_min(1e-12).log()).sum().item())
        return [margin, entropy]
    if conf_features == "top1_margin_entropy":
        entropy = float(-(probs_row * probs_row.clamp_min(1e-12).log()).sum().item())
        return [p1, margin, entropy]
    raise ValueError(f"unknown conf_features {conf_features!r}")


def run_collect(args) -> dict:
    torch = _import_torch()
    dory = _import_dory()
    if not args.output_jsonl:
        raise SystemExit("--mode collect needs --output-jsonl")
    model, tokenizer = dory.load_dory(
        args.model,
        n_loops=2,
        kv_cache_mode="last_loop",
        torch_dtype="bfloat16",
        device_map="auto",
    )
    model.eval()
    device = next(model.parameters()).device
    prompts = PROMPTS[: max(1, int(args.prompt_limit))]
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = n_agree = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for pi, prompt in enumerate(prompts):
            ids = torch.tensor([encode_prompt(tokenizer, prompt)], dtype=torch.long, device=device)
            ids = ids[:, : int(args.max_seq_len)]
            with torch.no_grad():
                out1 = model(input_ids=ids, use_cache=False, n_loops=1, output_hidden_states=True)
                h_out1 = out1.hidden_states[-1]  # post-output-block state, L1
                logits1 = out1.logits
                logits2 = model(input_ids=ids, use_cache=False, n_loops=2).logits
            top1_l1 = logits1.argmax(dim=-1)[0]
            top1_l2 = logits2.argmax(dim=-1)[0]
            start = min(int(args.skip_first), ids.shape[1])
            for pos in range(start, ids.shape[1]):
                label = int(top1_l1[pos].item() == top1_l2[pos].item())
                hidden = [round(float(v), 6) for v in h_out1[0, pos].float().cpu().tolist()]
                if args.conf_features != "none":
                    probs = torch.softmax(logits1[0, pos].float(), dim=-1)
                    hidden.extend(_conf_feature_vector(probs, args.conf_features))
                fh.write(json.dumps({
                    "prompt_idx": pi,
                    "pos": pos,
                    "label": label,
                    "top1_l1": int(top1_l1[pos].item()),
                    "top1_l2": int(top1_l2[pos].item()),
                    "features": hidden,
                }) + "\n")
                n_rows += 1
                n_agree += label
            print(f"[F2 collect] prompt {pi}: {ids.shape[1]} positions, tokens written so far {n_rows}")
    report = {
        "mode": "collect",
        "model": args.model,
        "n_rows": n_rows,
        "positive_rate": (n_agree / n_rows) if n_rows else None,
        "feature_dim": (len(hidden) if n_rows else None),
        "conf_features": args.conf_features,
        "output_jsonl": str(out_path),
        "kv_cache_mode": "last_loop",
    }
    print(f"[F2 collect] wrote {n_rows} rows to {out_path} (positive rate {report['positive_rate']})")
    return report


def _build_head(in_dim: int, arch: str, hidden: int):
    torch = _import_torch()
    import torch.nn as nn

    if arch == "linear":
        return nn.Linear(in_dim, 1)
    if arch == "mlp":
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
    raise ValueError(f"unknown arch {arch!r}; valid: {VALID_ARCHS}")


def _head_logits(head, x):
    return head(x).squeeze(-1)


def _metrics_from_scores(scores: list[float], labels: list[int]) -> dict:
    return {
        "auroc": auroc(scores, labels),
        "ece": ece(scores, labels),
        "brier": brier_score(scores, labels),
        "log_loss": log_loss(scores, labels),
    }


def run_train(args) -> dict:
    torch = _import_torch()
    if not args.features_jsonl or not args.checkpoint:
        raise SystemExit("--mode train needs --features-jsonl and --checkpoint")
    rows = load_feature_rows(args.features_jsonl)
    in_dim = len(rows[0]["features"])
    train_idx, val_idx = _split_indices(len(rows), args.val_frac, args.seed)

    x_all = torch.tensor([r["features"] for r in rows], dtype=torch.float32)
    y_all = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp_min(1e-6)
    x_train = (x_train - mean) / std

    torch.manual_seed(int(args.seed))
    head = _build_head(in_dim, args.arch, args.head_hidden)
    opt = torch.optim.Adam(head.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(int(args.seed))
    history: list[dict] = []
    for epoch in range(1, int(args.epochs) + 1):
        head.train()
        perm = torch.randperm(x_train.shape[0], generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, perm.numel(), int(args.batch_size)):
            batch = perm[start:start + int(args.batch_size)]
            opt.zero_grad()
            loss = loss_fn(_head_logits(head, x_train[batch]), y_train[batch])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        entry = {"epoch": epoch, "train_loss": epoch_loss / max(1, n_batches)}
        if val_idx:
            entry.update(_eval_split(head, x_all, y_all, val_idx, mean, std))
        history.append(entry)
        if args.verbose:
            print(f"[F2 train] epoch {epoch}: {entry}")

    final = history[-1]
    if val_idx and "auroc" in final:
        print(f"[F2 train] val AUROC={final['auroc']} ECE={final['ece']} "
              f"Brier={final['brier']} loss={final['val_loss']}")
    else:
        print(f"[F2 train] final train loss={final['train_loss']} (no val split)")

    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": head.state_dict(),
        "arch": args.arch,
        "in_dim": in_dim,
        "head_hidden": int(args.head_hidden),
        "feature_mean": mean,
        "feature_std": std,
        "conf_features": args.conf_features,
        "history": history,
        "config": {
            "epochs": int(args.epochs), "lr": float(args.lr),
            "batch_size": int(args.batch_size), "val_frac": float(args.val_frac),
            "weight_decay": float(args.weight_decay), "seed": int(args.seed),
        },
    }, checkpoint)
    print(f"[F2 train] wrote {checkpoint}")
    return {"mode": "train", "checkpoint": str(checkpoint), "feature_dim": in_dim,
            "n_train": len(train_idx), "n_val": len(val_idx), "history": history}


def _eval_split(head, x_all, y_all, idx, mean, std) -> dict:
    torch = _import_torch()
    head.eval()
    with torch.no_grad():
        x = (x_all[idx] - mean) / std
        probs = torch.sigmoid(_head_logits(head, x))
        loss = float(torch.nn.functional.binary_cross_entropy(probs, y_all[idx]).item())
    p = probs.tolist()
    y = [int(v) for v in y_all[idx].tolist()]
    return {"val_loss": loss, **_metrics_from_scores(p, y)}


def run_eval(args) -> dict:
    torch = _import_torch()
    if not args.features_jsonl or not args.checkpoint:
        raise SystemExit("--mode eval needs --features-jsonl and --checkpoint")
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    except Exception:  # noqa: BLE001 - older/newer torch weights_only defaults
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rows = load_feature_rows(args.features_jsonl)
    in_dim = int(ckpt["in_dim"])
    if len(rows[0]["features"]) != in_dim:
        raise SystemExit(
            f"feature dim mismatch: rows have {len(rows[0]['features'])}, checkpoint expects {in_dim}"
        )
    head = _build_head(in_dim, ckpt["arch"], int(ckpt["head_hidden"]))
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    x = torch.tensor([r["features"] for r in rows], dtype=torch.float32)
    x = (x - ckpt["feature_mean"]) / ckpt["feature_std"]
    with torch.no_grad():
        scores = torch.sigmoid(_head_logits(head, x)).tolist()
    labels = [r["label"] for r in rows]
    rows_sweep = threshold_sweep(
        scores, labels, n_thresholds=args.n_thresholds, cost_model=args.cost_model
    )
    frontier = pareto_frontier(rows_sweep)
    best = pick_operating_point(rows_sweep, max_accuracy_drop=args.max_accuracy_drop)
    report = {
        "mode": "eval",
        "checkpoint": str(args.checkpoint),
        "features_jsonl": str(args.features_jsonl),
        "n": len(rows),
        "positive_rate": sum(labels) / len(labels),
        "cost_model": args.cost_model,
        **_metrics_from_scores(scores, labels),
        "fixed_layers": {"L1": fixed_sublayers(1), "L2": fixed_sublayers(2)},
        "sweep": rows_sweep,
        "pareto": frontier,
        "operating_point": best,
    }
    _print_report(report)
    return report


# ---------------------------------------------------------------------------
# Reporting / CLI
# ---------------------------------------------------------------------------

def _print_report(report: dict) -> None:
    print(f"[F2] mode={report['mode']} n={report.get('n')} "
          f"pos_rate={report.get('positive_rate')} cost_model={report.get('cost_model')}")
    print(f"[F2] AUROC={_fmt(report.get('auroc'))} ECE={_fmt(report.get('ece'))} "
          f"Brier={_fmt(report.get('brier'))} log_loss={_fmt(report.get('log_loss'))}")
    print(f"{'thresh':>7} {'exit%':>7} {'prec':>7} {'agree%':>8} "
          f"{'drop%':>7} {'layers':>8} {'save%':>7}")
    for r in report.get("sweep", []):
        print(f"{r['threshold']:7.3f} {100 * r['exit_rate']:7.2f} "
              f"{_fmt(r['exit_precision'], pct=True):>7} "
              f"{100 * r['answer_agreement_vs_l2']:8.2f} "
              f"{100 * r['accuracy_drop_vs_l2']:7.2f} "
              f"{r['effective_layers_per_token']:8.2f} "
              f"{100 * r['compute_savings_vs_l2']:7.2f}")
    print("[F2] Pareto frontier (compute savings vs accuracy drop):")
    for r in report.get("pareto", []):
        print(f"  thresh={r['threshold']:.3f} save={100 * r['compute_savings_vs_l2']:.2f}% "
              f"drop={100 * r['accuracy_drop_vs_l2']:.2f}% "
              f"layers={r['effective_layers_per_token']:.2f} exit={100 * r['exit_rate']:.2f}%")
    best = report.get("operating_point")
    if best:
        print(f"[F2] operating point: thresh={best['threshold']:.3f} "
              f"save={100 * best['compute_savings_vs_l2']:.2f}% "
              f"drop={100 * best['accuracy_drop_vs_l2']:.2f}% "
              f"layers={best['effective_layers_per_token']:.2f}")


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.2f}" if pct else f"{value:.4f}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="F2 v2: train/evaluate a per-token stopping decider on Dory's post-output-block state.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=VALID_MODES, default="dry-run-sweep",
                   help="collect (torch), train (torch), eval (torch), or dry-run-sweep (stdlib)")
    # shared / data
    p.add_argument("--features-jsonl", default=None,
                   help="feature dump: one JSON object per token with 'features' and 'label'")
    p.add_argument("--output-jsonl", default=None, help="collect output path")
    p.add_argument("--checkpoint", default=None, help="head checkpoint path (train writes, eval reads)")
    p.add_argument("--output-json", default=None, help="optional JSON report path")
    # collect
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                   help="HF repo or local path of the base Dory model")
    p.add_argument("--prompt-limit", type=int, default=4, help="built-in prompts to run")
    p.add_argument("--max-seq-len", type=int, default=512, help="truncate each prompt to this many tokens")
    p.add_argument("--skip-first", type=int, default=0, help="skip the first N positions of each prompt")
    p.add_argument("--conf-features", choices=VALID_CONF_FEATURES, default="margin_entropy",
                   help="extra features from lm_head(h_out(L1)): margin/entropy and optional top1")
    # train / eval
    p.add_argument("--arch", choices=VALID_ARCHS, default="linear", help="stopping head architecture")
    p.add_argument("--head-hidden", type=int, default=128, help="hidden width for --arch mlp")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", action="store_true")
    # sweep
    p.add_argument("--n-thresholds", type=int, default=21)
    p.add_argument("--cost-model", choices=VALID_COST_MODELS, default="loop_delta",
                   help="loop_delta: E=72+40*(1-exit); probe_wasted: E=72+56*(1-exit)")
    p.add_argument("--max-accuracy-drop", type=float, default=0.01,
                   help="accuracy-drop budget for the recommended operating point")
    p.add_argument("--n-synthetic", type=int, default=4096, help="dry-run-sweep token count")
    p.add_argument("--pos-rate", type=float, default=0.7, help="dry-run-sweep positive rate")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "dry-run-sweep":
        report = dry_run_sweep(
            n=args.n_synthetic, pos_rate=args.pos_rate, seed=args.seed,
            n_thresholds=args.n_thresholds, max_accuracy_drop=args.max_accuracy_drop,
            cost_model=args.cost_model,
        )
        _print_report(report)
    elif args.mode == "collect":
        report = run_collect(args)
        _print_report({**report, "sweep": []})
    elif args.mode == "train":
        report = run_train(args)
    elif args.mode == "eval":
        report = run_eval(args)
    else:  # pragma: no cover - argparse restricts choices
        raise SystemExit(f"unknown mode {args.mode}")
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[F2] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
