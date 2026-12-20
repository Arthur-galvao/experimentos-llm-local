"""F2 spherical Move-37: zero-training inference optimizations for Dory 1.0 4B.

Dory is an nGPT (unit-sphere) looped transformer: 16 input sublayers, a 40-sublayer
recurrent middle block run for ``n_loops`` passes, then 16 output sublayers.
Fixed cost per token (sublayers, lm_head excluded): L1 = 16+40+16 = 72,
L2 = 16+80+16 = 112. This bench implements three empirical, zero-training modes
(all optionally stacked on a LoRA merged via ``merge_and_unload()``):

1. ``probe_calibration`` -- offline calibration only. On greedy decode, for every
   token compute L1 logits (output block + lm_head on the loop-1 state) and L2
   logits, and record ``cos_in_l1 = cosine(h_in, h_loop1)`` (geodesic step angle
   on the sphere), ``l1_l2_agree``, ``l1_top1_prob`` and ``l1_margin``. Then
   report AUROC / correlations / agreement-by-decile of ``cos_in_l1`` vs
   agreement, and the exact ``cos_thresh`` whose accepted subset
   (``cos >= thresh``) reaches >=95% L1/L2 agreement. The probe's output-block
   run is wasted (it is overwritten by the final L2 output run under the
   ``last_loop`` cache); that waste is calibration-only, not part of the gate.
   Defaults: 2 problems x 256 tokens (see ``--probe-*`` below).

2. ``geodesic_gate`` -- zero-cost adaptive exit. Run input + loop 1 -> ``h1``.
   Compute ``cos(h_in, h1)``: one hidden-dim dot product, ZERO extra sublayers
   and ZERO extra lm_head (both states live on the unit sphere, so the cosine
   is a single dot). If ``cos >= --cos-thresh`` exit at L1 (72 sublayers);
   else run loop 2 (112 sublayers, no wasted output block -- the decision is
   made before any output/lm_head work, so break-even escalation rate is 100%
   in sublayer terms: E = 72 + 40*p_esc <= 112 always).

3. ``l1_think_l2_code`` / ``l2_think_l1_code`` -- phase-asymmetric routing.
   Detect the ``</think>`` token on the fly during decode; before it appears
   the token is in the think phase, after it in the code phase.
   ``l1_think_l2_code``: L1 (72) inside think, L2 (112) after ``</think>``.
   ``l2_think_l1_code``: L2 inside think, L1 after ``</think>``.
   The step that predicts ``</think>`` itself still counts as think; the
   following steps are code.

KV cache: ``recurrent_kv_cache_mode="last_loop"`` with ``past_seen_tokens``
held fixed within a step and ``seen_tokens`` advanced once at step end, exactly
as in ``lib/dory.py`` DoryModel.forward / ``scripts/f2_adaptive_loops_bench.py``
(the manual StepRunner below replicates that forward block-for-block, so
forced-escalation logits reproduce fixed-L2 logits; checked in --tiny-cpu-test).

CLI defaults for the generic modes are --n-problems 6 / --max-new-tokens 1024.
For probe_calibration the effective budget is
``min(--n-problems, --probe-n-problems)`` x ``min(--max-new-tokens,
--probe-max-new-tokens)`` with probe defaults 2 x 256, so an explicit smaller
generic cap is always respected.

Examples:
  python scripts/f2_spherical_move37_bench.py --modes probe_calibration
  python scripts/f2_spherical_move37_bench.py --modes geodesic_gate --cos-thresh 0.90
  python scripts/f2_spherical_move37_bench.py \
      --modes l1,l2,geodesic_gate,l1_think_l2_code,l2_think_l1_code --lora-path <adapter>
  python scripts/f2_spherical_move37_bench.py --tiny-cpu-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Pure-Python layer accounting + statistics (no torch needed; used by --help)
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

VALID_MODES = (
    "l1",
    "l2",
    "probe_calibration",
    "geodesic_gate",
    "l1_think_l2_code",
    "l2_think_l1_code",
)
FIXED_LOOPS = {"l1": 1, "l2": 2}
PHASE_MODES = ("l1_think_l2_code", "l2_think_l1_code")


def _attn_linear_macs(dims: dict) -> float:
    h = dims["hidden_size"]
    q = dims["num_attention_heads"] * dims["head_dim"]
    kv = dims["num_key_value_heads"] * dims["head_dim"]
    return float(h * q + 2 * h * kv + h * q + q * h)


def _mlp_macs(dims: dict) -> float:
    return float(3 * dims["hidden_size"] * dims["intermediate_size"])


def lm_head_equiv_sublayers(dims: dict) -> float:
    avg_layer = 0.5 * (_attn_linear_macs(dims) + _mlp_macs(dims))
    return float(dims["vocab_size"] * dims["hidden_size"]) / avg_layer


def layer_math(dims: dict) -> dict:
    n_in, n_rec, n_out = dims["n_in"], dims["n_rec"], dims["n_out"]
    eq = lm_head_equiv_sublayers(dims)
    fixed = {k: n_in + k * n_rec + n_out for k in (1, 2)}
    return {
        "dims": dict(dims),
        "fixed_sublayers_per_token": {"L1": fixed[1], "L2": fixed[2]},
        "geodesic_gate": {
            "accept_l1_sublayers": fixed[1],
            "escalated_l2_sublayers": fixed[2],
            "extra_lm_head_calls_on_probe": 0,
            "probe_cost": "1 hidden-dim dot product (cos on unit sphere), 0 sublayers",
            "expected_sublayers": f"{fixed[1]} + {int(n_rec)}*p_esc",
            "breakeven_p_esc_vs_L2_sublayers_only": 1.0,
            "breakeven_p_esc_vs_L2_incl_lm_head_macs": 1.0,
            "note": "decision precedes output block/lm_head, so escalation wastes nothing",
        },
        "probe_calibration": {
            "sublayers_per_token": n_in + 2 * n_rec + 2 * n_out,
            "lm_head_calls_per_token": 2,
            "note": "offline calibration only: L1 output-block probe is wasted on "
                    "escalation (overwritten by final L2 output run, last_loop cache)",
        },
        "phase_asymmetric": {
            "l1_think_l2_code": "72 sublayers/token in think, 112 after </think>",
            "l2_think_l1_code": "112 sublayers/token in think, 72 after </think>",
        },
        "lm_head_equiv_sublayers": round(eq, 4),
    }


def decide_geodesic(cos_in_l1: float, cos_thresh: float) -> bool:
    """True = exit at L1, False = escalate to loop 2."""
    return float(cos_in_l1) >= float(cos_thresh)


def phase_loops(mode: str, in_think: bool) -> int:
    """Loops for a phase-asymmetric mode given the current phase."""
    if mode == "l1_think_l2_code":
        return 1 if in_think else 2
    if mode == "l2_think_l1_code":
        return 2 if in_think else 1
    raise ValueError(f"not a phase mode: {mode!r}")


# --- calibration statistics (pure python) -----------------------------------

def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 6) if xs else None


def _quantiles(xs, qs=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> dict:
    s = sorted(float(x) for x in xs)
    if not s:
        return {str(q): None for q in qs}
    out = {}
    for q in qs:
        pos = q * (len(s) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        out[str(q)] = round(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo), 6)
    return out


def pearson(xs, ys) -> float | None:
    xs, ys = [float(x) for x in xs], [float(y) for y in ys]
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    return round(sxy / math.sqrt(sxx * syy), 6)


def _rankdata(xs) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # 1-based ranks i+1..j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson(_rankdata(list(xs)), _rankdata(list(ys)))


def auroc(scores, labels) -> float | None:
    """Mann-Whitney AUROC with tie-averaged ranks; score=cos, label=l1_l2_agree."""
    scores = [float(s) for s in scores]
    labels = [1 if lab else 0 for lab in labels]
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(scores)
    sum_pos = sum(r for r, lab in zip(ranks, labels) if lab)
    return round((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 6)


def agreement_by_decile(records, n_bins: int = 10) -> list[dict]:
    """Quantile bins by cos_in_l1 (decile 0 = lowest cos), agreement per bin."""
    recs = sorted(records, key=lambda r: float(r["cos_in_l1"]))
    n = len(recs)
    out = []
    for b in range(n_bins):
        chunk = recs[b * n // n_bins:(b + 1) * n // n_bins]
        if not chunk:
            continue
        out.append({
            "decile": b,
            "n": len(chunk),
            "cos_min": round(float(chunk[0]["cos_in_l1"]), 6),
            "cos_max": round(float(chunk[-1]["cos_in_l1"]), 6),
            "mean_cos_in_l1": _mean(r["cos_in_l1"] for r in chunk),
            "l1_l2_agreement": _mean(1.0 if r["l1_l2_agree"] else 0.0 for r in chunk),
            "mean_l1_top1_prob": _mean(r["l1_top1_prob"] for r in chunk),
            "mean_l1_margin": _mean(r["l1_margin"] for r in chunk),
        })
    return out


def find_cos_thresholds(records, target: float = 0.95) -> dict:
    """Exact observed cos thresholds meeting the target agreement.

    ``cos_thresh_95_subset``: candidate threshold (an observed cos value)
    maximising coverage ``P(cos >= t)`` subject to
    ``agreement | cos >= t >= target`` -- i.e. the most L1 exits allowed
    while accepted tokens still agree with L2 at >=95%.
    ``cos_thresh_95_gated``: same, but subject to overall gated agreement
    vs pure L2 (accepted-and-agree plus escalated, over all tokens) >= target.
    Efficient descending sweep over unique cos values.
    """
    total = len(records)
    empty = {"cos_thresh_95_subset": None, "cos_thresh_95_gated": None,
             "coverage_at_subset_thresh": None, "subset_agreement_at_thresh": None,
             "gated_agreement_at_subset_thresh": None,
             "coverage_at_gated_thresh": None, "gated_agreement_at_gated_thresh": None,
             "subset_agreement_at_gated_thresh": None, "target": target,
             "n_tokens": total, "overall_l1_l2_agreement": None}
    if total == 0:
        return empty
    overall_agree = sum(1 for r in records if r["l1_l2_agree"])
    recs = sorted(records, key=lambda r: float(r["cos_in_l1"]), reverse=True)
    best_subset = best_gated = None  # (coverage, thresh, subset_agree, gated_agree)
    cum_n = cum_agree = 0
    i = 0
    while i < total:
        t = float(recs[i]["cos_in_l1"])
        j = i
        while j < total and float(recs[j]["cos_in_l1"]) == t:
            cum_n += 1
            cum_agree += 1 if recs[j]["l1_l2_agree"] else 0
            j += 1
        subset_agree = cum_agree / cum_n
        gated_agree = (total - (cum_n - cum_agree)) / total
        coverage = cum_n / total
        if subset_agree >= target and (best_subset is None or coverage > best_subset[0]):
            best_subset = (coverage, t, subset_agree, gated_agree)
        if gated_agree >= target and (best_gated is None or coverage > best_gated[0]):
            best_gated = (coverage, t, subset_agree, gated_agree)
        i = j

    def _pack(best):
        if best is None:
            return (None, None, None, None)
        return (round(best[1], 6), round(best[0], 6), round(best[2], 6), round(best[3], 6))

    st, sc, sa, sg = _pack(best_subset)
    gt, gc, gsa, gg = _pack(best_gated)
    return {
        "cos_thresh_95_subset": st,
        "cos_thresh": st,
        "cos_thresh_95_gated": gt,
        "coverage_at_subset_thresh": sc,
        "subset_agreement_at_thresh": sa,
        "gated_agreement_at_subset_thresh": sg,
        "coverage_at_gated_thresh": gc,
        "gated_agreement_at_gated_thresh": gg,
        "subset_agreement_at_gated_thresh": gsa,
        "target": target,
        "n_tokens": total,
        "overall_l1_l2_agreement": round(overall_agree / total, 6),
        "note": "subset: agreement among cos>=thresh (>=target, max coverage); "
                "gated: agreement of the gated policy vs pure L2 overall (>=target, max coverage)",
    }


def calibration_summary(records, target: float = 0.95) -> dict:
    cos = [float(r["cos_in_l1"]) for r in records]
    agree = [1 if r["l1_l2_agree"] else 0 for r in records]
    probs = [float(r["l1_top1_prob"]) for r in records]
    return {
        "n_tokens": len(records),
        "overall_l1_l2_agreement": _mean(agree),
        "auroc_cos_vs_agree": auroc(cos, agree),
        "pearson_cos_vs_agree": pearson(cos, agree),
        "spearman_cos_vs_agree": spearman(cos, agree),
        "pearson_cos_vs_l1_top1_prob": pearson(cos, probs),
        "mean_cos_when_agree": _mean(c for c, a in zip(cos, agree) if a),
        "mean_cos_when_disagree": _mean(c for c, a in zip(cos, agree) if not a),
        "mean_l1_top1_prob": _mean(probs),
        "mean_l1_margin": _mean(r["l1_margin"] for r in records),
        "cos_quantiles": _quantiles(cos),
        "agreement_by_decile": agreement_by_decile(records),
        "thresholds": find_cos_thresholds(records, target=target),
    }


PROMPTS = [
    "Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number (0-indexed).",
    "Write a Python function `two_sum(nums, target)` that returns the indices of two numbers adding up to `target`.",
    "Write a Python function `is_palindrome(s)` that checks whether string `s` is a palindrome ignoring non-alphanumeric characters.",
    "Write a Python function `binary_search(arr, x)` that returns the index of `x` in sorted list `arr` or -1 if not present.",
    "Write a Python function `merge_intervals(intervals)` that merges all overlapping intervals in a list of `[start, end]` pairs.",
    "Explain dynamic programming in two sentences, then give the recurrence for edit distance.",
    "Write a Python function `quickselect(arr, k)` returning the k-th smallest element.",
    "Write a Python function `topological_sort(graph)` using Kahn's algorithm.",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="F2 spherical Move-37: probe calibration, zero-cost geodesic gate, "
                    "and phase-asymmetric loop routing on Dory 1.0 4B (nGPT).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                   help="HF repo or local path of the base Dory model")
    p.add_argument("--lora-path", default=None,
                   help="optional PEFT adapter dir; merged via merge_and_unload() when possible")
    p.add_argument("--modes", default="l1,l2,probe_calibration,geodesic_gate,l1_think_l2_code,l2_think_l1_code",
                   help="comma-separated subset of: l1,l2,probe_calibration,geodesic_gate,"
                        "l1_think_l2_code,l2_think_l1_code")
    p.add_argument("--cos-thresh", type=float, default=0.90,
                   help="geodesic_gate: exit at L1 iff cos(h_in, h_loop1) >= this")
    p.add_argument("--n-problems", type=int, default=6, help="number of built-in prompts to run")
    p.add_argument("--max-new-tokens", type=int, default=1024,
                   help="generated tokens per prompt (generic modes)")
    p.add_argument("--probe-n-problems", type=int, default=2,
                   help="probe_calibration cap on problems (effective = min(--n-problems, this))")
    p.add_argument("--probe-max-new-tokens", type=int, default=256,
                   help="probe_calibration cap on tokens/problem "
                        "(effective = min(--max-new-tokens, this))")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); >0 enables sampling")
    p.add_argument("--top-p", type=float, default=0.95, help="top-p used when temperature > 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", default=None, help="optional path to write the full JSON report")
    p.add_argument("--tiny-cpu-test", action="store_true",
                   help="run a tiny random DoryConfig on CPU (no download): checks cache-exact "
                        "geodesic escalation vs fixed L1/L2 and all modes")
    return p.parse_args(argv)


def validate_modes(raw: str) -> list[str]:
    modes = [m.strip() for m in raw.split(",") if m.strip()]
    bad = [m for m in modes if m not in VALID_MODES]
    if bad:
        raise SystemExit(f"unknown modes {bad}; valid: {list(VALID_MODES)}")
    if not modes:
        raise SystemExit("--modes must list at least one mode")
    return modes


def probe_budget(args) -> tuple[int, int]:
    """Effective (n_problems, max_new_tokens) for probe_calibration."""
    return (max(1, min(int(args.n_problems), int(args.probe_n_problems))),
            max(1, min(int(args.max_new_tokens), int(args.probe_max_new_tokens))))


# ---------------------------------------------------------------------------
# Torch path (lazy imports so `--help` works without torch)
# ---------------------------------------------------------------------------

def _import_dory():
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyTorch is required for real/tiny runs (not for --help).") from exc
    from lib import dory as dory_mod

    return dory_mod


def _unwrap_backbone(model):
    """Return (DoryForCausalLM-like model, backbone, lm_head) tolerating PEFT wrappers."""
    m = model
    for _ in range(3):
        base = getattr(m, "base_model", None)
        inner = getattr(base, "model", None) if base is not None else None
        if inner is not None and hasattr(inner, "backbone"):
            m = inner
            break
        if hasattr(m, "backbone"):
            break
        if base is not None and hasattr(base, "backbone"):
            m = base
            break
        break
    backbone = m.backbone
    return m, backbone, m.lm_head


class StepRunner:
    """Manual DoryModel.forward replication with per-token spherical routing.

    Replicates lib/dory.py DoryModel.forward exactly (input block once;
    recurrent: h = justnorm(state + input_h) then 40 sublayers, state =
    justnorm(h); output block once), but decides loop count per step from
    cos(h_in, h_loop1) (geodesic_gate), the phase (phase modes), or always
    computes both L1 and L2 logits (probe_calibration). h_in is the state
    after the input block; h_loop1/2 are the justnormed loop states.
    Cache: DoryLoopCache(last_loop); past_seen_tokens fixed within a step.
    """

    def __init__(self, model, *, cos_thresh: float):
        import torch

        self.torch = torch
        self.dory = _import_dory()
        self.causal_lm, self.backbone, self.lm_head = _unwrap_backbone(model)
        cfg = self.backbone.config
        self.n_in, self.n_rec = int(cfg.n_input_layers), int(cfg.n_recurrent_layers)
        self.n_out = int(cfg.n_output_layers)
        self.layers = self.backbone.layers
        self.cos_thresh = float(cos_thresh)
        self.justnorm = self.dory.justnorm

    def _run_layers(self, layer_list, h, position_ids, cache, loop_idx, is_last, past_seen, stats):
        for layer in layer_list:
            h = layer(h, position_ids, cache, loop_idx, is_last, past_seen, None)
        stats["sublayers"] += len(layer_list) * h.shape[1]
        return h

    def _recurrent_once(self, state, input_h, position_ids, cache, loop_idx, past_seen, stats):
        h = self.justnorm(state.float() + input_h.float()).to(state.dtype)
        h = self._run_layers(self.layers[self.n_in:self.n_in + self.n_rec],
                             h, position_ids, cache, loop_idx, False, past_seen, stats)
        return self.justnorm(h)

    def _run_output(self, state, position_ids, cache, past_seen, stats):
        return self._run_layers(self.layers[self.n_in + self.n_rec:], state,
                                position_ids, cache, 0, True, past_seen, stats)

    def _logits_from_state(self, state, position_ids, cache, past_seen, stats):
        """Output block + lm_head at the LAST position. Returns (logits_last_row, conf)."""
        torch = self.torch
        h_out = self._run_output(state, position_ids, cache, past_seen, stats)
        logits = self.lm_head(h_out[:, -1:, :])
        stats["lm_head_calls"] += 1
        return logits[0, -1], self._conf(logits[0, -1])

    def _cos_in_loop1(self, input_h, h1):
        torch = self.torch
        cos = torch.nn.functional.cosine_similarity(
            input_h.float(), h1.float(), dim=-1)  # [batch, seq]; 1 dot on the sphere
        return [float(v) for v in cos[0].tolist()]

    def _conf(self, logits_row) -> dict:
        torch = self.torch
        probs = torch.softmax(logits_row.float(), dim=-1)
        top2 = torch.topk(probs, k=2)
        p1, p2 = float(top2.values[0].item()), float(top2.values[1].item())
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        return {"top1_prob": p1, "margin": p1 - p2, "entropy": ent,
                "top1_id": int(top2.indices[0].item())}

    def run_step(self, input_ids, position_ids, cache, mode: str, *, in_think: bool = True):
        """One forward step (prefill S>1 or decode S=1).

        Returns (logits_last_row, stats). stats carries cos_in_l1 (last
        position), loops_used, sublayer/lm_head counts, and -- for
        probe_calibration -- a probe_record (last position: the position
        whose logits produce the next generated token).
        """
        torch = self.torch
        stats = {"sublayers": 0, "lm_head_calls": 0, "loops_used": 0,
                 "cos_in_l1": None, "cos_in_l1_all": None, "probe_record": None,
                 "geodesic_exit_l1": None, "in_think": bool(in_think)}
        past_seen = int(cache.seen_tokens)

        with torch.no_grad():
            h = self.backbone.embeddings(input_ids)
            h = self._run_layers(self.layers[:self.n_in], h, position_ids, cache, 0, True, past_seen, stats)
            input_h = h
            h1 = self._recurrent_once(input_h, input_h, position_ids, cache, 0, past_seen, stats)
            cos_all = self._cos_in_loop1(input_h, h1)
            cos_last = cos_all[-1]
            stats["cos_in_l1"] = float(cos_last)
            stats["cos_in_l1_all"] = cos_all

            def _loop2_and_final() -> tuple:
                h2 = self._recurrent_once(h1, input_h, position_ids, cache, 1, past_seen, stats)
                return self._logits_from_state(h2, position_ids, cache, past_seen, stats)

            if mode == "l1":
                logits, _ = self._logits_from_state(h1, position_ids, cache, past_seen, stats)
                stats["loops_used"] = 1
            elif mode == "l2":
                logits, _ = _loop2_and_final()
                stats["loops_used"] = 2
            elif mode == "probe_calibration":
                # L1 probe (output block + lm_head on h1; wasted on escalation,
                # overwritten by the final run under last_loop), then real L2.
                _, conf_l1 = self._logits_from_state(h1, position_ids, cache, past_seen, stats)
                logits, conf_l2 = _loop2_and_final()
                stats["loops_used"] = 2
                stats["probe_record"] = {
                    "cos_in_l1": float(cos_last),
                    "l1_l2_agree": bool(conf_l1["top1_id"] == conf_l2["top1_id"]),
                    "l1_top1_prob": float(conf_l1["top1_prob"]),
                    "l1_margin": float(conf_l1["margin"]),
                    "l1_top1_id": int(conf_l1["top1_id"]),
                    "l2_top1_id": int(conf_l2["top1_id"]),
                    "l2_top1_prob": float(conf_l2["top1_prob"]),
                    "l2_margin": float(conf_l2["margin"]),
                }
            elif mode == "geodesic_gate":
                if decide_geodesic(cos_last, self.cos_thresh):
                    stats["geodesic_exit_l1"] = True
                    logits, _ = self._logits_from_state(h1, position_ids, cache, past_seen, stats)
                    stats["loops_used"] = 1
                else:
                    stats["geodesic_exit_l1"] = False
                    logits, _ = _loop2_and_final()
                    stats["loops_used"] = 2
            elif mode in PHASE_MODES:
                loops = phase_loops(mode, in_think)
                if loops == 1:
                    logits, _ = self._logits_from_state(h1, position_ids, cache, past_seen, stats)
                else:
                    logits, _ = _loop2_and_final()
                stats["loops_used"] = loops
            else:  # validate_modes guards this
                raise ValueError(f"unknown mode {mode!r}")
            cache.seen_tokens = past_seen + int(input_ids.shape[1])
            stats["final_top1_id"] = int(logits.argmax().item())
            return logits, stats


def _sample_next(logits_row, temperature: float, top_p: float, generator):
    import torch

    if temperature <= 0.0:
        return int(logits_row.argmax().item())
    probs = torch.softmax(logits_row.float() / float(temperature), dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=0)
        keep = cum - sorted_probs < top_p
        sorted_probs = sorted_probs * keep
        sorted_probs = sorted_probs / sorted_probs.sum()
        pick = torch.multinomial(sorted_probs, 1, generator=generator).item()
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, 1, generator=generator).item())


def resolve_think_ids(tokenizer):
    """(think_start_id, think_end_id) for ``<think>``/``</think>``, or (None, None)."""
    if tokenizer is None:
        return None, None

    def _one(tok_str):
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(conv):
            try:
                v = conv(tok_str)
                if isinstance(v, int) and v >= 0:
                    return int(v)
            except Exception:  # noqa: BLE001
                pass
        enc = getattr(tokenizer, "encode", None)
        if callable(enc):
            try:
                ids = enc(tok_str, add_special_tokens=False)
            except TypeError:
                ids = enc(tok_str)
            if ids and len(ids) == 1:
                return int(ids[0])
        return None

    return _one("<think>"), _one("</think>")


def _initial_in_think(prompt_ids, start_id, end_id) -> bool:
    """Think phase until ``</think>`` appears. Default True (pre-</think> segment)."""
    ids = [int(x) for x in prompt_ids]
    last_end = max((i for i, t in enumerate(ids) if t == end_id), default=-1) if end_id is not None else -1
    last_start = max((i for i, t in enumerate(ids) if t == start_id), default=-1) if start_id is not None else -1
    if last_end < 0:
        return True
    return last_start > last_end


def _seen_end_think_text(generated_ids, tokenizer) -> bool:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return False
    try:
        return "</think>" in tokenizer.decode(generated_ids)
    except Exception:  # noqa: BLE001
        return False


def generate_with_mode(runner, prompt_ids, tokenizer, *, mode, max_new_tokens,
                       temperature, top_p, seed, lm_head_eq,
                       think_start_id=None, think_end_id=None):
    import torch

    dory = runner.dory
    device = next(runner.backbone.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cache = dory.DoryLoopCache(mode="last_loop")
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    eos = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
    in_think = _initial_in_think(prompt_ids, think_start_id, think_end_id)

    generated: list[int] = []
    phases: list[bool] = []  # phase of the step that predicted each generated token
    t0 = time.perf_counter()
    cur_logits, prefill_stats = runner.run_step(ids, pos, cache, mode, in_think=in_think)
    step_stats = [prefill_stats]  # step_stats[k] produced generated[k]
    end_think_at = None
    for _ in range(int(max_new_tokens)):
        nxt = _sample_next(cur_logits, temperature, top_p, gen)
        generated.append(nxt)
        phases.append(bool(in_think))
        if len(generated) >= int(max_new_tokens):
            break
        if eos is not None and nxt == int(eos):
            break
        if in_think and ((think_end_id is not None and nxt == int(think_end_id))
                         or (think_end_id is None and _seen_end_think_text(generated, tokenizer))):
            in_think = False
            end_think_at = len(generated) - 1
        step_ids = torch.tensor([[nxt]], dtype=torch.long, device=device)
        positions = torch.tensor([[cache.seen_tokens]], dtype=torch.long, device=device)
        cur_logits, st = runner.run_step(step_ids, positions, cache, mode, in_think=in_think)
        step_stats.append(st)
    wall = time.perf_counter() - t0

    n_steps = max(1, len(step_stats))
    loops_hist = [s["loops_used"] for s in step_stats]
    decode_stats = step_stats[1:]
    sublayers = sum(s["sublayers"] for s in step_stats)
    lm_calls = sum(s["lm_head_calls"] for s in step_stats)
    cos_vals = [s["cos_in_l1"] for s in step_stats if s.get("cos_in_l1") is not None]
    probe_records = []
    for idx, s in enumerate(step_stats):
        if s.get("probe_record") is not None:
            rec = dict(s["probe_record"])
            if idx < len(generated):
                rec["generated_token_id"] = int(generated[idx])
                rec["in_think"] = bool(phases[idx]) if idx < len(phases) else None
            probe_records.append(rec)
    think_idx = [i for i, p in enumerate(phases) if p]
    code_idx = [i for i, p in enumerate(phases) if not p]

    def _phase_rate(idxs, loops):
        return round(sum(1 for i in idxs if loops_hist[i] == loops) / len(idxs), 6) if idxs else None

    geodesic_exits = [s.get("geodesic_exit_l1") for s in step_stats]
    return {
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated) if tokenizer is not None and hasattr(tokenizer, "decode") else None,
        "n_generated_tokens": len(generated),
        "wall_seconds": round(wall, 4),
        "tokens_per_second": round(len(generated) / wall, 4) if wall > 0 else None,
        "effective_layers_per_token": round(sublayers / n_steps, 4),
        "effective_layers_per_generated_token_excl_prefill": (
            round(sum(s["sublayers"] for s in decode_stats) / max(1, len(decode_stats)), 4)
            if decode_stats else None),
        "lm_head_calls_per_token": round(lm_calls / n_steps, 4),
        "effective_sublayer_equiv_per_token_incl_lm_head": round(
            sublayers / n_steps + (lm_calls / n_steps) * lm_head_eq, 4),
        "prefill_sublayers": prefill_stats["sublayers"],
        "l1_exit_rate": round(loops_hist.count(1) / max(1, len(loops_hist)), 6),
        "l2_rate": round(loops_hist.count(2) / max(1, len(loops_hist)), 6),
        "loops_used_hist": loops_hist,
        "mean_cos_in_l1": _mean(cos_vals),
        "cos_in_l1_quantiles": _quantiles(cos_vals),
        "geodesic_l1_exit_rate": (
            round(sum(1 for e in geodesic_exits if e) / max(1, len(geodesic_exits)), 6)
            if any(e is not None for e in geodesic_exits) else None),
        "phase": {
            "end_think_token_found": bool(end_think_at is not None
                                          or (think_end_id is not None and think_end_id in generated)),
            "end_think_at_generated_idx": end_think_at,
            "n_think_tokens": len(think_idx),
            "n_code_tokens": len(code_idx),
            "mean_loops_in_think": _mean(loops_hist[i] for i in think_idx),
            "mean_loops_in_code": _mean(loops_hist[i] for i in code_idx),
            "l1_rate_in_think": _phase_rate(think_idx, 1),
            "l1_rate_in_code": _phase_rate(code_idx, 1),
            "l2_rate_in_think": _phase_rate(think_idx, 2),
            "l2_rate_in_code": _phase_rate(code_idx, 2),
        },
        "probe_records": probe_records,
    }


def load_real_model(args):
    dory = _import_dory()
    model, tokenizer = dory.load_dory(args.model, n_loops=2, kv_cache_mode="last_loop",
                                      torch_dtype="bfloat16", device_map="auto")
    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_path)
        try:
            model = model.merge_and_unload()
            print(f"[Move37] LoRA merged via merge_and_unload(): {args.lora_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[Move37] WARNING: merge_and_unload failed ({exc}); continuing with PEFT wrapper.")
    model.eval()
    return model, tokenizer


def encode_prompt(tokenizer, text: str, device):
    import torch  # noqa: F401

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
        except Exception:  # noqa: BLE001
            pass
    if callable(getattr(tokenizer, "__call__", None)):
        try:
            ids = tokenizer(text, return_tensors="pt")["input_ids"].tolist()[0]
        except Exception:  # noqa: BLE001
            ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(x) for x in ids]


def _prefix_agreement(a_prompts, b_prompts):
    num = den = exact = 0
    for pa, pb in zip(a_prompts, b_prompts):
        ga, gb = pa["generated_ids"], pb["generated_ids"]
        m = min(len(ga), len(gb))
        shared = next((i for i in range(m) if ga[i] != gb[i]), m)
        num += shared
        den += max(len(ga), len(gb), 1)
        exact += int(ga == gb)
    return {"prefix_token_agreement": round(num / den, 6) if den else None,
            "exact_generation_match_rate": round(exact / max(1, len(a_prompts)), 6),
            "caveat": "free-running prefix agreement; diverges after first differing token"}


def _mode_prompts(args, mode):
    if mode == "probe_calibration":
        n_prom, max_tok = probe_budget(args)
    else:
        n_prom, max_tok = max(1, int(args.n_problems)), max(1, int(args.max_new_tokens))
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n_prom)]
    return prompts, max_tok


def run_real(args, modes):
    _import_dory()  # exits cleanly if torch missing, before `import torch`
    import torch

    torch.manual_seed(int(args.seed))
    model, tokenizer = load_real_model(args)
    device = next(model.parameters()).device
    cfg = model.config
    dims = {"n_in": int(cfg.n_input_layers), "n_rec": int(cfg.n_recurrent_layers),
            "n_out": int(cfg.n_output_layers), "vocab_size": int(cfg.vocab_size),
            "hidden_size": int(cfg.hidden_size), "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads), "head_dim": int(cfg.head_dim),
            "intermediate_size": int(cfg.intermediate_size)}
    math_summary = layer_math(dims)
    eq = lm_head_equiv_sublayers(dims)
    think_start_id, think_end_id = resolve_think_ids(tokenizer)
    print(f"[Move37] dims={dims}\nlm_head_equiv_sublayers={eq:.3f} "
          f"geodesic E={dims['n_in'] + dims['n_rec'] + dims['n_out']}"
          f" + {dims['n_rec']}*p_esc (break-even p_esc=1.0) "
          f"think_ids start={think_start_id} end={think_end_id}")
    if "probe_calibration" in modes:
        pn, pt = probe_budget(args)
        print(f"[Move37] probe_calibration budget: {pn} problems x {pt} tokens "
              f"(min of generic and --probe-* caps)")

    runner = StepRunner(model, cos_thresh=args.cos_thresh)
    results: dict[str, dict] = {}
    all_probe_records: list[dict] = []
    for mode in modes:
        prompts, max_tok = _mode_prompts(args, mode)
        encoded = [encode_prompt(tokenizer, p, device) for p in prompts]
        per_prompt = []
        for pi, ids in enumerate(encoded):
            r = generate_with_mode(runner, ids, tokenizer, mode=mode, max_new_tokens=max_tok,
                                   temperature=args.temperature, top_p=args.top_p,
                                   seed=args.seed, lm_head_eq=eq,
                                   think_start_id=think_start_id, think_end_id=think_end_id)
            r["prompt_idx"] = pi
            for rec in r["probe_records"]:
                rec = dict(rec)
                rec["prompt_idx"] = pi
                all_probe_records.append(rec)
            per_prompt.append(r)
            print(f"  [{mode} p{pi}] tok={r['n_generated_tokens']} "
                  f"eff_layers/tok={r['effective_layers_per_token']} "
                  f"l1={r['l1_exit_rate']} l2={r['l2_rate']} "
                  f"mean_cos={r['mean_cos_in_l1']} {r['tokens_per_second']} tok/s")
        agg = lambda key: (round(sum(p[key] for p in per_prompt if p.get(key) is not None) /
                                 max(1, sum(1 for p in per_prompt if p.get(key) is not None)), 6)
                           if any(p.get(key) is not None for p in per_prompt) else None)
        entry = {
            "mode": mode,
            "n_prompts": len(per_prompt),
            "max_new_tokens": max_tok,
            "effective_layers_per_token": agg("effective_layers_per_token"),
            "effective_sublayer_equiv_per_token_incl_lm_head": agg("effective_sublayer_equiv_per_token_incl_lm_head"),
            "lm_head_calls_per_token": agg("lm_head_calls_per_token"),
            "mean_wall_seconds": agg("wall_seconds"),
            "mean_tokens_per_second": agg("tokens_per_second"),
            "l1_exit_rate": agg("l1_exit_rate"),
            "l2_rate": agg("l2_rate"),
            "mean_cos_in_l1": agg("mean_cos_in_l1"),
            "geodesic_l1_exit_rate": agg("geodesic_l1_exit_rate"),
            "per_prompt": per_prompt,
        }
        if mode in PHASE_MODES:
            entry["phase_asymmetric"] = {
                "end_think_found_prompts": sum(
                    1 for p in per_prompt if p["phase"]["end_think_token_found"]),
                "mean_loops_in_think": _mean(
                    p["phase"]["mean_loops_in_think"] for p in per_prompt),
                "mean_loops_in_code": _mean(p["phase"]["mean_loops_in_code"] for p in per_prompt),
                "l1_rate_in_think": _mean(p["phase"]["l1_rate_in_think"] for p in per_prompt),
                "l1_rate_in_code": _mean(p["phase"]["l1_rate_in_code"] for p in per_prompt),
            }
        if mode == "geodesic_gate":
            entry["cos_thresh"] = float(args.cos_thresh)
        results[mode] = entry

    probe_summary = None
    if "probe_calibration" in modes and all_probe_records:
        probe_summary = calibration_summary(all_probe_records, target=0.95)
        results["probe_calibration"]["calibration_summary"] = probe_summary
        results["probe_calibration"]["probe_records"] = all_probe_records
        th = probe_summary["thresholds"]
        print(f"[Move37] probe_calibration: n={probe_summary['n_tokens']} "
              f"overall_agree={probe_summary['overall_l1_l2_agreement']} "
              f"AUROC={probe_summary['auroc_cos_vs_agree']} "
              f"cos_thresh(>=95% subset)={th['cos_thresh_95_subset']} "
              f"(coverage={th['coverage_at_subset_thresh']}, "
              f"subset_agree={th['subset_agreement_at_thresh']}) "
              f"cos_thresh(>=95% gated)={th['cos_thresh_95_gated']}")

    if "l2" in results:
        for mode, res in results.items():
            if mode == "l2":
                continue
            res["prefix_agreement_vs_l2"] = _prefix_agreement(
                res["per_prompt"], results["l2"]["per_prompt"])
            print(f"[Move37] {mode}: prefix token agreement vs l2 = {res['prefix_agreement_vs_l2']}")

    return {
        "phase": "F2 spherical Move-37 (probe calibration / geodesic gate / phase-asymmetric)",
        "config": {"model": args.model, "lora_path": args.lora_path, "modes": modes,
                   "cos_thresh": float(args.cos_thresh),
                   "n_problems": int(args.n_problems), "max_new_tokens": int(args.max_new_tokens),
                   "probe_budget": dict(zip(("n_problems", "max_new_tokens"), probe_budget(args))),
                   "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                   "recurrent_kv_cache_mode": "last_loop",
                   "think_start_id": think_start_id, "think_end_id": think_end_id},
        "layer_math": math_summary,
        "probe_calibration_summary": probe_summary,
        "results": results,
    }


class _TinyTokenizer:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 400) for c in text]

    def decode(self, ids):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def run_tiny(args, modes):
    dory = _import_dory()  # exits cleanly if torch missing, before `import torch`
    import torch
    torch.manual_seed(int(args.seed))
    tiny_cfg = dory.DoryConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        n_input_layers=2, n_recurrent_layers=2, n_output_layers=2,
        num_hidden_layers=6, sliding_window=32, max_position_embeddings=512,
        recurrent_kv_cache_mode="last_loop",
    )
    model = dory.DoryForCausalLM(tiny_cfg).eval()
    tok = _TinyTokenizer()
    dims = {"n_in": 2, "n_rec": 2, "n_out": 2, "vocab_size": 512, "hidden_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "intermediate_size": 128}
    eq = lm_head_equiv_sublayers(dims)
    prompt_ids = tok.encode("def f(x): return x+1")
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    pos = torch.arange(len(prompt_ids)).unsqueeze(0)

    # Cache-exactness: geodesic forced-exit (thresh=-2) == fixed L1 logits;
    # geodesic forced-escalate (thresh=2) == fixed L2 logits; probe_calibration
    # final logits == fixed L2 and its recorded L1 top1 == fixed L1 top1.
    runner_exit = StepRunner(model, cos_thresh=-2.0)
    runner_esc = StepRunner(model, cos_thresh=2.0)
    with torch.no_grad():
        ref_l1 = model(input_ids=ids, use_cache=False, n_loops=1).logits[0, -1]
        ref_l2 = model(input_ids=ids, use_cache=False, n_loops=2).logits[0, -1]
        cache = dory.DoryLoopCache(mode="last_loop")
        got_exit, st_exit = runner_exit.run_step(ids.clone(), pos.clone(), cache, "geodesic_gate")
        cache = dory.DoryLoopCache(mode="last_loop")
        got_esc, st_esc = runner_esc.run_step(ids.clone(), pos.clone(), cache, "geodesic_gate")
        cache = dory.DoryLoopCache(mode="last_loop")
        got_probe, st_probe = runner_esc.run_step(ids.clone(), pos.clone(), cache, "probe_calibration")
    d_exit = float((ref_l1.float() - got_exit.float()).abs().max().item())
    d_esc = float((ref_l2.float() - got_esc.float()).abs().max().item())
    d_probe = float((ref_l2.float() - got_probe.float()).abs().max().item())
    d_probe_l1 = abs(int(ref_l1.argmax().item()) - int(st_probe["probe_record"]["l1_top1_id"]))
    print(f"[tiny] max|dlogit| geodesic-exit vs L1 = {d_exit:.3e} (loops={st_exit['loops_used']})")
    print(f"[tiny] max|dlogit| geodesic-escalate vs L2 = {d_esc:.3e} (loops={st_esc['loops_used']})")
    print(f"[tiny] max|dlogit| probe-final vs L2 = {d_probe:.3e}, "
          f"probe L1 top1 match diff = {d_probe_l1}")
    assert st_exit["loops_used"] == 1 and st_exit["geodesic_exit_l1"] is True
    assert st_esc["loops_used"] == 2 and st_esc["geodesic_exit_l1"] is False
    assert d_exit < 1e-4 and d_esc < 1e-4 and d_probe < 1e-4 and d_probe_l1 == 0

    # Pure-python stats sanity (no torch): perfect separation -> AUROC 1.
    fake = ([{"cos_in_l1": c, "l1_l2_agree": a, "l1_top1_prob": 0.9, "l1_margin": 0.5}
             for c, a in [(0.99, True), (0.98, True), (0.5, False), (0.4, False)]])
    assert auroc([r["cos_in_l1"] for r in fake], [r["l1_l2_agree"] for r in fake]) == 1.0
    th = find_cos_thresholds(fake, target=0.95)
    assert th["cos_thresh_95_subset"] == 0.98, th
    assert decide_geodesic(0.95, 0.90) and not decide_geodesic(0.80, 0.90)
    assert phase_loops("l1_think_l2_code", True) == 1 and phase_loops("l1_think_l2_code", False) == 2
    assert phase_loops("l2_think_l1_code", True) == 2 and phase_loops("l2_think_l1_code", False) == 1

    runner = StepRunner(model, cos_thresh=args.cos_thresh)
    results = {}
    for mode in ["l1", "l2", "probe_calibration", "geodesic_gate",
                 "l1_think_l2_code", "l2_think_l1_code"]:
        if mode not in modes:
            continue
        r = generate_with_mode(runner, prompt_ids, tok, mode=mode,
                               max_new_tokens=min(args.max_new_tokens, 8) or 8,
                               temperature=0.0, top_p=1.0, seed=args.seed, lm_head_eq=eq)
        assert r["n_generated_tokens"] >= 1, mode
        assert abs(r["l1_exit_rate"] + r["l2_rate"] - 1.0) < 1e-5, mode
        if mode == "l1":
            assert r["effective_layers_per_generated_token_excl_prefill"] == 6.0
        if mode == "l2":
            assert r["effective_layers_per_generated_token_excl_prefill"] == 10.0
        if mode == "probe_calibration":
            assert r["probe_records"] and all("cos_in_l1" in x and "l1_l2_agree" in x
                                              for x in r["probe_records"])
            cs = calibration_summary(r["probe_records"])
            assert cs["n_tokens"] == len(r["probe_records"])
        if mode == "geodesic_gate":
            assert r["geodesic_l1_exit_rate"] is not None
        results[mode] = r
        print(f"  [tiny {mode}] tok={r['n_generated_tokens']} eff={r['effective_layers_per_token']} "
              f"l1={r['l1_exit_rate']} l2={r['l2_rate']} cos={r['mean_cos_in_l1']}")
    print("[tiny] PASS")
    return {"phase": "F2 spherical Move-37 tiny-cpu-test",
            "tiny_max_abs_logit_diff": {"geodesic_exit_vs_L1": d_exit,
                                        "geodesic_escalate_vs_L2": d_esc,
                                        "probe_final_vs_L2": d_probe},
            "config": {"cos_thresh": float(args.cos_thresh)},
            "layer_math": layer_math(dims), "results": results}


def main(argv=None):
    args = parse_args(argv)
    modes = validate_modes(args.modes)
    if args.tiny_cpu_test:
        report = run_tiny(args, modes)
    else:
        dory = _import_dory()  # exits cleanly if torch missing
        _ = dory
        report = run_real(args, modes)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Move37] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
