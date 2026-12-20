"""Phase F2: zero-training adaptive per-token loop routing (L1 / L2 / L4) on Dory 1.0 4B.

Idea: greedy decode step-by-step. After the 1st recurrent pass (of the 40 recurrent
sublayers), probe confidence (top-1 prob, margin p1-p2, entropy). If confident, exit
after the output block (total loops used = 1); otherwise run loop 2 (and, in L4 mode,
loops 3-4 for very uncertain tokens). No training: routing is a confidence threshold.

Exact layer math (DoryConfig defaults: n_in=16, n_rec=40, n_out=16, vocab=131072, hidden=2560)
-----------------------------------------------------------------------------------------------
Fixed forwards (sublayers executed per token, lm_head excluded):
  L1 = 16 + 40 + 16 =  72
  L2 = 16 + 80 + 16 = 112
  L4 = 16 +160 + 16 = 192

Probe via OUTPUT block (--probe output): the probe output-block run IS the final
output block when accepting (16 sublayers, reused), but is wasted when escalating.
  accept L1 : 16 + 40 + 16                =  72 sublayers, 1 lm_head
  escalate  : 16 + 40 + 16 + 40 + 16      = 128 sublayers, 2 lm_head (probe wasted)
  L4 accept : 16+40+16+40+16+40+40+16     = 224 sublayers, 3 lm_head
Expected sublayers (L1/L2): E = 72 + 56 * p_esc. Break-even vs fixed L2 (112):
  p_esc* = (112-72)/56 = n_rec/(n_rec+n_out) = 40/56 = 0.7143  (sublayer-only)
Counting lm_head MACs as equivalent sublayers (eq ~7.3, computed from config dims):
  p_esc* = n_rec/(n_rec+n_out+eq) ~= 0.632.

Probe via DIRECT lm_head(h1) (--probe direct): 0 extra sublayers. The probe costs one
lm_head matmul per probe stage; when accepting, the output block must still run to
produce the real token logits (the direct probe only decides routing).
  accept L1 : 72 sublayers, 2 lm_head (probe + final)
  escalate  : 112 sublayers, 2 lm_head
Expected sublayers: E = 72 + 40 * p_esc  ->  sublayer break-even vs L2 is p_esc*=1.0,
but including the extra lm_head (eq sublayers): p_esc* = (n_rec-eq)/n_rec ~= 0.817.
CAVEAT: h1 lives on the nGPT unit sphere before the output block; `lib/dory.py`
(logit_lens_per_loop, apply_output_block=False) warns direct projection "shows garbage"
because intermediate states are not in output space. This bench measures that:
direct-vs-final top-1 agreement + calibration is reported whenever the direct probe runs.

L1/L2/L4 ladder (--probe output, p1 = P(escalate after L1), p2 = P(go to L4 | escalated)):
  E[sublayers] = 72 + 56*p1 + 96*p1*p2      (96 = 2*n_rec loops 3-4 + final n_out re-run)

KV cache: recurrent_kv_cache_mode="last_loop" is used. DoryLoopCache.update truncates
the tail beyond `past_seen_tokens` on re-entry within a step, so (a) loop 2/3/4 KV
overwrite the probe loop's KV for the current token, and (b) a re-run output block
overwrites the probe's output-block KV. `past_seen_tokens` is held fixed within a
step and `seen_tokens` advances once per step -- this is what makes escalation exact
rather than approximate (fixed-L2/L4 logits are reproduced; verified in --tiny-cpu-test).

Routing rule: after loop 1, accept L1 iff top1_prob >= --conf-thresh. In L4 modes,
after loop 2 escalate to L4 iff top1_prob < --hard-thresh (otherwise accept L2).

Examples:
  python scripts/f2_adaptive_loops_bench.py --modes l1,l2,adaptive_l1_l2,adaptive_l1_l2_l4 \
      --conf-thresh 0.85 --hard-thresh 0.35 --n-problems 5 --max-new-tokens 32 \
      --output-json results/f2.json
  python scripts/f2_adaptive_loops_bench.py --probe both --lora-path <F1b adapter dir>
  python scripts/f2_adaptive_loops_bench.py --tiny-cpu-test   # no download, tiny config
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Pure-Python layer / FLOP accounting (no torch needed; used by --help too)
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

VALID_MODES = ("l1", "l2", "adaptive_l1_l2", "adaptive_l1_l2_l4")
FIXED_LOOPS = {"l1": 1, "l2": 2}


def _attn_linear_macs(dims: dict) -> float:
    h = dims["hidden_size"]
    q = dims["num_attention_heads"] * dims["head_dim"]
    kv = dims["num_key_value_heads"] * dims["head_dim"]
    return float(h * q + 2 * h * kv + h * q + q * h)  # q,k,v,g,o projections


def _mlp_macs(dims: dict) -> float:
    return float(3 * dims["hidden_size"] * dims["intermediate_size"])  # gate, up, down


def lm_head_equiv_sublayers(dims: dict) -> float:
    """lm_head MACs/token expressed in average-sublayer equivalents (linear MACs only;
    attention-score FLOPs excluded -- they scale with seq len and are common-mode)."""
    avg_layer = 0.5 * (_attn_linear_macs(dims) + _mlp_macs(dims))  # half attn / half mlp sublayers
    return float(dims["vocab_size"] * dims["hidden_size"]) / avg_layer


def layer_math(dims: dict) -> dict:
    """Exact sublayer counts and break-even escalation rates vs fixed L2."""
    n_in, n_rec, n_out = dims["n_in"], dims["n_rec"], dims["n_out"]
    eq = lm_head_equiv_sublayers(dims)
    fixed = {k: n_in + k * n_rec + n_out for k in (1, 2, 4)}
    save_vs_l2 = float(n_rec)                       # sublayers saved when accepting L1
    esc_extra_out = float(n_rec + n_out)            # extra sublayers when escalating (output probe)
    out_be_layers = save_vs_l2 / esc_extra_out
    out_be_macs = save_vs_l2 / (esc_extra_out + eq)
    dir_be_layers = 1.0                             # E = L1 + p*n_rec, always <= L2 sublayers
    dir_be_macs = max(0.0, (save_vs_l2 - eq) / save_vs_l2)
    return {
        "dims": dict(dims),
        "fixed_sublayers_per_token": {"L1": fixed[1], "L2": fixed[2], "L4": fixed[4]},
        "output_probe": {
            "accept_l1_sublayers": fixed[1],
            "escalated_l2_sublayers": n_in + 2 * n_rec + 2 * n_out,
            "l4_sublayers": n_in + 4 * n_rec + 3 * n_out,
            "expected_sublayers_L1L2": f"{fixed[1]} + {int(esc_extra_out)}*p_esc",
            "expected_sublayers_L1L2L4": f"{fixed[1]} + {int(esc_extra_out)}*p1 + {int(2 * n_rec + n_out)}*p1*p2",
            "breakeven_p_esc_vs_L2_sublayers_only": round(out_be_layers, 6),
            "breakeven_p_esc_vs_L2_incl_lm_head_macs": round(out_be_macs, 6),
        },
        "direct_probe": {
            "accept_l1_sublayers": fixed[1],
            "escalated_l2_sublayers": fixed[2],
            "l4_sublayers": fixed[4],
            "extra_lm_head_macs_equiv_sublayers": round(eq, 4),
            "expected_sublayers_L1L2": f"{fixed[1]} + {int(n_rec)}*p_esc",
            "breakeven_p_esc_vs_L2_sublayers_only": dir_be_layers,
            "breakeven_p_esc_vs_L2_incl_lm_head_macs": round(dir_be_macs, 6),
        },
        "lm_head_equiv_sublayers": round(eq, 4),
        "note": "sublayer = one DoryLayer (attn or mlp); lm_head counted separately; "
                "attention-score FLOPs (O(seq)) excluded from MAC equivalents",
    }


def decide_after_loop1(top1_prob: float, conf_thresh: float) -> bool:
    """True = accept L1 (exit), False = escalate."""
    return top1_prob >= conf_thresh


def decide_after_loop2_l4(top1_prob: float, hard_thresh: float) -> bool:
    """True = escalate to L4, False = accept L2."""
    return top1_prob < hard_thresh


def confidence_from_probs(probs: list[float]) -> dict:
    top2 = sorted(probs, reverse=True)[:2]
    p1 = top2[0] if top2 else 0.0
    p2 = top2[1] if len(top2) > 1 else 0.0
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    return {"top1_prob": float(p1), "margin": float(p1 - p2), "entropy": float(entropy)}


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
        description="F2: zero-training adaptive per-token loop routing (L1/L2/L4) on Dory 1.0 4B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                   help="HF repo or local path of the base Dory model")
    p.add_argument("--lora-path", default=None,
                   help="optional PEFT adapter dir (e.g. F1b); merged via merge_and_unload() when possible")
    p.add_argument("--modes", default="l1,l2,adaptive_l1_l2,adaptive_l1_l2_l4",
                   help="comma-separated subset of: l1,l2,adaptive_l1_l2,adaptive_l1_l2_l4")
    p.add_argument("--probe", choices=("output", "direct", "both"), default="output",
                   help="early-exit probe: output block+lm_head (reused on accept), direct lm_head(h1) "
                        "(0 extra sublayers, calibration reported), or both (route by output, calibrate direct)")
    p.add_argument("--conf-thresh", type=float, default=0.85,
                   help="accept L1 after loop 1 iff probe top1_prob >= this")
    p.add_argument("--hard-thresh", type=float, default=0.35,
                   help="in L4 modes: after loop 2, escalate to L4 iff probe top1_prob < this")
    p.add_argument("--n-problems", type=int, default=5, help="number of built-in prompts to run")
    p.add_argument("--max-new-tokens", type=int, default=32, help="generated tokens per prompt")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); >0 enables sampling")
    p.add_argument("--top-p", type=float, default=0.95, help="top-p used when temperature > 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", default=None, help="optional path to write the full JSON report")
    p.add_argument("--tiny-cpu-test", action="store_true",
                   help="run a tiny random DoryConfig on CPU (no download): checks cache-exact "
                        "escalation vs fixed forwards, accounting, and both probe paths")
    return p.parse_args(argv)


def validate_modes(raw: str) -> list[str]:
    modes = [m.strip() for m in raw.split(",") if m.strip()]
    bad = [m for m in modes if m not in VALID_MODES]
    if bad:
        raise SystemExit(f"unknown modes {bad}; valid: {list(VALID_MODES)}")
    if not modes:
        raise SystemExit("--modes must list at least one mode")
    return modes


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
    """Manual DoryModel.forward replication with per-token loop escalation.

    Replicates lib/dory.py DoryModel.forward exactly (input block once; recurrent
    block: h = justnorm(state + input_h) then 40 sublayers, state = justnorm(h);
    output block once), but decides loop count per position-step from probe
    confidence. Cache: DoryLoopCache(last_loop); past_seen_tokens fixed within a
    step, seen_tokens advanced once at step end (see module docstring).
    """

    def __init__(self, model, *, probe: str, conf_thresh: float, hard_thresh: float):
        import torch

        self.torch = torch
        self.dory = _import_dory()
        self.causal_lm, self.backbone, self.lm_head = _unwrap_backbone(model)
        cfg = self.backbone.config
        self.n_in, self.n_rec = int(cfg.n_input_layers), int(cfg.n_recurrent_layers)
        self.layers = self.backbone.layers
        self.probe = probe
        self.conf_thresh = float(conf_thresh)
        self.hard_thresh = float(hard_thresh)
        self.justnorm = self.dory.justnorm

    # -- low-level block executions (each updates the executed-sublayer counter) --
    def _run_layers(self, layer_list, h, position_ids, cache, loop_idx, is_last, past_seen, stats):
        for layer in layer_list:
            h = layer(h, position_ids, cache, loop_idx, is_last, past_seen, None)
        stats["sublayers"] += len(layer_list) * h.shape[1]
        return h

    def _recurrent_once(self, state, input_h, position_ids, cache, loop_idx, past_seen, stats):
        torch = self.torch
        h = self.justnorm(state.float() + input_h.float()).to(state.dtype)
        h = self._run_layers(self.layers[self.n_in:self.n_in + self.n_rec],
                             h, position_ids, cache, loop_idx, False, past_seen, stats)
        return self.justnorm(h)

    def _conf(self, logits_row) -> dict:
        probs = self.torch.softmax(logits_row.float(), dim=-1)
        top2 = self.torch.topk(probs, k=2)
        p1, p2 = float(top2.values[0].item()), float(top2.values[1].item())
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        return {"top1_prob": p1, "margin": p1 - p2, "entropy": ent,
                "top1_id": int(top2.indices[0].item())}

    def _probe(self, state, position_ids, cache, past_seen, stats, records):
        """Probe the state at the LAST position. Returns (primary_conf, output_logits_or_None).

        primary = output-block probe when probe in {output, both}; direct otherwise.
        Direct-probe results are always recorded when computed (mode=direct/both),
        for calibration against the final logits.
        """
        torch = self.torch
        last = state[:, -1:, :]
        direct_conf = None
        if self.probe in ("direct", "both"):
            logits_d = self.lm_head(last)
            stats["lm_head_calls"] += 1
            direct_conf = self._conf(logits_d[0, -1])
            records.append({"stage_probe": "direct", **direct_conf})
        out_logits = None
        output_conf = None
        h_out = None
        if self.probe in ("output", "both"):
            h_out = self._run_layers(self.layers[self.n_in + self.n_rec:], state,
                                     position_ids, cache, 0, True, past_seen, stats)
            logits_o = self.lm_head(h_out[:, -1:, :])
            stats["lm_head_calls"] += 1
            out_logits = logits_o
            output_conf = self._conf(logits_o[0, -1])
            records.append({"stage_probe": "output", **output_conf})
        primary = direct_conf if self.probe == "direct" else output_conf
        return primary, out_logits, h_out

    def _final_from_state(self, state, position_ids, cache, past_seen, stats):
        torch = self.torch
        h_out = self._run_layers(self.layers[self.n_in + self.n_rec:], state,
                                 position_ids, cache, 0, True, past_seen, stats)
        logits = self.lm_head(h_out[:, -1:, :])
        stats["lm_head_calls"] += 1
        return logits

    def run_step(self, input_ids, position_ids, cache, mode: str):
        """One forward step (prefill S>1 or decode S=1). Returns (logits_last, step_stats)."""
        torch = self.torch
        stats = {"sublayers": 0, "lm_head_calls": 0, "loops_used": 0, "probe_records": []}
        past_seen = int(cache.seen_tokens)
        records = stats["probe_records"]

        with torch.no_grad():
            h = self.backbone.embeddings(input_ids)
            h = self._run_layers(self.layers[:self.n_in], h, position_ids, cache, 0, True, past_seen, stats)
            input_h = h
            state = h

            if mode in FIXED_LOOPS:
                for li in range(FIXED_LOOPS[mode]):
                    state = self._recurrent_once(state, input_h, position_ids, cache, li, past_seen, stats)
                # direct-probe calibration only (no routing effect)
                if self.probe in ("direct", "both"):
                    logits_d = self.lm_head(state[:, -1:, :])
                    stats["lm_head_calls"] += 1
                    records.append({"stage_probe": "direct", **self._conf(logits_d[0, -1])})
                logits = self._final_from_state(state, position_ids, cache, past_seen, stats)
                stats["loops_used"] = FIXED_LOOPS[mode]
            else:
                state = self._recurrent_once(state, input_h, position_ids, cache, 0, past_seen, stats)
                conf1, out_logits1, _ = self._probe(state, position_ids, cache, past_seen, stats, records)
                if decide_after_loop1(conf1["top1_prob"], self.conf_thresh):
                    stats["loops_used"] = 1
                    # output probe already produced final logits; direct probe still needs the output block
                    logits = out_logits1 if out_logits1 is not None else \
                        self._final_from_state(state, position_ids, cache, past_seen, stats)
                else:
                    state = self._recurrent_once(state, input_h, position_ids, cache, 1, past_seen, stats)
                    if mode == "adaptive_l1_l2_l4":
                        conf2, out_logits2, _ = self._probe(state, position_ids, cache, past_seen, stats, records)
                        if decide_after_loop2_l4(conf2["top1_prob"], self.hard_thresh):
                            state = self._recurrent_once(state, input_h, position_ids, cache, 2, past_seen, stats)
                            state = self._recurrent_once(state, input_h, position_ids, cache, 3, past_seen, stats)
                            logits = self._final_from_state(state, position_ids, cache, past_seen, stats)
                            stats["loops_used"] = 4
                        else:
                            logits = out_logits2 if out_logits2 is not None else \
                                self._final_from_state(state, position_ids, cache, past_seen, stats)
                            stats["loops_used"] = 2
                    else:
                        logits = self._final_from_state(state, position_ids, cache, past_seen, stats)
                        stats["loops_used"] = 2
            cache.seen_tokens = past_seen + int(input_ids.shape[1])
            stats["final_top1_id"] = int(logits[0, -1].argmax().item())
            # direct-vs-final agreement bookkeeping for this step
            stats["direct_top1_id"] = next(
                (r["top1_id"] for r in records if r["stage_probe"] == "direct"), None)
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


def generate_with_mode(runner, prompt_ids, tokenizer, *, mode, max_new_tokens,
                       temperature, top_p, seed, lm_head_eq):
    import torch

    dory = runner.dory
    device = next(runner.backbone.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cache = dory.DoryLoopCache(mode="last_loop")
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    eos = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None

    generated: list[int] = []
    t0 = time.perf_counter()
    logits, prefill_stats = runner.run_step(ids, pos, cache, mode)  # prefill (adaptive there too)
    step_stats = [prefill_stats]  # one entry per generated token, in order
    cur_logits = logits[0, -1]
    for _ in range(int(max_new_tokens)):
        nxt = _sample_next(cur_logits, temperature, top_p, gen)
        generated.append(nxt)
        if len(generated) >= int(max_new_tokens):
            break
        if eos is not None and nxt == int(eos):
            break
        step_ids = torch.tensor([[nxt]], dtype=torch.long, device=device)
        positions = torch.tensor([[cache.seen_tokens]], dtype=torch.long, device=device)
        cur_logits_full, st = runner.run_step(step_ids, positions, cache, mode)
        step_stats.append(st)
        cur_logits = cur_logits_full[0, -1]
    wall = time.perf_counter() - t0

    decode = step_stats[1:]  # steps after prefill; step_stats[k] produced generated[k]
    n = max(1, len(step_stats))
    loops_hist = [1 if mode == "l1" else 2 if mode == "l2" else prefill_stats["loops_used"]] + \
                 [s["loops_used"] for s in decode]
    sublayers = prefill_stats["sublayers"] + sum(s["sublayers"] for s in decode)
    lm_calls = prefill_stats["lm_head_calls"] + sum(s["lm_head_calls"] for s in decode)
    probe_recs = [r for s in [prefill_stats] + decode for r in s["probe_records"]
                  if r["stage_probe"] in ("output", "direct")]
    direct_recs = [r for s in [prefill_stats] + decode for r in s["probe_records"]
                   if r["stage_probe"] == "direct"]
    agree = [s["direct_top1_id"] == s["final_top1_id"] for s in [prefill_stats] + decode
             if s.get("direct_top1_id") is not None]
    n_tokens = len(generated)
    cnt = {k: loops_hist.count(k) for k in (1, 2, 4)}
    return {
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated) if tokenizer is not None and hasattr(tokenizer, "decode") else None,
        "n_generated_tokens": n_tokens,
        "wall_seconds": round(wall, 4),
        "tokens_per_second": round(n_tokens / wall, 4) if wall > 0 else None,
        "effective_layers_per_token": round(sublayers / n, 4),
        "effective_layers_per_generated_token_excl_prefill": (
            round(sum(s["sublayers"] for s in decode) / max(1, len(decode)), 4) if decode else None),
        "lm_head_calls_per_token": round(lm_calls / n, 4),
        "effective_sublayer_equiv_per_token_incl_lm_head": round(sublayers / n + (lm_calls / n) * lm_head_eq, 4),
        "prefill_sublayers": prefill_stats["sublayers"],
        "l1_exit_rate": round(cnt[1] / len(loops_hist), 6),
        "l2_rate": round(cnt[2] / len(loops_hist), 6),
        "l4_rate": round(cnt[4] / len(loops_hist), 6),
        "loops_used_hist": loops_hist,
        "mean_probe_top1_prob": round(sum(r["top1_prob"] for r in probe_recs) / len(probe_recs), 6) if probe_recs else None,
        "mean_probe_margin": round(sum(r["margin"] for r in probe_recs) / len(probe_recs), 6) if probe_recs else None,
        "mean_probe_entropy": round(sum(r["entropy"] for r in probe_recs) / len(probe_recs), 6) if probe_recs else None,
        "direct_probe": {
            "n_probes": len(direct_recs),
            "mean_top1_prob": round(sum(r["top1_prob"] for r in direct_recs) / len(direct_recs), 6) if direct_recs else None,
            "top1_agreement_with_final": round(sum(agree) / len(agree), 6) if agree else None,
            "note": "agreement of direct lm_head(h_loop) top-1 vs final-logits top-1; "
                    "<1.0 expected if h_loop is off output space (see module docstring)",
        },
    }


def load_real_model(args):
    dory = _import_dory()
    import torch

    model, tokenizer = dory.load_dory(args.model, n_loops=2, kv_cache_mode="last_loop",
                                      torch_dtype="bfloat16", device_map="auto")
    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_path)
        try:
            model = model.merge_and_unload()
            print(f"[F2] LoRA merged via merge_and_unload(): {args.lora_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[F2] WARNING: merge_and_unload failed ({exc}); continuing with PEFT wrapper.")
    model.eval()
    return model, tokenizer


def encode_prompt(tokenizer, text: str, device):
    import torch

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


def run_real(args, modes):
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
    print(f"[F2] dims={dims}\nlm_head_equiv_sublayers={eq:.3f}\n"
          f"output-probe break-even p_esc (sublayers)={math_summary['output_probe']['breakeven_p_esc_vs_L2_sublayers_only']:.4f}, "
          f"(incl lm_head MACs)={math_summary['output_probe']['breakeven_p_esc_vs_L2_incl_lm_head_macs']:.4f}\n"
          f"direct-probe break-even p_esc (sublayers)=1.0, (incl lm_head MACs)="
          f"{math_summary['direct_probe']['breakeven_p_esc_vs_L2_incl_lm_head_macs']:.4f}")

    runner = StepRunner(model, probe=args.probe, conf_thresh=args.conf_thresh, hard_thresh=args.hard_thresh)
    prompts = PROMPTS[:max(1, int(args.n_problems))]
    encoded = [encode_prompt(tokenizer, p, device) for p in prompts]

    results: dict[str, dict] = {}
    for mode in modes:
        per_prompt = []
        for pi, ids in enumerate(encoded):
            r = generate_with_mode(runner, ids, tokenizer, mode=mode,
                                   max_new_tokens=args.max_new_tokens,
                                   temperature=args.temperature, top_p=args.top_p,
                                   seed=args.seed, lm_head_eq=eq)
            r["prompt_idx"] = pi
            per_prompt.append(r)
            print(f"  [{mode} p{pi}] tok={r['n_generated_tokens']} "
                  f"eff_layers/tok={r['effective_layers_per_token']} l1_exit={r['l1_exit_rate']} "
                  f"l2={r['l2_rate']} l4={r['l4_rate']} {r['tokens_per_second']} tok/s")
        agg = lambda key: (round(sum(p[key] for p in per_prompt if p.get(key) is not None) /
                                 max(1, sum(1 for p in per_prompt if p.get(key) is not None)), 6)
                           if any(p.get(key) is not None for p in per_prompt) else None)
        results[mode] = {
            "mode": mode,
            "n_prompts": len(per_prompt),
            "effective_layers_per_token": agg("effective_layers_per_token"),
            "effective_sublayer_equiv_per_token_incl_lm_head": agg("effective_sublayer_equiv_per_token_incl_lm_head"),
            "lm_head_calls_per_token": agg("lm_head_calls_per_token"),
            "mean_wall_seconds": agg("wall_seconds"),
            "mean_tokens_per_second": agg("tokens_per_second"),
            "l1_exit_rate": agg("l1_exit_rate"),
            "l2_rate": agg("l2_rate"),
            "l4_rate": agg("l4_rate"),
            "mean_probe_top1_prob": agg("mean_probe_top1_prob"),
            "mean_probe_margin": agg("mean_probe_margin"),
            "mean_probe_entropy": agg("mean_probe_entropy"),
            "direct_top1_agreement_with_final": _direct_agg(per_prompt),
            "per_prompt": per_prompt,
        }
    if "l2" in results:
        for mode, res in results.items():
            if mode == "l2":
                continue
            res["prefix_agreement_vs_l2"] = _prefix_agreement(res["per_prompt"], results["l2"]["per_prompt"])
            print(f"[F2] {mode}: prefix token agreement vs l2 = {res['prefix_agreement_vs_l2']}")
    return {
        "phase": "F2 adaptive per-token loop routing",
        "config": {"model": args.model, "lora_path": args.lora_path, "modes": modes,
                   "probe": args.probe, "conf_thresh": args.conf_thresh, "hard_thresh": args.hard_thresh,
                   "n_problems": len(prompts), "max_new_tokens": args.max_new_tokens,
                   "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                   "recurrent_kv_cache_mode": "last_loop"},
        "layer_math": math_summary,
        "results": results,
    }


def _direct_agg(per_prompt):
    vals = [p["direct_probe"]["top1_agreement_with_final"] for p in per_prompt
            if p["direct_probe"]["top1_agreement_with_final"] is not None]
    return round(sum(vals) / len(vals), 6) if vals else None


def _prefix_agreement(a_prompts, b_prompts):
    """Free-running prefix agreement vs the l2 generation (shared prefix length / max len).
    Note: once trajectories diverge this understates teacher-forced token agreement."""
    num = den = 0
    exact = 0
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


class _TinyTokenizer:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 400) for c in text]

    def decode(self, ids):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def run_tiny(args, modes):
    import torch

    dory = _import_dory()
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

    # Cache-exactness checks: forced-escalation adaptive (conf=2.0 -> never accept L1;
    # hard=1.0 -> always take L4 branch) must reproduce fixed L4 logits, and fixed-L2
    # manual step must reproduce model.forward(n_loops=2) logits.
    runner_fixed = StepRunner(model, probe="output", conf_thresh=2.0, hard_thresh=1.0)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    pos = torch.arange(len(prompt_ids)).unsqueeze(0)
    with torch.no_grad():
        ref_l4 = model(input_ids=ids, use_cache=False, n_loops=4).logits[0, -1]
        cache = dory.DoryLoopCache(mode="last_loop")
        got_l4, st4 = runner_fixed.run_step(ids.clone(), pos.clone(), cache, "adaptive_l1_l2_l4")
        ref_l2 = model(input_ids=ids, use_cache=False, n_loops=2).logits[0, -1]
        cache2 = dory.DoryLoopCache(mode="last_loop")
        got_l2, _ = runner_fixed.run_step(ids.clone(), pos.clone(), cache2, "l2")
    d4 = float((ref_l4.float() - got_l4[0, -1].float()).abs().max().item())
    d2 = float((ref_l2.float() - got_l2[0, -1].float()).abs().max().item())
    print(f"[tiny] max|dlogit| adaptive-forced-L4 vs fixed L4 = {d4:.3e} (loops_used={st4['loops_used']})")
    print(f"[tiny] max|dlogit| manual fixed-L2 vs model.forward = {d2:.3e}")
    assert st4["loops_used"] == 4, f"forced escalation did not reach L4: {st4}"
    assert d4 < 1e-4 and d2 < 1e-4, f"manual step diverges from DoryModel.forward: d4={d4} d2={d2}"

    runner = StepRunner(model, probe=args.probe, conf_thresh=args.conf_thresh, hard_thresh=args.hard_thresh)
    results = {}
    for mode in modes:
        r = generate_with_mode(runner, prompt_ids, tok, mode=mode,
                               max_new_tokens=min(args.max_new_tokens, 8) or 8,
                               temperature=0.0, top_p=1.0, seed=args.seed, lm_head_eq=eq)
        assert r["n_generated_tokens"] >= 1
        total_rate = r["l1_exit_rate"] + r["l2_rate"] + r["l4_rate"]
        assert abs(total_rate - 1.0) < 1e-5, (mode, total_rate)
        # sublayer accounting sanity for fixed modes (decode steps only, seq=1)
        if mode == "l1":
            assert r["effective_layers_per_generated_token_excl_prefill"] == 6.0
        if mode == "l2":
            assert r["effective_layers_per_generated_token_excl_prefill"] == 10.0
        results[mode] = r
        print(f"  [tiny {mode}] tok={r['n_generated_tokens']} eff={r['effective_layers_per_token']} "
              f"l1={r['l1_exit_rate']} l2={r['l2_rate']} l4={r['l4_rate']} "
              f"direct_agree={r['direct_probe']['top1_agreement_with_final']}")
    print("[tiny] PASS")
    return {"phase": "F2 tiny-cpu-test", "tiny_max_abs_logit_diff": {"forced_L4": d4, "fixed_L2": d2},
            "config": {"probe": args.probe, "conf_thresh": args.conf_thresh, "hard_thresh": args.hard_thresh},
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
        print(f"[F2] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
