#!/usr/bin/env python3
"""Paired OOD gate: Move 37 (`l1_think_l2_code`) vs standard `l2` on `custom_quick`.

Functional pass@1 (real sandboxed grading via `lib.sandbox.check_solution`)
for Dory 1.0 4B, base or with a LoRA merged via ``merge_and_unload()``:

* ``l2`` -- standard: 2 recurrent loops (112 sublayers/token) for every token.
* ``l1_think_l2_code`` -- Move 37: 1 loop (72) while thinking, 2 loops (112)
  for the code phase. The switch happens *immediately* when the ``</think>``
  token (id 13 for Dory) is generated: the step that predicts ``</think>``
  still counts as think, the following steps are code. Empty CoT
  (``</think>`` is the very first generated token, the F1c "nothink" case)
  is handled cleanly: the next token is already predicted at L2.

Parity with `scripts/eval_f1b_colab.py` (verified in `lib/`):
  * Suite: `lib.custom_bench.build_custom_suite("quick")` (126 problems;
    `--n-problems 0` = all). Selection is deterministic and tier-balanced
    (round-robin easy/medium/hard, suite order restored afterwards), so a
    small ``--n-problems`` covers every tier. The *same* selected list is
    used for every mode (paired design); the per-problem sampling seed is
    ``seed + idx`` (idx = position in the selected list), identical across
    modes.
  * Chat prompt: `lib.gen.format_chat_prompt(..., enable_thinking=True)`,
    NO system prompt for custom problems (cf. eval_f1b_colab.py:151).
  * Sampling: official Dory defaults T=1.0, top_p=0.95 (``--temperature 0.0``
    = greedy works too). top_k / presence_penalty are no-ops for Dory.
  * Grading: candidate = post-``</think>`` text only
    (`lib.gen.split_cot_and_answer`), then
    `lib.sandbox.check_solution(answer_text, test_code=..., entry_point=...,
    io_examples=..., fn_name=..., **sandbox_kwargs)` exactly as in
    eval_f1b_colab.py:156-158.
  * ``truncated`` / ``empty_cot`` definitions copied from eval_f1b_colab.py:
    ``n_total >= max_new_tokens and "</think>" not in text`` /
    ``n_cot_tokens == 0 and "</think>" in text and not truncated``.
  * Per-problem JSONL schema is a superset of the one consumed by
    `scripts/paired_stats_report.py` (`task_id, tier, passed,
    n_cot_tokens, n_total_tokens, latency_s, truncated, empty_cot`).

Generation engine: a faithful, single-prompt replication of
`scripts/f2_spherical_move37_bench.py`'s `StepRunner` (manual
`DoryModel.forward`: input block once; ``h = justnorm(state + input_h)``
then the recurrent block per loop; output block once) with
`DoryLoopCache(mode="last_loop")`, ``past_seen_tokens`` held fixed within a
step, and lm_head applied only to the last position
(``lm_head(h[:, -1:, :])``) so decode stays fast. Single-prompt (rather
than eval_f1b's batched HF generate) is required because the loop count
must switch per token the moment ``</think>`` is emitted. Divergence from
F0/eval_f1b: default budget is ``--max-new-tokens 4096`` (fast gate), not
the official 81920; pass@1 is not comparable across budgets.

Outputs (in ``--output-dir``):
  * ``<prefix>_<mode>.json``    -- per-mode summary (overall + by_tier)
  * ``<prefix>_<mode>.jsonl``   -- per-problem records (flushed per problem)
  * ``<prefix>_summary.json``   -- paired comparison across modes

Examples (from repo root):
    # Base Dory 1.0 4B, 18 balanced problems, official sampling:
    python scripts/eval_move37_ood_gate.py --lora-path <adapter>
    # Greedy, 30 problems:
    python scripts/eval_move37_ood_gate.py --lora-path <adapter> \
        --n-problems 30 --temperature 0.0
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
KV_CACHE_MODE = "last_loop"
THINK_CLOSE_TEXT = "</think>"
THINK_CLOSE_TOKEN_ID_DEFAULT = 13  # Dory </think>; resolved via tokenizer when possible
VALID_MODES = ("l2", "l1_think_l2_code")
TIER_ORDER = ("easy", "medium", "hard")
MAX_PREVIEW_CHARS = 1000


# ---------------------------------------------------------------------------
# Pure-Python helpers (no torch; used by --help and pair/summary statistics)
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    for cand in (Path("/content/coder-comprimido"), _repo_root()):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(float(statistics.median(xs)), 1) if xs else None


def phase_loops(mode: str, in_think: bool) -> int:
    """Loops for ``mode`` given the current phase (Move 37 routing)."""
    if mode == "l2":
        return 2
    if mode == "l1_think_l2_code":
        return 1 if in_think else 2
    raise ValueError(f"unknown mode {mode!r}; valid: {list(VALID_MODES)}")


def validate_modes(raw: str) -> list[str]:
    modes = [m.strip() for m in raw.split(",") if m.strip()]
    bad = [m for m in modes if m not in VALID_MODES]
    if bad:
        raise SystemExit(f"unknown modes {bad}; valid: {list(VALID_MODES)}")
    if not modes:
        raise SystemExit("--modes must list at least one mode")
    if len(set(modes)) != len(modes):
        raise SystemExit(f"duplicate modes in {raw!r}")
    return modes


def select_balanced_problems(problems: list[dict], n_problems: int) -> list[dict]:
    """Tier-balanced deterministic subset, restored to original suite order.

    Round-robins easy -> medium -> hard (then any other tiers, alphabetical),
    taking the next unseen problem of each tier in suite order, until
    ``n_problems`` are chosen (``n_problems <= 0`` or ``>= len`` = all).
    The selected list (hence ``seed + idx`` pairing) is identical for every
    mode because selection happens once, before any generation.
    """
    problems = list(problems)
    if n_problems <= 0 or n_problems >= len(problems):
        return problems
    tiers = [t for t in TIER_ORDER if any(p.get("tier") == t for p in problems)]
    tiers += sorted({str(p.get("tier")) for p in problems} - set(TIER_ORDER))
    by_tier = {t: [p for p in problems if p.get("tier") == t] for t in tiers}
    cursors = {t: 0 for t in tiers}
    chosen: list[dict] = []
    while len(chosen) < n_problems:
        progressed = False
        for t in tiers:
            if len(chosen) >= n_problems:
                break
            if cursors[t] < len(by_tier[t]):
                chosen.append(by_tier[t][cursors[t]])
                cursors[t] += 1
                progressed = True
        if not progressed:  # pragma: no cover - guarded by n < len(problems)
            break
    order = {id(p): i for i, p in enumerate(problems)}
    return sorted(chosen, key=lambda p: order[id(p)])


def _aggregate(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    total_wall = sum(float(r["latency_s"]) for r in records) if n else 0.0
    total_tokens = sum(int(r["n_total_tokens"]) for r in records)
    agg = {
        "n": n,
        "pass1": _mean([float(r["passed"]) for r in records]),
        "n_cot_tokens_mean": _mean([float(r["n_cot_tokens"]) for r in records]),
        "n_cot_tokens_median": _median([float(r["n_cot_tokens"]) for r in records]),
        "n_total_tokens_mean": _mean([float(r["n_total_tokens"]) for r in records]),
        "n_total_tokens_median": _median([float(r["n_total_tokens"]) for r in records]),
        "n_think_tokens_mean": _mean([float(r["n_think_tokens"]) for r in records]),
        "n_code_tokens_mean": _mean([float(r["n_code_tokens"]) for r in records]),
        "truncation_rate": _mean([float(r["truncated"]) for r in records]),
        "empty_cot_rate": _mean([float(r["empty_cot"]) for r in records]),
        "l1_exit_rate_mean": _mean([float(r["l1_exit_rate"]) for r in records]),
        "effective_layers_per_token_mean": _mean(
            [float(r["effective_layers_per_token"]) for r in records]),
        "latency_s_mean": _mean([float(r["latency_s"]) for r in records]),
        "tokens_per_s": round(total_tokens / total_wall, 4) if total_wall > 0 else None,
    }
    agg["pass_at_1"] = agg["pass1"]  # readable alias
    agg["n_passed"] = sum(1 for r in records if r["passed"])
    return agg


def _exact_two_sided_binomial_p(k_smaller: int, n: int) -> float:
    """Exact two-sided p for Binomial(n, 0.5) (same helper as paired_stats_report)."""
    if n <= 0:
        return 1.0
    k = max(0, min(k_smaller, n))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _paired_scope(baseline: dict[str, dict], candidate: dict[str, dict],
                  task_ids: list[str]) -> dict[str, Any]:
    both_pass = cand_only = base_only = both_fail = 0
    for tid in task_ids:
        b, c = bool(baseline[tid]["passed"]), bool(candidate[tid]["passed"])
        if b and c:
            both_pass += 1
        elif c:
            cand_only += 1
        elif b:
            base_only += 1
        else:
            both_fail += 1
    n = len(task_ids)

    def _mean_of(rows: dict[str, dict], key: str) -> float | None:
        vals = [float(rows[t][key]) for t in task_ids if rows[t].get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    def _delta(key: str) -> dict[str, Any]:
        b_m, c_m = _mean_of(baseline, key), _mean_of(candidate, key)
        return {
            "baseline_mean": round(b_m, 4) if b_m is not None else None,
            "candidate_mean": round(c_m, 4) if c_m is not None else None,
            "mean_delta": round(c_m - b_m, 4) if (b_m is not None and c_m is not None) else None,
            "mean_ratio": round(c_m / b_m, 4) if (b_m and c_m is not None) else None,
        }

    def _rate(rows: dict[str, dict], key: str) -> float | None:
        vals = [rows[t][key] for t in task_ids if rows[t].get(key) is not None]
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None

    return {
        "n_paired": n,
        "baseline_pass1": round((both_pass + base_only) / n, 4) if n else None,
        "candidate_pass1": round((both_pass + cand_only) / n, 4) if n else None,
        "delta_pp": round((cand_only - base_only) / n * 100.0, 4) if n else None,
        "both_pass": both_pass, "cand_only": cand_only,
        "base_only": base_only, "both_fail": both_fail,
        "mcnemar_p_value": _exact_two_sided_binomial_p(min(cand_only, base_only),
                                                      cand_only + base_only),
        "n_cot_tokens": _delta("n_cot_tokens"),
        "n_total_tokens": _delta("n_total_tokens"),
        "latency_s": _delta("latency_s"),
        "effective_layers_per_token": _delta("effective_layers_per_token"),
        "l1_exit_rate": _delta("l1_exit_rate"),
        "truncation_rate": {"baseline": _rate(baseline, "truncated"),
                            "candidate": _rate(candidate, "truncated")},
        "empty_cot_rate": {"baseline": _rate(baseline, "empty_cot"),
                           "candidate": _rate(candidate, "empty_cot")},
    }


def paired_comparison(records_by_mode: dict[str, list[dict]],
                      baseline_mode: str) -> dict[str, Any]:
    by_id = {m: {r["task_id"]: r for r in recs} for m, recs in records_by_mode.items()}
    base = by_id[baseline_mode]
    tiers = [t for t in TIER_ORDER if any(r["tier"] == t for r in records_by_mode[baseline_mode])]
    tiers += sorted({str(r["tier"]) for r in records_by_mode[baseline_mode]} - set(TIER_ORDER))
    out: dict[str, Any] = {}
    for mode, cand in by_id.items():
        if mode == baseline_mode:
            continue
        common = sorted(set(base) & set(cand))
        entry: dict[str, Any] = {
            "baseline_mode": baseline_mode, "candidate_mode": mode,
            "n_paired": len(common),
            "overall": _paired_scope(base, cand, common),
            "by_tier": {
                t: _paired_scope(base, cand,
                                 [tid for tid in common if base[tid]["tier"] == t])
                for t in tiers
            },
        }
        out[mode] = entry
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Paired OOD gate: Move 37 (l1_think_l2_code) vs standard l2 "
                    "on sandboxed custom_quick problems (Dory 1.0 4B).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=DORY_REPO,
                   help="HF repo or local path of the base Dory model")
    p.add_argument("--lora-path", default=None,
                   help="optional PEFT adapter dir; merged via merge_and_unload(). "
                        "Omitted = base Dory 1.0 4B")
    p.add_argument("--modes", default="l2,l1_think_l2_code",
                   help="comma-separated subset of: l2,l1_think_l2_code")
    p.add_argument("--suite", default="quick", choices=("quick", "full"),
                   help="custom_quick (126, default) / custom_full (504)")
    p.add_argument("--n-problems", type=int, default=18,
                   help="tier-balanced subset size; 0 = all problems in the suite")
    p.add_argument("--max-new-tokens", type=int, default=4096,
                   help="generation budget per problem (official F0 = 81920)")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="official Dory sampling default; 0.0 = greedy")
    p.add_argument("--top-p", type=float, default=0.95,
                   help="official Dory top-p; used only when temperature > 0")
    p.add_argument("--seed", type=int, default=42,
                   help="base seed; per-problem seed is seed + idx (paired across modes)")
    p.add_argument("--output-dir", default="results/eval_out",
                   help="directory for <prefix>_<mode>.json/.jsonl and <prefix>_summary.json")
    p.add_argument("--prefix", default="move37_ood", help="output file prefix")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Torch path (lazy imports so --help works without torch)
# ---------------------------------------------------------------------------

def _import_dory():
    _ensure_repo_on_path()
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit("PyTorch is required for real runs (not for --help).") from exc
    from lib import dory as dory_mod

    return dory_mod


def _unwrap_backbone(model):
    """Return (causal-LM model, backbone, lm_head) tolerating PEFT wrappers.

    Copied from scripts/f2_spherical_move37_bench.py.
    """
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
    """Manual DoryModel.forward replication with per-token loop routing.

    Replicates lib/dory.py DoryModel.forward exactly (input block once;
    recurrent: ``h = justnorm(state + input_h)`` then the recurrent block,
    ``state = justnorm(h)``; output block once) as in
    scripts/f2_spherical_move37_bench.py, but chooses the loop count per
    step from the phase (``l1_think_l2_code``) or always 2 (``l2``).
    Cache: ``DoryLoopCache(mode="last_loop")``; ``past_seen_tokens`` held
    fixed within a step and ``seen_tokens`` advanced once at step end.
    lm_head is applied only to the last position: ``lm_head(h[:, -1:, :])``.
    """

    def __init__(self, model):
        import torch

        self.torch = torch
        self.dory = _import_dory()
        self.causal_lm, self.backbone, self.lm_head = _unwrap_backbone(model)
        cfg = self.backbone.config
        self.n_in = int(cfg.n_input_layers)
        self.n_rec = int(cfg.n_recurrent_layers)
        self.n_out = int(cfg.n_output_layers)
        self.layers = self.backbone.layers
        self.justnorm = self.dory.justnorm

    @property
    def l1_sublayers(self) -> int:
        return self.n_in + self.n_rec + self.n_out

    @property
    def l2_sublayers(self) -> int:
        return self.n_in + 2 * self.n_rec + self.n_out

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
        """Output block + lm_head at the LAST position only. Returns logits row."""
        h_out = self._run_output(state, position_ids, cache, past_seen, stats)
        logits = self.lm_head(h_out[:, -1:, :])  # last position only: fast decode
        stats["lm_head_calls"] += 1
        return logits[0, -1]

    def run_step(self, input_ids, position_ids, cache, mode: str, *, in_think: bool = True):
        """One forward step (prefill S>1 or decode S=1).

        Returns ``(logits_last_row, stats)``; stats carries ``loops_used``
        (1 or 2), sublayer / lm_head counts for layer accounting.
        """
        torch = self.torch
        stats = {"sublayers": 0, "lm_head_calls": 0, "loops_used": 0, "in_think": bool(in_think)}
        past_seen = int(cache.seen_tokens)
        loops = phase_loops(mode, in_think)

        with torch.no_grad():
            h = self.backbone.embeddings(input_ids)
            h = self._run_layers(self.layers[:self.n_in], h, position_ids, cache, 0, True, past_seen, stats)
            input_h = h
            h1 = self._recurrent_once(input_h, input_h, position_ids, cache, 0, past_seen, stats)
            if loops == 1:
                logits = self._logits_from_state(h1, position_ids, cache, past_seen, stats)
            else:
                h2 = self._recurrent_once(h1, input_h, position_ids, cache, 1, past_seen, stats)
                logits = self._logits_from_state(h2, position_ids, cache, past_seen, stats)
            stats["loops_used"] = int(loops)
            cache.seen_tokens = past_seen + int(input_ids.shape[1])
            return logits, stats


def _sample_next(logits_row, temperature: float, top_p: float, generator) -> int:
    """Greedy if temperature == 0, else temperature + top-p sampling (f2 logic)."""
    import torch

    if temperature <= 0.0:
        return int(logits_row.argmax().item())
    # CPU probs so a CPU generator works regardless of the logits' device.
    probs = torch.softmax(logits_row.float() / float(temperature), dim=-1).cpu()
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=0)
        keep = cum - sorted_probs < top_p
        sorted_probs = sorted_probs * keep
        sorted_probs = sorted_probs / sorted_probs.sum()
        pick = torch.multinomial(sorted_probs, 1, generator=generator).item()
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, 1, generator=generator).item())


def resolve_think_end_id(tokenizer) -> int:
    """``</think>`` token id: via tokenizer, falling back to Dory's id 13 (f2 logic)."""
    if tokenizer is not None:
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(conv):
            try:
                v = conv(THINK_CLOSE_TEXT)
                if isinstance(v, int) and v >= 0:
                    return int(v)
            except Exception:  # noqa: BLE001
                pass
        enc = getattr(tokenizer, "encode", None)
        if callable(enc):
            try:
                ids = enc(THINK_CLOSE_TEXT, add_special_tokens=False)
            except TypeError:
                ids = enc(THINK_CLOSE_TEXT)
            if ids and len(ids) == 1:
                return int(ids[0])
    return THINK_CLOSE_TOKEN_ID_DEFAULT


def _initial_in_think(prompt_ids, prompt_ended_with_think: bool, think_end_id: int) -> bool:
    """Think phase until ``</think>`` appears in the prompt (f2 logic).

    Prompts built with ``enable_thinking=True`` end with ``<think>`` and contain
    no ``</think>``, so this is True; the id scan only matters for templates
    that close think inside the prompt.
    """
    ids = [int(x) for x in prompt_ids]
    if think_end_id is not None and int(think_end_id) in ids:
        # A <think> after the last </think> reopens the think phase; without a
        # resolvable open id, prompt_ended_with_think is the fallback signal.
        return bool(prompt_ended_with_think)
    return True


def _eos_id_set(tokenizer) -> set[int]:
    eos = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
    if isinstance(eos, int):
        return {int(eos)}
    if isinstance(eos, (list, tuple)):
        return {int(x) for x in eos if isinstance(x, int)}
    return set()


def _strip_trailing_special(text: str) -> str:
    """Strip trailing EOS/chat special tokens before sandbox extraction."""
    t = text
    for tok in ("<|im_end|>", "<|endoftext|>", "</s>", "<|end|>", "<|eot_id|>"):
        t = t.replace(tok, "")
    return t.strip()


def _decode(tokenizer, ids: list[int]) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except Exception:  # noqa: BLE001
        return tokenizer.decode(ids)


def generate_one(runner, prompt_ids, tokenizer, *, mode, max_new_tokens, temperature,
                 top_p, seed, think_end_id, prompt_ended_with_think) -> dict:
    """Single-prompt decode with on-the-fly ``</think>`` phase switching.

    The step that predicts ``</think>`` was run in the think phase; the
    ``in_think`` flag flips *immediately* after that token is sampled, so
    the next step already uses the code-phase loop count. Empty CoT
    (``</think>`` first) therefore costs exactly one L1 step (the prefill)
    under ``l1_think_l2_code`` and then runs at L2.
    """
    import torch

    dory = runner.dory
    device = next(runner.backbone.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cache = dory.DoryLoopCache(mode="last_loop")
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    eos_ids = _eos_id_set(tokenizer)
    in_think = _initial_in_think(prompt_ids, prompt_ended_with_think, think_end_id)

    generated: list[int] = []
    phases: list[bool] = []  # phase of the step that predicted each generated token
    t0 = time.perf_counter()
    cur_logits, prefill_stats = runner.run_step(ids, pos, cache, mode, in_think=in_think)
    step_stats = [prefill_stats]  # step_stats[k] produced generated[k]
    end_think_at: int | None = None
    for _ in range(int(max_new_tokens)):
        nxt = _sample_next(cur_logits, temperature, top_p, gen)
        generated.append(nxt)
        phases.append(bool(in_think))
        if len(generated) >= int(max_new_tokens):
            break
        if nxt in eos_ids:
            break
        if in_think and int(nxt) == int(think_end_id):
            in_think = False  # switch NOW: next step is code phase (L2 for Move 37)
            end_think_at = len(generated) - 1
        step_ids = torch.tensor([[nxt]], dtype=torch.long, device=device)
        positions = torch.tensor([[cache.seen_tokens]], dtype=torch.long, device=device)
        cur_logits, st = runner.run_step(step_ids, positions, cache, mode, in_think=in_think)
        step_stats.append(st)
    wall_s = time.perf_counter() - t0

    if end_think_at is None and int(think_end_id) in generated:
        end_think_at = generated.index(int(think_end_id))
    else:
        # The loop above breaks on EOS/max before registering a trailing
        # </think>; recover its index from the token stream.
        if end_think_at is None and generated and int(generated[-1]) == int(think_end_id):
            end_think_at = len(generated) - 1

    n_steps = max(1, len(step_stats))
    loops_hist = [s["loops_used"] for s in step_stats]
    decode_stats = step_stats[1:]
    sublayers = sum(s["sublayers"] for s in step_stats)
    decode_sublayers = sum(s["sublayers"] for s in decode_stats)
    return {
        "generated_ids": generated,
        "generated_text": _decode(tokenizer, generated) if generated else "",
        "n_total_tokens": len(generated),
        "wall_s": round(wall_s, 4),
        "tokens_per_s": round(len(generated) / wall_s, 4) if wall_s > 0 else None,
        # f2 definition: total sublayers (prefill is seq-weighted) / forward steps
        "effective_layers_per_token": round(sublayers / n_steps, 4),
        "effective_layers_per_token_decode_only": (
            round(decode_sublayers / max(1, len(decode_stats)), 4) if decode_stats else None),
        "l1_exit_rate": round(loops_hist.count(1) / n_steps, 6),
        "n_think_tokens": int(sum(1 for p in phases if p)),
        "n_code_tokens": int(sum(1 for p in phases if not p)),
        "end_think_at": end_think_at,
    }


def load_model(args):
    """Base Dory via `lib.dory.load_dory`; optional LoRA merged (zero overhead)."""
    dory = _import_dory()
    model, tokenizer = dory.load_dory(args.model, n_loops=2, kv_cache_mode=KV_CACHE_MODE,
                                      torch_dtype="bfloat16", device_map="auto")
    merged = False
    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(args.lora_path).expanduser()))
        try:
            model = model.merge_and_unload()
            merged = True
            print(f"[gate] LoRA merged via merge_and_unload(): {args.lora_path}")
        except Exception as exc:  # noqa: BLE001
            # f2 behaviour: keep going with the PEFT wrapper (StepRunner unwraps it)
            print(f"[gate] WARNING: merge_and_unload failed ({exc}); continuing with PEFT wrapper.")
    model.eval()
    return model, tokenizer, merged


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args, modes: list[str]) -> dict:
    _import_dory()  # exits cleanly if torch missing, before heavy imports
    import torch

    _ensure_repo_on_path()
    from lib.custom_bench import CUSTOM_PROTOCOL_ID, build_custom_suite
    from lib.gen import THINK_CLOSE, count_cot_tokens, format_chat_prompt, split_cot_and_answer
    from lib.sandbox import check_solution

    torch.manual_seed(int(args.seed))
    problems_all = build_custom_suite("quick") if args.suite == "quick" else build_custom_suite(args.suite)
    problems = select_balanced_problems(problems_all, int(args.n_problems))
    if not problems:
        raise SystemExit("[gate] empty problem selection (check --suite/--n-problems)")
    print(f"[gate] suite custom_{args.suite} ({CUSTOM_PROTOCOL_ID}): "
          f"{len(problems)}/{len(problems_all)} problems (tier-balanced)")

    t_load = time.perf_counter()
    model, tokenizer, merged = load_model(args)
    load_s = time.perf_counter() - t_load
    print(f"[gate] model ready in {load_s:.1f}s | lora={args.lora_path} merged={merged} | "
          f"temp={args.temperature} top_p={args.top_p} budget={args.max_new_tokens} "
          f"seed={args.seed} (per-problem seed+idx)")

    runner = StepRunner(model)
    think_end_id = resolve_think_end_id(tokenizer)
    fixed_sublayers = {"L1": runner.l1_sublayers, "L2": runner.l2_sublayers}
    print(f"[gate] fixed sublayers/token: L1={fixed_sublayers['L1']} L2={fixed_sublayers['L2']} "
          f"| </think> id={think_end_id} | kv_cache={KV_CACHE_MODE}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "script": "eval_move37_ood_gate",
        "model": args.model, "lora_path": str(args.lora_path) if args.lora_path else None,
        "lora_merged": merged, "suite": f"custom_{args.suite}",
        "custom_protocol": CUSTOM_PROTOCOL_ID,
        "modes": modes, "kv_cache_mode": KV_CACHE_MODE,
        "sampling": {"temperature": float(args.temperature), "top_p": float(args.top_p),
                     "seed": int(args.seed), "per_problem_seed": "seed + idx (paired across modes)"},
        "max_new_tokens": int(args.max_new_tokens),
        "n_problems_requested": int(args.n_problems) or len(problems_all),
        "n_problems_evaluated": len(problems),
        "think_close_id": int(think_end_id),
        "fixed_sublayers_per_token": fixed_sublayers,
        "load_s": round(load_s, 1),
    }

    records_by_mode: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    for mode in modes:
        jsonl_path = out_dir / f"{args.prefix}_{mode}.jsonl"
        json_path = out_dir / f"{args.prefix}_{mode}.json"
        records: list[dict] = []
        t_mode = time.perf_counter()
        with jsonl_path.open("w", encoding="utf-8") as jf:
            for idx, prob in enumerate(problems):
                prompt_text = format_chat_prompt(
                    tokenizer, prob["prompt"], system_prompt=prob.get("system_prompt"),
                    enable_thinking=True)
                prompt_ended_with_think = prompt_text.rstrip().endswith("<think>")
                try:
                    prompt_ids = tokenizer(
                        prompt_text, return_tensors="pt")["input_ids"].tolist()[0]
                except Exception:  # noqa: BLE001
                    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                prompt_ids = [int(x) for x in prompt_ids]

                gen = generate_one(
                    runner, prompt_ids, tokenizer, mode=mode,
                    max_new_tokens=int(args.max_new_tokens),
                    temperature=float(args.temperature), top_p=float(args.top_p),
                    seed=int(args.seed) + idx, think_end_id=int(think_end_id),
                    prompt_ended_with_think=prompt_ended_with_think)
                text = gen["generated_text"]
                n_cot = int(count_cot_tokens(
                    "", tokenizer=tokenizer, token_ids=gen["generated_ids"],
                    prompt_ended_with_think=prompt_ended_with_think))
                truncated = bool(gen["n_total_tokens"] >= int(args.max_new_tokens)
                                 and THINK_CLOSE not in text)
                empty_cot = bool(n_cot == 0 and THINK_CLOSE in text and not truncated)
                _, answer_text = split_cot_and_answer(
                    text, prompt_ended_with_think=prompt_ended_with_think)
                answer_text = _strip_trailing_special(answer_text)
                sb = check_solution(answer_text, test_code=prob.get("test_code"),
                                    entry_point=prob.get("entry_point"),
                                    io_examples=prob.get("io_examples"),
                                    fn_name=prob.get("fn_name"),
                                    **prob.get("sandbox_kwargs", {}))

                rec = {
                    # --- schema consumed by scripts/paired_stats_report.py ---
                    "task_id": str(prob["task_id"]),
                    "tier": prob.get("tier"),
                    "passed": bool(sb.passed),
                    "n_cot_tokens": n_cot,
                    "n_total_tokens": int(gen["n_total_tokens"]),
                    "latency_s": round(float(gen["wall_s"]), 3),
                    "truncated": truncated,
                    "empty_cot": empty_cot,
                    "l1_exit_rate": float(gen["l1_exit_rate"]),
                    "effective_layers_per_token": float(gen["effective_layers_per_token"]),
                    # --- extras (ignored by paired_stats_report) ---
                    "mode": mode,
                    "family": prob.get("family"),
                    "error_type": getattr(sb, "error_type", None),
                    "n_think_tokens": int(gen["n_think_tokens"]),
                    "n_code_tokens": int(gen["n_code_tokens"]),
                    "effective_layers_per_token_decode_only": gen[
                        "effective_layers_per_token_decode_only"],
                    "wall_s": round(float(gen["wall_s"]), 3),
                    "tokens_per_s": gen["tokens_per_s"],
                    "end_think_at": gen["end_think_at"],
                    "problem_idx": idx,
                    "seed": int(args.seed) + idx,
                    "cot_preview": text[:MAX_PREVIEW_CHARS],
                }
                records.append(rec)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
                print(f"  [{mode} {idx}] {rec['task_id']} tier={rec['tier']} "
                      f"passed={rec['passed']} cot={n_cot} total={rec['n_total_tokens']} "
                      f"think={rec['n_think_tokens']} code={rec['n_code_tokens']} "
                      f"trunc={truncated} empty_cot={empty_cot} "
                      f"l1_exit={rec['l1_exit_rate']} eff_layers={rec['effective_layers_per_token']} "
                      f"{rec['tokens_per_s']} tok/s")
        if not records:
            raise SystemExit(f"[gate] no generations completed for mode {mode!r}")
        records_by_mode[mode] = records
        mode_wall = time.perf_counter() - t_mode
        overall = _aggregate(records)
        summary = {
            **config,
            "mode": mode,
            "wall_s": round(mode_wall, 1),
            "tokens_per_s": round(sum(r["n_total_tokens"] for r in records) / mode_wall, 4)
            if mode_wall > 0 else None,
            "overall": overall,
            "by_tier": {t: _aggregate([r for r in records if r["tier"] == t])
                        for t in TIER_ORDER
                        if any(r["tier"] == t for r in records)},
            "per_problem_jsonl": str(jsonl_path),
        }
        summaries[mode] = summary
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[gate] {mode}: pass@1={overall['pass1']} n={overall['n']} "
              f"l1_exit={overall['l1_exit_rate_mean']} "
              f"eff_layers/tok={overall['effective_layers_per_token_mean']} "
              f"trunc={overall['truncation_rate']} empty_cot={overall['empty_cot_rate']} "
              f"-> {json_path} (+ {jsonl_path})")

    baseline_mode = "l2" if "l2" in records_by_mode else modes[0]
    paired = paired_comparison(records_by_mode, baseline_mode)
    summary_path = out_dir / f"{args.prefix}_summary.json"
    combined = {
        **config,
        "baseline_mode": baseline_mode,
        "modes": {m: {"overall": summaries[m]["overall"], "by_tier": summaries[m]["by_tier"],
                      "wall_s": summaries[m]["wall_s"], "tokens_per_s": summaries[m]["tokens_per_s"],
                      "json": str(out_dir / f"{args.prefix}_{m}.json"),
                      "jsonl": str(out_dir / f"{args.prefix}_{m}.jsonl")}
                  for m in modes},
        "paired": paired,
        "note": ("paired across modes on task_id; per-problem seed = seed + idx identical "
                 "for every mode; McNemar p is exact two-sided binomial"),
    }
    summary_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gate] wrote {summary_path}")
    for mode, entry in paired.items():
        o = entry["overall"]
        print(f"[gate] paired {baseline_mode} -> {mode}: pass@1 "
              f"{o['baseline_pass1']} -> {o['candidate_pass1']} (delta {o['delta_pp']}pp, "
              f"McNemar p={o['mcnemar_p_value']:.3f}) "
              f"eff_layers {o['effective_layers_per_token']['baseline_mean']} -> "
              f"{o['effective_layers_per_token']['candidate_mean']}")
    return combined


def main(argv=None) -> int:
    args = parse_args(argv)
    modes = validate_modes(args.modes)
    if int(args.n_problems) < 0:
        raise SystemExit("[gate] --n-problems must be >= 0 (0 = all)")
    if int(args.max_new_tokens) < 1:
        raise SystemExit("[gate] --max-new-tokens must be >= 1")
    if float(args.temperature) < 0.0:
        raise SystemExit("[gate] --temperature must be >= 0 (0 = greedy)")
    if not (0.0 < float(args.top_p) <= 1.0):
        raise SystemExit("[gate] --top-p must be in (0, 1]")
    if args.lora_path and not Path(args.lora_path).expanduser().is_dir():
        raise SystemExit(f"[gate] --lora-path is not a directory: {args.lora_path}")
    run(args, modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
