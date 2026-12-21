#!/usr/bin/env python3
"""Two-Phase vLLM Split for Move 37 (``l1_think_l2_code``) on HE+ / MBPP+.

Implements the v1 blueprint of
``docs/f2/MOVE37_VLLM_FEASIBILITY_2026-12-20.md`` (GO: two-phase split;
NO-GO: mixed loop depths inside one vLLM batch):

* **Phase 1 (Think, L=1)** -- engine built with
  ``hf_overrides={"n_recurrent_loops": 1, "recurrent_kv_cache_mode": ...}``,
  ``stop_token_ids=[</think>_id]`` and ``include_stop_str_in_output=True``.
  Think-Guard is the same *native* two-stage mechanism as
  ``scripts/eval_ood_ablations_vllm.py``: stage A bans ``</think>`` (``logit_bias``
  with ``bad_words`` fallback) for ``--min-think-tokens``, stage B continues the
  same prompts unbanned with the remaining CoT budget. A locally defined logits
  processor is *not* used in run mode: vLLM V1 pickles ``SamplingParams`` to the
  spawned engine-core process, where a class defined in ``__main__`` cannot be
  imported. All CoTs are generated in one batch per stage.
* **Phase 2 (Code, L=2)** -- the Phase-1 engine is destroyed
  (``del``/``gc.collect()``/``torch.cuda.empty_cache()``), a second engine is
  built with ``n_recurrent_loops=2`` and fed the exact continuation prompts
  ``prompt_phase1 + closed_cot`` where ``closed_cot`` ends with exactly one
  ``</think>``. All code completions are generated in one batch, then the
  engine is destroyed too.
* **Evaluation** -- EvalPlus loading, grading, code extraction and the
  JSON/JSONL summary schema follow ``scripts/eval_ood_ablations_vllm.py``
  (``lib.evals._load_evalplus_problems``, ``lib.gen.split_cot_and_answer`` /
  ``count_cot_tokens`` / ``format_chat_prompt``, ``lib.sandbox`` fallback).

Move 37 accounting (per problem and in the summary):
``phase1_wall_s``, ``phase2_wall_s``, ``total_wall_s``, ``cot_mean``,
``code_mean``, ``total_mean``, ``effective_sublayers_per_token``
(``(72*cot + 112*code) / total``), ``pass1``, ``empty_cot_rate``,
``trunc_rate`` (plus ``think_trunc_rate``).

``--mode dry-run`` is the CPU-only (0 CU, no torch/vLLM) deterministic
synthetic pipeline: it exercises prompt stitching, stop-token handling,
Think-Guard interaction, sublayer accounting and summary JSON emission.

Heavy imports (torch / vllm / transformers / evalplus / lib.*) are lazy and
only happen inside ``--mode run``, so ``--help``, the dry run and the unit
tests work on a CPU machine without a GPU.

Usage (from repo root, GPU box):
    python scripts/eval_move37_twophase_vllm.py --mode run \\
        --merged-dir results/merged_dory_lora --benchmarks he_plus,mbpp_plus \\
        --min-think-tokens 16 --tag twophase_mt16 --output-dir results/move37_twophase
    python scripts/eval_move37_twophase_vllm.py --mode dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# Must be set before any torch/vllm import so vLLM V1 EngineCore spawns cleanly.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

BENCHMARKS = ("he_plus", "mbpp_plus")
_BENCH_ALIASES = {
    "he_plus": "he_plus", "humaneval_plus": "he_plus", "humaneval+": "he_plus",
    "mbpp_plus": "mbpp_plus", "mbpp+": "mbpp_plus",
}
# lib.evals bench key -> _load_evalplus_problems label.
_BENCH_LABEL = {"he_plus": "humaneval+", "mbpp_plus": "mbpp+"}
THINK_OPEN = " thinking"
THINK_CLOSE = "</think>"
FALLBACK_THINK_CLOSE_ID = 13
KV_CACHE_MODE = "per_loop"  # lib/gen.py / merge script convention

# Dory 1.0 4B layer layout (docs/f2/MOVE37_VLLM_FEASIBILITY_2026-12-20.md §3).
N_INPUT_LAYERS = 16
N_RECURRENT_LAYERS = 40
N_OUTPUT_LAYERS = 16
N_PARAMS = 4.0e9


# --------------------------------------------------------------------------- #
# Pure helpers (stdlib only; used by dry-run and unit tests)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SublayerConfig:
    """Dory layer layout: ``n_input + loops*n_recurrent + n_output`` sublayers/token."""

    n_input: int = N_INPUT_LAYERS
    n_recurrent: int = N_RECURRENT_LAYERS
    n_output: int = N_OUTPUT_LAYERS

    def sublayers(self, loops: int) -> int:
        if loops < 1:
            raise ValueError(f"loops must be >= 1, got {loops}")
        return int(self.n_input + int(loops) * self.n_recurrent + self.n_output)


DEFAULT_SUBLAYERS = SublayerConfig()


@dataclass(frozen=True)
class StitchResult:
    """Outcome of stitching Phase-1 CoT into the Phase-2 continuation prompt."""

    prompt: str | None
    continuation: str
    think_truncated: bool = False
    forced_close: bool = False
    skipped: bool = False
    duplicates_removed: int = 0
    close_appended: bool = False


def stitch_phase2_prompt(
    prompt: str,
    phase1_text: str,
    *,
    think_close: str = THINK_CLOSE,
    truncated: bool = False,
    force_close_truncated: bool = True,
    append_newline: bool = True,
) -> StitchResult:
    """Build ``prompt + closed_cot`` where ``closed_cot`` ends with exactly one ``</think>``.

    * normal ``</think>`` termination: trailing duplicates are collapsed to one;
    * post-``</think>`` junk is dropped (Phase 1 stops at the close token);
    * empty CoT: continuation is just ``</think>`` (+ newline);
    * truncated think (no ``</think>``): flagged ``think_truncated``; with
      ``force_close_truncated`` the close is force-appended, otherwise the
      problem is skipped from Phase 2 (``prompt=None``).
    """
    text = str(phase1_text or "").rstrip()
    duplicates = 0
    idx = text.rfind(think_close)
    if idx != -1:
        head = text[:idx].rstrip()
        while head.endswith(think_close):
            head = head[: -len(think_close)].rstrip()
        closed = head + think_close
        duplicates = max(0, text.count(think_close) - 1)
        think_truncated = False
        forced = False
        appended = False
    else:
        think_truncated = bool(truncated)
        if truncated and not force_close_truncated:
            return StitchResult(
                prompt=None,
                continuation="",
                think_truncated=True,
                forced_close=False,
                skipped=True,
                duplicates_removed=0,
            )
        closed = text + think_close
        forced = bool(truncated)
        appended = True
    continuation = closed + ("\n" if append_newline else "")
    return StitchResult(
        prompt=f"{prompt}{continuation}",
        continuation=continuation,
        think_truncated=think_truncated,
        forced_close=forced,
        skipped=False,
        duplicates_removed=duplicates,
        close_appended=appended,
    )


def is_think_truncated(
    text: str,
    token_ids: list[int] | None,
    finish_reason: str,
    *,
    think_close: str = THINK_CLOSE,
    think_close_token_id: int = FALLBACK_THINK_CLOSE_ID,
) -> bool:
    """True only when Phase 1 hit its budget without ever emitting ``</think>``."""
    if str(finish_reason) != "length":
        return False
    if think_close in str(text or ""):
        return False
    return not (token_ids and int(think_close_token_id) in token_ids)


def cot_closed(
    out: GenOut, *, think_close: str = THINK_CLOSE, think_close_token_id: int = FALLBACK_THINK_CLOSE_ID
) -> bool:
    """True when Phase 1 emitted ``</think>``, in the text or as the stop token id."""
    if think_close in str(out.text or ""):
        return True
    return bool(out.token_ids) and int(think_close_token_id) in [int(t) for t in out.token_ids]


def count_cot_token_ids(
    token_ids: list[int], *, think_close_token_id: int = FALLBACK_THINK_CLOSE_ID
) -> int:
    """CoT tokens = generated tokens before the ``</think>`` id (dry-run counter)."""
    ids = [int(t) for t in (token_ids or [])]
    try:
        return max(0, ids.index(int(think_close_token_id)))
    except ValueError:
        return len(ids)


def answer_after_close(text: str, *, think_close: str = THINK_CLOSE) -> str:
    """Post-``</think>`` answer text (dry-run equivalent of split_cot_and_answer)."""
    raw = str(text or "")
    idx = raw.find(think_close)
    if idx == -1:
        return ""
    return raw[idx + len(think_close):].strip()


def effective_sublayers_per_token(
    cot_tokens: int,
    code_tokens: int,
    *,
    cfg: SublayerConfig = DEFAULT_SUBLAYERS,
    loops_think: int = 1,
    loops_code: int = 2,
) -> float | None:
    """Move 37 mean sublayers/token: ``(S(loops_think)*cot + S(loops_code)*code) / total``."""
    cot = max(0, int(cot_tokens))
    code = max(0, int(code_tokens))
    total = cot + code
    if total <= 0:
        return None
    work = cfg.sublayers(loops_think) * cot + cfg.sublayers(loops_code) * code
    return round(work / total, 6)


def work_accounting(
    cot_tokens: int,
    code_tokens: int,
    *,
    cfg: SublayerConfig = DEFAULT_SUBLAYERS,
    loops_think: int = 1,
    loops_code: int = 2,
    n_params: float = N_PARAMS,
) -> dict[str, Any]:
    """Sublayer-token and FLOP accounting for a two-phase run.

    FLOP convention from the feasibility doc §3: one sublayer-token of the L=1
    graph is ``2 * n_params / S(1)`` FLOPs (≈0.111 GFLOP for 4.0B params).
    """
    cot = max(0, int(cot_tokens))
    code = max(0, int(code_tokens))
    total = cot + code
    s1 = cfg.sublayers(loops_think)
    s2 = cfg.sublayers(loops_code)
    sublayer_tokens = s1 * cot + s2 * code
    flop_per_sublayer_token = 2.0 * float(n_params) / s1
    est_flops = sublayer_tokens * flop_per_sublayer_token
    return {
        "cot_tokens": cot,
        "code_tokens": code,
        "total_tokens": total,
        "sublayers_l1": s1,
        "sublayers_l2": s2,
        "sublayer_tokens": int(sublayer_tokens),
        "effective_sublayers_per_token": effective_sublayers_per_token(
            cot, code, cfg=cfg, loops_think=loops_think, loops_code=loops_code
        ),
        "flop_per_sublayer_token": flop_per_sublayer_token,
        "est_flops": est_flops,
        "est_tflops": est_flops / 1e12,
    }


class MinThinkLogitsProcessor:
    """Mask ``</think>`` to -inf until ``min_think_tokens`` tokens were generated.

    Verbatim semantics of ``scripts/eval_ood_ablations_vllm.py``: duck-typed
    (no torch import), accepts ``(token_ids, logits)`` and
    ``(prompt_tokens, generated_tokens, logits)`` plus keyword ``logits=``,
    mutates ``logits`` in place (tolerating a leading batch dim) and returns it.
    """

    def __init__(self, think_close_token_id: int, min_think_tokens: int) -> None:
        self.think_close_token_id = int(think_close_token_id)
        self.min_think_tokens = int(min_think_tokens)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        logits = kwargs.get("logits")
        if len(args) >= 3:
            past_token_ids = args[-2]
            logits = args[-1]
        elif len(args) == 2:
            past_token_ids, logits = args
        elif len(args) == 1 and logits is None:
            past_token_ids, logits = (), args[0]
        else:
            past_token_ids = ()
        if logits is None:
            raise TypeError(
                f"MinThinkLogitsProcessor: no logits in args={len(args)} kwargs={sorted(kwargs)}"
            )
        try:
            n_past = len(past_token_ids)
        except TypeError:
            n_past = 0
        if n_past < self.min_think_tokens:
            try:
                logits[..., self.think_close_token_id] = float("-inf")
            except Exception:  # noqa: BLE001 - duck-typed logits (list/tensor/batch)
                logits[self.think_close_token_id] = float("-inf")
        return logits


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Two-Phase vLLM Split for Move 37 (l1_think_l2_code): Phase 1 thinks at L=1, "
            "Phase 2 codes at L=2, on HE+/MBPP+."
        ),
    )
    p.add_argument("--mode", choices=("run", "dry-run"), default="dry-run",
                   help="run: real two-phase vLLM (GPU) | dry-run: CPU synthetic pipeline (default)")
    p.add_argument("--merged-dir", default=None,
                   help="path to merged BF16 Dory model dir for vLLM (required for --mode run)")
    p.add_argument("--benchmarks", default="he_plus,mbpp_plus",
                   help="comma-separated subset of he_plus,mbpp_plus (default: he_plus,mbpp_plus)")
    p.add_argument("--min-think-tokens", type=int, default=16,
                   help="Think-Guard: mask </think> to -inf until N generated tokens (default: 16)")
    p.add_argument("--max-think-tokens", type=int, default=4096,
                   help="Phase-1 CoT budget (default: 4096)")
    p.add_argument("--max-new-tokens", type=int, default=16000,
                   help="Phase-2 code budget (default: 16000)")
    p.add_argument("--on-think-truncation", choices=("force_close", "skip"), default="force_close",
                   help="Phase 1 hit max tokens without </think>: force-append it or skip Phase 2")
    p.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (default: 1.0)")
    p.add_argument("--top-p", type=float, default=0.95, help="nucleus top-p (default: 0.95)")
    p.add_argument("--seed", type=int, default=42, help="sampling/engine seed (default: 42)")
    p.add_argument("--kv-cache-mode", choices=("per_loop", "last_loop"), default=KV_CACHE_MODE,
                   help=f"recurrent KV cache mode (default: {KV_CACHE_MODE})")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90,
                   help="vLLM GPU memory fraction per phase (default: 0.90)")
    p.add_argument("--max-model-len", type=int, default=0,
                   help="override engine context; 0 = max_think + max_new + slack (default: 0)")
    p.add_argument("--max-model-len-slack", type=int, default=4096,
                   help="slack added to the auto context length (default: 4096)")
    p.add_argument("--limit-problems", type=int, default=0,
                   help="use only the first N problems per benchmark; 0 = all (default: 0)")
    p.add_argument("--tag", default=None, help="label for output filenames (default: twophase_mt<N>)")
    p.add_argument("--output-dir", default="results/move37_twophase", help="output directory")
    return p.parse_args(argv)


def _parse_benchmarks(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.split(","):
        key = tok.strip().lower().replace("-", "_")
        if not key:
            continue
        canon = _BENCH_ALIASES.get(key)
        if canon is None:
            raise SystemExit(f"[twophase] unknown benchmark {tok!r}; choose a subset of {','.join(BENCHMARKS)}")
        if canon not in out:
            out.append(canon)
    if not out:
        raise SystemExit("[twophase] --benchmarks selects no benchmark")
    return out


def _safe_tag(raw: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._") or "twophase"
    return tag


def _validate(args: argparse.Namespace) -> None:
    if args.min_think_tokens < 0:
        raise SystemExit("[twophase] --min-think-tokens must be >= 0")
    if args.max_think_tokens < 1 or args.max_new_tokens < 1:
        raise SystemExit("[twophase] --max-think-tokens and --max-new-tokens must be >= 1")
    if args.min_think_tokens >= args.max_think_tokens:
        raise SystemExit("[twophase] --min-think-tokens must be < --max-think-tokens")
    if args.temperature < 0 or not (0.0 < args.top_p <= 1.0):
        raise SystemExit("[twophase] --temperature must be >= 0 and --top-p in (0, 1]")
    if not (0.0 < args.gpu_memory_utilization <= 1.0):
        raise SystemExit("[twophase] --gpu-memory-utilization must be in (0, 1]")
    if args.limit_problems < 0:
        raise SystemExit("[twophase] --limit-problems must be >= 0")
    args.benchmarks = _parse_benchmarks(args.benchmarks)
    args.tag = _safe_tag(args.tag) if args.tag else f"twophase_mt{int(args.min_think_tokens)}"
    if args.mode == "run":
        if not args.merged_dir:
            raise SystemExit("[twophase] --merged-dir is required for --mode run")
        merged = Path(args.merged_dir).expanduser()
        if not merged.is_dir():
            raise SystemExit(f"[twophase] --merged-dir is not an existing directory: {merged}")
        args.merged_dir = str(merged)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


# --------------------------------------------------------------------------- #
# Two-phase core (pure: engines, counters and grader are injected)
# --------------------------------------------------------------------------- #
@dataclass
class GenOut:
    """Minimal generation output used by the two-phase core."""

    text: str
    token_ids: list[int] | None = None
    finish_reason: str = "stop"


def _two_phase_core(
    problems: list[dict[str, Any]],
    prompts: list[str],
    *,
    phase1_generate: Callable[[list[str]], list[GenOut]],
    phase2_generate: Callable[[list[str]], list[GenOut]],
    count_cot: Callable[[GenOut], int],
    count_code: Callable[[GenOut], int],
    extract_answer: Callable[[str], str],
    grade: Callable[[dict[str, Any], str], tuple[bool, str | None]],
    cfg: SublayerConfig = DEFAULT_SUBLAYERS,
    loops_think: int = 1,
    loops_code: int = 2,
    max_code_tokens: int = 16000,
    force_close_truncated: bool = True,
    think_close_token_id: int = FALLBACK_THINK_CLOSE_ID,
    backend: str = "vllm",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Phase 1 -> stitch -> Phase 2 -> grade, returning (records, summary)."""
    n = len(problems)
    if n != len(prompts):
        raise ValueError(f"problems/prompts length mismatch: {n} != {len(prompts)}")

    t0 = time.perf_counter()
    p1_outs = list(phase1_generate(list(prompts)))
    phase1_wall_s = time.perf_counter() - t0
    if len(p1_outs) != n:
        raise ValueError(f"Phase 1 returned {len(p1_outs)} outputs for {n} prompts")

    stitches: list[StitchResult] = []
    for prompt, out in zip(prompts, p1_outs):
        truncated = is_think_truncated(
            out.text,
            out.token_ids,
            out.finish_reason,
            think_close_token_id=think_close_token_id,
        )
        stitches.append(
            stitch_phase2_prompt(
                prompt,
                out.text,
                truncated=truncated,
                force_close_truncated=force_close_truncated,
            )
        )

    p2_idx = [i for i, s in enumerate(stitches) if not s.skipped]
    p2_outs: list[GenOut] = []
    phase2_wall_s = 0.0
    if p2_idx:
        t1 = time.perf_counter()
        p2_outs = list(phase2_generate([stitches[i].prompt for i in p2_idx]))  # type: ignore[arg-type]
        phase2_wall_s = time.perf_counter() - t1
        if len(p2_outs) != len(p2_idx):
            raise ValueError(f"Phase 2 returned {len(p2_outs)} outputs for {len(p2_idx)} prompts")
    p2_by_idx = dict(zip(p2_idx, p2_outs))

    p1_share = phase1_wall_s / n if n else 0.0
    p2_share = phase2_wall_s / len(p2_idx) if p2_idx else 0.0

    records: list[dict[str, Any]] = []
    for i, (prob, out1, stitch) in enumerate(zip(problems, p1_outs, stitches)):
        out2 = p2_by_idx.get(i)
        skipped = stitch.skipped or out2 is None
        code_text = "" if out2 is None else str(out2.text or "")
        n_cot = int(count_cot(out1))
        n_code = 0 if out2 is None else int(count_code(out2))
        n_total = n_cot + n_code
        combined = stitch.continuation + code_text
        answer = extract_answer(combined)
        if skipped:
            passed, error_type = False, "think_truncated_skipped"
        else:
            passed, error_type = grade(prob, answer)
        phase2_truncated = bool(
            out2 is not None
            and (
                out2.finish_reason == "length"
                or (int(max_code_tokens) > 0 and n_code >= int(max_code_tokens))
            )
        )
        truncated = bool(stitch.think_truncated or phase2_truncated)
        empty_cot = bool(
            n_cot == 0
            and not stitch.think_truncated
            and THINK_CLOSE in stitch.continuation
        )
        work = work_accounting(n_cot, n_code, cfg=cfg, loops_think=loops_think, loops_code=loops_code)
        total_wall_s = p1_share + (p2_share if not skipped else 0.0)
        records.append({
            "task_id": str(prob.get("task_id", i)),
            "passed": bool(passed),
            "error_type": error_type,
            "n_cot_tokens": n_cot,
            "n_code_tokens": n_code,
            "n_total_tokens": n_total,
            "empty_cot": empty_cot,
            "truncated": truncated,
            "think_truncated": bool(stitch.think_truncated),
            "skipped_phase2": bool(skipped),
            "loops_think": int(loops_think),
            "loops_code": int(loops_code),
            "effective_sublayers_per_token": work["effective_sublayers_per_token"],
            "phase1_wall_s": round(p1_share, 6),
            "phase2_wall_s": round(p2_share if not skipped else 0.0, 6),
            "total_wall_s": round(total_wall_s, 6),
            "latency_s": round(total_wall_s, 3),
            "backend": backend,
        })

    summary = _summarize(
        records,
        phase1_wall_s,
        phase2_wall_s,
        cfg=cfg,
        loops_think=loops_think,
        loops_code=loops_code,
    )
    summary["n_phase2"] = len(p2_idx)
    summary["stitch"] = {
        "n": n,
        "n_truncated_think": sum(1 for s in stitches if s.think_truncated),
        "n_forced_close": sum(1 for s in stitches if s.forced_close),
        "n_skipped": sum(1 for s in stitches if s.skipped),
        "n_duplicates_removed": sum(s.duplicates_removed for s in stitches),
        "n_close_appended": sum(1 for s in stitches if s.close_appended),
        "n_cot_closed": sum(1 for o in p1_outs if cot_closed(o)),
    }
    return records, summary


def _summarize(
    records: list[dict[str, Any]],
    phase1_wall_s: float,
    phase2_wall_s: float,
    *,
    cfg: SublayerConfig = DEFAULT_SUBLAYERS,
    loops_think: int = 1,
    loops_code: int = 2,
) -> dict[str, Any]:
    """Pareto block of ``eval_ood_ablations_vllm._summarize`` plus two-phase accounting."""
    n = len(records)
    total_tok = sum(float(r.get("n_total_tokens", 0)) for r in records)
    cot_sum = sum(int(r.get("n_cot_tokens", 0)) for r in records)
    code_sum = sum(int(r.get("n_code_tokens", 0)) for r in records)
    total_wall_s = phase1_wall_s + phase2_wall_s
    thinking = [r for r in records if int(r.get("n_cot_tokens", 0)) > 0]
    empty = [r for r in records if r.get("empty_cot")]
    work = work_accounting(cot_sum, code_sum, cfg=cfg, loops_think=loops_think, loops_code=loops_code)
    return {
        "n": n,
        "pass1": _mean([float(bool(r.get("passed"))) for r in records]),
        "cot_mean": _mean([float(r.get("n_cot_tokens", 0)) for r in records]),
        "code_mean": _mean([float(r.get("n_code_tokens", 0)) for r in records]),
        "total_mean": _mean([float(r.get("n_total_tokens", 0)) for r in records]),
        "trunc_rate": _mean([float(bool(r.get("truncated"))) for r in records]) if n else None,
        "think_trunc_rate": _mean([float(bool(r.get("think_truncated"))) for r in records]) if n else None,
        "empty_cot_rate": _mean([float(bool(r.get("empty_cot"))) for r in records]) if n else None,
        "phase1_wall_s": round(phase1_wall_s, 3),
        "phase2_wall_s": round(phase2_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "wall_s": round(total_wall_s, 3),
        "tok_per_s": (
            round(total_tok / total_wall_s, 3)
            if total_wall_s >= 1e-3 and total_tok > 0
            else None
        ),
        "effective_sublayers_per_token": work["effective_sublayers_per_token"],
        "sublayer_tokens": work["sublayer_tokens"],
        "est_flops": work["est_flops"],
        "est_tflops": work["est_tflops"],
        "thinking_pass1": _mean([float(bool(r.get("passed"))) for r in thinking]),
        "empty_cot_pass1": _mean([float(bool(r.get("passed"))) for r in empty]),
        "n_thinking": len(thinking),
        "n_empty_cot": len(empty),
    }


# --------------------------------------------------------------------------- #
# Dry run: deterministic synthetic two-phase pipeline (0 CU, no torch/vLLM)
# --------------------------------------------------------------------------- #
def _dry_run_problems() -> list[dict[str, Any]]:
    return [
        {"task_id": f"dry/{i}", "prompt": f"Implement dry problem {i}.", "test_code": None, "entry_point": None}
        for i in range(6)
    ]


def _dry_run_prompts(problems: list[dict[str, Any]]) -> list[str]:
    return [f"<|user|>\n{p['prompt']}\n<|assistant|>\n{THINK_OPEN}\n" for p in problems]


def _dry_run_phase1_outputs() -> list[GenOut]:
    return [
        GenOut("We add two numbers.\n", [201, 202, 203, 13], "stop"),
        GenOut("", [13], "stop"),                          # empty CoT
        GenOut("Try dp." + THINK_CLOSE + THINK_CLOSE + "\n", [204, 205, 13, 13], "stop"),  # duplicate 
        GenOut("Very long reasoning without a close", list(range(206, 226)), "length"),
        GenOut("Reasoning done.", [207, 208, 13], "stop"),  # stop token excluded from text
        GenOut("Use a loop.\n", [209, 210, 13], "stop"),
    ]


def _dry_run_code_outputs() -> list[GenOut]:
    ok = "```python\ndef solve(x):\n    return x\n```"
    bad = "```python\ndef solve(x) SyntaxError\n```"
    return [
        GenOut(ok, [301, 302, 303], "stop"),
        GenOut(ok, [301, 302, 303], "stop"),
        GenOut(bad, [304, 305], "stop"),
        GenOut(ok, [301, 302, 303], "stop"),
        GenOut(ok, [301, 302, 303], "stop"),
        GenOut(ok, [301, 302, 303], "stop"),
    ]


def _dry_grade(problem: dict[str, Any], answer: str) -> tuple[bool, str | None]:
    code = (answer or "").strip()
    if not code:
        return False, "empty_answer"
    if "SyntaxError" in code:
        return False, "SyntaxError"
    return "def " in code, None


def _dry_run_guard_probe(min_think_tokens: int, think_close_id: int = FALLBACK_THINK_CLOSE_ID) -> dict[str, Any]:
    """Exercise the Think-Guard on fake logits: masked before the minimum, free after."""
    proc = MinThinkLogitsProcessor(think_close_id, min_think_tokens)
    base = [0.0] * 32
    base[think_close_id] = 7.0
    before = list(base)
    proc([101, 102, 103], before)
    at_min = list(base)
    proc(list(range(min_think_tokens)), at_min)
    return {
        "min_think_tokens": int(min_think_tokens),
        "think_close_token_id": int(think_close_id),
        "masked_before_min": before[think_close_id] == float("-inf"),
        "allowed_at_min": at_min[think_close_id] == 7.0,
    }


def run_dry(
    *,
    output_dir: str | Path | None = None,
    tag: str = "dryrun",
    min_think_tokens: int = 16,
    force_close_truncated: bool = True,
    kv_cache_mode: str = KV_CACHE_MODE,
) -> dict[str, Any]:
    """Deterministic CPU two-phase pipeline; writes JSONL + summary JSON when output_dir is set."""
    problems = _dry_run_problems()
    prompts = _dry_run_prompts(problems)
    p1 = _dry_run_phase1_outputs()
    code = _dry_run_code_outputs()

    def phase1_generate(_prompts: list[str]) -> list[GenOut]:
        return [replace(o, token_ids=list(o.token_ids or [])) for o in p1]

    def phase2_generate(_prompts: list[str]) -> list[GenOut]:
        return [replace(code[i % len(code)], token_ids=list(code[i % len(code)].token_ids or []))
                for i in range(len(_prompts))]

    records, summary = _two_phase_core(
        problems,
        prompts,
        phase1_generate=phase1_generate,
        phase2_generate=phase2_generate,
        count_cot=lambda o: count_cot_token_ids(o.token_ids or []),
        count_code=lambda o: len(o.token_ids or []),
        extract_answer=answer_after_close,
        grade=_dry_grade,
        max_code_tokens=16000,
        force_close_truncated=force_close_truncated,
        backend="dry-run",
    )
    summary = {
        "script": "eval_move37_twophase_vllm",
        "mode": "dry-run",
        "tag": tag,
        "bench": "synthetic",
        "model_path": None,
        "merged_dir": None,
        "min_think_tokens": int(min_think_tokens),
        "think_close_token_id": FALLBACK_THINK_CLOSE_ID,
        "think_guard": _dry_run_guard_probe(min_think_tokens),
        "kv_cache_mode": str(kv_cache_mode),
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "seed": 42,
            "n_recurrent_loops_think": 1,
            "n_recurrent_loops_code": 2,
        },
        "compute_units": 0.0,
        "torch_used": False,
        **summary,
        "definitions": {
            "thinking": "n_cot_tokens > 0",
            "empty_cot": "n_cot_tokens == 0 and </think> in continuation and not think_truncated",
            "truncated": "think_truncated or Phase 2 hit its token budget",
            "think_truncated": "Phase 1 finish_reason == length and no </think> in text/token ids",
        },
    }
    if output_dir is not None:
        out_dir = Path(output_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"{tag}_synthetic.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary["per_problem_jsonl"] = str(jsonl_path)
        summary_path = out_dir / f"{tag}_synthetic_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["summary_json"] = str(summary_path)
    return summary


# --------------------------------------------------------------------------- #
# Real two-phase vLLM run (lazy heavy imports only inside this section)
# --------------------------------------------------------------------------- #
def resolve_think_close_token_id(tokenizer: Any) -> tuple[int, str]:
    """Resolve the ``</think>`` token id dynamically; fallback 13 per spec."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
            if isinstance(tid, list) and len(tid) == 1:
                tid = tid[0]
            if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
                return int(tid), "convert_tokens_to_ids"
        except Exception:  # noqa: BLE001, S110 - tokenizer-specific, fall through
            pass
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(THINK_CLOSE, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(THINK_CLOSE)
        if isinstance(ids, (list, tuple)) and len(ids) == 1:
            return int(ids[0]), "encode_single_token"
    vocab = getattr(tokenizer, "vocab", None) or getattr(tokenizer, "get_vocab", dict)()
    if isinstance(vocab, dict) and isinstance(vocab.get(THINK_CLOSE), int):
        return int(vocab[THINK_CLOSE]), "vocab"
    return FALLBACK_THINK_CLOSE_ID, "fallback_13"


def _load_tokenizer(merged_dir: str) -> Any:
    _ensure_repo_on_path()
    try:
        from lib.dory import load_dory_tokenizer

        return load_dory_tokenizer(merged_dir)
    except Exception:  # noqa: BLE001 - fall back to transformers
        from transformers import AutoTokenizer  # lazy; only on GPU box

        return AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)


def _official_sampling(model_name: str) -> dict[str, Any]:
    _ensure_repo_on_path()
    try:
        from lib.dory import official_sampling

        return dict(official_sampling(model_name))
    except Exception:  # noqa: BLE001 - official defaults when lib.dory is unavailable
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0}


def _strip_trailing_special(text: str) -> str:
    s = str(text or "").rstrip()
    for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>", "<|end|>"):
        while s.endswith(tok_str):
            s = s[: -len(tok_str)].rstrip()
    return s


def _build_engine(args: argparse.Namespace, n_loops: int) -> Any:
    """One vLLM engine per loop depth (lib/gen.py conventions, no global cache)."""
    from vllm import LLM  # lazy

    hf_overrides = {
        "n_recurrent_loops": int(n_loops),
        "recurrent_kv_cache_mode": str(args.kv_cache_mode),
    }
    max_model_len = int(args.max_model_len) if args.max_model_len > 0 else int(
        args.max_think_tokens + args.max_new_tokens + args.max_model_len_slack
    )
    kwargs: dict[str, Any] = {
        "model": args.merged_dir,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "seed": int(args.seed),
        "hf_overrides": hf_overrides,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
    }
    optional: dict[str, Any] = {"enable_prefix_caching": True, "enable_chunked_prefill": True}
    while True:
        try:
            return LLM(**kwargs, **optional)
        except TypeError:
            if not optional:
                raise
            optional.pop(next(reversed(optional)))


def _destroy_engine(llm: Any) -> None:
    """Shutdown the engine core, drop the handle, collect, empty the CUDA cache."""
    import gc

    try:
        engine = getattr(llm, "llm_engine", None)
        for handle in (getattr(engine, "engine_core", None), engine):
            shutdown = getattr(handle, "shutdown", None)
            if callable(shutdown):
                shutdown()
                break
    except Exception:  # noqa: BLE001, S110 - best-effort teardown
        pass
    del llm
    gc.collect()
    try:
        import torch  # only in --mode run

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 - no CUDA on CPU boxes
        pass


def _base_sampling_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    official = _official_sampling(args.merged_dir)
    sampled = args.temperature > 1e-5
    top_k = int(official.get("top_k", 0) or 0)
    return {
        "n": 1,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p) if sampled else 1.0,
        "top_k": top_k if sampled and top_k > 0 else -1,
        "presence_penalty": float(official.get("presence_penalty", 0.0) or 0.0) if sampled else 0.0,
        "seed": int(args.seed),
    }


def _guard_sampling_attempts(think_close_token_id: int) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Native, picklable Think-Guard mechanisms in preference order.

    ``logit_bias`` (vLLM V1) first, then ``bad_words``. A custom logits processor
    is deliberately absent: ``SamplingParams`` is pickled to the spawned
    engine-core process, where a class defined in ``__main__`` is not importable.
    ``scripts/eval_ood_ablations_vllm.py`` uses the same native mechanisms.
    """
    return (
        ("logit_bias", {"logit_bias": {int(think_close_token_id): -100.0}}),
        ("bad_words", {"bad_words": [THINK_CLOSE]}),
    )


def _make_sampling(
    args: argparse.Namespace,
    *,
    max_tokens: int,
    stop_token_ids: list[int] | None = None,
    ban_think_close_id: int | None = None,
    include_stop_str_in_output: bool = False,
) -> tuple[Any, str | None]:
    """Build ``SamplingParams``; returns ``(params, think_guard_mechanism_or_None)``."""
    from vllm import SamplingParams  # lazy

    kwargs = dict(_base_sampling_kwargs(args), max_tokens=int(max_tokens))
    if stop_token_ids:
        kwargs["stop_token_ids"] = [int(t) for t in stop_token_ids]
    if include_stop_str_in_output:
        kwargs["include_stop_str_in_output"] = True

    attempts = (
        _guard_sampling_attempts(ban_think_close_id)
        if ban_think_close_id is not None
        else (("sampling", {}),)
    )
    last_exc: TypeError | None = None
    for mechanism, extra in attempts:
        # ``include_stop_str_in_output`` is cosmetic (the close id is still in
        # token_ids): drop it rather than losing the Think-Guard.
        for drop_include in ((False, True) if include_stop_str_in_output else (False,)):
            candidate = dict(kwargs)
            if drop_include:
                candidate.pop("include_stop_str_in_output", None)
            for with_skip in (True, False):
                params = dict(candidate)
                if with_skip:
                    params["skip_special_tokens"] = False
                try:
                    return SamplingParams(**params, **extra), mechanism
                except TypeError as exc:
                    last_exc = exc
    raise SystemExit(
        f"[twophase][ERROR] vLLM rejected required SamplingParams keys "
        f"{sorted(kwargs)} ({type(last_exc).__name__}: {last_exc})"
    ) from last_exc


def _request_outputs_to_gen_outs(outputs: list[Any]) -> list[GenOut]:
    res: list[GenOut] = []
    for ro in outputs:
        o = ro.outputs[0]
        ids = getattr(o, "token_ids", None)
        res.append(
            GenOut(
                text=str(getattr(o, "text", "") or ""),
                token_ids=[int(t) for t in ids] if ids is not None else None,
                finish_reason=str(getattr(o, "finish_reason", "stop") or "stop"),
            )
        )
    return res


def _merge_phase1_stages(
    first: list[GenOut], second: list[GenOut], cont_idx: list[int]
) -> list[GenOut]:
    """Concatenate stage-B continuations onto their stage-A prefix outputs."""
    if len(second) != len(cont_idx):
        raise ValueError(f"stage B returned {len(second)} outputs for {len(cont_idx)} prompts")
    merged = list(first)
    for i, out2 in zip(cont_idx, second):
        out1 = merged[i]
        token_ids = None
        if out1.token_ids is not None and out2.token_ids is not None:
            token_ids = [int(t) for t in out1.token_ids] + [int(t) for t in out2.token_ids]
        merged[i] = GenOut(
            text=f"{out1.text}{out2.text}",
            token_ids=token_ids,
            finish_reason=out2.finish_reason,
        )
    return merged


def _phase2_stop_ids(tokenizer: Any) -> list[int]:
    """EOS plus chat end-of-turn ids, never the tokenizer's unknown-token id.

    ``convert_tokens_to_ids`` returns ``unk_token_id`` for a special token the
    vocabulary does not contain; using it as a stop id would end every Phase-2
    generation immediately.
    """
    ids: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(int(eos))
    elif isinstance(eos, (list, tuple)):
        ids.update(int(x) for x in eos)
    unk = getattr(tokenizer, "unk_token_id", None)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = conv(tok)
            except Exception:  # noqa: BLE001, S112 - unknown special token
                continue
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                ids.add(int(tid))
    return sorted(ids)


class _TwoPhaseVllmRunner:
    """Owns at most one engine at a time: Phase 1 (L=1) then Phase 2 (L=2)."""

    def __init__(
        self,
        args: argparse.Namespace,
        sp_think: Any,
        sp_code: Any,
        sp_guard: Any | None = None,
    ) -> None:
        self.args = args
        self.sp_think = sp_think
        self.sp_code = sp_code
        self.sp_guard = sp_guard
        self.phase1_engine: Any = None
        self.phase2_engine: Any = None

    def _shutdown_phase1(self) -> None:
        if self.phase1_engine is not None:
            _destroy_engine(self.phase1_engine)
            self.phase1_engine = None

    def _shutdown_phase2(self) -> None:
        if self.phase2_engine is not None:
            _destroy_engine(self.phase2_engine)
            self.phase2_engine = None

    def phase1(self, prompts: list[str]) -> list[GenOut]:
        self.phase1_engine = _build_engine(self.args, 1)
        if self.sp_guard is None:
            return _request_outputs_to_gen_outs(self.phase1_engine.generate(prompts, self.sp_think))
        # Stage A: Think-Guard bans </think> for --min-think-tokens.
        first = _request_outputs_to_gen_outs(self.phase1_engine.generate(prompts, self.sp_guard))
        cont_idx = [i for i, out in enumerate(first) if out.finish_reason == "length"]
        if not cont_idx:
            return first
        # Stage B: continue the exact same sequences with the remaining budget, unbanned.
        cont_prompts = [f"{prompts[i]}{first[i].text}" for i in cont_idx]
        second = _request_outputs_to_gen_outs(
            self.phase1_engine.generate(cont_prompts, self.sp_think)
        )
        return _merge_phase1_stages(first, second, cont_idx)

    def phase2(self, prompts: list[str]) -> list[GenOut]:
        # The Phase-1 engine must be gone before the L=2 engine is built.
        self._shutdown_phase1()
        self.phase2_engine = _build_engine(self.args, 2)
        return _request_outputs_to_gen_outs(self.phase2_engine.generate(prompts, self.sp_code))

    def close(self) -> None:
        self._shutdown_phase1()
        self._shutdown_phase2()


def _grade(problem: dict[str, Any], candidate: str) -> tuple[bool, str | None]:
    """Official EvalPlus grading: problem ``grader`` if present, else check_solution."""
    if problem.get("grader") is not None:
        sb, _extra = problem["grader"](candidate, lambda _tid: None)
        return bool(sb.passed), sb.error_type
    _ensure_repo_on_path()
    from lib.sandbox import check_solution

    sb = check_solution(
        candidate, test_code=problem.get("test_code"), entry_point=problem.get("entry_point")
    )
    return bool(sb.passed), sb.error_type


def run_vllm(args: argparse.Namespace) -> None:
    _ensure_repo_on_path()
    try:
        from lib.evals import _load_evalplus_problems
        from lib.gen import count_cot_tokens, format_chat_prompt, split_cot_and_answer
    except Exception as exc:
        raise SystemExit(f"[twophase] import lib.evals/lib.gen failed ({type(exc).__name__}: {exc})") from exc

    tok = _load_tokenizer(args.merged_dir)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("[twophase] tokenizer without chat_template: prompts would miss the Dory chat format")
    close_id, close_source = resolve_think_close_token_id(tok)
    min_think = int(args.min_think_tokens)
    sp_guard = None
    guard_mechanism: str | None = None
    if min_think > 0:
        sp_guard, guard_mechanism = _make_sampling(
            args,
            max_tokens=min_think,
            ban_think_close_id=int(close_id),
        )
    sp_think, _ = _make_sampling(
        args,
        max_tokens=max(1, int(args.max_think_tokens) - min_think),
        stop_token_ids=[int(close_id)],
        include_stop_str_in_output=True,
    )
    stop_code = _phase2_stop_ids(tok)
    sp_code, _ = _make_sampling(
        args,
        max_tokens=int(args.max_new_tokens),
        stop_token_ids=stop_code or None,
    )
    print(
        f"[twophase] model={args.merged_dir} think_close_id={close_id} ({close_source}) "
        f"min_think={min_think} guard={guard_mechanism} think_budget={args.max_think_tokens} "
        f"code_budget={args.max_new_tokens} on_trunc={args.on_think_truncation} "
        f"phase2_stop_ids={stop_code} kv={args.kv_cache_mode}"
    )

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    for bench in args.benchmarks:
        label = _BENCH_LABEL[bench]
        problems = _load_evalplus_problems(label)
        if args.limit_problems:
            problems = problems[: int(args.limit_problems)]
        if not problems:
            raise SystemExit(f"[twophase] no problems loaded for {bench} ({label})")
        prompts = [
            format_chat_prompt(tok, str(p["prompt"]), system_prompt=None, enable_thinking=True)
            for p in problems
        ]
        print(f"[twophase] {bench} ({label}): {len(problems)} problems, Phase 1 (L=1) ...")
        runner = _TwoPhaseVllmRunner(args, sp_think, sp_code, sp_guard)
        try:
            records, summary = _two_phase_core(
                problems,
                prompts,
                phase1_generate=runner.phase1,
                phase2_generate=runner.phase2,
                count_cot=lambda o: int(
                    count_cot_tokens(
                        o.text,
                        tokenizer=tok,
                        token_ids=o.token_ids,
                        is_full_generation=True,
                        prompt_ended_with_think=True,
                        think_close_token_id=int(close_id),
                    )
                ),
                count_code=lambda o: (
                    len(o.token_ids)
                    if o.token_ids is not None
                    else len(tok.encode(o.text or "", add_special_tokens=False))
                ),
                extract_answer=lambda text: _strip_trailing_special(
                    split_cot_and_answer(text, prompt_ended_with_think=True)[1]
                ),
                grade=_grade,
                max_code_tokens=int(args.max_new_tokens),
                force_close_truncated=args.on_think_truncation == "force_close",
                think_close_token_id=int(close_id),
                backend="vllm",
            )
        finally:
            runner.close()

        jsonl_path = out_dir / f"{args.tag}_{bench}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        official = _official_sampling(args.merged_dir)
        payload: dict[str, Any] = {
            "script": "eval_move37_twophase_vllm",
            "mode": "run",
            "tag": args.tag,
            "bench": bench,
            "model_path": args.merged_dir,
            "merged_dir": args.merged_dir,
            **{k: v for k, v in summary.items() if k not in ("stitch",)},
            "stitch": summary.get("stitch"),
            "min_think_tokens": int(args.min_think_tokens),
            "think_close_token_id": int(close_id),
            "think_close_token_source": close_source,
            "think_guard_mechanism": f"two-stage-{guard_mechanism}" if guard_mechanism else None,
            "kv_cache_mode": args.kv_cache_mode,
            "sampling": {
                "temperature": float(args.temperature),
                "top_p": float(args.top_p),
                "top_k": int(official.get("top_k", 0) or 0),
                "presence_penalty": float(official.get("presence_penalty", 0.0) or 0.0),
                "seed": int(args.seed),
                "n_recurrent_loops_think": 1,
                "n_recurrent_loops_code": 2,
                "max_think_tokens": int(args.max_think_tokens),
                "max_new_tokens": int(args.max_new_tokens),
            },
            "per_problem_jsonl": str(jsonl_path),
            "definitions": {
                "thinking": "n_cot_tokens > 0",
                "empty_cot": "n_cot_tokens == 0 and </think> in continuation and not think_truncated",
                "truncated": "think_truncated or Phase 2 hit its token budget",
                "think_truncated": "Phase 1 finish_reason == length and no </think> in text/token ids",
            },
        }
        summary_path = out_dir / f"{args.tag}_{bench}_summary.json"
        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[twophase] DONE {bench}: pass1={payload['pass1']} cot_mean={payload['cot_mean']} "
            f"code_mean={payload['code_mean']} total_mean={payload['total_mean']} "
            f"eff_sublayers={payload['effective_sublayers_per_token']} "
            f"trunc={payload['trunc_rate']} think_trunc={payload['think_trunc_rate']} "
            f"empty_cot={payload['empty_cot_rate']} p1={payload['phase1_wall_s']}s "
            f"p2={payload['phase2_wall_s']}s total={payload['total_wall_s']}s "
            f"tok/s={payload['tok_per_s']} -> {summary_path} (+ {jsonl_path})"
        )


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        _validate(args)
        if args.mode == "dry-run":
            summary = run_dry(
                output_dir=args.output_dir,
                tag=args.tag,
                min_think_tokens=int(args.min_think_tokens),
                force_close_truncated=args.on_think_truncation == "force_close",
                kv_cache_mode=args.kv_cache_mode,
            )
            print(
                f"[twophase] DRY-RUN pass1={summary['pass1']} cot_mean={summary['cot_mean']} "
                f"code_mean={summary['code_mean']} eff_sublayers={summary['effective_sublayers_per_token']} "
                f"trunc={summary['trunc_rate']} empty_cot={summary['empty_cot_rate']} "
                f"guard={summary['think_guard']} compute_units={summary['compute_units']} "
                f"torch_used={summary['torch_used']} -> {summary.get('summary_json')}"
            )
            return 0
        run_vllm(args)
        return 0
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception:  # noqa: BLE001 - CLI boundary: full traceback, exit code 1
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
