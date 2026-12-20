#!/usr/bin/env python3
"""Fast vLLM OOD ablations on HE+ (164) / MBPP+ (378) for a merged Dory model.

Reuses the official paths in `lib/evals.py` (`_load_evalplus_problems` ->
`_build_coding_prompt`, EvalPlus `grader` or `test_code` fallback) and the
vLLM conventions in `lib/gen.py` (`build_dory_hf_overrides`,
`format_chat_prompt`, `count_cot_tokens`, `SamplingParams` with
`skip_special_tokens=False` and official `top_k`/`presence_penalty`).

Ablations (combinable):
  --min-think-tokens N > 0  Install a logits processor masking `</think>`
                            to -inf while fewer than N tokens have been
                            generated. Supports both vLLM call conventions
                            via *args inspection:
                            (token_ids, logits) [vLLM 0.8] and
                            (prompt_tokens, generated_tokens, logits)
                            [newer vLLM]. If vLLM rejects the processor the
                            run aborts loudly instead of recording results
                            for an ablation that was never applied.
  --system-prompt-mode f3_telegraphic
                            Prepend a compact F3 telegraphic system prompt
                            (SPEC:/INV:/ALGO:/EDGE:, arrows, no filler prose);
                            `none` keeps the exact official prompt (no system).

Heavy imports (torch / vllm / lib.*) are lazy: `--help` and `py_compile`
work on a CPU machine without torch. Note the logits processor is a class
defined in this module; vLLM engine-core modes that pickle SamplingParams
may require it importable (same constraint as any custom logits processor).

Usage (from repo root, Colab L4):
    python scripts/eval_ood_ablations_vllm.py --merged-dir results/merged_dory_lora \
        --benchmarks he_plus,mbpp_plus --tag base --output-dir results/ood_ablations
    python scripts/eval_ood_ablations_vllm.py --merged-dir results/merged_dory_lora \
        --min-think-tokens 64 --system-prompt-mode f3_telegraphic --tag mt64_f3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
THINK_CLOSE = "</think>"
FALLBACK_THINK_CLOSE_ID = 13
KV_CACHE_MODE = "per_loop"  # lib/gen.py / merge script convention

F3_TELEGRAPHIC_SYSTEM_PROMPT = (
    "Reason only inside <think>...</think>. Ultra-concise telegraphic symbolic form only: "
    "SPEC: / INV: / ALGO: / EDGE:. No English filler, no hesitation prose. "
    "Use -> => and math/code shorthand. Then output clean Python code only after </think>."
)


class MinThinkLogitsProcessor:
    """Mask `</think>` to -inf until `min_think_tokens` tokens are generated.

    Duck-typed (no torch import): accepts both vLLM conventions —
    `(token_ids, logits)` and `(prompt_tokens, generated_tokens, logits)` —
    plus keyword `logits=`. For the 3-arg form the generated-token count is
    the second arg; for the 2-arg form it is `len(token_ids)` as passed.
    Mutates `logits` in place (tolerating a leading batch dim) and returns it.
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
            raise TypeError(f"MinThinkLogitsProcessor: no logits in args={len(args)} kwargs={sorted(kwargs)}")
        try:
            n_past = len(past_token_ids)
        except TypeError:
            n_past = 0
        if n_past < self.min_think_tokens:
            try:
                logits[..., self.think_close_token_id] = float("-inf")
            except Exception:
                logits[self.think_close_token_id] = float("-inf")
        return logits


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast vLLM OOD ablations (HE+/MBPP+): min-think logits masking + optional F3 telegraphic system prompt.",
    )
    p.add_argument("--merged-dir", required=True,
                   help="path to merged BF16 Dory model dir for vLLM")
    p.add_argument("--benchmarks", default="he_plus,mbpp_plus",
                   help="comma-separated subset of he_plus,mbpp_plus (default: he_plus,mbpp_plus)")
    p.add_argument("--min-think-tokens", type=int, default=0,
                   help="if > 0, mask </think> to -inf until this many tokens are generated")
    p.add_argument("--system-prompt-mode", choices=("none", "f3_telegraphic"), default="none",
                   help="none: exact official lib.evals prompt | f3_telegraphic: compact F3 system instruction")
    p.add_argument("--max-new-tokens", type=int, default=16000, help="generation budget (default: 16000)")
    p.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (default: 1.0)")
    p.add_argument("--top-p", type=float, default=0.95, help="nucleus top-p (default: 0.95)")
    p.add_argument("--seed", type=int, default=42, help="sampling/engine seed (default: 42)")
    p.add_argument("--n-loops", type=int, default=2, help="Dory n_recurrent_loops (default: 2)")
    p.add_argument("--tag", default=None,
                   help="label for output filenames (default: auto from min-think/system mode)")
    p.add_argument("--output-dir", default="results/ood_ablations", help="output directory")
    return p.parse_args(argv)


def _parse_benchmarks(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.split(","):
        key = tok.strip().lower().replace("-", "_")
        if not key:
            continue
        canon = _BENCH_ALIASES.get(key)
        if canon is None:
            raise SystemExit(f"[abl] unknown benchmark {tok!r}; choose a subset of {','.join(BENCHMARKS)}")
        if canon not in out:
            out.append(canon)
    if not out:
        raise SystemExit("[abl] --benchmarks selects no benchmark")
    return out


def _safe_tag(raw: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._") or "ablation"
    return tag


def _validate(args: argparse.Namespace) -> None:
    if args.min_think_tokens < 0 or args.n_loops < 1 or args.max_new_tokens < 1:
        raise SystemExit("[abl] --min-think-tokens must be >= 0 and --n-loops/--max-new-tokens >= 1")
    if args.temperature < 0 or not (0.0 < args.top_p <= 1.0):
        raise SystemExit("[abl] --temperature must be >= 0 and --top-p in (0, 1]")
    merged = Path(args.merged_dir).expanduser()
    if not merged.is_dir():
        raise SystemExit(f"[abl] --merged-dir is not an existing directory: {merged}")
    args.merged_dir = str(merged)
    args.benchmarks = _parse_benchmarks(args.benchmarks)
    args.tag = _safe_tag(args.tag) if args.tag else f"mt{args.min_think_tokens}_{args.system_prompt_mode}"


# --------------------------------------------------------------------------- #
# Helpers (lazy lib imports)
# --------------------------------------------------------------------------- #
def resolve_think_close_token_id(tokenizer: Any) -> tuple[int, str]:
    """Resolve the `</think>` token id dynamically; fallback 13 per spec."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
            if isinstance(tid, list) and len(tid) == 1:
                tid = tid[0]
            if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
                return int(tid), "convert_tokens_to_ids"
        except Exception:
            pass
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(THINK_CLOSE, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(THINK_CLOSE)
        if isinstance(ids, (list, tuple)) and len(ids) == 1:
            return int(ids[0]), "encode_single_token"
    vocab = getattr(tokenizer, "vocab", None) or getattr(tokenizer, "get_vocab", lambda: {})()
    if isinstance(vocab, dict) and isinstance(vocab.get(THINK_CLOSE), int):
        return int(vocab[THINK_CLOSE]), "vocab"
    return FALLBACK_THINK_CLOSE_ID, "fallback_13"


def _load_tokenizer(merged_dir: str) -> Any:
    _ensure_repo_on_path()
    try:
        from lib.dory import load_dory_tokenizer

        return load_dory_tokenizer(merged_dir)
    except Exception:
        from transformers import AutoTokenizer  # lazy; only on Colab/GPU box

        return AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)


def _official_sampling(model_name: str) -> dict[str, Any]:
    _ensure_repo_on_path()
    try:
        from lib.dory import official_sampling

        return dict(official_sampling(model_name))
    except Exception:
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0}


def _build_engine(args: argparse.Namespace) -> Any:
    """vLLM engine via lib.gen's cached factory if available, else direct LLM (gen.py conventions)."""
    _ensure_repo_on_path()
    try:
        from lib.gen import _get_or_create_vllm_engine, build_dory_hf_overrides
    except ImportError:
        from vllm import LLM  # lazy

        return LLM(model=args.merged_dir, trust_remote_code=True, dtype="bfloat16",
                   seed=int(args.seed), gpu_memory_utilization=0.90,
                   hf_overrides={"n_recurrent_loops": int(args.n_loops),
                                 "recurrent_kv_cache_mode": KV_CACHE_MODE},
                   max_model_len=int(args.max_new_tokens) + 4096)
    return _get_or_create_vllm_engine(
        args.merged_dir,
        n_loops=int(args.n_loops),
        recurrent_kv_cache_mode=KV_CACHE_MODE,
        hf_overrides=build_dory_hf_overrides(n_loops=int(args.n_loops), recurrent_kv_cache_mode=KV_CACHE_MODE),  # type: ignore[arg-type]
        limit_mm_per_prompt=None,
        seed=int(args.seed),
        max_model_len=int(args.max_new_tokens) + 4096,
    )


def _strip_trailing_special(text: str) -> str:
    s = text.rstrip()
    for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>", "<|end|>"):
        while s.endswith(tok_str):
            s = s[: -len(tok_str)].rstrip()
    return s


def _build_sampling_params(
    args: argparse.Namespace,
    *,
    max_tokens: int | None = None,
    ban_think_close_id: int | None = None,
) -> tuple[Any, str | None]:
    from vllm import SamplingParams  # lazy

    official = _official_sampling(args.merged_dir)
    sampled = args.temperature > 1e-5
    top_k = int(official.get("top_k", 0) or 0)
    kwargs: dict[str, Any] = dict(
        n=1,
        temperature=float(args.temperature),
        top_p=float(args.top_p) if sampled else 1.0,
        top_k=top_k if sampled and top_k > 0 else -1,
        presence_penalty=float(official.get("presence_penalty", 0.0) or 0.0) if sampled else 0.0,
        max_tokens=int(max_tokens if max_tokens is not None else args.max_new_tokens),
        seed=int(args.seed),
    )
    mechanism: str | None = None
    if ban_think_close_id is not None:
        # Try native vLLM V1 logit_bias first, then bad_words fallback.
        for mech, extra in (
            ("logit_bias", {"logit_bias": {int(ban_think_close_id): -100.0}}),
            ("bad_words", {"bad_words": [THINK_CLOSE]}),
        ):
            try:
                return SamplingParams(**kwargs, **extra, skip_special_tokens=False), mech
            except TypeError:
                try:
                    return SamplingParams(**kwargs, **extra), mech
                except TypeError:
                    continue
        raise SystemExit(
            f"[abl][ERROR] vLLM rejected both logit_bias and bad_words for min_think_tokens={args.min_think_tokens}"
        )
    try:
        return SamplingParams(**kwargs, skip_special_tokens=False), mechanism
    except TypeError:
        return SamplingParams(**kwargs), mechanism


# --------------------------------------------------------------------------- #
# Eval
# --------------------------------------------------------------------------- #
def _summarize(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    """Pareto block identical to merge_lora_and_eval_ood._summarize_records, plus thinking splits."""
    n = len(records)
    total_tok = sum(float(r.get("n_total_tokens", 0)) for r in records)
    thinking = [r for r in records if int(r.get("n_cot_tokens", 0)) > 0]
    empty = [r for r in records if r.get("empty_cot")]
    return {
        "n": n,
        "pass1": _mean([float(bool(r.get("passed"))) for r in records]),
        "cot_mean": _mean([float(r.get("n_cot_tokens", 0)) for r in records]),
        "total_mean": _mean([float(r.get("n_total_tokens", 0)) for r in records]),
        "trunc_rate": _mean([float(bool(r.get("truncated"))) for r in records]) if n else None,
        "empty_cot_rate": _mean([float(bool(r.get("empty_cot"))) for r in records]) if n else None,
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(total_tok / wall_s, 3) if wall_s > 0 and total_tok > 0 else None,
        "thinking_pass1": _mean([float(bool(r.get("passed"))) for r in thinking]),
        "empty_cot_pass1": _mean([float(bool(r.get("passed"))) for r in empty]),
        "n_thinking": len(thinking),
        "n_empty_cot": len(empty),
    }


def _grade(problem: dict[str, Any], candidate: str) -> tuple[bool, str | None]:
    """Official EvalPlus grading: problem `grader` if present, else check_solution (lib/evals.py)."""
    if problem.get("grader") is not None:
        sb, _extra = problem["grader"](candidate, lambda _tid: None)
        return bool(sb.passed), sb.error_type
    _ensure_repo_on_path()
    from lib.sandbox import check_solution

    sb = check_solution(candidate, test_code=problem.get("test_code"), entry_point=problem.get("entry_point"))
    return bool(sb.passed), sb.error_type


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _validate(args)
    _ensure_repo_on_path()
    try:
        from lib.evals import _load_evalplus_problems
        from lib.gen import THINK_CLOSE as GEN_THINK_CLOSE
        from lib.gen import count_cot_tokens, format_chat_prompt, split_cot_and_answer
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[abl] import lib.evals/lib.gen failed ({type(exc).__name__}: {exc})") from exc

    tok = _load_tokenizer(args.merged_dir)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("[abl] tokenizer without chat_template: prompts would miss the Dory chat format")

    close_id, close_source = resolve_think_close_token_id(tok)
    use_two_stage = int(args.min_think_tokens) > 0
    sp_stage1 = None
    sp_stage2 = None
    guard_mechanism: str | None = None
    if use_two_stage:
        mt = int(args.min_think_tokens)
        sp_stage1, guard_mechanism = _build_sampling_params(args, max_tokens=mt, ban_think_close_id=close_id)
        rem = max(1, int(args.max_new_tokens) - mt)
        sp_stage2, _ = _build_sampling_params(args, max_tokens=rem, ban_think_close_id=None)
        print(f"[abl] 2-stage think-guard enabled: mechanism={guard_mechanism} think_close_id={close_id} "
              f"({close_source}) min_think_tokens={mt} stage2_max_tokens={rem}")
    else:
        sp_stage2, _ = _build_sampling_params(args, max_tokens=int(args.max_new_tokens), ban_think_close_id=None)
    system_prompt = F3_TELEGRAPHIC_SYSTEM_PROMPT if args.system_prompt_mode == "f3_telegraphic" else None
    print(f"[abl] loading vLLM engine model={args.merged_dir} n_loops={args.n_loops} "
          f"system_prompt_mode={args.system_prompt_mode} tag={args.tag} ...")
    llm = _build_engine(args)
    tok_for_cot = tok
    if tok_for_cot is None and hasattr(llm, "get_tokenizer"):
        try:
            tok_for_cot = llm.get_tokenizer()
        except Exception:
            tok_for_cot = tok

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    official = _official_sampling(args.merged_dir)

    for bench in args.benchmarks:
        label = _BENCH_LABEL[bench]
        problems = _load_evalplus_problems(label)
        if not problems:
            raise SystemExit(f"[abl] no problems loaded for {bench} ({label})")
        prompts = [
            format_chat_prompt(tok, str(p["prompt"]), system_prompt=system_prompt, enable_thinking=True)
            for p in problems
        ]
        print(f"[abl] {bench} ({label}): {len(problems)} problems, generating ...")
        t0 = time.perf_counter()
        if not use_two_stage:
            request_outputs = llm.generate(prompts, sp_stage2)
            gen_texts = [ro.outputs[0].text for ro in request_outputs]
            gen_token_ids = [
                [int(t) for t in ro.outputs[0].token_ids] if getattr(ro.outputs[0], "token_ids", None) is not None else None
                for ro in request_outputs
            ]
        else:
            out1 = llm.generate(prompts, sp_stage1)
            gen_texts = [ro.outputs[0].text for ro in out1]
            gen_token_ids = [
                [int(t) for t in ro.outputs[0].token_ids] if getattr(ro.outputs[0], "token_ids", None) is not None else None
                for ro in out1
            ]
            cont_idx: list[int] = []
            cont_prompts: list[str] = []
            for idx, (prompt, ro) in enumerate(zip(prompts, out1)):
                s1 = ro.outputs[0]
                if getattr(s1, "finish_reason", "length") == "length":
                    cont_idx.append(idx)
                    cont_prompts.append(prompt + s1.text)
            if cont_prompts:
                out2 = llm.generate(cont_prompts, sp_stage2)
                for idx, ro2 in zip(cont_idx, out2):
                    s2 = ro2.outputs[0]
                    gen_texts[idx] = gen_texts[idx] + s2.text
                    ids2 = [int(t) for t in s2.token_ids] if getattr(s2, "token_ids", None) is not None else None
                    if gen_token_ids[idx] is not None and ids2 is not None:
                        gen_token_ids[idx] = gen_token_ids[idx] + ids2
                    else:
                        gen_token_ids[idx] = None
        wall_s = time.perf_counter() - t0
        per_sample_latency = wall_s / max(1, len(prompts))

        records: list[dict[str, Any]] = []
        for prob, prompt, gen_text, token_ids in zip(problems, prompts, gen_texts, gen_token_ids):
            n_total = len(token_ids) if token_ids is not None else len(tok_for_cot.encode(gen_text, add_special_tokens=False))
            ended_with_think = prompt.rstrip().endswith("<think>")
            # split + grade only on the post-</think> answer (lib/evals.py:_run_problems_loop).
            _, answer_text = split_cot_and_answer(gen_text, prompt_ended_with_think=ended_with_think)
            answer_clean = _strip_trailing_special(answer_text)
            n_cot = count_cot_tokens(gen_text, tokenizer=tok_for_cot, token_ids=token_ids,
                                     is_full_generation=True, prompt_ended_with_think=ended_with_think)
            truncated = bool(n_total >= args.max_new_tokens and GEN_THINK_CLOSE not in gen_text)
            passed, error_type = _grade(prob, answer_clean)
            records.append({
                "task_id": str(prob["task_id"]),
                "passed": passed,
                "error_type": error_type,
                "n_cot_tokens": int(n_cot),
                "n_total_tokens": int(n_total),
                "empty_cot": bool(int(n_cot) == 0 and GEN_THINK_CLOSE in gen_text and not truncated),
                "truncated": truncated,
                "latency_s": round(float(per_sample_latency), 3),
                "backend": "vllm",
            })

        jsonl_path = out_dir / f"{args.tag}_{bench}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        pareto = _summarize(records, wall_s)
        summary: dict[str, Any] = {
            "script": "eval_ood_ablations_vllm",
            "tag": args.tag,
            "bench": bench,
            "model_path": args.merged_dir,
            "merged_dir": args.merged_dir,
            **pareto,
            "min_think_tokens": int(args.min_think_tokens),
            "system_prompt_mode": args.system_prompt_mode,
            "system_prompt": system_prompt,
            "think_close_token_id": int(close_id),
            "think_close_token_source": close_source,
            "think_guard_mechanism": f"2-stage-{guard_mechanism}" if use_two_stage else None,
            "sampling": {
                "temperature": float(args.temperature), "top_p": float(args.top_p),
                "top_k": int(official.get("top_k", 0) or 0), "presence_penalty": float(official.get("presence_penalty", 0.0) or 0.0),
                "seed": int(args.seed), "n_recurrent_loops": int(args.n_loops),
                "max_new_tokens": int(args.max_new_tokens),
            },
            "per_problem_jsonl": str(jsonl_path),
            "definitions": {
                "thinking": "n_cot_tokens > 0",
                "empty_cot": "n_cot_tokens == 0 and </think> in text and not truncated",
                "truncated": "n_total_tokens >= max_new_tokens and </think> not in text",
            },
        }
        summary_path = out_dir / f"{args.tag}_{bench}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[abl] DONE {bench}: pass1={pareto['pass1']} cot_mean={pareto['cot_mean']} "
              f"total_mean={pareto['total_mean']} trunc={pareto['trunc_rate']} "
              f"empty_cot={pareto['empty_cot_rate']} thinking_pass1={pareto['thinking_pass1']} "
              f"empty_cot_pass1={pareto['empty_cot_pass1']} n_thinking={pareto['n_thinking']} "
              f"n_empty_cot={pareto['n_empty_cot']} wall={pareto['wall_s']}s tok/s={pareto['tok_per_s']} "
              f"-> {summary_path} (+ {jsonl_path})")


if __name__ == "__main__":
    main()
