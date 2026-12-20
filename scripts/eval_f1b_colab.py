#!/usr/bin/env python3
"""Fast Colab gate: Dory 1.0 4B Base L2 vs F1b SFT LoRA (merged) on `custom_quick`.

Official-config parity (verified in `lib/`):
  * Sampling: `lib.dory.official_sampling` -> temperature=1.0, top_p=0.95,
    top_k=0, presence_penalty=0.0 (`lib/dory.py:65-77`). top_k/presence are
    no-ops for Dory, so the HF backend in `lib/gen.py` (temperature/top_p
    only, `lib/gen.py:456-460`) is exactly equivalent here.
  * Suite: `lib.custom_bench.build_custom_suite("quick")` (126 problems,
    `lib/custom_bench.py:1089-1093`), same prompt text (`:1060-1064`), NO
    system prompt (custom problems carry only `prompt`; cf. LCB which adds
    `LCB_SYSTEM_MESSAGE`).
  * Chat: `lib.gen.format_chat_prompt(..., enable_thinking=True)`
    (`lib/gen.py:248-283`), as in `lib/evals.py:411-419`.
  * Grading: `lib.sandbox.check_solution(answer_text, test_code=...,
    entry_point=..., **sandbox_kwargs)` (`lib/evals.py:441-448`), candidate =
    post-`</think>` text only; per-problem timeout/memory from the suite.
  * Truncation: `n_total_tokens >= max_new_tokens and "</think>" not in text`
    (`lib/evals.py:449-450`).

Divergence from F0 (intentional, for speed): F0 used vLLM with
`CUSTOM_MAX_NEW_TOKENS=81920` (`lib/custom_bench.py:47`). This script defaults
to `--max-new-tokens 8192` (fast gate); pass `--max-new-tokens 81920` for a
budget-identical (but slower) run. Pass@1 at 8192 is NOT comparable to F0 numbers.

Usage (Colab, from repo root):
    # Base L2, fast 30-problem gate:
    python scripts/eval_f1b_colab.py --output-json results/f1b_base_gate.json
    # F1b LoRA (merged before inference -> zero LoRA overhead):
    python scripts/eval_f1b_colab.py --lora-path /content/.../f1b/lora_r16 \
        --output-json results/f1b_lora_gate.json
    # Full 126 at official budget:
    python scripts/eval_f1b_colab.py --lora-path <adapter> --n-problems 0 \
        --max-new-tokens 81920 --output-json results/f1b_lora_full.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
KV_CACHE_MODE = "per_loop"
MAX_PREVIEW_CHARS = 1000


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    for cand in (Path("/content/coder-comprimido"), _repo_root()):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs: list[float]) -> float | None:
    return round(float(statistics.median(xs)), 1) if xs else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="F1b vs Dory Base L2 gate on custom_quick (Colab, HF batched BF16).")
    p.add_argument("--model", default=DORY_REPO, help="base model repo/path (default: Dory 1.0 4B BF16)")
    p.add_argument("--lora-path", default=None, help="F1b LoRA adapter dir; merged via merge_and_unload() before inference")
    p.add_argument("--suite", default="quick", choices=("quick", "full"), help="custom_quick=126 (default) / custom_full=504")
    p.add_argument("--n-problems", type=int, default=30, help="prefix of suite in official order; 0 = all")
    p.add_argument("--max-new-tokens", type=int, default=8192, help="generation budget (F0 official = 81920; 8192 = fast gate)")
    p.add_argument("--batch-size", type=int, default=8, help="HF batched generation batch (A100/L4; lower if OOM)")
    p.add_argument("--n-loops", type=int, default=2, help="Dory n_recurrent_loops (2 = L2)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed (official F0 default)")
    p.add_argument("--output-json", default=None, help="aggregate summary JSON (default: results/eval_f1b_<suite>_<tag>.json); per-problem JSONL = same stem")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_problems < 0 or args.max_new_tokens < 1 or args.batch_size < 1 or args.n_loops < 1:
        raise SystemExit("[eval] --n-problems>=0, --max-new-tokens/--batch-size/--n-loops>=1 required")

    _ensure_repo_on_path()
    # --- Preflight (imports + suite) BEFORE downloading the ~8 GB model ---
    try:
        import torch
        from lib.custom_bench import CUSTOM_MAX_NEW_TOKENS, CUSTOM_PROTOCOL_ID, build_custom_suite
        from lib.dory import load_dory, official_sampling, set_dory_loops
        from lib.gen import THINK_CLOSE, format_chat_prompt, generate
        from lib.sandbox import check_solution
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[eval] import falhou ({type(exc).__name__}: {exc}); rode da raiz do repo (Colab: /content/coder-comprimido)") from exc

    if args.lora_path and not Path(args.lora_path).expanduser().is_dir():
        raise SystemExit(f"[eval] --lora-path não é diretório: {args.lora_path}")

    t_suite = time.perf_counter()
    problems = build_custom_suite(args.suite)
    if args.n_problems:
        problems = problems[: args.n_problems]
    if not problems:
        raise SystemExit("[eval] suite vazia (check --suite/--n-problems)")
    print(f"[eval] suite custom_{args.suite} ({CUSTOM_PROTOCOL_ID}): {len(problems)} problema(s) | build {time.perf_counter()-t_suite:.1f}s")

    sampling = official_sampling(args.model)
    temperature, top_p = float(sampling["temperature"]), float(sampling["top_p"])
    print(f"[eval] amostragem oficial: temp={temperature} top_p={top_p} top_k={sampling['top_k']} presence={sampling['presence_penalty']} | loops={args.n_loops} ({KV_CACHE_MODE}) | budget={args.max_new_tokens} (oficial F0={CUSTOM_MAX_NEW_TOKENS}) | batch={args.batch_size} | seed={args.seed}")

    # --- Load base (strict, lib.dory) + optional LoRA merge (zero inference overhead) ---
    t_load = time.perf_counter()
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    if not torch.cuda.is_available():
        print("[eval] AVISO: sem CUDA — geração HF em CPU será lentíssima (esperado só p/ debug)")
    model, tok = load_dory(args.model, n_loops=args.n_loops, kv_cache_mode=KV_CACHE_MODE,
                           torch_dtype=torch.bfloat16, device_map=device_map)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("[eval] tokenizer sem chat_template: prompt sairia sem o formato do Dory")
    merged = False
    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(args.lora_path).expanduser()))
        model = model.merge_and_unload()  # folded weights: plain DoryForCausalLM at inference
        set_dory_loops(model, args.n_loops, kv_cache_mode=KV_CACHE_MODE)
        merged = True
    model.eval()
    load_s = time.perf_counter() - t_load
    print(f"[eval] modelo pronto em {load_s:.1f}s | lora_merged={merged} | loops={getattr(model.config, 'n_recurrent_loops', '?')}")

    tag = "f1b_lora" if merged else "base"
    out_json = Path(args.output_json).expanduser() if args.output_json else _repo_root() / "results" / f"eval_f1b_{args.suite}_{tag}.json"
    out_jsonl = out_json.with_suffix(".jsonl")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # --- Batched generation + sandbox grading, JSONL flushed per batch ---
    records: list[dict[str, Any]] = []
    t_gen = time.perf_counter()
    with out_jsonl.open("w", encoding="utf-8") as jf:
        for start in range(0, len(problems), args.batch_size):
            batch = problems[start : start + args.batch_size]
            prompts = [format_chat_prompt(tok, p["prompt"], system_prompt=p.get("system_prompt"), enable_thinking=True) for p in batch]
            outputs = generate(model, prompts, max_new_tokens=args.max_new_tokens, temperature=temperature,
                                 top_p=top_p, n_loops=args.n_loops, n_samples=1, tokenizer=tok, backend="hf",
                                 batch_size=args.batch_size, seed=args.seed)
            for prob, out in zip(batch, outputs):
                sb = check_solution(out.answer_text, test_code=prob.get("test_code"), entry_point=prob.get("entry_point"),
                                    io_examples=prob.get("io_examples"), fn_name=prob.get("fn_name"),
                                    **prob.get("sandbox_kwargs", {}))
                truncated = bool(out.n_total_tokens >= args.max_new_tokens and THINK_CLOSE not in out.text)
                empty_cot = bool(out.n_cot_tokens == 0 and THINK_CLOSE in out.text and not truncated)
                rec = {
                    "task_id": str(prob["task_id"]), "tier": prob.get("tier"), "family": prob.get("family"),
                    "passed": bool(sb.passed), "error_type": sb.error_type,
                    "n_cot_tokens": int(out.n_cot_tokens), "n_total_tokens": int(out.n_total_tokens),
                    "latency_s": round(float(out.latency_s), 3), "truncated": truncated, "empty_cot": empty_cot,
                    "backend": out.backend, "cot_preview": (out.cot_text or "")[:MAX_PREVIEW_CHARS],
                }
                records.append(rec)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
            done = len(records)
            print(f"[eval] {done}/{len(problems)} | pass@1 parcial={_mean([float(r['passed']) for r in records])} | {time.perf_counter()-t_gen:.0f}s")
    wall_s = time.perf_counter() - t_gen

    if not records:
        raise SystemExit("[eval] nenhuma geração concluída")
    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        return {
            "n": n, "pass1": _mean([float(r["passed"]) for r in rs]),
            "n_total_tokens_mean": _mean([float(r["n_total_tokens"]) for r in rs]),
            "n_total_tokens_median": _median([float(r["n_total_tokens"]) for r in rs]),
            "n_cot_tokens_mean": _mean([float(r["n_cot_tokens"]) for r in rs]),
            "n_cot_tokens_median": _median([float(r["n_cot_tokens"]) for r in rs]),
            "truncation_rate": _mean([float(r["truncated"]) for r in rs]),
            "empty_cot_rate": _mean([float(r["empty_cot"]) for r in rs]),
        }

    summary: dict[str, Any] = {
        "script": "eval_f1b_colab", "model": args.model, "lora_path": str(args.lora_path) if args.lora_path else None,
        "lora_merged": merged, "suite": f"custom_{args.suite}", "custom_protocol": CUSTOM_PROTOCOL_ID,
        "n_problems_requested": args.n_problems or len(problems), "n_problems_evaluated": len(records),
        "n_loops": args.n_loops, "kv_cache_mode": KV_CACHE_MODE, "backend": "hf",
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": int(sampling["top_k"]),
                     "presence_penalty": float(sampling["presence_penalty"]), "seed": args.seed},
        "max_new_tokens": args.max_new_tokens, "official_f0_max_new_tokens": CUSTOM_MAX_NEW_TOKENS,
        "batch_size": args.batch_size, "load_s": round(load_s, 1), "wall_s": round(wall_s, 1),
        "tokens_per_s": round(sum(r["n_total_tokens"] for r in records) / wall_s, 1) if wall_s > 0 else None,
        "overall": agg(records),
        "by_tier": {t: agg([r for r in records if r["tier"] == t]) for t in ("easy", "medium", "hard")
                    if any(r["tier"] == t for r in records)},
        "per_problem_jsonl": str(out_jsonl),
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    o = summary["overall"]
    print(f"[eval] DONE pass@1={o['pass1']} cot_mean={o['n_cot_tokens_mean']} cot_median={o['n_cot_tokens_median']} "
          f"total_mean={o['n_total_tokens_mean']} trunc={o['truncation_rate']} empty_cot={o['empty_cot_rate']} "
          f"wall={summary['wall_s']}s -> {out_json} (+ {out_jsonl})")


if __name__ == "__main__":
    main()
