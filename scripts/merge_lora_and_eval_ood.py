#!/usr/bin/env python3
"""Merge a Dory 1.0 4B LoRA and/or run fast OOD evaluations (anti-benchmaxxing).

Modes:
  merge          LoRA -> standalone merged HF dir (`merge_and_unload()` + tokenizer
                 + `DoryConfig(n_recurrent_loops=2)`), loadable directly by vLLM
                 (see `lib/gen.py:_resolve_vllm_model_name`, which resolves an HF
                 model's `config._name_or_path` to the path vLLM loads).
  eval           Official `lib/evals.py` benchmarks: subset of
                 `he_plus,mbpp_plus,custom_quick,lcb_quick`, via vLLM (PR #60149
                 wheel) or HF batched generation. Official Dory sampling is
                 respected (T=1.0, top_p=0.95, top_k=0, presence_penalty=0.0;
                 `lib/dory.py:official_sampling`). Saves a Pareto summary JSON
                 (`pass1`, `cot_mean`, `total_mean`, `trunc_rate`,
                 `empty_cot_rate`, `wall_s`, `tok_per_s`) + per-problem JSONL.
  perturb-check  Seeded sample from `custom_quick` re-run under meaning-preserving
                 prompt perturbations (whitespace / phrasing wrapper / heading +
                 generic-phrase rewording; spec and tests untouched) to measure
                 pass@1 and token stability vs. the original prompts.

All heavy imports (torch / peft / vllm / lib.*) are lazy: `--help` and
`py_compile` work on a CPU machine without torch installed.

Usage (from repo root):
    python scripts/merge_lora_and_eval_ood.py --mode merge \
        --lora-path <adapter> --merged-dir results/merged_dory_lora
    python scripts/merge_lora_and_eval_ood.py --mode eval \
        --merged-dir results/merged_dory_lora --backend auto \
        --benchmarks custom_quick,he_plus,mbpp_plus,lcb_quick \
        --output-dir results/ood_eval
    python scripts/merge_lora_and_eval_ood.py --mode perturb-check \
        --merged-dir results/merged_dory_lora --perturb-n 6
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
KV_CACHE_MODE = "per_loop"
# Fallback identical to lib/dory.py OFFICIAL_SAMPLING[DORY_HF_REPO] (used only if
# lib.dory cannot be imported at all).
_OFFICIAL_SAMPLING_FALLBACK: dict[str, float | int] = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0,
}
BENCHMARKS = ("he_plus", "mbpp_plus", "custom_quick", "lcb_quick")
_BENCH_ALIASES = {
    "he_plus": "he_plus", "humaneval_plus": "he_plus", "humaneval+": "he_plus",
    "mbpp_plus": "mbpp_plus", "mbpp+": "mbpp_plus",
    "custom_quick": "custom_quick", "custom": "custom_quick",
    "lcb_quick": "lcb_quick", "lcb_v6_quick": "lcb_quick", "lcb": "lcb_quick",
}
PERTURB_VARIANTS = ("whitespace", "phrasing_wrapper", "heading_reword")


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
        description="Dory 1.0 4B LoRA merge + OOD eval (custom_quick/HE+/MBPP+/LCB v6) + perturbation check.",
    )
    p.add_argument("--mode", required=True, choices=("merge", "eval", "perturb-check", "perturb_check"),
                   help="merge: LoRA -> standalone HF dir | eval: official benchmarks | perturb-check: anti-benchmaxxing sanity check")
    p.add_argument("--model", default=DORY_REPO, help=f"base model repo/path (default: {DORY_REPO})")
    p.add_argument("--lora-path", default=None, help="LoRA adapter dir (required for merge; merged in-memory for HF eval)")
    p.add_argument("--merged-dir", default=None, help="standalone merged HF dir to write (merge) or load (eval/perturb-check)")
    p.add_argument("--n-loops", type=int, default=2, help="Dory n_recurrent_loops (2 = official L2)")
    p.add_argument("--seed", type=int, default=42, help="sampling / sampling-sample seed (official default)")
    p.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto",
                   help="auto: vLLM if importable and Dory registered, else HF batched")
    p.add_argument("--batch-size", type=int, default=4, help="HF batched generation batch size")
    p.add_argument("--benchmarks", default="custom_quick,he_plus,mbpp_plus,lcb_quick",
                   help="comma-separated subset of he_plus,mbpp_plus,custom_quick,lcb_quick")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="generation budget (default: official per-benchmark; custom_quick=81920, others=16000; perturb-check=8192)")
    p.add_argument("--output-dir", default="results/ood_eval", help="eval/perturb-check output directory")
    p.add_argument("--output-json", default=None, help="summary JSON path (default: <output-dir>/summary.json)")
    p.add_argument("--run-id", default="ood_dory", help="run id for lib.evals registry/cache")
    p.add_argument("--phase", default="OOD", help="phase label recorded by lib.evals")
    p.add_argument("--checkpoint", default=None, help="checkpoint label (default: lora_merged if merged/lora, else base)")
    p.add_argument("--perturb-n", "--n-problems", dest="perturb_n", type=int, default=6,
                   help="perturb-check: number of custom_quick problems (default 6, seeded)")
    p.add_argument("--smoke", action="store_true", help="eval: smoke mode (first --smoke-n problems, HF fallback allowed)")
    p.add_argument("--smoke-n", type=int, default=5, help="problems per benchmark in --smoke mode")
    p.add_argument("--force", action="store_true", help="eval: ignore completed registry/cache entries and re-run")
    p.add_argument("--force-overwrite", action="store_true", help="merge: allow writing into a non-empty --merged-dir")
    return p.parse_args(argv)


def _parse_benchmarks(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.split(","):
        key = tok.strip().lower().replace("-", "_")
        if not key:
            continue
        canon = _BENCH_ALIASES.get(key)
        if canon is None:
            raise SystemExit(f"[ood] unknown benchmark {tok!r}; choose a subset of {','.join(BENCHMARKS)}")
        if canon not in out:
            out.append(canon)
    if not out:
        raise SystemExit("[ood] --benchmarks selects no benchmark")
    return out


def _validate(args: argparse.Namespace) -> None:
    args.mode = args.mode.replace("_", "-")
    if args.n_loops < 1 or args.batch_size < 1 or args.smoke_n < 1:
        raise SystemExit("[ood] --n-loops/--batch-size/--smoke-n must be >= 1")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        raise SystemExit("[ood] --max-new-tokens must be >= 1")
    if args.mode == "merge":
        if not args.lora_path or not Path(args.lora_path).expanduser().is_dir():
            raise SystemExit("[ood][merge] --lora-path must be an existing adapter directory")
        if not args.merged_dir:
            raise SystemExit("[ood][merge] --merged-dir is required")
    if args.mode == "perturb-check" and args.perturb_n < 1:
        raise SystemExit("[ood][perturb] --perturb-n must be >= 1")


def _official_sampling(model_name: Any) -> dict[str, float | int]:
    _ensure_repo_on_path()
    try:
        from lib.dory import official_sampling

        return dict(official_sampling(str(model_name)))
    except Exception:
        return dict(_OFFICIAL_SAMPLING_FALLBACK)


def _sampling_block(model_name: Any, args: argparse.Namespace) -> dict[str, Any]:
    s = _official_sampling(model_name)
    return {"temperature": float(s["temperature"]), "top_p": float(s["top_p"]),
            "top_k": int(s["top_k"]), "presence_penalty": float(s["presence_penalty"]),
            "seed": int(args.seed), "n_recurrent_loops": int(args.n_loops)}


# --------------------------------------------------------------------------- #
# Backend resolution (lazy vllm import)
# --------------------------------------------------------------------------- #
def _vllm_status() -> tuple[bool, str]:
    """(usable, reason): vLLM importable AND Dory registered (best-effort check)."""
    try:
        import vllm  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"vllm not importable ({type(exc).__name__}: {exc})"
    # Definitive-negative check only: inspect the model registry if an obvious
    # API exists; an inconclusive registry API must not block a real PR60149 wheel.
    for mod_path, fn_names in (
        ("vllm.model_executor.models.registry", ("get_supported_archs", "get_model_architectures")),
        ("vllm.model_executor.models.adapter", ()),
    ):
        try:
            import importlib

            mod = importlib.import_module(mod_path)
            for fn_name in fn_names:
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    archs = [str(a).lower() for a in fn()]
                    if archs and not any("dory" in a for a in archs):
                        return False, "vllm importable but no Dory architecture registered (need PR #60149 wheel)"
                    return True, "vllm importable and Dory registered"
        except Exception:
            continue
    return True, "vllm importable (Dory registration check inconclusive; will attempt vLLM)"


def resolve_backend(requested: str) -> str:
    if requested == "hf":
        return "hf"
    usable, reason = _vllm_status()
    if requested == "vllm":
        if not usable:
            raise SystemExit(f"[ood] --backend vllm requested but unusable: {reason}")
        print(f"[ood] backend=vllm ({reason})")
        return "vllm"
    print(f"[ood] backend={'vllm' if usable else 'hf'} (auto: {reason})")
    return "vllm" if usable else "hf"


def _eval_model_path(args: argparse.Namespace) -> str:
    return str(Path(args.merged_dir).expanduser()) if args.merged_dir else args.model


def _check_lora_vs_backend(args: argparse.Namespace, backend: str) -> None:
    # vLLM loads a checkpoint path; a bare --lora-path would silently eval the
    # unmerged base. Require an explicit merged dir for the vLLM path.
    if backend == "vllm" and args.lora_path and not args.merged_dir:
        raise SystemExit("[ood] --backend vllm with --lora-path requires --merged-dir (run --mode merge first); "
                         "refusing to silently evaluate the unmerged base")


# --------------------------------------------------------------------------- #
# Model loading (HF path; vLLM path is a plain path string, cf. lib/gen.py:582)
# --------------------------------------------------------------------------- #
def _load_hf_model(args: argparse.Namespace) -> tuple[Any, Any, bool]:
    """Returns (model, tokenizer, merged_in_memory). Lazy torch/peft imports."""
    _ensure_repo_on_path()
    try:
        import torch
        from lib.dory import load_dory, set_dory_loops
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[ood] HF backend requires torch+transformers ({type(exc).__name__}: {exc}); "
                         "install torch or use --backend vllm") from exc
    if args.lora_path and not Path(args.lora_path).expanduser().is_dir():
        raise SystemExit(f"[ood] --lora-path is not a directory: {args.lora_path}")
    path = _eval_model_path(args)
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    model, tok = load_dory(path, n_loops=args.n_loops, kv_cache_mode=KV_CACHE_MODE,
                           torch_dtype=torch.bfloat16, device_map=device_map)
    merged = bool(args.merged_dir)
    if args.lora_path and not args.merged_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(args.lora_path).expanduser()))
        model = model.merge_and_unload()
        set_dory_loops(model, args.n_loops, kv_cache_mode=KV_CACHE_MODE)
        merged = True
    model.eval()
    return model, tok, merged


def _load_for_generation(args: argparse.Namespace, backend: str) -> tuple[Any, Any, bool]:
    """Returns (model_arg_for_lib_gen, tokenizer, merged_flag)."""
    path = _eval_model_path(args)
    if backend == "vllm":
        _ensure_repo_on_path()
        from lib.dory import load_dory_tokenizer

        tok = load_dory_tokenizer(path)
        return path, tok, bool(args.merged_dir)  # str path: lib/gen.py resolves it directly
    model, tok, merged = _load_hf_model(args)
    return model, tok, merged


# --------------------------------------------------------------------------- #
# Mode: merge
# --------------------------------------------------------------------------- #
def do_merge(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_repo_on_path()
    try:
        import torch
        from lib.dory import load_dory, set_dory_loops
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[ood][merge] merge requires torch+transformers ({type(exc).__name__}: {exc})") from exc
    from peft import PeftModel

    out_dir = Path(args.merged_dir).expanduser()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force_overwrite:
        raise SystemExit(f"[ood][merge] --merged-dir {out_dir} is non-empty; pass --force-overwrite to reuse it")
    out_dir.mkdir(parents=True, exist_ok=True)

    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    print(f"[ood][merge] loading {args.model} (BF16, loops={args.n_loops}, {KV_CACHE_MODE}) ...")
    model, tok = load_dory(args.model, n_loops=args.n_loops, kv_cache_mode=KV_CACHE_MODE,
                           torch_dtype=torch.bfloat16, device_map=device_map)
    print(f"[ood][merge] applying LoRA {args.lora_path} ...")
    peft_model = PeftModel.from_pretrained(model, str(Path(args.lora_path).expanduser()))
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    # Official Dory config on disk: n_recurrent_loops must be the eval value (2).
    set_dory_loops(merged_model, args.n_loops, kv_cache_mode=KV_CACHE_MODE)
    merged_model.config.n_recurrent_loops = int(args.n_loops)
    print(f"[ood][merge] saving standalone merged model -> {out_dir}")
    # transformers 5.x PretrainedConfig.validate() rejects Dory layer_types containing "mlp".
    cfg_cls = type(merged_model.config)
    orig_validate = getattr(cfg_cls, "validate", None)
    try:
        if orig_validate is not None:
            cfg_cls.validate = lambda self, *a, **kw: None
        merged_model.save_pretrained(out_dir, safe_serialization=True)
    finally:
        if orig_validate is not None:
            cfg_cls.validate = orig_validate
    # save_pretrained records config._name_or_path == out_dir, which is exactly
    # what lib/gen.py:_resolve_vllm_model_name needs to hand the path to vLLM.
    tok.save_pretrained(out_dir)
    summary = {"mode": "merge", "base_model": args.model, "lora_path": str(args.lora_path),
               "merged_dir": str(out_dir), "n_recurrent_loops": int(args.n_loops),
               "kv_cache_mode": KV_CACHE_MODE, "backend_for_inference": "vllm-compatible (standalone HF dir)"}
    print(f"[ood][merge] done: {json.dumps(summary)}")
    return summary


# --------------------------------------------------------------------------- #
# Mode: eval (official lib/evals.py entry points)
# --------------------------------------------------------------------------- #
def _summarize_records(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    n = len(records)
    total_tok = sum(float(r.get("n_total_tokens", 0)) for r in records)
    trunc = [bool(r.get("truncated")) for r in records if "truncated" in r]
    return {
        "n": n,
        "pass1": _mean([float(bool(r.get("passed"))) for r in records]),
        "cot_mean": _mean([float(r.get("n_cot_tokens", 0)) for r in records]),
        "total_mean": _mean([float(r.get("n_total_tokens", 0)) for r in records]),
        "trunc_rate": _mean([float(x) for x in trunc]) if trunc else None,
        # Cache rows carry no generated text, so empty CoT = 0 CoT tokens, not truncated.
        "empty_cot_rate": _mean([float(float(r.get("n_cot_tokens", 0)) == 0 and not r.get("truncated"))
                                  for r in records]),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(total_tok / wall_s, 3) if wall_s > 0 and total_tok > 0 else None,
    }


def _copy_per_problem(cache_dir: Path, run_id: str, bench_name: str, dest: Path) -> list[dict[str, Any]]:
    """Copy the per-problem cache written by lib.evals to `dest`; return its rows."""
    candidates = sorted(cache_dir.glob(f"{run_id}_{bench_name}_*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return []
    rows: list[dict[str, Any]] = []
    with candidates[-1].open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "task_id" not in row and "item_id" in row:
                row["task_id"] = row["item_id"]
            rows.append(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def do_eval(args: argparse.Namespace) -> dict[str, Any]:
    benchmarks = _parse_benchmarks(args.benchmarks)
    backend = resolve_backend(args.backend)
    _check_lora_vs_backend(args, backend)
    _ensure_repo_on_path()
    try:
        from lib.evals import eval_custom, eval_humaneval_plus, eval_lcb_v6, eval_mbpp_plus
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[ood][eval] import lib.evals failed ({type(exc).__name__}: {exc})") from exc

    model_path = _eval_model_path(args)
    if backend == "hf":
        model_arg, tok, merged = _load_hf_model(args)
    else:
        model_arg, tok, merged = _load_for_generation(args, backend)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("[ood][eval] tokenizer without chat_template: prompts would miss the Dory chat format")

    sampling = _official_sampling(model_path)
    checkpoint = args.checkpoint or ("lora_merged" if (merged or args.lora_path or args.merged_dir) else "base")
    out_dir = Path(args.output_dir).expanduser()
    cache_dir = out_dir / "eval_cache"
    results_path = out_dir / "results.jsonl"
    cache_dir.mkdir(parents=True, exist_ok=True)
    common: dict[str, Any] = dict(
        run_id=args.run_id, phase=args.phase, model_name=model_path, checkpoint=checkpoint,
        n_loops=args.n_loops, temperature=float(sampling["temperature"]), top_p=float(sampling["top_p"]),
        seed=args.seed, backend=backend, batch_size=args.batch_size, cache_dir=cache_dir,
        results_path=results_path, smoke=args.smoke, smoke_n=args.smoke_n, force=args.force,
    )
    budget = args.max_new_tokens or 16000  # custom_quick overrides with None -> CUSTOM_MAX_NEW_TOKENS

    # bench key -> (callable_kwargs, official bench_name as recorded in results/cache)
    plan: dict[str, tuple[Any, dict[str, Any], str]] = {
        "he_plus": (eval_humaneval_plus, dict(eval_tier="quick", max_new_tokens=budget), "humaneval+"),
        "mbpp_plus": (eval_mbpp_plus, dict(eval_tier="quick", max_new_tokens=budget), "mbpp+"),
        "custom_quick": (eval_custom, dict(subset="quick", max_new_tokens=args.max_new_tokens), "custom_quick"),
        "lcb_quick": (eval_lcb_v6, dict(subset="quick", max_new_tokens=budget), "lcb_v6_quick"),
    }

    results: dict[str, Any] = {}
    t_all = time.perf_counter()
    for key in benchmarks:
        fn, extra, bench_name = plan[key]
        print(f"[ood][eval] {key} ({bench_name}) backend={backend} ...")
        t0 = time.perf_counter()
        raw = fn(model_arg, tok, **{**common, **extra})
        wall_s = time.perf_counter() - t0
        per_problem = out_dir / f"{key}.jsonl"
        records = _copy_per_problem(cache_dir, args.run_id, bench_name, per_problem)
        pareto = _summarize_records(records, wall_s) if records else {
            "n": int(raw.get("n_problems", 0) or 0), "pass1": raw.get("pass1"),
            "cot_mean": raw.get("tokens_cot_mean"), "total_mean": raw.get("tokens_total_mean"),
            "trunc_rate": (raw.get("config") or {}).get("truncated_frac"), "empty_cot_rate": None,
            "wall_s": round(wall_s, 3),
            "tok_per_s": round(float(raw.get("tokens_total_mean") or 0) * int(raw.get("n_problems", 0) or 0) / wall_s, 3)
            if wall_s > 0 else None,
        }
        results[key] = {"bench": bench_name, **pareto,
                        "per_problem_jsonl": str(per_problem) if records else None,
                        "recorded_pass1": raw.get("pass1"), "n_loops": raw.get("n_loops"),
                        "backend_recorded": raw.get("backend") or (raw.get("config") or {}).get("backend")}
        print(f"[ood][eval] DONE {key}: pass1={pareto['pass1']} cot_mean={pareto['cot_mean']} "
              f"total_mean={pareto['total_mean']} trunc={pareto['trunc_rate']} "
              f"empty_cot={pareto['empty_cot_rate']} wall={pareto['wall_s']}s tok/s={pareto['tok_per_s']}")

    summary: dict[str, Any] = {
        "script": "merge_lora_and_eval_ood", "mode": "eval", "model": args.model,
        "model_path": model_path, "lora_path": str(args.lora_path) if args.lora_path else None,
        "merged_dir": str(args.merged_dir) if args.merged_dir else None, "lora_merged_at_load": merged,
        "backend_requested": args.backend, "backend": backend, "benchmarks": results,
        "sampling": _sampling_block(model_path, args), "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "smoke": args.smoke,
        "wall_s": round(time.perf_counter() - t_all, 3),
        "pareto": {k: {f: v[f] for f in ("pass1", "cot_mean", "total_mean", "trunc_rate",
                                          "empty_cot_rate", "wall_s", "tok_per_s")}
                   for k, v in results.items()},
    }
    out_json = Path(args.output_json).expanduser() if args.output_json else out_dir / "summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ood][eval] summary -> {out_json}")
    return summary


# --------------------------------------------------------------------------- #
# Mode: perturb-check
# --------------------------------------------------------------------------- #
def perturb_prompt(prompt: str, variant: int) -> str:
    """One meaning-preserving perturbation. Only the prompt text changes;
    tests/entry_points (separate problem fields) are never touched, and no
    identifier from the spec is renamed (function names the tests call stay)."""
    kind = PERTURB_VARIANTS[int(variant) % len(PERTURB_VARIANTS)]
    if kind == "whitespace":
        lines = [ln.rstrip() for ln in prompt.replace("\r\n", "\n").split("\n")]
        out: list[str] = []
        for ln in lines:
            if not ln.strip() and out and not out[-1].strip():
                continue  # collapse 3+ blank lines to at most 2
            out.append(ln)
        return "\n".join(out).strip("\n") + "\n"
    if kind == "phrasing_wrapper":
        return ("Please solve the following programming problem.\n\n"
                f"{prompt.strip()}\n\n"
                "Return the complete Python implementation inside a ```python code block.")
    # heading_reword: generic instruction phrases only (never backticked/code identifiers)
    text = prompt
    for old, new in (("Write a Python function", "Implement a Python function"),
                     ("Write a function", "Implement a function"),
                     ("Complete the following", "Implement the following"),
                     ("Write a program", "Implement a program")):
        text = text.replace(old, new, 1)
    return f"### Problem\n{text.strip()}\n\nProvide the full solution in a ```python code block."


def _run_one_variant(model_arg: Any, tok: Any, args: argparse.Namespace, backend: str,
                     problems: list[dict[str, Any]], prompts: list[str], budget: int,
                     sampling: dict[str, Any], variant_name: str) -> list[dict[str, Any]]:
    _ensure_repo_on_path()
    from lib.gen import THINK_CLOSE, format_chat_prompt, generate
    from lib.sandbox import check_solution

    chat_prompts = [format_chat_prompt(tok, p, enable_thinking=True) for p in prompts]
    outputs = generate(model_arg, chat_prompts, max_new_tokens=budget,
                       temperature=float(sampling["temperature"]), top_p=float(sampling["top_p"]),
                       n_loops=args.n_loops, n_samples=1, tokenizer=tok, backend=backend,
                       batch_size=args.batch_size, seed=args.seed)
    records: list[dict[str, Any]] = []
    for prob, out in zip(problems, outputs):
        sb = check_solution(out.answer_text, test_code=prob.get("test_code"),
                            entry_point=prob.get("entry_point"), io_examples=prob.get("io_examples"),
                            fn_name=prob.get("fn_name"), **prob.get("sandbox_kwargs", {}))
        truncated = bool(out.n_total_tokens >= budget and THINK_CLOSE not in out.text)
        records.append({
            "task_id": str(prob["task_id"]), "variant": variant_name, "passed": bool(sb.passed),
            "error_type": sb.error_type, "n_cot_tokens": int(out.n_cot_tokens),
            "n_total_tokens": int(out.n_total_tokens), "latency_s": round(float(out.latency_s), 3),
            "truncated": truncated,
            "empty_cot": bool(out.n_cot_tokens == 0 and THINK_CLOSE in out.text and not truncated),
            "backend": out.backend,
        })
    return records


def do_perturb_check(args: argparse.Namespace) -> dict[str, Any]:
    backend = resolve_backend(args.backend)
    _check_lora_vs_backend(args, backend)
    _ensure_repo_on_path()
    try:
        from lib.custom_bench import build_custom_suite
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"[ood][perturb] import lib.custom_bench failed ({type(exc).__name__}: {exc})") from exc

    suite = build_custom_suite("quick")  # 126 problems
    rng = random.Random(args.seed)
    sampled = rng.sample(suite, k=min(args.perturb_n, len(suite)))
    budget = args.max_new_tokens or 8192  # fast sanity check (not the 81920 official budget)
    sampling = _official_sampling(_eval_model_path(args))
    model_arg, tok, merged = _load_for_generation(args, backend)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("[ood][perturb] tokenizer without chat_template")

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "perturb_check.jsonl"

    t0 = time.perf_counter()
    orig_prompts = [str(p["prompt"]) for p in sampled]
    pert_prompts = [perturb_prompt(str(p["prompt"]), i) for i, p in enumerate(sampled)]
    variant_names = [PERTURB_VARIANTS[i % len(PERTURB_VARIANTS)] for i in range(len(sampled))]
    orig_records = _run_one_variant(model_arg, tok, args, backend, sampled, orig_prompts, budget,
                                    sampling, "original")
    pert_records = _run_one_variant(model_arg, tok, args, backend, sampled, pert_prompts, budget,
                                    sampling, "perturbed")
    wall_s = time.perf_counter() - t0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in orig_records + pert_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        s = _summarize_records([{**r, "n_cot_tokens": r["n_cot_tokens"]} for r in rs], wall_s)
        return {"pass1": s["pass1"], "cot_mean": s["cot_mean"], "total_mean": s["total_mean"],
                "trunc_rate": _mean([float(r["truncated"]) for r in rs]),
                "empty_cot_rate": _mean([float(r["empty_cot"]) for r in rs])}

    o, q = agg(orig_records), agg(pert_records)

    def ratio(a: float | None, b: float | None) -> float | None:
        return round(a / b, 6) if a is not None and b not in (None, 0) else None

    total_tok = sum(r["n_total_tokens"] for r in orig_records + pert_records)
    summary: dict[str, Any] = {
        "script": "merge_lora_and_eval_ood", "mode": "perturb-check",
        "model": args.model, "model_path": _eval_model_path(args),
        "lora_path": str(args.lora_path) if args.lora_path else None,
        "merged_dir": str(args.merged_dir) if args.merged_dir else None,
        "backend_requested": args.backend, "backend": backend, "lora_merged_at_load": merged,
        "suite": "custom_quick", "n_problems": len(sampled), "seed": args.seed,
        "task_ids": [str(p["task_id"]) for p in sampled], "perturb_variants": variant_names,
        "perturbed_prompts_in_jsonl": False,
        "sampling": _sampling_block(_eval_model_path(args), args), "max_new_tokens": budget,
        "original": o, "perturbed": q,
        "delta_pass1": round(q["pass1"] - o["pass1"], 6) if o["pass1"] is not None and q["pass1"] is not None else None,
        "cot_mean_ratio": ratio(q["cot_mean"], o["cot_mean"]),
        "total_mean_ratio": ratio(q["total_mean"], o["total_mean"]),
        "wall_s": round(wall_s, 3), "tok_per_s": round(total_tok / wall_s, 3) if wall_s > 0 else None,
        "per_problem_jsonl": str(jsonl_path),
        "note": "perturbed prompts differ only by whitespace/phrasing wrapper/heading rewording; "
                "spec identifiers and test_code/entry_point are unchanged",
    }
    out_json = Path(args.output_json).expanduser() if args.output_json else out_dir / "perturb_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ood][perturb] DONE pass1 orig={o['pass1']} pert={q['pass1']} delta={summary['delta_pass1']} "
          f"cot orig={o['cot_mean']} pert={q['cot_mean']} (x{summary['cot_mean_ratio']}) "
          f"total orig={o['total_mean']} pert={q['total_mean']} (x{summary['total_mean_ratio']}) "
          f"wall={summary['wall_s']}s -> {out_json} (+ {jsonl_path})")
    return summary


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _validate(args)
    if args.mode == "merge":
        do_merge(args)
    elif args.mode == "eval":
        do_eval(args)
    else:
        do_perturb_check(args)


if __name__ == "__main__":
    main()
