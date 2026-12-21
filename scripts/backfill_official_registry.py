"""Backfill verified Dec 15-20, 2026 Dory experiments into results/runs/<run_id>.jsonl.

Reads the source JSONs under results/eval_out/ (plus checkpoints/floodgates_dory_k8/
floodgates_bench.json) and registers every row via lib.registry.append_result.
All numbers are read from (or arithmetically derived from) the source JSONs at
runtime -- nothing is hard-coded. Idempotent: each run file is deleted first, then
rewritten by append_result, so re-running never duplicates rows.

Not registered: results/eval_out/paired_stats.json (derived paired analysis over
the q18 JSONLs, not an experiment run).

Registry-schema notes (see config.caveats of the affected rows): Move37/F2/
Floodgates probes recorded no correctness pass@1 and (F2/Floodgates) no CoT
split, so pass1=0.0 there is a schema-required placeholder flagged with
pass1_measured=null -- NOT a measured accuracy. Latency for the accuracy
benches is wall_s/n derived from the source summary (per-variant split is
not recorded for perturb-check, whose wall_s covers both variants).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any


def _root() -> Path:
    """Repository root (resolved lazily: no side effects at module level)."""
    return Path(__file__).resolve().parent.parent


PASS1_PLACEHOLDER_CAVEAT = (
    "pass1=0.0 is a registry-schema placeholder (pass1_measured=null): this probe "
    "recorded no correctness evaluation; do not interpret as measured accuracy"
)


def load_json(rel: str) -> tuple[dict[str, Any], str]:
    path = _root() / rel
    return json.loads(path.read_text(encoding="utf-8")), rel


def timestamp_of(rel: str) -> str:
    mtime = (_root() / rel).stat().st_mtime
    return dt.datetime.fromtimestamp(mtime, dt.UTC).isoformat()


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def se_pass1(pass1: float, n: int) -> float:
    return math.sqrt(pass1 * (1.0 - pass1) / n) if n > 0 else 0.0


def basename(path_value: str | None) -> str:
    return Path(str(path_value)).name if path_value else "unknown"


def strip_per_prompt(obj: Any) -> Any:
    """Drop bulky per-prompt generation dumps; keep every scalar/aggregate metric."""
    if isinstance(obj, dict):
        return {k: strip_per_prompt(v) for k, v in obj.items() if k != "per_prompt"}
    if isinstance(obj, list):
        return [strip_per_prompt(v) for v in obj]
    return obj


def q18_rows() -> list[dict[str, Any]]:
    specs = [
        ("results/eval_out/base_l2_q18_4k.json", "base_l2_q18_4k", "F1b", "base",
         "baseline control (no LoRA) for the F1b q18 gate; paired_stats baseline"),
        ("results/eval_out/f1b_a100_8k_q18_4k.json", "f1b_a100_8k_q18_4k", "F1b", None, None),
        ("results/eval_out/f1c_s10_q18_4k.json", "f1c_s10_q18_4k", "F1c", None, None),
    ]
    rows: list[dict[str, Any]] = []
    for rel, run_id, phase, checkpoint, extra_caveat in specs:
        d, _ = load_json(rel)
        overall = d["overall"]
        n = int(d["n_problems_evaluated"])
        caveats = [
            "18-problem subset of custom_quick (custom_v4 protocol), NOT the full 126-problem custom_quick",
            "latency_mean_s = wall_s / n_problems_evaluated (derived; source records wall_s only)",
        ]
        if extra_caveat:
            caveats.append(extra_caveat)
        rows.append({
            "run_id": run_id, "phase": phase, "model": d["model"],
            "checkpoint": checkpoint or basename(d.get("lora_path")),
            "n_loops": d["n_loops"], "eval_tier": "quick", "bench": "custom_quick",
            "pass1": float(overall["pass1"]),
            "tokens_cot_mean": float(overall["n_cot_tokens_mean"]),
            "tokens_total_mean": float(overall["n_total_tokens_mean"]),
            "latency_mean_s": float(d["wall_s"]) / n,
            "config": {
                "backend": d.get("backend"), "max_new_tokens": d.get("max_new_tokens"),
                "official_f0_max_new_tokens": d.get("official_f0_max_new_tokens"),
                "sampling": d.get("sampling"), "seed": (d.get("sampling") or {}).get("seed"),
                "batch_size": d.get("batch_size"), "suite": d.get("suite"),
                "custom_protocol": d.get("custom_protocol"), "kv_cache_mode": d.get("kv_cache_mode"),
                "lora_path": d.get("lora_path"), "lora_merged": d.get("lora_merged"),
                "trunc_rate": overall.get("truncation_rate"), "empty_cot_rate": overall.get("empty_cot_rate"),
                "by_tier": d.get("by_tier"), "wall_s": d.get("wall_s"), "load_s": d.get("load_s"),
                "tokens_per_s": d.get("tokens_per_s"), "source_file": rel,
                "latency_source": "wall_s/n_problems_evaluated", "caveats": caveats,
            },
            "n_problems": n, "se_pass1": se_pass1(float(overall["pass1"]), n),
            "seed": (d.get("sampling") or {}).get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def vllm_ood_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel in ("results/eval_out/vllm_ood_f1c/he_plus_summary.json",
                "results/eval_out/vllm_ood_f1c/mbpp_plus_summary.json"):
        d, _ = load_json(rel)
        bench_key = next(iter(d["benchmarks"]))
        b = d["benchmarks"][bench_key]
        n = int(b["n"])
        rows.append({
            "run_id": "f1c_vllm_ood", "phase": "F1c", "model": d["model"],
            "checkpoint": basename(d.get("model_path")),
            "n_loops": b.get("n_loops"), "eval_tier": "gate", "bench": b["bench"],
            "pass1": float(b["pass1"]), "tokens_cot_mean": float(b["cot_mean"]),
            "tokens_total_mean": float(b["total_mean"]),
            "latency_mean_s": float(b["wall_s"]) / n,
            "config": {
                "backend": d.get("backend"), "backend_requested": d.get("backend_requested"),
                "max_new_tokens": d.get("max_new_tokens"), "sampling": d.get("sampling"),
                "seed": (d.get("sampling") or {}).get("seed"), "batch_size": d.get("batch_size"),
                "lora_merged_at_load": d.get("lora_merged_at_load"), "merged_dir": d.get("merged_dir"),
                "trunc_rate": b.get("trunc_rate"), "empty_cot_rate": b.get("empty_cot_rate"),
                "wall_s": b.get("wall_s"), "tok_per_s": b.get("tok_per_s"),
                "per_problem_jsonl": b.get("per_problem_jsonl"), "source_file": rel,
                "latency_source": "benchmark wall_s/n (derived; source records wall_s only)",
                "caveats": ["full-benchmark vLLM OOD eval of merged F1c checkpoint"],
            },
            "n_problems": n, "se_pass1": se_pass1(float(b["pass1"]), n),
            "seed": (d.get("sampling") or {}).get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def f1b_ood_rows() -> list[dict[str, Any]]:
    """F1b Pure SFT merged OOD rows (HE+ n=164, MBPP+ n=378).

    The two summaries record the overall pass@1/token means plus the
    thinking / empty-CoT split (pass@1 and subgroup counts). Per-subgroup token
    means are NOT recorded, so only the overall row carries token means; the
    split is preserved in config for downstream consumers.
    """
    bench_alias = {"he_plus": "humaneval+", "mbpp_plus": "mbpp+"}
    rows: list[dict[str, Any]] = []
    for rel in ("results/eval_out/night1_ablations/f1b_ood_he_plus_summary.json",
                "results/eval_out/night1_ablations/f1b_ood_mbpp_plus_summary.json"):
        d, _ = load_json(rel)
        n = int(d["n"])
        sampling = d.get("sampling") or {}
        rows.append({
            "run_id": "f1b_vllm_ood", "phase": "F1b",
            "model": d.get("model") or basename(d.get("merged_dir")) or "unknown",
            "checkpoint": basename(d.get("model_path")),
            "n_loops": sampling.get("n_recurrent_loops"),
            "eval_tier": "gate",
            "bench": bench_alias.get(str(d.get("bench")), str(d.get("bench"))),
            "pass1": float(d["pass1"]),
            "tokens_cot_mean": float(d["cot_mean"]),
            "tokens_total_mean": float(d["total_mean"]),
            "latency_mean_s": float(d["wall_s"]) / n,
            "config": {
                "tag": d.get("tag"), "merged_dir": d.get("merged_dir"),
                "max_new_tokens": sampling.get("max_new_tokens"), "sampling": sampling,
                "seed": sampling.get("seed"), "system_prompt_mode": d.get("system_prompt_mode"),
                "trunc_rate": d.get("trunc_rate"), "empty_cot_rate": d.get("empty_cot_rate"),
                "wall_s": d.get("wall_s"), "tok_per_s": d.get("tok_per_s"),
                "thinking_pass1": d.get("thinking_pass1"),
                "empty_cot_pass1": d.get("empty_cot_pass1"),
                "n_thinking": d.get("n_thinking"), "n_empty_cot": d.get("n_empty_cot"),
                "min_think_tokens": d.get("min_think_tokens"),
                "think_close_token_id": d.get("think_close_token_id"),
                "think_guard_mechanism": d.get("think_guard_mechanism"),
                "definitions": d.get("definitions"),
                "per_problem_jsonl": d.get("per_problem_jsonl"), "source_file": rel,
                "latency_source": "benchmark wall_s/n (derived; source records wall_s only)",
                "caveats": [
                    "full-benchmark vLLM OOD eval of merged F1b Pure SFT checkpoint",
                    "thinking/empty-CoT split has pass@1 + counts only; per-subgroup token means not recorded",
                ],
            },
            "n_problems": n, "se_pass1": se_pass1(float(d["pass1"]), n),
            "seed": sampling.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def night1_f3_rows() -> list[dict[str, Any]]:
    """Night1 L4 OOD ablations (F3-struct, F1c-guard16, F1b-f3prompt) on HE+ / MBPP+.

    Same summary schema as f1b_ood_rows (overall pass@1/token means + thinking /
    empty-CoT split with counts only, no per-subgroup token means). Rows sharing a
    run_id are grouped per arm: f3_struct_vllm_ood, f1c_guard16_vllm_ood,
    f1b_f3prompt_vllm_ood.
    """
    bench_alias = {"he_plus": "humaneval+", "mbpp_plus": "mbpp+"}
    specs = [
        ("results/eval_out/night1_ablations/f3_struct_ood_he_plus_summary.json",
         "f3_struct_vllm_ood", "F3"),
        ("results/eval_out/night1_ablations/f3_struct_ood_mbpp_plus_summary.json",
         "f3_struct_vllm_ood", "F3"),
        ("results/eval_out/night1_ablations/f1c_guard16_he_plus_summary.json",
         "f1c_guard16_vllm_ood", "F1c"),
        ("results/eval_out/night1_ablations/f1c_guard16_mbpp_plus_summary.json",
         "f1c_guard16_vllm_ood", "F1c"),
        ("results/eval_out/night1_ablations/f1b_f3prompt_he_plus_summary.json",
         "f1b_f3prompt_vllm_ood", "F1b"),
    ]
    rows: list[dict[str, Any]] = []
    for rel, run_id, phase in specs:
        d, _ = load_json(rel)
        n = int(d["n"])
        sampling = d.get("sampling") or {}
        rows.append({
            "run_id": run_id, "phase": phase,
            "model": d.get("model") or basename(d.get("merged_dir")) or "unknown",
            "checkpoint": basename(d.get("model_path")),
            "n_loops": sampling.get("n_recurrent_loops"),
            "eval_tier": "gate",
            "bench": bench_alias.get(str(d.get("bench")), str(d.get("bench"))),
            "pass1": float(d["pass1"]),
            "tokens_cot_mean": float(d["cot_mean"]),
            "tokens_total_mean": float(d["total_mean"]),
            "latency_mean_s": float(d["wall_s"]) / n,
            "config": {
                "tag": d.get("tag"), "merged_dir": d.get("merged_dir"),
                "max_new_tokens": sampling.get("max_new_tokens"), "sampling": sampling,
                "seed": sampling.get("seed"), "system_prompt_mode": d.get("system_prompt_mode"),
                "system_prompt": d.get("system_prompt"),
                "trunc_rate": d.get("trunc_rate"), "empty_cot_rate": d.get("empty_cot_rate"),
                "wall_s": d.get("wall_s"), "tok_per_s": d.get("tok_per_s"),
                "thinking_pass1": d.get("thinking_pass1"),
                "empty_cot_pass1": d.get("empty_cot_pass1"),
                "n_thinking": d.get("n_thinking"), "n_empty_cot": d.get("n_empty_cot"),
                "min_think_tokens": d.get("min_think_tokens"),
                "think_close_token_id": d.get("think_close_token_id"),
                "think_guard_mechanism": d.get("think_guard_mechanism"),
                "definitions": d.get("definitions"),
                "per_problem_jsonl": d.get("per_problem_jsonl"), "source_file": rel,
                "latency_source": "benchmark wall_s/n (derived; source records wall_s only)",
                "caveats": [
                    "full-benchmark vLLM OOD eval of merged Night1 L4 ablation checkpoint",
                    "thinking/empty-CoT split has pass@1 + counts only; per-subgroup token means not recorded",
                ],
            },
            "n_problems": n, "se_pass1": se_pass1(float(d["pass1"]), n),
            "seed": sampling.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def fathom_code_ood_rows() -> list[dict[str, Any]]:
    """Wave 3 Fathom-Code LoRA OOD rows (HE+ n=164, MBPP+ n=378).

    Same summary schema as f1b_ood_rows (overall pass@1/token means + thinking /
    empty-CoT split with counts only). Both rows share run_id=fathom_code_vllm_ood.
    """
    bench_alias = {"he_plus": "humaneval+", "mbpp_plus": "mbpp+"}
    rows: list[dict[str, Any]] = []
    for rel in ("results/eval_out/wave3_fathom_move37/fathom_code_ood_he_plus_summary.json",
                "results/eval_out/wave3_fathom_move37/fathom_code_ood_mbpp_plus_summary.json"):
        d, _ = load_json(rel)
        n = int(d["n"])
        sampling = d.get("sampling") or {}
        rows.append({
            "run_id": "fathom_code_vllm_ood", "phase": "Fathom",
            "model": d.get("model") or basename(d.get("merged_dir")) or "unknown",
            "checkpoint": basename(d.get("model_path")),
            "n_loops": sampling.get("n_recurrent_loops"),
            "eval_tier": "gate",
            "bench": bench_alias.get(str(d.get("bench")), str(d.get("bench"))),
            "pass1": float(d["pass1"]),
            "tokens_cot_mean": float(d["cot_mean"]),
            "tokens_total_mean": float(d["total_mean"]),
            "latency_mean_s": float(d["wall_s"]) / n,
            "config": {
                "tag": d.get("tag"), "merged_dir": d.get("merged_dir"),
                "max_new_tokens": sampling.get("max_new_tokens"), "sampling": sampling,
                "seed": sampling.get("seed"), "system_prompt_mode": d.get("system_prompt_mode"),
                "system_prompt": d.get("system_prompt"),
                "trunc_rate": d.get("trunc_rate"), "empty_cot_rate": d.get("empty_cot_rate"),
                "wall_s": d.get("wall_s"), "tok_per_s": d.get("tok_per_s"),
                "thinking_pass1": d.get("thinking_pass1"),
                "empty_cot_pass1": d.get("empty_cot_pass1"),
                "n_thinking": d.get("n_thinking"), "n_empty_cot": d.get("n_empty_cot"),
                "min_think_tokens": d.get("min_think_tokens"),
                "think_close_token_id": d.get("think_close_token_id"),
                "think_guard_mechanism": d.get("think_guard_mechanism"),
                "definitions": d.get("definitions"),
                "per_problem_jsonl": d.get("per_problem_jsonl"), "source_file": rel,
                "latency_source": "benchmark wall_s/n (derived; source records wall_s only)",
                "caveats": [
                    "full-benchmark vLLM OOD eval of merged Fathom-Code LoRA (r16) checkpoint",
                    "thinking/empty-CoT split has pass@1 + counts only; per-subgroup token means not recorded",
                ],
            },
            "n_problems": n, "se_pass1": se_pass1(float(d["pass1"]), n),
            "seed": sampling.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def move37_twophase_ood_rows() -> list[dict[str, Any]]:
    """Wave 6 Move 37 two-phase (think L1 -> code L2) vLLM OOD rows on HE+ / MBPP+.

    Same summary schema as f1b_ood_rows (overall pass@1/token means + thinking /
    empty-CoT split with counts only), plus two-phase stitching fields
    (phase1/phase2 wall, stitch counts, think_trunc_rate). Both rows share
    run_id=move37_twophase_vllm_ood, phase F2.
    """
    bench_alias = {"he_plus": "humaneval+", "mbpp_plus": "mbpp+"}
    rows: list[dict[str, Any]] = []
    for rel in (
        "results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_he_plus_summary.json",
        "results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_mbpp_plus_summary.json",
    ):
        d, _ = load_json(rel)
        n = int(d["n"])
        sampling = d.get("sampling") or {}
        rows.append({
            "run_id": "move37_twophase_vllm_ood", "phase": "F2",
            "model": d.get("model") or basename(d.get("merged_dir")) or "unknown",
            "checkpoint": basename(d.get("model_path")),
            "n_loops": sampling.get("n_recurrent_loops_code"),
            "eval_tier": "gate",
            "bench": bench_alias.get(str(d.get("bench")), str(d.get("bench"))),
            "pass1": float(d["pass1"]),
            "tokens_cot_mean": float(d["cot_mean"]),
            "tokens_total_mean": float(d["total_mean"]),
            "latency_mean_s": float(d["wall_s"]) / n,
            "config": {
                "tag": d.get("tag"), "script": d.get("script"),
                "merged_dir": d.get("merged_dir"),
                "max_new_tokens": sampling.get("max_new_tokens"), "sampling": sampling,
                "seed": sampling.get("seed"), "system_prompt_mode": d.get("system_prompt_mode"),
                "trunc_rate": d.get("trunc_rate"), "think_trunc_rate": d.get("think_trunc_rate"),
                "empty_cot_rate": d.get("empty_cot_rate"),
                "phase1_wall_s": d.get("phase1_wall_s"), "phase2_wall_s": d.get("phase2_wall_s"),
                "total_wall_s": d.get("total_wall_s"), "wall_s": d.get("wall_s"),
                "tok_per_s": d.get("tok_per_s"),
                "n_phase2": d.get("n_phase2"), "stitch": d.get("stitch"),
                "effective_sublayers_per_token": d.get("effective_sublayers_per_token"),
                "sublayer_tokens": d.get("sublayer_tokens"),
                "est_tflops": d.get("est_tflops"), "kv_cache_mode": d.get("kv_cache_mode"),
                "code_mean": d.get("code_mean"),
                "thinking_pass1": d.get("thinking_pass1"),
                "empty_cot_pass1": d.get("empty_cot_pass1"),
                "n_thinking": d.get("n_thinking"), "n_empty_cot": d.get("n_empty_cot"),
                "min_think_tokens": d.get("min_think_tokens"),
                "think_close_token_id": d.get("think_close_token_id"),
                "think_guard_mechanism": d.get("think_guard_mechanism"),
                "definitions": d.get("definitions"),
                "per_problem_jsonl": d.get("per_problem_jsonl"), "source_file": rel,
                "latency_source": "benchmark wall_s/n (derived; source records wall_s only)",
                "caveats": [
                    "full-benchmark vLLM OOD eval of merged F1c guard16 checkpoint, Move 37 two-phase (think L1 -> code L2)",
                    "thinking/empty-CoT split has pass@1 + counts only; per-subgroup token means not recorded",
                ],
            },
            "n_problems": n, "se_pass1": se_pass1(float(d["pass1"]), n),
            "seed": sampling.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def perturb_rows() -> list[dict[str, Any]]:
    rel = "results/eval_out/vllm_ood_f1c/f1c_perturb_n12.json"
    d, _ = load_json(rel)
    n = int(d["n_problems"])
    # wall_s in the source covers BOTH variants (orig+pert rows run back-to-back);
    # per-variant latency is not recorded, so both rows carry the shared average.
    shared_latency = float(d["wall_s"]) / (2 * n)
    rows: list[dict[str, Any]] = []
    for variant in ("original", "perturbed"):
        v = d[variant]
        rows.append({
            "run_id": "f1c_perturb_n12", "phase": "F1c", "model": d["model"],
            "checkpoint": basename(d.get("model_path")),
            "n_loops": (d.get("sampling") or {}).get("n_recurrent_loops"),
            "eval_tier": "quick", "bench": f"custom_quick_perturb_{variant}",
            "pass1": float(v["pass1"]), "tokens_cot_mean": float(v["cot_mean"]),
            "tokens_total_mean": float(v["total_mean"]), "latency_mean_s": shared_latency,
            "config": {
                "backend": d.get("backend"), "backend_requested": d.get("backend_requested"),
                "max_new_tokens": d.get("max_new_tokens"), "sampling": d.get("sampling"),
                "seed": d.get("seed"), "variant": variant,
                "task_ids": d.get("task_ids"), "perturb_variants": d.get("perturb_variants"),
                "note": d.get("note"), "delta_pass1": d.get("delta_pass1"),
                "cot_mean_ratio": d.get("cot_mean_ratio"), "total_mean_ratio": d.get("total_mean_ratio"),
                "trunc_rate": v.get("trunc_rate"), "empty_cot_rate": v.get("empty_cot_rate"),
                "wall_s_total_both_variants": d.get("wall_s"), "tok_per_s_combined": d.get("tok_per_s"),
                "source_file": rel,
                "latency_source": "wall_s_total/(2*n_problems): source wall_s covers original+perturbed; per-variant split not recorded",
                "caveats": ["anti-benchmaxxing perturbation check: whitespace/phrasing-wrapper/heading-reword variants of the same 12 custom_quick problems"],
            },
            "n_problems": n, "se_pass1": se_pass1(float(v["pass1"]), n),
            "seed": d.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def probe_mode_rows(
    rel: str, run_id: str, phase: str, bench_prefix: str, cot_mode: str,
) -> list[dict[str, Any]]:
    d, _ = load_json(rel)
    cfg = d["config"]
    rows: list[dict[str, Any]] = []
    for mode_name, r in d["results"].items():
        per_prompt = r["per_prompt"]
        total_mean = mean([float(p["n_generated_tokens"]) for p in per_prompt])
        if cot_mode == "think_tokens":
            cot_mean = mean([float(p["phase"]["n_think_tokens"]) for p in per_prompt])
            cot_derivation = "mean of per_prompt.phase.n_think_tokens (think span used as CoT)"
        else:
            cot_mean = total_mean
            cot_derivation = (
                "no CoT/think split recorded in source; tokens_cot_mean set equal to "
                "tokens_total_mean (mean n_generated_tokens) only to satisfy the registry "
                "float schema -- do not interpret as CoT"
            )
        rows.append({
            "run_id": run_id, "phase": phase, "model": cfg["model"],
            "checkpoint": basename(cfg.get("lora_path")),
            "n_loops": 2, "eval_tier": "probe", "bench": f"{bench_prefix}_{mode_name}_n6_2k",
            "pass1": 0.0, "tokens_cot_mean": cot_mean, "tokens_total_mean": total_mean,
            "latency_mean_s": float(r["mean_wall_seconds"]),
            "config": {
                "backend": d.get("backend"), "mode": mode_name, "source_config": cfg,
                "layer_math": d.get("layer_math"), "probe_calibration_summary": d.get("probe_calibration_summary"),
                "mode_summary": strip_per_prompt(r),
                "max_new_tokens": cfg.get("max_new_tokens"),
                "sampling": {"temperature": cfg.get("temperature"), "top_p": cfg.get("top_p"), "seed": cfg.get("seed")},
                "seed": cfg.get("seed"), "trunc_rate": None, "empty_cot_rate": None,
                "cot_derivation": cot_derivation, "pass1_measured": None,
                "source_file": rel,
                "latency_source": "mean_wall_seconds recorded in source mode summary",
                "caveats": [
                    PASS1_PLACEHOLDER_CAVEAT,
                    "n_loops=2 is the configured recurrent-loop count; actual per-token/per-phase loops vary by mode (see mode_summary)",
                    "truncation/empty-CoT not scored in this probe (trunc_rate/empty_cot_rate null, not recorded)",
                    "backend not recorded in source JSON (null)" if d.get("backend") is None else "see source_config",
                ],
            },
            "n_problems": int(r["n_prompts"]), "se_pass1": None,
            "seed": cfg.get("seed"), "timestamp": timestamp_of(rel),
        })
    return rows


def floodgates_rows() -> list[dict[str, Any]]:
    rel = "checkpoints/floodgates_dory_k8/floodgates_bench.json"
    d, _ = load_json(rel)
    rows_data = d["rows"]
    total_mean = mean([float(r["floodgates_tokens"]) for r in rows_data])
    return [{
        "run_id": "floodgates_dory_k8", "phase": "Floodgates", "model": d["config"]["model"],
        "checkpoint": "floodgates_dory_k8",
        "n_loops": 2, "eval_tier": "probe", "bench": "floodgates_k8_n4_256tok",
        "pass1": 0.0, "tokens_cot_mean": total_mean, "tokens_total_mean": total_mean,
        "latency_mean_s": mean([float(r["floodgates_wall_s"]) for r in rows_data]),
        "config": {
            "backend": None, "source_config": d["config"], "aggregate": d["aggregate"],
            "rows": rows_data, "max_new_tokens": d["config"].get("max_new_tokens"),
            "sampling": None, "seed": d["config"].get("seed"),
            "trunc_rate": None, "empty_cot_rate": None,
            "cot_derivation": (
                "no CoT split recorded; tokens_cot_mean set equal to tokens_total_mean "
                "(mean floodgates_tokens over rows) only for the registry float schema"
            ),
            "pass1_measured": None, "source_file": rel,
            "latency_source": "mean of rows[].floodgates_wall_s (derived); baseline wall in rows/config",
            "caveats": [
                PASS1_PLACEHOLDER_CAVEAT,
                "speedup <1 in source aggregate: Floodgates decode slower than baseline on this bench (see aggregate)",
                "n_loops=2 refers to the L2 verify/base generation; drafter is L1 (see rows n_l1_fwd/n_l2_fwd)",
                "backend/sampling not recorded in source JSON (null)",
            ],
        },
        "n_problems": int(d["aggregate"]["problems"]), "se_pass1": None,
        "seed": d["config"].get("seed"), "timestamp": timestamp_of(rel),
    }]


def main() -> None:
    root = _root()
    sys.path.insert(0, str(root))
    from lib.registry import append_result, load_results, run_results_path

    results_path = root / "results" / "results.jsonl"
    rows: list[dict[str, Any]] = []
    rows += q18_rows()
    rows += vllm_ood_rows()
    rows += f1b_ood_rows()
    rows += night1_f3_rows()
    rows += fathom_code_ood_rows()
    rows += move37_twophase_ood_rows()
    rows += perturb_rows()
    rows += probe_mode_rows(
        "results/eval_out/move37_f1b_n6_2k.json", "move37_f1b_n6_2k", "Move37", "move37", "think_tokens")
    rows += probe_mode_rows(
        "results/eval_out/f2_adaptive_f1b_n6_2k.json", "f2_adaptive_f1b_n6_2k", "F2", "f2", "none")
    rows += floodgates_rows()

    # Idempotency: one file per run_id, overwritten cleanly via append_result.
    for run_id in sorted({r["run_id"] for r in rows}):
        run_results_path(results_path, run_id).unlink(missing_ok=True)

    for row in rows:
        record = append_result(
            run_id=row["run_id"], phase=row["phase"], model=row["model"],
            checkpoint=row["checkpoint"], n_loops=row["n_loops"],
            eval_tier=row["eval_tier"], bench=row["bench"], pass1=row["pass1"],
            tokens_cot_mean=row["tokens_cot_mean"], tokens_total_mean=row["tokens_total_mean"],
            latency_mean_s=row["latency_mean_s"], config=row["config"],
            results_path=results_path, timestamp=row["timestamp"],
            n_problems=row["n_problems"], se_pass1=row["se_pass1"], seed=row["seed"],
        )
        print(f"{record['run_id']:24s} {record['phase']:10s} {record['bench']:38s} "
              f"pass1={record['pass1']:.6f} cot={record['tokens_cot_mean']:.3f} "
              f"total={record['tokens_total_mean']:.3f} lat={record['latency_mean_s']:.4f}s")

    loaded = load_results(results_path=results_path)
    print(f"load_results: {len(loaded)} records total (legacy F0 + backfilled runs)")


if __name__ == "__main__":
    main()
