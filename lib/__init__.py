"""Shared helpers. Resolve re-exports lazily so LAN clients can run without loading PyTorch."""

from importlib import import_module

_EXPORTS = {
    "PROFILE": "hw",
    "detect_hardware_profile": "hw",
    "get_hw_config": "hw",
    "print_hardware_summary": "hw",
    "DEFAULT_DRIVE_ROOT": "io",
    "DEFAULT_LOCAL_HF_HOME": "io",
    "CheckpointManager": "io",
    "ResumableProgress": "io",
    "ensure_model_files": "io",
    "setup_drive_and_cache": "io",
    "RESULT_FIELDS": "registry",
    "append_result": "registry",
    "get_git_sha": "registry",
    "has_completed_run": "registry",
    "load_results": "registry",
    "acerto_por_1k_tokens": "metrics",
    "check_phase_gate": "metrics",
    "compute_pareto_frontier": "metrics",
    "estimate_compute_cost": "metrics",
    "loop_compute_factor": "metrics",
    "measure_smoke_throughput": "metrics",
    "plot_pareto": "metrics",
    "pass1_se": "metrics",
    "wilson_ci": "metrics",
    "mcnemar_pvalue": "metrics",
    "paired_bootstrap_diff": "metrics",
    "DORY_HF_REPO": "dory",
    "QWEN_CONTROL_HF_REPO": "dory",
    "TOKENIZER_TEST_TEXTS": "dory",
    "DoryConfig": "dory",
    "DoryForCausalLM": "dory",
    "DoryModel": "dory",
    "load_dory": "dory",
    "load_dory_tokenizer": "dory",
    "logit_lens_per_loop": "dory",
    "register_dory_auto": "dory",
    "set_dory_loops": "dory",
    "verify_hf_cache_equivalence": "dory",
    "verify_tokenizer_equivalence": "dory",
    "verify_vllm_hf_equivalence": "dory",
    "DORY_VLLM_OVERRIDE_KEYS": "gen",
    "Output": "gen",
    "build_dory_hf_overrides": "gen",
    "count_cot_tokens": "gen",
    "evict_hf_models_from_gpu": "gen",
    "format_chat_prompt": "gen",
    "generate": "gen",
    "split_cot_and_answer": "gen",
    "SandboxResult": "sandbox",
    "check_evalplus_solution": "sandbox",
    "check_solution": "sandbox",
    "compute_evalplus_groundtruth": "sandbox",
    "extract_python_code": "sandbox",
    "run_code_in_sandbox": "sandbox",
    "RewardBreakdown": "rewards",
    "compute_reward": "rewards",
    "make_grpo_reward_fn": "rewards",
    "VLLM_EVAL_BATCH_SIZE": "evals",
    "build_lcb_quick_split": "evals",
    "eval_gate": "evals",
    "eval_humaneval_plus": "evals",
    "eval_lcb_pro": "evals",
    "eval_lcb_v6": "evals",
    "eval_mbpp_plus": "evals",
    "eval_quick": "evals",
    "eval_scicode": "evals",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
