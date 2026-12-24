"""Move 37 basic two-phase routing for Dory2.0 (L1 think -> L2 code).

Routes reasoning (Phase 1, L=1) and code generation (Phase 2, L=2) across two
separate OpenAI-compatible `llama.cpp` endpoints without KV reuse between loops.
Reuses `lib.dory2_eval.run_eval(generate_fn=...)` and `lib.dory2_router.layer_multiplier`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from lib.dory2_client import DEFAULT_MODEL, generate as client_generate
from lib.dory2_eval import MAX_LOOPS, MIN_LOOPS, VALID_KV_MODES, EvalConfig, GenerateFn, run_eval
from lib.dory2_router import layer_multiplier

DEFAULT_THINK_URL = "http://127.0.0.1:8081/v1"
DEFAULT_CODE_URL = "http://127.0.0.1:8082/v1"
THINK_CLOSE = "</think>"


def phase_arm_name(think_loops: int = 1, code_loops: int = 2, kv_mode: str = "per_loop") -> str:
    return f"move37_l{think_loops}_to_l{code_loops}_{kv_mode}"


def control_arm_name(loops: int = 2, kv_mode: str = "per_loop") -> str:
    return f"control_l{loops}_{kv_mode}"


@dataclass(frozen=True)
class PhaseConfig:
    think_base_url: str = DEFAULT_THINK_URL
    code_base_url: str = DEFAULT_CODE_URL
    think_loops: int = 1
    code_loops: int = 2
    kv_mode: str = "per_loop"
    think_model: str = DEFAULT_MODEL
    code_model: str = DEFAULT_MODEL
    think_max_tokens: int | None = None
    min_code_tokens: int = 128
    stop_think: tuple[str, ...] = (THINK_CLOSE,)

    def __post_init__(self) -> None:
        if not (MIN_LOOPS <= self.think_loops <= MAX_LOOPS and MIN_LOOPS <= self.code_loops <= MAX_LOOPS):
            raise ValueError(f"loops devem estar em [{MIN_LOOPS}, {MAX_LOOPS}]")
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"kv_mode inválido: {self.kv_mode!r}")
        if not self.think_base_url.strip() or not self.code_base_url.strip():
            raise ValueError("think_base_url e code_base_url não podem ser vazios")
        if self.think_max_tokens is not None and self.think_max_tokens <= 0:
            raise ValueError("think_max_tokens deve ser > 0 ou None")
        if self.min_code_tokens < 0:
            raise ValueError("min_code_tokens deve ser >= 0")


def build_handoff_messages(prompt: str, reasoning: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}] if system_prompt else []
    msgs.append({"role": "user", "content": prompt})
    msgs.append({"role": "assistant", "content": "", "reasoning_content": reasoning.strip()})
    return msgs


def compute_phase_cost(
    *,
    p1_prompt_tokens: int,
    p1_completion_tokens: int,
    p2_prompt_tokens: int,
    p2_completion_tokens: int,
    think_loops: int = 1,
    code_loops: int = 2,
) -> dict[str, Any]:
    m1, m2 = layer_multiplier(think_loops), layer_multiplier(code_loops)
    p1_eq = (p1_prompt_tokens + p1_completion_tokens) * m1
    p2_pre_eq = p2_prompt_tokens * m2
    p2_dec_eq = p2_completion_tokens * m2
    tot_eq = p1_eq + p2_pre_eq + p2_dec_eq
    return {
        "total_prefill_tokens": p1_prompt_tokens + p2_prompt_tokens,
        "extra_prefill_tokens": p2_prompt_tokens,
        "total_decode_tokens": p1_completion_tokens + p2_completion_tokens,
        "phase1_l1_eq": round(p1_eq, 3),
        "phase2_prefill_l1_eq": round(p2_pre_eq, 3),
        "phase2_decode_l1_eq": round(p2_dec_eq, 3),
        "total_l1_eq": round(tot_eq, 3),
        "decode_only_l1_eq": round(p1_completion_tokens * m1 + p2_dec_eq, 3),
        "prefill_share": round(p2_pre_eq / tot_eq, 4) if tot_eq > 0 else 0.0,
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def make_two_phase_generate_fn(
    phase_cfg: PhaseConfig,
    *,
    client_fn: GenerateFn | None = None,
    phase_log_path: str | Path | None = None,
    arm: str | None = None,
) -> GenerateFn:
    call_client = client_fn or client_generate
    log_path = Path(phase_log_path) if phase_log_path is not None else None
    resolved_arm = arm or phase_arm_name(phase_cfg.think_loops, phase_cfg.code_loops, phase_cfg.kv_mode)

    def _generate(
        prompt: str,
        *,
        base_url: str,
        model: str,
        max_tokens: int,
        seed: int,
        thinking: bool,
        temperature: float,
        top_p: float,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        del base_url, model, thinking
        sys_kw = {"system_prompt": system_prompt} if system_prompt else {}
        p1_budget = min(max_tokens, phase_cfg.think_max_tokens or max(1, max_tokens - phase_cfg.min_code_tokens))
        p1 = call_client(
            prompt,
            base_url=phase_cfg.think_base_url,
            model=phase_cfg.think_model,
            max_tokens=p1_budget,
            seed=seed,
            thinking=True,
            temperature=temperature,
            top_p=top_p,
            extra_body={"stop": list(phase_cfg.stop_think)},
            **sys_kw,
        )
        p1_prompt, p1_comp, p1_s = int(p1["prompt_tokens"]), int(p1["completion_tokens"]), float(p1["elapsed_s"])
        reasoning = (p1.get("reasoning") or "").strip() or (p1.get("content") or "").strip()
        p1_trunc = bool(p1["truncated"])
        rem = max(0, int(max_tokens) - p1_comp)
        p2_skipped = p1_trunc or rem <= 0
        p2_prompt, p2_comp, p2_s, p2_trunc, content = 0, 0, 0.0, False, ""

        if not p2_skipped:
            p2 = call_client(
                prompt,
                base_url=phase_cfg.code_base_url,
                model=phase_cfg.code_model,
                max_tokens=rem,
                seed=seed,
                thinking=True,
                temperature=temperature,
                top_p=top_p,
                extra_body={
                    "messages": build_handoff_messages(prompt, reasoning, system_prompt=system_prompt),
                    "add_generation_prompt": False,
                    "continue_final_message": "content",
                    # The pinned continuation implementation requires the true-shaped generation prompt.
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                **sys_kw,
            )
            p2_prompt, p2_comp, p2_s = int(p2["prompt_tokens"]), int(p2["completion_tokens"]), float(p2["elapsed_s"])
            p2_trunc, content = bool(p2["truncated"]), str(p2["content"])

        cost = compute_phase_cost(
            p1_prompt_tokens=p1_prompt,
            p1_completion_tokens=p1_comp,
            p2_prompt_tokens=p2_prompt,
            p2_completion_tokens=p2_comp,
            think_loops=phase_cfg.think_loops,
            code_loops=phase_cfg.code_loops,
        )
        if log_path is not None:
            _append_jsonl(
                log_path,
                {
                    "arm": resolved_arm,
                    "seed": int(seed),
                    "think_loops": phase_cfg.think_loops,
                    "code_loops": phase_cfg.code_loops,
                    "kv_mode": phase_cfg.kv_mode,
                    "total_budget": int(max_tokens),
                    "p1_budget": p1_budget,
                    "p2_budget": rem,
                    "p1_prompt_tokens": p1_prompt,
                    "p1_completion_tokens": p1_comp,
                    "p1_elapsed_s": round(p1_s, 4),
                    "p1_truncated": p1_trunc,
                    "p2_skipped": p2_skipped,
                    "p2_prompt_tokens": p2_prompt,
                    "p2_completion_tokens": p2_comp,
                    "p2_elapsed_s": round(p2_s, 4),
                    "p2_truncated": p2_trunc,
                    "prefix_chars": len(reasoning),
                    **cost,
                },
            )
        return {
            "content": content,
            "reasoning": reasoning,
            "prompt_tokens": p1_prompt + p2_prompt,
            "completion_tokens": p1_comp + p2_comp,
            "reasoning_tokens": p1_comp,
            "elapsed_s": p1_s + p2_s,
            "truncated": p1_trunc or p2_trunc,
            "empty": not content.strip(),
        }

    return _generate


def run_phase_eval(
    eval_cfg: EvalConfig,
    phase_cfg: PhaseConfig,
    output_path: str | Path,
    *,
    phase_log_path: str | Path | None = None,
    tasks: list[dict[str, Any]] | None = None,
    tasks_file: str | Path | None = None,
    client_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    arm = (
        phase_arm_name(phase_cfg.think_loops, phase_cfg.code_loops, phase_cfg.kv_mode)
        if eval_cfg.arm == "default"
        else eval_cfg.arm
    )
    cfg = replace(
        eval_cfg,
        arm=arm,
        loops=phase_cfg.code_loops,
        kv_mode=phase_cfg.kv_mode,
        base_url=phase_cfg.code_base_url,
        model=phase_cfg.code_model,
    )
    gen_fn = make_two_phase_generate_fn(phase_cfg, client_fn=client_fn, phase_log_path=phase_log_path, arm=arm)
    summary = run_eval(cfg, output_path, tasks=tasks, tasks_file=tasks_file, generate_fn=gen_fn)
    summary.update({"think_loops": phase_cfg.think_loops, "code_loops": phase_cfg.code_loops})
    if phase_log_path is not None:
        summary["phase_log_path"] = str(phase_log_path)
    return summary


def run_control_eval(
    eval_cfg: EvalConfig,
    output_path: str | Path,
    *,
    tasks: list[dict[str, Any]] | None = None,
    tasks_file: str | Path | None = None,
    client_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    arm = control_arm_name(eval_cfg.loops, eval_cfg.kv_mode) if eval_cfg.arm == "default" else eval_cfg.arm
    return run_eval(replace(eval_cfg, arm=arm), output_path, tasks=tasks, tasks_file=tasks_file, generate_fn=client_fn)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_phase_vs_control(
    phase_results_path: str | Path,
    control_results_path: str | Path,
    *,
    phase_log_path: str | Path | None = None,
) -> dict[str, Any]:
    p_rows, c_rows = _read_jsonl(phase_results_path), _read_jsonl(control_results_path)
    if not p_rows or not c_rows:
        raise ValueError("Arquivos de resultado não podem estar vazios")
    p_arms, c_arms = sorted({str(r["arm"]) for r in p_rows}), sorted({str(r["arm"]) for r in c_rows})
    if len(p_arms) != 1 or len(c_arms) != 1:
        raise ValueError(f"Esperado 1 braço por arquivo: phase={p_arms}, control={c_arms}")
    if p_arms[0] == c_arms[0]:
        raise ValueError(f"Braços indistinguíveis: ambos usam arm={p_arms[0]!r}")

    key = lambda r: (str(r["benchmark"]), str(r["task_id"]), int(r["seed"]))
    p_map, c_map = {key(r): r for r in p_rows}, {key(r): r for r in c_rows}
    if p_map.keys() != c_map.keys():
        raise ValueError("Chaves (benchmark, task_id, seed) desalinhadas entre phase e control")

    keys = sorted(p_map)
    n = len(keys)
    p_pass = sum(1 for k in keys if p_map[k]["passed"])
    c_pass = sum(1 for k in keys if c_map[k]["passed"])
    p_s = sum(float(p_map[k]["elapsed_s"]) for k in keys)
    c_s = sum(float(c_map[k]["elapsed_s"]) for k in keys)
    p_pre = sum(int(p_map[k]["prompt_tokens"]) for k in keys)
    c_pre = sum(int(c_map[k]["prompt_tokens"]) for k in keys)
    p_comp = sum(int(p_map[k]["completion_tokens"]) for k in keys)
    c_comp = sum(int(c_map[k]["completion_tokens"]) for k in keys)
    c_eq = sum(
        (int(c_map[k]["prompt_tokens"]) + int(c_map[k]["completion_tokens"]))
        * layer_multiplier(int(c_map[k]["loops"]))
        for k in keys
    )
    out: dict[str, Any] = {
        "n_paired": n,
        "phase_arm": p_arms[0],
        "control_arm": c_arms[0],
        "phase_pass_rate": round(p_pass / n, 4),
        "control_pass_rate": round(c_pass / n, 4),
        "pass_rate_delta": round((p_pass - c_pass) / n, 4),
        "phase_elapsed_s": round(p_s, 4),
        "control_elapsed_s": round(c_s, 4),
        "speedup_wall": round(c_s / p_s, 4) if p_s > 0 else 0.0,
        "phase_prompt_tokens": p_pre,
        "control_prompt_tokens": c_pre,
        "extra_prefill_tokens": p_pre - c_pre,
        "phase_completion_tokens": p_comp,
        "control_completion_tokens": c_comp,
        "control_l1_eq_tokens": round(c_eq, 3),
    }
    if phase_log_path is not None and Path(phase_log_path).exists():
        traces = _read_jsonl(phase_log_path)
        p_eq = sum(float(t.get("total_l1_eq", 0.0)) for t in traces)
        p2_pre_eq = sum(float(t.get("phase2_prefill_l1_eq", 0.0)) for t in traces)
        out.update(
            {
                "phase_l1_eq_tokens": round(p_eq, 3),
                "phase2_prefill_l1_eq_tokens": round(p2_pre_eq, 3),
                "l1_eq_ratio_vs_control": round(p_eq / c_eq, 4) if c_eq > 0 else 0.0,
                "phase2_skipped_count": sum(1 for t in traces if t.get("p2_skipped")),
            }
        )
    return out
