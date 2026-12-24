"""Lateralizacao textual simulando arvore sem Think-Guard (`dory2_tree`).

Executa duas hipoteses algoritmicas curtas e diversas (A e B), selecao/poda cega
observavel antes da avaliacao e solucao final sob orcamento total compartilhado
(`max_tokens`) contra controle linear pareado via `lib.dory2_eval.run_eval`.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from lib.dory2_client import DEFAULT_BASE_URL, DEFAULT_MODEL, generate as client_generate
from lib.dory2_eval import MAX_LOOPS, MIN_LOOPS, VALID_KV_MODES, EvalConfig, GenerateFn, run_eval
from lib.dory2_router import layer_multiplier

TREE_POLICY_VERSION = "tree_2x1_v3"
_CHOICE_RE = re.compile(r"\b(?:CHOICE|SELECT|ESCOLHA)\s*[:=-]?\s*([AB])\b", re.IGNORECASE)
_BRANCH_RE = re.compile(r"\bBRANCH\s*[:=-]?\s*([AB])\b", re.IGNORECASE)
_LEAD_RE = re.compile(r"^\s*[\[\(\*]*([AB])[\]\)\*:\.\-\s]", re.IGNORECASE)
_NORM_RE = re.compile(r"\s+")
_PAIR_FIELDS = (
    "task_sha256", "eval_protocol", "model", "loops", "kv_mode",
    "thinking", "temperature", "top_p", "max_tokens", "per_request_loops",
)

HYP_A_TEMPLATE = (
    "Task:\n{prompt}\n\nPropose Hypothesis A: concise algorithmic strategy (direct/iterative or "
    "standard data structure). Idea, complexity, main edge case in <=3 lines. No code."
)
HYP_B_TEMPLATE = (
    "Task:\n{prompt}\n\nExisting Hypothesis A:\n{hyp_a}\n\nPropose Hypothesis B: a genuinely "
    "DIFFERENT paradigm or data structure from A. Idea, complexity, main edge case in <=3 lines. No code."
)
SELECT_TEMPLATE = (
    "Task:\n{prompt}\n\nHypothesis A:\n{hyp_a}\n\nHypothesis B:\n{hyp_b}\n\nPick the simpler and "
    "more reliable hypothesis using ONLY the statement above. Reply `CHOICE: A` or `CHOICE: B` + 1-line reason."
)
SOLVE_TEMPLATE = "{prompt}\n\nSelected plan ({branch}):\n{plan}\n\nImplement the clean final Python solution."


def tree_arm_name(loops: int = 2, kv_mode: str = "per_loop") -> str:
    return f"tree_2x1_k{loops}_{kv_mode}"


def linear_arm_name(loops: int = 2, kv_mode: str = "per_loop") -> str:
    return f"linear_k{loops}_{kv_mode}"


@dataclass(frozen=True)
class TreeConfig:
    hyp_budget: int = 96
    select_budget: int = 64
    min_solve_budget: int = 128
    branch_thinking: bool = False
    solve_thinking: bool = True
    loops: int = 2
    kv_mode: str = "per_loop"

    def __post_init__(self) -> None:
        for name in ("hyp_budget", "select_budget", "min_solve_budget"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} deve ser int > 0, recebido {val!r}")
        if not (MIN_LOOPS <= self.loops <= MAX_LOOPS):
            raise ValueError(f"loops deve estar em [{MIN_LOOPS}, {MAX_LOOPS}], recebido {self.loops}")
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"kv_mode invalido: {self.kv_mode!r}")


def tree_extra_meta(tree_cfg: TreeConfig) -> dict[str, Any]:
    """Metadados estritos para retomada íntegra no JSONL principal."""
    return {
        "tree_policy": TREE_POLICY_VERSION,
        "tree_hyp_budget": tree_cfg.hyp_budget,
        "tree_select_budget": tree_cfg.select_budget,
        "tree_min_solve_budget": tree_cfg.min_solve_budget,
        "tree_branch_thinking": tree_cfg.branch_thinking,
        "tree_solve_thinking": tree_cfg.solve_thinking,
    }


def validate_tree_budget(total_budget: int, tree_cfg: TreeConfig) -> int:
    """Rejeita orcamentos inviaveis que nao preservam `min_solve_budget` + 3 tokens pre-solve."""
    if isinstance(total_budget, bool) or not isinstance(total_budget, int) or total_budget <= 0:
        raise ValueError(f"max_tokens deve ser int > 0, recebido {total_budget!r}")
    min_required = tree_cfg.min_solve_budget + 3
    if total_budget < min_required:
        raise ValueError(
            f"Orcamento inviavel: max_tokens={total_budget} < min_solve_budget + 3 ({min_required})"
        )
    return total_budget - tree_cfg.min_solve_budget


def validate_tree_log_path(output_path: str | Path, tree_log_path: str | Path) -> None:
    """Rejeita colisao de `--tree-log` com `--out` ou sidecars `.meta.json`."""
    out = Path(output_path).resolve()
    dst = Path(tree_log_path).resolve()
    forbidden = {
        out,
        out.with_name(f"{out.stem}.meta.json").resolve(),
        out.with_name(f"{out.name}.meta.json").resolve(),
    }
    if dst in forbidden:
        raise ValueError("--tree-log nao pode colidir com --out nem com sidecar .meta.json")


def parse_selection(text: str) -> tuple[str, bool]:
    """Extrai escolha deterministica ('A' ou 'B') e sinaliza fallback."""
    s = (text or "").strip()
    for rx in (_CHOICE_RE, _BRANCH_RE, _LEAD_RE):
        m = rx.match(s) if rx is _LEAD_RE else rx.search(s)
        if m:
            return m.group(1).upper(), False
    return (s.upper(), False) if s.upper() in ("A", "B") else ("A", True)


def _req_int(resp: dict[str, Any], key: str, stage: str) -> int:
    val = resp.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Contagem invalida em {stage}.{key}: {val!r}")
    return val


def _opt_int(resp: dict[str, Any], key: str, stage: str) -> int | None:
    val = resp.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Contagem invalida em {stage}.{key}: {val!r}")
    return val


def _extract_text(resp: dict[str, Any]) -> str:
    return str(resp.get("content") or "").strip() or str(resp.get("reasoning") or "").strip()


def _is_distinct(a: str, b: str) -> bool:
    na, nb = _NORM_RE.sub(" ", a.strip().lower()), _NORM_RE.sub(" ", b.strip().lower())
    return bool(na and nb and na != nb)


def make_tree_generate_fn(
    tree_cfg: TreeConfig,
    *,
    client_fn: GenerateFn | None = None,
    arm: str | None = None,
) -> GenerateFn:
    """Cria `generate_fn` compativel com `run_eval` sem Think-Guard, sem vazamento e com `meta`."""
    call_client = client_fn or client_generate
    resolved_arm = arm or tree_arm_name(tree_cfg.loops, tree_cfg.kv_mode)

    def _generate(
        prompt: str, *, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
        max_tokens: int = 1024, seed: int = 42, thinking: bool = True, temperature: float = 1.0,
        top_p: float = 0.95, num_loops: int | None = None, system_prompt: str | None = None,
    ) -> dict[str, Any]:
        del thinking
        total_budget = int(max_tokens)
        pre_solve_cap = validate_tree_budget(total_budget, tree_cfg)
        eff_loops = int(num_loops) if num_loops is not None else tree_cfg.loops
        common: dict[str, Any] = {"base_url": base_url, "model": model, "temperature": temperature, "top_p": top_p}
        if num_loops is not None:
            common["num_loops"] = num_loops
        if system_prompt:
            common["system_prompt"] = system_prompt

        def _invoke(text: str, budget: int, req_seed: int, req_thinking: bool) -> dict[str, Any]:
            return call_client(text, max_tokens=budget, seed=req_seed, thinking=req_thinking, **common)

        b_a = min(tree_cfg.hyp_budget, pre_solve_cap)
        r_a = _invoke(HYP_A_TEMPLATE.format(prompt=prompt), b_a, seed + 101, tree_cfg.branch_thinking)
        hyp_a = _extract_text(r_a)
        pa, ca, ea = _req_int(r_a, "prompt_tokens", "A"), _req_int(r_a, "completion_tokens", "A"), float(r_a["elapsed_s"])
        ta = bool(r_a.get("truncated"))
        used_comp, calls = ca, 1

        b_b = min(tree_cfg.hyp_budget, max(0, pre_solve_cap - used_comp))
        pb, cb, eb, hyp_b, tb = 0, 0, 0.0, "", False
        if b_b > 0:
            r_b = _invoke(HYP_B_TEMPLATE.format(prompt=prompt, hyp_a=hyp_a[:300]), b_b, seed + 202, tree_cfg.branch_thinking)
            hyp_b = _extract_text(r_b)
            pb, cb, eb = _req_int(r_b, "prompt_tokens", "B"), _req_int(r_b, "completion_tokens", "B"), float(r_b["elapsed_s"])
            tb = bool(r_b.get("truncated"))
            used_comp, calls = used_comp + cb, calls + 1

        b_sel = min(tree_cfg.select_budget, max(0, pre_solve_cap - used_comp))
        ps, cs, es, sel_text, selected, fallback, ts = 0, 0, 0.0, "", "A", True, False
        if b_sel > 0 and hyp_b:
            r_sel = _invoke(SELECT_TEMPLATE.format(prompt=prompt, hyp_a=hyp_a, hyp_b=hyp_b), b_sel, seed + 303, tree_cfg.branch_thinking)
            sel_text = _extract_text(r_sel)
            ps, cs, es = _req_int(r_sel, "prompt_tokens", "select"), _req_int(r_sel, "completion_tokens", "select"), float(r_sel["elapsed_s"])
            ts = bool(r_sel.get("truncated"))
            selected, fallback = parse_selection(sel_text)
            used_comp, calls = used_comp + cs, calls + 1

        solve_budget = max(0, total_budget - used_comp)
        solve_skipped = solve_budget <= 0
        plan = hyp_a if selected == "A" else (hyp_b or hyp_a)
        p_sol, c_sol, e_sol, content, sol_reasoning, solve_trunc = 0, 0, 0.0, "", "", solve_skipped
        sol_rt: int | None = 0 if solve_skipped else None
        if not solve_skipped:
            r_sol = _invoke(SOLVE_TEMPLATE.format(prompt=prompt, branch=selected, plan=plan), solve_budget, seed, tree_cfg.solve_thinking)
            p_sol, c_sol, e_sol = _req_int(r_sol, "prompt_tokens", "solve"), _req_int(r_sol, "completion_tokens", "solve"), float(r_sol["elapsed_s"])
            sol_rt = _opt_int(r_sol, "reasoning_tokens", "solve")
            content, sol_reasoning, solve_trunc = str(r_sol["content"]), str(r_sol.get("reasoning") or ""), bool(r_sol["truncated"])
            calls += 1

        tot_prompt, tot_comp, tot_elapsed = pa + pb + ps + p_sol, ca + cb + cs + c_sol, ea + eb + es + e_sol
        tot_rt: int | None = None if sol_rt is None else (ca + cb + cs + sol_rt)
        discarded = "B" if selected == "A" else "A"
        any_truncated = bool(ta or tb or ts or solve_trunc)
        trace: dict[str, Any] = {
            "arm": resolved_arm, "seed": int(seed), "loops": eff_loops, "kv_mode": tree_cfg.kv_mode,
            "tree_policy": TREE_POLICY_VERSION, "budget_total": total_budget, "pre_solve_cap": pre_solve_cap,
            "calls": calls, "selected_branch": selected, "discarded_branch": discarded,
            "selection_fallback": fallback, "distinct_branches": _is_distinct(hyp_a, hyp_b),
            "solve_budget": solve_budget, "solve_skipped": solve_skipped,
            "branch_a_truncated": ta, "branch_b_truncated": tb,
            "select_truncated": ts, "solve_truncated": solve_trunc,
            "any_stage_truncated": any_truncated,
            "branch_a_prompt_tokens": pa, "branch_a_completion_tokens": ca,
            "branch_b_prompt_tokens": pb, "branch_b_completion_tokens": cb,
            "select_prompt_tokens": ps, "select_completion_tokens": cs,
            "solve_prompt_tokens": p_sol, "solve_completion_tokens": c_sol,
            "solve_reasoning_tokens": sol_rt, "reasoning_tokens": tot_rt,
            "discarded_prompt_tokens": pb if discarded == "B" else pa,
            "discarded_completion_tokens": cb if discarded == "B" else ca,
            "total_prompt_tokens": tot_prompt, "total_completion_tokens": tot_comp,
            "total_tokens": tot_prompt + tot_comp,
            "l1_eq_tokens": round((tot_prompt + tot_comp) * layer_multiplier(eff_loops), 3),
            "elapsed_s": round(tot_elapsed, 4),
        }
        summary_reason = f"[A] {hyp_a}\n[B] {hyp_b}\n[SEL={selected}{' fallback' if fallback else ''}] {sel_text}"
        if sol_reasoning:
            summary_reason = f"{summary_reason}\n[SOLVE] {sol_reasoning}"
        return {
            "content": content, "reasoning": summary_reason, "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp, "reasoning_tokens": tot_rt,
            "elapsed_s": tot_elapsed, "truncated": any_truncated, "empty": not content.strip(),
            "meta": trace,
        }

    return _generate


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def regenerate_tree_sidecar(jsonl_path: str | Path, sidecar_path: str | Path) -> int:
    """Reconstroi atomicamente o sidecar 1:1 a partir dos registros comitados com `meta`."""
    src, dst = Path(jsonl_path), Path(sidecar_path)
    validate_tree_log_path(src, dst)
    records = _read_jsonl(src) if src.exists() else []
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for idx, rec in enumerate(records, start=1):
        key = (str(rec["benchmark"]), str(rec["task_id"]), int(rec["seed"]))
        if key in seen:
            raise ValueError(f"Chave duplicada em {src} linha {idx}: {key}")
        meta = rec.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(f"Registro sem `meta` em {src} linha {idx}: {key}")
        seen.add(key)
        row = dict(meta)
        row.update({"benchmark": key[0], "task_id": key[1], "seed": key[2], "arm": str(rec["arm"])})
        rows.append(row)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return len(rows)


def run_tree_eval(
    eval_cfg: EvalConfig, tree_cfg: TreeConfig, output_path: str | Path, *,
    tree_log_path: str | Path | None = None, tasks: list[dict[str, Any]] | None = None,
    tasks_file: str | Path | None = None, client_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    validate_tree_budget(eval_cfg.max_tokens, tree_cfg)
    if tree_log_path is not None:
        validate_tree_log_path(output_path, tree_log_path)
    arm = tree_arm_name(tree_cfg.loops, tree_cfg.kv_mode) if eval_cfg.arm == "default" else eval_cfg.arm
    cfg = replace(eval_cfg, arm=arm, loops=tree_cfg.loops, kv_mode=tree_cfg.kv_mode, thinking=tree_cfg.solve_thinking)
    gen_fn = make_tree_generate_fn(tree_cfg, client_fn=client_fn, arm=arm)
    summary = run_eval(cfg, output_path, tasks=tasks, tasks_file=tasks_file, generate_fn=gen_fn, extra_meta=tree_extra_meta(tree_cfg))
    if tree_log_path is not None:
        summary["tree_log_rows"] = regenerate_tree_sidecar(output_path, tree_log_path)
        summary["tree_log_path"] = str(tree_log_path)
    return summary


def run_linear_eval(
    eval_cfg: EvalConfig, output_path: str | Path, *,
    tasks: list[dict[str, Any]] | None = None, tasks_file: str | Path | None = None,
    client_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    arm = linear_arm_name(eval_cfg.loops, eval_cfg.kv_mode) if eval_cfg.arm == "default" else eval_cfg.arm
    return run_eval(replace(eval_cfg, arm=arm), output_path, tasks=tasks, tasks_file=tasks_file, generate_fn=client_fn)


def _index_unique(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for idx, r in enumerate(rows, start=1):
        key = (str(r["benchmark"]), str(r["task_id"]), int(r["seed"]))
        if key in indexed:
            raise ValueError(f"Chave duplicada em {label} (linha {idx}): {key}")
        indexed[key] = r
    return indexed


def compare_tree_vs_linear(
    tree_results_path: str | Path, linear_results_path: str | Path, *, tree_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Comparacao pareada estrita por `(benchmark, task_id, seed)` separando qualidade e custo total."""
    t_rows, l_rows = _read_jsonl(tree_results_path), _read_jsonl(linear_results_path)
    if not t_rows or not l_rows:
        raise ValueError("Arquivos de resultado nao podem estar vazios")
    t_arms, l_arms = sorted({str(r["arm"]) for r in t_rows}), sorted({str(r["arm"]) for r in l_rows})
    if len(t_arms) != 1 or len(l_arms) != 1 or t_arms[0] == l_arms[0]:
        raise ValueError(f"Bracos invalidos para comparacao pareada: tree={t_arms}, linear={l_arms}")
    t_map, l_map = _index_unique(t_rows, "tree"), _index_unique(l_rows, "linear")
    if t_map.keys() != l_map.keys():
        raise ValueError("Chaves (benchmark, task_id, seed) desalinhadas entre tree e linear")
    keys = sorted(t_map)
    for k in keys:
        tr, lr = t_map[k], l_map[k]
        for field in _PAIR_FIELDS:
            tv = tr.get(field, False) if field == "per_request_loops" else tr.get(field)
            lv = lr.get(field, False) if field == "per_request_loops" else lr.get(field)
            if tv != lv:
                raise ValueError(f"Divergencia em {k} campo {field!r}: tree={tv!r} != linear={lv!r}")
    n = len(keys)
    t_pass, l_pass = sum(1 for k in keys if t_map[k]["passed"]), sum(1 for k in keys if l_map[k]["passed"])
    t_pre, l_pre = sum(int(t_map[k]["prompt_tokens"]) for k in keys), sum(int(l_map[k]["prompt_tokens"]) for k in keys)
    t_comp, l_comp = sum(int(t_map[k]["completion_tokens"]) for k in keys), sum(int(l_map[k]["completion_tokens"]) for k in keys)
    t_s, l_s = sum(float(t_map[k]["elapsed_s"]) for k in keys), sum(float(l_map[k]["elapsed_s"]) for k in keys)
    t_eq = sum((int(t_map[k]["prompt_tokens"]) + int(t_map[k]["completion_tokens"])) * layer_multiplier(int(t_map[k]["loops"])) for k in keys)
    l_eq = sum((int(l_map[k]["prompt_tokens"]) + int(l_map[k]["completion_tokens"])) * layer_multiplier(int(l_map[k]["loops"])) for k in keys)
    out: dict[str, Any] = {
        "n_paired": n, "tree_arm": t_arms[0], "linear_arm": l_arms[0],
        "tree_pass_rate": round(t_pass / n, 4), "linear_pass_rate": round(l_pass / n, 4),
        "pass_rate_delta": round((t_pass - l_pass) / n, 4), "tree_prompt_tokens": t_pre,
        "linear_prompt_tokens": l_pre, "extra_prefill_tokens": t_pre - l_pre,
        "tree_completion_tokens": t_comp, "linear_completion_tokens": l_comp,
        "tree_total_tokens": t_pre + t_comp, "linear_total_tokens": l_pre + l_comp,
        "tree_l1_eq_tokens": round(t_eq, 3), "linear_l1_eq_tokens": round(l_eq, 3),
        "l1_eq_ratio_vs_linear": round(t_eq / l_eq, 4) if l_eq > 0 else 0.0,
        "tree_elapsed_s": round(t_s, 4), "linear_elapsed_s": round(l_s, 4),
        "tree_truncated": sum(1 for k in keys if t_map[k]["truncated"]),
        "linear_truncated": sum(1 for k in keys if l_map[k]["truncated"]),
    }
    if tree_log_path is not None:
        s_map = _index_unique(_read_jsonl(tree_log_path), "tree_log")
        if s_map.keys() != t_map.keys():
            raise ValueError("Chaves do tree_log desalinhadas com o JSONL principal de tree")
        for k in keys:
            sr, tr = s_map[k], t_map[k]
            if str(sr.get("arm")) != t_arms[0] or int(sr.get("total_prompt_tokens", -1)) != int(tr["prompt_tokens"]) or int(sr.get("total_completion_tokens", -1)) != int(tr["completion_tokens"]):
                raise ValueError(f"tree_log divergente do JSONL principal em {k}")
        traces = [s_map[k] for k in keys]
        out.update({
            "discarded_completion_tokens": sum(int(t.get("discarded_completion_tokens", 0)) for t in traces),
            "selection_fallbacks": sum(1 for t in traces if t.get("selection_fallback")),
            "distinct_branches_count": sum(1 for t in traces if t.get("distinct_branches")),
            "solve_skipped_count": sum(1 for t in traces if t.get("solve_skipped")),
        })
    return out
