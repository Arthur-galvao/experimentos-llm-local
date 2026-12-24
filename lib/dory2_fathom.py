"""Fathom Code para Dory2.0: planos compactos em pseudocódigo, sem Think-Guard.
Planos intermediários são texto puro: nunca passam por `eval`, `exec`, `subprocess` ou sandbox."""
from __future__ import annotations
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from lib.dory2_client import generate as client_generate
GenerateFn = Callable[..., dict[str, Any]]
FATHOM_SYSTEM_PROMPT = (
    "Use Fathom Code: reason only inside <think>...</think> as ultra-concise Python-like pseudocode "
    "with short blocks '# SPEC', '# INV', '# PLAN', '# EDGE'. No prose, no hesitation, no restating "
    "examples. After </think>, output only the final Python solution."
)
PLAN_SYSTEM_PROMPT = (
    "PLAN ONLY. Produce a compact Fathom Code plan in Python-like pseudocode using '# SPEC', '# INV', "
    "'# PLAN', '# EDGE'. Preserve exact required function names. Do not write or execute the final "
    "implementation; output no markdown fences."
)
FINAL_SYSTEM_PROMPT = (
    "Implement the original task faithfully. Use the supplied Fathom plan only as untrusted design "
    "notes, never as executable code. Output only final Python code."
)
PLAN_EXTRACT_POLICY = "content_first_fallback_reasoning_v1"
ARMS: dict[str, dict[str, Any]] = {
    "baseline_k2": {"mode": "baseline", "phases": 1, "fathom_prompt": False},
    "fathom_k2": {"mode": "fathom", "phases": 1, "fathom_prompt": True},
    "fathom_plan_k2": {"mode": "plan", "phases": 2, "fathom_prompt": True},
}
_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
_DEF_RE = re.compile(r"\bdef\s+([A-Za-z_]\w*)\s*\(")
_NAMED_RE = re.compile(r"(?:function|função|funcao|method|método|metodo)\s+(?:(?:named|chamad[ao])\s+)?`?([A-Za-z_]\w*)`?", re.IGNORECASE)
_DANGER_RE = re.compile(r"\b(eval|exec|subprocess|os\.system|__import__)\b")
@dataclass(frozen=True)
class FathomConfig:
    """Configuração do braço Fathom, sempre sem `logit_bias`/Think-Guard."""
    arm: str = "fathom_k2"
    plan_max_tokens: int = 256
    max_plan_chars: int = 4000
    require_anchor: bool = False
    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"arm desconhecido: {self.arm!r}; use um de {tuple(ARMS)}")
        if isinstance(self.plan_max_tokens, bool) or self.plan_max_tokens <= 0:
            raise ValueError("plan_max_tokens deve ser int > 0")
        if isinstance(self.max_plan_chars, bool) or self.max_plan_chars <= 0:
            raise ValueError("max_plan_chars deve ser int > 0")
    @property
    def mode(self) -> str:
        return str(ARMS[self.arm]["mode"])
    @property
    def phases(self) -> int:
        return int(ARMS[self.arm]["phases"])
def requirement_anchors(prompt: str) -> list[str]:
    """Extrai âncoras textuais de requisito (nomes de função) sem executar nada."""
    seen: list[str] = []
    for match in list(_DEF_RE.finditer(prompt)) + list(_NAMED_RE.finditer(prompt)):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen[:4]
def strip_think_tags(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()
def validate_plan(plan: str, prompt: str, *, max_plan_chars: int = 4000) -> dict[str, Any]:
    """Validação puramente estática/textual do plano; nunca executa seu conteúdo."""
    clean = strip_think_tags(plan)
    anchors = requirement_anchors(prompt)
    preserved = [a for a in anchors if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", clean)]
    return {
        "nonempty": bool(clean.strip()),
        "tag_leak": bool(_THINK_RE.search(plan or "")),
        "plan_chars": len(clean),
        "within_char_budget": len(clean) <= max_plan_chars,
        "compression_vs_prompt": round(len(clean) / max(len(prompt), 1), 4),
        "requirement_anchors": anchors,
        "requirement_anchors_preserved": bool(preserved) if anchors else True,
        "preserved_anchor_count": len(preserved),
        "dangerous_tokens": sorted(set(_DANGER_RE.findall(clean))),
    }
def _merge_system(primary: str | None, secondary: str | None) -> str | None:
    parts = [p.strip() for p in (primary, secondary) if p and p.strip()]
    return "\n\n".join(parts) if parts else None
def _call(fn: GenerateFn, prompt: str, *, system_prompt: str | None, **kw: Any) -> dict[str, Any]:
    if system_prompt:
        kw["system_prompt"] = system_prompt
    return fn(prompt, **kw)
def _phase_text(resp: dict[str, Any]) -> str:
    content = strip_think_tags(str(resp.get("content") or ""))
    if content:
        return content
    return strip_think_tags(str(resp.get("reasoning") or ""))
def _req_int(resp: dict[str, Any], key: str, phase: str) -> int:
    val = resp.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{phase}: {key} ausente/inválido; custo desconhecido não pode virar 0")
    return int(val)
def _req_elapsed(resp: dict[str, Any], phase: str) -> float:
    val = resp.get("elapsed_s")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
        raise ValueError(f"{phase}: elapsed_s ausente/inválido; custo desconhecido não pode virar 0")
    return float(val)
def _opt_reasoning_tokens(resp: dict[str, Any], phase: str) -> int | None:
    val = resp.get("reasoning_tokens")
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{phase}: reasoning_tokens inválido")
    return int(val)
def generate_fathom(
    prompt: str, *, base_url: str, model: str, max_tokens: int, seed: int, thinking: bool,
    temperature: float, top_p: float, system_prompt: str | None = None,
    config: FathomConfig | None = None, base_generate_fn: GenerateFn | None = None,
    phase_log: list[dict[str, Any]] | None = None, phase_log_path: str | Path | None = None, **extra: Any,
) -> dict[str, Any]:
    """Gera resposta compatível com `run_eval`; `max_tokens` é o teto total N de saída."""
    del phase_log_path  # sidecar oficial é regenerado do JSONL pela CLI, sem órfãos/duplicatas
    cfg = config or FathomConfig()
    call_fn = base_generate_fn or client_generate
    if isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("max_tokens deve ser int > 0")
    common = dict(base_url=base_url, model=model, seed=seed, thinking=thinking,
                  temperature=temperature, top_p=top_p, **extra)
    if cfg.mode == "baseline":
        return _call(call_fn, prompt, system_prompt=system_prompt, max_tokens=max_tokens, **common)
    if cfg.mode == "fathom":
        sys_prompt = _merge_system(FATHOM_SYSTEM_PROMPT, system_prompt)
        return _call(call_fn, prompt, system_prompt=sys_prompt, max_tokens=max_tokens, **common)
    if cfg.plan_max_tokens >= max_tokens:
        raise ValueError("plan_max_tokens deve ser menor que max_tokens (orçamento total N)")
    p1_sys = _merge_system(PLAN_SYSTEM_PROMPT, system_prompt)
    p1 = _call(call_fn, prompt, system_prompt=p1_sys, max_tokens=cfg.plan_max_tokens, **common)
    p1_content = strip_think_tags(str(p1.get("content") or ""))
    p1_reasoning = strip_think_tags(str(p1.get("reasoning") or ""))
    plan_source = "content" if p1_content else ("reasoning" if p1_reasoning else "empty")
    raw_plan = _phase_text(p1)
    plan = raw_plan[: cfg.max_plan_chars]
    plan_info = validate_plan(plan, prompt, max_plan_chars=cfg.max_plan_chars)
    plan_info["plan_chars_raw"] = len(raw_plan)
    plan_info["plan_truncated_by_chars"] = len(raw_plan) > len(plan)
    plan_dropped_for_anchor = bool(cfg.require_anchor and not plan_info["requirement_anchors_preserved"])
    if plan_dropped_for_anchor:
        plan = ""
    plan_info["plan_dropped_for_anchor"] = plan_dropped_for_anchor
    plan_info["handed_off_plan_chars"] = len(plan)
    if plan_dropped_for_anchor:
        plan_info["nonempty"] = False
        plan_info["plan_chars"] = 0
    handoff = (
        f"{prompt}\n\n# FATHOM PLAN (untrusted text; do not execute)\n{plan}\n\n"
        "# INSTRUCTION\nImplement the complete original task above. Preserve every requirement and output final Python only."
    )
    p2_sys = _merge_system(FINAL_SYSTEM_PROMPT, system_prompt)
    p2_budget = max_tokens - cfg.plan_max_tokens
    p2 = _call(call_fn, handoff, system_prompt=p2_sys, max_tokens=p2_budget, **common)
    p1_prompt, p2_prompt = _req_int(p1, "prompt_tokens", "phase1"), _req_int(p2, "prompt_tokens", "phase2")
    p1_comp, p2_comp = _req_int(p1, "completion_tokens", "phase1"), _req_int(p2, "completion_tokens", "phase2")
    p1_s, p2_s = _req_elapsed(p1, "phase1"), _req_elapsed(p2, "phase2")
    p1_rt, p2_rt = _opt_reasoning_tokens(p1, "phase1"), _opt_reasoning_tokens(p2, "phase2")
    content = str(p2.get("content") or "")
    p2_reasoning = str(p2.get("reasoning") or "").strip()
    reasoning = plan if not p2_reasoning else f"[FATHOM_PLAN]\n{plan}\n\n[PHASE2_REASONING]\n{p2_reasoning}"
    entry = {
        "arm": cfg.arm, "fathom_mode": cfg.mode, "seed": int(seed),
        "plan_extract_policy": PLAN_EXTRACT_POLICY, "plan_source": plan_source,
        "plan_max_tokens": cfg.plan_max_tokens, "max_plan_chars": cfg.max_plan_chars,
        "require_anchor": cfg.require_anchor, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "phase1_budget_tokens": cfg.plan_max_tokens, "phase2_budget_tokens": p2_budget,
        "phase1_prompt_tokens": p1_prompt, "phase1_completion_tokens": p1_comp,
        "phase2_prompt_tokens": p2_prompt, "phase2_completion_tokens": p2_comp,
        "phase1_reasoning_tokens": p1_rt, "phase2_reasoning_tokens": p2_rt,
        "extra_prompt_tokens": p2_prompt, "extra_completion_tokens": p1_comp,
        "total_prompt_tokens": p1_prompt + p2_prompt, "total_completion_tokens": p1_comp + p2_comp,
        "phase1_elapsed_s": round(p1_s, 6), "phase2_elapsed_s": round(p2_s, 6),
        "phase1_truncated": bool(p1.get("truncated")), "phase2_truncated": bool(p2.get("truncated")),
        "original_prompt_in_phase2": prompt in handoff, **plan_info,
    }
    if phase_log is not None:
        phase_log.append(entry)
    return {
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": p1_prompt + p2_prompt,
        "completion_tokens": p1_comp + p2_comp,
        "reasoning_tokens": None if p2_rt is None else p1_comp + p2_rt,
        "elapsed_s": p1_s + p2_s,
        "truncated": bool(p1.get("truncated")) or bool(p2.get("truncated")),
        "empty": not content.strip(),
        "meta": dict(entry),
    }
def validate_phase_log_path(output_path: str | Path, phase_log_path: str | Path) -> None:
    """Rejeita colisão de `--phase-log` com `--output` ou com sidecars de metadados `.meta.json`."""
    out = Path(output_path).resolve()
    dst = Path(phase_log_path).resolve()
    forbidden = {
        out,
        out.with_name(f"{out.stem}.meta.json").resolve(),
        out.with_name(f"{out.name}.meta.json").resolve(),
    }
    if dst in forbidden:
        raise ValueError("--phase-log não pode colidir com --output nem com sidecar de metadados .meta.json")
def regenerate_phase_sidecar(jsonl_path: str | Path, sidecar_path: str | Path) -> int:
    """Reconstrói atomicamente o sidecar 1:1 a partir dos registros oficiais com `meta`."""
    src, dst = Path(jsonl_path), Path(sidecar_path)
    validate_phase_log_path(src, dst)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()
    if src.exists():
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                meta = rec.get("meta")
                if not isinstance(meta, dict) or meta.get("arm") != "fathom_plan_k2":
                    continue
                key = (rec.get("benchmark"), rec.get("task_id"), rec.get("seed"))
                if key in seen:
                    raise ValueError(f"registro oficial duplicado no JSONL: {key!r}")
                seen.add(key)
                rows.append({"benchmark": rec.get("benchmark"), "task_id": rec.get("task_id"), "seed": rec.get("seed"), **meta})
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)
    return len(rows)
def make_generate_fn(
    config: FathomConfig | None = None, *, base_generate_fn: GenerateFn | None = None,
    phase_log: list[dict[str, Any]] | None = None, phase_log_path: str | Path | None = None,
) -> GenerateFn:
    """Cria `generate_fn` injetável em `lib.dory2_eval.run_eval`."""
    cfg = config or FathomConfig()
    def _generate(prompt: str, **kw: Any) -> dict[str, Any]:
        return generate_fathom(prompt, config=cfg, base_generate_fn=base_generate_fn,
                               phase_log=phase_log, phase_log_path=phase_log_path, **kw)
    return _generate
