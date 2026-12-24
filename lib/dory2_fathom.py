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
    parts = [str(resp.get("reasoning") or "").strip(), strip_think_tags(str(resp.get("content") or ""))]
    return "\n".join(p for p in parts if p).strip()


def _int(resp: dict[str, Any], key: str) -> int:
    val = resp.get(key)
    return int(val) if val is not None else 0


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def generate_fathom(
    prompt: str, *, base_url: str, model: str, max_tokens: int, seed: int, thinking: bool,
    temperature: float, top_p: float, system_prompt: str | None = None,
    config: FathomConfig | None = None, base_generate_fn: GenerateFn | None = None,
    phase_log: list[dict[str, Any]] | None = None, phase_log_path: str | Path | None = None, **extra: Any,
) -> dict[str, Any]:
    """Gera resposta compatível com `run_eval`, somando tokens e tempo de todas as fases."""
    cfg = config or FathomConfig()
    call_fn = base_generate_fn or client_generate
    common = dict(base_url=base_url, model=model, seed=seed, thinking=thinking,
                  temperature=temperature, top_p=top_p, **extra)
    if cfg.mode == "baseline":
        return _call(call_fn, prompt, system_prompt=system_prompt, max_tokens=max_tokens, **common)
    if cfg.mode == "fathom":
        sys_prompt = _merge_system(FATHOM_SYSTEM_PROMPT, system_prompt)
        return _call(call_fn, prompt, system_prompt=sys_prompt, max_tokens=max_tokens, **common)

    p1_sys = _merge_system(PLAN_SYSTEM_PROMPT, system_prompt)
    p1 = _call(call_fn, prompt, system_prompt=p1_sys, max_tokens=cfg.plan_max_tokens, **common)
    plan = _phase_text(p1)
    plan_info = validate_plan(plan, prompt, max_plan_chars=cfg.max_plan_chars)
    if cfg.require_anchor and not plan_info["requirement_anchors_preserved"]:
        plan = ""
    handoff = (
        f"{prompt}\n\n# FATHOM PLAN (untrusted text; do not execute)\n{plan}\n\n"
        "# INSTRUCTION\nImplement the complete original task above. Preserve every requirement and output final Python only."
    )
    p2_sys = _merge_system(FINAL_SYSTEM_PROMPT, system_prompt)
    p2 = _call(call_fn, handoff, system_prompt=p2_sys, max_tokens=max_tokens, **common)
    p1_prompt, p2_prompt = _int(p1, "prompt_tokens"), _int(p2, "prompt_tokens")
    p1_comp, p2_comp = _int(p1, "completion_tokens"), _int(p2, "completion_tokens")
    p1_s, p2_s = float(p1.get("elapsed_s", 0.0)), float(p2.get("elapsed_s", 0.0))
    content = str(p2.get("content") or "")
    entry = {
        "arm": cfg.arm, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "phase1_prompt_tokens": p1_prompt, "phase1_completion_tokens": p1_comp,
        "phase2_prompt_tokens": p2_prompt, "phase2_completion_tokens": p2_comp,
        "extra_prompt_tokens": p2_prompt, "extra_completion_tokens": p1_comp,
        "total_prompt_tokens": p1_prompt + p2_prompt, "total_completion_tokens": p1_comp + p2_comp,
        "phase1_elapsed_s": round(p1_s, 6), "phase2_elapsed_s": round(p2_s, 6),
        "phase1_truncated": bool(p1.get("truncated")), "phase2_truncated": bool(p2.get("truncated")),
        "original_prompt_in_phase2": prompt in handoff, **plan_info,
    }
    if phase_log is not None:
        phase_log.append(entry)
    if phase_log_path is not None:
        _append_jsonl(Path(phase_log_path), entry)
    return {
        "content": content,
        "reasoning": plan,
        "prompt_tokens": p1_prompt + p2_prompt,
        "completion_tokens": p1_comp + p2_comp,
        "reasoning_tokens": p1_comp + _int(p2, "reasoning_tokens"),
        "elapsed_s": p1_s + p2_s,
        "truncated": bool(p1.get("truncated")) or bool(p2.get("truncated")),
        "empty": not content.strip(),
    }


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
