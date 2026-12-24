"""Think-Guard 16 e prompt F3 telegrafico via endpoints nativos do llama.cpp."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from lib.dory2_client import split_reasoning_and_content

THINK_CLOSE = "</think>"
DEFAULT_MIN_THINK_TOKENS = 16
DEFAULT_NATIVE_URL = "http://127.0.0.1:8080"
SYSTEM_PROMPT_MODES = ("none", "f3_telegraphic")

F3_TELEGRAPHIC_SYSTEM_PROMPT = (
    "Reason only inside <think>...</think>. Ultra-concise telegraphic symbolic form only: "
    "SPEC: / INV: / ALGO: / EDGE:. No English filler, no hesitation prose. "
    "Use -> => and math/code shorthand. Then output clean Python code only after </think>."
)

ARMS: dict[str, tuple[int, str]] = {
    "control_k2": (0, "none"),
    "guard16_k2": (DEFAULT_MIN_THINK_TOKENS, "none"),
    "f3_k2": (0, "f3_telegraphic"),
    "guard16_f3_k2": (DEFAULT_MIN_THINK_TOKENS, "f3_telegraphic"),
}

PostFn = Callable[[str, dict[str, Any], float], dict[str, Any]]


class GuardError(RuntimeError):
    """Erro de protocolo ou infraestrutura ao falar com llama-server nativo."""


@dataclass(frozen=True)
class GuardConfig:
    min_think_tokens: int = DEFAULT_MIN_THINK_TOKENS
    system_prompt_mode: str = "none"
    think_close_text: str = THINK_CLOSE
    think_close_id: int | None = None
    timeout_s: float = 300.0
    cache_prompt: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.min_think_tokens, bool) or self.min_think_tokens < 0:
            raise ValueError(f"min_think_tokens deve ser int >= 0, recebido {self.min_think_tokens!r}")
        if self.system_prompt_mode not in SYSTEM_PROMPT_MODES:
            raise ValueError(f"system_prompt_mode invalido: {self.system_prompt_mode!r}")
        if self.think_close_id is not None and (isinstance(self.think_close_id, bool) or self.think_close_id < 0):
            raise ValueError(f"think_close_id invalido: {self.think_close_id!r}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s deve ser > 0, recebido {self.timeout_s!r}")


def normalize_native_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("base_url nao pode ser vazio")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/completion", "/v1"):
        if url.endswith(suffix):
            return url[: -len(suffix)].rstrip("/")
    return url


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        raise GuardError(f"Falha em {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise GuardError(f"Resposta inesperada de {url}: esperado objeto JSON")
    return data


def _build_messages(prompt: str, system_prompt: str | None, mode: str) -> list[dict[str, str]]:
    sys_parts = [F3_TELEGRAPHIC_SYSTEM_PROMPT] if mode == "f3_telegraphic" else []
    if system_prompt and system_prompt.strip():
        sys_parts.append(system_prompt.strip())
    msgs = [{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _resolve_close_id(root: str, cfg: GuardConfig, post: PostFn, cache: dict[str, int]) -> int:
    if cfg.think_close_id is not None:
        return cfg.think_close_id
    key = f"{root}|{cfg.think_close_text}"
    if key in cache:
        return cache[key]
    tok = post(f"{root}/tokenize", {"content": cfg.think_close_text, "add_special": False, "parse_special": True}, cfg.timeout_s)
    ids = tok.get("tokens")
    if not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], int):
        raise GuardError(f"Esperado exatamente 1 token para {cfg.think_close_text!r}, obtido: {ids!r}")
    cache[key] = ids[0]
    return ids[0]


def _classify_stop(resp: dict[str, Any], n_tokens: int, n_predict: int) -> tuple[str, bool, bool]:
    st = str(resp.get("stop_type") or "").lower()
    eos = bool(resp.get("stopped_eos")) or st == "eos"
    word = bool(resp.get("stopped_word")) or st == "word"
    lim = bool(resp.get("stopped_limit")) or st == "limit" or (not (eos or word) and n_tokens >= n_predict)
    label = "eos" if eos else ("word" if word else ("limit" if lim else (st or "unknown")))
    return label, (eos or word), (lim and not (eos or word))


def _run_completion(
    root: str, prompt_ids: list[int], *, n_predict: int, temperature: float, top_p: float,
    seed: int, logit_bias: list[list[Any]] | None, cache_prompt: bool, timeout_s: float, post: PostFn,
) -> tuple[str, list[int], str, bool, bool, float]:
    payload: dict[str, Any] = {
        "prompt": prompt_ids, "n_predict": n_predict, "temperature": temperature,
        "top_p": top_p, "seed": seed, "return_tokens": True, "cache_prompt": cache_prompt,
    }
    if logit_bias:
        payload["logit_bias"] = logit_bias
    t0 = time.monotonic()
    resp = post(f"{root}/completion", payload, timeout_s)
    dt = time.monotonic() - t0
    raw_tokens = resp.get("tokens")
    if not isinstance(raw_tokens, list) or not all(isinstance(t, int) for t in raw_tokens):
        raise GuardError("`/completion` nao retornou lista inteira em `tokens`")
    label, hit_eos, hit_lim = _classify_stop(resp, len(raw_tokens), n_predict)
    return str(resp.get("content") or ""), raw_tokens, label, hit_eos, hit_lim, dt


def _count_reasoning_tokens(gen_ids: list[int], close_id: int | None, raw_text: str, thinking: bool) -> int | None:
    if not gen_ids:
        return 0
    if close_id is not None and close_id in gen_ids:
        return gen_ids.index(close_id) + 1
    if thinking and THINK_CLOSE not in raw_text:
        return len(gen_ids)
    return 0 if thinking else None


def generate_guarded(
    prompt: str, *, base_url: str = DEFAULT_NATIVE_URL, model: str = "dory", max_tokens: int = 4096,
    seed: int = 42, thinking: bool = True, temperature: float = 1.0, top_p: float = 0.95,
    system_prompt: str | None = None, guard_config: GuardConfig | None = None,
    post_fn: PostFn | None = None, close_id_cache: dict[str, int] | None = None,
    phase_log: list[dict[str, Any]] | None = None, phase_log_path: str | Path | None = None, **_: Any,
) -> dict[str, Any]:
    """Executa geracao nativa llama.cpp (1 fase no controle ou 2 fases com Think-Guard)."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens deve ser > 0, recebido {max_tokens!r}")
    cfg = guard_config or GuardConfig()
    post = post_fn or _http_post_json
    cache = close_id_cache if close_id_cache is not None else {}
    root = normalize_native_url(base_url)

    t_total = time.monotonic()
    tpl_payload: dict[str, Any] = {"messages": _build_messages(prompt, system_prompt, cfg.system_prompt_mode)}
    if not thinking:
        tpl_payload["chat_template_kwargs"] = {"enable_thinking": False}
    rendered = post(f"{root}/apply-template", tpl_payload, cfg.timeout_s).get("prompt")
    if not isinstance(rendered, str) or not rendered:
        raise GuardError("`/apply-template` nao retornou string nao-vazia em `prompt`")

    prefix_ids = post(
        f"{root}/tokenize",
        {"content": rendered, "add_special": True, "parse_special": True, "with_pieces": False},
        cfg.timeout_s,
    ).get("tokens")
    if not isinstance(prefix_ids, list) or not all(isinstance(t, int) for t in prefix_ids):
        raise GuardError("`/tokenize` nao retornou lista inteira em `tokens`")

    min_think = cfg.min_think_tokens if thinking else 0
    close_id = _resolve_close_id(root, cfg, post, cache) if (min_think > 0 or thinking) else None
    common = dict(temperature=temperature, top_p=top_p, seed=seed, cache_prompt=cfg.cache_prompt, timeout_s=cfg.timeout_s, post=post)

    if min_think == 0:
        p1_txt, p1_ids, p1_stop, p1_eos, p1_lim, p1_dt = _run_completion(root, prefix_ids, n_predict=max_tokens, logit_bias=None, **common)
        p2_txt, p2_ids, p2_stop, p2_dt, truncated = "", [], "skipped", 0.0, (p1_lim and not p1_eos)
    else:
        p1_txt, p1_ids, p1_stop, p1_eos, p1_lim, p1_dt = _run_completion(
            root, prefix_ids, n_predict=min(min_think, max_tokens), logit_bias=[[close_id, False]], **common
        )
        rem = max_tokens - len(p1_ids)
        if p1_eos or rem <= 0:
            p2_txt, p2_ids, p2_stop, p2_dt = "", [], "skipped", 0.0
            truncated = (not p1_eos) and (rem <= 0 or p1_lim)
        else:
            p2_txt, p2_ids, p2_stop, p2_eos, p2_lim, p2_dt = _run_completion(
                root, prefix_ids + p1_ids, n_predict=rem, logit_bias=None, **common
            )
            truncated = p2_lim and not p2_eos

    elapsed_s = time.monotonic() - t_total
    raw_text, gen_ids = p1_txt + p2_txt, p1_ids + p2_ids
    parse_text = f"<think>{raw_text}" if (rendered.rstrip().endswith("<think>") and "<think>" not in raw_text) else raw_text
    content, reasoning = split_reasoning_and_content(parse_text)
    reasoning_tokens = _count_reasoning_tokens(gen_ids, close_id, raw_text, thinking)
    empty = not content.strip()

    entry = {
        "model": model, "min_think_tokens": min_think, "system_prompt_mode": cfg.system_prompt_mode,
        "prompt_tokens": len(prefix_ids), "phase1_tokens": len(p1_ids), "phase1_elapsed_s": round(p1_dt, 4),
        "phase1_stop": p1_stop, "eos_in_phase1": p1_eos, "phase2_tokens": len(p2_ids),
        "phase2_elapsed_s": round(p2_dt, 4), "phase2_stop": p2_stop, "completion_tokens": len(gen_ids),
        "reasoning_tokens": reasoning_tokens, "elapsed_s": round(elapsed_s, 4), "truncated": truncated, "empty": empty,
    }
    if phase_log is not None:
        phase_log.append(entry)
    if phase_log_path is not None:
        p = Path(phase_log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "content": content, "reasoning": reasoning, "prompt_tokens": len(prefix_ids),
        "completion_tokens": len(gen_ids), "reasoning_tokens": reasoning_tokens,
        "elapsed_s": elapsed_s, "truncated": truncated, "empty": empty,
    }


def make_generate_fn(
    guard_config: GuardConfig | None = None, *, post_fn: PostFn | None = None,
    phase_log: list[dict[str, Any]] | None = None, phase_log_path: str | Path | None = None,
) -> Callable[..., dict[str, Any]]:
    """Cria `generate_fn` pronta para injetar em `lib.dory2_eval.run_eval`."""
    cfg = guard_config or GuardConfig()
    cache: dict[str, int] = {}
    return lambda prompt, **kw: generate_guarded(
        prompt, guard_config=cfg, post_fn=post_fn, close_id_cache=cache,
        phase_log=phase_log, phase_log_path=phase_log_path, **kw,
    )
