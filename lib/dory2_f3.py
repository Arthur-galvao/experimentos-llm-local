"""F3 básico para Dory2.0: compactação estrutural/DSL de `<think>`, auditoria de custo e controle pareado.

Reutiliza `lib.f3_dsl` (parser/validador F3-v1), `scripts.build_f3_structural_sft.Pruner`
e `lib.dory2_data` (formato oficial `<think>...</think>` e hashes SHA-256).
Preserva `prompt` e código/resposta final byte-a-byte; compacta apenas `<think>`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from lib.dory2_data import (
    DORY2_MODEL_REF,
    THINK_CLOSE,
    THINK_OPEN,
    format_dory2_completion,
    sha256_file,
)
from lib.f3_dsl import (
    SECTION_KEYS,
    _SYMBOL_OPS,
    _WORD_OPS,
    parse_f3_cot,
    validate_f3_trace,
)
from scripts.build_f3_structural_sft import Pruner, dist_stats

DORY2_REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_REVISION = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
CANONICAL_MARKERS = ("spec:", "goal:", "inv:", "ALGO:", "edge:", "CASE:", "chk:", "step:")

_PROXY_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_PHRASE_WORD_RE = re.compile(r"[a-z0-9_]+")
_THINK_SPAN_RE = re.compile(r"^<think>(.*?)</think>(.*)$", re.DOTALL)


class ProxyTokenizer:
    """Contador determinístico leve (stdlib) para modo CPU/offline sem `tokenizer.json`."""

    def encode(self, text: str, add_special_tokens: bool = False) -> SimpleNamespace:
        _ = add_special_tokens
        return SimpleNamespace(ids=_PROXY_TOK_RE.findall(text or ""))


def load_dory2_tokenizer(tokenizer_spec: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Carrega tokenizer oficial fixado do Dory2.0 (sem pesos) ou fallback proxy CPU.

    `tokenizer_spec`:
    - `None` ou `"proxy"`: usa `ProxyTokenizer` (zero rede, stdlib).
    - caminho local para `tokenizer.json`: carrega via `tokenizers.Tokenizer.from_file`.
    - `"dory2-official"`: carrega `tokenizer.json` do cache HF ou baixa apenas `tokenizer.json`
      no commit fixado `DORY2_REVISION` (nunca baixa pesos).
    """
    if not tokenizer_spec or tokenizer_spec == "proxy":
        return ProxyTokenizer(), {"mode": "proxy_regex", "source": "stdlib_regex", "revision": None}

    spec_path = Path(tokenizer_spec)
    if tokenizer_spec != "dory2-official" and not spec_path.is_file():
        raise ValueError(f"--tokenizer inválido ou arquivo não encontrado: {tokenizer_spec!r}")

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Pacote `tokenizers` ausente para carregar tokenizer real; use --tokenizer proxy ou instale `tokenizers`."
        ) from exc

    if spec_path.is_file():
        return Tokenizer.from_file(str(spec_path)), {
            "mode": "local_tokenizer_json",
            "source": str(spec_path),
            "revision": None,
        }

    cache_path = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
        / "snapshots"
        / DORY2_REVISION
        / "tokenizer.json"
    )
    if cache_path.is_file():
        return Tokenizer.from_file(str(cache_path)), {
            "mode": "dory2_official",
            "source": str(cache_path),
            "revision": DORY2_REVISION,
        }
    try:
        from huggingface_hub import hf_hub_download

        dl_path = hf_hub_download(
            repo_id=DORY2_REPO_ID,
            filename="tokenizer.json",
            revision=DORY2_REVISION,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Falha ao obter tokenizer.json oficial ({DORY2_MODEL_REF}): {type(exc).__name__}: {exc}"
        ) from exc
    return Tokenizer.from_file(str(dl_path)), {
        "mode": "dory2_official",
        "source": str(dl_path),
        "revision": DORY2_REVISION,
    }


def split_completion(completion: str) -> tuple[str, str]:
    """Separa `(reasoning, content)` de `completion` no formato `<think>...</think>content`."""
    m = _THINK_SPAN_RE.match(completion)
    if not m:
        raise ValueError("completion deve iniciar com bloco `<think>...</think>`")
    reasoning, content = m.group(1), m.group(2)
    if reasoning.startswith("\n"):
        reasoning = reasoning[1:]
    return reasoning, content


def _ntok(tok: Any, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids) if text else 0


def audit_dsl_costs(tok: Any) -> dict[str, Any]:
    """Audita custo em tokens dos marcadores F3 e operadores simbólicos/lexicais."""
    markers = {
        m: {"standalone": _ntok(tok, m), "newline_ctx": _ntok(tok, f"\n{m} ")}
        for m in CANONICAL_MARKERS
    }
    symbol_ops = {op: _ntok(tok, op) for op in _SYMBOL_OPS}
    word_ops = {op: _ntok(tok, op) for op in _WORD_OPS}
    return {"markers": markers, "symbol_ops": symbol_ops, "word_ops": word_ops}


def find_new_token_candidates(
    tok: Any,
    cots: Iterable[str],
    min_freq: int = 2,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Lista candidatos a novos tokens (marcadores/operadores DSL e bigramas/trigramas de CoT)."""
    freq: Counter[str] = Counter()
    dsl_vocab = list(CANONICAL_MARKERS) + list(_SYMBOL_OPS)
    for cot in cots:
        if not cot:
            continue
        for item in dsl_vocab:
            n = cot.count(item)
            if n:
                freq[item] += n
        words = _PHRASE_WORD_RE.findall(cot.lower())
        for n_gram in (2, 3):
            for i in range(len(words) - n_gram + 1):
                freq[" ".join(words[i : i + n_gram])] += 1

    candidates: list[dict[str, Any]] = []
    for text, count in freq.items():
        if count < min_freq:
            continue
        tok_len = _ntok(tok, text)
        if tok_len < 2:
            continue
        candidates.append(
            {
                "text": text,
                "freq": count,
                "current_tokens": tok_len,
                "est_saved_tokens": count * (tok_len - 1),
            }
        )
    candidates.sort(key=lambda c: (-c["est_saved_tokens"], -c["freq"], c["text"]))
    return candidates[:top_k]


@dataclass(frozen=True)
class F3BuildConfig:
    target_ratio: float = 0.55
    drop_empty_cot: bool = False
    min_candidate_freq: int = 2
    top_k_candidates: int = 15
    synthetic: bool = False
    pilot_only: bool = True

    def __post_init__(self) -> None:
        if not (0.05 <= self.target_ratio <= 1.0):
            raise ValueError("target_ratio deve estar em [0.05, 1.0]")
        if self.min_candidate_freq < 1:
            raise ValueError("min_candidate_freq deve ser >= 1")
        if self.top_k_candidates < 1:
            raise ValueError("top_k_candidates deve ser >= 1")


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest, nbytes, _ = sha256_file(path)
    return {"path": str(path), "sha256": digest, "bytes": nbytes, "count": len(rows)}


def build_f3_corpus(
    in_path: Path,
    out_dir: Path,
    config: F3BuildConfig | None = None,
    tokenizer_spec: str | None = None,
) -> dict[str, Any]:
    """Gera `f3_train.jsonl`, controle pareado `control_train.jsonl` e `audit.json`."""
    cfg = config or F3BuildConfig()
    tok, tok_info = load_dory2_tokenizer(tokenizer_spec)
    pruner = Pruner(tok)

    f3_rows: list[dict[str, str]] = []
    control_rows: list[dict[str, str]] = []
    orig_cots: list[str] = []
    new_cots: list[str] = []
    orig_toks: list[int] = []
    new_toks: list[int] = []
    dsl_ok = 0
    dsl_structured = 0
    section_hits: Counter[str] = Counter()
    skipped_empty = 0

    in_path = Path(in_path)
    in_sha, in_bytes, in_lines = sha256_file(in_path)

    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            task_id = str(row["task_id"])
            prompt = str(row["prompt"])
            completion = str(row["completion"])
            reasoning, content = split_completion(completion)

            if not reasoning.strip():
                if cfg.drop_empty_cot:
                    skipped_empty += 1
                    continue
                compacted = ""
            else:
                compacted = pruner.prune(reasoning, content, cfg.target_ratio)

            f3_completion = format_dory2_completion(compacted, content)
            # Invariante: resposta/código pós-</think> e prompt permanecem bit-idênticos
            _, check_content = split_completion(f3_completion)
            if check_content != content:
                raise AssertionError(f"Conteúdo alterado em {task_id}")

            control_rows.append({"task_id": task_id, "prompt": prompt, "completion": completion})
            f3_rows.append({"task_id": task_id, "prompt": prompt, "completion": f3_completion})

            orig_cots.append(reasoning)
            new_cots.append(compacted)
            orig_toks.append(_ntok(tok, reasoning))
            new_toks.append(_ntok(tok, compacted))

            if compacted.strip():
                val = validate_f3_trace(f"{THINK_OPEN}\n{compacted}{THINK_CLOSE}", content)
                parsed = parse_f3_cot(compacted)
                if val["ok"]:
                    dsl_ok += 1
                if parsed["metrics"]["has_structure"]:
                    dsl_structured += 1
                for sec in parsed["metrics"]["sections_present"]:
                    section_hits[sec] += 1

    out_dir = Path(out_dir)
    f3_info = _write_jsonl(out_dir / "f3_train.jsonl", f3_rows)
    ctrl_info = _write_jsonl(out_dir / "control_train.jsonl", control_rows)

    orig_total = sum(orig_toks)
    new_total = sum(new_toks)
    savings_pct = round(100.0 * (1.0 - new_total / orig_total), 2) if orig_total > 0 else 0.0
    non_empty_n = sum(1 for c in new_cots if c.strip())

    audit: dict[str, Any] = {
        "schema_version": "dory2.f3.v1",
        "synthetic": cfg.synthetic,
        "pilot_only": cfg.pilot_only,
        "model_reference": DORY2_MODEL_REF,
        "tokenizer": tok_info,
        "config": {
            "target_ratio": cfg.target_ratio,
            "drop_empty_cot": cfg.drop_empty_cot,
            "min_candidate_freq": cfg.min_candidate_freq,
            "top_k_candidates": cfg.top_k_candidates,
        },
        "input": {"path": str(in_path), "sha256": in_sha, "bytes": in_bytes, "lines": in_lines},
        "outputs": {"f3_train": f3_info, "control_train": ctrl_info},
        "paired_control_verified": [r["task_id"] for r in f3_rows] == [r["task_id"] for r in control_rows],
        "counts": {
            "paired_examples": len(f3_rows),
            "non_empty_think": non_empty_n,
            "empty_think_kept": len(f3_rows) - non_empty_n,
            "empty_think_dropped": skipped_empty,
            "dsl_structured": dsl_structured,
            "dsl_valid_strict": dsl_ok,
        },
        "think_tokens": {
            "control": dist_stats(orig_toks),
            "f3": dist_stats(new_toks),
            "savings_pct": savings_pct,
        },
        "pruner_counters": dict(pruner.counters),
        "verified_lexical_subs": len(pruner.verified_subs),
        "section_counts": {k: section_hits.get(k, 0) for k in SECTION_KEYS},
        "dsl_cost_audit": audit_dsl_costs(tok),
        "new_token_candidates": find_new_token_candidates(
            tok,
            new_cots,
            min_freq=cfg.min_candidate_freq,
            top_k=cfg.top_k_candidates,
        ),
    }

    audit_path = out_dir / "audit.json"
    with audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    return audit


DEMO_RECORDS: tuple[dict[str, str], ...] = (
    {
        "task_id": "demo/sum_pair",
        "prompt": "Escreva `two_sum(nums, target)` retornando os índices que somam `target`.",
        "completion": (
            "<think>\n"
            "Let's think about this problem carefully. Wait, maybe we can use two nested loops, "
            "actually a hash map is O(n) time complexity.\n\n"
            "For each element we need to check if target - x is in seen. "
            "It is important to note that we should store index after checking so we do not reuse the same index.\n\n"
            "```python\nseen = {}\nfor i, x in enumerate(nums):\n    pass\n```\n\n"
            "Edge case: negative numbers and duplicate values must work. "
            "Double-check that we return [seen[target - x], i] immediately.\n"
            "</think>def two_sum(nums, target):\n"
            "    seen = {}\n"
            "    for i, x in enumerate(nums):\n"
            "        if target - x in seen:\n"
            "            return [seen[target - x], i]\n"
            "        seen[x] = i\n"
            "    return []"
        ),
    },
    {
        "task_id": "demo/prefix_max",
        "prompt": "Escreva `max_subarray(nums)` usando Kadane.",
        "completion": (
            "<think>\n"
            "Hmm, let me think. We need to find the maximum contiguous subarray sum. "
            "The invariant is that cur holds the best sum ending at the current index.\n\n"
            "Algorithm: iterate over nums, update cur = max(x, cur + x) and best = max(best, cur). "
            "For all negative arrays we must initialize best = nums[0] instead of zero.\n\n"
            "Edge case: single element array returns nums[0]. "
            "Verify complexity is O(n) time and O(1) memory.\n"
            "</think>def max_subarray(nums):\n"
            "    best = cur = nums[0]\n"
            "    for x in nums[1:]:\n"
            "        cur = max(x, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best"
        ),
    },
    {
        "task_id": "demo/nothink_trivial",
        "prompt": "Escreva `double(n)` retornando `2 * n`.",
        "completion": "<think></think>def double(n):\n    return 2 * n",
    },
)
