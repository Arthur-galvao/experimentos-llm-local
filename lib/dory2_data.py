"""Preparação de dataset SFT de autodestilação por profundidade para Dory2.0.

Recebe rollouts no formato JSONL padrão de resultado estendido com
``prompt``, ``content`` (resposta final) e ``reasoning`` (raciocínio sem tags),
seleciona soluções verificadas mais econômicas entre contagens de loops,
aplica deduplicação, anti-vazamento (por ``task_id`` e prompt, incluindo
arquivos de holdout), split estável ``train``/``val`` e emite JSONL de treino
padrão ``{task_id, prompt, completion}`` + manifesto com hashes SHA-256.

Formato de ``completion`` segue o ``chat_template.jinja`` oficial de
``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`` (commit
``d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be``):
- com raciocínio: ``"<think>\\n" + reasoning + "</think>" + content``
- sem raciocínio (nothink): ``"<think></think>" + content``
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from lib.dory2_completion import (
    CompletionFormatError,
    canonical_completion_parts,
    completion_parts_rejection,
    format_dory2_completion,
    validate_dory2_completion,
    THINK_CLOSE,
    THINK_OPEN,
)
from lib.dory2_router import effective_layers

SCHEMA_VERSION = "dory2.data.v1"
DORY2_MODEL_REF = (
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    "@d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
)
SelectionPolicy = Literal["min_tokens", "min_compute"]

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class BuildConfig:
    """Parâmetros do pipeline de preparação de dataset SFT."""

    train_sources: tuple[str, ...] = ()
    exclude_benchmarks: tuple[str, ...] = ()
    exclude_nothink: bool = False
    selection_policy: SelectionPolicy = "min_tokens"
    min_loops: int = 1
    max_loops: int | None = None
    max_completion_tokens: int | None = None
    val_ratio: float = 0.1
    split_seed: int = 42
    ngram_size: int = 13
    overlap_threshold: float = 0.3

    def __post_init__(self) -> None:
        if self.selection_policy not in ("min_tokens", "min_compute"):
            raise ValueError(f"selection_policy inválido: {self.selection_policy!r}")
        if self.min_loops < 1:
            raise ValueError("min_loops deve ser >= 1")
        if self.max_loops is not None and self.max_loops < self.min_loops:
            raise ValueError("max_loops deve ser >= min_loops")
        if self.max_completion_tokens is not None and self.max_completion_tokens < 1:
            raise ValueError("max_completion_tokens deve ser >= 1")
        if not (0.0 <= self.val_ratio <= 1.0):
            raise ValueError("val_ratio deve estar em [0.0, 1.0]")
        if self.ngram_size < 0:
            raise ValueError("ngram_size deve ser >= 0")
        if not (0.0 < self.overlap_threshold <= 1.0):
            raise ValueError("overlap_threshold deve estar em (0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_sources": list(self.train_sources),
            "exclude_benchmarks": list(self.exclude_benchmarks),
            "exclude_nothink": self.exclude_nothink,
            "selection_policy": self.selection_policy,
            "min_loops": self.min_loops,
            "max_loops": self.max_loops,
            "max_completion_tokens": self.max_completion_tokens,
            "val_ratio": self.val_ratio,
            "split_seed": self.split_seed,
            "ngram_size": self.ngram_size,
            "overlap_threshold": self.overlap_threshold,
        }


@dataclass(frozen=True)
class Candidate:
    """Rollout validado e pronto para seleção por tarefa."""

    task_id: str
    benchmark: str
    prompt: str
    prompt_hash: str
    completion: str
    completion_hash: str
    completion_tokens: int
    reasoning_tokens: int | None
    loops: int
    is_nothink: bool
    elapsed_s: float
    seed: int
    arm: str
    model: str
    kv_mode: str


@dataclass
class HoldoutIndex:
    """Índice de tarefas e prompts de holdout para bloqueio de vazamento."""

    task_ids: set[str] = field(default_factory=set)
    prompt_hashes: set[str] = field(default_factory=set)
    ngram_size: int = 13
    _ngram_to_docs: dict[tuple[str, ...], set[int]] = field(
        default_factory=lambda: defaultdict(set)
    )
    _doc_count: int = 0

    def add_task_id(self, task_id: str) -> None:
        tid = task_id.strip()
        if tid:
            self.task_ids.add(tid)

    def add_prompt(self, prompt: str) -> None:
        if not prompt or not prompt.strip():
            return
        self.prompt_hashes.add(prompt_digest(prompt))
        if self.ngram_size > 0:
            grams = extract_ngrams(prompt, self.ngram_size)
            if grams:
                doc_id = self._doc_count
                self._doc_count += 1
                for g in grams:
                    self._ngram_to_docs[g].add(doc_id)

    def check_leak(
        self,
        task_id: str,
        prompt: str,
        prompt_hash: str,
        overlap_threshold: float,
    ) -> str | None:
        """Retorna o motivo do vazamento ou ``None`` se limpo."""
        if task_id.strip() in self.task_ids:
            return "holdout_task_id"
        if prompt_hash in self.prompt_hashes:
            return "holdout_prompt_exact"
        if self.ngram_size > 0 and self._doc_count > 0:
            grams = extract_ngrams(prompt, self.ngram_size)
            if grams:
                hits: Counter[int] = Counter()
                for g in grams:
                    docs = self._ngram_to_docs.get(g)
                    if docs:
                        for doc_id in docs:
                            hits[doc_id] += 1
                if hits:
                    max_overlap = max(hits.values()) / len(grams)
                    if max_overlap >= overlap_threshold:
                        return "holdout_prompt_ngram"
        return None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def normalize_text(text: str) -> str:
    """Normaliza texto para deduplicação e comparação exata de prompts."""
    return _WS_RE.sub(" ", text.strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_digest(prompt: str) -> str:
    return sha256_text(normalize_text(prompt))


def sha256_file(path: Path) -> tuple[str, int, int]:
    """Retorna ``(sha256_hex, num_bytes, num_lines)`` de um arquivo."""
    h = hashlib.sha256()
    num_bytes = 0
    num_lines = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
            num_bytes += len(chunk)
            num_lines += chunk.count(b"\n")
    return h.hexdigest(), num_bytes, num_lines


def extract_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """Extrai conjunto de n-gramas de palavras alfanuméricas minúsculas."""
    if n <= 0:
        return set()
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def stable_split(stable_key: str, val_ratio: float, split_seed: int) -> Literal["train", "val"]:
    """Atribuição determinística e estável de ``train``/``val`` por hash SHA-256."""
    if val_ratio <= 0.0:
        return "train"
    if val_ratio >= 1.0:
        return "val"
    digest = hashlib.sha256(f"{split_seed}:{stable_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "val" if bucket < val_ratio else "train"


def load_tasks_map(paths: Iterable[Path]) -> dict[str, str]:
    """Carrega mapa ``task_id -> prompt`` de arquivos JSONL de tarefas."""
    tasks: dict[str, str] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    continue
                tid = obj.get("task_id")
                prompt = obj.get("prompt")
                if isinstance(tid, str) and tid.strip() and isinstance(prompt, str) and prompt.strip():
                    tasks[tid.strip()] = prompt
    return tasks


def load_holdout_index(
    paths: Iterable[Path],
    ngram_size: int = 13,
    extra_task_ids: Iterable[str] = (),
    extra_prompts: Iterable[str] = (),
) -> HoldoutIndex:
    """Carrega holdout a partir de JSONL (tarefas/resultados/treino) ou TXT (um task_id por linha)."""
    index = HoldoutIndex(ngram_size=ngram_size)
    for tid in extra_task_ids:
        index.add_task_id(tid)
    for prompt in extra_prompts:
        index.add_prompt(prompt)

    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw or raw.startswith("#"):
                    continue
                if raw.startswith("{"):
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        index.add_task_id(raw)
                        continue
                    if isinstance(obj, dict):
                        tid = obj.get("task_id")
                        if isinstance(tid, str):
                            index.add_task_id(tid)
                        prompt = obj.get("prompt")
                        if isinstance(prompt, str):
                            index.add_prompt(prompt)
                else:
                    index.add_task_id(raw)
    return index


def validate_rollout(
    row: dict[str, Any],
    config: BuildConfig,
    holdout: HoldoutIndex,
    tasks_map: dict[str, str] | None = None,
) -> tuple[Candidate | None, str | None]:
    """Valida um registro de rollout e retorna ``(Candidate, None)`` ou ``(None, motivo)``."""
    task_id = row.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        return None, "invalid_schema"
    task_id = task_id.strip()

    benchmark = row.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        return None, "invalid_schema"
    benchmark = benchmark.strip()

    if config.train_sources and benchmark not in config.train_sources:
        return None, "non_train_source"
    if config.exclude_benchmarks and benchmark in config.exclude_benchmarks:
        return None, "excluded_benchmark"

    passed = row.get("passed")
    if passed is not True:
        return None, "not_passed"

    truncated = row.get("truncated")
    if truncated is True:
        return None, "truncated"
    if not isinstance(truncated, bool):
        return None, "invalid_schema"

    empty = row.get("empty")
    if empty is True:
        return None, "empty"
    if not isinstance(empty, bool):
        return None, "invalid_schema"

    loops = row.get("loops")
    if not _is_strict_int(loops) or not 1 <= loops <= 4:
        return None, "invalid_schema"
    if loops < config.min_loops or (config.max_loops is not None and loops > config.max_loops):
        return None, "loops_out_of_range"

    completion_tokens = row.get("completion_tokens")
    if not _is_strict_int(completion_tokens) or completion_tokens <= 0:
        return None, "invalid_schema"
    if (
        config.max_completion_tokens is not None
        and completion_tokens > config.max_completion_tokens
    ):
        return None, "max_completion_tokens"

    reasoning_tokens = row.get("reasoning_tokens")
    if reasoning_tokens is not None and (
        not _is_strict_int(reasoning_tokens) or reasoning_tokens < 0
    ):
        return None, "invalid_schema"

    elapsed_s = row.get("elapsed_s", 0.0)
    if not _is_strict_number(elapsed_s) or elapsed_s < 0:
        return None, "invalid_schema"

    seed = row.get("seed", 0)
    if not _is_strict_int(seed):
        return None, "invalid_schema"

    arm = row.get("arm", "")
    model = row.get("model", "")
    kv_mode = row.get("kv_mode", "")
    if not (isinstance(arm, str) and isinstance(model, str) and isinstance(kv_mode, str)):
        return None, "invalid_schema"

    prompt = row.get("prompt")
    if (not isinstance(prompt, str) or not prompt.strip()) and tasks_map is not None:
        prompt = tasks_map.get(task_id)
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "invalid_schema"

    content = row.get("content")
    if not isinstance(content, str) or not content.strip():
        return None, "empty"

    reasoning = row.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        return None, "invalid_schema"

    parts_rejection = completion_parts_rejection(reasoning, content)
    if parts_rejection is not None:
        return None, parts_rejection

    canonical_reasoning, canonical_content = canonical_completion_parts(reasoning, content)
    supplied_completion = row.get("completion")
    if supplied_completion not in (None, ""):
        if not isinstance(supplied_completion, str):
            return None, "invalid_schema"
        try:
            validate_dory2_completion(
                supplied_completion,
                reasoning=canonical_reasoning,
                content=canonical_content,
            )
        except CompletionFormatError as exc:
            return None, exc.reason

    is_nothink = reasoning is None or not reasoning.strip()
    if config.exclude_nothink and is_nothink:
        return None, "nothink_excluded"

    p_hash = prompt_digest(prompt)
    leak_reason = holdout.check_leak(
        task_id=task_id,
        prompt=prompt,
        prompt_hash=p_hash,
        overlap_threshold=config.overlap_threshold,
    )
    if leak_reason is not None:
        return None, leak_reason

    completion = format_dory2_completion(canonical_reasoning, canonical_content)
    c_hash = sha256_text(completion)

    return (
        Candidate(
            task_id=task_id,
            benchmark=benchmark,
            prompt=prompt,
            prompt_hash=p_hash,
            completion=completion,
            completion_hash=c_hash,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            loops=loops,
            is_nothink=is_nothink,
            elapsed_s=float(elapsed_s),
            seed=seed,
            arm=arm,
            model=model,
            kv_mode=kv_mode,
        ),
        None,
    )


def candidate_rank_key(cand: Candidate, policy: SelectionPolicy) -> tuple[Any, ...]:
    """Chave de ordenação determinística: menor valor vence."""
    eff_reasoning = (
        0
        if cand.is_nothink
        else (
            cand.reasoning_tokens
            if cand.reasoning_tokens is not None
            else cand.completion_tokens
        )
    )
    primary = (
        cand.completion_tokens * effective_layers(cand.loops)
        if policy == "min_compute"
        else cand.completion_tokens
    )
    return (
        primary,
        cand.completion_tokens,
        eff_reasoning,
        cand.loops,
        cand.elapsed_s,
        cand.seed,
        cand.arm,
        cand.completion_hash,
    )


def _records_digest(records: list[dict[str, str]]) -> str:
    h = hashlib.sha256()
    for rec in records:
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _write_train_jsonl(path: Path, candidates: list[Candidate]) -> tuple[dict[str, Any], str]:
    records = [
        {"task_id": c.task_id, "prompt": c.prompt, "completion": c.completion}
        for c in candidates
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    digest, num_bytes, _ = sha256_file(path)
    return (
        {
            "path": str(path),
            "sha256": digest,
            "bytes": num_bytes,
            "count": len(records),
        },
        _records_digest(records),
    )


def build_sft_dataset(
    rollout_paths: Iterable[Path],
    out_dir: Path,
    config: BuildConfig | None = None,
    holdout_paths: Iterable[Path] = (),
    tasks_paths: Iterable[Path] = (),
    extra_holdout_task_ids: Iterable[str] = (),
    extra_holdout_prompts: Iterable[str] = (),
) -> dict[str, Any]:
    """Executa pipeline completo e escreve ``train.jsonl``, ``val.jsonl`` e ``manifest.json``."""
    cfg = config or BuildConfig()
    rollout_list = [Path(p) for p in rollout_paths]
    holdout_list = [Path(p) for p in holdout_paths]
    tasks_list = [Path(p) for p in tasks_paths]

    if not rollout_list:
        raise ValueError("Pelo menos um arquivo de rollouts JSONL deve ser informado")

    tasks_map = load_tasks_map(tasks_list) if tasks_list else None
    holdout = load_holdout_index(
        holdout_list,
        ngram_size=cfg.ngram_size,
        extra_task_ids=extra_holdout_task_ids,
        extra_prompts=extra_holdout_prompts,
    )

    input_manifest: dict[str, list[dict[str, Any]]] = {
        "rollouts": [],
        "holdouts": [],
        "tasks": [],
    }
    for key, paths in (
        ("rollouts", rollout_list),
        ("holdouts", holdout_list),
        ("tasks", tasks_list),
    ):
        for p in paths:
            digest, nbytes, nlines = sha256_file(p)
            input_manifest[key].append(
                {"path": str(p), "sha256": digest, "bytes": nbytes, "lines": nlines}
            )

    total_rows = 0
    rejected: Counter[str] = Counter()
    by_task: dict[str, list[Candidate]] = defaultdict(list)

    for path in rollout_list:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                total_rows += 1
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    rejected["parse_error"] += 1
                    continue
                if not isinstance(row, dict):
                    rejected["invalid_schema"] += 1
                    continue

                cand, reason = validate_rollout(row, cfg, holdout, tasks_map=tasks_map)
                if reason is not None or cand is None:
                    rejected[reason or "invalid_schema"] += 1
                    continue
                by_task[cand.task_id].append(cand)

    valid_candidates = sum(len(v) for v in by_task.values())

    # 1) Seleção da solução verificada mais econômica por task_id
    per_task_best: list[tuple[Candidate, int]] = []
    for task_id in sorted(by_task):
        cands = by_task[task_id]
        best = min(cands, key=lambda c: candidate_rank_key(c, cfg.selection_policy))
        worst_tokens = max(c.completion_tokens for c in cands)
        per_task_best.append((best, worst_tokens))

    # 2) Deduplicação por prompt normalizado (mantém a solução mais econômica entre task_ids colidentes)
    by_prompt: dict[str, list[tuple[Candidate, int]]] = defaultdict(list)
    for item in per_task_best:
        by_prompt[item[0].prompt_hash].append(item)

    selected_items: list[tuple[Candidate, int]] = []
    dedup_prompt_dropped = 0
    for p_hash in sorted(by_prompt):
        group = by_prompt[p_hash]
        if len(group) > 1:
            dedup_prompt_dropped += len(group) - 1
        best_cand = min(
            (g[0] for g in group),
            key=lambda c: (candidate_rank_key(c, cfg.selection_policy), c.task_id),
        )
        worst_tokens = max(g[1] for g in group)
        selected_items.append((best_cand, worst_tokens))

    selected_items.sort(key=lambda item: item[0].task_id)
    selected = [item[0] for item in selected_items]

    # 3) Split estável train/val por prompt_hash (garante zero vazamento de prompt entre splits)
    train_cands: list[Candidate] = []
    val_cands: list[Candidate] = []
    for cand in selected:
        bucket = stable_split(cand.prompt_hash, cfg.val_ratio, cfg.split_seed)
        if bucket == "val":
            val_cands.append(cand)
        else:
            train_cands.append(cand)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_info, train_rec_hash = _write_train_jsonl(out_dir / "train.jsonl", train_cands)
    val_info, val_rec_hash = _write_train_jsonl(out_dir / "val.jsonl", val_cands)

    # Estatísticas de autodestilação por profundidade
    selected_by_loops = Counter(str(c.loops) for c in selected)
    selected_by_benchmark = Counter(c.benchmark for c in selected)
    selected_nothink_count = sum(1 for c in selected if c.is_nothink)

    mean_sel_tokens: float | None = None
    mean_max_tokens: float | None = None
    token_savings_pct: float | None = None
    if selected_items:
        sel_sum = sum(c.completion_tokens for c, _ in selected_items)
        max_sum = sum(w for _, w in selected_items)
        mean_sel_tokens = round(sel_sum / len(selected_items), 2)
        mean_max_tokens = round(max_sum / len(selected_items), 2)
        if max_sum > 0:
            token_savings_pct = round(100.0 * (1.0 - sel_sum / max_sum), 2)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_reference": DORY2_MODEL_REF,
        "config": cfg.to_dict(),
        "inputs": input_manifest,
        "outputs": {
            "train": train_info,
            "val": val_info,
        },
        "content_hashes": {
            "train_records_sha256": train_rec_hash,
            "val_records_sha256": val_rec_hash,
        },
        "counts": {
            "total_rows": total_rows,
            "valid_candidates": valid_candidates,
            "rejected_total": sum(rejected.values()),
            "rejected_by_reason": dict(sorted(rejected.items())),
            "unique_tasks_after_selection": len(per_task_best),
            "dedup_prompt_dropped": dedup_prompt_dropped,
            "selected_total": len(selected),
            "train_count": len(train_cands),
            "val_count": len(val_cands),
            "holdout_task_ids": len(holdout.task_ids),
            "holdout_prompts": len(holdout.prompt_hashes),
        },
        "depth_distillation_stats": {
            "selected_by_loops": dict(sorted(selected_by_loops.items(), key=lambda kv: int(kv[0]))),
            "selected_by_benchmark": dict(sorted(selected_by_benchmark.items())),
            "selected_nothink_count": selected_nothink_count,
            "mean_selected_completion_tokens": mean_sel_tokens,
            "mean_max_candidate_completion_tokens": mean_max_tokens,
            "token_savings_pct": token_savings_pct,
        },
    }

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    return manifest
