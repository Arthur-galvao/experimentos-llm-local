"""Coleta de rollouts de treino do Dory2.0 sobre TACO local.

Reutiliza filtros anti-vazamento e constantes de `lib.f1a`, execução isolada em
`lib.sandbox.check_solution` e import tardio de `lib.dory2_client.generate`.

Interfaces de saída:
- Resultado JSONL (um por rollout/tarefa): schema padrão do coordenador +
  `prompt`, `content`, `reasoning` e `completion` (com `<think>...</think>`).
- Treino JSONL opcional (`--sft-output`): `{task_id, prompt, completion}`
  filtrado apenas para rollouts aprovados no sandbox, não truncados e não vazios.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from lib import f1a
from lib.evals import LCB_SYSTEM_MESSAGE, _build_lcb_prompt
from lib.sandbox import SandboxResult, check_solution

# Parâmetros oficiais do Dory2.0-4B-BF16 (HF README + config sha d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be).
VALID_LOOPS: tuple[int, ...] = (1, 2, 3, 4)
VALID_KV_MODES: tuple[str, ...] = ("per_loop", "last_loop")
DEFAULT_MODEL = "dory"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_LOOPS = 2
DEFAULT_KV_MODE = "last_loop"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 4096
DEFAULT_SEED = 42
DEFAULT_BENCHMARK = "taco"
DEFAULT_MIN_TESTS = 5
DEFAULT_TIMEOUT_S = float(f1a.TEST_TIMEOUT_S)
DEFAULT_MAX_MEMORY_MB = int(f1a.TEST_MEMORY_MB)
DEFAULT_OVERLAP_THRESHOLD = float(f1a.OVERLAP_THRESHOLD)

GenerateFn = Callable[..., dict[str, Any]]


def format_taco_prompt(problem: str, starter_code: str = "") -> str:
    """Monta prompt padrão estilo LiveCodeBench/TACO sem aplicar chat template HF."""
    return f"{LCB_SYSTEM_MESSAGE}\n\n{_build_lcb_prompt(problem, starter_code)}"


def format_sft_completion(reasoning: str, content: str) -> str:
    """Formata o texto bruto do assistente com `<think>...</think>` para Treino JSONL."""
    r = (reasoning or "").strip()
    c = (content or "").strip()
    if r:
        return f"<think>\n{r}\n</think>\n{c}" if c else f"<think>\n{r}\n</think>"
    return f"<think></think>\n{c}" if c else "<think></think>"


def normalize_tests(raw_tests: Any) -> tuple[list[dict[str, str]], str | None]:
    """Normaliza testes do TACO (string JSON, dict inputs/outputs ou lista input/output)."""
    if isinstance(raw_tests, str):
        try:
            raw_tests = json.loads(raw_tests)
        except ValueError:
            return [], None

    if isinstance(raw_tests, dict):
        fn_name = raw_tests.get("fn_name")
        fn_name_str = str(fn_name) if fn_name else None
        ins = raw_tests.get("inputs")
        outs = raw_tests.get("outputs")
        if (
            not isinstance(ins, list)
            or not isinstance(outs, list)
            or len(ins) != len(outs)
            or not all(isinstance(x, str) for x in ins + outs)
        ):
            return [], fn_name_str
        return [{"input": i, "output": o} for i, o in zip(ins, outs)], fn_name_str

    if isinstance(raw_tests, list):
        pairs: list[dict[str, str]] = []
        for item in raw_tests:
            if not isinstance(item, dict):
                return [], None
            inp = item.get("input")
            out = item.get("output")
            if not isinstance(inp, str) or not isinstance(out, str):
                return [], None
            pairs.append({"input": inp, "output": out})
        return pairs, None

    return [], None


def load_local_taco(path: str | Path) -> list[dict[str, Any]]:
    """Carrega tarefas TACO de um arquivo JSONL ou JSON local (sem acesso de rede)."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Arquivo TACO local não encontrado: {src}")

    raw_text = src.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        rows = json.loads(raw_text)
        if not isinstance(rows, list):
            raise ValueError(f"JSON inválido em {src}: esperado lista de objetos.")
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    tasks: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        source_idx = int(row.get("source_idx", idx))
        task_id = str(row.get("task_id") or row.get("id") or f"taco/{source_idx}")
        problem = str(row.get("problem") or row.get("question") or row.get("prompt") or "")
        starter_code = str(row.get("starter_code") or "")
        prompt = str(row["prompt"]) if row.get("prompt") else format_taco_prompt(problem, starter_code)

        raw_tests = row.get("tests") if "tests" in row else row.get("io_examples")
        tests, fn_name = normalize_tests(raw_tests)
        if row.get("fn_name") and not fn_name:
            fn_name = str(row["fn_name"])

        tasks.append(
            {
                "task_id": task_id,
                "source_idx": source_idx,
                "problem": problem,
                "prompt": prompt,
                "tests": tests,
                "fn_name": fn_name,
                "test_code": str(row["test_code"]) if row.get("test_code") else None,
                "entry_point": str(row["entry_point"]) if row.get("entry_point") else None,
            }
        )
    return tasks


def load_leakage_texts(
    ref_paths: Sequence[str | Path] = (),
    *,
    include_builtin_local: bool = False,
    include_hub_benchmarks: bool = False,
) -> dict[str, str]:
    """Carrega textos de referência de benchmarks para filtragem anti-vazamento 13-gram."""
    texts: dict[str, str] = {}
    for ref in ref_paths:
        ref_path = Path(ref)
        if not ref_path.exists():
            raise FileNotFoundError(f"Arquivo de referência anti-vazamento não encontrado: {ref_path}")
        raw = ref_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        rows = json.loads(raw) if raw.startswith("[") else [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            key = f"{ref_path.name}/{row.get('task_id') or row.get('question_id') or i}"
            body = (
                row.get("problem")
                or row.get("question_content")
                or row.get("prompt")
                or row.get("question")
                or row.get("text")
                or ""
            )
            if body:
                texts[key] = str(body)

    if include_hub_benchmarks:
        texts.update(f1a._bench_texts())
    elif include_builtin_local:
        texts.update(f1a._custom_bench_texts())
        texts.update(f1a._scicode_texts())

    return texts


def load_exclude_ids(path: str | Path | None) -> set[str]:
    """Carrega conjunto de task_ids a excluir (texto linha-a-linha ou JSONL)."""
    if path is None:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo exclude-ids não encontrado: {p}")
    excluded: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("{"):
            obj = json.loads(s)
            tid = obj.get("task_id") or obj.get("id")
            if tid:
                excluded.add(str(tid))
        else:
            excluded.add(s)
    return excluded


def filter_tasks(
    tasks: Sequence[dict[str, Any]],
    *,
    min_tests: int = DEFAULT_MIN_TESTS,
    drop_functional: bool = True,
    drop_multi_answer: bool = True,
    leakage_texts: dict[str, str] | None = None,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    exclude_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filtra tarefas TACO com deduplicação, testes válidos, multi-answer e anti-vazamento 13-gram."""
    overlap_fn = f1a._overlap_checker(leakage_texts) if leakage_texts else None
    excluded = exclude_ids or set()
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()

    for task in tasks:
        tid = str(task["task_id"])
        if tid in seen:
            dropped["duplicate_task_id"] += 1
            continue
        seen.add(tid)

        if tid in excluded:
            dropped["excluded_id"] += 1
            continue

        if drop_functional and task.get("fn_name"):
            dropped["functional"] += 1
            continue

        tests = task.get("tests") or []
        test_code = task.get("test_code")
        if not test_code and len(tests) < min_tests:
            dropped["invalid_tests"] += 1
            continue

        problem_text = str(task.get("problem") or task.get("prompt") or "")
        if not problem_text.strip():
            dropped["empty_problem"] += 1
            continue

        if drop_multi_answer and f1a.MULTI_ANSWER_RE.search(problem_text):
            dropped["multi_answer"] += 1
            continue

        if overlap_fn is not None and overlap_fn(problem_text) >= overlap_threshold:
            dropped["leakage"] += 1
            continue

        kept.append(task)

    return kept, dict(dropped)


def shard_tasks(tasks: Sequence[dict[str, Any]], shard_index: int, num_shards: int) -> list[dict[str, Any]]:
    """Divide tarefas em shards determinísticos e disjuntos via módulo do índice."""
    if num_shards < 1:
        raise ValueError(f"num_shards deve ser >= 1, recebido {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index deve estar em [0, {num_shards - 1}], recebido {shard_index}")
    return [t for i, t in enumerate(tasks) if i % num_shards == shard_index]


def load_completed_keys(output_path: Path) -> tuple[set[tuple[str, int]], bool]:
    """Lê chaves (task_id, seed) já concluídas no JSONL para retomada segura após interrupção."""
    if not output_path.exists():
        return set(), False

    needs_newline = False
    with output_path.open("rb") as fb:
        fb.seek(0, os.SEEK_END)
        if fb.tell() > 0:
            fb.seek(-1, os.SEEK_END)
            needs_newline = fb.read(1) != b"\n"

    completed: set[tuple[str, int]] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                completed.add((str(row["task_id"]), int(row["seed"])))
            except Exception:
                continue
    return completed, needs_newline


def _default_generate(
    prompt: str,
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    seed: int,
    thinking: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> dict[str, Any]:
    """Import tardio do cliente Dory2.0 implementado por outra frente."""
    from lib.dory2_client import generate  # type: ignore[import-not-found]

    return generate(
        prompt,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        seed=seed,
        thinking=thinking,
        temperature=temperature,
        top_p=top_p,
    )


def verify_rollout(
    content: str,
    task: dict[str, Any],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
) -> SandboxResult:
    """Verifica a resposta final da geração no sandbox isolado (`lib.sandbox.check_solution`)."""
    if task.get("tests"):
        return check_solution(
            content,
            io_examples=task["tests"],
            fn_name=task.get("fn_name"),
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
        )
    return check_solution(
        content,
        test_code=task.get("test_code"),
        entry_point=task.get("entry_point"),
        timeout_s=timeout_s,
        max_memory_mb=max_memory_mb,
    )


def export_sft_jsonl(
    rollout_path: str | Path,
    sft_output_path: str | Path,
    *,
    best_per_task: bool = True,
) -> int:
    """Exporta Treino JSONL `{task_id, prompt, completion}` a partir dos rollouts verificados."""
    src = Path(rollout_path)
    dst = Path(sft_output_path)
    if not src.exists():
        raise FileNotFoundError(f"Arquivo de rollouts não encontrado: {src}")

    valid_rows: list[dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not row.get("passed") or row.get("truncated") or row.get("empty"):
                continue
            content = str(row.get("content") or "")
            if not content.strip():
                continue
            valid_rows.append(row)

    selected: list[dict[str, Any]]
    if best_per_task:
        best_by_id: dict[str, dict[str, Any]] = {}
        for row in valid_rows:
            tid = str(row["task_id"])
            comp = str(row.get("completion") or format_sft_completion(str(row.get("reasoning") or ""), str(row["content"])))
            score = (int(row.get("completion_tokens") or 0), len(comp))
            prev = best_by_id.get(tid)
            if prev is None:
                best_by_id[tid] = {**row, "_completion": comp, "_score": score}
            elif score < prev["_score"]:
                best_by_id[tid] = {**row, "_completion": comp, "_score": score}
        selected = list(best_by_id.values())
    else:
        selected = [
            {
                **row,
                "_completion": str(
                    row.get("completion") or format_sft_completion(str(row.get("reasoning") or ""), str(row["content"]))
                ),
            }
            for row in valid_rows
        ]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as out:
        for row in selected:
            example = {
                "task_id": str(row["task_id"]),
                "prompt": str(row["prompt"]),
                "completion": str(row["_completion"]),
            }
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(selected)


def run_rollouts(
    tasks: Sequence[dict[str, Any]],
    *,
    output_path: str | Path,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    loops: int = DEFAULT_LOOPS,
    kv_mode: str = DEFAULT_KV_MODE,
    arm: str = "",
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    shard_index: int = 0,
    num_shards: int = 1,
    samples_per_task: int = 1,
    limit: int | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
    min_tests: int = DEFAULT_MIN_TESTS,
    drop_functional: bool = True,
    drop_multi_answer: bool = True,
    leakage_texts: dict[str, str] | None = None,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    exclude_ids: set[str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
    resume: bool = True,
    sft_output_path: str | Path | None = None,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Executa coleta de rollouts com sharding, resume, anti-vazamento e verificação em sandbox."""
    if loops not in VALID_LOOPS:
        raise ValueError(f"loops deve ser um de {VALID_LOOPS}, recebido {loops}")
    if kv_mode not in VALID_KV_MODES:
        raise ValueError(f"kv_mode deve ser um de {VALID_KV_MODES}, recebido {kv_mode!r}")
    if samples_per_task < 1:
        raise ValueError(f"samples_per_task deve ser >= 1, recebido {samples_per_task}")

    resolved_arm = arm.strip() or f"dory2_L{loops}_{kv_mode}"
    gen = generate_fn or _default_generate

    kept, dropped = filter_tasks(
        tasks,
        min_tests=min_tests,
        drop_functional=drop_functional,
        drop_multi_answer=drop_multi_answer,
        leakage_texts=leakage_texts,
        overlap_threshold=overlap_threshold,
        exclude_ids=exclude_ids,
    )
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit deve ser >= 0, recebido {limit}")
        kept = kept[:limit]

    shard = shard_tasks(kept, shard_index, num_shards)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        completed, needs_newline = load_completed_keys(out_path)
        mode = "a"
    else:
        completed, needs_newline = set(), False
        mode = "w"

    stats: dict[str, Any] = {
        "total_input": len(tasks),
        "filtered_kept": len(kept),
        "dropped": dropped,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "shard_size": len(shard),
        "arm": resolved_arm,
        "generated": 0,
        "skipped": 0,
        "passed": 0,
        "failed": 0,
        "truncated": 0,
        "empty": 0,
        "sft_exported": 0,
    }

    with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
        if needs_newline:
            fh.write("\n")
        for task in shard:
            tid = str(task["task_id"])
            prompt = str(task["prompt"])
            for sample_idx in range(samples_per_task):
                sample_seed = int(seed) + sample_idx
                if (tid, sample_seed) in completed:
                    stats["skipped"] += 1
                    continue

                resp = gen(
                    prompt,
                    base_url=base_url,
                    model=model,
                    max_tokens=max_tokens,
                    seed=sample_seed,
                    thinking=thinking,
                    temperature=temperature,
                    top_p=top_p,
                )

                content = str(resp.get("content") or "")
                reasoning = str(resp.get("reasoning") or "")
                prompt_tokens = int(resp.get("prompt_tokens") or 0)
                completion_tokens = int(resp.get("completion_tokens") or 0)
                raw_rt = resp.get("reasoning_tokens")
                reasoning_tokens = None if raw_rt is None else int(raw_rt)
                elapsed_s = float(resp.get("elapsed_s") or 0.0)
                truncated = bool(resp.get("truncated", False))
                empty = bool(resp.get("empty", not content.strip() and not reasoning.strip()))

                sb = verify_rollout(
                    content,
                    task,
                    timeout_s=timeout_s,
                    max_memory_mb=max_memory_mb,
                )
                passed = bool(sb.passed)

                record = {
                    "task_id": tid,
                    "benchmark": benchmark,
                    "arm": resolved_arm,
                    "seed": sample_seed,
                    "passed": passed,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "elapsed_s": elapsed_s,
                    "truncated": truncated,
                    "empty": empty,
                    "model": model,
                    "loops": int(loops),
                    "kv_mode": kv_mode,
                    "prompt": prompt,
                    "content": content,
                    "reasoning": reasoning,
                    "completion": format_sft_completion(reasoning, content),
                    "error_type": sb.error_type,
                    "sandbox_elapsed_s": float(sb.elapsed_s),
                    "shard_index": int(shard_index),
                    "num_shards": int(num_shards),
                    "thinking": bool(thinking),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                completed.add((tid, sample_seed))

                stats["generated"] += 1
                if passed:
                    stats["passed"] += 1
                else:
                    stats["failed"] += 1
                if truncated:
                    stats["truncated"] += 1
                if empty:
                    stats["empty"] += 1

    if sft_output_path is not None:
        stats["sft_exported"] = export_sft_jsonl(out_path, sft_output_path)

    return stats
