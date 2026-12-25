"""Coleta de rollouts de treino do Dory2.0 sobre TACO local.

Reutiliza filtros anti-vazamento e constantes de `lib.f1a`, execução isolada em
`lib.sandbox.check_solution` e import tardio de `lib.dory2_client.generate`.

Interfaces de saída:
- Resultado JSONL (um por rollout/tarefa): schema padrão do coordenador +
  `max_tokens`, `tests_sha256`, `prompt`, `content`, `reasoning` e `completion`
  (template canônico `<think>...</think>` do Dory2.0).
- Treino JSONL opcional (`--sft-output`): `{task_id, prompt, completion}`
  filtrado para rollouts aprovados no sandbox, não truncados, não vazios, sem tags/tokens vazados e sem contornar dedup/holdout/leakage configurados.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from lib import f1a
from lib.dory2_completion import (
    CompletionFormatError,
    canonical_completion_parts,
    completion_parts_rejection,
    format_dory2_completion,
    validate_dory2_completion,
)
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

SANDBOX_INFRA_ERROR_TYPES: frozenset[str] = frozenset(
    {"NoTests", "InfraError", "SandboxInfraError", "SandboxError", "RunnerError"}
)

_RESUME_REQUIRED_FIELDS: tuple[str, ...] = (
    "task_id",
    "benchmark",
    "arm",
    "seed",
    "model",
    "loops",
    "kv_mode",
    "max_tokens",
    "temperature",
    "top_p",
    "thinking",
    "shard_index",
    "num_shards",
    "prompt",
    "tests_sha256",
)

# Proveniência opcional aditiva: ausência e presença são incompatíveis na retomada,
# assim um arquivo antigo não é misturado silenciosamente com uma coleta versionada.
_RESUME_PROVENANCE_FIELDS: tuple[str, ...] = (
    "base_model_id",
    "base_model_revision",
    "policy_version",
    "adapter_id",
    "adapter_revision",
    "adapter_sha256",
    "quantization",
    "tokenizer_id",
    "tokenizer_revision",
    "prompt_template_version",
)

GenerateFn = Callable[..., dict[str, Any]]


class RolloutIntegrityError(RuntimeError):
    """Erro de integridade na retomada ou leitura de rollouts (corrupção, duplicata ou metadado incompatível)."""


class SandboxInfraError(RuntimeError):
    """Erro de infraestrutura no sandbox que não deve ser gravado como `passed=False`."""


def format_taco_prompt(problem: str, starter_code: str = "") -> str:
    """Monta prompt padrão estilo LiveCodeBench/TACO sem aplicar chat template HF."""
    return f"{LCB_SYSTEM_MESSAGE}\n\n{_build_lcb_prompt(problem, starter_code)}"


def format_sft_completion(reasoning: str, content: str) -> str:
    """Formata o texto bruto do assistente no template canônico do Dory2.0."""
    return format_dory2_completion(reasoning, content)


def compute_tests_sha256(task: dict[str, Any]) -> str:
    """Hash SHA-256 determinístico dos testes da tarefa para validar integridade na retomada."""
    payload = {
        "tests": task.get("tests") or [],
        "fn_name": task.get("fn_name"),
        "test_code": task.get("test_code"),
        "entry_point": task.get("entry_point"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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


def _check_metadata_match(row: dict[str, Any], expected: dict[str, Any], line_no: int) -> None:
    for field in _RESUME_REQUIRED_FIELDS:
        if field not in row:
            raise RolloutIntegrityError(f"Linha {line_no}: campo obrigatório ausente na retomada: {field!r}")

    for field in ("benchmark", "arm", "model", "kv_mode"):
        if str(row[field]) != str(expected[field]):
            raise RolloutIntegrityError(
                f"Linha {line_no}: metadado incompatível em {field!r} (arquivo={row[field]!r}, esperado={expected[field]!r})"
            )

    for field in ("loops", "max_tokens", "shard_index", "num_shards"):
        if int(row[field]) != int(expected[field]):
            raise RolloutIntegrityError(
                f"Linha {line_no}: metadado incompatível em {field!r} (arquivo={row[field]!r}, esperado={expected[field]!r})"
            )

    if row.get("per_request_loops", False) != expected.get("per_request_loops", False):
        raise RolloutIntegrityError(f"Linha {line_no}: modo de loops incompatível")
    if bool(row["thinking"]) != bool(expected["thinking"]):
        raise RolloutIntegrityError(
            f"Linha {line_no}: metadado incompatível em 'thinking' (arquivo={row['thinking']!r}, esperado={expected['thinking']!r})"
        )

    for field in ("temperature", "top_p"):
        if not math.isclose(float(row[field]), float(expected[field]), rel_tol=1e-9, abs_tol=1e-9):
            raise RolloutIntegrityError(
                f"Linha {line_no}: metadado incompatível em {field!r} (arquivo={row[field]!r}, esperado={expected[field]!r})"
            )

    for field in _RESUME_PROVENANCE_FIELDS:
        row_has = field in row
        expected_has = field in expected
        if row_has != expected_has:
            raise RolloutIntegrityError(
                f"Linha {line_no}: proveniência {field!r} ausente/presente incompatível na retomada"
            )
        if row_has and row[field] != expected[field]:
            raise RolloutIntegrityError(
                f"Linha {line_no}: proveniência incompatível em {field!r} "
                f"(arquivo={row[field]!r}, esperado={expected[field]!r})"
            )


def load_and_validate_resume(
    output_path: Path,
    *,
    expected_run_meta: dict[str, Any],
    shard_tasks_by_id: dict[str, dict[str, Any]],
    allowed_seeds: set[int],
) -> tuple[set[tuple[str, int]], bool]:
    """Valida integridade do JSONL existente para retomada e recupera com segurança apenas um último registro interrompido.

    Recusa (`RolloutIntegrityError`):
    - qualquer linha corrompida no meio do arquivo ou linha completa (com `\\n`) inválida no final;
    - chaves `(task_id, seed)` duplicadas;
    - metadados incompatíveis (`model`, `arm`, `seed`, `loops`, `kv_mode`, `max_tokens`, `temperature`, `top_p`,
      `thinking`, `benchmark`, `shard_index`, `num_shards`, `prompt` e `tests_sha256`).

    Se a ÚLTIMA linha estiver interrompida (sem `\\n` final, típica de queda no meio da gravação), trunca o arquivo
    para o final da última linha válida com `fsync` e devolve `recovered_last=True` para regerá-la com segurança.
    """
    if not output_path.exists():
        return set(), False

    raw = output_path.read_bytes()
    if not raw:
        return set(), False

    lines = raw.splitlines(keepends=True)
    completed: set[tuple[str, int]] = set()
    valid_end_offset = 0
    recovered_last = False

    for idx, raw_line in enumerate(lines):
        line_no = idx + 1
        is_last = idx == len(lines) - 1
        has_newline = raw_line.endswith(b"\n")

        if is_last and not has_newline:
            # Último registro sem '\n': escrita interrompida; trunca de volta para a última linha válida com fsync.
            with output_path.open("r+b") as fb:
                fb.truncate(valid_end_offset)
                fb.flush()
                os.fsync(fb.fileno())
            recovered_last = True
            break

        if not raw_line.strip():
            raise RolloutIntegrityError(f"Linha {line_no}: linha vazia inesperada no JSONL de retomada.")

        try:
            text = raw_line.decode("utf-8")
            row = json.loads(text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise RolloutIntegrityError(f"Linha {line_no}: JSON corrompido na retomada ({exc}).") from exc

        if not isinstance(row, dict):
            raise RolloutIntegrityError(f"Linha {line_no}: esperado objeto JSON, recebido {type(row).__name__}.")

        _check_metadata_match(row, expected_run_meta, line_no)

        tid = str(row["task_id"])
        try:
            row_seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise RolloutIntegrityError(f"Linha {line_no}: seed inválida: {row.get('seed')!r}") from exc

        if row_seed not in allowed_seeds:
            raise RolloutIntegrityError(
                f"Linha {line_no}: seed {row_seed} incompatível com o intervalo esperado {sorted(allowed_seeds)}."
            )

        if tid not in shard_tasks_by_id:
            raise RolloutIntegrityError(f"Linha {line_no}: task_id {tid!r} não pertence ao shard/pool atual.")

        key = (tid, row_seed)
        if key in completed:
            raise RolloutIntegrityError(f"Linha {line_no}: registro duplicado para (task_id={tid!r}, seed={row_seed}).")

        task = shard_tasks_by_id[tid]
        if str(row["prompt"]) != str(task["prompt"]):
            raise RolloutIntegrityError(f"Linha {line_no}: prompt incompatível para task_id {tid!r}.")

        expected_tests_hash = compute_tests_sha256(task)
        if str(row["tests_sha256"]) != expected_tests_hash:
            raise RolloutIntegrityError(
                f"Linha {line_no}: testes incompatíveis para task_id {tid!r} "
                f"(arquivo={row['tests_sha256']!r}, esperado={expected_tests_hash!r})."
            )

        completed.add(key)
        valid_end_offset += len(raw_line)

    return completed, recovered_last


def verify_rollout(
    content: str,
    task: dict[str, Any],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
) -> SandboxResult:
    """Verifica a resposta final da geração no sandbox isolado (`lib.sandbox.check_solution`).

    Falhas de infraestrutura do sandbox (exceções ou `error_type` em `SANDBOX_INFRA_ERROR_TYPES`)
    levantam `SandboxInfraError` em vez de gravar `passed=False`.
    """
    try:
        if task.get("tests"):
            res = check_solution(
                content,
                io_examples=task["tests"],
                fn_name=task.get("fn_name"),
                timeout_s=timeout_s,
                max_memory_mb=max_memory_mb,
            )
        else:
            res = check_solution(
                content,
                test_code=task.get("test_code"),
                entry_point=task.get("entry_point"),
                timeout_s=timeout_s,
                max_memory_mb=max_memory_mb,
            )
    except Exception as exc:
        raise SandboxInfraError(
            f"Falha de infraestrutura ao executar sandbox para {task.get('task_id')!r}: {exc}"
        ) from exc

    if not res.passed and res.error_type in SANDBOX_INFRA_ERROR_TYPES:
        raise SandboxInfraError(
            f"Falha de infraestrutura do sandbox ({res.error_type}) para {task.get('task_id')!r}: {res.stderr[:300]}"
        )
    return res


def _validated_completion_for_export(row: dict[str, Any]) -> str | None:
    content = row.get("content")
    reasoning = row.get("reasoning")
    if not isinstance(content, str) or not content.strip():
        return None
    if reasoning is not None and not isinstance(reasoning, str):
        return None
    if completion_parts_rejection(reasoning, content) is not None:
        return None

    canonical_reasoning, canonical_content = canonical_completion_parts(reasoning, content)
    supplied = row.get("completion")
    if supplied not in (None, ""):
        if not isinstance(supplied, str):
            return None
        try:
            validate_dory2_completion(supplied, reasoning=canonical_reasoning, content=canonical_content)
        except CompletionFormatError:
            return None
        return supplied
    return format_dory2_completion(canonical_reasoning, canonical_content)


def export_sft_jsonl(
    rollout_path: str | Path,
    sft_output_path: str | Path,
    *,
    best_per_task: bool = True,
    holdout: Any | None = None,
    leakage_texts: dict[str, str] | None = None,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    exclude_ids: set[str] | None = None,
) -> int:
    """Exporta Treino JSONL `{task_id, prompt, completion}` sem contornar a higiene dos rollouts.

    Além dos filtros de qualidade (`passed`, não truncado e não vazio), rejeita
    completions/tag leaks malformados, aplica exclusões por `task_id`, checagem
    anti-vazamento lexical e holdout quando configurados, e deduplica por
    `task_id` e por prompt normalizado.
    """
    from lib.dory2_data import prompt_digest

    src = Path(rollout_path)
    dst = Path(sft_output_path)
    if not src.exists():
        raise FileNotFoundError(f"Arquivo de rollouts não encontrado: {src}")

    overlap_fn = f1a._overlap_checker(leakage_texts) if leakage_texts else None
    excluded = exclude_ids or set()
    valid_rows: list[dict[str, Any]] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError as exc:
                raise RolloutIntegrityError(
                    f"Linha {line_no} corrompida em {src} ao exportar SFT ({exc})."
                ) from exc
            if not isinstance(row, dict):
                raise RolloutIntegrityError(f"Linha {line_no} inválida em {src}: esperado objeto JSON.")
            if not row.get("passed") or row.get("truncated") or row.get("empty"):
                continue
            task_id = row.get("task_id")
            prompt = row.get("prompt")
            if not isinstance(task_id, str) or not task_id.strip():
                continue
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            task_id = task_id.strip()
            if task_id in excluded:
                continue

            comp = _validated_completion_for_export(row)
            if comp is None:
                continue

            p_hash = prompt_digest(prompt)
            if holdout is not None and holdout.check_leak(
                task_id=task_id,
                prompt=prompt,
                prompt_hash=p_hash,
                overlap_threshold=overlap_threshold,
            ):
                continue
            if overlap_fn is not None and overlap_fn(prompt) >= overlap_threshold:
                continue

            completion_tokens = row.get("completion_tokens")
            if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int) or completion_tokens <= 0:
                continue
            valid_rows.append(
                {
                    **row,
                    "task_id": task_id,
                    "_completion": comp,
                    "_prompt_hash": p_hash,
                    "_score": (completion_tokens, len(comp)),
                }
            )

    if best_per_task:
        best_by_id: dict[str, dict[str, Any]] = {}
        for row in valid_rows:
            tid = str(row["task_id"])
            prev = best_by_id.get(tid)
            if prev is None or row["_score"] < prev["_score"]:
                best_by_id[tid] = row
        candidates = list(best_by_id.values())
    else:
        candidates = valid_rows

    # Mesma garantia de deduplicação do pipeline SFT: prompts normalizados
    # idênticos não podem entrar duas vezes, mesmo com task_ids distintos.
    best_by_prompt: dict[str, dict[str, Any]] = {}
    for row in candidates:
        p_hash = str(row["_prompt_hash"])
        prev = best_by_prompt.get(p_hash)
        if prev is None or (row["_score"], str(row["task_id"])) < (prev["_score"], str(prev["task_id"])):
            best_by_prompt[p_hash] = row
    selected = list(best_by_prompt.values())

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for row in selected:
            example = {
                "task_id": str(row["task_id"]),
                "prompt": str(row["prompt"]),
                "completion": str(row["_completion"]),
            }
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dst)
    return len(selected)


def run_rollouts(
    tasks: Sequence[dict[str, Any]],
    *,
    output_path: str | Path,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    base_model_id: str | None = None,
    base_model_revision: str | None = None,
    policy_version: str | None = None,
    adapter_id: str | None = None,
    adapter_revision: str | None = None,
    adapter_sha256: str | None = None,
    quantization: str | None = None,
    tokenizer_id: str | None = None,
    tokenizer_revision: str | None = None,
    prompt_template_version: str | None = None,
    loops: int = DEFAULT_LOOPS,
    kv_mode: str = DEFAULT_KV_MODE,
    arm: str = "",
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = True,
    per_request_loops: bool = False,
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
    sft_holdout: Any | None = None,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Executa coleta de rollouts com sharding, resume validado, anti-vazamento e verificação em sandbox."""
    if loops not in VALID_LOOPS:
        raise ValueError(f"loops deve ser um de {VALID_LOOPS}, recebido {loops}")
    if kv_mode not in VALID_KV_MODES:
        raise ValueError(f"kv_mode deve ser um de {VALID_KV_MODES}, recebido {kv_mode!r}")
    if samples_per_task < 1:
        raise ValueError(f"samples_per_task deve ser >= 1, recebido {samples_per_task}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens deve ser >= 1, recebido {max_tokens}")

    resolved_arm = arm.strip() or f"dory2_L{loops}_{kv_mode}"
    provenance_values = {
        "base_model_id": base_model_id,
        "base_model_revision": base_model_revision,
        "policy_version": policy_version,
        "adapter_id": adapter_id,
        "adapter_revision": adapter_revision,
        "adapter_sha256": adapter_sha256,
        "quantization": quantization,
        "tokenizer_id": tokenizer_id,
        "tokenizer_revision": tokenizer_revision,
        "prompt_template_version": prompt_template_version,
    }
    for field, value in provenance_values.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} deve ser string não vazia quando informado, recebido {value!r}")
    provenance = {field: value.strip() for field, value in provenance_values.items() if isinstance(value, str) and value.strip()}
    if generate_fn is None:
        from lib.dory2_client import generate as generate_fn

    kept, dropped = filter_tasks(
        tasks,
        min_tests=min_tests,
        drop_functional=drop_functional,
        drop_multi_answer=drop_multi_answer,
        leakage_texts=leakage_texts,
        overlap_threshold=overlap_threshold,
        exclude_ids=exclude_ids,
    )
    shard = shard_tasks(kept, shard_index, num_shards)
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit deve ser >= 0, recebido {limit}")
        shard = shard[:limit]

    shard_by_id = {str(t["task_id"]): t for t in shard}
    allowed_seeds = {int(seed) + i for i in range(samples_per_task)}
    expected_run_meta = {
        "benchmark": benchmark,
        "arm": resolved_arm,
        "model": model,
        "loops": int(loops),
        "kv_mode": kv_mode,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "thinking": bool(thinking),
        "per_request_loops": per_request_loops,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        **provenance,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recovered_last = False
    if resume:
        completed, recovered_last = load_and_validate_resume(
            out_path,
            expected_run_meta=expected_run_meta,
            shard_tasks_by_id=shard_by_id,
            allowed_seeds=allowed_seeds,
        )
        mode = "a"
    else:
        completed = set()
        mode = "w"

    stats: dict[str, Any] = {
        "total_input": len(tasks),
        "filtered_kept": len(kept),
        "dropped": dropped,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "shard_size": len(shard),
        "arm": resolved_arm,
        "recovered_last": recovered_last,
        "generated": 0,
        "skipped": 0,
        "passed": 0,
        "failed": 0,
        "truncated": 0,
        "empty": 0,
        "sft_exported": 0,
    }

    with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
        for task in shard:
            tid = str(task["task_id"])
            prompt = str(task["prompt"])
            tests_hash = compute_tests_sha256(task)
            for sample_idx in range(samples_per_task):
                sample_seed = int(seed) + sample_idx
                if (tid, sample_seed) in completed:
                    stats["skipped"] += 1
                    continue

                resp = generate_fn(
                    prompt,
                    base_url=base_url,
                    model=model,
                    max_tokens=max_tokens,
                    seed=sample_seed,
                    thinking=thinking,
                    temperature=temperature,
                    top_p=top_p,
                    **({"num_loops": loops} if per_request_loops else {}),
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

                completion_error = completion_parts_rejection(reasoning, content)
                completion = ""
                if completion_error is None:
                    completion = format_sft_completion(reasoning, content)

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
                    "max_tokens": int(max_tokens),
                    "prompt": prompt,
                    "content": content,
                    "reasoning": reasoning,
                    "completion": completion,
                    "format_error": completion_error,
                    "tests_sha256": tests_hash,
                    "task_sha256": hashlib.sha256(json.dumps([prompt, tests_hash]).encode()).hexdigest(),
                    "eval_protocol": "taco_sandbox_v1",
                    "error_type": sb.error_type,
                    "sandbox_elapsed_s": float(sb.elapsed_s),
                    "shard_index": int(shard_index),
                    "num_shards": int(num_shards),
                    "thinking": bool(thinking),
                    "per_request_loops": per_request_loops,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    **provenance,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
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
        stats["sft_exported"] = export_sft_jsonl(
            out_path,
            sft_output_path,
            holdout=sft_holdout,
            leakage_texts=leakage_texts,
            overlap_threshold=overlap_threshold,
            exclude_ids=exclude_ids,
        )

    return stats
