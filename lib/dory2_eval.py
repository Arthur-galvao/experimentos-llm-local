"""Runner de avaliação para NVIDIA Nemotron-Labs Dory2.0-4B.

Suporta HumanEval+, MBPP+ e custom_v4 do repositório com execução em sandbox
isolado (`lib.sandbox`), sharding determinístico, retomada íntegra em JSONL
e separação estrita entre erros do modelo e falhas de infraestrutura.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from lib.sandbox import (
    MBPP_OUTPUT_NOT_NONE_TASKS,
    SandboxResult,
    check_evalplus_solution,
    check_solution,
    compute_evalplus_groundtruth,
)

SUPPORTED_BENCHMARKS = ("humaneval+", "mbpp+", "custom_v4", "custom_v4_full")
VALID_KV_MODES = ("per_loop", "last_loop")
MIN_LOOPS = 1
MAX_LOOPS = 4

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "dory"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95

EVALPLUS_PROTOCOL_ID = "evalplus_base_plus_v1"
EVALPLUS_BASE_ONLY_PROTOCOL_ID = "evalplus_fallback_base_only_v1"
EVALPLUS_HF_PROTOCOL_ID = "evalplus_fallback_hf_dataset_v1"

REQUIRED_RESULT_FIELDS = (
    "task_id",
    "benchmark",
    "arm",
    "seed",
    "passed",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "elapsed_s",
    "truncated",
    "empty",
    "model",
    "loops",
    "kv_mode",
)

GenerateFn = Callable[..., dict[str, Any]]

_BENCHMARK_ALIASES: dict[str, str] = {
    "humaneval+": "humaneval+",
    "humaneval_plus": "humaneval+",
    "humanevalplus": "humaneval+",
    "mbpp+": "mbpp+",
    "mbpp_plus": "mbpp+",
    "mbppplus": "mbpp+",
    "custom_v4": "custom_v4",
    "custom_v4_quick": "custom_v4",
    "custom_quick": "custom_v4",
    "custom_v4_full": "custom_v4_full",
    "custom_full": "custom_v4_full",
}

_EVALPLUS_GT_CACHE: dict[str, dict[str, list[Any]]] = {}


class InfraError(RuntimeError):
    """Falha de infraestrutura (rede, cliente, dataset, disco ou sandbox).

    Nunca deve ser convertida em `passed=False` no JSONL de resultados.
    """


class ResumeIntegrityError(InfraError):
    """Arquivo JSONL de retomada corrompido ou incompatível com a configuração atual."""


def normalize_benchmark(name: str) -> str:
    """Normaliza aliases de benchmark para o identificador canônico."""
    key = name.strip().lower()
    if key not in _BENCHMARK_ALIASES:
        supported = ", ".join(SUPPORTED_BENCHMARKS)
        raise ValueError(f"Benchmark desconhecido: {name!r}. Suportados: {supported}")
    return _BENCHMARK_ALIASES[key]


@dataclass(frozen=True)
class EvalConfig:
    """Configuração validada de uma execução de avaliação do Dory2.0."""

    benchmark: str
    arm: str = "default"
    seed: int = 42
    loops: int = 2
    kv_mode: str = "per_loop"
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS
    thinking: bool = True
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    shard_index: int = 0
    num_shards: int = 1
    limit: int | None = None
    max_retries: int = 2
    retry_backoff_s: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark", normalize_benchmark(self.benchmark))
        if not self.arm or not self.arm.strip():
            raise ValueError("arm não pode ser vazio")
        if not (MIN_LOOPS <= self.loops <= MAX_LOOPS):
            raise ValueError(f"loops deve estar entre {MIN_LOOPS} e {MAX_LOOPS}, recebido {self.loops}")
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"kv_mode deve ser um de {VALID_KV_MODES}, recebido {self.kv_mode!r}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens deve ser > 0, recebido {self.max_tokens}")
        if self.num_shards < 1:
            raise ValueError(f"num_shards deve ser >= 1, recebido {self.num_shards}")
        if not (0 <= self.shard_index < self.num_shards):
            raise ValueError(
                f"shard_index deve estar em [0, {self.num_shards - 1}], recebido {self.shard_index}"
            )
        if self.limit is not None and self.limit < 0:
            raise ValueError(f"limit deve ser >= 0 ou None, recebido {self.limit}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries deve ser >= 0, recebido {self.max_retries}")
        if self.retry_backoff_s < 0:
            raise ValueError(f"retry_backoff_s deve ser >= 0, recebido {self.retry_backoff_s}")
        if not self.base_url or not self.base_url.strip():
            raise ValueError("base_url não pode ser vazio")
        if not self.model or not self.model.strip():
            raise ValueError("model não pode ser vazio")


def build_coding_prompt(problem_statement: str, *, starter_code: str = "") -> str:
    """Formata enunciado de programação em Python 3 pedindo bloco ```python```."""
    if starter_code.strip():
        return (
            "Solve the following programming problem in Python 3. "
            "Complete the required function/class signature below and return the full implementation "
            "inside a ```python ... ``` code block.\n\n"
            f"{problem_statement.strip()}\n\n"
            f"Starter code:\n```python\n{starter_code.strip()}\n```"
        )
    return (
        "Complete the following Python 3 function and return the full implementation "
        "inside a ```python ... ``` code block.\n\n"
        f"```python\n{problem_statement.strip()}\n```"
    )


def _make_evalplus_grader(bench: str, task_id: str, item: dict[str, Any]) -> Callable[[str], tuple[SandboxResult, str]]:
    """Cria avaliador diferencial oficial do EvalPlus (base_input + plus_input)."""
    dataset = "humaneval" if bench == "humaneval+" else "mbpp"
    entry_point = str(item.get("entry_point", ""))
    cache_key = f"{dataset}:{task_id}"

    def grader(candidate: str) -> tuple[SandboxResult, str]:
        gt = _EVALPLUS_GT_CACHE.get(cache_key)
        if gt is None:
            try:
                gt = compute_evalplus_groundtruth(
                    str(item.get("prompt", "")) + str(item.get("canonical_solution", "")),
                    entry_point=entry_point,
                    base_input=item["base_input"],
                    plus_input=item["plus_input"],
                    output_not_none=(dataset == "mbpp" and entry_point in MBPP_OUTPUT_NOT_NONE_TASKS),
                )
            except Exception as exc:
                raise InfraError(f"Falha ao calcular groundtruth EvalPlus para {task_id}: {exc}") from exc
            _EVALPLUS_GT_CACHE[cache_key] = gt

        try:
            sb = check_evalplus_solution(
                candidate,
                dataset=dataset,
                entry_point=entry_point,
                base_input=item["base_input"],
                plus_input=item["plus_input"],
                groundtruth=gt,
                atol=float(item.get("atol", 0) or 0),
            )
        except Exception as exc:
            raise InfraError(f"Falha de infra no sandbox EvalPlus para {task_id}: {exc}") from exc
        return sb, EVALPLUS_PROTOCOL_ID

    return grader


def _load_evalplus_tasks(bench: str) -> list[dict[str, Any]]:
    """Carrega tarefas HumanEval+ ou MBPP+ via pacote `evalplus` (ou fallback HF `datasets`)."""
    tasks: list[dict[str, Any]] = []
    try:
        if bench == "humaneval+":
            from evalplus.data import get_human_eval_plus  # type: ignore[import-not-found]

            raw = get_human_eval_plus()
        else:
            from evalplus.data import get_mbpp_plus  # type: ignore[import-not-found]

            raw = get_mbpp_plus()
    except ImportError:
        raw = None
    except Exception as exc:
        raise InfraError(f"Falha ao carregar {bench} via pacote evalplus: {exc}") from exc

    if raw is not None:
        for task_id, item in raw.items():
            tid = str(task_id)
            prompt_str = str(item.get("prompt", ""))
            entry_point = str(item.get("entry_point", ""))
            if "base_input" in item and "plus_input" in item and "canonical_solution" in item:
                tasks.append(
                    {
                        "task_id": tid,
                        "prompt": build_coding_prompt(prompt_str),
                        "entry_point": entry_point,
                        "grader": _make_evalplus_grader(bench, tid, item),
                        "eval_protocol": EVALPLUS_PROTOCOL_ID,
                    }
                )
            else:
                test_code = str(item.get("test", "") or item.get("assertion", ""))
                tasks.append(
                    {
                        "task_id": tid,
                        "prompt": build_coding_prompt(prompt_str),
                        "entry_point": entry_point,
                        "test_code": test_code,
                        "eval_protocol": EVALPLUS_BASE_ONLY_PROTOCOL_ID,
                    }
                )
        return tasks

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InfraError(
            f"Benchmark {bench!r} requer o pacote `evalplus` (preferido: `pip install evalplus`) "
            "ou `datasets` como fallback."
        ) from exc

    hf_name = "evalplus/humanevalplus" if bench == "humaneval+" else "evalplus/mbppplus"
    try:
        ds = load_dataset(hf_name, split="test")
    except Exception as exc:
        raise InfraError(f"Falha ao carregar dataset HF {hf_name!r}: {exc}") from exc

    for row in ds:
        tasks.append(
            {
                "task_id": str(row.get("task_id")),
                "prompt": build_coding_prompt(str(row.get("prompt", ""))),
                "entry_point": str(row.get("entry_point", "")),
                "test_code": str(row.get("test", "")),
                "eval_protocol": EVALPLUS_HF_PROTOCOL_ID,
            }
        )
    return tasks


def load_tasks_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Carrega tarefas de um arquivo JSONL no contrato comum `{task_id, prompt, ...}`."""
    file_path = Path(path)
    if not file_path.exists():
        raise InfraError(f"Arquivo de tarefas não encontrado: {file_path}")
    tasks: list[dict[str, Any]] = []
    try:
        with file_path.open("r", encoding="utf-8") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict) or "task_id" not in obj or "prompt" not in obj:
                    raise InfraError(
                        f"Linha {lineno} de {file_path} deve ser objeto JSON com 'task_id' e 'prompt'."
                    )
                task = dict(obj)
                task["task_id"] = str(task["task_id"])
                task["prompt"] = str(task["prompt"])
                tasks.append(task)
    except InfraError:
        raise
    except Exception as exc:
        raise InfraError(f"Falha ao ler arquivo de tarefas {file_path}: {exc}") from exc
    return tasks


def load_tasks(benchmark: str, *, tasks_file: str | Path | None = None) -> list[dict[str, Any]]:
    """Carrega a lista determinística de tarefas para o benchmark escolhido."""
    bench = normalize_benchmark(benchmark)
    if tasks_file is not None:
        return load_tasks_jsonl(tasks_file)
    if bench in ("custom_v4", "custom_v4_full"):
        from lib.custom_bench import CUSTOM_PROTOCOL_ID, build_custom_suite

        subset = "quick" if bench == "custom_v4" else "full"
        suite = build_custom_suite(subset)
        for item in suite:
            item.setdefault("eval_protocol", CUSTOM_PROTOCOL_ID)
        return suite
    return _load_evalplus_tasks(bench)


def shard_tasks(
    tasks: list[dict[str, Any]],
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Divide tarefas de forma determinística por módulo de índice e aplica `--limit`."""
    if num_shards < 1:
        raise ValueError(f"num_shards deve ser >= 1, recebido {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index deve estar em [0, {num_shards - 1}], recebido {shard_index}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit deve ser >= 0 ou None, recebido {limit}")

    selected = [t for idx, t in enumerate(tasks) if idx % num_shards == shard_index]
    if limit is not None:
        selected = selected[:limit]
    return selected


def _validate_existing_record(obj: Any, *, lineno: int, path: Path, config: EvalConfig) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ResumeIntegrityError(f"Linha {lineno} de {path} não é um objeto JSON.")
    missing = [k for k in REQUIRED_RESULT_FIELDS if k not in obj]
    if missing:
        raise ResumeIntegrityError(f"Linha {lineno} de {path} sem campos obrigatórios: {missing}")
    if not isinstance(obj["task_id"], str) or not obj["task_id"]:
        raise ResumeIntegrityError(f"Linha {lineno} de {path} tem task_id inválido.")
    if not isinstance(obj["passed"], bool):
        raise ResumeIntegrityError(f"Linha {lineno} de {path} tem passed não-booleano.")

    expected_meta: dict[str, Any] = {
        "benchmark": config.benchmark,
        "arm": config.arm,
        "seed": config.seed,
        "model": config.model,
        "loops": config.loops,
        "kv_mode": config.kv_mode,
    }
    for key, expected in expected_meta.items():
        if obj.get(key) != expected:
            raise ResumeIntegrityError(
                f"Incompatibilidade na retomada em {path} (linha {lineno}): "
                f"{key}={obj.get(key)!r} != esperado {expected!r}."
            )
    if "thinking" in obj and obj["thinking"] != config.thinking:
        raise ResumeIntegrityError(
            f"Incompatibilidade na retomada em {path} (linha {lineno}): "
            f"thinking={obj['thinking']!r} != esperado {config.thinking!r}."
        )
    if "max_tokens" in obj and obj["max_tokens"] != config.max_tokens:
        raise ResumeIntegrityError(
            f"Incompatibilidade na retomada em {path} (linha {lineno}): "
            f"max_tokens={obj['max_tokens']!r} != esperado {config.max_tokens!r}."
        )
    return obj


def load_existing_results(output_path: str | Path, config: EvalConfig) -> dict[str, dict[str, Any]]:
    """Carrega resultados já concluídos com verificação de integridade.

    Se apenas a última linha estiver truncada (queda no meio da escrita), o arquivo
    é truncado até o último registro válido para que a tarefa interrompida seja refeita.
    Corrupção no meio do arquivo ou incompatibilidade de configuração levantam
    `ResumeIntegrityError`.
    """
    path = Path(output_path)
    if not path.exists():
        return {}

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise InfraError(f"Falha ao ler arquivo de saída {path}: {exc}") from exc

    if not raw_bytes:
        return {}

    lines = raw_bytes.splitlines(keepends=True)
    records: dict[str, dict[str, Any]] = {}
    valid_byte_end = 0
    truncated_tail = False

    for idx, raw_line in enumerate(lines):
        lineno = idx + 1
        is_last = idx == len(lines) - 1
        stripped = raw_line.strip()
        if not stripped:
            valid_byte_end += len(raw_line)
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
        except Exception as exc:
            if is_last:
                truncated_tail = True
                print(
                    f"[dory2_eval] AVISO: última linha truncada em {path} (linha {lineno}); "
                    "descartando cauda incompleta para retomar com integridade.",
                    file=sys.stderr,
                )
                break
            raise ResumeIntegrityError(
                f"JSON corrompido no meio do arquivo {path} (linha {lineno}): {exc}"
            ) from exc

        record = _validate_existing_record(obj, lineno=lineno, path=path, config=config)
        records[record["task_id"]] = record
        valid_byte_end += len(raw_line)

    if truncated_tail:
        try:
            with path.open("r+b") as fh:
                fh.truncate(valid_byte_end)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            raise InfraError(f"Falha ao reparar cauda truncada de {path}: {exc}") from exc
    elif raw_bytes and not raw_bytes.endswith(b"\n"):
        try:
            with path.open("ab") as fh:
                fh.write(b"\n")
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            raise InfraError(f"Falha ao normalizar quebra de linha em {path}: {exc}") from exc

    return records


def append_result_line(output_path: str | Path, record: dict[str, Any]) -> None:
    """Grava uma linha JSONL com flush + fsync."""
    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(record, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as exc:
        raise InfraError(f"Falha ao gravar resultado em {path}: {exc}") from exc


def _resolve_generate_fn(generate_fn: GenerateFn | None) -> GenerateFn:
    if generate_fn is not None:
        return generate_fn
    try:
        from lib.dory2_client import generate as client_generate  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InfraError(
            "Cliente `lib.dory2_client.generate` indisponível. "
            "Integre o módulo `lib/dory2_client.py` ou injete `generate_fn`."
        ) from exc
    return client_generate


def _validate_generation_response(resp: Any, task_id: str) -> dict[str, Any]:
    if not isinstance(resp, dict):
        raise InfraError(f"Resposta inválida de generate() para {task_id}: esperado dict, obtido {type(resp).__name__}")
    required_keys = (
        "content",
        "reasoning",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "elapsed_s",
        "truncated",
        "empty",
    )
    missing = [k for k in required_keys if k not in resp]
    if missing:
        raise InfraError(f"Resposta incompleta de generate() para {task_id}; faltando: {missing}")

    if not isinstance(resp["content"], str):
        raise InfraError(f"Campo 'content' inválido para {task_id}: esperado str")
    if not isinstance(resp["reasoning"], str):
        raise InfraError(f"Campo 'reasoning' inválido para {task_id}: esperado str")
    if isinstance(resp["prompt_tokens"], bool) or not isinstance(resp["prompt_tokens"], int):
        raise InfraError(f"Campo 'prompt_tokens' inválido para {task_id}: esperado int")
    if isinstance(resp["completion_tokens"], bool) or not isinstance(resp["completion_tokens"], int):
        raise InfraError(f"Campo 'completion_tokens' inválido para {task_id}: esperado int")
    rt = resp["reasoning_tokens"]
    if rt is not None and (isinstance(rt, bool) or not isinstance(rt, int)):
        raise InfraError(f"Campo 'reasoning_tokens' inválido para {task_id}: esperado int ou None")
    if isinstance(resp["elapsed_s"], bool) or not isinstance(resp["elapsed_s"], (int, float)):
        raise InfraError(f"Campo 'elapsed_s' inválido para {task_id}: esperado float")
    if not isinstance(resp["truncated"], bool):
        raise InfraError(f"Campo 'truncated' inválido para {task_id}: esperado bool")
    if not isinstance(resp["empty"], bool):
        raise InfraError(f"Campo 'empty' inválido para {task_id}: esperado bool")

    return {
        "content": resp["content"],
        "reasoning": resp["reasoning"],
        "prompt_tokens": int(resp["prompt_tokens"]),
        "completion_tokens": int(resp["completion_tokens"]),
        "reasoning_tokens": None if rt is None else int(rt),
        "elapsed_s": float(resp["elapsed_s"]),
        "truncated": bool(resp["truncated"]),
        "empty": bool(resp["empty"]),
    }


def _call_generate_with_retries(
    generate_fn: GenerateFn,
    *,
    task_id: str,
    prompt: str,
    config: EvalConfig,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    attempts = config.max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            raw = generate_fn(
                prompt,
                base_url=config.base_url,
                model=config.model,
                max_tokens=config.max_tokens,
                seed=config.seed,
                thinking=config.thinking,
                temperature=config.temperature,
                top_p=config.top_p,
            )
            return _validate_generation_response(raw, task_id)
        except Exception as exc:
            last_exc = exc
            if attempt < attempts and config.retry_backoff_s > 0:
                time.sleep(config.retry_backoff_s * attempt)
    raise InfraError(
        f"Falha de infraestrutura ao gerar resposta para {task_id} após {attempts} tentativa(s): {last_exc}"
    ) from last_exc


def evaluate_candidate(task: dict[str, Any], content: str) -> tuple[SandboxResult, str]:
    """Avalia o texto final do modelo no sandbox/avaliador apropriado para a tarefa."""
    task_id = str(task["task_id"])
    grader = task.get("grader")
    if callable(grader):
        try:
            result = grader(content)
        except InfraError:
            raise
        except Exception as exc:
            raise InfraError(f"Falha de infra no grader de {task_id}: {exc}") from exc
        if isinstance(result, tuple) and len(result) == 2:
            sb, proto = result
            return sb, str(proto)
        return result, str(task.get("eval_protocol", "custom_grader"))

    test_code = task.get("test_code")
    io_examples = task.get("io_examples")
    if not test_code and not io_examples:
        raise InfraError(f"Tarefa {task_id} não possui 'grader', 'test_code' nem 'io_examples'.")

    sandbox_kwargs = dict(task.get("sandbox_kwargs") or {})
    try:
        sb = check_solution(
            content,
            test_code=test_code,
            entry_point=task.get("entry_point"),
            io_examples=io_examples,
            fn_name=task.get("fn_name"),
            **sandbox_kwargs,
        )
    except Exception as exc:
        raise InfraError(f"Falha de infra ao executar sandbox para {task_id}: {exc}") from exc
    return sb, str(task.get("eval_protocol", "sandbox_unit_tests"))


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrega métricas básicas sobre uma lista de registros de resultado."""
    total = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    truncated = sum(1 for r in records if r.get("truncated"))
    empty = sum(1 for r in records if r.get("empty"))
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in records)
    elapsed_s = round(sum(float(r.get("elapsed_s", 0.0)) for r in records), 4)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "truncated": truncated,
        "empty": empty,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_elapsed_s": elapsed_s,
    }


def run_eval(
    config: EvalConfig,
    output_path: str | Path,
    *,
    tasks: list[dict[str, Any]] | None = None,
    tasks_file: str | Path | None = None,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Executa avaliação completa ou retomada para o shard configurado."""
    out_path = Path(output_path)
    all_tasks = list(tasks) if tasks is not None else load_tasks(config.benchmark, tasks_file=tasks_file)
    selected = shard_tasks(
        all_tasks,
        shard_index=config.shard_index,
        num_shards=config.num_shards,
        limit=config.limit,
    )

    existing = load_existing_results(out_path, config)
    gen_fn: GenerateFn | None = None

    resumed_count = 0
    newly_evaluated = 0
    shard_records: list[dict[str, Any]] = []

    for task in selected:
        task_id = str(task["task_id"])
        if task_id in existing:
            shard_records.append(existing[task_id])
            resumed_count += 1
            continue

        if gen_fn is None:
            gen_fn = _resolve_generate_fn(generate_fn)

        gen = _call_generate_with_retries(
            gen_fn,
            task_id=task_id,
            prompt=str(task["prompt"]),
            config=config,
        )

        content = gen["content"]
        sb, eval_protocol = evaluate_candidate(task, content)

        record: dict[str, Any] = {
            "task_id": task_id,
            "benchmark": config.benchmark,
            "arm": config.arm,
            "seed": config.seed,
            "passed": bool(sb.passed),
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "reasoning_tokens": gen["reasoning_tokens"],
            "elapsed_s": round(gen["elapsed_s"], 4),
            "truncated": gen["truncated"],
            "empty": gen["empty"],
            "model": config.model,
            "loops": config.loops,
            "kv_mode": config.kv_mode,
            "thinking": config.thinking,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "shard_index": config.shard_index,
            "num_shards": config.num_shards,
            "eval_protocol": eval_protocol,
            "eval_elapsed_s": round(float(sb.elapsed_s), 4),
            "timed_out": bool(sb.timed_out),
            "memory_exceeded": bool(sb.memory_exceeded),
            "error_type": sb.error_type,
            "error_detail": (sb.stderr or "")[:400] if not sb.passed else None,
            "content": content,
            "reasoning": gen["reasoning"],
        }
        if "tier" in task:
            record["tier"] = str(task["tier"])
        if "family" in task:
            record["family"] = str(task["family"])

        append_result_line(out_path, record)
        existing[task_id] = record
        shard_records.append(record)
        newly_evaluated += 1

    summary = summarize_results(shard_records)
    summary.update(
        {
            "benchmark": config.benchmark,
            "arm": config.arm,
            "seed": config.seed,
            "model": config.model,
            "loops": config.loops,
            "kv_mode": config.kv_mode,
            "thinking": config.thinking,
            "shard_index": config.shard_index,
            "num_shards": config.num_shards,
            "resumed": resumed_count,
            "newly_evaluated": newly_evaluated,
            "output_path": str(out_path),
        }
    )
    return summary
