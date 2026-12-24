"""Runner de avaliação para NVIDIA Nemotron-Labs Dory2.0-4B.

Suporta HumanEval+, MBPP+ e custom_v4 do repositório com execução em sandbox
isolado (`lib.sandbox`), sharding determinístico, retomada íntegra em JSONL
e separação estrita entre erros do modelo e falhas de infraestrutura.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from lib.sandbox import SandboxResult, check_solution

SUPPORTED_BENCHMARKS = ("humaneval+", "mbpp+", "custom_v4", "custom_v4_full", "lcb_v6_quick", "lcb_v6_full")
VALID_KV_MODES = ("per_loop", "last_loop")
MIN_LOOPS = 1
MAX_LOOPS = 4

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "dory"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95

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

# Campos controlados pelo runner/avaliador. `extra_meta` nunca pode substituí-los,
# pois isso quebraria a auditoria e a comparação estrita de retomada.
RESERVED_EXTRA_META_KEYS = frozenset({
    "task_id", "task_sha256", "benchmark", "arm", "seed", "passed",
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "reasoning_tokens_reported",
    "elapsed_s", "truncated", "empty", "finish_reason", "model", "loops", "kv_mode",
    "thinking", "per_request_loops", "max_tokens", "temperature", "top_p",
    "shard_index", "num_shards", "eval_protocol", "sandbox_timeout_s",
    "eval_elapsed_s", "timed_out", "memory_exceeded", "error_type", "error_detail",
    "content", "reasoning", "meta", "tier", "family",
})

PROVENANCE_EXTRA_META_KEYS = frozenset({
    "host", "gguf_sha256", "ctx_size", "gpu_layers", "cache_type_k", "cache_type_v",
    "git_sha", "loops_source", "kv_mode_source",
})
LEGACY_MANUAL_SOURCE_KEYS = frozenset({"loops_source", "kv_mode_source"})

GenerateFn = Callable[..., dict[str, Any]]

_BENCHMARK_ALIASES: dict[str, str] = {
    "lcb_quick": "lcb_v6_quick",
    "lcb_full": "lcb_v6_full",
    "lcb_v6_quick": "lcb_v6_quick",
    "lcb_v6_full": "lcb_v6_full",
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


def validate_extra_meta(extra_meta: dict[str, Any] | None) -> dict[str, Any] | None:
    """Valida metadados extras de topo sem permitir colisão com campos reservados."""
    if extra_meta is None:
        return None
    if not isinstance(extra_meta, dict):
        raise ValueError("extra_meta deve ser dict ou None")
    invalid_keys = [key for key in extra_meta if not isinstance(key, str) or not key.strip()]
    if invalid_keys:
        raise ValueError(f"extra_meta contém chaves inválidas: {invalid_keys!r}")
    collisions = sorted(set(extra_meta) & RESERVED_EXTRA_META_KEYS)
    if collisions:
        raise ValueError(f"extra_meta não pode sobrescrever campos reservados: {collisions}")
    try:
        # Normaliza pela representação JSON persistida para que a checagem de
        # retomada compare exatamente o que foi gravado no JSONL.
        return json.loads(json.dumps(extra_meta, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"extra_meta deve ser serializável em JSON: {exc}") from exc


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
    per_request_loops: bool = False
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


def _load_evalplus_tasks(bench: str) -> list[dict[str, Any]]:
    from lib.evals import EVALPLUS_PROTOCOL_ID, _load_evalplus_problems

    try:
        import evalplus.data  # Exige o protocolo diferencial com os testes plus.
        tasks = _load_evalplus_problems(bench)
    except Exception as exc:
        raise InfraError(f"Falha ao carregar {bench} com evalplus: {exc}") from exc

    for task in tasks:
        if "grader" not in task:
            raise InfraError(f"{task['task_id']}: faltam testes diferenciais do EvalPlus")
        evaluate = task["grader"]
        task["grader"] = lambda content, grade=evaluate: grade(content, None)[0]
        task["eval_protocol"] = EVALPLUS_PROTOCOL_ID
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


def _custom_tasks(benchmark: str, shard_index: int = 0, num_shards: int = 1,
                  limit: int | None = None) -> list[dict[str, Any]]:
    from lib.custom_bench import CUSTOM_PROTOCOL_ID, FAMILIES, INSTANCES_PER_FAMILY, make_problem

    # Mesma ordem de build_custom_suite, sem gerar os testes dos demais PCs.
    subset = "quick" if benchmark == "custom_v4" else "full"
    total = INSTANCES_PER_FAMILY[subset] * len(FAMILIES)
    tasks = []
    for position in range(shard_index, total, num_shards)[:limit]:
        index, family = divmod(position, len(FAMILIES))
        task = make_problem(FAMILIES[family], index)
        task["eval_protocol"] = CUSTOM_PROTOCOL_ID
        tasks.append(task)
    return tasks


def load_tasks(benchmark: str, *, tasks_file: str | Path | None = None) -> list[dict[str, Any]]:
    """Carrega a lista determinística de tarefas para o benchmark escolhido."""
    bench = normalize_benchmark(benchmark)
    if tasks_file is not None:
        return load_tasks_jsonl(tasks_file)
    if bench in ("custom_v4", "custom_v4_full"):
        return _custom_tasks(bench)
    if bench in ("lcb_v6_quick", "lcb_v6_full"):
        from lib.dory2_lcb import iter_tasks
        tasks = list(iter_tasks(bench.rsplit("_", 1)[1], require_tests=True))
        for task in tasks:
            task["eval_protocol"] = task["protocol_id"]
        return tasks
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


def _validate_existing_record(
    obj: Any,
    *,
    lineno: int,
    path: Path,
    config: EvalConfig,
    extra_meta: dict[str, Any] | None = None,
    legacy_matrix_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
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
    if obj.get("per_request_loops", False) != config.per_request_loops:
        raise ResumeIntegrityError(f"{path}:{lineno}: modo de loops incompatível")
    for name in ("temperature", "top_p", "shard_index", "num_shards"):
        if name in obj and obj[name] != getattr(config, name):
            raise ResumeIntegrityError(f"{path}:{lineno}: {name} incompatível na retomada")
    extra_meta = extra_meta or {}
    declared_source = "loops_source" in obj or "kv_mode_source" in obj
    effective_legacy_matrix_meta = None if declared_source else legacy_matrix_meta
    missing_provenance = sorted(
        key for key in PROVENANCE_EXTRA_META_KEYS
        if key in obj and key not in extra_meta
    )
    if missing_provenance:
        raise ResumeIntegrityError(
            f"{path}:{lineno}: metadados de procedência obrigatórios omitidos na retomada: "
            f"{missing_provenance}"
        )
    if effective_legacy_matrix_meta:
        omitted_legacy = sorted(
            key for key, value in effective_legacy_matrix_meta.items()
            if value is not None and key not in extra_meta
        )
        if omitted_legacy:
            raise ResumeIntegrityError(
                f"{path}:{lineno}: JSONL legado de matrix exige metadados do manifesto na retomada: "
                f"{omitted_legacy}"
            )
    for key, expected in extra_meta.items():
        if obj.get(key) != expected:
            if key not in obj and effective_legacy_matrix_meta is not None:
                if effective_legacy_matrix_meta.get(key) != expected:
                    raise ResumeIntegrityError(f"{path}:{lineno}: {key} incompatível com manifesto legado")
                continue
            if key in LEGACY_MANUAL_SOURCE_KEYS and expected == "manual_cli" and key not in obj:
                # JSONLs manuais anteriores à telemetria não tinham como declarar a origem.
                continue
            raise ResumeIntegrityError(f"{path}:{lineno}: {key} incompatível na retomada")
    return obj


def _legacy_matrix_meta_from_manifest(output_path: Path) -> dict[str, Any] | None:
    """Reconstrói procedência de JSONLs de matrix anteriores aos campos por registro."""
    manifest_path = output_path.parent / "run.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResumeIntegrityError(f"Manifesto ilegível ao lado de {output_path}: {exc}") from exc
    if not isinstance(manifest, dict) or not manifest.get("gguf_sha256"):
        return None
    meta: dict[str, Any] = {
        "git_sha": manifest.get("git_sha"),
        "gguf_sha256": manifest.get("gguf_sha256"),
        "ctx_size": manifest.get("context"),
        "gpu_layers": manifest.get("gpu_layers"),
        "cache_type_k": manifest.get("cache_type_k"),
        "cache_type_v": manifest.get("cache_type_v"),
        "loops_source": "matrix_server",
        "kv_mode_source": "matrix_server",
    }
    if manifest.get("host"):
        meta["host"] = manifest["host"]
    return meta


def load_existing_results(
    output_path: str | Path,
    config: EvalConfig,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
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
    legacy_matrix_meta = _legacy_matrix_meta_from_manifest(path)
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
            if is_last and not raw_line.endswith(b"\n"):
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

        record = _validate_existing_record(
            obj, lineno=lineno, path=path, config=config,
            extra_meta=extra_meta, legacy_matrix_meta=legacy_matrix_meta,
        )
        if record["task_id"] in records:
            raise ResumeIntegrityError(f"{path}:{lineno}: task_id duplicado")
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

    finish_reason = resp.get("finish_reason")
    if finish_reason is not None:
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            raise InfraError(f"Campo 'finish_reason' inválido para {task_id}: esperado str não vazio ou None")
        finish_reason = finish_reason.strip()
        if finish_reason.lower() in {"abort", "error"}:
            raise InfraError(
                f"Geração de {task_id} terminou com finish_reason={finish_reason!r}; "
                "isso é falha de infraestrutura, não erro do modelo"
            )

    validated = {
        "content": resp["content"],
        "reasoning": resp["reasoning"],
        "prompt_tokens": int(resp["prompt_tokens"]),
        "completion_tokens": int(resp["completion_tokens"]),
        "reasoning_tokens": None if rt is None else int(rt),
        "elapsed_s": float(resp["elapsed_s"]),
        "truncated": bool(resp["truncated"]),
        "empty": bool(resp["empty"]),
        "finish_reason": finish_reason,
    }
    if "meta" in resp:
        if not isinstance(resp["meta"], dict):
            raise InfraError(f"Campo 'meta' inválido para {task_id}: esperado dict")
        validated["meta"] = resp["meta"]
    return validated


def _call_generate_with_retries(
    generate_fn: GenerateFn,
    *,
    task_id: str,
    prompt: str,
    system_prompt: str | None,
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
                **({"num_loops": config.loops} if config.per_request_loops else {}),
                **({"system_prompt": system_prompt} if system_prompt else {}),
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
    return sb, str(task.get("eval_protocol", task.get("protocol_id", "sandbox_unit_tests")))


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrega métricas básicas sobre uma lista de registros de resultado."""
    total = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    truncated = sum(1 for r in records if r.get("truncated"))
    empty = sum(1 for r in records if r.get("empty"))
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in records)
    elapsed_s = round(sum(float(r.get("elapsed_s", 0.0)) for r in records), 4)
    reasoning_reported = sum(1 for r in records if r.get("reasoning_tokens") is not None)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "truncated": truncated,
        "empty": empty,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_elapsed_s": elapsed_s,
        "reasoning_tokens_reported": reasoning_reported,
        "reasoning_tokens_missing": total - reasoning_reported,
    }


def run_eval(
    config: EvalConfig,
    output_path: str | Path,
    *,
    tasks: list[dict[str, Any]] | None = None,
    tasks_file: str | Path | None = None,
    generate_fn: GenerateFn | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executa avaliação completa ou retomada para o shard configurado."""
    extra_meta = validate_extra_meta(extra_meta)
    out_path = Path(output_path)
    if tasks is None and tasks_file is None and config.benchmark in ("custom_v4", "custom_v4_full"):
        selected = _custom_tasks(config.benchmark, config.shard_index, config.num_shards, config.limit)
    else:
        all_tasks = tasks if tasks is not None else load_tasks(config.benchmark, tasks_file=tasks_file)
        selected = shard_tasks(
            all_tasks,
            shard_index=config.shard_index,
            num_shards=config.num_shards,
            limit=config.limit,
        )

    existing = load_existing_results(out_path, config, extra_meta=extra_meta)
    selected_ids = {str(task["task_id"]) for task in selected}
    if len(selected_ids) != len(selected):
        raise InfraError("task_id repetido no conjunto de avaliação")
    if existing.keys() - selected_ids:
        raise ResumeIntegrityError("A saída contém tarefas fora do shard selecionado")
    gen_fn: GenerateFn | None = None

    resumed_count = 0
    newly_evaluated = 0
    shard_records: list[dict[str, Any]] = []

    for task in selected:
        task_id = str(task["task_id"])
        task_spec = {key: value for key, value in task.items() if key != "grader"}
        if config.benchmark in ("custom_v4", "custom_v4_full") and "cases" in task:
            # O timeout local depende da duração da referência na máquina.
            task_spec.pop("sandbox_kwargs", None)
            task_spec.pop("cases")  # test_code já inclui todos os casos.
        fingerprint = hashlib.sha256(json.dumps(task_spec, sort_keys=True, default=str).encode()).hexdigest()
        if task_id in existing:
            if existing[task_id].get("task_sha256", fingerprint) != fingerprint:
                raise ResumeIntegrityError(f"Tarefa alterada na retomada: {task_id}")
            shard_records.append(existing[task_id])
            resumed_count += 1
            continue

        if gen_fn is None:
            gen_fn = _resolve_generate_fn(generate_fn)

        gen = _call_generate_with_retries(
            gen_fn,
            task_id=task_id,
            prompt=str(task["prompt"]),
            system_prompt=task.get("system_prompt"),
            config=config,
        )

        content = gen["content"]
        sb, eval_protocol = evaluate_candidate(task, content)
        if sb.error_type in {"NoTests", "InfraError", "SandboxInfraError", "SandboxError", "RunnerError"}:
            raise InfraError(f"Falha no sandbox de {task_id}: {sb.error_type}")

        record: dict[str, Any] = {
            "task_id": task_id,
            "task_sha256": fingerprint,
            "benchmark": config.benchmark,
            "arm": config.arm,
            "seed": config.seed,
            "passed": bool(sb.passed),
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "reasoning_tokens": gen["reasoning_tokens"],
            "reasoning_tokens_reported": gen["reasoning_tokens"] is not None,
            "finish_reason": gen["finish_reason"],
            "elapsed_s": round(gen["elapsed_s"], 4),
            "truncated": gen["truncated"],
            "empty": gen["empty"],
            "model": config.model,
            "loops": config.loops,
            "kv_mode": config.kv_mode,
            "thinking": config.thinking,
            "per_request_loops": config.per_request_loops,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "shard_index": config.shard_index,
            "num_shards": config.num_shards,
            "eval_protocol": eval_protocol,
            "sandbox_timeout_s": task.get("sandbox_kwargs", {}).get("timeout_s"),
            "eval_elapsed_s": round(float(sb.elapsed_s), 4),
            "timed_out": bool(sb.timed_out),
            "memory_exceeded": bool(sb.memory_exceeded),
            "error_type": sb.error_type,
            "error_detail": (sb.stderr or "")[:400] if not sb.passed else None,
            "content": content,
            "reasoning": gen["reasoning"],
        }
        if extra_meta:
            record.update(extra_meta)
        if isinstance(gen.get("meta"), dict):
            record["meta"] = gen["meta"]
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
            "per_request_loops": config.per_request_loops,
            "shard_index": config.shard_index,
            "num_shards": config.num_shards,
            "resumed": resumed_count,
            "newly_evaluated": newly_evaluated,
            "output_path": str(out_path),
        }
    )
    return summary
