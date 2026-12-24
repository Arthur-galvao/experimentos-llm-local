"""LiveCodeBench v6 (`quick` / `full`) support for Dory 2.0 evaluation pipelines.

Thin, CPU-only wrapper over the existing `lib.evals` loader/prompting and `lib.sandbox`
isolated execution engine, exposing standardized `iter_tasks(split)` and `score(task, content)`
interfaces for the central Dory 2.0 runner.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import evals as _evals
from .sandbox import SandboxResult, check_solution

LCB_SPLITS: tuple[str, str] = ("quick", "full")
DEFAULT_QUICK_PATH: Path = _evals.DEFAULT_LCB_QUICK_PATH
DEFAULT_QUICK_SIZE: int = 200
DEFAULT_VERSION_TAG: str = "release_v6"
DEFAULT_TIMEOUT_S: float = _evals.LCB_TIMEOUT_PER_TEST_S
DEFAULT_MAX_MEMORY_MB: int = 4096

LCB_PROTOCOL_ID: str = _evals.LCB_PROTOCOL_ID
LCB_SYSTEM_MESSAGE: str = _evals.LCB_SYSTEM_MESSAGE
LCB_SCHEMA_VERSION: int = _evals.LCB_SCHEMA_VERSION

DORY2_OFFICIAL_MODEL: str = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"


class LCBIntegrityError(ValueError):
    """LiveCodeBench input is corrupt, incomplete, or unsafe for official evaluation."""

# Official NVIDIA README scores on LiveCodeBench v6 by recurrent loop count K (sha d6a003a079).
DORY2_OFFICIAL_LCB_V6_SCORES: dict[int, float] = {
    1: 57.8,
    2: 72.8,
    3: 76.0,
    4: 77.4,
}


class _RestrictedLCBUnpickler(pickle.Unpickler):
    """Pickle reader for plain data only: never resolves classes or globals."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"global/class loading is forbidden: {module}.{name}")


def _restricted_pickle_loads(data: bytes) -> Any:
    return _RestrictedLCBUnpickler(io.BytesIO(data)).load()


def _normalize_lcb_cases(
    parsed: Any,
    *,
    strict: bool = False,
    field_name: str = "test_cases",
) -> list[dict[str, str]]:
    if isinstance(parsed, bytes):
        try:
            parsed = parsed.decode("utf-8")
        except UnicodeDecodeError as exc:
            if strict:
                raise LCBIntegrityError(f"{field_name}: payload bytes are not valid UTF-8") from exc
            return []
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError as exc:
            if strict:
                raise LCBIntegrityError(f"{field_name}: embedded JSON is malformed") from exc
            return []
    if not isinstance(parsed, list):
        if strict:
            raise LCBIntegrityError(f"{field_name}: expected list[dict] test payload, got {type(parsed).__name__}")
        return []

    out: list[dict[str, str]] = []
    for idx, tc in enumerate(parsed):
        if not isinstance(tc, dict) or "input" not in tc or "output" not in tc:
            if strict:
                raise LCBIntegrityError(f"{field_name}[{idx}]: expected object with input/output")
            continue
        inp, expected = tc.get("input"), tc.get("output")
        if strict and (not isinstance(inp, str) or not isinstance(expected, str)):
            raise LCBIntegrityError(f"{field_name}[{idx}]: input/output must be strings")
        out.append({"input": str(inp), "output": str(expected)})
    return out


def _decode_error(strict: bool, message: str, exc: Exception | None = None) -> list[dict[str, str]]:
    if strict:
        raise LCBIntegrityError(message) from exc
    return []


def _decode_lcb_test_cases_restricted(
    raw_field: Any,
    *,
    strict: bool = False,
    field_name: str = "test_cases",
) -> list[dict[str, str]]:
    """Decode official LCB test fields without ever loading pickle globals/classes.

    With ``strict=True`` (used by the official task pipeline), a non-empty corrupt
    payload raises `LCBIntegrityError` instead of silently becoming zero tests.
    The permissive default is kept only for direct forensic inspection of data.
    """
    if raw_field is None or raw_field == "":
        return []
    if isinstance(raw_field, list):
        return _normalize_lcb_cases(raw_field, strict=strict, field_name=field_name)
    if not isinstance(raw_field, str):
        return _decode_error(strict, f"{field_name}: expected string/list payload, got {type(raw_field).__name__}")

    text = raw_field.strip()
    if not text:
        return []
    try:
        parsed_json = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        return _normalize_lcb_cases(parsed_json, strict=strict, field_name=field_name)

    try:
        decompressed = zlib.decompress(base64.b64decode(text.encode("utf-8")))
    except Exception as exc:
        return _decode_error(strict, f"{field_name}: corrupt base64/zlib payload", exc)

    parsed: Any
    try:
        parsed = json.loads(decompressed.decode("utf-8"))
    except Exception:
        try:
            parsed = _restricted_pickle_loads(decompressed)
        except Exception as exc:
            return _decode_error(strict, f"{field_name}: corrupt or unsupported pickle/JSON payload", exc)
    return _normalize_lcb_cases(parsed, strict=strict, field_name=field_name)


def _load_lcb_v6_dataset_restricted(version_tag: str = DEFAULT_VERSION_TAG) -> list[dict[str, Any]]:
    """Load LCB rows through `lib.evals._iter_lcb_rows` using restricted pickle decoding."""
    items: list[dict[str, Any]] = []
    for row in _evals._iter_lcb_rows(version_tag):
        q_id = str(row.get("question_id") or row.get("id") or len(items))
        all_tests = _decode_lcb_test_cases_restricted(
            row.get("public_test_cases"), strict=True, field_name=f"{q_id}.public_test_cases"
        ) + _decode_lcb_test_cases_restricted(
            row.get("private_test_cases"), strict=True, field_name=f"{q_id}.private_test_cases"
        )
        items.append(
            {
                "question_id": q_id,
                "question_title": str(row.get("question_title", "")),
                "question_content": str(row.get("question_content", "")),
                "starter_code": str(row.get("starter_code", "") or ""),
                "contest_date": str(row.get("contest_date", "") or ""),
                "difficulty": str(row.get("difficulty", "") or ""),
                "io_examples": all_tests,
                "fn_name": _evals._lcb_fn_name(row.get("metadata")),
                "lcb_schema": LCB_SCHEMA_VERSION,
            }
        )
    return items


def _quick_cache_is_current(path: str | Path, expected_n: int = DEFAULT_QUICK_SIZE) -> bool:
    try:
        cached = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(cached, list) or len(cached) < expected_n:
        return False
    for item in cached:
        if not isinstance(item, dict):
            return False
        if "io_examples" in item and item.get("lcb_schema") != LCB_SCHEMA_VERSION:
            return False
        try:
            if not _extract_io_examples(item):
                return False
        except LCBIntegrityError:
            return False
    return True


def benchmark_name(split: str) -> str:
    """Return canonical benchmark identifier for `split` (`'quick'` or `'full'`)."""
    if split not in LCB_SPLITS:
        raise ValueError(f"Unsupported LiveCodeBench split {split!r}; expected one of {LCB_SPLITS}")
    return f"lcb_v6_{split}"


def _extract_io_examples(item: dict[str, Any]) -> list[dict[str, str]]:
    """Return normalized IO test cases, failing closed on corrupt official evidence."""
    qid = str(item.get("task_id") or item.get("question_id") or item.get("id") or "<unknown>")
    if "io_examples" in item and item["io_examples"] is not None:
        return _decode_lcb_test_cases_restricted(
            item["io_examples"], strict=True, field_name=f"{qid}.io_examples"
        )
    pub = _decode_lcb_test_cases_restricted(
        item.get("public_test_cases"), strict=True, field_name=f"{qid}.public_test_cases"
    )
    priv = _decode_lcb_test_cases_restricted(
        item.get("private_test_cases"), strict=True, field_name=f"{qid}.private_test_cases"
    )
    return pub + priv


def _extract_fn_name(item: dict[str, Any]) -> str | None:
    """Return functional-mode entry point (`func_name`) or `None` for stdin/stdout tasks."""
    if "fn_name" in item:
        fn = item.get("fn_name")
        return str(fn) if fn else None
    return _evals._lcb_fn_name(item.get("metadata"))


def build_task(
    item: dict[str, Any],
    *,
    split: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
) -> dict[str, Any]:
    """Convert a raw or cached `lib.evals` LCB item into a standardized task dict."""
    bench = benchmark_name(split)
    task_id = str(item.get("task_id") or item.get("question_id") or item.get("id") or "")
    if not task_id:
        raise ValueError("LCB item is missing `question_id` / `task_id`")

    starter = str(item.get("starter_code", "") or "")
    q_content = str(item.get("question_content", "") or "")
    prompt = (
        str(item["prompt"])
        if item.get("prompt")
        else _evals._build_lcb_prompt(q_content, starter)
    )
    io_examples = _extract_io_examples(item)
    fn_name = _extract_fn_name(item)

    return {
        "task_id": task_id,
        "prompt": prompt,
        "system_prompt": str(item.get("system_prompt") or LCB_SYSTEM_MESSAGE),
        "benchmark": bench,
        "split": split,
        "protocol_id": LCB_PROTOCOL_ID,
        "question_title": str(item.get("question_title", "") or ""),
        "contest_date": str(item.get("contest_date", "") or ""),
        "difficulty": str(item.get("difficulty", "") or ""),
        "starter_code": starter,
        "fn_name": fn_name,
        "io_examples": io_examples,
        "n_tests": len(io_examples),
        "sandbox_kwargs": {
            "timeout_s": float(timeout_s),
            "max_memory_mb": int(max_memory_mb),
        },
    }


def iter_tasks(
    split: str = "quick",
    *,
    quick_path: str | Path = DEFAULT_QUICK_PATH,
    n_quick: int = DEFAULT_QUICK_SIZE,
    version_tag: str = DEFAULT_VERSION_TAG,
    force_rebuild: bool = False,
    preloaded_items: list[dict[str, Any]] | None = None,
    limit: int | None = None,
    difficulty: str | None = None,
    require_tests: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_memory_mb: int = DEFAULT_MAX_MEMORY_MB,
) -> Iterator[dict[str, Any]]:
    """Yield LiveCodeBench v6 tasks for `split` in `('quick', 'full')`.

    - `quick`: fixed `n_quick` (default 200) most recent `release_v6` problems sorted by
      `(contest_date, question_id)` descending via `lib.evals.build_lcb_quick_split`.
    - `full`: complete `release_v6` dataset loaded with restricted pickle deserialization.

    Each yielded dict follows the common Tasks JSONL interface `{task_id, prompt, ...}`
    and carries all metadata needed by `score(task, content)`. Tasks with zero valid tests
    fail closed by default; pass `require_tests=False` only for forensic inspection, never official evidence.
    """
    benchmark_name(split)  # validates split early
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if n_quick <= 0:
        raise ValueError(f"n_quick must be > 0, got {n_quick}")

    if split == "quick":
        items_for_split = preloaded_items
        cache_current = _quick_cache_is_current(quick_path, n_quick)
        if items_for_split is None and (force_rebuild or not cache_current):
            items_for_split = _load_lcb_v6_dataset_restricted(version_tag=version_tag)
        raw_items = _evals.build_lcb_quick_split(
            output_path=quick_path,
            n_problems=n_quick,
            version_tag=version_tag,
            force=force_rebuild or not cache_current,
            # A valid cache returns before this value is used; otherwise the restricted load above
            # is supplied. Either way `build_lcb_quick_split` never falls back to its unsafe loader.
            preloaded_items=items_for_split if items_for_split is not None else [],
        )
        if len(raw_items) < n_quick:
            raise LCBIntegrityError(
                f"LCB quick split is incomplete: {len(raw_items)} < canonical n_quick={n_quick}"
            )
        if len(raw_items) > n_quick:
            raw_items = raw_items[:n_quick]
    else:
        raw_items = (
            list(preloaded_items)
            if preloaded_items is not None
            else _load_lcb_v6_dataset_restricted(version_tag=version_tag)
        )

    diff_filter = difficulty.strip().lower() if difficulty else None
    yielded = 0
    for item in raw_items:
        task = build_task(
            item,
            split=split,
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
        )
        if diff_filter is not None and task["difficulty"].strip().lower() != diff_filter:
            continue
        if require_tests and task["n_tests"] == 0:
            raise LCBIntegrityError(
                f"LCB task {task['task_id']!r} has zero valid tests; refusing official evaluation evidence"
            )
        yield task
        yielded += 1
        if limit is not None and yielded >= limit:
            break


def strip_thinking(content: str) -> str:
    """Strip `<think>...</think>` reasoning span, returning only the final answer text.

    Matches `lib.evals` semantics: an unclosed `<think>` block (truncated reasoning)
    yields an empty string so draft code inside CoT is never graded as a final answer.
    """
    if not content:
        return ""
    if "</think>" in content:
        return content.rsplit("</think>", 1)[1]
    if "<think>" in content:
        return ""
    return content


def score_detailed(
    task: dict[str, Any],
    content: str,
    *,
    timeout_s: float | None = None,
    max_memory_mb: int | None = None,
) -> SandboxResult:
    """Grade `content` against all tests of `task` in `lib.sandbox` and return `SandboxResult`."""
    io_examples = _extract_io_examples(task)
    if not io_examples:
        raise LCBIntegrityError(
            f"LCB task {task.get('task_id', '<unknown>')!r} has zero valid tests; refusing official scoring"
        )
    fn_name = _extract_fn_name(task)
    sb_cfg = task.get("sandbox_kwargs") or {}
    eff_timeout = float(timeout_s if timeout_s is not None else sb_cfg.get("timeout_s", DEFAULT_TIMEOUT_S))
    eff_mem = int(
        max_memory_mb if max_memory_mb is not None else sb_cfg.get("max_memory_mb", DEFAULT_MAX_MEMORY_MB)
    )

    answer = strip_thinking(content or "")
    return check_solution(
        answer,
        io_examples=io_examples,
        fn_name=fn_name,
        timeout_s=eff_timeout,
        max_memory_mb=eff_mem,
    )


def score(
    task: dict[str, Any],
    content: str,
    *,
    timeout_s: float | None = None,
    max_memory_mb: int | None = None,
) -> bool:
    """Return `True` iff `content` passes all LiveCodeBench tests of `task` in the sandbox."""
    return bool(
        score_detailed(
            task,
            content,
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
        ).passed
    )


def export_tasks_jsonl(tasks: Iterable[dict[str, Any]], output_path: str | Path) -> int:
    """Write tasks to JSONL only after validating the complete task iterator."""
    task_list = list(tasks)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as fh:
        for task in task_list:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts, skipping blank lines."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_result_record(
    *,
    task: dict[str, Any],
    passed: bool,
    arm: str,
    seed: int,
    model: str,
    loops: int,
    kv_mode: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: int | None = None,
    elapsed_s: float = 0.0,
    truncated: bool = False,
    empty: bool = False,
    error_type: str | None = None,
) -> dict[str, Any]:
    """Build a Result JSONL record matching the common Dory 2.0 coordinator schema."""
    return {
        "task_id": str(task["task_id"]),
        "benchmark": str(task.get("benchmark") or benchmark_name(str(task.get("split", "quick")))),
        "arm": str(arm),
        "seed": int(seed),
        "passed": bool(passed),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "reasoning_tokens": int(reasoning_tokens) if reasoning_tokens is not None else None,
        "elapsed_s": float(elapsed_s),
        "truncated": bool(truncated),
        "empty": bool(empty),
        "model": str(model),
        "loops": int(loops),
        "kv_mode": str(kv_mode),
        "protocol_id": str(task.get("protocol_id") or LCB_PROTOCOL_ID),
        "n_tests": int(task.get("n_tests", len(_extract_io_examples(task)))),
        "error_type": error_type,
    }


def score_predictions_jsonl(
    tasks_path: str | Path,
    predictions_path: str | Path,
    output_path: str | Path,
    *,
    arm: str = "default",
    seed: int = 0,
    model: str = DORY2_OFFICIAL_MODEL,
    loops: int = 2,
    kv_mode: str = "per_loop",
    timeout_s: float | None = None,
    max_memory_mb: int | None = None,
) -> dict[str, Any]:
    """Score predictions JSONL against tasks JSONL and emit Result JSONL (one row per task).

    Each prediction row must contain `task_id` and `content` (or `completion`). Optional fields
    (`arm`, `seed`, `model`, `loops`, `kv_mode`, `prompt_tokens`, `completion_tokens`,
    `reasoning_tokens`, `elapsed_s`, `truncated`) override CLI/default values when present.
    """
    tasks = load_jsonl(tasks_path)
    for task in tasks:
        if not _extract_io_examples(task):
            raise LCBIntegrityError(
                f"LCB task {task.get('task_id', '<unknown>')!r} has zero valid tests; refusing to emit official results"
            )
    preds_by_id: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(predictions_path):
        tid = str(row.get("task_id", ""))
        if tid:
            preds_by_id[tid] = row

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_passed = 0
    errors: Counter[str] = Counter()

    with out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            tid = str(task["task_id"])
            pred = preds_by_id.get(tid, {})
            raw_content = pred.get("content")
            if raw_content is None:
                raw_content = pred.get("completion", "")
            content = str(raw_content or "")
            cleaned = strip_thinking(content)
            is_empty = not cleaned.strip()
            is_truncated = bool(
                pred.get("truncated", ("<think>" in content and "</think>" not in content))
            )

            sb = score_detailed(
                task,
                content,
                timeout_s=timeout_s,
                max_memory_mb=max_memory_mb,
            )
            if sb.passed:
                n_passed += 1
            elif sb.error_type:
                errors[sb.error_type] += 1

            rec = make_result_record(
                task=task,
                passed=sb.passed,
                arm=str(pred.get("arm", arm)),
                seed=int(pred.get("seed", seed)),
                model=str(pred.get("model", model)),
                loops=int(pred.get("loops", loops)),
                kv_mode=str(pred.get("kv_mode", kv_mode)),
                prompt_tokens=int(pred.get("prompt_tokens", 0)),
                completion_tokens=int(pred.get("completion_tokens", 0)),
                reasoning_tokens=(
                    int(pred["reasoning_tokens"])
                    if pred.get("reasoning_tokens") is not None
                    else None
                ),
                elapsed_s=float(pred.get("elapsed_s", sb.elapsed_s)),
                truncated=is_truncated,
                empty=is_empty,
                error_type=sb.error_type,
            )
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_total = len(tasks)
    return {
        "n_total": n_total,
        "n_passed": n_passed,
        "pass1": round(n_passed / n_total, 6) if n_total else 0.0,
        "error_counts": dict(errors),
        "output_path": str(out),
    }
