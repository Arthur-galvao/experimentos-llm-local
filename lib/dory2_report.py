"""Paired statistical reporting for Dory2.0 evaluation JSONL results (stdlib only).

Aggregates standard per-task Result JSONL records:
    {
        "task_id": str,
        "benchmark": str,
        "arm": str,
        "seed": int,
        "passed": bool,
        "prompt_tokens": int,
        "completion_tokens": int,
        "reasoning_tokens": int | None,
        "elapsed_s": float,
        "truncated": bool,
        "empty": bool,
        "model": str,
        "loops": int,
        "kv_mode": str,
        ...
    }

Enforces strict pairing by ``(benchmark, task_id, seed)``, rejects duplicates,
missing pairs, and mixed evaluation protocols, handles zeros and unknown/null
fields safely, and exports JSON-safe reports (no NaN/Infinity).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

SCHEMA_VERSION = "dory2.report.v1"

PROTOCOL_FIELDS = (
    "max_tokens",
    "temperature",
    "top_p",
    "protocol",
    "eval_protocol",
    "protocol_version",
    "dataset_version",
    "harness",
    "protocol_id",
)

# Runtime/placement fields that make latency non-comparable when a pair is not
# executed under the same controlled conditions. Absence in both arms remains
# compatible with older JSONLs; asymmetric presence is always rejected.
PAIRWISE_CONTROL_FIELDS = (
    "host",
    "gguf_sha256",
    "ctx_size",
    "gpu_layers",
    "shard_index",
    "num_shards",
)


class ReportValidationError(ValueError):
    """Base error for invalid, duplicate, incomplete, or mismatched eval inputs."""


class DuplicateKeyError(ReportValidationError):
    """Raised when duplicate (arm, benchmark, task_id, seed) records are found."""


class MissingArmError(ReportValidationError):
    """Raised when the requested baseline or candidate arm is absent."""


class MissingPairError(ReportValidationError):
    """Raised when baseline and candidate do not share the exact same key set."""


class ProtocolMismatchError(ReportValidationError):
    """Raised when records mix evaluation protocols within a benchmark or pair."""


@dataclass(frozen=True)
class EvalRecord:
    task_id: str
    benchmark: str
    arm: str
    seed: int
    passed: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    elapsed_s: float
    truncated: bool
    empty: bool
    model: str
    loops: int | None
    kv_mode: str
    protocol: str
    source: str = ""
    thinking: bool | str | None = None
    task_sha256: str | None = None
    shard_index: int | None = None
    num_shards: int | None = None
    generation_config: tuple = ()
    max_completion_tokens: int | None = None
    dynamic_loops: bool = False
    row_sha256: str = ""
    host: str | None = None
    gguf_sha256: str | None = None
    ctx_size: int | None = None
    gpu_layers: int | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    synthetic: bool | None = None
    pilot_only: bool | None = None
    dry_run: bool | None = None
    demo: bool | str | None = None

    @property
    def pair_key(self) -> tuple[str, str, int]:
        return (self.benchmark, self.task_id, self.seed)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _require_str(row: dict[str, Any], field: str, ctx: str) -> str:
    val = row.get(field)
    if not isinstance(val, str) or not val.strip():
        raise ReportValidationError(f"{ctx}: field '{field}' must be a non-empty string")
    return val.strip()


def _optional_str(row: dict[str, Any], field: str, default: str = "unknown") -> str:
    val = row.get(field)
    if val is None:
        return default
    if not isinstance(val, str):
        return str(val).strip() or default
    s = val.strip()
    return s if s else default


def _optional_nonempty_str(row: dict[str, Any], field: str, ctx: str) -> str | None:
    val = row.get(field)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ReportValidationError(f"{ctx}: field '{field}' must be a non-empty string or null")
    return val.strip()


def _optional_bool(row: dict[str, Any], field: str, ctx: str) -> bool | None:
    val = row.get(field)
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ReportValidationError(f"{ctx}: field '{field}' must be a boolean or null")
    return val


def _optional_demo_marker(row: dict[str, Any], ctx: str) -> bool | str | None:
    val = row.get("demo")
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip():
        return val.strip()
    raise ReportValidationError(f"{ctx}: field 'demo' must be a boolean, non-empty string, or null")


def _normalize_json_value(value: Any, ctx: str) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReportValidationError(f"{ctx}: non-finite float is not valid JSON evidence")
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(v, ctx) for v in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, val in value.items():
            if not isinstance(key, str):
                raise ReportValidationError(f"{ctx}: JSON object keys must be strings")
            out[key] = _normalize_json_value(val, f"{ctx}.{key}")
        return out
    raise ReportValidationError(
        f"{ctx}: unsupported value of type {type(value).__name__} in JSON evidence"
    )


def canonical_json_dumps(value: Any, *, ctx: str = "evidence") -> str:
    """Serialize a JSON-compatible value deterministically for integrity hashes."""
    normalized = _normalize_json_value(value, ctx)
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json_value(value: Any, *, ctx: str = "evidence") -> str:
    return hashlib.sha256(canonical_json_dumps(value, ctx=ctx).encode("utf-8")).hexdigest()


def sha256_strings(values: Iterable[str]) -> str:
    """Digest a set/list of strings independent of input ordering."""
    return sha256_json_value(sorted(str(v) for v in values), ctx="string-list")


def marker_is_true(value: Any) -> bool:
    """Interpret explicit evidence markers conservatively without accepting schema types in parse_record."""
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none", "null")
    return bool(value)


def evidence_markers_from_row(row: dict[str, Any]) -> dict[str, bool]:
    """Return the non-promotable evidence markers present in a raw JSONL row."""
    dry_run = row.get("dry_run")
    if dry_run is None:
        dry_run = row.get("dry-run")
    return {
        "synthetic": marker_is_true(row.get("synthetic")),
        "pilot_only": marker_is_true(row.get("pilot_only")),
        "dry_run": marker_is_true(dry_run),
        "demo": marker_is_true(row.get("demo")),
    }


def _iter_generation_cap_fields(value: Any, path: str) -> Iterable[tuple[str, Any]]:
    """Yield ``(path, value)`` for cap keys in nested JSON objects.

    The value of a cap key is yielded atomically: a list/dict assigned directly to
    `max_tokens` is malformed input, not a container of alternate caps. Lists are
    still traversed when they contain nested metadata objects.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in ("max_tokens", "max_new_tokens"):
                yield child_path, child
            elif isinstance(child, (dict, list)):
                yield from _iter_generation_cap_fields(child, child_path)
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            if isinstance(child, (dict, list)):
                child_path = f"{path}[{idx}]"
                yield from _iter_generation_cap_fields(child, child_path)


def extract_max_completion_tokens(row: dict[str, Any], ctx: str = "row") -> int | None:
    """Extract the canonical generation cap from top-level or nested JSON metadata.

    `max_tokens` and `max_new_tokens` are accepted aliases anywhere in the row.
    Repeated fields are allowed only when all values agree; contradictory or
    malformed caps make the evidence invalid instead of letting one arm silently
    run with a smaller budget.
    """
    values: list[tuple[str, int]] = []
    for path, value in _iter_generation_cap_fields(row, ""):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ReportValidationError(
                f"{ctx}: field '{path}' must be an integer generation cap > 0, got {value!r}"
            )
        values.append((path, value))
    if not values:
        return None
    distinct = sorted({value for _, value in values})
    if len(distinct) != 1:
        shown = ", ".join(f"{path}={value}" for path, value in values)
        raise ReportValidationError(f"{ctx}: contradictory max_tokens/max_new_tokens caps ({shown})")
    return values[0][1]


def _require_bool(row: dict[str, Any], field: str, ctx: str) -> bool:
    val = row.get(field)
    if not isinstance(val, bool):
        raise ReportValidationError(f"{ctx}: field '{field}' must be a boolean")
    return val


def _require_int(row: dict[str, Any], field: str, ctx: str, *, min_value: int | None = None) -> int:
    val = row.get(field)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ReportValidationError(f"{ctx}: field '{field}' must be an integer")
    if min_value is not None and val < min_value:
        raise ReportValidationError(f"{ctx}: field '{field}' must be >= {min_value}, got {val}")
    return val


def _optional_nonneg_int(row: dict[str, Any], field: str, ctx: str) -> int | None:
    val = row.get(field)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ReportValidationError(f"{ctx}: field '{field}' must be an integer or null")
    if val < 0:
        raise ReportValidationError(f"{ctx}: field '{field}' must be >= 0, got {val}")
    return val


def _require_nonneg_float(row: dict[str, Any], field: str, ctx: str) -> float:
    val = row.get(field)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ReportValidationError(f"{ctx}: field '{field}' must be a number")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ReportValidationError(f"{ctx}: field '{field}' must be finite and >= 0, got {val}")
    return fval


def _extract_protocol(row: dict[str, Any]) -> str:
    # Generation caps are paired evidence, not benchmark protocol identity: asymmetric
    # caps must reach the gate so it can compare both arms instead of collapsing here.
    parts: list[str] = []
    for key in PROTOCOL_FIELDS:
        if key in ("max_tokens", "max_new_tokens"):
            continue
        if key in row and row[key] is not None:
            text = str(row[key]).strip()
            if text:
                parts.append(f"{key}={text}")
    if not parts:
        return "unknown"
    return "|".join(parts)


def parse_record(row: dict[str, Any], *, source: str = "", warnings: list[str] | None = None) -> EvalRecord:
    """Validate and parse a single raw JSON object into an EvalRecord."""
    if not isinstance(row, dict):
        raise ReportValidationError(f"{source or 'row'}: expected JSON object")
    ctx = source or "row"
    row_sha256 = sha256_json_value(row, ctx=ctx)

    task_id = _require_str(row, "task_id", ctx)
    arm = _require_str(row, "arm", ctx)
    seed = _require_int(row, "seed", ctx)
    passed = _require_bool(row, "passed", ctx)
    prompt_tokens = _require_int(row, "prompt_tokens", ctx, min_value=0)
    completion_tokens = _require_int(row, "completion_tokens", ctx, min_value=0)
    reasoning_tokens = _optional_nonneg_int(row, "reasoning_tokens", ctx)
    elapsed_s = _require_nonneg_float(row, "elapsed_s", ctx)
    truncated = _require_bool(row, "truncated", ctx)
    empty = _require_bool(row, "empty", ctx)

    raw_bench = row.get("benchmark")
    if raw_bench is None or (isinstance(raw_bench, str) and not raw_bench.strip()):
        benchmark = "unknown"
        if warnings is not None:
            warnings.append(f"{ctx}: missing/empty 'benchmark' normalized to 'unknown'")
    elif isinstance(raw_bench, str):
        benchmark = raw_bench.strip()
    else:
        raise ReportValidationError(f"{ctx}: field 'benchmark' must be a string")

    model = _optional_str(row, "model", default="unknown")
    kv_mode = _optional_str(row, "kv_mode", default="unknown")

    raw_loops = row.get("loops")
    if raw_loops is None:
        loops: int | None = None
    elif isinstance(raw_loops, bool) or not isinstance(raw_loops, int) or raw_loops < 1:
        raise ReportValidationError(f"{ctx}: field 'loops' must be an integer >= 1 or null")
    else:
        loops = raw_loops

    raw_thinking = row.get("thinking")
    if raw_thinking is None:
        thinking: bool | str | None = None
    elif isinstance(raw_thinking, bool):
        thinking = raw_thinking
    elif isinstance(raw_thinking, str) and raw_thinking.strip():
        thinking = raw_thinking.strip()
    else:
        raise ReportValidationError(f"{ctx}: field 'thinking' must be a boolean, non-empty string, or null")

    raw_sha = row.get("task_sha256")
    if raw_sha is None:
        task_sha256: str | None = None
    elif isinstance(raw_sha, str) and raw_sha.strip():
        task_sha256 = raw_sha.strip()
    else:
        raise ReportValidationError(f"{ctx}: field 'task_sha256' must be a non-empty string or null")

    shard_index = _optional_nonneg_int(row, "shard_index", ctx)
    raw_num_shards = row.get("num_shards")
    if raw_num_shards is None:
        num_shards: int | None = None
    elif isinstance(raw_num_shards, bool) or not isinstance(raw_num_shards, int) or raw_num_shards < 1:
        raise ReportValidationError(f"{ctx}: field 'num_shards' must be an integer >= 1 or null")
    else:
        num_shards = raw_num_shards

    if (shard_index is None) != (num_shards is None):
        raise ReportValidationError(
            f"{ctx}: 'shard_index' and 'num_shards' must either both be provided or both be null/absent"
        )
    if shard_index is not None and num_shards is not None and shard_index >= num_shards:
        raise ReportValidationError(
            f"{ctx}: 'shard_index' ({shard_index}) must be < 'num_shards' ({num_shards})"
        )

    host = _optional_nonempty_str(row, "host", ctx)
    gguf_sha256 = _optional_nonempty_str(row, "gguf_sha256", ctx)
    cache_type_k = _optional_nonempty_str(row, "cache_type_k", ctx)
    cache_type_v = _optional_nonempty_str(row, "cache_type_v", ctx)
    ctx_size = _optional_nonneg_int(row, "ctx_size", ctx)
    if ctx_size == 0:
        raise ReportValidationError(f"{ctx}: field 'ctx_size' must be positive when provided")
    gpu_layers = _optional_nonneg_int(row, "gpu_layers", ctx)
    synthetic = _optional_bool(row, "synthetic", ctx)
    pilot_only = _optional_bool(row, "pilot_only", ctx)
    dry_run = _optional_bool(row, "dry_run", ctx)
    dry_run_hyphen = _optional_bool(row, "dry-run", ctx)
    if dry_run is not None and dry_run_hyphen is not None and dry_run != dry_run_hyphen:
        raise ReportValidationError(f"{ctx}: fields 'dry_run' and 'dry-run' disagree")
    if dry_run is None:
        dry_run = dry_run_hyphen
    demo = _optional_demo_marker(row, ctx)

    max_completion_tokens = extract_max_completion_tokens(row, ctx)
    protocol = _extract_protocol(row)

    return EvalRecord(
        task_id=task_id,
        benchmark=benchmark,
        arm=arm,
        seed=seed,
        passed=passed,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        elapsed_s=elapsed_s,
        truncated=truncated,
        empty=empty,
        model=model,
        loops=loops,
        kv_mode=kv_mode,
        protocol=protocol,
        source=source,
        thinking=thinking,
        task_sha256=task_sha256,
        shard_index=shard_index,
        num_shards=num_shards,
        generation_config=(max_completion_tokens, row.get("temperature"), row.get("top_p"),
                           row.get("per_request_loops", False)),
        max_completion_tokens=max_completion_tokens,
        dynamic_loops=bool(row.get("dynamic_loops", False)),
        row_sha256=row_sha256,
        host=host,
        gguf_sha256=gguf_sha256,
        ctx_size=ctx_size,
        gpu_layers=gpu_layers,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        synthetic=synthetic,
        pilot_only=pilot_only,
        dry_run=dry_run,
        demo=demo,
    )


def load_jsonl_files(paths: Sequence[Path | str], warnings: list[str] | None = None) -> list[EvalRecord]:
    """Load and validate records from one or more JSONL files."""
    if not paths:
        raise ReportValidationError("At least one input JSONL file is required")
    records: list[EvalRecord] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise ReportValidationError(f"Input file not found: {path}")
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ReportValidationError(f"{path}: empty JSONL file")
        file_count = 0
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            ctx = f"{path}:{lineno}"
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ReportValidationError(f"{ctx}: invalid JSON ({exc})") from exc
            records.append(parse_record(obj, source=ctx, warnings=warnings))
            file_count += 1
        if file_count == 0:
            raise ReportValidationError(f"{path}: no JSONL records found")
    return records


def index_by_arm(records: Iterable[EvalRecord]) -> dict[str, dict[tuple[str, str, int], EvalRecord]]:
    """Index records by arm and strict pair key (benchmark, task_id, seed), rejecting duplicates."""
    by_arm: dict[str, dict[tuple[str, str, int], EvalRecord]] = {}
    duplicates: list[str] = []
    for rec in records:
        arm_map = by_arm.setdefault(rec.arm, {})
        key = rec.pair_key
        if key in arm_map:
            prev = arm_map[key]
            duplicates.append(
                f"arm={rec.arm} key={key} (first: {prev.source or 'record'}, dup: {rec.source or 'record'})"
            )
            continue
        arm_map[key] = rec
    if duplicates:
        sample = "; ".join(duplicates[:5])
        suffix = f" (+{len(duplicates) - 5} more)" if len(duplicates) > 5 else ""
        raise DuplicateKeyError(f"Duplicate (arm, benchmark, task_id, seed) records found: {sample}{suffix}")
    return by_arm


def _validate_arm_benchmark_consistency(
    arm_name: str,
    arm_map: dict[tuple[str, str, int], EvalRecord],
    keys_by_benchmark: dict[str, list[tuple[str, str, int]]],
) -> None:
    """Validate (model, loops, kv_mode, thinking) consistency and shard coverage per benchmark."""
    for bench, keys in sorted(keys_by_benchmark.items()):
        expected_cfg = None
        sharded_records: list[EvalRecord] = []
        unsharded_count = 0

        for key in keys:
            rec = arm_map[key]
            cfg = (
                rec.model,
                None if rec.dynamic_loops else rec.loops,
                rec.kv_mode,
                rec.thinking,
                rec.generation_config,
                rec.dynamic_loops,
            )
            if expected_cfg is None:
                expected_cfg = cfg
            elif cfg != expected_cfg:
                raise ProtocolMismatchError(
                    f"Inconsistent arm config (model, loops, kv_mode, thinking) in arm '{arm_name}' "
                    f"for benchmark '{bench}': {expected_cfg} vs {cfg} (key {key})"
                )
            if rec.shard_index is not None and rec.num_shards is not None:
                sharded_records.append(rec)
            else:
                unsharded_count += 1

        if sharded_records:
            if unsharded_count > 0:
                raise ProtocolMismatchError(
                    f"Mixed sharded and unsharded records in arm '{arm_name}' for benchmark '{bench}'"
                )
            num_shards_set = {rec.num_shards for rec in sharded_records}
            if len(num_shards_set) != 1:
                raise ProtocolMismatchError(
                    f"Inconsistent num_shards in arm '{arm_name}' for benchmark '{bench}': "
                    f"{sorted(num_shards_set)}"
                )
            num_shards = next(iter(num_shards_set))
            assert num_shards is not None
            observed = {rec.shard_index for rec in sharded_records if rec.shard_index is not None}
            expected_shards = set(range(num_shards))
            missing_shards = sorted(expected_shards - observed)
            if missing_shards:
                raise MissingPairError(
                    f"Incomplete shard coverage in arm '{arm_name}' for benchmark '{bench}': "
                    f"missing shard_index {missing_shards} of 0..{num_shards - 1}"
                )


def _validate_cache_types_by_arm_and_host(
    by_arm: dict[str, dict[tuple[str, str, int], EvalRecord]],
) -> None:
    """Require cache_type_k/v to be constant within each (arm, host) evidence group."""
    for arm_name, arm_map in sorted(by_arm.items()):
        grouped: dict[str, dict[str, set[str | None]]] = {}
        for rec in arm_map.values():
            host_key = rec.host if rec.host is not None else "<host-missing>"
            slots = grouped.setdefault(host_key, {"cache_type_k": set(), "cache_type_v": set()})
            slots["cache_type_k"].add(rec.cache_type_k)
            slots["cache_type_v"].add(rec.cache_type_v)
        for host_key, slots in sorted(grouped.items()):
            for field, values in sorted(slots.items()):
                if len(values) > 1:
                    shown = sorted("<missing>" if v is None else str(v) for v in values)
                    raise ProtocolMismatchError(
                        f"Inconsistent {field} in arm '{arm_name}' on host '{host_key}': {shown}"
                    )


def validate_strict_pairing(
    by_arm: dict[str, dict[tuple[str, str, int], EvalRecord]],
    baseline: str,
    candidate: str,
    *,
    strict_single_protocol: bool = False,
) -> tuple[list[tuple[str, str, int]], dict[str, str]]:
    """Validate arm presence, exact key alignment, and protocol consistency.

    Returns ``(sorted_pair_keys, protocol_by_benchmark)``.
    """
    if baseline not in by_arm:
        raise MissingArmError(f"Baseline arm '{baseline}' not found. Available arms: {sorted(by_arm)}")
    if candidate not in by_arm:
        raise MissingArmError(f"Candidate arm '{candidate}' not found. Available arms: {sorted(by_arm)}")

    base_map = by_arm[baseline]
    cand_map = by_arm[candidate]
    keys_b = set(base_map.keys())
    keys_c = set(cand_map.keys())

    if not keys_b and not keys_c:
        raise ReportValidationError("No paired records found for baseline and candidate")

    missing_in_cand = sorted(keys_b - keys_c)
    missing_in_base = sorted(keys_c - keys_b)
    if missing_in_cand or missing_in_base:
        parts: list[str] = []
        if missing_in_cand:
            parts.append(
                f"{len(missing_in_cand)} key(s) present in baseline '{baseline}' "
                f"but missing in candidate '{candidate}' (e.g. {missing_in_cand[:3]})"
            )
        if missing_in_base:
            parts.append(
                f"{len(missing_in_base)} key(s) present in candidate '{candidate}' "
                f"but missing in baseline '{baseline}' (e.g. {missing_in_base[:3]})"
            )
        raise MissingPairError("Strict pairing failed: " + "; ".join(parts))

    sorted_keys = sorted(keys_b)
    keys_by_benchmark: dict[str, list[tuple[str, str, int]]] = {}
    for key in sorted_keys:
        keys_by_benchmark.setdefault(key[0], []).append(key)

    # Validate intra-arm shard coverage before cross-arm placement checks so
    # incomplete/mixed shard evidence keeps its original MissingPairError/
    # ProtocolMismatchError classification.
    _validate_arm_benchmark_consistency(baseline, base_map, keys_by_benchmark)
    _validate_arm_benchmark_consistency(candidate, cand_map, keys_by_benchmark)

    # Check protocol and task_sha256 consistency per pair and per benchmark.
    protocol_by_benchmark: dict[str, str] = {}
    for key in sorted_keys:
        rb = base_map[key]
        rc = cand_map[key]
        if rb.protocol != rc.protocol:
            raise ProtocolMismatchError(
                f"Protocol mismatch for key {key}: baseline '{baseline}' has "
                f"'{rb.protocol}' vs candidate '{candidate}' has '{rc.protocol}'"
            )
        if rb.task_sha256 is not None or rc.task_sha256 is not None:
            if rb.task_sha256 != rc.task_sha256:
                raise ProtocolMismatchError(
                    f"task_sha256 mismatch for key {key}: baseline '{baseline}' has "
                    f"'{rb.task_sha256}' vs candidate '{candidate}' has '{rc.task_sha256}'"
                )
        for field in PAIRWISE_CONTROL_FIELDS:
            base_val = getattr(rb, field)
            cand_val = getattr(rc, field)
            error_cls = MissingPairError if field in ("shard_index", "num_shards") else ProtocolMismatchError
            if (base_val is None) != (cand_val is None):
                raise error_cls(
                    f"Asymmetric '{field}' evidence for key {key}: baseline '{baseline}' has "
                    f"{base_val!r} vs candidate '{candidate}' has {cand_val!r}"
                )
            if base_val is not None and base_val != cand_val:
                raise error_cls(
                    f"{field} mismatch for key {key}: baseline '{baseline}' has "
                    f"{base_val!r} vs candidate '{candidate}' has {cand_val!r}"
                )
        bench = key[0]
        prev_proto = protocol_by_benchmark.get(bench)
        if prev_proto is None:
            protocol_by_benchmark[bench] = rb.protocol
        elif prev_proto != rb.protocol:
            raise ProtocolMismatchError(
                f"Mixed protocols within benchmark '{bench}': '{prev_proto}' vs '{rb.protocol}' (key {key})"
            )

    _validate_cache_types_by_arm_and_host(by_arm)

    if strict_single_protocol:
        distinct = sorted(set(protocol_by_benchmark.values()))
        if len(distinct) > 1:
            raise ProtocolMismatchError(
                f"Mixed protocols across benchmarks with strict_single_protocol=True: {distinct}"
            )

    return sorted_keys, protocol_by_benchmark


# ---------------------------------------------------------------------------
# Statistical primitives (stdlib only, zero/edge-case safe)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """Wilson score confidence interval for k successes in n trials."""
    if n <= 0:
        return None
    k = max(0, min(int(k), int(n)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def mcnemar_test(base_passed: Sequence[bool], cand_passed: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired boolean pass outcomes.

    Contingency counts:
        both_passed (n11): baseline=True, candidate=True
        baseline_only (n10 / b): baseline=True, candidate=False
        candidate_only (n01 / c): baseline=False, candidate=True
        both_failed (n00): baseline=False, candidate=False
    """
    if len(base_passed) != len(cand_passed):
        raise ValueError("base_passed and cand_passed must have the same length")
    both_passed = 0
    baseline_only = 0
    candidate_only = 0
    both_failed = 0
    for bp, cp in zip(base_passed, cand_passed):
        if bp and cp:
            both_passed += 1
        elif bp and not cp:
            baseline_only += 1
        elif not bp and cp:
            candidate_only += 1
        else:
            both_failed += 1

    n_disc = baseline_only + candidate_only
    if n_disc == 0:
        p_value = 1.0
        chi2_cc = 0.0
    else:
        k = min(baseline_only, candidate_only)
        if n_disc <= 1000:
            tail = sum(math.comb(n_disc, i) for i in range(k + 1))
            # Scale safely without int->float overflow by shifting bits when needed.
            p_value = min(1.0, 2.0 * math.ldexp(float(tail), -n_disc) if tail.bit_length() < 1020 else _binom_two_sided_log(n_disc, k))
        else:
            p_value = _binom_two_sided_log(n_disc, k)
        diff = abs(baseline_only - candidate_only)
        chi2_cc = ((diff - 1.0) ** 2) / n_disc if diff >= 1 else 0.0

    return {
        "n": len(base_passed),
        "both_passed": both_passed,
        "baseline_only": baseline_only,
        "candidate_only": candidate_only,
        "both_failed": both_failed,
        "discordant": n_disc,
        "net_gain": candidate_only - baseline_only,
        "p_value_exact": p_value,
        "chi2_cc": chi2_cc,
    }


def _binom_two_sided_log(n: int, k: int) -> float:
    """Two-sided exact binomial(n, 0.5) tail probability in log-space (overflow-safe)."""
    log2_n = n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    log_terms = [
        lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 1] on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    stat_fn: Callable[[Sequence[float], Sequence[float]], float | None],
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired nonparametric bootstrap for an arbitrary statistic ``stat_fn(a, b)``.

    Resamples indices ``0..n-1`` jointly with replacement. Any resample where
    ``stat_fn`` returns ``None`` (e.g. zero denominator) is skipped and counted
    in ``valid_boot``.
    """
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must have the same length")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    n = len(values_a)
    if n == 0:
        return {
            "estimate": None,
            "ci": None,
            "ci_level": ci_level,
            "se": None,
            "n": 0,
            "n_boot": int(n_boot),
            "valid_boot": 0,
        }

    estimate = stat_fn(values_a, values_b)
    if n_boot <= 0:
        return {
            "estimate": estimate,
            "ci": None,
            "ci_level": ci_level,
            "se": None,
            "n": n,
            "n_boot": 0,
            "valid_boot": 0,
        }

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(int(n_boot)):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [values_a[i] for i in idxs]
        sb = [values_b[i] for i in idxs]
        val = stat_fn(sa, sb)
        if val is not None and math.isfinite(val):
            boots.append(float(val))

    if not boots:
        return {
            "estimate": estimate,
            "ci": None,
            "ci_level": ci_level,
            "se": None,
            "n": n,
            "n_boot": int(n_boot),
            "valid_boot": 0,
        }

    boots.sort()
    alpha = 1.0 - ci_level
    lo = _percentile(boots, alpha / 2.0)
    hi = _percentile(boots, 1.0 - alpha / 2.0)
    mean_b = sum(boots) / len(boots)
    se = math.sqrt(sum((x - mean_b) ** 2 for x in boots) / max(1, len(boots) - 1)) if len(boots) > 1 else 0.0
    return {
        "estimate": estimate,
        "ci": [lo, hi],
        "ci_level": ci_level,
        "se": se,
        "n": n,
        "n_boot": int(n_boot),
        "valid_boot": len(boots),
    }


def _stat_mean_delta(base: Sequence[float], cand: Sequence[float]) -> float | None:
    if not base:
        return None
    return sum(c - b for b, c in zip(base, cand)) / len(base)


def _stat_sum_ratio(base: Sequence[float], cand: Sequence[float]) -> float | None:
    sb = sum(base)
    if sb == 0.0:
        return None
    return sum(cand) / sb


def _stat_cost_per_pass_delta(
    base_pairs: Sequence[tuple[bool, float]],
    cand_pairs: Sequence[tuple[bool, float]],
) -> float | None:
    b_pass = sum(1 for p, _ in base_pairs if p)
    c_pass = sum(1 for p, _ in cand_pairs if p)
    if b_pass == 0 or c_pass == 0:
        return None
    b_cost = sum(v for _, v in base_pairs) / b_pass
    c_cost = sum(v for _, v in cand_pairs) / c_pass
    return c_cost - b_cost


# ---------------------------------------------------------------------------
# Arm summaries, paired comparisons, and Pareto analysis
# ---------------------------------------------------------------------------


def _safe_div(num: float, den: float) -> float | None:
    if den == 0.0:
        return None
    val = num / den
    return val if math.isfinite(val) else None


def summarize_arm(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """Compute single-arm metrics, handling zeros and unknown/null values safely."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "passed_count": 0,
            "pass_at_1": None,
            "pass_at_1_wilson_95": None,
            "truncated_count": 0,
            "truncated_rate": None,
            "empty_count": 0,
            "empty_rate": None,
            "prompt_tokens_total": 0,
            "prompt_tokens_mean": None,
            "completion_tokens_total": 0,
            "completion_tokens_mean": None,
            "completion_tokens_median": None,
            "total_tokens_total": 0,
            "total_tokens_mean": None,
            "reasoning_tokens_known_count": 0,
            "reasoning_tokens_unknown_count": 0,
            "reasoning_tokens_total": None,
            "reasoning_tokens_mean": None,
            "reasoning_tokens_median": None,
            "elapsed_s_total": 0.0,
            "elapsed_s_mean": None,
            "elapsed_s_median": None,
            "completion_tokens_per_pass": None,
            "total_tokens_per_pass": None,
            "reasoning_tokens_per_pass": None,
            "seconds_per_pass": None,
            "passes_per_1k_completion_tokens": None,
            "passes_per_second": None,
            "models": [],
            "loops_observed": [],
            "kv_modes": [],
        }

    passed_count = sum(1 for r in records if r.passed)
    truncated_count = sum(1 for r in records if r.truncated)
    empty_count = sum(1 for r in records if r.empty)

    prompt_list = [r.prompt_tokens for r in records]
    comp_list = [r.completion_tokens for r in records]
    total_list = [r.total_tokens for r in records]
    elapsed_list = [r.elapsed_s for r in records]

    prompt_total = sum(prompt_list)
    comp_total = sum(comp_list)
    total_total = sum(total_list)
    elapsed_total = sum(elapsed_list)

    known_reasoning = [r for r in records if r.reasoning_tokens is not None]
    known_reasoning_vals = [int(r.reasoning_tokens) for r in known_reasoning if r.reasoning_tokens is not None]
    known_reasoning_passed = sum(1 for r in known_reasoning if r.passed)
    unknown_reasoning_count = n - len(known_reasoning)

    reasoning_total = sum(known_reasoning_vals) if known_reasoning_vals else None
    reasoning_mean = (reasoning_total / len(known_reasoning_vals)) if reasoning_total is not None else None
    reasoning_median = float(statistics.median(known_reasoning_vals)) if known_reasoning_vals else None
    reasoning_per_pass = (
        _safe_div(float(reasoning_total), float(known_reasoning_passed))
        if reasoning_total is not None and known_reasoning_passed > 0
        else None
    )

    models = sorted({r.model for r in records})
    loops_observed = sorted({r.loops if r.loops is not None else "unknown" for r in records}, key=str)
    kv_modes = sorted({r.kv_mode for r in records})

    return {
        "n": n,
        "passed_count": passed_count,
        "pass_at_1": passed_count / n,
        "pass_at_1_wilson_95": wilson_ci(passed_count, n),
        "truncated_count": truncated_count,
        "truncated_rate": truncated_count / n,
        "empty_count": empty_count,
        "empty_rate": empty_count / n,
        "prompt_tokens_total": prompt_total,
        "prompt_tokens_mean": prompt_total / n,
        "completion_tokens_total": comp_total,
        "completion_tokens_mean": comp_total / n,
        "completion_tokens_median": float(statistics.median(comp_list)),
        "total_tokens_total": total_total,
        "total_tokens_mean": total_total / n,
        "reasoning_tokens_known_count": len(known_reasoning_vals),
        "reasoning_tokens_unknown_count": unknown_reasoning_count,
        "reasoning_tokens_total": reasoning_total,
        "reasoning_tokens_mean": reasoning_mean,
        "reasoning_tokens_median": reasoning_median,
        "elapsed_s_total": elapsed_total,
        "elapsed_s_mean": elapsed_total / n,
        "elapsed_s_median": float(statistics.median(elapsed_list)),
        "completion_tokens_per_pass": _safe_div(float(comp_total), float(passed_count)),
        "total_tokens_per_pass": _safe_div(float(total_total), float(passed_count)),
        "reasoning_tokens_per_pass": reasoning_per_pass,
        "seconds_per_pass": _safe_div(elapsed_total, float(passed_count)),
        "passes_per_1k_completion_tokens": _safe_div(1000.0 * passed_count, float(comp_total)),
        "passes_per_second": _safe_div(float(passed_count), elapsed_total),
        "models": models,
        "loops_observed": loops_observed,
        "kv_modes": kv_modes,
    }


def _dominates(a: Sequence[float], b: Sequence[float], maximize: Sequence[bool], eps: float = 1e-12) -> bool:
    """Return True iff point ``a`` Pareto-dominates point ``b``."""
    strictly_better = False
    for va, vb, is_max in zip(a, b, maximize):
        if is_max:
            if va < vb - eps:
                return False
            if va > vb + eps:
                strictly_better = True
        else:
            if va > vb + eps:
                return False
            if va < vb - eps:
                strictly_better = True
    return strictly_better


def compute_pareto(
    arm_summaries: dict[str, dict[str, Any]],
    *,
    baseline: str,
    candidate: str,
) -> dict[str, Any]:
    """Compute Pareto frontiers across eligible arms and baseline-vs-candidate dominance."""
    objectives: dict[str, tuple[tuple[str, bool], ...]] = {
        "pass_vs_completion_tokens": (("pass_at_1", True), ("completion_tokens_mean", False)),
        "pass_vs_elapsed_s": (("pass_at_1", True), ("elapsed_s_mean", False)),
        "pass_vs_tokens_and_elapsed_s": (
            ("pass_at_1", True),
            ("completion_tokens_mean", False),
            ("elapsed_s_mean", False),
        ),
    }

    arms = sorted(arm_summaries.keys())
    out: dict[str, Any] = {"arms_evaluated": arms, "frontiers": {}}

    for name, spec in objectives.items():
        fields = [f for f, _ in spec]
        maximize = [m for _, m in spec]
        points: dict[str, list[float]] = {}
        skipped: list[str] = []
        for arm in arms:
            summary = arm_summaries[arm]
            vals = [summary.get(f) for f in fields]
            if any(v is None for v in vals):
                skipped.append(arm)
                continue
            points[arm] = [float(v) for v in vals]

        frontier: list[str] = []
        dominated_by: dict[str, list[str]] = {}
        for arm, pt in points.items():
            doms = [other for other, opt in points.items() if other != arm and _dominates(opt, pt, maximize)]
            if doms:
                dominated_by[arm] = sorted(doms)
            else:
                frontier.append(arm)

        relation = "unknown"
        if baseline in points and candidate in points:
            pb = points[baseline]
            pc = points[candidate]
            if _dominates(pc, pb, maximize):
                relation = "candidate_dominates"
            elif _dominates(pb, pc, maximize):
                relation = "baseline_dominates"
            elif all(abs(vb - vc) <= 1e-12 for vb, vc in zip(pb, pc)):
                relation = "equal"
            else:
                relation = "tradeoff"

        out["frontiers"][name] = {
            "objectives": [{"metric": f, "direction": "max" if m else "min"} for f, m in spec],
            "frontier_arms": sorted(frontier),
            "dominated_by": dominated_by,
            "skipped_arms": sorted(skipped),
            "candidate_vs_baseline": relation,
        }

    return out


def compare_paired_records(
    base_records: Sequence[EvalRecord],
    cand_records: Sequence[EvalRecord],
    *,
    baseline: str,
    candidate: str,
    extra_arm_records: dict[str, Sequence[EvalRecord]] | None = None,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Compute paired statistics, arm summaries, and Pareto analysis for aligned records."""
    if len(base_records) != len(cand_records):
        raise ValueError("base_records and cand_records must have the same length")
    for rb, rc in zip(base_records, cand_records):
        if rb.pair_key != rc.pair_key:
            raise ValueError(f"Misaligned pair keys: {rb.pair_key} != {rc.pair_key}")

    base_summary = summarize_arm(base_records)
    cand_summary = summarize_arm(cand_records)

    base_passed = [r.passed for r in base_records]
    cand_passed = [r.passed for r in cand_records]
    base_passed_f = [1.0 if p else 0.0 for p in base_passed]
    cand_passed_f = [1.0 if p else 0.0 for p in cand_passed]

    base_comp = [float(r.completion_tokens) for r in base_records]
    cand_comp = [float(r.completion_tokens) for r in cand_records]
    base_total = [float(r.total_tokens) for r in base_records]
    cand_total = [float(r.total_tokens) for r in cand_records]
    base_elapsed = [r.elapsed_s for r in base_records]
    cand_elapsed = [r.elapsed_s for r in cand_records]
    base_trunc = [1.0 if r.truncated else 0.0 for r in base_records]
    cand_trunc = [1.0 if r.truncated else 0.0 for r in cand_records]
    base_empty = [1.0 if r.empty else 0.0 for r in base_records]
    cand_empty = [1.0 if r.empty else 0.0 for r in cand_records]

    # Paired reasoning tokens: only pairs where both baseline and candidate are known.
    reason_b: list[float] = []
    reason_c: list[float] = []
    for rb, rc in zip(base_records, cand_records):
        if rb.reasoning_tokens is not None and rc.reasoning_tokens is not None:
            reason_b.append(float(rb.reasoning_tokens))
            reason_c.append(float(rc.reasoning_tokens))

    mcnemar = mcnemar_test(base_passed, cand_passed)

    paired = {
        "n_pairs": len(base_records),
        "n_unique_tasks": len({r.task_id for r in base_records}),
        "mcnemar": mcnemar,
        "pass_at_1_delta": paired_bootstrap_ci(
            base_passed_f, cand_passed_f, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed
        ),
        "truncated_rate_delta": paired_bootstrap_ci(
            base_trunc, cand_trunc, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 1
        ),
        "empty_rate_delta": paired_bootstrap_ci(
            base_empty, cand_empty, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 2
        ),
        "completion_tokens_delta": paired_bootstrap_ci(
            base_comp, cand_comp, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 3
        ),
        "completion_tokens_ratio": paired_bootstrap_ci(
            base_comp, cand_comp, stat_fn=_stat_sum_ratio, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 4
        ),
        "total_tokens_delta": paired_bootstrap_ci(
            base_total, cand_total, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 5
        ),
        "reasoning_tokens_delta": {
            **paired_bootstrap_ci(
                reason_b, reason_c, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 6
            ),
            "known_pairs": len(reason_b),
            "unknown_pairs": len(base_records) - len(reason_b),
        },
        "elapsed_s_delta": paired_bootstrap_ci(
            base_elapsed, cand_elapsed, stat_fn=_stat_mean_delta, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 7
        ),
        "elapsed_s_ratio": paired_bootstrap_ci(
            base_elapsed, cand_elapsed, stat_fn=_stat_sum_ratio, n_boot=n_boot, ci_level=ci_level, seed=boot_seed + 8
        ),
        "completion_tokens_per_pass_delta": paired_bootstrap_ci(
            list(zip(base_passed, base_comp)),  # type: ignore[arg-type]
            list(zip(cand_passed, cand_comp)),  # type: ignore[arg-type]
            stat_fn=_stat_cost_per_pass_delta,  # type: ignore[arg-type]
            n_boot=n_boot,
            ci_level=ci_level,
            seed=boot_seed + 9,
        ),
        "seconds_per_pass_delta": paired_bootstrap_ci(
            list(zip(base_passed, base_elapsed)),  # type: ignore[arg-type]
            list(zip(cand_passed, cand_elapsed)),  # type: ignore[arg-type]
            stat_fn=_stat_cost_per_pass_delta,  # type: ignore[arg-type]
            n_boot=n_boot,
            ci_level=ci_level,
            seed=boot_seed + 10,
        ),
    }

    arm_summaries: dict[str, dict[str, Any]] = {
        baseline: base_summary,
        candidate: cand_summary,
    }
    if extra_arm_records:
        for arm_name, recs in sorted(extra_arm_records.items()):
            if arm_name not in arm_summaries:
                arm_summaries[arm_name] = summarize_arm(recs)

    pareto = compute_pareto(arm_summaries, baseline=baseline, candidate=candidate)

    return {
        "baseline_summary": base_summary,
        "candidate_summary": cand_summary,
        "arm_summaries": arm_summaries,
        "paired": paired,
        "pareto": pareto,
    }


def compute_evidence_digest(records: Sequence[EvalRecord]) -> str:
    """Digest all canonical input rows, including integrity flags and unknown JSONL fields.

    Each row is first reduced to a SHA-256 of its canonical JSON representation at
    parse time. The outer digest is independent of file splitting and input order,
    but changes if any semantic or auxiliary field (including `synthetic`,
    `pilot_only`, `dry_run`, or `demo`) is edited in the evidence.
    """
    entries = sorted(
        (
            {
                "arm": rec.arm,
                "benchmark": rec.benchmark,
                "task_id": rec.task_id,
                "seed": rec.seed,
                "row_sha256": rec.row_sha256,
            }
            for rec in records
        ),
        key=lambda row: (row["arm"], row["benchmark"], row["task_id"], row["seed"], row["row_sha256"]),
    )
    return sha256_json_value(
        {"schema_version": "dory2.evidence.v1", "rows": entries},
        ctx="evidence-digest",
    )


def seed_coverage_summary(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """Describe task coverage per seed without exposing the full task-id list."""
    tasks_by_seed: dict[int, set[str]] = {}
    for rec in records:
        tasks_by_seed.setdefault(rec.seed, set()).add(rec.task_id)
    seeds = sorted(tasks_by_seed)
    digests = {str(seed): sha256_strings(tasks_by_seed[seed]) for seed in seeds}
    counts = {str(seed): len(tasks_by_seed[seed]) for seed in seeds}
    union_ids = set().union(*(tasks_by_seed[seed] for seed in seeds)) if seeds else set()
    return {
        "seeds": seeds,
        "n_pairs_by_seed": {str(seed): len([r for r in records if r.seed == seed]) for seed in seeds},
        "n_unique_tasks_by_seed": counts,
        "task_ids_sha256_by_seed": digests,
        "n_unique_tasks_union": len(union_ids),
        "task_ids_sha256_union": sha256_strings(union_ids),
        "consistent_task_set_across_seeds": len(set(digests.values())) <= 1,
    }


def summarize_evidence_flags(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """Count explicit non-promotable evidence markers in all input arms."""
    names = ("synthetic", "pilot_only", "dry_run", "demo")
    by_arm: dict[str, dict[str, int]] = {}
    totals = {name: 0 for name in names}
    for rec in records:
        arm_counts = by_arm.setdefault(rec.arm, {name: 0 for name in names})
        values = {
            "synthetic": rec.synthetic is True,
            "pilot_only": rec.pilot_only is True,
            "dry_run": rec.dry_run is True,
            "demo": marker_is_true(rec.demo),
        }
        for name, present in values.items():
            if present:
                arm_counts[name] += 1
                totals[name] += 1
    flagged_total = sum(totals.values())
    return {
        "totals": totals,
        "by_arm": {arm: by_arm[arm] for arm in sorted(by_arm)},
        "flagged_total": flagged_total,
        "promotion_eligible": flagged_total == 0,
    }


def build_report(
    records: Sequence[EvalRecord],
    *,
    baseline: str,
    candidate: str,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    boot_seed: int = 0,
    strict_single_protocol: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a complete JSON-serializable report from validated EvalRecord instances."""
    warn_list = list(warnings) if warnings else []
    if baseline == candidate:
        warn_list.append(f"baseline and candidate are the same arm ('{baseline}')")

    by_arm = index_by_arm(records)
    sorted_keys, protocol_by_benchmark = validate_strict_pairing(
        by_arm,
        baseline,
        candidate,
        strict_single_protocol=strict_single_protocol,
    )

    key_set = set(sorted_keys)
    eligible_extra_arms: dict[str, dict[tuple[str, str, int], EvalRecord]] = {}
    excluded_extra_arms: dict[str, str] = {}

    keys_by_benchmark: dict[str, list[tuple[str, str, int]]] = {}
    for key in sorted_keys:
        keys_by_benchmark.setdefault(key[0], []).append(key)

    base_map = by_arm[baseline]
    for arm_name, arm_map in sorted(by_arm.items()):
        if arm_name in (baseline, candidate):
            continue
        if set(arm_map.keys()) != key_set:
            excluded_extra_arms[arm_name] = "key_set_mismatch_with_baseline_candidate"
            continue
        proto_ok = True
        sha_ok = True
        for key in sorted_keys:
            if arm_map[key].protocol != protocol_by_benchmark[key[0]]:
                proto_ok = False
                break
            rb_sha = base_map[key].task_sha256
            ra_sha = arm_map[key].task_sha256
            if (rb_sha is not None or ra_sha is not None) and rb_sha != ra_sha:
                sha_ok = False
                break
        if not proto_ok:
            excluded_extra_arms[arm_name] = "protocol_mismatch"
            continue
        if not sha_ok:
            excluded_extra_arms[arm_name] = "task_sha256_mismatch"
            continue
        try:
            _validate_arm_benchmark_consistency(arm_name, arm_map, keys_by_benchmark)
        except ReportValidationError:
            excluded_extra_arms[arm_name] = "arm_config_or_shard_inconsistency"
            continue
        eligible_extra_arms[arm_name] = arm_map

    cand_map = by_arm[candidate]

    # Per-benchmark sections
    benchmarks = sorted({k[0] for k in sorted_keys})
    by_benchmark: dict[str, Any] = {}
    for bench in benchmarks:
        b_keys = [k for k in sorted_keys if k[0] == bench]
        b_base = [base_map[k] for k in b_keys]
        b_cand = [cand_map[k] for k in b_keys]
        b_extras = {arm: [amap[k] for k in b_keys] for arm, amap in eligible_extra_arms.items()}
        section = compare_paired_records(
            b_base,
            b_cand,
            baseline=baseline,
            candidate=candidate,
            extra_arm_records=b_extras,
            n_boot=n_boot,
            ci_level=ci_level,
            boot_seed=boot_seed,
        )
        section["protocol"] = protocol_by_benchmark[bench]
        section["seeds"] = sorted({k[2] for k in b_keys})
        section["seed_coverage"] = seed_coverage_summary(b_base)
        by_benchmark[bench] = section

    # Overall section
    all_base = [base_map[k] for k in sorted_keys]
    all_cand = [cand_map[k] for k in sorted_keys]
    all_extras = {arm: [amap[k] for k in sorted_keys] for arm, amap in eligible_extra_arms.items()}
    overall = compare_paired_records(
        all_base,
        all_cand,
        baseline=baseline,
        candidate=candidate,
        extra_arm_records=all_extras,
        n_boot=n_boot,
        ci_level=ci_level,
        boot_seed=boot_seed,
    )
    distinct_protocols = sorted(set(protocol_by_benchmark.values()))
    mixed_across = len(distinct_protocols) > 1
    if mixed_across:
        warn_list.append(
            f"Multiple protocols across benchmarks ({distinct_protocols}); inspect per-benchmark metrics separately."
        )
    overall["protocols"] = distinct_protocols
    overall["mixed_protocols_across_benchmarks"] = mixed_across
    overall["seeds"] = sorted({k[2] for k in sorted_keys})

    evidence_benchmarks = {
        bench: {
            "n_pairs": int(by_benchmark[bench]["paired"]["n_pairs"]),
            "n_unique_tasks": int(by_benchmark[bench]["paired"]["n_unique_tasks"]),
            "task_ids_sha256_union": by_benchmark[bench]["seed_coverage"]["task_ids_sha256_union"],
            "seed_coverage": by_benchmark[bench]["seed_coverage"],
        }
        for bench in benchmarks
    }
    evidence_digest = compute_evidence_digest(records)
    evidence = {
        "schema_version": "dory2.evidence.v1",
        "sha256": evidence_digest,
        "n_records": len(records),
        "n_pairs": len(sorted_keys),
        "record_scope": "all_input_rows",
        "hash_note": "Canonical JSONL rows; includes synthetic, pilot_only, dry_run, demo and runtime telemetry fields.",
        "benchmarks": evidence_benchmarks,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "baseline": baseline,
        "candidate": candidate,
        "config": {
            "n_boot": int(n_boot),
            "ci_level": float(ci_level),
            "boot_seed": int(boot_seed),
            "strict_single_protocol": bool(strict_single_protocol),
        },
        "benchmarks": benchmarks,
        "protocol_by_benchmark": protocol_by_benchmark,
        "eligible_pareto_arms": sorted({baseline, candidate, *eligible_extra_arms.keys()}),
        "excluded_arms": excluded_extra_arms,
        "overall": overall,
        "by_benchmark": by_benchmark,
        "evidence": evidence,
        "evidence_sha256": evidence_digest,
        "evidence_flags": summarize_evidence_flags(records),
        "warnings": warn_list,
    }


def build_report_from_files(
    paths: Sequence[Path | str],
    *,
    baseline: str,
    candidate: str,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    boot_seed: int = 0,
    strict_single_protocol: bool = False,
) -> dict[str, Any]:
    """Load JSONL files and return the full report dictionary."""
    warnings: list[str] = []
    records = load_jsonl_files(paths, warnings=warnings)
    report = build_report(
        records,
        baseline=baseline,
        candidate=candidate,
        n_boot=n_boot,
        ci_level=ci_level,
        boot_seed=boot_seed,
        strict_single_protocol=strict_single_protocol,
        warnings=warnings,
    )
    report["inputs"] = [str(Path(p)) for p in paths]
    return report


def dumps_report_json(report: dict[str, Any], *, indent: int = 2) -> str:
    """Serialize report to strict JSON (forbidding NaN/Infinity)."""
    return json.dumps(report, indent=indent, sort_keys=False, allow_nan=False) + "\n"
