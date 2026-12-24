"""Offline depth-cascade router for Dory2.0-4B (F2).

Routes each task from shallower to deeper recurrent loop counts (e.g. K=1 -> K=2,
K=1 -> K=4, or K=1 -> K=2 -> K=4) using strictly observable response signals
(emptiness, truncation, unclosed <think>/code fences, Python AST syntax validity,
token/reasoning ratios). Never inspects ``passed`` or hidden test outcomes during
routing decisions.

Architecture constants verified from NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
config.json (sha d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be):
  - n_input_layers = 14
  - n_recurrent_layers = 24
  - n_output_layers = 14
  - loop_conditioning_max_loops = 4 (K in {1, 2, 3, 4})
  - effective_layers(K) = 14 + 24 * K + 14 = 28 + 24 * K
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DORY2_MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_CONFIG_SHA = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY2_INPUT_LAYERS = 14
DORY2_RECURRENT_LAYERS = 24
DORY2_OUTPUT_LAYERS = 14
DORY2_VALID_LOOPS = (1, 2, 3, 4)
DORY2_VALID_KV_MODES = ("per_loop", "last_loop")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_FENCE_MARKER_RE = re.compile(r"(?m)^[ \t]*```")

_CODE_STMT_NODES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)


def effective_layers(loops: int) -> int:
    """Return effective layer count per token for Dory2.0 at loop count K."""
    if loops not in DORY2_VALID_LOOPS:
        raise ValueError(f"Unsupported Dory2.0 loops={loops!r}; expected one of {DORY2_VALID_LOOPS}")
    return DORY2_INPUT_LAYERS + DORY2_RECURRENT_LAYERS * loops + DORY2_OUTPUT_LAYERS


def layer_multiplier(loops: int) -> float:
    """Relative compute per token compared to K=1 (52 layers = 1.0)."""
    return effective_layers(loops) / float(effective_layers(1))


def layer_weighted_tokens(tokens: int, loops: int) -> float:
    """Convert token count at loop count K into K=1-equivalent tokens."""
    return float(tokens) * layer_multiplier(loops)


@dataclass(frozen=True)
class ObservableResponse:
    """Strictly observable inference-time fields of a single model response.

    Evaluation labels (such as ``passed``) and any hidden/oracle fields are
    deliberately excluded so routing logic cannot leak ground truth.
    """

    task_id: str
    loops: int
    kv_mode: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    elapsed_s: float
    truncated: bool
    empty: bool
    content: str


@dataclass(frozen=True)
class ResponseSignals:
    """Observable signals extracted from an ``ObservableResponse``."""

    empty: bool
    truncated: bool
    has_unclosed_think: bool
    has_unclosed_fence: bool
    answer_chars: int
    has_code_block: bool
    python_syntax_valid: bool
    has_python_def: bool
    completion_tokens: int
    reasoning_tokens: int | None
    reasoning_ratio: float | None
    elapsed_s: float
    effective_layers: int
    layer_weighted_completion_tokens: float


@dataclass(frozen=True)
class CascadePolicy:
    """Configurable early-exit / escalation policy over observable signals."""

    name: str = "syntax_guard"
    escalate_on_empty: bool = True
    escalate_on_truncated: bool = True
    require_code_block: bool = False
    require_valid_python: bool = True
    require_python_def: bool = False
    min_answer_chars: int = 1
    max_completion_tokens: int | None = None
    max_reasoning_ratio: float | None = None
    max_elapsed_s: float | None = None
    always_escalate: bool = False
    never_escalate: bool = False

    def __post_init__(self) -> None:
        if self.always_escalate and self.never_escalate:
            raise ValueError("always_escalate and never_escalate cannot both be True")
        if self.min_answer_chars < 0:
            raise ValueError("min_answer_chars must be >= 0")
        if self.max_completion_tokens is not None and self.max_completion_tokens < 0:
            raise ValueError("max_completion_tokens must be >= 0")
        if self.max_reasoning_ratio is not None and not (0.0 <= self.max_reasoning_ratio <= 1.0):
            raise ValueError("max_reasoning_ratio must be in [0.0, 1.0]")
        if self.max_elapsed_s is not None and self.max_elapsed_s < 0.0:
            raise ValueError("max_elapsed_s must be >= 0.0")


POLICY_PRESETS: dict[str, CascadePolicy] = {
    "syntax_guard": CascadePolicy(
        name="syntax_guard",
        escalate_on_empty=True,
        escalate_on_truncated=True,
        require_code_block=False,
        require_valid_python=True,
        require_python_def=False,
    ),
    "strict_code": CascadePolicy(
        name="strict_code",
        escalate_on_empty=True,
        escalate_on_truncated=True,
        require_code_block=True,
        require_valid_python=True,
        require_python_def=True,
    ),
    "format_only": CascadePolicy(
        name="format_only",
        escalate_on_empty=True,
        escalate_on_truncated=True,
        require_code_block=False,
        require_valid_python=False,
        require_python_def=False,
    ),
    "always_accept": CascadePolicy(
        name="always_accept",
        never_escalate=True,
    ),
    "always_escalate": CascadePolicy(
        name="always_escalate",
        always_escalate=True,
    ),
}


@dataclass(frozen=True)
class RoutingDecision:
    """Result of evaluating ``should_escalate`` on one observable response."""

    escalate: bool
    reasons: tuple[str, ...]
    signals: ResponseSignals
    routing_time_s: float


def to_observable(record: Mapping[str, Any]) -> ObservableResponse:
    """Project a raw JSONL result record onto ``ObservableResponse``.

    Explicitly drops ``passed``, ``arm``, ``seed``, and any non-observable fields.
    """
    if "task_id" not in record or not isinstance(record["task_id"], str):
        raise ValueError("Record missing string 'task_id'")
    loops = int(record["loops"])
    if loops not in DORY2_VALID_LOOPS:
        raise ValueError(f"Record {record['task_id']!r} has invalid loops={loops!r}")
    kv_mode = str(record.get("kv_mode", "per_loop"))
    prompt_tokens = int(record.get("prompt_tokens", 0))
    completion_tokens = int(record.get("completion_tokens", 0))
    raw_reasoning = record.get("reasoning_tokens")
    reasoning_tokens = None if raw_reasoning is None else int(raw_reasoning)
    elapsed_s = float(record.get("elapsed_s", 0.0))
    truncated = bool(record.get("truncated", False))
    empty = bool(record.get("empty", False))
    content = record.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise ValueError(f"Record {record['task_id']!r} has non-string 'content'")

    return ObservableResponse(
        task_id=record["task_id"],
        loops=loops,
        kv_mode=kv_mode,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        elapsed_s=elapsed_s,
        truncated=truncated,
        empty=empty,
        content=content,
    )


def strip_think_blocks(content: str) -> tuple[str, bool]:
    """Strip completed ``<think>...</think>`` spans and detect unclosed ``<think>``."""
    cleaned = _THINK_BLOCK_RE.sub("", content)
    has_unclosed_think = bool(_THINK_OPEN_RE.search(cleaned))
    if has_unclosed_think:
        # Everything after an unclosed <think> is unfinished reasoning, not answer.
        idx = _THINK_OPEN_RE.search(cleaned).start()  # type: ignore[union-attr]
        cleaned = cleaned[:idx]
    cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    return cleaned.strip(), has_unclosed_think


def _parse_python_ast(code: str) -> ast.Module | None:
    stripped = code.strip()
    if not stripped:
        return None
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError, TypeError):
        return None
    if not tree.body:
        return None
    return tree


def _has_definition(tree: ast.Module) -> bool:
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in ast.walk(tree)
    )


def _has_code_statement(tree: ast.Module) -> bool:
    return any(isinstance(node, _CODE_STMT_NODES) for node in tree.body)


def extract_signals(obs: ObservableResponse) -> ResponseSignals:
    """Compute strictly observable signals from ``ObservableResponse``.

    Uses ``ast.parse`` only; never executes model-generated code.
    """
    answer_text, has_unclosed_think = strip_think_blocks(obs.content)
    fence_count = len(_FENCE_MARKER_RE.findall(answer_text))
    has_unclosed_fence = (fence_count % 2) == 1

    fenced_matches = _FENCED_BLOCK_RE.findall(answer_text)
    has_code_block = len(fenced_matches) > 0

    python_syntax_valid = False
    has_python_def = False

    if fenced_matches:
        py_tagged = [code for lang, code in fenced_matches if lang.lower() in ("python", "py", "python3")]
        untagged = [code for lang, code in fenced_matches if lang == ""]
        candidates = py_tagged if py_tagged else untagged
        for candidate in reversed(candidates):
            tree = _parse_python_ast(candidate)
            if tree is not None:
                python_syntax_valid = True
                if _has_definition(tree):
                    has_python_def = True
                    break
    else:
        tree = _parse_python_ast(answer_text)
        if tree is not None and _has_code_statement(tree):
            python_syntax_valid = True
            has_python_def = _has_definition(tree)

    is_empty = obs.empty or (len(obs.content.strip()) == 0) or (len(answer_text) == 0)
    is_truncated = obs.truncated or has_unclosed_think or has_unclosed_fence

    reasoning_ratio: float | None = None
    if obs.reasoning_tokens is not None and obs.completion_tokens > 0:
        reasoning_ratio = obs.reasoning_tokens / float(obs.completion_tokens)

    eff_layers = effective_layers(obs.loops)
    lw_tokens = layer_weighted_tokens(obs.completion_tokens, obs.loops)

    return ResponseSignals(
        empty=is_empty,
        truncated=is_truncated,
        has_unclosed_think=has_unclosed_think,
        has_unclosed_fence=has_unclosed_fence,
        answer_chars=len(answer_text),
        has_code_block=has_code_block,
        python_syntax_valid=python_syntax_valid,
        has_python_def=has_python_def,
        completion_tokens=obs.completion_tokens,
        reasoning_tokens=obs.reasoning_tokens,
        reasoning_ratio=reasoning_ratio,
        elapsed_s=obs.elapsed_s,
        effective_layers=eff_layers,
        layer_weighted_completion_tokens=lw_tokens,
    )


def should_escalate(obs: ObservableResponse, policy: CascadePolicy) -> RoutingDecision:
    """Decide whether to escalate a task to the next loop depth stage.

    Accepts only ``ObservableResponse`` and ``CascadePolicy`` so ground-truth
    evaluation fields cannot influence the decision.
    """
    t0 = time.perf_counter()
    signals = extract_signals(obs)

    if policy.never_escalate:
        return RoutingDecision(
            escalate=False,
            reasons=(),
            signals=signals,
            routing_time_s=time.perf_counter() - t0,
        )
    if policy.always_escalate:
        return RoutingDecision(
            escalate=True,
            reasons=("always_escalate",),
            signals=signals,
            routing_time_s=time.perf_counter() - t0,
        )

    reasons: list[str] = []
    if policy.escalate_on_empty and signals.empty:
        reasons.append("empty")
    if policy.escalate_on_truncated and signals.truncated:
        if obs.truncated:
            reasons.append("truncated_flag")
        if signals.has_unclosed_think:
            reasons.append("unclosed_think")
        if signals.has_unclosed_fence:
            reasons.append("unclosed_fence")
    if signals.answer_chars < policy.min_answer_chars and "empty" not in reasons:
        reasons.append("short_answer")
    if policy.require_code_block and not signals.has_code_block:
        reasons.append("missing_code_block")
    if policy.require_valid_python and not signals.python_syntax_valid:
        reasons.append("invalid_python_syntax")
    if policy.require_python_def and not signals.has_python_def:
        reasons.append("missing_python_def")
    if (
        policy.max_completion_tokens is not None
        and signals.completion_tokens > policy.max_completion_tokens
    ):
        reasons.append("high_completion_tokens")
    if (
        policy.max_reasoning_ratio is not None
        and signals.reasoning_ratio is not None
        and signals.reasoning_ratio > policy.max_reasoning_ratio
    ):
        reasons.append("high_reasoning_ratio")
    if policy.max_elapsed_s is not None and signals.elapsed_s > policy.max_elapsed_s:
        reasons.append("high_elapsed_s")

    return RoutingDecision(
        escalate=len(reasons) > 0,
        reasons=tuple(reasons),
        signals=signals,
        routing_time_s=time.perf_counter() - t0,
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from ``path``."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            records.append(obj)
    return records


def _pair_key(record: Mapping[str, Any]) -> tuple[str, int, str]:
    benchmark = str(record.get("benchmark", ""))
    if "seed" not in record:
        raise ValueError(f"Record {record.get('task_id')!r} missing 'seed'")
    seed = int(record["seed"])
    task_id = str(record["task_id"])
    return (benchmark, seed, task_id)


def index_stage_records(
    records: Iterable[Mapping[str, Any]],
    expected_loops: int | None = None,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Index records of a single cascade stage by ``(benchmark, seed, task_id)``."""
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for rec in records:
        if "task_id" not in rec or "loops" not in rec or "passed" not in rec:
            raise ValueError("Each result record must contain 'task_id', 'loops', and 'passed'")
        loops = int(rec["loops"])
        if loops not in DORY2_VALID_LOOPS:
            raise ValueError(f"Invalid loops={loops!r} for task_id={rec['task_id']!r}")
        if expected_loops is not None and loops != expected_loops:
            raise ValueError(
                f"Expected loops={expected_loops} for stage, got loops={loops} "
                f"on task_id={rec['task_id']!r}"
            )
        key = _pair_key(rec)
        if key in indexed:
            raise ValueError(f"Duplicate record for (benchmark, seed, task_id)={key!r} in stage")
        indexed[key] = dict(rec)
    return indexed


def split_records_by_loops(
    records: Iterable[Mapping[str, Any]],
    stages: Sequence[int],
) -> list[list[dict[str, Any]]]:
    """Partition a combined JSONL record stream into per-stage lists ordered by ``stages``."""
    if len(stages) < 2:
        raise ValueError("Cascade requires at least 2 stages (e.g. [1, 2] or [1, 4])")
    if len(set(stages)) != len(stages):
        raise ValueError(f"Duplicate loop counts in stages={stages!r}")
    for k in stages:
        if k not in DORY2_VALID_LOOPS:
            raise ValueError(f"Invalid stage loop count {k!r}; expected one of {DORY2_VALID_LOOPS}")
    buckets: dict[int, list[dict[str, Any]]] = {k: [] for k in stages}
    for rec in records:
        loops = int(rec["loops"])
        if loops in buckets:
            buckets[loops].append(dict(rec))
    return [buckets[k] for k in stages]


def _safe_mean(values: Sequence[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def _sample_std(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = _safe_mean(values)
    var = sum((v - mean) ** 2 for v in values) / float(len(values) - 1)
    return math.sqrt(var)


def _cost_per_solved(total_cost: float, n_solved: int) -> float | None:
    if n_solved <= 0:
        return None
    return total_cost / float(n_solved)


def _summarize_baseline(records: Sequence[Mapping[str, Any]], loops: int) -> dict[str, Any]:
    n = len(records)
    solved = sum(1 for r in records if bool(r["passed"]))
    prompt_toks = sum(int(r.get("prompt_tokens", 0)) for r in records)
    comp_toks = sum(int(r.get("completion_tokens", 0)) for r in records)
    lw_comp_toks = sum(layer_weighted_tokens(int(r.get("completion_tokens", 0)), loops) for r in records)
    elapsed = sum(float(r.get("elapsed_s", 0.0)) for r in records)
    return {
        "loops": loops,
        "effective_layers": effective_layers(loops),
        "n_pairs": n,
        "n_solved": solved,
        "pass_at_1": (solved / float(n)) if n else 0.0,
        "mean_prompt_tokens": (prompt_toks / float(n)) if n else 0.0,
        "mean_completion_tokens": (comp_toks / float(n)) if n else 0.0,
        "mean_total_tokens": ((prompt_toks + comp_toks) / float(n)) if n else 0.0,
        "mean_layer_weighted_completion_tokens": (lw_comp_toks / float(n)) if n else 0.0,
        "mean_elapsed_s": (elapsed / float(n)) if n else 0.0,
        "cost_per_solved_task_s": _cost_per_solved(elapsed, solved),
        "cost_per_solved_task_lw_tokens": _cost_per_solved(lw_comp_toks, solved),
    }


def simulate_cascade(
    stage_records: Sequence[Iterable[Mapping[str, Any]]],
    policy: CascadePolicy,
    *,
    strict_pairing: bool = False,
) -> dict[str, Any]:
    """Run an offline paired cascade simulation across 2+ loop-depth stages.

    Each element of ``stage_records`` corresponds to one depth stage in order
    (e.g. ``[k1_records, k2_records]`` or ``[k1_records, k2_records, k4_records]``).
    Only ``(benchmark, seed, task_id)`` keys present in all stages are simulated.
    """
    if len(stage_records) < 2:
        raise ValueError("Cascade simulation requires at least 2 stages")

    indexed_stages: list[dict[tuple[str, int, str], dict[str, Any]]] = []
    stage_loops: list[int] = []
    for idx, recs in enumerate(stage_records):
        indexed = index_stage_records(recs)
        if not indexed:
            raise ValueError(f"Stage {idx} has no records")
        loops_set = {int(r["loops"]) for r in indexed.values()}
        if len(loops_set) != 1:
            raise ValueError(f"Stage {idx} mixes multiple loop counts: {sorted(loops_set)}")
        stage_loops.append(next(iter(loops_set)))
        indexed_stages.append(indexed)

    if len(set(stage_loops)) != len(stage_loops):
        raise ValueError(f"Stages must have distinct loop counts, got {stage_loops}")

    all_keys: set[tuple[str, int, str]] = set()
    for idx_map in indexed_stages:
        all_keys.update(idx_map.keys())

    common_keys = sorted(set.intersection(*(set(m.keys()) for m in indexed_stages)))
    unpaired_count = len(all_keys) - len(common_keys)
    if strict_pairing and unpaired_count > 0:
        raise ValueError(
            f"strict_pairing enabled: {unpaired_count} unpaired (benchmark, seed, task_id) keys"
        )
    if not common_keys:
        raise ValueError("No paired (benchmark, seed, task_id) records found across stages")

    decisions_out: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    stage_exit_counts: dict[int, int] = {k: 0 for k in stage_loops}

    total_calls = 0
    total_discarded_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_discarded_prompt_tokens = 0
    total_discarded_completion_tokens = 0
    total_lw_completion_tokens = 0.0
    total_discarded_lw_completion_tokens = 0.0
    total_model_elapsed_s = 0.0
    total_discarded_elapsed_s = 0.0
    total_routing_elapsed_s = 0.0
    n_solved = 0
    oracle_solved = 0

    per_seed_buckets: dict[int, list[dict[str, Any]]] = {}

    for key in common_keys:
        benchmark, seed, task_id = key
        records_for_key = [stage_map[key] for stage_map in indexed_stages]
        if any(bool(r["passed"]) for r in records_for_key):
            oracle_solved += 1

        call_prompt_tokens = 0
        call_completion_tokens = 0
        call_lw_tokens = 0.0
        call_model_elapsed_s = 0.0
        call_routing_elapsed_s = 0.0
        discarded_calls = 0
        discarded_prompt_tokens = 0
        discarded_completion_tokens = 0
        discarded_lw_tokens = 0.0
        discarded_elapsed_s = 0.0
        escalation_trace: list[dict[str, Any]] = []

        chosen_stage_idx = len(records_for_key) - 1
        for s_idx, raw_rec in enumerate(records_for_key):
            # Project to ObservableResponse BEFORE any routing call so `passed`
            # is structurally inaccessible to the router.
            obs = to_observable(raw_rec)
            lw = layer_weighted_tokens(obs.completion_tokens, obs.loops)
            call_prompt_tokens += obs.prompt_tokens
            call_completion_tokens += obs.completion_tokens
            call_lw_tokens += lw
            call_model_elapsed_s += obs.elapsed_s

            is_last_stage = s_idx == (len(records_for_key) - 1)
            if is_last_stage:
                chosen_stage_idx = s_idx
                break

            decision = should_escalate(obs, policy)
            call_routing_elapsed_s += decision.routing_time_s
            escalation_trace.append(
                {
                    "from_loops": obs.loops,
                    "to_loops": stage_loops[s_idx + 1],
                    "escalate": decision.escalate,
                    "reasons": list(decision.reasons),
                    "routing_time_s": decision.routing_time_s,
                }
            )
            if not decision.escalate:
                chosen_stage_idx = s_idx
                break

            # Current stage call is discarded because we escalate to the next stage.
            discarded_calls += 1
            discarded_prompt_tokens += obs.prompt_tokens
            discarded_completion_tokens += obs.completion_tokens
            discarded_lw_tokens += lw
            discarded_elapsed_s += obs.elapsed_s
            for reason in decision.reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

        chosen_rec = records_for_key[chosen_stage_idx]
        final_loops = stage_loops[chosen_stage_idx]
        final_passed = bool(chosen_rec["passed"])
        calls_made = chosen_stage_idx + 1
        item_total_elapsed_s = call_model_elapsed_s + call_routing_elapsed_s

        stage_exit_counts[final_loops] += 1
        total_calls += calls_made
        total_discarded_calls += discarded_calls
        total_prompt_tokens += call_prompt_tokens
        total_completion_tokens += call_completion_tokens
        total_discarded_prompt_tokens += discarded_prompt_tokens
        total_discarded_completion_tokens += discarded_completion_tokens
        total_lw_completion_tokens += call_lw_tokens
        total_discarded_lw_completion_tokens += discarded_lw_tokens
        total_model_elapsed_s += call_model_elapsed_s
        total_discarded_elapsed_s += discarded_elapsed_s
        total_routing_elapsed_s += call_routing_elapsed_s
        if final_passed:
            n_solved += 1

        decision_row = {
            "task_id": task_id,
            "benchmark": benchmark,
            "arm": f"cascade_{policy.name}_{'_'.join(f'K{k}' for k in stage_loops)}",
            "seed": seed,
            "passed": final_passed,
            "prompt_tokens": call_prompt_tokens,
            "completion_tokens": call_completion_tokens,
            "reasoning_tokens": chosen_rec.get("reasoning_tokens"),
            "elapsed_s": item_total_elapsed_s,
            "truncated": bool(chosen_rec.get("truncated", False)),
            "empty": bool(chosen_rec.get("empty", False)),
            "model": str(chosen_rec.get("model", DORY2_MODEL_ID)),
            "loops": final_loops,
            "per_request_loops": True,
            "kv_mode": str(chosen_rec.get("kv_mode", "per_loop")),
            "calls_made": calls_made,
            "discarded_calls": discarded_calls,
            "discarded_prompt_tokens": discarded_prompt_tokens,
            "discarded_completion_tokens": discarded_completion_tokens,
            "discarded_elapsed_s": discarded_elapsed_s,
            "routing_elapsed_s": call_routing_elapsed_s,
            "layer_weighted_completion_tokens": call_lw_tokens,
            "discarded_layer_weighted_completion_tokens": discarded_lw_tokens,
            "escalated": chosen_stage_idx > 0,
            "escalation_trace": escalation_trace,
        }
        for _meta_key in (
            "max_tokens",
            "temperature",
            "top_p",
            "protocol",
            "eval_protocol",
            "protocol_version",
            "dataset_version",
            "harness",
            "protocol_id",
            "task_sha256",
            "thinking",
            "shard_index",
            "num_shards",
        ):
            if _meta_key in chosen_rec and chosen_rec[_meta_key] is not None:
                decision_row[_meta_key] = chosen_rec[_meta_key]
        decisions_out.append(decision_row)
        per_seed_buckets.setdefault(seed, []).append(decision_row)

    n_pairs = len(common_keys)
    total_elapsed_s = total_model_elapsed_s + total_routing_elapsed_s
    cascade_pass_at_1 = n_solved / float(n_pairs)

    baselines: dict[str, dict[str, Any]] = {}
    for s_idx, loops in enumerate(stage_loops):
        stage_paired = [indexed_stages[s_idx][k] for k in common_keys]
        baselines[f"K{loops}"] = _summarize_baseline(stage_paired, loops)

    first_base = baselines[f"K{stage_loops[0]}"]
    last_base = baselines[f"K{stage_loops[-1]}"]

    per_seed_summary: dict[str, dict[str, Any]] = {}
    seed_pass_rates: list[float] = []
    for seed in sorted(per_seed_buckets):
        rows = per_seed_buckets[seed]
        s_n = len(rows)
        s_solved = sum(1 for r in rows if r["passed"])
        s_pass = s_solved / float(s_n)
        seed_pass_rates.append(s_pass)
        per_seed_summary[str(seed)] = {
            "n_tasks": s_n,
            "n_solved": s_solved,
            "pass_at_1": s_pass,
            "escalation_rate": sum(1 for r in rows if r["escalated"]) / float(s_n),
            "mean_completion_tokens": _safe_mean([float(r["completion_tokens"]) for r in rows]),
            "mean_layer_weighted_completion_tokens": _safe_mean(
                [float(r["layer_weighted_completion_tokens"]) for r in rows]
            ),
            "mean_elapsed_s": _safe_mean([float(r["elapsed_s"]) for r in rows]),
        }

    mean_lw = total_lw_completion_tokens / float(n_pairs)
    mean_elapsed = total_elapsed_s / float(n_pairs)
    last_lw = last_base["mean_layer_weighted_completion_tokens"]
    last_elapsed = last_base["mean_elapsed_s"]

    cascade_summary = {
        "n_pairs": n_pairs,
        "n_solved": n_solved,
        "pass_at_1": cascade_pass_at_1,
        "pass_at_1_seed_mean": _safe_mean(seed_pass_rates),
        "pass_at_1_seed_std": _sample_std(seed_pass_rates),
        "delta_pass_at_1_vs_first": cascade_pass_at_1 - first_base["pass_at_1"],
        "delta_pass_at_1_vs_last": cascade_pass_at_1 - last_base["pass_at_1"],
        "early_exit_rate": stage_exit_counts[stage_loops[0]] / float(n_pairs),
        "escalation_rate": 1.0 - (stage_exit_counts[stage_loops[0]] / float(n_pairs)),
        "stage_exit_counts": {f"K{k}": stage_exit_counts[k] for k in stage_loops},
        "stage_exit_rates": {f"K{k}": stage_exit_counts[k] / float(n_pairs) for k in stage_loops},
        "escalation_reason_counts": dict(sorted(reason_counts.items())),
        "mean_calls_per_task": total_calls / float(n_pairs),
        "total_calls": total_calls,
        "total_discarded_calls": total_discarded_calls,
        "mean_prompt_tokens": total_prompt_tokens / float(n_pairs),
        "mean_completion_tokens": total_completion_tokens / float(n_pairs),
        "mean_total_tokens": (total_prompt_tokens + total_completion_tokens) / float(n_pairs),
        "mean_discarded_prompt_tokens": total_discarded_prompt_tokens / float(n_pairs),
        "mean_discarded_completion_tokens": total_discarded_completion_tokens / float(n_pairs),
        "discarded_completion_token_share": (
            total_discarded_completion_tokens / float(total_completion_tokens)
            if total_completion_tokens > 0
            else 0.0
        ),
        "mean_layer_weighted_completion_tokens": mean_lw,
        "mean_discarded_layer_weighted_completion_tokens": (
            total_discarded_lw_completion_tokens / float(n_pairs)
        ),
        "mean_model_elapsed_s": total_model_elapsed_s / float(n_pairs),
        "mean_discarded_elapsed_s": total_discarded_elapsed_s / float(n_pairs),
        "mean_routing_elapsed_s": total_routing_elapsed_s / float(n_pairs),
        "mean_elapsed_s": mean_elapsed,
        "routing_overhead_share": (
            total_routing_elapsed_s / total_elapsed_s if total_elapsed_s > 0.0 else 0.0
        ),
        "cost_per_solved_task_s": _cost_per_solved(total_elapsed_s, n_solved),
        "cost_per_solved_task_lw_tokens": _cost_per_solved(total_lw_completion_tokens, n_solved),
        "lw_token_savings_vs_last": (
            1.0 - (mean_lw / last_lw) if last_lw > 0.0 else None
        ),
        "elapsed_savings_vs_last": (
            1.0 - (mean_elapsed / last_elapsed) if last_elapsed > 0.0 else None
        ),
    }

    return {
        "model": DORY2_MODEL_ID,
        "config_sha": DORY2_CONFIG_SHA,
        "stages": stage_loops,
        "policy": asdict(policy),
        "pairing": {
            "paired_count": n_pairs,
            "unpaired_dropped_count": unpaired_count,
            "seeds": sorted(per_seed_buckets.keys()),
        },
        "cascade": cascade_summary,
        "baselines": baselines,
        "oracle_upper_bound_not_deployable": {
            "n_solved": oracle_solved,
            "pass_at_1": oracle_solved / float(n_pairs),
        },
        "per_seed": per_seed_summary,
        "decisions": decisions_out,
    }


def audit_no_leakage(
    stage_records: Sequence[Sequence[Mapping[str, Any]]],
    policy: CascadePolicy,
) -> dict[str, Any]:
    """Verify that flipping ``passed`` on all records leaves every routing decision unchanged."""
    base = simulate_cascade(stage_records, policy)
    flipped_stages = [
        [{**rec, "passed": not bool(rec["passed"])} for rec in stage]
        for stage in stage_records
    ]
    flipped = simulate_cascade(flipped_stages, policy)

    mismatches: list[str] = []
    for row_a, row_b in zip(base["decisions"], flipped["decisions"]):
        for field in (
            "task_id",
            "seed",
            "loops",
            "escalated",
            "calls_made",
            "discarded_calls",
            "prompt_tokens",
            "completion_tokens",
            "discarded_completion_tokens",
        ):
            if row_a[field] != row_b[field]:
                mismatches.append(f"{row_a['task_id']}@seed={row_a['seed']}: {field}")
                break
        reasons_a = [step["reasons"] for step in row_a["escalation_trace"]]
        reasons_b = [step["reasons"] for step in row_b["escalation_trace"]]
        if reasons_a != reasons_b:
            mismatches.append(f"{row_a['task_id']}@seed={row_a['seed']}: reasons")

    return {
        "passed": len(mismatches) == 0,
        "n_checked": len(base["decisions"]),
        "mismatches": mismatches,
    }


def format_report_markdown(report: Mapping[str, Any]) -> str:
    """Format a compact Markdown summary of a cascade simulation report."""
    stages = report["stages"]
    stage_label = " -> ".join(f"K{k}" for k in stages)
    cas = report["cascade"]
    policy_name = report["policy"]["name"]

    lines = [
        f"# Dory2.0 Offline Depth-Cascade Report ({stage_label})",
        f"- Policy: `{policy_name}` | Paired items: `{report['pairing']['paired_count']}` "
        f"(dropped unpaired: `{report['pairing']['unpaired_dropped_count']}`) | "
        f"Seeds: `{report['pairing']['seeds']}`",
        "",
        "| Arm | pass@1 | Mean Comp Tok | Mean LW Comp Tok | Mean Elapsed (s) | Cost/Solved (LW Tok) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in stages:
        b = report["baselines"][f"K{k}"]
        cps = (
            f"{b['cost_per_solved_task_lw_tokens']:.1f}"
            if b["cost_per_solved_task_lw_tokens"] is not None
            else "n/a"
        )
        lines.append(
            f"| Always K{k} | {b['pass_at_1']:.4f} | {b['mean_completion_tokens']:.1f} | "
            f"{b['mean_layer_weighted_completion_tokens']:.1f} | {b['mean_elapsed_s']:.4f} | {cps} |"
        )
    cas_cps = (
        f"{cas['cost_per_solved_task_lw_tokens']:.1f}"
        if cas["cost_per_solved_task_lw_tokens"] is not None
        else "n/a"
    )
    lines.append(
        f"| **Cascade ({policy_name})** | **{cas['pass_at_1']:.4f}** | "
        f"**{cas['mean_completion_tokens']:.1f}** | "
        f"**{cas['mean_layer_weighted_completion_tokens']:.1f}** | "
        f"**{cas['mean_elapsed_s']:.4f}** | **{cas_cps}** |"
    )
    oracle = report["oracle_upper_bound_not_deployable"]
    lines.append(f"| Oracle (non-deployable ceiling) | {oracle['pass_at_1']:.4f} | - | - | - | - |")
    lines.extend(
        [
            "",
            f"- Early-exit at K{stages[0]}: `{cas['early_exit_rate']:.2%}` | "
            f"Escalated: `{cas['escalation_rate']:.2%}` | "
            f"Discarded calls: `{cas['total_discarded_calls']}` "
            f"({cas['discarded_completion_token_share']:.2%} of completion tokens)",
            f"- Routing overhead: `{cas['mean_routing_elapsed_s'] * 1e3:.3f} ms/task` "
            f"(`{cas['routing_overhead_share']:.4%}` of total elapsed)",
        ]
    )
    if cas["lw_token_savings_vs_last"] is not None:
        lines.append(
            f"- Layer-weighted token savings vs Always K{stages[-1]}: "
            f"`{cas['lw_token_savings_vs_last']:+.2%}`"
        )
    if cas["escalation_reason_counts"]:
        reasons_str = ", ".join(
            f"{k}={v}" for k, v in cas["escalation_reason_counts"].items()
        )
        lines.append(f"- Escalation reasons: {reasons_str}")
    return "\n".join(lines)
