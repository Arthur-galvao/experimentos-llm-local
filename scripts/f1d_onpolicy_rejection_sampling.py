#!/usr/bin/env python3
"""F1d -- On-Policy Best-of-N rejection sampling for the Dory coder.

For every problem, sample `--n-samples` rollouts from the current policy with
vLLM (official Dory sampling defaults: temperature 1.0, top_p 0.95, n_loops 2),
keep the shortest passing rollout whose `think` block is neither empty nor
truncated, and write it as an SFT row accepted by `scripts/f1b_sft_lora_colab.py`
(`_row_to_messages`).

The Think-Guard (`--min-think-tokens`) masks `think_close` to -inf during
generation, exactly like `scripts/eval_ood_ablations_vllm.py`. Even then a
passing rollout is rejected when its CoT has fewer than `--min-cot-tokens`
tokens: a micro-CoT that happens to pass must never leak into SFT.

All heavy imports (vllm / transformers / torch) are lazy inside `--mode run`, so
the unit tests and `--mode dry-run` run on CPU without any of them.

Usage:
    # validate CLI + dataset + prompt format, no model, no GPU:
    python scripts/f1d_onpolicy_rejection_sampling.py --mode dry-run

    # generate the SFT set on Colab (merged F1c BF16 model):
    python scripts/f1d_onpolicy_rejection_sampling.py --mode run \
        --merged-dir /content/.../f1c/merged_bf16 \
        --output-jsonl /content/drive/MyDrive/coder-comprimido/f1d/onpolicy_sft.jsonl \
        --stats-json /content/drive/MyDrive/coder-comprimido/f1d/onpolicy_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Tags are assembled from pieces so no editor/formatter can mangle them.
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"
FALLBACK_THINK_CLOSE_ID = 13

LCB_SYSTEM_MESSAGE = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
_LCB_FORMAT_WITHOUT_STARTER = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
    "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_problems_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.exists():
        return p
    cand = _repo_root() / p
    return cand if cand.exists() else p


# --------------------------------------------------------------------------- #
# Prompt / token helpers (stdlib only)
# --------------------------------------------------------------------------- #
def build_user_prompt(problem: str, starter_code: str = "") -> str:
    """Exact copy of `lib.evals._build_lcb_prompt` (kept local: no `lib` import on CPU)."""
    prompt = f"### Question:\n{problem}\n\n"
    if starter_code:
        prompt += (
            "### Format: You will use the following starter code to write the solution to the problem and "
            "enclose your code within delimiters.\n"
        )
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {_LCB_FORMAT_WITHOUT_STARTER}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Tokenizer count when available, else the same deterministic fallback as `lib.gen`."""
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))
    return len(_TOKEN_RE.findall(text))


# --------------------------------------------------------------------------- #
# Rollout parsing / code extraction
# --------------------------------------------------------------------------- #
def parse_rollout(text: str, *, prompt_ended_with_think: bool = True) -> dict[str, Any]:
    """Split a generation into `(cot, answer, empty_cot, truncated)`.

    The prompt already ends with `think_open`, so a generation normally starts
    inside the think block and only contains `think_close`. A missing
    `think_close` means the rollout was truncated at `max_new_tokens`:
    `truncated=True`, no answer, and it is never `empty_cot` (there is no
    closed, zero-token think block).
    """
    body = text or ""
    open_idx = body.find(THINK_OPEN)
    close_idx = body.find(THINK_CLOSE)
    if close_idx == -1:
        if open_idx == -1 and not prompt_ended_with_think:
            # Plain answer with no think tags at all: nothing was truncated.
            return {"cot": "", "answer": body.strip(), "empty_cot": False, "truncated": False}
        cot = body[open_idx + len(THINK_OPEN) :] if open_idx != -1 else body
        return {
            "cot": cot.strip(),
            "answer": "",
            "empty_cot": False,
            "truncated": True,
        }
    start = open_idx + len(THINK_OPEN) if open_idx != -1 and open_idx < close_idx else 0
    cot = body[start:close_idx].strip()
    answer = body[close_idx + len(THINK_CLOSE) :].strip()
    return {
        "cot": cot,
        "answer": answer,
        "empty_cot": not cot,
        "truncated": False,
    }


def extract_python_code(answer: str) -> str:
    """Python code from the answer: fenced block(s) preferred, raw text otherwise.

    With several fences the LAST non-empty one wins: models put the final
    solution after any scratch/placeholder snippet.
    """
    text = answer or ""
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    blocks = [b for b in blocks if b]
    if blocks:
        return blocks[-1]
    return text.strip()


# --------------------------------------------------------------------------- #
# Sandboxed test execution (subprocess + timeout)
# --------------------------------------------------------------------------- #
def _normalize_output(text: str) -> str:
    return "\n".join(line.strip() for line in (text or "").strip().splitlines()).strip()


def run_tests(
    code: str,
    tests: list[dict[str, Any]],
    *,
    timeout: float = 2.0,
    python: str | None = None,
) -> dict[str, Any]:
    """Run every `{input, output}` test in an isolated subprocess; require 100% pass.

    The candidate is written once to a temp file and executed per test with the
    test input on stdin. A test passes only when the process exits 0 and its
    stdout (line-stripped) matches the expected output. Timeout, syntax error
    and runtime error all fail that test.
    """
    results: list[dict[str, Any]] = []
    exe = python or sys.executable
    if not code.strip():
        return {
            "all_passed": False,
            "n_passed": 0,
            "n_tests": len(tests),
            "results": [],
            "error": "empty_code",
        }
    if not tests:
        return {
            "all_passed": False,
            "n_passed": 0,
            "n_tests": 0,
            "results": [],
            "error": "no_tests",
        }
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    with tempfile.TemporaryDirectory(prefix="f1d_test_") as td:
        path = Path(td) / "solution.py"
        path.write_text(code, encoding="utf-8")
        for test in tests:
            expected = str(test.get("output", ""))
            stdin = str(test.get("input", ""))
            entry: dict[str, Any] = {"passed": False, "error": None}
            try:
                proc = subprocess.run(
                    [exe, str(path)],
                    input=stdin,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                    cwd=td,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                entry["error"] = "timeout"
                results.append(entry)
                continue
            except OSError as exc:
                entry["error"] = f"os_error: {exc}"
                results.append(entry)
                continue
            entry["stdout"] = proc.stdout
            entry["stderr"] = proc.stderr[-2000:] if proc.stderr else ""
            if proc.returncode != 0:
                entry["error"] = "runtime_error"
            elif _normalize_output(proc.stdout) != _normalize_output(expected):
                entry["error"] = "wrong_output"
            else:
                entry["passed"] = True
            results.append(entry)
    n_passed = sum(1 for r in results if r["passed"])
    return {
        "all_passed": n_passed == len(tests),
        "n_passed": n_passed,
        "n_tests": len(tests),
        "results": results,
        "error": None,
    }


# --------------------------------------------------------------------------- #
# Best-of-N selection
# --------------------------------------------------------------------------- #
def rejection_reason(
    rollout: dict[str, Any], *, min_cot_tokens: int = 64, max_cot_tokens: int = 4096
) -> str | None:
    """Why a rollout cannot be selected, or None when it is a valid candidate."""
    if not rollout.get("all_passed"):
        return "not_passing"
    if rollout.get("empty_cot"):
        return "empty_cot"
    if rollout.get("truncated"):
        return "truncated"
    n_cot = int(rollout.get("n_cot_tokens", 0))
    if n_cot < int(min_cot_tokens):
        return "too_short"
    if int(max_cot_tokens) > 0 and n_cot > int(max_cot_tokens):
        return "too_long"
    return None


def select_shortest_passing_rollout(
    rollouts: list[dict[str, Any]],
    *,
    min_cot_tokens: int = 64,
    max_cot_tokens: int = 4096,
) -> dict[str, Any] | None:
    """Shortest passing rollout with a non-empty, non-truncated CoT in range.

    Tie-break: fewer total tokens, then lower sample index.
    """
    candidates = [
        r
        for r in rollouts
        if rejection_reason(r, min_cot_tokens=min_cot_tokens, max_cot_tokens=max_cot_tokens) is None
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (
            int(r.get("n_cot_tokens", 0)),
            int(r.get("n_total_tokens", 0)),
            int(r.get("index", 0)),
        ),
    )


# --------------------------------------------------------------------------- #
# SFT row / stats
# --------------------------------------------------------------------------- #
def make_sft_row(
    *,
    task_id: str,
    problem: str,
    user_prompt: str,
    rollout: dict[str, Any],
    system: str = LCB_SYSTEM_MESSAGE,
    n_samples: int = 0,
) -> dict[str, Any]:
    """Row that `scripts/f1b_sft_lora_colab.py::_row_to_messages` accepts cleanly."""
    return {
        "task_id": str(task_id),
        "problem": problem,
        "system": system,
        "user": user_prompt,
        "cot": str(rollout.get("cot", "")).strip(),
        "answer": str(rollout.get("answer", "")).strip(),
        "n_cot_tokens": int(rollout.get("n_cot_tokens", 0)),
        "n_total_tokens": int(rollout.get("n_total_tokens", 0)),
        "empty_cot": bool(rollout.get("empty_cot", False)),
        "truncated": False,
        "passed": True,
        "n_samples": int(n_samples),
        "sample_index": int(rollout.get("index", 0)),
        "source": "f1d_onpolicy_rs",
    }


def _p90(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)
    return float(ordered[max(0, idx)])


def compute_stats(
    *,
    rows: list[dict[str, Any]],
    n_problems: int,
    pass_at_n: float,
    n_empty_cot_rollouts: int,
    n_rejected_too_short: int,
    n_rejected_too_long: int,
    n_rollouts: int,
    wall_s: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cot = [float(r.get("n_cot_tokens", 0)) for r in rows]
    total = [float(r.get("n_total_tokens", 0)) for r in rows]
    return {
        "script": "f1d_onpolicy_rejection_sampling",
        "mode": "run",
        "n_problems": int(n_problems),
        "n_selected": len(rows),
        "n_rollouts": int(n_rollouts),
        "pass_at_n": round(float(pass_at_n), 4),
        "mean_cot_tokens": round(statistics.fmean(cot), 2) if cot else 0.0,
        "median_cot_tokens": round(statistics.median(cot), 2) if cot else 0.0,
        "p90_cot_tokens": round(_p90(cot), 2),
        "mean_total_tokens": round(statistics.fmean(total), 2) if total else 0.0,
        # n_empty_cot counts EMITTED SFT rows: always 0 by construction (selection rejects them).
        "n_empty_cot": sum(1 for r in rows if r.get("empty_cot")),
        "n_empty_cot_rollouts": int(n_empty_cot_rollouts),
        "n_rejected_too_short": int(n_rejected_too_short),
        "n_rejected_too_long": int(n_rejected_too_long),
        "wall_s": round(float(wall_s), 3),
        "config": {
            "n_samples": int(args.n_samples),
            "min_think_tokens": int(args.min_think_tokens),
            "min_cot_tokens": int(args.min_cot_tokens),
            "max_cot_tokens": int(args.max_cot_tokens),
            "max_new_tokens": int(args.max_new_tokens),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "seed": int(args.seed),
            "n_loops": int(args.n_loops),
            "test_timeout": float(args.test_timeout),
            "workers": int(args.workers),
        },
    }


# --------------------------------------------------------------------------- #
# Problem loading
# --------------------------------------------------------------------------- #
def _normalize_problem(row: dict[str, Any]) -> dict[str, Any] | None:
    problem = row.get("problem") or row.get("prompt") or row.get("question")
    if not isinstance(problem, str) or not problem.strip():
        return None
    tests = row.get("tests") or row.get("io_examples") or []
    io_examples = [
        {"input": str(t.get("input", "")), "output": str(t.get("output", ""))}
        for t in tests
        if isinstance(t, dict)
    ]
    if not io_examples:
        return None
    return {
        "task_id": str(row.get("task_id") or row.get("id") or "?"),
        "problem": problem,
        "tests": io_examples,
    }


def load_problems(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise SystemExit(f"[f1d] problems JSONL not found: {path}")
    if path.stat().st_size == 0:
        raise SystemExit(f"[f1d] problems JSONL is empty: {path}")
    problems: list[dict[str, Any]] = []
    rows = 0
    for ln_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"[f1d] invalid JSON at {path}:{ln_no}: {exc}") from exc
        if not isinstance(row, dict):
            continue
        norm = _normalize_problem(row)
        if norm is not None:
            problems.append(norm)
    if not problems:
        raise SystemExit(f"[f1d] no usable problem in {path} ({rows} rows read)")
    print(f"[f1d] problems: {len(problems)}/{rows} usable from {path}")
    return problems


# --------------------------------------------------------------------------- #
# Checkpointing / chunking (CPU only, unit-tested without vLLM)
# --------------------------------------------------------------------------- #
def _chunk_items(items: list[Any], chunk_size: int) -> list[list[Any]]:
    """Split `items` into chunks; `chunk_size <= 0` means one batch with everything left."""
    seq = list(items)
    if not seq:
        return []
    if chunk_size is None or chunk_size <= 0:
        return [seq]
    return [seq[i : i + chunk_size] for i in range(0, len(seq), chunk_size)]


def _done_ids_path(out_path: Path) -> Path:
    return Path(str(out_path) + ".done_ids.json")


def _load_done_ids(path: Path) -> set[str]:
    """Completed task_ids from the companion state file (missing/corrupt = empty)."""
    p = Path(path)
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    if isinstance(data, dict):
        data = data.get("done_ids", [])
    if not isinstance(data, list):
        return set()
    return {str(x) for x in data}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Valid JSON object rows already in a JSONL file (tolerates partial last line)."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _read_task_ids(path: Path) -> set[str]:
    return {str(r["task_id"]) for r in _read_rows(path) if r.get("task_id") is not None}


def _atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON via a same-dir temp file + os.replace so a timeout never corrupts state."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _init_run_state(
    out_path: Path, problems: list[dict[str, Any]], *, resume: bool
) -> dict[str, Any]:
    """Resume plan: done_ids, remaining problems, file mode and rows already emitted."""
    out_path = Path(out_path)
    done_path = _done_ids_path(out_path)
    if resume:
        # Companion state covers 0-pass problems; the JSONL is a fallback.
        done_ids = _load_done_ids(done_path) | _read_task_ids(out_path)
        existing_rows = _read_rows(out_path)
        mode = "a"
    else:
        done_ids = set()
        existing_rows = []
        mode = "w"
        if done_path.exists():
            done_path.unlink()
    remaining = [p for p in problems if str(p["task_id"]) not in done_ids]
    return {
        "done_ids": done_ids,
        "remaining": remaining,
        "mode": mode,
        "existing_rows": existing_rows,
        "done_path": done_path,
    }


def _process_chunks(
    *,
    args: argparse.Namespace,
    chunks: list[list[dict[str, Any]]],
    tokenizer: Any,
    generate_fn: Any,
    evaluate_fn: Any,
    out_fh: Any,
    done_ids: set[str],
    done_path: Path,
    stats_path: Path | None,
    total_problems: int,
    t_start: float,
    existing_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate/evaluate/save one chunk at a time, checkpointing after every chunk."""
    rows: list[dict[str, Any]] = list(existing_rows or [])
    n_rollouts = 0
    n_pass_problems = 0
    tot_empty = tot_short = tot_long = 0
    n_chunks = len(chunks)
    stats: dict[str, Any] = {}
    for i, chunk in enumerate(chunks, 1):
        user_prompts = [build_user_prompt(p["problem"]) for p in chunk]
        # Exact same system message + apply_chat_template path as before.
        chat_prompts = [_build_chat_prompt(tokenizer, up) for up in user_prompts]
        requests = generate_fn(chat_prompts)
        selected_chunk = 0
        for problem, up, req in zip(chunk, user_prompts, requests):
            rollouts, counters = evaluate_fn(problem, req)
            n_rollouts += len(rollouts)
            tot_empty += counters["n_empty_cot_rollouts"]
            tot_short += counters["n_rejected_too_short"]
            tot_long += counters["n_rejected_too_long"]
            if any(r.get("all_passed") for r in rollouts):
                n_pass_problems += 1
            chosen = select_shortest_passing_rollout(
                rollouts,
                min_cot_tokens=args.min_cot_tokens,
                max_cot_tokens=args.max_cot_tokens,
            )
            if chosen is not None:
                row = make_sft_row(
                    task_id=problem["task_id"],
                    problem=problem["problem"],
                    user_prompt=up,
                    rollout=chosen,
                    n_samples=len(rollouts),
                )
                rows.append(row)
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                selected_chunk += 1
            # Mark done even with 0 passing rollouts so resume never regenerates it.
            done_ids.add(str(problem["task_id"]))
        out_fh.flush()
        os.fsync(out_fh.fileno())
        _atomic_write_json(done_path, sorted(done_ids))
        stats = compute_stats(
            rows=rows,
            n_problems=total_problems,
            pass_at_n=n_pass_problems / max(1, total_problems),
            n_empty_cot_rollouts=tot_empty,
            n_rejected_too_short=tot_short,
            n_rejected_too_long=tot_long,
            n_rollouts=n_rollouts,
            wall_s=time.time() - t_start,
            args=args,
        )
        if stats_path is not None:
            _atomic_write_json(stats_path, stats)
        elapsed = time.time() - t_start
        print(
            f"[f1d] chunk {i}/{n_chunks} | done={len(done_ids)}/{total_problems} | "
            f"selected_chunk={selected_chunk} | selected_total={len(rows)} | elapsed={elapsed:.1f}s",
            flush=True,
        )
    return stats


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="F1d: On-Policy Best-of-N rejection sampling (shortest passing CoT) for SFT.",
    )
    p.add_argument("--mode", choices=("dry-run", "run"), default="dry-run")
    p.add_argument("--merged-dir", default=None, help="merged BF16 F1c model dir for vLLM (required in run)")
    p.add_argument("--problems", default="data/f1a/problems_v2.jsonl", help="problems JSONL with tests")
    p.add_argument("--output-jsonl", default=None, help="SFT JSONL output (required in run)")
    p.add_argument("--stats-json", default=None, help="optional summary stats JSON")
    p.add_argument("--n-samples", type=int, default=8, help="Best-of-N rollouts per problem")
    p.add_argument("--min-think-tokens", type=int, default=16, help="Think-Guard masking during generation")
    p.add_argument("--min-cot-tokens", type=int, default=64, help="reject passing rollouts with a shorter CoT")
    p.add_argument("--max-cot-tokens", type=int, default=4096, help="reject longer CoTs (0 = no cap)")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-loops", type=int, default=2, help="Dory n_recurrent_loops")
    p.add_argument("--test-timeout", type=float, default=2.0, help="seconds per test case")
    p.add_argument("--workers", type=int, default=4, help="parallel CPU test workers")
    p.add_argument("--limit-problems", type=int, default=0, help="0 = all problems")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=25,
        help="problems per chunk (<= 0 = all remaining in one batch)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="resume from <output-jsonl>.done_ids.json (append, skip finished problems)",
    )
    return p.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.n_samples < 1:
        raise SystemExit("[f1d] --n-samples must be >= 1")
    if args.min_think_tokens < 0 or args.min_cot_tokens < 0 or args.max_cot_tokens < 0:
        raise SystemExit("[f1d] --min-think-tokens/--min-cot-tokens/--max-cot-tokens must be >= 0")
    if args.max_cot_tokens and args.max_cot_tokens < args.min_cot_tokens:
        raise SystemExit("[f1d] --max-cot-tokens must be 0 or >= --min-cot-tokens")
    if args.max_new_tokens < 16:
        raise SystemExit("[f1d] --max-new-tokens must be >= 16")
    if args.temperature < 0 or not (0.0 < args.top_p <= 1.0):
        raise SystemExit("[f1d] --temperature must be >= 0 and --top-p in (0, 1]")
    if args.n_loops < 1:
        raise SystemExit("[f1d] --n-loops must be >= 1")
    if args.test_timeout <= 0:
        raise SystemExit("[f1d] --test-timeout must be > 0")
    if args.workers < 1:
        raise SystemExit("[f1d] --workers must be >= 1")
    if args.limit_problems < 0:
        raise SystemExit("[f1d] --limit-problems must be >= 0")
    if args.mode == "run":
        if not args.merged_dir:
            raise SystemExit("[f1d] --merged-dir is required in --mode run")
        if not Path(args.merged_dir).expanduser().is_dir():
            raise SystemExit(f"[f1d] --merged-dir is not a directory: {args.merged_dir}")
        if not args.output_jsonl:
            raise SystemExit("[f1d] --output-jsonl is required in --mode run")


# --------------------------------------------------------------------------- #
# vLLM-only helpers (lazy imports)
# --------------------------------------------------------------------------- #
def _ensure_repo_on_path() -> None:
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def resolve_think_close_token_id(tokenizer: Any) -> tuple[int, str]:
    """Same resolution order as `eval_ood_ablations_vllm`, fallback 13."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
            if isinstance(tid, list) and len(tid) == 1:
                tid = tid[0]
            if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
                return int(tid), "convert_tokens_to_ids"
        except Exception:  # noqa: BLE001 - tokenizer-specific failure: fall through
            tid = None
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(THINK_CLOSE, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(THINK_CLOSE)
        if isinstance(ids, (list, tuple)) and len(ids) == 1:
            return int(ids[0]), "encode_single_token"
    return FALLBACK_THINK_CLOSE_ID, "fallback_13"


class MinThinkLogitsProcessor:
    """Mask `think_close` to -inf until `min_think_tokens` tokens are generated.

    Duck-typed copy of the eval-script guard (no torch import): supports both
    vLLM conventions `(token_ids, logits)` and
    `(prompt_tokens, generated_tokens, logits)` and mutates `logits` in place.
    """

    def __init__(self, think_close_token_id: int, min_think_tokens: int) -> None:
        self.think_close_token_id = int(think_close_token_id)
        self.min_think_tokens = int(min_think_tokens)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        logits = kwargs.get("logits")
        if len(args) >= 3:
            past_token_ids, logits = args[-2], args[-1]
        elif len(args) == 2:
            past_token_ids, logits = args
        elif len(args) == 1 and logits is None:
            past_token_ids, logits = (), args[0]
        else:
            past_token_ids = ()
        if logits is None:
            raise TypeError(
                f"MinThinkLogitsProcessor: no logits in args={len(args)} kwargs={sorted(kwargs)}"
            )
        try:
            n_past = len(past_token_ids)
        except TypeError:
            n_past = 0
        if n_past < self.min_think_tokens:
            try:
                logits[..., self.think_close_token_id] = float("-inf")
            except Exception:  # noqa: BLE001 - flat 1-D logits fallback
                logits[self.think_close_token_id] = float("-inf")
        return logits


def _load_tokenizer(merged_dir: str) -> Any:
    _ensure_repo_on_path()
    try:
        from lib.dory import load_dory_tokenizer

        return load_dory_tokenizer(merged_dir)
    except Exception:  # noqa: BLE001 - fall back to transformers
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)


def _official_sampling(merged_dir: str) -> dict[str, Any]:
    _ensure_repo_on_path()
    try:
        from lib.dory import official_sampling

        return dict(official_sampling(merged_dir))
    except Exception:  # noqa: BLE001 - official defaults fallback
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0}


def _build_engine(args: argparse.Namespace) -> Any:
    _ensure_repo_on_path()
    try:
        from lib.gen import _get_or_create_vllm_engine, build_dory_hf_overrides
    except ImportError:
        from vllm import LLM

        return LLM(
            model=args.merged_dir,
            trust_remote_code=True,
            dtype="bfloat16",
            seed=int(args.seed),
            gpu_memory_utilization=0.90,
            hf_overrides={
                "n_recurrent_loops": int(args.n_loops),
                "recurrent_kv_cache_mode": "per_loop",
            },
            max_model_len=int(args.max_new_tokens) + 4096,
        )
    return _get_or_create_vllm_engine(
        args.merged_dir,
        n_loops=int(args.n_loops),
        recurrent_kv_cache_mode="per_loop",
        hf_overrides=build_dory_hf_overrides(
            n_loops=int(args.n_loops), recurrent_kv_cache_mode="per_loop"
        ),
        limit_mm_per_prompt=None,
        seed=int(args.seed),
        max_model_len=int(args.max_new_tokens) + 4096,
    )


def _build_sampling_params(
    args: argparse.Namespace, close_id: int, official: dict[str, Any]
) -> tuple[Any, str]:
    """SamplingParams with the Think-Guard; abort loudly if vLLM rejects every mechanism."""
    from vllm import SamplingParams

    sampled = args.temperature > 1e-5
    top_k = int(official.get("top_k", 0) or 0)
    kwargs: dict[str, Any] = {
        "n": int(args.n_samples),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p) if sampled else 1.0,
        "top_k": top_k if sampled and top_k > 0 else -1,
        "presence_penalty": float(official.get("presence_penalty", 0.0) or 0.0) if sampled else 0.0,
        "max_tokens": int(args.max_new_tokens),
        "seed": int(args.seed),
        "skip_special_tokens": False,
    }
    guard = MinThinkLogitsProcessor(close_id, args.min_think_tokens)
    attempts = (
        ("logits_processors", {"logits_processors": [guard]}),
        ("logit_bias", {"logit_bias": {int(close_id): -100.0}}),
    )
    for mechanism, extra in attempts:
        try:
            return SamplingParams(**kwargs, **extra), mechanism
        except TypeError:
            continue
    raise SystemExit(
        f"[f1d][ERROR] vLLM rejected logits_processors and logit_bias for "
        f"min_think_tokens={args.min_think_tokens}; refusing to run without the Think-Guard"
    )


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def _dry_run(args: argparse.Namespace) -> dict[str, Any]:
    path = _resolve_problems_path(args.problems)
    problems = load_problems(path)
    if args.limit_problems:
        problems = problems[: args.limit_problems]
    n_tests = [len(p["tests"]) for p in problems]
    prompt_lens = [len(build_user_prompt(p["problem"])) for p in problems]
    print(
        f"[f1d] DRY-RUN mode | n_samples={args.n_samples} | min_think={args.min_think_tokens} | "
        f"min_cot={args.min_cot_tokens} | max_cot={args.max_cot_tokens} | "
        f"temp={args.temperature} top_p={args.top_p} n_loops={args.n_loops} seed={args.seed}"
    )
    print(
        f"[f1d] {len(problems)} problem(s) | tests/problem min={min(n_tests)} max={max(n_tests)} | "
        f"prompt chars mean={sum(prompt_lens) // max(1, len(prompt_lens))}"
    )
    preview = problems[0]
    prompt = build_user_prompt(preview["problem"])
    print(f"[f1d] first task_id={preview['task_id']} tests={len(preview['tests'])}")
    print("[f1d] prompt preview:\n" + "\n".join(prompt.splitlines()[:8]))
    print("[f1d] no model loaded, no GPU used, nothing written (pass --mode run to sample).")
    return {
        "mode": "dry-run",
        "n_problems": len(problems),
        "n_samples": int(args.n_samples),
        "min_cot_tokens": int(args.min_cot_tokens),
        "max_cot_tokens": int(args.max_cot_tokens),
        "n_tests_total": sum(n_tests),
    }


def _build_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": LCB_SYSTEM_MESSAGE},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return user_prompt


def _evaluate_outputs(
    args: argparse.Namespace,
    tokenizer: Any,
    problem: dict[str, Any],
    outputs: list[Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse N vLLM outputs for one problem, run tests in parallel, return rollouts + counters."""
    rollouts: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        text = out.text
        parsed = parse_rollout(text)
        truncated = bool(parsed["truncated"] or (
            getattr(out, "finish_reason", None) == "length" and THINK_CLOSE not in text
        ))
        token_ids = getattr(out, "token_ids", None)
        n_total = len(token_ids) if token_ids is not None else count_tokens(text, tokenizer)
        rollouts.append(
            {
                "index": idx,
                "text": text,
                "cot": parsed["cot"],
                "answer": parsed["answer"],
                "empty_cot": bool(parsed["empty_cot"]),
                "truncated": truncated,
                "n_cot_tokens": count_tokens(parsed["cot"], tokenizer),
                "n_total_tokens": int(n_total),
                "code": extract_python_code(parsed["answer"]),
            }
        )
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        outcomes = list(
            pool.map(
                lambda r: run_tests(
                    r["code"], problem["tests"], timeout=float(args.test_timeout)
                ),
                rollouts,
            )
        )
    for rollout, outcome in zip(rollouts, outcomes):
        rollout["all_passed"] = bool(outcome["all_passed"])
        rollout["n_tests_passed"] = int(outcome["n_passed"])
        rollout["n_tests"] = int(outcome["n_tests"])
    counters = {
        "n_empty_cot_rollouts": sum(1 for r in rollouts if r["empty_cot"]),
        "n_rejected_too_short": sum(
            1
            for r in rollouts
            if r["all_passed"]
            and not r["empty_cot"]
            and not r["truncated"]
            and r["n_cot_tokens"] < args.min_cot_tokens
        ),
        "n_rejected_too_long": sum(
            1
            for r in rollouts
            if r["all_passed"]
            and not r["empty_cot"]
            and not r["truncated"]
            and args.max_cot_tokens > 0
            and r["n_cot_tokens"] > args.max_cot_tokens
        ),
    }
    return rollouts, counters


def _run_problem(
    args: argparse.Namespace,
    llm: Any,
    sp: Any,
    tokenizer: Any,
    problem: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample N rollouts for one problem, test them in parallel, return per-rollout records + counters."""
    prompt = _build_chat_prompt(tokenizer, build_user_prompt(problem["problem"]))
    request = llm.generate([prompt], sp)
    return _evaluate_outputs(args, tokenizer, problem, request[0].outputs)


def _run(args: argparse.Namespace) -> dict[str, Any]:
    # Heavy imports only here: dry-run and the unit tests never touch them.
    import vllm  # noqa: F401  (validates the environment before any work)

    path = _resolve_problems_path(args.problems)
    problems = load_problems(path)
    if args.limit_problems:
        problems = problems[: args.limit_problems]

    out_path = Path(args.output_jsonl).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.stats_json).expanduser() if args.stats_json else None
    if stats_path is not None:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    state = _init_run_state(out_path, problems, resume=args.resume)
    chunks = _chunk_items(state["remaining"], args.chunk_size)
    print(
        f"[f1d] resume={args.resume} | problems={len(problems)} | "
        f"already_done={len(state['done_ids'])} | remaining={len(state['remaining'])} | "
        f"chunk_size={args.chunk_size} | chunks={len(chunks)} -> {out_path}",
        flush=True,
    )
    if not chunks:
        print("[f1d] nothing to do: every problem is already done", flush=True)
        return {}

    tokenizer = _load_tokenizer(str(Path(args.merged_dir).expanduser()))
    close_id, close_source = resolve_think_close_token_id(tokenizer)
    official = _official_sampling(str(Path(args.merged_dir).expanduser()))
    llm = _build_engine(args)
    sp, guard_mechanism = _build_sampling_params(args, close_id, official)
    print(
        f"[f1d] vLLM ready | n_samples={args.n_samples} | think-guard={guard_mechanism} "
        f"close_id={close_id} ({close_source}) min_think={args.min_think_tokens} | "
        f"sampling temp={args.temperature} top_p={args.top_p} n_loops={args.n_loops}"
    )

    with out_path.open(state["mode"], encoding="utf-8") as fh:
        stats = _process_chunks(
            args=args,
            chunks=chunks,
            tokenizer=tokenizer,
            generate_fn=lambda prompts: llm.generate(prompts, sp),
            evaluate_fn=lambda problem, req: _evaluate_outputs(
                args, tokenizer, problem, req.outputs
            ),
            out_fh=fh,
            done_ids=state["done_ids"],
            done_path=state["done_path"],
            stats_path=stats_path,
            total_problems=len(problems),
            t_start=t_start,
            existing_rows=state["existing_rows"],
        )

    if stats_path is not None:
        print(f"[f1d] stats -> {stats_path}")
    print(
        f"[f1d] DONE: {stats['n_selected']}/{stats['n_problems']} selected | "
        f"pass@N={stats['pass_at_n']} | mean CoT={stats['mean_cot_tokens']} | "
        f"empty_cot rows={stats['n_empty_cot']} | wall={stats['wall_s']}s -> {out_path}"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    if args.mode == "dry-run":
        _dry_run(args)
    else:
        _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
