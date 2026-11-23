"""Experiment registry (Section 3.3 of docs/arquivo/ESPEC_ANTIGRAVITY.md).

Cada run grava em `results/runs/<run_id>.jsonl`, para que Colab e lab possam gravar ao mesmo tempo
no Drive (que não tem lock) sem conflito. `results/results.jsonl` (legado do F0) continua sendo lido.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

RESULT_FIELDS: tuple[str, ...] = (
    "run_id",
    "phase",
    "model",
    "checkpoint",
    "n_loops",
    "eval",
    "bench",
    "pass1",
    "tokens_cot_mean",
    "tokens_total_mean",
    "latency_mean_s",
    "acerto_por_1k_tokens",
    "config",
    "git_sha",
    "timestamp",
)

DEFAULT_RESULTS_PATH = Path("results") / "results.jsonl"


# Campos opcionais (só gravados quando informados; registros antigos continuam válidos).
OPTIONAL_RESULT_FIELDS: tuple[str, ...] = ("n_problems", "se_pass1", "seed")


def _acerto_por_1k(pass1: float, tokens_cot_mean: float, tokens_total_mean: float) -> float:
    """pass@1 por 1k tokens TOTAIS gerados (CoT + resposta); cai para CoT só se o total faltar/for 0.

    Espelha `lib.metrics.acerto_por_1k_tokens` (este módulo é carregado isolado nos testes, sem imports relativos).
    """
    denom = tokens_total_mean if tokens_total_mean and tokens_total_mean > 0 else tokens_cot_mean
    if not denom or denom <= 0:
        return 0.0
    return float(pass1) / (float(denom) / 1000.0)


def run_results_path(results_path: str | Path, run_id: str) -> Path:
    """Arquivo de um run: `<pasta de results_path>/runs/<run_id>.jsonl`."""
    safe = re.sub(r"[^\w.+-]", "_", str(run_id))  # fora da f-string: Python < 3.12 não aceita \ nela
    return Path(results_path).parent / "runs" / f"{safe}.jsonl"


def get_git_sha(cwd: str | Path | None = None) -> str:
    """Return short git SHA of the current repository, or 'unknown' if not a git repo."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def append_result(
    *,
    run_id: str,
    phase: str,
    model: str,
    checkpoint: str,
    n_loops: int | None,
    eval_tier: str,
    bench: str,
    pass1: float,
    tokens_cot_mean: float,
    tokens_total_mean: float,
    latency_mean_s: float,
    config: dict[str, Any] | None = None,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    git_sha: str | None = None,
    timestamp: str | None = None,
    n_problems: int | None = None,
    se_pass1: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Append a standardized benchmark result line to `results/runs/<run_id>.jsonl`.

    Automatically computes `acerto_por_1k_tokens = pass1 / (tokens_total_mean / 1000.0)` (tokens TOTAIS,
    CoT + resposta; usa `tokens_cot_mean` só se `tokens_total_mean` faltar/for 0).
    `n_problems`, `se_pass1` e `seed` são opcionais e só entram no registro quando informados.
    """
    acerto_1k = _acerto_por_1k(pass1, tokens_cot_mean, tokens_total_mean)

    record: dict[str, Any] = {
        "run_id": str(run_id),
        "phase": str(phase),
        "model": str(model),
        "checkpoint": str(checkpoint),
        "n_loops": int(n_loops) if n_loops is not None else None,
        "eval": str(eval_tier),
        "bench": str(bench),
        "pass1": round(float(pass1), 6),
        "tokens_cot_mean": round(float(tokens_cot_mean), 3),
        "tokens_total_mean": round(float(tokens_total_mean), 3),
        "latency_mean_s": round(float(latency_mean_s), 4),
        "acerto_por_1k_tokens": round(float(acerto_1k), 6),
        "config": dict(config or {}),
        "git_sha": git_sha or get_git_sha(),
        "timestamp": timestamp or dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if n_problems is not None:
        record["n_problems"] = int(n_problems)
    if se_pass1 is not None:
        record["se_pass1"] = round(float(se_pass1), 6)
    if seed is not None:
        record["seed"] = int(seed)

    path = run_results_path(results_path, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    # linha anterior truncada (crash) sem newline colaria o novo registro nela
    needs_nl = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as f:
        if needs_nl:
            f.write("\n")
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

    return record


def load_results(
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    *,
    phase: str | None = None,
    eval_tier: str | None = None,
    bench: str | None = None,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Load and filter records from the legacy `results.jsonl` plus every `runs/*.jsonl`, oldest first."""
    legacy = Path(results_path)
    paths = [legacy, *sorted((legacy.parent / "runs").glob("*.jsonl"))]

    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[registry] aviso: linha invalida ignorada em {path}")
                    continue
                if phase is not None and row.get("phase") != phase:
                    continue
                if eval_tier is not None and row.get("eval") != eval_tier:
                    continue
                if bench is not None and row.get("bench") != bench:
                    continue
                if run_id is not None and row.get("run_id") != run_id:
                    continue
                records.append(row)
    # ordem cronológica entre arquivos; sort estável preserva a ordem dentro do mesmo timestamp
    records.sort(key=lambda r: str(r.get("timestamp") or ""))
    return records


def has_completed_run(
    *,
    run_id: str,
    bench: str,
    eval_tier: str | None = None,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
) -> dict[str, Any] | None:
    """Return the existing record if `(run_id, bench, eval_tier)` is already logged."""
    matches = load_results(
        results_path=results_path,
        run_id=run_id,
        bench=bench,
        eval_tier=eval_tier,
    )
    return matches[-1] if matches else None
