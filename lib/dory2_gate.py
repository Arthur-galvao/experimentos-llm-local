"""Gate final de promoção do Dory2.0 sobre relatórios de `dory2_report` e/ou JSONL pareados."""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from lib.custom_bench import CUSTOM_MAX_NEW_TOKENS, FAMILIES, INSTANCES_PER_FAMILY
from lib.lcb_protocol import LCB_OFFICIAL_PROTOCOL_PREFIX, is_official_lcb_protocol_id
from lib.dory2_report import (
    ReportValidationError,
    build_report,
    build_report_from_files,
    evidence_markers_from_row,
    extract_max_completion_tokens,
    parse_record,
    sha256_json_value,
    sha256_strings,
)

BENCHMARK_ALIASES: dict[str, str] = {
    "custom_v4": "custom_v4", "custom_v4_quick": "custom_v4", "custom_quick": "custom_v4",
    "custom_v4_full": "custom_v4_full", "custom_full": "custom_v4_full",
    "humaneval+": "humaneval+", "he+": "humaneval+",
    "mbpp+": "mbpp+",
    "scicode": "scicode",
    "lcb_quick": "lcb_v6_quick", "lcb_v6_quick": "lcb_v6_quick",
    "lcb_full": "lcb_v6_full", "lcb_v6_full": "lcb_v6_full",
}

CUSTOM_V4_QUICK_N: int = INSTANCES_PER_FAMILY["quick"] * len(FAMILIES)
CUSTOM_V4_FULL_N: int = INSTANCES_PER_FAMILY["full"] * len(FAMILIES)

# Official LiveCodeBench release_v6 counts: quick is the fixed 200-most-recent subset;
# full is the cumulative 1,055-problem release documented by the upstream LCB README.
LCB_V6_QUICK_N = 200
LCB_V6_FULL_N = 1055

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "custom_v4_full": {"expected_n": CUSTOM_V4_FULL_N, "expected_cap": CUSTOM_MAX_NEW_TOKENS, "role": "gate"},
    "custom_v4": {"expected_n": CUSTOM_V4_QUICK_N, "expected_cap": None, "role": "pilot", "pilot_only": True},
    "humaneval+": {"expected_n": 164, "expected_cap": 16000, "role": "gate"},
    "mbpp+": {"expected_n": 378, "expected_cap": 16000, "role": "gate"},
    "scicode": {"expected_n": 288, "expected_cap": None, "role": "gap", "max_drop": 0.02},
    "lcb_v6_quick": {"expected_n": LCB_V6_QUICK_N, "expected_cap": 16000, "role": "pilot", "pilot_only": True},
    "lcb_v6_full": {"expected_n": LCB_V6_FULL_N, "expected_cap": 16000, "role": "gate"},
}

DEFAULT_GATE_BENCHMARKS = ("custom_v4_full", "humaneval+", "mbpp+")
EVALPLUS_OFFICIAL_PROTOCOL_PREFIX = "evalplus_base_plus"
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>|</?think>")
_HARNESS_DETECTORS = {"special_token_leak", "empty_code_extraction", "truncation"}


class GateValidationError(ValueError):
    """Entrada inválida ou incompatível para avaliação do gate."""


@dataclass(frozen=True)
class GatePolicy:
    required_benchmarks: tuple[str, ...] = DEFAULT_GATE_BENCHMARKS
    min_token_savings: float = 0.50
    acc_tol: float = 0.0
    max_ci_drop: float = 0.05
    max_trunc_rate: float = 0.05
    max_trunc_delta: float = 0.02
    max_empty_rate: float = 0.05
    strict_ci: bool = False
    pilot: bool = False
    require_scicode: bool = False


def normalize_bench(name: str) -> str:
    return BENCHMARK_ALIASES.get(name.strip().lower(), name.strip().lower())


def custom_v4_canonical_task_ids(bench: str) -> set[str] | None:
    """Return canonical custom_v4 task IDs from `lib.custom_bench` (never hard-coded)."""
    bench = normalize_bench(bench)
    subset = {"custom_v4": "quick", "custom_v4_full": "full"}.get(bench)
    if subset is None:
        return None
    return {
        f"{family.tier}/{family.name}/{idx}"
        for idx in range(INSTANCES_PER_FAMILY[subset])
        for family in FAMILIES
    }


def custom_v4_canonical_task_digest(bench: str) -> str | None:
    ids = custom_v4_canonical_task_ids(bench)
    return sha256_strings(ids) if ids is not None else None


def _protocol_values(protocol: Any) -> list[str]:
    values: list[str] = []
    for part in str(protocol or "").split("|"):
        part = part.strip()
        if not part:
            continue
        values.append((part.split("=", 1)[1] if "=" in part else part).strip().lower())
    return values


def _is_official_evalplus_protocol(protocol: Any) -> bool:
    values = _protocol_values(protocol)
    if not values or any(
        v == "unknown" or "fallback" in v or "base_only" in v or "base-only" in v or "hf_dataset" in v
        for v in values
    ):
        return False
    return any(
        v == EVALPLUS_OFFICIAL_PROTOCOL_PREFIX or v.startswith(EVALPLUS_OFFICIAL_PROTOCOL_PREFIX + "_v")
        for v in values
    )


def _is_official_lcb_protocol(protocol: Any) -> bool:
    values = _protocol_values(protocol)
    if not values or any(v == "unknown" or "fallback" in v or "public_tests" in v for v in values):
        return False
    lcb_values = [v for v in values if v.startswith(LCB_OFFICIAL_PROTOCOL_PREFIX)]
    return bool(lcb_values) and all(is_official_lcb_protocol_id(v) for v in lcb_values)


def _4gram_dup_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


def _classify_failure_row(row: dict[str, Any]) -> str:
    content = str(row.get("content") or row.get("code") or "")
    reasoning = str(row.get("reasoning") or "")
    err = str(row.get("error_type") or "")
    rt = row.get("reasoning_tokens")

    if _SPECIAL_TOKEN_RE.search(content):
        return "special_token_leak"
    if (row.get("empty") or err == "EmptyCode" or not content.strip()) and (
        reasoning.strip() or int(row.get("completion_tokens") or 0) > 0
    ):
        return "empty_code_extraction"
    if bool(row.get("truncated")):
        return "truncation"
    if rt is not None and int(rt) == 0:
        return "premature_nothink"
    if rt is not None and 0 < int(rt) < 16:
        return "ultra_short_cot"
    if _4gram_dup_ratio(reasoning or content) > 0.35:
        return "repetition_4gram_loop"
    if err in ("SyntaxError", "IndentationError"):
        return "syntax_error"
    if content.strip():
        code = content.split("```")[-2].lstrip("python\n") if content.count("```") >= 2 else content
        try:
            ast.parse(code)
        except SyntaxError:
            return "syntax_error"
    return "logic_or_runtime_fail"


def audit_failures_from_rows(rows: Sequence[dict[str, Any]], *, arm: str) -> dict[str, Any]:
    """Auditoria determinística de falhas por categoria (taxonomia AutoFA)."""
    arm_rows = [r for r in rows if str(r.get("arm")) == arm]
    failed = [r for r in arm_rows if not bool(r.get("passed"))]
    counts: Counter[str] = Counter(_classify_failure_row(r) for r in failed)
    harness = sum(v for k, v in counts.items() if k in _HARNESS_DETECTORS)
    return {
        "source": "jsonl_autofa", "arm": arm, "n_total": len(arm_rows), "n_failed": len(failed),
        "harness_bug_count": harness, "model_fault_count": len(failed) - harness,
        "by_category": dict(counts.most_common()),
    }


def _audit_failures_from_summary(summary: dict[str, Any], *, arm: str) -> dict[str, Any]:
    n = int(summary.get("n") or 0)
    failed = n - int(summary.get("passed_count") or 0)
    trunc, empty = int(summary.get("truncated_count") or 0), int(summary.get("empty_count") or 0)
    other = max(0, failed - trunc - empty)
    by_cat = {k: v for k, v in (("truncation", trunc), ("empty_code_extraction", empty), ("unclassified_model_or_runtime", other)) if v > 0}
    return {
        "source": "report_summary_only", "arm": arm, "n_total": n, "n_failed": failed,
        "harness_bug_count": trunc + empty, "model_fault_count": other, "by_category": by_cat,
    }


def _load_raw_jsonl_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise GateValidationError(f"Arquivo JSONL não encontrado: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not (s := line.strip()):
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    raise GateValidationError(f"JSON inválido em {p}:{lineno}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise GateValidationError(f"Registro JSONL inválido em {p}:{lineno}: esperado objeto")
                rows.append(obj)
    return rows


def _canonical_report_digest(report: dict[str, Any]) -> str:
    # `inputs` depende de caminhos locais e `warnings` pode carregar nome de arquivo/linha;
    # ambos são contexto operacional, não métricas nem evidência estatística.
    payload = {k: v for k, v in report.items() if k not in ("inputs", "warnings")}
    return sha256_json_value(payload, ctx="report-integrity")


def _report_build_config(report: dict[str, Any]) -> dict[str, Any]:
    cfg = report.get("config") if isinstance(report.get("config"), dict) else {}
    try:
        return {
            "n_boot": int(cfg.get("n_boot", 2000)),
            "ci_level": float(cfg.get("ci_level", 0.95)),
            "boot_seed": int(cfg.get("boot_seed", 0)),
            "strict_single_protocol": bool(cfg.get("strict_single_protocol", False)),
        }
    except Exception as exc:
        raise GateValidationError(f"Configuração inválida no relatório: {cfg!r}") from exc


def _parse_evidence_records(raw_rows: Sequence[dict[str, Any]]) -> list[Any]:
    records: list[Any] = []
    for idx, row in enumerate(raw_rows, 1):
        try:
            records.append(parse_record(row, source=f"gate evidence row {idx}"))
        except ReportValidationError as exc:
            raise GateValidationError(f"JSONL de evidência inválido na linha lógica {idx}: {exc}") from exc
    return records


def validate_report_binding(report: dict[str, Any], raw_rows: Sequence[dict[str, Any]]) -> None:
    """Fail closed unless `report` is exactly reproducible from the supplied JSONL rows.

    Detecta evidência estranha, linhas faltantes, adulterações com o mesmo tamanho
    e edições diretas das métricas do relatório. Relatórios de schemas antigos
    precisam ser regenerados a partir dos JSONLs imutáveis para promover.
    """
    records = _parse_evidence_records(raw_rows)
    try:
        baseline = str(report["baseline"])
        candidate = str(report["candidate"])
    except Exception as exc:
        raise GateValidationError("Relatório sem baseline/candidate válidos") from exc
    cfg = _report_build_config(report)
    try:
        recomputed = build_report(records, baseline=baseline, candidate=candidate, **cfg)
    except ReportValidationError as exc:
        raise GateValidationError(f"JSONLs de evidência não formam o relatório pareado: {exc}") from exc

    supplied_evidence = report.get("evidence_sha256") or (
        report.get("evidence", {}).get("sha256") if isinstance(report.get("evidence"), dict) else None
    )
    recomputed_evidence = recomputed.get("evidence_sha256")
    if supplied_evidence != recomputed_evidence:
        raise GateValidationError(
            "Evidence SHA-256 do relatório não corresponde aos JSONLs fornecidos "
            f"({supplied_evidence!r} != {recomputed_evidence!r}); registros estranhos, "
            "faltantes ou adulterados não são aceitos."
        )
    if _canonical_report_digest(report) != _canonical_report_digest(recomputed):
        raise GateValidationError(
            "Relatório não é reproduzível a partir dos JSONLs fornecidos; métricas/estrutura "
            "foram trocadas ou adulteradas. Regenere scripts.dory2_report a partir da evidência imutável."
        )
    excluded = report.get("excluded_arms")
    if isinstance(excluded, dict) and excluded:
        raise GateValidationError(
            "Evidência externa/incompleta fora do pareamento baseline-candidate não é aceita no gate: "
            + ", ".join(f"{arm} ({reason})" for arm, reason in sorted(excluded.items()))
        )


def _evidence_gate_state(report: dict[str, Any], raw_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evidence_obj = report.get("evidence") if isinstance(report.get("evidence"), dict) else {}
    sha = report.get("evidence_sha256") or evidence_obj.get("sha256")
    n_records = evidence_obj.get("n_records")
    if not raw_rows:
        return {
            "status": "missing_raw_rows",
            "ok": False,
            "bound_to_report": False,
            "sha256": sha,
            "n_records": n_records,
            "flag_counts": {"synthetic": 0, "pilot_only": 0, "dry_run": 0, "demo": 0},
            "failed_checks": ["missing_raw_evidence"],
        }

    counts = {"synthetic": 0, "pilot_only": 0, "dry_run": 0, "demo": 0}
    for row in raw_rows:
        markers = evidence_markers_from_row(row)
        for name, present in markers.items():
            if present:
                counts[name] += 1
    flagged = [f"{name}_evidence" for name, count in counts.items() if count]
    return {
        "status": "blocked_markers" if flagged else "verified",
        "ok": not flagged,
        "bound_to_report": True,
        "sha256": sha,
        "n_records": n_records if n_records is not None else len(raw_rows),
        "flag_counts": counts,
        "failed_checks": flagged,
    }


def _observed_caps_by_bench(rows: Sequence[dict[str, Any]], *, arm: str) -> dict[str, int]:
    """Return complete per-benchmark generation-cap minimums for one arm.

    `max_tokens` and `max_new_tokens` are normalized recursively by
    `lib.dory2_report`; any row missing the cap marks the whole benchmark incomplete.
    """
    caps: dict[str, int] = {}
    incomplete: set[str] = set()
    for r in rows:
        if str(r.get("arm")) != arm:
            continue
        bench = normalize_bench(str(r.get("benchmark", "")))
        cap = extract_max_completion_tokens(r, ctx=f"gate cap row arm={arm} benchmark={bench}")
        if cap is None:
            incomplete.add(bench)
        elif bench not in incomplete:
            caps[bench] = min(caps[bench], cap) if bench in caps else cap
    for bench in incomplete:
        caps.pop(bench, None)
    return caps


def load_report_and_rows(
    *,
    report_path: str | Path | None = None,
    jsonl_paths: Sequence[str | Path] = (),
    baseline: str | None = None,
    candidate: str | None = None,
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Carrega relatório de `dory2_report` e/ou constrói a partir de JSONL pareados."""
    rows = _load_raw_jsonl_rows(jsonl_paths) if jsonl_paths else []
    if report_path is not None:
        p = Path(report_path)
        if not p.exists():
            raise GateValidationError(f"Relatório JSON não encontrado: {p}")
        try:
            report = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GateValidationError(f"Falha ao ler relatório {p}: {exc}") from exc
        if not isinstance(report, dict) or "by_benchmark" not in report:
            raise GateValidationError(f"Formato inválido de relatório em {p}: esperado JSON de scripts.dory2_report.")
        if baseline is not None and str(report.get("baseline")) != baseline:
            raise GateValidationError(
                f"Baseline divergente: CLI '{baseline}' vs relatório '{report.get('baseline')}'."
            )
        if candidate is not None and str(report.get("candidate")) != candidate:
            raise GateValidationError(
                f"Candidate divergente: CLI '{candidate}' vs relatório '{report.get('candidate')}'."
            )
        return report, rows
    if not jsonl_paths or not baseline or not candidate:
        raise GateValidationError("Informe --report ou JSONLs pareados com --baseline e --candidate.")
    try:
        report = build_report_from_files(jsonl_paths, baseline=baseline, candidate=candidate, n_boot=n_boot, boot_seed=boot_seed)
    except ReportValidationError as exc:
        raise GateValidationError(str(exc)) from exc
    return report, rows


def _evaluate_benchmark(
    bench: str,
    sec: dict[str, Any],
    policy: GatePolicy,
    *,
    baseline_cap: int | None,
    candidate_cap: int | None,
    cap_override: int | None,
    bench_rows: Sequence[dict[str, Any]],
    candidate: str,
) -> dict[str, Any]:
    spec = BENCHMARK_SPECS.get(bench, {"expected_n": None, "expected_cap": None})
    bs, cs, paired = sec["baseline_summary"], sec["candidate_summary"], sec["paired"]
    n_pairs = int(paired["n_pairs"])
    cand_bench_rows = [
        r for r in bench_rows if r.get("arm") == candidate and r.get("task_id") is not None
    ]
    if paired.get("n_unique_tasks") is not None:
        n_unique_tasks = int(paired["n_unique_tasks"])
    elif len(cand_bench_rows) >= n_pairs:
        n_unique_tasks = len({str(r["task_id"]) for r in cand_bench_rows})
    else:
        n_unique_tasks = n_pairs
    expected_n, expected_cap = spec.get("expected_n"), spec.get("expected_cap")
    registered_ok = bench in BENCHMARK_SPECS
    coverage_ok = registered_ok and (expected_n is None or n_unique_tasks >= expected_n)

    seed_cov = sec.get("seed_coverage") if isinstance(sec.get("seed_coverage"), dict) else None
    seed_coverage_ok = False
    task_identity_ok = False
    if seed_cov is not None:
        try:
            counts_by_seed = {
                str(seed): int(count)
                for seed, count in (seed_cov.get("n_unique_tasks_by_seed") or {}).items()
            }
            per_seed_count_ok = expected_n is None or all(count >= expected_n for count in counts_by_seed.values())
            consistent_ok = bool(seed_cov.get("consistent_task_set_across_seeds")) and bool(counts_by_seed)
            canonical_sha = custom_v4_canonical_task_digest(bench)
            if canonical_sha is None:
                task_identity_ok = True
            else:
                digests_by_seed = seed_cov.get("task_ids_sha256_by_seed") or {}
                task_identity_ok = bool(digests_by_seed) and all(
                    str(sha) == canonical_sha for sha in digests_by_seed.values()
                )
            seed_coverage_ok = consistent_ok and per_seed_count_ok and task_identity_ok
        except (TypeError, ValueError):
            seed_coverage_ok = False
            task_identity_ok = False

    arms_observed_cap = (
        min(baseline_cap, candidate_cap)
        if baseline_cap is not None and candidate_cap is not None
        else None
    )
    effective_cap = arms_observed_cap if cap_override is None or arms_observed_cap is None else min(arms_observed_cap, cap_override)
    cap_ok = expected_cap is None or (effective_cap is not None and effective_cap >= expected_cap)
    cap_limited = not cap_ok and effective_cap is not None
    is_pilot = (
        policy.pilot or bool(spec.get("pilot_only")) or (not coverage_ok)
        or (not seed_coverage_ok) or cap_limited
    )

    base_pass, cand_pass = bs.get("pass_at_1"), cs.get("pass_at_1")
    delta_stat = paired.get("pass_at_1_delta", {})
    delta_est, delta_ci = delta_stat.get("estimate"), delta_stat.get("ci")
    mcnemar_p = paired.get("mcnemar", {}).get("p_value_exact")

    acc_ok = base_pass is not None and cand_pass is not None and cand_pass >= base_pass - policy.acc_tol
    sig_reg = delta_est is not None and delta_est < 0 and mcnemar_p is not None and mcnemar_p < 0.05
    ci_floor = -policy.acc_tol if policy.strict_ci else -policy.max_ci_drop
    uncertainty_ok = (not sig_reg) and (delta_ci is not None and float(delta_ci[0]) >= ci_floor) and coverage_ok and seed_coverage_ok

    base_tok, cand_tok = int(bs.get("completion_tokens_total") or 0), int(cs.get("completion_tokens_total") or 0)
    savings = (1.0 - cand_tok / base_tok) if base_tok > 0 else None
    ratio_ci = paired.get("completion_tokens_ratio", {}).get("ci")
    savings_ci = [round(1.0 - float(ratio_ci[1]), 4), round(1.0 - float(ratio_ci[0]), 4)] if ratio_ci else None
    savings_ok = savings is not None and savings >= policy.min_token_savings and (
        not policy.strict_ci or savings_ci is None or savings_ci[0] >= policy.min_token_savings
    )

    base_trunc, cand_trunc = float(bs.get("truncated_rate") or 0.0), float(cs.get("truncated_rate") or 0.0)
    cand_empty = float(cs.get("empty_rate") or 0.0)
    trunc_ok = cand_trunc <= policy.max_trunc_rate and cand_trunc <= base_trunc + policy.max_trunc_delta
    empty_ok = cand_empty <= policy.max_empty_rate
    protocol = sec.get("protocol", "unknown")
    if bench in ("humaneval+", "mbpp+"):
        protocol_ok = _is_official_evalplus_protocol(protocol)
    elif bench in ("lcb_v6_quick", "lcb_v6_full"):
        protocol_ok = _is_official_lcb_protocol(protocol)
    else:
        protocol_ok = bench not in ("humaneval+", "mbpp+")
    if not registered_ok or (bench == "lcb_v6_full" and not protocol_ok):
        is_pilot = True

    checks = {
        "registered_benchmark": registered_ok,
        "coverage": coverage_ok, "seed_coverage": seed_coverage_ok,
        "canonical_task_identity": task_identity_ok,
        "cap": cap_ok, "protocol": protocol_ok,
        "accuracy_ge_baseline": acc_ok,
        "uncertainty": uncertainty_ok, "token_savings_ge_target": savings_ok,
        "truncation": trunc_ok, "empty": empty_ok,
    }
    autofa = audit_failures_from_rows(bench_rows, arm=candidate) if bench_rows else _audit_failures_from_summary(cs, arm=candidate)
    return {
        "benchmark": bench, "present": True, "protocol": protocol,
        "is_pilot": is_pilot, "n_pairs": n_pairs, "n_unique_tasks": n_unique_tasks, "expected_n": expected_n,
        "observed_cap": candidate_cap, "baseline_observed_cap": baseline_cap,
        "candidate_observed_cap": candidate_cap,
        "cap_override": cap_override, "effective_cap": effective_cap,
        "expected_cap": expected_cap,
        "baseline_pass_at_1": base_pass, "candidate_pass_at_1": cand_pass,
        "pass_at_1_delta": delta_est, "pass_at_1_delta_ci": delta_ci, "mcnemar_p": mcnemar_p,
        "token_savings": round(savings, 4) if savings is not None else None, "token_savings_ci": savings_ci,
        "baseline_truncated_rate": base_trunc, "candidate_truncated_rate": cand_trunc,
        "candidate_empty_rate": cand_empty, "checks": checks,
        "seed_coverage": seed_cov,
        "failed_checks": [k for k, ok in checks.items() if not ok],
        "passed": all(checks.values()) and not is_pilot, "autofa": autofa,
    }


def evaluate_gate(
    report: dict[str, Any],
    *,
    policy: GatePolicy = GatePolicy(),
    raw_rows: Sequence[dict[str, Any]] = (),
    cap_overrides: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Avalia o gate final de promoção a partir de um relatório `dory2_report`."""
    baseline, candidate = str(report["baseline"]), str(report["candidate"])
    raw_rows = list(raw_rows)
    if raw_rows:
        validate_report_binding(report, raw_rows)
    evidence_state = _evidence_gate_state(report, raw_rows)
    by_bench = {normalize_bench(k): v for k, v in report.get("by_benchmark", {}).items()}
    try:
        caps_by_arm = {
            baseline: _observed_caps_by_bench(raw_rows, arm=baseline),
            candidate: _observed_caps_by_bench(raw_rows, arm=candidate),
        }
    except ReportValidationError as exc:
        raise GateValidationError(str(exc)) from exc
    overrides = {normalize_bench(k): int(v) for k, v in (cap_overrides or {}).items()}

    rows_by_bench: dict[str, list[dict[str, Any]]] = {}
    for r in raw_rows:
        rows_by_bench.setdefault(normalize_bench(str(r.get("benchmark", ""))), []).append(r)

    required = tuple(normalize_bench(b) for b in policy.required_benchmarks)
    bench_results: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for bench in required:
        if bench not in by_bench:
            missing.append(bench)
            spec = BENCHMARK_SPECS.get(bench, {})
            bench_results[bench] = {
                "benchmark": bench, "present": False, "expected_n": spec.get("expected_n"),
                "expected_cap": spec.get("expected_cap"), "passed": False, "failed_checks": ["missing_benchmark"],
            }
        else:
            bench_results[bench] = _evaluate_benchmark(
                bench, by_bench[bench], policy,
                baseline_cap=caps_by_arm[baseline].get(bench),
                candidate_cap=caps_by_arm[candidate].get(bench),
                cap_override=overrides.get(bench),
                bench_rows=rows_by_bench.get(bench, ()), candidate=candidate,
            )

    sc_spec = BENCHMARK_SPECS["scicode"]
    if "scicode" in by_bench:
        sc = by_bench["scicode"]
        sc_delta = sc["paired"].get("pass_at_1_delta", {}).get("estimate")
        sc_n = int(sc["paired"].get("n_unique_tasks", sc["paired"]["n_pairs"]))
        sc_ok = sc_n >= sc_spec["expected_n"] and sc_delta is not None and sc_delta >= -sc_spec["max_drop"]
        scicode_gap = {
            "status": "OK" if sc_ok else "REGRESSION_OR_INCOMPLETE", "present": True, "n_pairs": sc_n,
            "expected_subproblems": sc_spec["expected_n"], "pass_at_1_delta": sc_delta,
            "max_allowed_drop": sc_spec["max_drop"], "blocks_promotion": policy.require_scicode and not sc_ok,
        }
    else:
        scicode_gap = {
            "status": "MISSING_GAP", "present": False, "n_pairs": 0,
            "expected_subproblems": sc_spec["expected_n"], "max_allowed_drop": sc_spec["max_drop"],
            "catalog_note": "Lacuna catalogada: SciCode (65 problemas / 288 subproblemas, queda max -2 pp) sem runner Dory2.",
            "blocks_promotion": policy.require_scicode,
        }

    any_pilot = policy.pilot or any(bool(r.get("is_pilot")) for r in bench_results.values() if r.get("present"))
    all_ok = (not missing) and all(bool(r.get("passed")) for r in bench_results.values())
    evidence_ok = bool(evidence_state["ok"])
    if not evidence_ok:
        verdict = "REJECT"
    else:
        verdict = "PILOT_ONLY" if any_pilot else ("PROMOTE" if (all_ok and not scicode_gap["blocks_promotion"]) else "REJECT")
    overall_autofa = (
        audit_failures_from_rows(raw_rows, arm=candidate)
        if raw_rows
        else _audit_failures_from_summary(report["overall"]["candidate_summary"], arm=candidate)
    )
    pol_dict = asdict(policy)
    pol_dict["required_benchmarks"] = list(required)
    return {
        "verdict": verdict, "promoted": verdict == "PROMOTE", "baseline": baseline, "candidate": candidate,
        "policy": pol_dict, "missing_required_benchmarks": missing, "benchmarks": bench_results,
        "evidence": evidence_state,
        "overall_autofa": overall_autofa, "scicode_gap": scicode_gap,
    }
