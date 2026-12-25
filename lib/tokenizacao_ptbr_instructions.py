"""Scoring offline verificável do piloto pareado de instruções PT-BR/EN.

Este módulo não executa modelos; apenas valida arquivos de tarefas/respostas e
aplica checks determinísticos.  Respostas sintéticas são separadas de respostas
reais para evitar que smoke tests sejam lidos como evidência semântica.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

INSTRUCTION_SCHEMA_VERSION = "tokenizacao_ptbr_instructions.v1"


def _reject_non_finite_json_constant(value: str) -> Any:
    raise ValueError(f"Constante JSON não finita não permitida: {value}")


def _match_value(text: str, value: str, case_sensitive: bool) -> bool:
    if case_sensitive:
        return value in text
    return value.casefold() in text.casefold()


def score_instruction_check(response: str, check: Mapping[str, Any]) -> dict[str, Any]:
    """Aplica uma verificação determinística e auditável a uma resposta."""
    check_type = str(check.get("type") or "")
    case_sensitive = bool(check.get("case_sensitive", True))
    passed = False
    detail: dict[str, Any] = {"type": check_type}

    if check_type == "contains_all":
        values = [str(v) for v in check.get("values", [])]
        missing = [v for v in values if not _match_value(response, v, case_sensitive)]
        passed = not missing and bool(values)
        detail.update({"missing": missing, "values": values})
    elif check_type == "contains_any":
        values = [str(v) for v in check.get("values", [])]
        matches = [v for v in values if _match_value(response, v, case_sensitive)]
        passed = bool(matches)
        detail.update({"matches": matches, "values": values})
    elif check_type == "not_contains":
        values = [str(v) for v in check.get("values", [])]
        present = [v for v in values if _match_value(response, v, case_sensitive)]
        passed = not present
        detail.update({"present": present, "values": values})
    elif check_type == "regex":
        pattern = str(check.get("pattern") or "")
        flags = 0 if case_sensitive else re.IGNORECASE
        found = re.findall(pattern, response, flags=flags)
        min_count = int(check.get("min_count", 1))
        max_count = check.get("max_count")
        passed = len(found) >= min_count and (max_count is None or len(found) <= int(max_count))
        detail.update({"pattern": pattern, "count": len(found), "min_count": min_count, "max_count": max_count})
    elif check_type == "line_count":
        lines = response.splitlines()
        exact = check.get("exact")
        minimum = check.get("min")
        maximum = check.get("max")
        passed = True
        if exact is not None:
            passed = len(lines) == int(exact)
        if minimum is not None:
            passed = passed and len(lines) >= int(minimum)
        if maximum is not None:
            passed = passed and len(lines) <= int(maximum)
        detail.update({"count": len(lines), "exact": exact, "min": minimum, "max": maximum})
    elif check_type == "starts_with":
        value = str(check.get("value") or "")
        lhs = response if case_sensitive else response.casefold()
        rhs = value if case_sensitive else value.casefold()
        passed = lhs.startswith(rhs)
        detail.update({"value": value})
    elif check_type == "ends_with":
        value = str(check.get("value") or "")
        lhs = response if case_sensitive else response.casefold()
        rhs = value if case_sensitive else value.casefold()
        passed = lhs.endswith(rhs)
        detail.update({"value": value})
    elif check_type == "char_count":
        minimum = check.get("min")
        maximum = check.get("max")
        passed = True
        if minimum is not None:
            passed = len(response) >= int(minimum)
        if maximum is not None:
            passed = passed and len(response) <= int(maximum)
        detail.update({"count": len(response), "min": minimum, "max": maximum})
    elif check_type == "json_keys":
        try:
            parsed = json.loads(response, parse_constant=_reject_non_finite_json_constant)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        required = sorted(str(v) for v in check.get("required", []))
        exact = bool(check.get("exact", False))
        keys = sorted(parsed) if isinstance(parsed, dict) else []
        passed = isinstance(parsed, dict) and all(k in keys for k in required)
        if exact:
            passed = passed and keys == required
        detail.update({"keys": keys, "required": required, "exact": exact})
    else:
        detail["error"] = "tipo de verificação não suportado"

    return {
        "name": str(check.get("name") or check_type),
        "type": check_type,
        "passed": bool(passed),
        "detail": detail,
    }


def validate_instruction_tasks(tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    required = {"task_id", "language", "pair_id", "instruction", "checks"}
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(tasks):
        missing = required.difference(raw)
        if missing:
            raise ValueError(f"Tarefa {idx} sem campos obrigatórios: {sorted(missing)}")
        task_id = str(raw["task_id"])
        if task_id in seen:
            raise ValueError(f"task_id duplicado: {task_id}")
        seen.add(task_id)
        language = str(raw["language"])
        if language not in {"pt-BR", "en"}:
            raise ValueError(f"language deve ser 'pt-BR' ou 'en': {task_id}")
        checks = raw["checks"]
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"Tarefa sem checks: {task_id}")
        validated.append(dict(raw))
    pair_languages: dict[str, list[str]] = {}
    for row in validated:
        pair_languages.setdefault(str(row["pair_id"]), []).append(str(row["language"]))
    invalid_pairs = {
        pair_id: languages
        for pair_id, languages in pair_languages.items()
        if len(languages) != 2 or set(languages) != {"pt-BR", "en"}
    }
    if invalid_pairs:
        raise ValueError(f"Cada pair_id deve ter exatamente uma tarefa pt-BR e uma en: {invalid_pairs}")
    return validated


def score_instruction_response_task(task: Mapping[str, Any], response: str) -> dict[str, Any]:
    checks = [score_instruction_check(response, check) for check in task["checks"]]
    return {
        "passed": all(row["passed"] for row in checks),
        "checks": checks,
        "passed_checks": sum(1 for row in checks if row["passed"]),
        "total_checks": len(checks),
    }


def evaluate_instruction_response_file(
    tasks: Sequence[Mapping[str, Any]],
    responses: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Pontua piloto pareado control/variant a partir de respostas já gravadas em arquivo.

    Nenhum modelo é executado.  A acurácia é binária por tarefa: todos os checks passam.
    """
    validated_tasks = validate_instruction_tasks(tasks)
    valid_task_ids = {str(task["task_id"]) for task in validated_tasks}
    response_map: dict[tuple[str, str], tuple[str, bool | None]] = {}
    synthetic_rows = 0
    real_rows = 0
    unlabeled_rows = 0
    for idx, row in enumerate(responses):
        for key in ("task_id", "arm", "response"):
            if key not in row:
                raise ValueError(f"Resposta {idx} sem campo obrigatório {key!r}.")
        if not isinstance(row["task_id"], str) or not isinstance(row["arm"], str):
            raise ValueError(f"task_id/arm devem ser strings na resposta {idx}.")
        if row["task_id"] not in valid_task_ids:
            raise ValueError(f"Resposta {idx} referencia tarefa alheia: {row['task_id']}")
        if not isinstance(row["response"], str):
            raise ValueError(f"response deve ser string na resposta {idx}.")
        synthetic = row.get("synthetic")
        if synthetic is not None and not isinstance(synthetic, bool):
            raise ValueError(f"synthetic deve ser booleano quando informado na resposta {idx}.")
        arm = row["arm"]
        if arm not in {"control", "variant"}:
            raise ValueError(f"arm deve ser control/variant na resposta {idx}.")
        key = (row["task_id"], arm)
        if key in response_map:
            raise ValueError(f"Resposta duplicada para {key}.")
        response_map[key] = (row["response"], synthetic)
        synthetic_rows += int(synthetic is True)
        real_rows += int(synthetic is False)
        unlabeled_rows += int(synthetic is None)

    per_task: list[dict[str, Any]] = []
    regressions: list[str] = []
    improvements: list[str] = []
    arms = ("control", "variant")
    response_classes = ("synthetic", "real", "unlabeled")
    language_stats: dict[str, dict[str, dict[str, int]]] = {
        lang: {arm: {"passed": 0, "total": 0} for arm in arms} for lang in ("pt-BR", "en")
    }
    class_language_stats: dict[str, dict[str, dict[str, dict[str, int]]]] = {
        lang: {
            cls: {arm: {"passed": 0, "total": 0} for arm in arms}
            for cls in response_classes
        }
        for lang in ("pt-BR", "en")
    }
    regressions_by_class: dict[str, list[str]] = {cls: [] for cls in response_classes}
    improvements_by_class: dict[str, list[str]] = {cls: [] for cls in response_classes}

    for task in validated_tasks:
        task_id = str(task["task_id"])
        missing = [arm for arm in ("control", "variant") if (task_id, arm) not in response_map]
        if missing:
            raise ValueError(f"Tarefa {task_id} sem resposta pareada em {missing}.")
        row: dict[str, Any] = {
            "task_id": task_id,
            "language": task["language"],
            "pair_id": task["pair_id"],
            "instruction": task["instruction"],
        }
        arm_payloads: dict[str, tuple[str, bool | None]] = {}
        for arm in arms:
            response_text, synthetic = response_map[(task_id, arm)]
            arm_payloads[arm] = (response_text, synthetic)
        synthetic_flags = [payload[1] for payload in arm_payloads.values()]
        if any(flag is True for flag in synthetic_flags):
            pair_class = "synthetic"
        elif all(flag is False for flag in synthetic_flags):
            pair_class = "real"
        else:
            pair_class = "unlabeled"
        row["response_class"] = pair_class
        for arm in arms:
            response_text, synthetic = arm_payloads[arm]
            scored = score_instruction_response_task(task, response_text)
            row[arm] = {
                "response_sha256": hashlib.sha256(response_text.encode("utf-8")).hexdigest(),
                "response_characters": len(response_text),
                "synthetic": synthetic,
                **scored,
            }
            language = str(task["language"])
            language_stats[language][arm]["passed"] += int(scored["passed"])
            language_stats[language][arm]["total"] += 1
            class_language_stats[language][pair_class][arm]["passed"] += int(scored["passed"])
            class_language_stats[language][pair_class][arm]["total"] += 1
        if row["control"]["passed"] and not row["variant"]["passed"]:
            regressions.append(task_id)
            regressions_by_class[pair_class].append(task_id)
        if not row["control"]["passed"] and row["variant"]["passed"]:
            improvements.append(task_id)
            improvements_by_class[pair_class].append(task_id)
        row["regression_vs_control"] = bool(row["control"]["passed"] and not row["variant"]["passed"])
        row["improvement_vs_control"] = bool(not row["control"]["passed"] and row["variant"]["passed"])
        per_task.append(row)

    language_report: dict[str, Any] = {}
    for language, arms in language_stats.items():
        language_report[language] = {}
        for arm, stats in arms.items():
            total = stats["total"]
            language_report[language][arm] = {
                "passed": stats["passed"],
                "total": total,
                "accuracy": round(stats["passed"] / total, 6) if total else None,
            }

    class_language_report: dict[str, Any] = {}
    for language, classes in class_language_stats.items():
        class_language_report[language] = {}
        for cls, class_arms in classes.items():
            class_language_report[language][cls] = {
                arm: {
                    "passed": stats["passed"],
                    "total": stats["total"],
                    "accuracy": round(stats["passed"] / stats["total"], 6) if stats["total"] else None,
                }
                for arm, stats in class_arms.items()
            }

    return {
        "schema_version": INSTRUCTION_SCHEMA_VERSION,
        "pilot": True,
        "model_execution": False,
        "synthetic_response_rows": synthetic_rows,
        "real_response_rows": real_rows,
        "unlabeled_response_rows": unlabeled_rows,
        "semantic_evidence_warning": (
            "amostra pequena; se as respostas forem sintéticas, o resultado valida apenas o scorer, não um modelo"
        ),
        "tasks_total": len(validated_tasks),
        "languages": language_report,
        "languages_by_response_class": class_language_report,
        "regressions_vs_control": regressions,
        "improvements_vs_control": improvements,
        "regressions_vs_control_by_response_class": regressions_by_class,
        "improvements_vs_control_by_response_class": improvements_by_class,
        "per_task": per_task,
    }
