"""Inventário de GPUs da lan house, diagnóstico local e planejamento determinístico de shards para Dory 2.0.

Escopo estritamente local: sem SSH, sem execução remota, sem download de pesos e sem chamadas de rede.
Referência oficial do modelo: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
(commit d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be, arquitetura Dory2ForCausalLM / model_type=dory2).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

SCHEMA_VERSION = "dory2_fleet.v1"
MODEL_REFERENCE = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
MODEL_CONFIG_SHA = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"

REQUIRED_CSV_COLUMNS = (
    "host",
    "gpu_name",
    "vram_total_gb",
    "vram_free_gb",
    "ram_gb",
    "status",
)

INVENTORY_CSV_COLUMNS = (
    "host",
    "gpu_index",
    "gpu_name",
    "vram_total_gb",
    "vram_free_gb",
    "ram_gb",
    "status",
    "empirical_weight",
    "compute_capability",
    "driver_version",
    "notes",
)

VALID_STATUSES = frozenset({"online", "offline", "busy", "maintenance"})
WeightMode = Literal["auto", "empirical", "capacity", "equal"]

# Limiares padrão para GPUs da lan house (ex.: RTX 4060 8 GB, RTX 5060 Ti 8/16 GB, 32 GB RAM).
# Dory2.0-4B em BF16 ocupa ~8 GB só em pesos; em 8 GB VRAM exige formato compacto (ex.: NVFP4 ~3.5 GB
# em Blackwell ou GGUF quantizado). Não há garantia de execução até medição local em GPU real.
DEFAULT_MIN_VRAM_FREE_GB = 5.5
DEFAULT_MIN_RAM_GB = 16.0
BF16_SAFE_VRAM_FREE_GB = 10.0
LOW_FREE_VRAM_RATIO = 0.70

# Priors determinísticos de capacidade relativa por família de GPU (usados apenas quando não há peso empírico).
_GPU_CLASS_PRIORS: tuple[tuple[str, float], ...] = (
    (r"5090", 3.6),
    (r"5080", 2.8),
    (r"5070\s*ti", 2.3),
    (r"5070", 2.0),
    (r"5060\s*ti", 1.45),
    (r"5060", 1.25),
    (r"4090", 3.1),
    (r"4080", 2.4),
    (r"4070\s*ti", 1.9),
    (r"4070", 1.65),
    (r"4060\s*ti", 1.2),
    (r"4060", 1.0),
    (r"3090", 2.0),
    (r"3080", 1.6),
    (r"3070", 1.2),
    (r"3060\s*ti", 1.05),
    (r"3060", 0.85),
    (r"2060", 0.65),
    (r"h100|b200|b300", 5.0),
    (r"a100", 3.5),
    (r"l40", 2.5),
    (r"l4\b", 1.2),
    (r"t4\b", 0.6),
)


@dataclass(frozen=True)
class FleetNode:
    host: str
    gpu_index: int
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    ram_gb: float
    status: str
    empirical_weight: float | None = None
    compute_capability: str = ""
    driver_version: str = ""
    notes: str = ""
    row_number: int = 0

    @property
    def worker_key(self) -> tuple[str, int]:
        return (self.host, self.gpu_index)


@dataclass(frozen=True)
class ExcludedNode:
    host: str
    gpu_index: int
    gpu_name: str
    status: str
    vram_free_gb: float
    ram_gb: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "gpu_index": self.gpu_index,
            "gpu_name": self.gpu_name,
            "status": self.status,
            "vram_free_gb": self.vram_free_gb,
            "ram_gb": self.ram_gb,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ValidationReport:
    eligible: tuple[FleetNode, ...]
    excluded: tuple[ExcludedNode, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0 and len(self.eligible) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "eligible_count": len(self.eligible),
            "excluded_count": len(self.excluded),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "eligible": [asdict(n) for n in self.eligible],
            "excluded": [e.to_dict() for e in self.excluded],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _parse_float(raw: str | None, field_name: str, row_num: int, *, required: bool = True) -> float | None:
    text = (raw or "").strip()
    if not text:
        if required:
            raise ValueError(f"Linha {row_num}: campo obrigatório '{field_name}' vazio.")
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Linha {row_num}: campo '{field_name}' inválido ({text!r}).") from exc
    if not math.isfinite(value):
        raise ValueError(f"Linha {row_num}: campo '{field_name}' não finito ({text!r}).")
    return value


def _parse_int(raw: str | None, field_name: str, row_num: int, *, default: int = 0) -> int:
    text = (raw or "").strip()
    if not text:
        return default
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Linha {row_num}: campo '{field_name}' deve ser inteiro ({text!r}).") from exc


def parse_inventory_csv(text: str) -> tuple[list[FleetNode], list[str]]:
    """Faz parsing do inventário CSV e retorna (nodes, parse_errors)."""
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return [], ["Inventário CSV vazio."]

    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        return [], ["Cabeçalho CSV ausente."]

    normalized_headers = [h.strip() for h in reader.fieldnames if h is not None]
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in normalized_headers]
    if missing:
        return [], [f"Colunas obrigatórias ausentes no CSV: {', '.join(missing)}."]

    nodes: list[FleetNode] = []
    errors: list[str] = []

    for idx, raw_row in enumerate(reader, start=2):
        row = {(k.strip() if k else ""): (v.strip() if isinstance(v, str) else "") for k, v in raw_row.items()}
        host = row.get("host", "")
        if not host:
            errors.append(f"Linha {idx}: campo obrigatório 'host' vazio.")
            continue
        gpu_name = row.get("gpu_name", "")
        if not gpu_name:
            errors.append(f"Linha {idx} ({host}): campo obrigatório 'gpu_name' vazio.")
            continue
        status = row.get("status", "").lower()
        if not status:
            errors.append(f"Linha {idx} ({host}): campo obrigatório 'status' vazio.")
            continue

        try:
            gpu_index = _parse_int(row.get("gpu_index"), "gpu_index", idx, default=0)
            vram_total_gb = _parse_float(row.get("vram_total_gb"), "vram_total_gb", idx, required=True)
            vram_free_gb = _parse_float(row.get("vram_free_gb"), "vram_free_gb", idx, required=True)
            ram_gb = _parse_float(row.get("ram_gb"), "ram_gb", idx, required=True)
            empirical_weight = _parse_float(row.get("empirical_weight"), "empirical_weight", idx, required=False)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        assert vram_total_gb is not None and vram_free_gb is not None and ram_gb is not None
        nodes.append(
            FleetNode(
                host=host,
                gpu_index=gpu_index,
                gpu_name=gpu_name,
                vram_total_gb=vram_total_gb,
                vram_free_gb=vram_free_gb,
                ram_gb=ram_gb,
                status=status,
                empirical_weight=empirical_weight,
                compute_capability=row.get("compute_capability", ""),
                driver_version=row.get("driver_version", ""),
                notes=row.get("notes", ""),
                row_number=idx,
            )
        )

    return nodes, errors


def load_inventory_csv(path: str | Path) -> tuple[list[FleetNode], list[str], str]:
    """Lê inventário CSV do disco e retorna (nodes, parse_errors, sha256_hex)."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    nodes, errors = parse_inventory_csv(raw_bytes.decode("utf-8"))
    return nodes, errors, digest


def validate_inventory(
    nodes: Sequence[FleetNode],
    *,
    parse_errors: Sequence[str] = (),
    min_vram_free_gb: float = DEFAULT_MIN_VRAM_FREE_GB,
    min_ram_gb: float = DEFAULT_MIN_RAM_GB,
) -> ValidationReport:
    """Valida inventário: consistência, duplicatas, hosts offline, VRAM livre e RAM."""
    errors: list[str] = list(parse_errors)
    warnings: list[str] = []
    eligible: list[FleetNode] = []
    excluded: list[ExcludedNode] = []
    seen_keys: set[tuple[str, int]] = set()

    for node in nodes:
        key = node.worker_key
        if key in seen_keys:
            errors.append(f"Worker duplicado no inventário: host={node.host!r}, gpu_index={node.gpu_index}.")
            continue
        seen_keys.add(key)

        node_errors: list[str] = []
        if node.gpu_index < 0:
            node_errors.append(f"{node.host}: gpu_index negativo ({node.gpu_index}).")
        if node.vram_total_gb <= 0:
            node_errors.append(f"{node.host}[gpu{node.gpu_index}]: vram_total_gb deve ser > 0.")
        if node.vram_free_gb < 0:
            node_errors.append(f"{node.host}[gpu{node.gpu_index}]: vram_free_gb negativo ({node.vram_free_gb}).")
        if node.vram_total_gb > 0 and node.vram_free_gb > node.vram_total_gb * 1.01:
            node_errors.append(
                f"{node.host}[gpu{node.gpu_index}]: vram_free_gb ({node.vram_free_gb}) excede vram_total_gb ({node.vram_total_gb})."
            )
        if node.ram_gb <= 0:
            node_errors.append(f"{node.host}[gpu{node.gpu_index}]: ram_gb deve ser > 0.")
        if node.empirical_weight is not None and node.empirical_weight < 0:
            node_errors.append(
                f"{node.host}[gpu{node.gpu_index}]: empirical_weight negativo ({node.empirical_weight})."
            )
        if node.status not in VALID_STATUSES:
            node_errors.append(
                f"{node.host}[gpu{node.gpu_index}]: status desconhecido {node.status!r} "
                f"(válidos: {', '.join(sorted(VALID_STATUSES))})."
            )

        if node_errors:
            errors.extend(node_errors)
            continue

        reasons: list[str] = []
        if node.status == "offline":
            reasons.append("host_offline")
        elif node.status != "online":
            reasons.append(f"status:{node.status}")

        if node.vram_free_gb < min_vram_free_gb:
            reasons.append(f"insufficient_vram_free:{node.vram_free_gb:.2f}<{min_vram_free_gb:.2f}")

        if node.ram_gb < min_ram_gb:
            reasons.append(f"insufficient_ram:{node.ram_gb:.2f}<{min_ram_gb:.2f}")

        if reasons:
            excluded.append(
                ExcludedNode(
                    host=node.host,
                    gpu_index=node.gpu_index,
                    gpu_name=node.gpu_name,
                    status=node.status,
                    vram_free_gb=node.vram_free_gb,
                    ram_gb=node.ram_gb,
                    reasons=tuple(reasons),
                )
            )
            continue

        if node.vram_free_gb / node.vram_total_gb < LOW_FREE_VRAM_RATIO:
            warnings.append(
                f"{node.host}[gpu{node.gpu_index}]: VRAM livre baixa "
                f"({node.vram_free_gb:.2f}/{node.vram_total_gb:.2f} GiB) — outro processo pode estar usando a GPU."
            )
        if node.vram_free_gb < BF16_SAFE_VRAM_FREE_GB:
            warnings.append(
                f"{node.host}[gpu{node.gpu_index}]: VRAM livre {node.vram_free_gb:.2f} GiB insuficiente para BF16; "
                "use GGUF BF16 com offload parcial ou quantize localmente (Q4_K_M), com kv_mode last_loop."
            )

        eligible.append(node)

    eligible.sort(key=lambda n: n.worker_key)
    excluded.sort(key=lambda e: (e.host, e.gpu_index))

    if not eligible and not errors:
        warnings.append("Nenhum host elegível encontrado após validação.")

    return ValidationReport(
        eligible=tuple(eligible),
        excluded=tuple(excluded),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _parse_compute_cap_major(cc: str) -> int | None:
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?\s*$", cc or "")
    if not m:
        return None
    return int(m.group(1))


def recommend_checkpoint_format(node: FleetNode) -> str:
    """Sugestão conservadora de formato do Dory2.0-4B baseada em VRAM livre e arquitetura (sem promessa de GPU)."""
    major = _parse_compute_cap_major(node.compute_capability)
    is_blackwell = (major is not None and major >= 10) or bool(re.search(r"\b50\d0\b|b200|b300", node.gpu_name, re.I))

    if node.vram_free_gb >= BF16_SAFE_VRAM_FREE_GB:
        return "bf16_or_nvfp4" if is_blackwell else "bf16_or_gguf"
    if is_blackwell:
        return "nvfp4_or_gguf_bf16_partial_offload"
    return "gguf_bf16_partial_offload"


def estimate_capacity_weight(node: FleetNode) -> float:
    """Estima peso determinístico de capacidade a partir da família de GPU, VRAM livre e RAM."""
    gpu_prior = 1.0
    for pattern, prior in _GPU_CLASS_PRIORS:
        if re.search(pattern, node.gpu_name, re.IGNORECASE):
            gpu_prior = prior
            break

    # Fator suave por faixa de VRAM livre (ex.: 16 GB dá folga para batch/contexto maior que 8 GB).
    if node.vram_free_gb >= 14.0:
        vram_factor = 1.15
    elif node.vram_free_gb >= 10.0:
        vram_factor = 1.08
    else:
        vram_factor = 1.0

    # Penalidade leve se RAM < 24 GB (menos folga para offload/processamento).
    ram_factor = 1.0 if node.ram_gb >= 24.0 else 0.90

    return round(gpu_prior * vram_factor * ram_factor, 4)


def resolve_worker_weights(
    eligible: Sequence[FleetNode],
    weight_mode: WeightMode = "auto",
) -> tuple[dict[tuple[str, int], tuple[float, str]], list[str]]:
    """Resolve (peso_efetivo, origem_peso) para cada worker elegível."""
    warnings: list[str] = []
    weights: dict[tuple[str, int], tuple[float, str]] = {}

    if weight_mode == "equal":
        for node in eligible:
            weights[node.worker_key] = (1.0, "equal")
        return weights, warnings

    if weight_mode == "capacity":
        for node in eligible:
            weights[node.worker_key] = (estimate_capacity_weight(node), "capacity")
        return weights, warnings

    empirical_count = sum(1 for n in eligible if n.empirical_weight is not None and n.empirical_weight > 0)
    if weight_mode == "empirical" and empirical_count < len(eligible):
        missing = [f"{n.host}[gpu{n.gpu_index}]" for n in eligible if not (n.empirical_weight and n.empirical_weight > 0)]
        raise ValueError(
            f"weight_mode='empirical' exige empirical_weight > 0 em todos os hosts elegíveis; ausente em: {', '.join(missing)}."
        )

    if weight_mode == "auto" and 0 < empirical_count < len(eligible):
        warnings.append(
            "Mistura de hosts com e sem empirical_weight no modo 'auto': recomenda-se calibrar "
            "empirical_weight na mesma unidade (ex.: tok/s) em todos os hosts."
        )

    for node in eligible:
        if node.empirical_weight is not None and node.empirical_weight > 0:
            weights[node.worker_key] = (round(float(node.empirical_weight), 4), "empirical")
        else:
            weights[node.worker_key] = (estimate_capacity_weight(node), "capacity")

    return weights, warnings


def apportion_shards(
    weighted_workers: Sequence[tuple[FleetNode, float]],
    num_shards: int,
) -> dict[tuple[str, int], int]:
    """Aloca `num_shards` de forma determinística pelo método dos maiores restos (Hamilton).

    Desempate totalmente determinístico por (-resto, -peso, host, gpu_index),
    independente da ordem original das linhas no CSV.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards deve ser >= 1 (recebido: {num_shards}).")
    if not weighted_workers:
        raise ValueError("Nenhum worker elegível para alocação de shards.")

    total_weight = sum(w for _, w in weighted_workers)
    if total_weight <= 0:
        raise ValueError("Soma dos pesos dos workers deve ser > 0.")

    quotas: list[tuple[FleetNode, float, int, float]] = []
    allocated = 0
    for node, weight in weighted_workers:
        exact = num_shards * (weight / total_weight)
        base = math.floor(exact)
        remainder = exact - base
        quotas.append((node, weight, base, remainder))
        allocated += base

    counts: dict[tuple[str, int], int] = {node.worker_key: base for node, _, base, _ in quotas}
    leftover = num_shards - allocated

    if leftover > 0:
        ranked = sorted(
            quotas,
            key=lambda item: (-round(item[3], 12), -item[1], item[0].host, item[0].gpu_index),
        )
        for idx in range(leftover):
            node = ranked[idx % len(ranked)][0]
            counts[node.worker_key] += 1

    return counts


def load_task_ids_jsonl(path: str | Path) -> list[str]:
    """Lê task_ids de um arquivo Tarefas JSONL ({task_id:str, prompt:str, ...})."""
    task_ids: list[str] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict) or not isinstance(obj.get("task_id"), str) or not isinstance(obj.get("prompt"), str):
                raise ValueError(
                    f"Tarefas JSONL linha {line_no}: esperado objeto com 'task_id' (str) e 'prompt' (str)."
                )
            task_ids.append(obj["task_id"])
    return task_ids


def partition_tasks_for_shard(tasks: Sequence[Any], shard_index: int, num_shards: int) -> list[Any]:
    """Particionamento determinístico round-robin de tarefas para um shard independente."""
    if num_shards < 1:
        raise ValueError("num_shards deve ser >= 1.")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index ({shard_index}) fora do intervalo [0, {num_shards}).")
    return [task for idx, task in enumerate(tasks) if idx % num_shards == shard_index]


def build_shard_plan(
    report: ValidationReport,
    *,
    num_shards: int,
    weight_mode: WeightMode = "auto",
    inventory_source: str = "",
    inventory_sha256: str = "",
    task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Gera o plano determinístico de shards em formato JSON serializável."""
    if report.errors:
        raise ValueError(f"Inventário inválido ({len(report.errors)} erro(s)): {'; '.join(report.errors)}")
    if not report.eligible:
        raise ValueError("Nenhum host elegível disponível para planejar shards.")

    weights_map, weight_warnings = resolve_worker_weights(report.eligible, weight_mode=weight_mode)
    weighted_workers = [(node, weights_map[node.worker_key][0]) for node in report.eligible]
    counts = apportion_shards(weighted_workers, num_shards=num_shards)

    total_weight = sum(w for _, w in weighted_workers)

    # Ordem determinística de emissão dos shard_index: ordena workers por (host, gpu_index).
    assignments: list[dict[str, Any]] = []
    shard_cursor = 0
    host_summary: list[dict[str, Any]] = []

    for node in report.eligible:
        key = node.worker_key
        eff_weight, weight_source = weights_map[key]
        host_shards = counts[key]
        rec_format = recommend_checkpoint_format(node)

        assigned_indices: list[int] = []
        for rank in range(host_shards):
            entry: dict[str, Any] = {
                "host": node.host,
                "gpu_index": node.gpu_index,
                "shard_index": shard_cursor,
                "num_shards": num_shards,
                "host_shard_rank": rank,
                "host_shard_count": host_shards,
                "gpu_name": node.gpu_name,
                "vram_total_gb": node.vram_total_gb,
                "vram_free_gb": node.vram_free_gb,
                "ram_gb": node.ram_gb,
                "effective_weight": eff_weight,
                "weight_source": weight_source,
                "recommended_format": rec_format,
            }
            if task_ids is not None:
                shard_tasks = partition_tasks_for_shard(task_ids, shard_cursor, num_shards)
                entry["task_count"] = len(shard_tasks)
            assignments.append(entry)
            assigned_indices.append(shard_cursor)
            shard_cursor += 1

        host_summary.append(
            {
                "host": node.host,
                "gpu_index": node.gpu_index,
                "gpu_name": node.gpu_name,
                "vram_total_gb": node.vram_total_gb,
                "vram_free_gb": node.vram_free_gb,
                "ram_gb": node.ram_gb,
                "effective_weight": eff_weight,
                "weight_source": weight_source,
                "weight_share": round(eff_weight / total_weight, 4),
                "shard_count": host_shards,
                "shard_share": round(host_shards / num_shards, 4),
                "shard_indices": assigned_indices,
                "recommended_format": rec_format,
            }
        )

    assert len(assignments) == num_shards

    all_warnings = list(report.warnings) + weight_warnings

    plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_reference": MODEL_REFERENCE,
        "model_config_sha": MODEL_CONFIG_SHA,
        "num_shards": num_shards,
        "weight_mode": weight_mode,
        "inventory_source": inventory_source,
        "inventory_sha256": inventory_sha256,
        "eligible_workers": len(report.eligible),
        "excluded_workers": len(report.excluded),
        "assignments": assignments,
        "host_summary": host_summary,
        "excluded": [e.to_dict() for e in report.excluded],
        "warnings": all_warnings,
    }
    if task_ids is not None:
        plan["total_tasks"] = len(task_ids)

    return plan


# --- Diagnóstico local (offline, sem rede e sem SSH) ---

NVIDIA_SMI_QUERY_CMD = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
)


def _windows_total_phys_bytes() -> int | None:
    """Lê RAM total no Windows via GlobalMemoryStatusEx; retorna None fora do Windows ou em falha."""
    if platform.system() != "Windows":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        kernel32 = ctypes.windll.kernel32
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        total = int(status.ullTotalPhys)
        return total if total > 0 else None
    except (AttributeError, ImportError, OSError, ValueError):
        return None


def detect_system_ram_gb(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    """Lê memória RAM total do sistema em GiB sem dependências externas."""
    if platform.system() == "Windows":
        total_bytes = _windows_total_phys_bytes()
        if total_bytes is not None:
            return round(total_bytes / (1024.0 ** 3), 2)
    p = Path(meminfo_path)
    if p.exists():
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kib = float(parts[1])
                        return round(kib / (1024.0 * 1024.0), 2)
        except OSError:
            pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024.0 ** 3), 2)
        except (ValueError, OSError):
            pass
    return None


def parse_nvidia_smi_csv(stdout: str) -> list[dict[str, Any]]:
    """Converte saída CSV de `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` em dicts."""
    gpus: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in next(csv.reader([line]))]
        if len(parts) < 4:
            continue
        try:
            gpu_index = int(parts[0])
            gpu_name = parts[1]
            vram_total_mib = float(parts[2])
            vram_free_mib = float(parts[3])
        except ValueError:
            continue
        driver_version = parts[4] if len(parts) > 4 else ""
        compute_cap = parts[5] if len(parts) > 5 else ""
        gpus.append(
            {
                "gpu_index": gpu_index,
                "gpu_name": gpu_name,
                "vram_total_gb": round(vram_total_mib / 1024.0, 2),
                "vram_free_gb": round(vram_free_mib / 1024.0, 2),
                "driver_version": driver_version,
                "compute_capability": compute_cap,
            }
        )
    return gpus


def collect_local_diagnostic(
    *,
    host_alias: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Coleta diagnóstico local via nvidia-smi + RAM do sistema, 100% offline e sem SSH."""
    run_fn = runner or subprocess.run
    hostname = host_alias or socket.gethostname()
    ram_gb = detect_system_ram_gb()
    ram_detection_error = None
    if ram_gb is None:
        ram_detection_error = (
            "RAM total não detectada; linhas de inventário não serão exportadas com valor fabricado."
        )

    nvidia_smi_available = False
    gpus: list[dict[str, Any]] = []
    error: str | None = None

    try:
        proc = run_fn(
            list(NVIDIA_SMI_QUERY_CMD),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            nvidia_smi_available = True
            gpus = parse_nvidia_smi_csv(proc.stdout or "")
            if not gpus:
                error = "nvidia-smi retornou 0 mas nenhuma GPU foi listada."
        else:
            stderr = (proc.stderr or "").strip()
            error = f"nvidia-smi falhou (exit {proc.returncode}): {stderr or 'sem detalhes'}"
    except FileNotFoundError:
        error = "nvidia-smi não encontrado no PATH."
    except subprocess.TimeoutExpired:
        error = f"nvidia-smi excedeu timeout de {timeout_s}s."
    except OSError as exc:
        error = f"Erro ao executar nvidia-smi: {exc}"

    return {
        "schema_version": SCHEMA_VERSION,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": hostname,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "ram_gb": ram_gb,
        "ram_detection_error": ram_detection_error,
        "nvidia_smi_available": nvidia_smi_available,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "error": error,
    }


def diagnostic_to_inventory_rows(
    diag: dict[str, Any],
    *,
    status: str = "online",
    notes: str = "exported_from_local_nvidia_smi",
) -> list[dict[str, Any]]:
    """Converte um diagnóstico local em linhas compatíveis com o CSV de inventário da frota."""
    host = str(diag.get("host") or "local-host")
    ram_gb = diag.get("ram_gb")
    if not (isinstance(ram_gb, (int, float)) and ram_gb > 0):
        # Nunca fabricar 0 GB: um CSV assim era gravado e depois rejeitado pela
        # própria validação. Sem medida real de RAM, omitir as linhas é o fallback
        # seguro; o diagnóstico JSON registra ram_detection_error.
        return []
    ram_val = float(ram_gb)
    rows: list[dict[str, Any]] = []
    for gpu in diag.get("gpus") or []:
        rows.append(
            {
                "host": host,
                "gpu_index": gpu.get("gpu_index", 0),
                "gpu_name": gpu.get("gpu_name", ""),
                "vram_total_gb": gpu.get("vram_total_gb", 0.0),
                "vram_free_gb": gpu.get("vram_free_gb", 0.0),
                "ram_gb": ram_val,
                "status": status,
                "empirical_weight": "",
                "compute_capability": gpu.get("compute_capability", ""),
                "driver_version": gpu.get("driver_version", ""),
                "notes": notes,
            }
        )
    return rows


def write_inventory_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Exporta linhas de inventário em CSV padrão UTF-8."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(INVENTORY_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in INVENTORY_CSV_COLUMNS})
