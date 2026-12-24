"""CLI para inventário CSV, diagnóstico local nvidia-smi e planejamento determinístico de shards (Dory 2.0).

Uso principal:
  python -m scripts.dory2_fleet --inventory lab/dory2_inventory.example.csv --output plan.json --shards 8

Diagnóstico local offline (sem rede e sem SSH):
  python -m scripts.dory2_fleet --diagnose-local --output local_diag.json --diagnose-csv local_row.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from lib.dory2_fleet import (
    DEFAULT_MIN_RAM_GB,
    DEFAULT_MIN_VRAM_FREE_GB,
    build_shard_plan,
    collect_local_diagnostic,
    diagnostic_to_inventory_rows,
    load_inventory_csv,
    load_task_ids_jsonl,
    validate_inventory,
    write_inventory_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.dory2_fleet",
        description=(
            "Inventário CSV, validação, diagnóstico local nvidia-smi (offline, sem SSH) "
            "e planejamento determinístico de shards para Dory 2.0."
        ),
    )
    parser.add_argument("--inventory", type=str, help="Caminho para o arquivo CSV de inventário da frota.")
    parser.add_argument("--output", type=str, help="Caminho de saída JSON (plano, validação ou diagnóstico).")
    parser.add_argument("--shards", type=int, help="Número total de shards independentes (N >= 1).")
    parser.add_argument(
        "--weight-mode",
        choices=("auto", "empirical", "capacity", "equal"),
        default="auto",
        help="Estratégia de pesos para alocação de shards (padrão: auto).",
    )
    parser.add_argument(
        "--min-vram-free-gb",
        type=float,
        default=DEFAULT_MIN_VRAM_FREE_GB,
        help=f"VRAM livre mínima em GiB para elegibilidade (padrão: {DEFAULT_MIN_VRAM_FREE_GB}).",
    )
    parser.add_argument(
        "--min-ram-gb",
        type=float,
        default=DEFAULT_MIN_RAM_GB,
        help=f"RAM mínima do sistema em GiB para elegibilidade (padrão: {DEFAULT_MIN_RAM_GB}).",
    )
    parser.add_argument(
        "--tasks-jsonl",
        type=str,
        default=None,
        help="Opcional: arquivo Tarefas JSONL ({task_id, prompt, ...}) para registrar contagem por shard.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Apenas valida o inventário CSV sem gerar plano de shards.",
    )
    parser.add_argument(
        "--diagnose-local",
        action="store_true",
        help="Executa diagnóstico local via nvidia-smi sem rede e sem SSH.",
    )
    parser.add_argument(
        "--diagnose-csv",
        type=str,
        default=None,
        help="Opcional com --diagnose-local: exporta linhas prontas para o CSV de inventário.",
    )
    parser.add_argument(
        "--host-alias",
        type=str,
        default=None,
        help="Opcional com --diagnose-local: apelido do host para não expor hostname real.",
    )
    return parser


def _write_json(path: str | None, payload: dict) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.diagnose_local:
        diag = collect_local_diagnostic(host_alias=args.host_alias)
        _write_json(args.output, diag)
        if args.diagnose_csv:
            rows = diagnostic_to_inventory_rows(diag)
            write_inventory_csv(args.diagnose_csv, rows)
        return 0

    if not args.inventory:
        parser.error("Informe --inventory CSV (ou use --diagnose-local).")

    inv_path = Path(args.inventory)
    if not inv_path.is_file():
        sys.stderr.write(f"Erro: arquivo de inventário não encontrado: {inv_path}\n")
        return 1

    nodes, parse_errors, inv_sha = load_inventory_csv(inv_path)
    report = validate_inventory(
        nodes,
        parse_errors=parse_errors,
        min_vram_free_gb=args.min_vram_free_gb,
        min_ram_gb=args.min_ram_gb,
    )

    if args.validate_only:
        payload = report.to_dict()
        payload["inventory_source"] = str(inv_path)
        payload["inventory_sha256"] = inv_sha
        _write_json(args.output, payload)
        return 0 if report.ok else 1

    if args.shards is None:
        parser.error("Informe --shards N para gerar o plano (ou use --validate-only).")
    if args.shards < 1:
        sys.stderr.write(f"Erro: --shards deve ser >= 1 (recebido: {args.shards}).\n")
        return 1
    if not args.output:
        parser.error("Informe --output JSON para salvar o plano de shards.")

    task_ids = None
    if args.tasks_jsonl:
        try:
            task_ids = load_task_ids_jsonl(args.tasks_jsonl)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"Erro ao ler --tasks-jsonl: {exc}\n")
            return 1

    try:
        plan = build_shard_plan(
            report,
            num_shards=args.shards,
            weight_mode=args.weight_mode,
            inventory_source=str(inv_path),
            inventory_sha256=inv_sha,
            task_ids=task_ids,
        )
    except ValueError as exc:
        sys.stderr.write(f"Erro no planejamento de shards: {exc}\n")
        return 1

    _write_json(args.output, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
