"""Piloto SFT pareado (baseline vs sem nothink) sobre rollouts TACO usando `lib.dory2_data`.

A partir das mesmas linhas brutas de rollout TACO, gera duas misturas de treino
pareadas nos mesmos `task_id` e no mesmo split `train`/`val`:
- `baseline`: permite `nothink` (`exclude_nothink=False`);
- `no_nothink`: exige `<think>` não vazio (`exclude_nothink=True`).

Preserva os arquivos brutos sem modificação, mantém integralmente o anti-vazamento
de `lib.dory2_data` e relata perda de cobertura e taxa de blank-think.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from lib.dory2_data import (
    DORY2_MODEL_REF,
    THINK_CLOSE,
    THINK_OPEN,
    BuildConfig,
    build_sft_dataset,
    prompt_digest,
    sha256_file,
    stable_split,
)

SCHEMA_VERSION = "dory2.mix.v1"


def is_blank_think(completion: str) -> bool:
    """Retorna True se o bloco `<think>...</think>` estiver ausente ou vazio/só espaços."""
    start = completion.find(THINK_OPEN)
    if start < 0:
        return True
    end = completion.find(THINK_CLOSE, start + len(THINK_OPEN))
    if end < 0:
        return True
    return not completion[start + len(THINK_OPEN) : end].strip()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _write_jsonl_with_meta(path: Path, records: list[dict[str, str]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    digest, nbytes, _ = sha256_file(path)
    return {"path": str(path), "sha256": digest, "bytes": nbytes, "count": len(records)}


def _ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _rate(num: int, den: int) -> float:
    return round(num / den, 6) if den > 0 else 0.0


def _mean_len(records: list[dict[str, str]]) -> float | None:
    if not records:
        return None
    return round(sum(len(r["completion"]) for r in records) / len(records), 2)


def _holdout_rejected(rejected_by_reason: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in sorted(rejected_by_reason.items()) if k.startswith("holdout_")}


def build_paired_sft_mix(
    rollout_paths: Iterable[Path],
    out_dir: Path,
    config: BuildConfig | None = None,
    holdout_paths: Iterable[Path] = (),
    tasks_paths: Iterable[Path] = (),
    extra_holdout_task_ids: Iterable[str] = (),
    extra_holdout_prompts: Iterable[str] = (),
) -> dict[str, Any]:
    """Constrói misturas SFT pareadas `baseline` e `no_nothink` + `paired_report.json`."""
    rollout_list = [Path(p) for p in rollout_paths]
    holdout_list = [Path(p) for p in holdout_paths]
    tasks_list = [Path(p) for p in tasks_paths]
    if not rollout_list:
        raise ValueError("Pelo menos um arquivo de rollouts JSONL deve ser informado")

    base_cfg = config or BuildConfig(train_sources=("taco",))
    cfg_base = replace(base_cfg, exclude_nothink=False)
    cfg_think = replace(base_cfg, exclude_nothink=True)

    with tempfile.TemporaryDirectory(prefix="dory2_mix_") as tmp:
        tmp_root = Path(tmp)
        man_base = build_sft_dataset(
            rollout_list,
            tmp_root / "baseline",
            config=cfg_base,
            holdout_paths=holdout_list,
            tasks_paths=tasks_list,
            extra_holdout_task_ids=extra_holdout_task_ids,
            extra_holdout_prompts=extra_holdout_prompts,
        )
        man_think = build_sft_dataset(
            rollout_list,
            tmp_root / "no_nothink",
            config=cfg_think,
            holdout_paths=holdout_list,
            tasks_paths=tasks_list,
            extra_holdout_task_ids=extra_holdout_task_ids,
            extra_holdout_prompts=extra_holdout_prompts,
        )

        base_rows = _read_jsonl(tmp_root / "baseline" / "train.jsonl") + _read_jsonl(
            tmp_root / "baseline" / "val.jsonl"
        )
        think_rows = _read_jsonl(tmp_root / "no_nothink" / "train.jsonl") + _read_jsonl(
            tmp_root / "no_nothink" / "val.jsonl"
        )

    base_by_id = {str(r["task_id"]): r for r in base_rows}
    think_by_id = {str(r["task_id"]): r for r in think_rows}

    common_ids = sorted(
        tid
        for tid in (set(base_by_id) & set(think_by_id))
        if base_by_id[tid]["prompt"] == think_by_id[tid]["prompt"]
    )

    base_train: list[dict[str, str]] = []
    base_val: list[dict[str, str]] = []
    think_train: list[dict[str, str]] = []
    think_val: list[dict[str, str]] = []

    for tid in common_ids:
        b_rec = base_by_id[tid]
        t_rec = think_by_id[tid]
        if is_blank_think(t_rec["completion"]):
            raise RuntimeError(f"Mistura no_nothink contém blank-think inesperado em {tid!r}")
        split = stable_split(prompt_digest(b_rec["prompt"]), base_cfg.val_ratio, base_cfg.split_seed)
        if split == "val":
            base_val.append(b_rec)
            think_val.append(t_rec)
        else:
            base_train.append(b_rec)
            think_train.append(t_rec)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    outputs = {
        "baseline": {
            "train": _write_jsonl_with_meta(out_root / "baseline" / "train.jsonl", base_train),
            "val": _write_jsonl_with_meta(out_root / "baseline" / "val.jsonl", base_val),
        },
        "no_nothink": {
            "train": _write_jsonl_with_meta(out_root / "no_nothink" / "train.jsonl", think_train),
            "val": _write_jsonl_with_meta(out_root / "no_nothink" / "val.jsonl", think_val),
        },
    }

    unpaired_base_blank = sum(is_blank_think(r["completion"]) for r in base_rows)
    unpaired_think_blank = sum(is_blank_think(r["completion"]) for r in think_rows)
    paired_base = base_train + base_val
    paired_think = think_train + think_val
    paired_base_blank = sum(is_blank_think(r["completion"]) for r in paired_base)
    paired_think_blank = sum(is_blank_think(r["completion"]) for r in paired_think)
    differing = sum(base_by_id[tid]["completion"] != think_by_id[tid]["completion"] for tid in common_ids)

    dropped_from_base = len(base_by_id) - len(common_ids)
    dropped_from_think = len(think_by_id) - len(common_ids)
    coverage_loss_pct = round(100.0 * dropped_from_base / len(base_by_id), 2) if base_by_id else 0.0

    train_ids = [r["task_id"] for r in base_train]
    val_ids = [r["task_id"] for r in base_val]

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_reference": DORY2_MODEL_REF,
        "config": base_cfg.to_dict(),
        "inputs": man_base["inputs"],
        "unpaired": {
            "baseline_count": len(base_by_id),
            "baseline_blank_think_count": unpaired_base_blank,
            "baseline_blank_think_rate": _rate(unpaired_base_blank, len(base_by_id)),
            "no_nothink_count": len(think_by_id),
            "no_nothink_blank_think_count": unpaired_think_blank,
            "no_nothink_blank_think_rate": _rate(unpaired_think_blank, len(think_by_id)),
            "rejected_baseline": man_base["counts"]["rejected_by_reason"],
            "rejected_no_nothink": man_think["counts"]["rejected_by_reason"],
        },
        "paired": {
            "common_count": len(common_ids),
            "train_count": len(train_ids),
            "val_count": len(val_ids),
            "train_ids_sha256": _ids_sha256(train_ids),
            "val_ids_sha256": _ids_sha256(val_ids),
            "dropped_from_baseline_count": dropped_from_base,
            "coverage_loss_vs_baseline_pct": coverage_loss_pct,
            "dropped_from_no_nothink_count": dropped_from_think,
            "baseline_blank_think_count": paired_base_blank,
            "baseline_blank_think_rate": _rate(paired_base_blank, len(common_ids)),
            "no_nothink_blank_think_count": paired_think_blank,
            "no_nothink_blank_think_rate": _rate(paired_think_blank, len(common_ids)),
            "differing_completion_count": differing,
            "baseline_mean_completion_chars": _mean_len(paired_base),
            "no_nothink_mean_completion_chars": _mean_len(paired_think),
        },
        "anti_leakage": {
            "holdout_task_ids": man_base["counts"]["holdout_task_ids"],
            "holdout_prompts": man_base["counts"]["holdout_prompts"],
            "holdout_rejected_baseline": _holdout_rejected(man_base["counts"]["rejected_by_reason"]),
            "holdout_rejected_no_nothink": _holdout_rejected(man_think["counts"]["rejected_by_reason"]),
        },
        "outputs": outputs,
    }

    report_path = out_root / "paired_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    return report
