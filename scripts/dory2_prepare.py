"""Prepara TACO-verified em lotes e reserva os enunciados de avaliação para deduplicação."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from lib import f1a
from lib.dory2_data import prompt_digest
from lib.dory2_eval import load_tasks
from lib.dory2_rollout import filter_tasks, normalize_tests


def holdouts(include_lcb: bool):
    for benchmark in ("humaneval+", "mbpp+", "custom_v4_full"):
        for task in load_tasks(benchmark):
            yield {"benchmark": benchmark, "task_id": task["task_id"], "prompt": task["prompt"]}
    if include_lcb:
        from lib.evals import _iter_lcb_rows

        for row in _iter_lcb_rows("release_v6"):
            yield {"benchmark": "lcb_full", "task_id": str(row["question_id"]), "prompt": row["question_content"]}


def taco_parts():
    from huggingface_hub import hf_hub_download

    for part in range(4):
        yield hf_hub_download(
            f1a.DATASET[0], f"taco/train-{part:05d}-of-00004.parquet",
            repo_type="dataset", revision=f1a.DATASET_REV,
        )


def taco_rows(paths):
    import pyarrow.parquet as pq

    index = 0
    for path in paths:
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(batch_size=16, columns=["problem", "tests"]):
            for row in batch.to_pylist():
                tests, function = normalize_tests(row["tests"])
                yield {
                    "task_id": f"taco/{index}", "source_idx": index,
                    "problem": row["problem"], "tests": tests, "fn_name": function,
                }
                index += 1


def select_tasks(rows, reserved, limit):
    overlap = f1a._overlap_checker(reserved)
    seen = {prompt_digest(prompt) for prompt in reserved.values()}
    count = 0
    for task in rows:
        valid, _ = filter_tasks([task])
        if not valid:
            continue
        problem = task["problem"]
        digest = prompt_digest(problem)
        if digest in seen or overlap(problem) >= f1a.OVERLAP_THRESHOLD:
            continue
        seen.add(digest)
        yield task
        count += 1
        if count == limit:
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--parquet", type=Path, nargs="+", help="Partes locais consecutivas desde 00000, em ordem")
    parser.add_argument("--include-lcb", action="store_true", help="Inclui os enunciados da release_v6")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit deve ser positivo")
    if args.out_dir.exists():
        parser.error("Escolha uma pasta nova para preservar o conjunto anterior")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent) as temp:
        stage = Path(temp)
        reserved = {}
        with (stage / "holdout.jsonl").open("w", encoding="utf-8") as stream:
            for row in holdouts(args.include_lcb):
                reserved[(row["benchmark"], row["task_id"])] = row["prompt"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows = taco_rows(args.parquet or taco_parts())
        count = 0
        with (stage / "taco.jsonl").open("w", encoding="utf-8") as stream:
            for task in select_tasks(rows, reserved, args.limit):
                stream.write(json.dumps(task, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            parser.error("Nenhuma tarefa TACO válida")
        stage.rename(args.out_dir)
    print(json.dumps({"taco": count, "holdout": len(reserved), "revision": None if args.parquet else f1a.DATASET_REV}))


if __name__ == "__main__":
    main()
