"""Testes CPU para preparação de dataset SFT de autodestilação (Dory2.0)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_data import (
    BuildConfig,
    SCHEMA_VERSION,
    build_sft_dataset,
    format_dory2_completion,
    sha256_file,
    stable_split,
)
from scripts.dory2_data import main as cli_main


def _make_rollout(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": "taco/001",
        "benchmark": "taco_train",
        "arm": "dory2_k2",
        "seed": 0,
        "passed": True,
        "prompt_tokens": 120,
        "completion_tokens": 200,
        "reasoning_tokens": 140,
        "elapsed_s": 1.25,
        "truncated": False,
        "empty": False,
        "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        "loops": 2,
        "kv_mode": "last_loop",
        "prompt": "Escreva uma função soma(a, b) que retorne a + b.",
        "content": "def soma(a, b):\n    return a + b",
        "reasoning": "Somar diretamente os dois inteiros.",
    }
    row.update(overrides)
    return row


def _write_jsonl(path: Path, rows: list[dict[str, Any] | str]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            if isinstance(row, str):
                fh.write(row + "\n")
            else:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_format_dory2_completion_matches_official_template() -> None:
    assert format_dory2_completion("passo 1", "42") == "<think>\npasso 1</think>42"
    assert format_dory2_completion("", "42") == "<think></think>42"
    assert format_dory2_completion("   \n ", "42") == "<think></think>42"
    assert format_dory2_completion(None, "42") == "<think></think>42"


def test_depth_selection_picks_most_economical_verified_across_loops(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            # L1: longo, válido
            _make_rollout(task_id="t1", loops=1, completion_tokens=420, reasoning_tokens=360, reasoning="L1 longo", content="ok1"),
            # L2: médio, válido
            _make_rollout(task_id="t1", loops=2, completion_tokens=210, reasoning_tokens=150, reasoning="L2 medio", content="ok2"),
            # L4: mais curto e verificado -> vence em min_tokens
            _make_rollout(task_id="t1", loops=4, completion_tokens=150, reasoning_tokens=90, reasoning="L4 curto", content="ok4"),
            # L4 truncado ainda mais curto -> deve ser rejeitado
            _make_rollout(task_id="t1", loops=4, completion_tokens=60, truncated=True, reasoning="cortado", content="bad"),
            # L1 falhou -> deve ser rejeitado
            _make_rollout(task_id="t1", loops=1, completion_tokens=50, passed=False, reasoning="errado", content="bad"),
        ],
    )

    out_tokens = tmp_path / "out_min_tokens"
    m_tokens = build_sft_dataset(
        [rollouts],
        out_tokens,
        config=BuildConfig(selection_policy="min_tokens", val_ratio=0.0),
    )
    recs = _read_jsonl(out_tokens / "train.jsonl")
    assert len(recs) == 1
    assert set(recs[0].keys()) == {"task_id", "prompt", "completion"}
    assert recs[0]["completion"] == "<think>\nL4 curto</think>ok4"
    assert m_tokens["counts"]["rejected_by_reason"] == {"not_passed": 1, "truncated": 1}
    assert m_tokens["depth_distillation_stats"]["selected_by_loops"] == {"4": 1}
    assert m_tokens["depth_distillation_stats"]["token_savings_pct"] == pytest.approx(64.29, abs=0.01)

    # Em min_compute: L1=420*52=21840, L2=210*76=15960, L4=150*124=18600
    out_compute = tmp_path / "out_min_compute"
    m_compute = build_sft_dataset(
        [rollouts],
        out_compute,
        config=BuildConfig(selection_policy="min_compute", val_ratio=0.0),
    )
    recs_c = _read_jsonl(out_compute / "train.jsonl")
    assert recs_c[0]["completion"] == "<think>\nL2 medio</think>ok2"
    assert m_compute["depth_distillation_stats"]["selected_by_loops"] == {"2": 1}


def test_exclude_nothink_option(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            _make_rollout(task_id="t1", loops=1, completion_tokens=40, reasoning_tokens=0, reasoning="", content="42"),
            _make_rollout(task_id="t1", loops=2, completion_tokens=110, reasoning_tokens=70, reasoning="raciocinio", content="42"),
            _make_rollout(task_id="t2", prompt="Outro prompt distinto.", loops=1, completion_tokens=30, reasoning_tokens=0, reasoning=None, content="7"),
        ],
    )

    out_allow = tmp_path / "allow_nothink"
    m_allow = build_sft_dataset(
        [rollouts], out_allow, config=BuildConfig(exclude_nothink=False, val_ratio=0.0)
    )
    recs_allow = {r["task_id"]: r["completion"] for r in _read_jsonl(out_allow / "train.jsonl")}
    assert recs_allow["t1"] == "<think></think>42"
    assert recs_allow["t2"] == "<think></think>7"
    assert m_allow["depth_distillation_stats"]["selected_nothink_count"] == 2

    out_excl = tmp_path / "excl_nothink"
    m_excl = build_sft_dataset(
        [rollouts], out_excl, config=BuildConfig(exclude_nothink=True, val_ratio=0.0)
    )
    recs_excl = {r["task_id"]: r["completion"] for r in _read_jsonl(out_excl / "train.jsonl")}
    assert recs_excl == {"t1": "<think>\nraciocinio</think>42"}
    assert m_excl["counts"]["rejected_by_reason"]["nothink_excluded"] == 2
    assert m_excl["depth_distillation_stats"]["selected_nothink_count"] == 0


def test_train_sources_and_exclude_benchmarks(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            _make_rollout(task_id="a", benchmark="taco_train", prompt="Prompt A"),
            _make_rollout(task_id="b", benchmark="math_train", prompt="Prompt B"),
            _make_rollout(task_id="c", benchmark="aime25_eval", prompt="Prompt C"),
        ],
    )
    out = tmp_path / "out"
    manifest = build_sft_dataset(
        [rollouts],
        out,
        config=BuildConfig(
            train_sources=("taco_train", "math_train"),
            exclude_benchmarks=("math_train",),
            val_ratio=0.0,
        ),
    )
    recs = _read_jsonl(out / "train.jsonl")
    assert [r["task_id"] for r in recs] == ["a"]
    assert manifest["counts"]["rejected_by_reason"] == {
        "excluded_benchmark": 1,
        "non_train_source": 1,
    }


def test_dedup_by_normalized_prompt_keeps_cheapest(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            _make_rollout(
                task_id="src1/1",
                prompt="  Compute   the FACTORIAL of n. ",
                loops=1,
                completion_tokens=300,
                content="ans_long",
            ),
            _make_rollout(
                task_id="src2/9",
                prompt="compute the factorial of n.",
                loops=2,
                completion_tokens=120,
                content="ans_short",
            ),
        ],
    )
    out = tmp_path / "out"
    manifest = build_sft_dataset([rollouts], out, config=BuildConfig(val_ratio=0.0))
    recs = _read_jsonl(out / "train.jsonl")
    assert len(recs) == 1
    assert recs[0]["task_id"] == "src2/9"
    assert recs[0]["completion"].endswith("ans_short")
    assert manifest["counts"]["unique_tasks_after_selection"] == 2
    assert manifest["counts"]["dedup_prompt_dropped"] == 1


def test_anti_leakage_holdout_task_id_exact_and_ngram(tmp_path: Path) -> None:
    holdout_txt = tmp_path / "holdout_ids.txt"
    holdout_txt.write_text("# comentario\nblocked/id1\n\n", encoding="utf-8")

    long_bench_prompt = (
        "Given an undirected weighted graph with n vertices and m edges find the "
        "minimum spanning tree total weight modulo one billion plus seven using kruskal"
    )
    holdout_jsonl = _write_jsonl(
        tmp_path / "holdout_bench.jsonl",
        [
            {"task_id": "eval/exact", "prompt": "Solve exact benchmark problem X."},
            {"task_id": "eval/long", "prompt": long_bench_prompt},
        ],
    )

    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            # Vazamento por task_id (TXT)
            _make_rollout(task_id="blocked/id1", prompt="Prompt totalmente novo 1."),
            # Vazamento por prompt exato normalizado (JSONL)
            _make_rollout(task_id="train/dup_exact", prompt="  solve   EXACT benchmark problem x. "),
            # Vazamento por sobreposição de n-gramas (paráfrase leve no final)
            _make_rollout(
                task_id="train/dup_ngram",
                prompt=(
                    "Given an undirected weighted graph with n vertices and m edges find the "
                    "minimum spanning tree total weight modulo one billion plus seven in python"
                ),
            ),
            # Limpo
            _make_rollout(task_id="train/clean", prompt="Implement binary search on a sorted list."),
        ],
    )

    out = tmp_path / "out"
    manifest = build_sft_dataset(
        [rollouts],
        out,
        config=BuildConfig(val_ratio=0.0, ngram_size=8, overlap_threshold=0.3),
        holdout_paths=[holdout_txt, holdout_jsonl],
    )
    recs = _read_jsonl(out / "train.jsonl")
    assert [r["task_id"] for r in recs] == ["train/clean"]
    assert manifest["counts"]["rejected_by_reason"] == {
        "holdout_prompt_exact": 1,
        "holdout_prompt_ngram": 1,
        "holdout_task_id": 1,
    }


def test_stable_split_and_order_invariance_and_hashes(tmp_path: Path) -> None:
    base_rows = [
        _make_rollout(task_id=f"task_{i:03d}", prompt=f"Resolva o problema unico numero {i}.")
        for i in range(40)
    ]
    extra_rows = [
        _make_rollout(task_id=f"task_{i:03d}", prompt=f"Resolva o problema unico numero {i}.")
        for i in range(40, 60)
    ]

    p_a = _write_jsonl(tmp_path / "a.jsonl", base_rows)
    p_a_rev = _write_jsonl(tmp_path / "a_rev.jsonl", list(reversed(base_rows)))
    p_ab = _write_jsonl(tmp_path / "ab.jsonl", base_rows + extra_rows)

    cfg = BuildConfig(val_ratio=0.2, split_seed=123)
    m_a = build_sft_dataset([p_a], tmp_path / "out_a", config=cfg)
    m_rev = build_sft_dataset([p_a_rev], tmp_path / "out_rev", config=cfg)
    m_ab = build_sft_dataset([p_ab], tmp_path / "out_ab", config=cfg)

    # Ordem das linhas não altera hashes de saída
    assert m_a["outputs"]["train"]["sha256"] == m_rev["outputs"]["train"]["sha256"]
    assert m_a["outputs"]["val"]["sha256"] == m_rev["outputs"]["val"]["sha256"]
    assert m_a["content_hashes"] == m_rev["content_hashes"]

    # Conferir hash real do arquivo em disco
    for split_name in ("train", "val"):
        disk_hash, disk_bytes, _ = sha256_file(tmp_path / "out_a" / f"{split_name}.jsonl")
        assert m_a["outputs"][split_name]["sha256"] == disk_hash
        assert m_a["outputs"][split_name]["bytes"] == disk_bytes

    # Split estável: adicionar 20 novas tarefas não move nenhuma das 40 originais entre train e val
    train_a = {r["task_id"] for r in _read_jsonl(tmp_path / "out_a" / "train.jsonl")}
    val_a = {r["task_id"] for r in _read_jsonl(tmp_path / "out_a" / "val.jsonl")}
    train_ab = {r["task_id"] for r in _read_jsonl(tmp_path / "out_ab" / "train.jsonl")}
    val_ab = {r["task_id"] for r in _read_jsonl(tmp_path / "out_ab" / "val.jsonl")}

    assert train_a.isdisjoint(val_a)
    assert len(train_a) > 0 and len(val_a) > 0
    assert train_a.issubset(train_ab)
    assert val_a.issubset(val_ab)
    assert m_ab["schema_version"] == SCHEMA_VERSION


def test_rejects_malformed_tags_bad_schema_and_empty_dataset(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            "{not valid json",
            _make_rollout(task_id="bad_tag_r", reasoning="<think>duplicado</think>"),
            _make_rollout(task_id="bad_tag_c", content="</think>vazou"),
            _make_rollout(task_id="bool_loop", loops=True),
            _make_rollout(task_id="empty_flag", empty=True),
            _make_rollout(task_id="empty_content", content="   "),
            _make_rollout(task_id="loops_range", loops=4),
        ],
    )
    out = tmp_path / "out_empty"
    manifest = build_sft_dataset(
        [rollouts], out, config=BuildConfig(min_loops=1, max_loops=2)
    )
    assert manifest["counts"]["selected_total"] == 0
    assert manifest["counts"]["rejected_by_reason"] == {
        "empty": 2,
        "invalid_schema": 1,
        "loops_out_of_range": 1,
        "malformed_tags": 2,
        "parse_error": 1,
    }
    assert manifest["depth_distillation_stats"]["mean_selected_completion_tokens"] is None
    assert _read_jsonl(out / "train.jsonl") == []
    assert _read_jsonl(out / "val.jsonl") == []


def test_supplied_completion_must_match_canonical_parts(tmp_path: Path) -> None:
    valid = _make_rollout(
        task_id="valid_completion",
        completion="<think>\nSomar diretamente os dois inteiros.</think>def soma(a, b):\n    return a + b",
    )
    old_format = _make_rollout(
        task_id="old_format",
        completion="<think>\nSomar diretamente os dois inteiros.\n</think>\ndef soma(a, b):\n    return a + b",
    )
    leaked = _make_rollout(
        task_id="special_leak",
        completion="<think>\nSomar diretamente os dois inteiros.</think>def soma(a, b):\n    return a + b<|im_end|>",
    )
    content_leak = _make_rollout(task_id="content_leak", content="def soma(a, b): return a + b<|im_start|>")
    rollouts = _write_jsonl(tmp_path / "rollouts.jsonl", [valid, old_format, leaked, content_leak])
    out = tmp_path / "out"
    manifest = build_sft_dataset([rollouts], out, config=BuildConfig(val_ratio=0.0))
    recs = _read_jsonl(out / "train.jsonl")
    assert [r["task_id"] for r in recs] == ["valid_completion"]
    assert manifest["counts"]["rejected_by_reason"] == {
        "malformed_tags": 1,
        "special_token_leak": 2,
    }


def test_tasks_hydration_and_cli_module_execution(tmp_path: Path) -> None:
    tasks = _write_jsonl(
        tmp_path / "tasks.jsonl",
        [{"task_id": "t_hydrated", "prompt": "Prompt carregado do arquivo de tarefas."}],
    )
    rollout = _make_rollout(task_id="t_hydrated", loops=2, completion_tokens=95)
    rollout.pop("prompt")
    rollouts_path = _write_jsonl(tmp_path / "rollouts.jsonl", [rollout])
    out_dir = tmp_path / "cli_out"

    rc = cli_main(
        [
            "--rollouts",
            str(rollouts_path),
            "--tasks",
            str(tasks),
            "--out-dir",
            str(out_dir),
            "--val-ratio",
            "0.0",
            "--quiet",
        ]
    )
    assert rc == 0
    recs = _read_jsonl(out_dir / "train.jsonl")
    assert len(recs) == 1
    assert recs[0]["prompt"] == "Prompt carregado do arquivo de tarefas."

    # Verifica invocação real via `python -m scripts.dory2_data`
    out_sub = tmp_path / "sub_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_data",
            "--rollouts",
            str(rollouts_path),
            "--tasks",
            str(tasks),
            "--out-dir",
            str(out_sub),
            "--val-ratio",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["selected_total"] == 1
    assert Path(summary["manifest"]).exists()
    manifest_disk = json.loads((out_sub / "manifest.json").read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256((out_sub / "train.jsonl").read_bytes()).hexdigest()
    assert manifest_disk["outputs"]["train"]["sha256"] == expected_hash


def test_stable_split_boundaries() -> None:
    assert stable_split("any", 0.0, 42) == "train"
    assert stable_split("any", 1.0, 42) == "val"
