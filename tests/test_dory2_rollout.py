"""Testes unitários e de integração em CPU para `lib.dory2_rollout` e `scripts.dory2_rollout`."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from lib.dory2_rollout import (
    export_sft_jsonl,
    filter_tasks,
    format_sft_completion,
    load_exclude_ids,
    load_leakage_texts,
    load_local_taco,
    run_rollouts,
    shard_tasks,
)
from scripts import dory2_rollout as cli


def _make_io_tests(n: int = 5) -> list[dict[str, str]]:
    return [{"input": f"{i}\n", "output": f"{i * 2}\n"} for i in range(1, n + 1)]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _fake_generate_factory(mapping: dict[str, dict] | None = None):
    calls: list[dict] = []

    def _gen(
        prompt: str,
        *,
        base_url: str,
        model: str,
        max_tokens: int,
        seed: int,
        thinking: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> dict:
        calls.append(
            {
                "prompt": prompt,
                "base_url": base_url,
                "model": model,
                "max_tokens": max_tokens,
                "seed": seed,
                "thinking": thinking,
                "temperature": temperature,
                "top_p": top_p,
            }
        )
        if mapping:
            for key, resp in mapping.items():
                if key in prompt:
                    return dict(resp)
        return {
            "content": "```python\nprint(int(input()) * 2)\n```",
            "reasoning": f"Double the integer input (seed={seed}).",
            "prompt_tokens": 40,
            "completion_tokens": 25,
            "reasoning_tokens": 12,
            "elapsed_s": 0.15,
            "truncated": False,
            "empty": False,
        }

    return _gen, calls


def test_load_local_taco_supports_f1a_raw_and_tarefas_formats(tmp_path: Path) -> None:
    raw_tests = json.dumps({"inputs": ["1\n", "2\n"], "outputs": ["2\n", "4\n"]})
    taco_file = _write_jsonl(
        tmp_path / "taco.jsonl",
        [
            {"task_id": "taco/10", "source_idx": 10, "problem": "Read x, print 2*x.", "tests": _make_io_tests(5)},
            {"id": "raw_20", "problem": "Raw DeepCoder format.", "tests": raw_tests},
            {"task_id": "custom/30", "prompt": "CUSTOM_VERBATIM_PROMPT", "tests": _make_io_tests(5)},
        ],
    )
    tasks = load_local_taco(taco_file)
    assert [t["task_id"] for t in tasks] == ["taco/10", "raw_20", "custom/30"]
    assert "### Question:" in tasks[0]["prompt"]
    assert len(tasks[1]["tests"]) == 2
    assert tasks[2]["prompt"] == "CUSTOM_VERBATIM_PROMPT"


def test_filter_tasks_anti_leakage_multi_answer_and_exclude_ids(tmp_path: Path) -> None:
    leaked_statement = (
        "Given an array of n positive integers find the maximum sum of any contiguous "
        "subarray whose length is strictly greater than k and print the result modulo ten"
    )
    ref_file = _write_jsonl(tmp_path / "bench_ref.jsonl", [{"task_id": "lcb/1", "question_content": leaked_statement}])
    excl_file = tmp_path / "exclude.txt"
    excl_file.write_text("# ids a ignorar\ntaco/excluded\n", encoding="utf-8")

    tasks = [
        {"task_id": "taco/ok", "problem": "Read integer n and print n times two.", "prompt": "P1", "tests": _make_io_tests(5), "fn_name": None, "test_code": None},
        {"task_id": "taco/ok", "problem": "Duplicate id.", "prompt": "Pdup", "tests": _make_io_tests(5), "fn_name": None, "test_code": None},
        {"task_id": "taco/excluded", "problem": "Should be excluded by id.", "prompt": "Pex", "tests": _make_io_tests(5), "fn_name": None, "test_code": None},
        {"task_id": "taco/leaked", "problem": leaked_statement + " please.", "prompt": "Plk", "tests": _make_io_tests(5), "fn_name": None, "test_code": None},
        {"task_id": "taco/multi", "problem": "If multiple valid solutions exist, print any of them.", "prompt": "Pma", "tests": _make_io_tests(5), "fn_name": None, "test_code": None},
        {"task_id": "taco/func", "problem": "Implement solve(x).", "prompt": "Pfn", "tests": _make_io_tests(5), "fn_name": "solve", "test_code": None},
        {"task_id": "taco/few", "problem": "Too few tests.", "prompt": "Pfw", "tests": _make_io_tests(2), "fn_name": None, "test_code": None},
    ]

    leakage_texts = load_leakage_texts([ref_file])
    exclude_ids = load_exclude_ids(excl_file)
    kept, dropped = filter_tasks(tasks, min_tests=5, leakage_texts=leakage_texts, exclude_ids=exclude_ids)

    assert [t["task_id"] for t in kept] == ["taco/ok"]
    assert dropped == {
        "duplicate_task_id": 1,
        "excluded_id": 1,
        "leakage": 1,
        "multi_answer": 1,
        "functional": 1,
        "invalid_tests": 1,
    }


def test_shard_tasks_disjoint_and_complete() -> None:
    tasks = [{"task_id": f"taco/{i}"} for i in range(11)]
    shards = [shard_tasks(tasks, idx, 3) for idx in range(3)]
    flattened = [t["task_id"] for s in shards for t in s]
    assert len(flattened) == len(tasks)
    assert set(flattened) == {t["task_id"] for t in tasks}

    with pytest.raises(ValueError):
        shard_tasks(tasks, 3, 3)
    with pytest.raises(ValueError):
        shard_tasks(tasks, 0, 0)


def test_run_rollouts_verifies_in_sandbox_resumes_and_exports_sft(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "taco/pass",
            "problem": "TASK_PASS: Read integer x and print 2*x.",
            "prompt": "TASK_PASS: Read integer x and print 2*x.",
            "tests": _make_io_tests(5),
            "fn_name": None,
            "test_code": None,
            "entry_point": None,
        },
        {
            "task_id": "taco/fail",
            "problem": "TASK_FAIL: Read integer x and print 2*x.",
            "prompt": "TASK_FAIL: Read integer x and print 2*x.",
            "tests": _make_io_tests(5),
            "fn_name": None,
            "test_code": None,
            "entry_point": None,
        },
        {
            "task_id": "taco/trunc",
            "problem": "TASK_TRUNC: Read integer x and print 2*x.",
            "prompt": "TASK_TRUNC: Read integer x and print 2*x.",
            "tests": _make_io_tests(5),
            "fn_name": None,
            "test_code": None,
            "entry_point": None,
        },
    ]

    fake_gen, calls = _fake_generate_factory(
        {
            "TASK_FAIL": {
                "content": "```python\nprint(int(input()) + 1)\n```",
                "reasoning": "Wrong formula.",
                "prompt_tokens": 30,
                "completion_tokens": 18,
                "reasoning_tokens": None,
                "elapsed_s": 0.12,
                "truncated": False,
                "empty": False,
            },
            "TASK_TRUNC": {
                "content": "```python\nprint(int(input()) * 2)\n```",
                "reasoning": "Cut off before finish.",
                "prompt_tokens": 30,
                "completion_tokens": 4096,
                "reasoning_tokens": 4000,
                "elapsed_s": 1.5,
                "truncated": True,
                "empty": False,
            },
        }
    )

    out_path = tmp_path / "rollouts.jsonl"
    sft_path = tmp_path / "sft.jsonl"

    stats1 = run_rollouts(
        tasks,
        output_path=out_path,
        sft_output_path=sft_path,
        base_url="http://127.0.0.1:8080/v1",
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=7,
        max_tokens=4096,
        generate_fn=fake_gen,
    )
    assert stats1["generated"] == 3
    assert stats1["passed"] == 2  # taco/pass and taco/trunc pass sandbox, but taco/trunc is truncated
    assert stats1["failed"] == 1
    assert stats1["truncated"] == 1
    assert stats1["sft_exported"] == 1  # only passed & non-truncated & non-empty

    rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 3
    required = {
        "task_id",
        "benchmark",
        "arm",
        "seed",
        "passed",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "elapsed_s",
        "truncated",
        "empty",
        "model",
        "loops",
        "kv_mode",
        "prompt",
        "content",
        "reasoning",
        "completion",
    }
    for row in rows:
        assert required.issubset(row.keys())
        assert row["benchmark"] == "taco"
        assert row["arm"] == "dory2_L2_last"
        assert row["model"] == "dory"
        assert row["loops"] == 2
        assert row["kv_mode"] == "last_loop"
        assert row["seed"] == 7

    by_id = {r["task_id"]: r for r in rows}
    assert by_id["taco/pass"]["passed"] is True
    assert by_id["taco/fail"]["passed"] is False
    assert by_id["taco/fail"]["reasoning_tokens"] is None

    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sft_rows) == 1
    assert set(sft_rows[0].keys()) == {"task_id", "prompt", "completion"}
    assert sft_rows[0]["task_id"] == "taco/pass"
    assert "<think>" in sft_rows[0]["completion"] and "</think>" in sft_rows[0]["completion"]

    # Simula linha truncada de crash sem '\n' e valida resume sem regenerar tarefas prontas.
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write('{"task_id": "corrupted_partial')

    n_calls_before = len(calls)
    stats2 = run_rollouts(
        tasks,
        output_path=out_path,
        base_url="http://127.0.0.1:8080/v1",
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=7,
        max_tokens=4096,
        resume=True,
        generate_fn=fake_gen,
    )
    assert stats2["generated"] == 0
    assert stats2["skipped"] == 3
    assert len(calls) == n_calls_before


def test_cli_lazy_import_dory2_client_and_sharding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    taco_file = _write_jsonl(
        tmp_path / "taco.jsonl",
        [
            {"task_id": f"taco/{i}", "problem": f"Read x, print 2*x (prob {i}).", "tests": _make_io_tests(5)}
            for i in range(4)
        ],
    )
    fake_gen, calls = _fake_generate_factory()
    fake_mod = types.ModuleType("lib.dory2_client")
    fake_mod.generate = fake_gen  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lib.dory2_client", fake_mod)

    out0 = tmp_path / "shard0.jsonl"
    out1 = tmp_path / "shard1.jsonl"
    sft0 = tmp_path / "sft0.jsonl"

    rc0 = cli.main(
        [
            "--taco-path",
            str(taco_file),
            "--output",
            str(out0),
            "--sft-output",
            str(sft0),
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "dory",
            "--loops",
            "3",
            "--kv-mode",
            "per_loop",
            "--arm",
            "dory2_L3_per",
            "--seed",
            "100",
            "--max-tokens",
            "2048",
            "--shard-index",
            "0",
            "--num-shards",
            "2",
            "--no-thinking",
        ]
    )
    rc1 = cli.main(
        [
            "--taco-path",
            str(taco_file),
            "--output",
            str(out1),
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "dory",
            "--loops",
            "3",
            "--kv-mode",
            "per_loop",
            "--arm",
            "dory2_L3_per",
            "--seed",
            "100",
            "--max-tokens",
            "2048",
            "--shard-index",
            "1",
            "--num-shards",
            "2",
        ]
    )
    assert rc0 == 0 and rc1 == 0

    rows0 = [json.loads(ln) for ln in out0.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows1 = [json.loads(ln) for ln in out1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["task_id"] for r in rows0] == ["taco/0", "taco/2"]
    assert [r["task_id"] for r in rows1] == ["taco/1", "taco/3"]
    assert len(calls) == 4
    assert calls[0]["thinking"] is False
    assert calls[0]["model"] == "dory"
    assert calls[0]["max_tokens"] == 2048
    assert calls[0]["seed"] == 100
    assert calls[0]["temperature"] == 1.0
    assert calls[0]["top_p"] == 0.95

    # Exportação SFT standalone via CLI
    sft_only = tmp_path / "sft_only.jsonl"
    rc_export = cli.main(["--output", str(out0), "--sft-output", str(sft_only), "--export-sft-only"])
    assert rc_export == 0
    assert len(sft_only.read_text(encoding="utf-8").splitlines()) == 2


def test_export_sft_picks_shortest_passing_sample_and_formats_empty_think(tmp_path: Path) -> None:
    rollout_file = _write_jsonl(
        tmp_path / "multi_seed.jsonl",
        [
            {
                "task_id": "taco/1",
                "prompt": "P1",
                "content": "```python\nprint(1)\n```",
                "reasoning": "Very long reasoning trace...",
                "completion": format_sft_completion("Very long reasoning trace...", "```python\nprint(1)\n```"),
                "completion_tokens": 120,
                "passed": True,
                "truncated": False,
                "empty": False,
            },
            {
                "task_id": "taco/1",
                "prompt": "P1",
                "content": "```python\nprint(1)\n```",
                "reasoning": "",
                "completion": format_sft_completion("", "```python\nprint(1)\n```"),
                "completion_tokens": 20,
                "passed": True,
                "truncated": False,
                "empty": False,
            },
        ],
    )
    sft_out = tmp_path / "sft.jsonl"
    n = export_sft_jsonl(rollout_file, sft_out)
    assert n == 1
    row = json.loads(sft_out.read_text(encoding="utf-8").strip())
    assert row["completion"].startswith("<think></think>\n")


def test_invalid_loops_and_kv_mode_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_rollouts([], output_path=tmp_path / "o.jsonl", loops=5)
    with pytest.raises(ValueError):
        run_rollouts([], output_path=tmp_path / "o.jsonl", kv_mode="invalid_mode")
