"""Testes unitários e de integração em CPU para `lib.dory2_rollout` e `scripts.dory2_rollout`."""

from __future__ import annotations

import ast
import json
import os
import sys
import types
from pathlib import Path

import pytest

from lib import dory2_rollout as mod
from lib.dory2_rollout import (
    RolloutIntegrityError,
    SandboxInfraError,
    export_sft_jsonl,
    filter_tasks,
    format_sft_completion,
    load_exclude_ids,
    load_leakage_texts,
    load_local_taco,
    run_rollouts,
    shard_tasks,
)
from lib.sandbox import SandboxResult
from scripts import dory2_rollout as cli


def _make_io_tests(n: int = 5) -> list[dict[str, str]]:
    return [{"input": f"{i}\n", "output": f"{i * 2}\n"} for i in range(1, n + 1)]


def _make_task(tid: str = "taco/1", problem: str = "Read integer x and print 2*x.", tests: list[dict[str, str]] | None = None) -> dict:
    return {
        "task_id": tid,
        "problem": problem,
        "prompt": problem,
        "tests": tests if tests is not None else _make_io_tests(5),
        "fn_name": None,
        "test_code": None,
        "entry_point": None,
    }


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
        _make_task("taco/ok", "Read integer n and print n times two."),
        _make_task("taco/ok", "Duplicate id."),
        _make_task("taco/excluded", "Should be excluded by id."),
        _make_task("taco/leaked", leaked_statement + " please."),
        _make_task("taco/multi", "If multiple valid solutions exist, print any of them."),
        {**_make_task("taco/func", "Implement solve(x)."), "fn_name": "solve"},
        _make_task("taco/few", "Too few tests.", tests=_make_io_tests(2)),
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


def test_run_rollouts_verifies_in_sandbox_fsyncs_and_exports_sft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [
        _make_task("taco/pass", "TASK_PASS: Read integer x and print 2*x."),
        _make_task("taco/fail", "TASK_FAIL: Read integer x and print 2*x."),
        _make_task("taco/trunc", "TASK_TRUNC: Read integer x and print 2*x."),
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

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)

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
    assert stats1["passed"] == 2
    assert stats1["failed"] == 1
    assert stats1["truncated"] == 1
    assert stats1["sft_exported"] == 1
    assert len(fsync_calls) >= 4  # 3 registros + 1 arquivo SFT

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
        "max_tokens",
        "tests_sha256",
        "prompt",
        "content",
        "reasoning",
        "completion",
    }
    for row in rows:
        assert required.issubset(row.keys())
        assert row["max_tokens"] == 4096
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

    # Retomada limpa não regera nada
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
    assert stats2["recovered_last"] is False
    assert len(calls) == n_calls_before


def test_resume_recovers_only_interrupted_last_record_safely(tmp_path: Path) -> None:
    tasks = [_make_task("taco/0", "P0"), _make_task("taco/1", "P1")]
    fake_gen, calls = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"

    run_rollouts(
        tasks[:1],
        output_path=out_path,
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=42,
        max_tokens=2048,
        generate_fn=fake_gen,
    )
    # Simula queda de energia no meio da gravação do segundo registro (sem '\n')
    with out_path.open("ab") as fb:
        fb.write(b'{"task_id": "taco/1", "seed": 42, "partial')

    stats = run_rollouts(
        tasks,
        output_path=out_path,
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=42,
        max_tokens=2048,
        resume=True,
        generate_fn=fake_gen,
    )
    assert stats["recovered_last"] is True
    assert stats["skipped"] == 1
    assert stats["generated"] == 1
    assert len(calls) == 2

    rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in rows] == ["taco/0", "taco/1"]


def test_resume_refuses_corrupted_lines_and_duplicates(tmp_path: Path) -> None:
    tasks = [_make_task("taco/0", "P0"), _make_task("taco/1", "P1")]
    fake_gen, _ = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"

    run_rollouts(
        tasks,
        output_path=out_path,
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=42,
        max_tokens=2048,
        generate_fn=fake_gen,
    )
    valid_lines = out_path.read_text(encoding="utf-8").splitlines(keepends=True)

    # 1. Linha corrompida no meio do arquivo
    mid_corrupt = tmp_path / "mid_corrupt.jsonl"
    mid_corrupt.write_text(valid_lines[0] + "{not valid json\n" + valid_lines[1], encoding="utf-8")
    with pytest.raises(RolloutIntegrityError, match="corrompido"):
        run_rollouts(tasks, output_path=mid_corrupt, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)

    # 2. Linha completa (com '\n') corrompida no final do arquivo
    eof_corrupt = tmp_path / "eof_corrupt.jsonl"
    eof_corrupt.write_text(valid_lines[0] + "{broken_complete_line\n", encoding="utf-8")
    with pytest.raises(RolloutIntegrityError, match="corrompido"):
        run_rollouts(tasks, output_path=eof_corrupt, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)

    # 3. Registro duplicado (task_id, seed)
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(valid_lines[0] + valid_lines[0], encoding="utf-8")
    with pytest.raises(RolloutIntegrityError, match="duplicado"):
        run_rollouts(tasks, output_path=dup_path, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)

    # 4. export_sft_jsonl também recusa corrupção
    with pytest.raises(RolloutIntegrityError):
        export_sft_jsonl(mid_corrupt, tmp_path / "sft.jsonl")


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"model": "other-model"},
        {"arm": "other_arm"},
        {"seed": 999},
        {"loops": 4},
        {"kv_mode": "per_loop"},
        {"max_tokens": 1024},
        {"temperature": 0.7},
        {"top_p": 0.9},
        {"thinking": False},
        {"shard_index": 1, "num_shards": 2},
    ],
)
def test_resume_refuses_incompatible_run_metadata(tmp_path: Path, override_kwargs: dict) -> None:
    tasks = [_make_task("taco/0", "P0"), _make_task("taco/1", "P1")]
    fake_gen, _ = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"

    base_kwargs = dict(
        output_path=out_path,
        model="dory",
        loops=2,
        kv_mode="last_loop",
        arm="dory2_L2_last",
        seed=42,
        max_tokens=2048,
        temperature=1.0,
        top_p=0.95,
        thinking=True,
        shard_index=0,
        num_shards=1,
        generate_fn=fake_gen,
    )
    run_rollouts(tasks, **base_kwargs)

    mutated = {**base_kwargs, **override_kwargs}
    with pytest.raises(RolloutIntegrityError):
        run_rollouts(tasks, **mutated)


def test_resume_refuses_prompt_and_tests_mismatch(tmp_path: Path) -> None:
    tasks = [_make_task("taco/0", "Prompt original")]
    fake_gen, _ = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"

    run_rollouts(tasks, output_path=out_path, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)

    # Prompt alterado
    changed_prompt = [_make_task("taco/0", "Prompt ALTERADO")]
    with pytest.raises(RolloutIntegrityError, match="prompt incompatível"):
        run_rollouts(changed_prompt, output_path=out_path, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)

    # Testes alterados
    alt_tests = [{"input": f"{i}\n", "output": f"{i * 3}\n"} for i in range(1, 6)]
    changed_tests = [_make_task("taco/0", "Prompt original", tests=alt_tests)]
    with pytest.raises(RolloutIntegrityError, match="testes incompatíveis"):
        run_rollouts(changed_tests, output_path=out_path, arm="dory2_L2_last", max_tokens=2048, generate_fn=fake_gen)


def test_sandbox_infra_failures_raise_without_recording_false_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [_make_task("taco/0", "P0")]
    fake_gen, _ = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"

    # 1. Exceção de infraestrutura (ex.: OSError ao criar subprocesso)
    def _raise_oserror(*args, **kwargs):
        raise OSError("cannot fork subprocess")

    monkeypatch.setattr(mod, "check_solution", _raise_oserror)
    with pytest.raises(SandboxInfraError, match="cannot fork"):
        run_rollouts(tasks, output_path=out_path, generate_fn=fake_gen)
    assert out_path.read_text(encoding="utf-8") == ""

    # 2. SandboxResult com error_type de infraestrutura
    def _return_infra(*args, **kwargs):
        return SandboxResult(False, False, False, 1, "", "runner crash", 0.0, "InfraError")

    monkeypatch.setattr(mod, "check_solution", _return_infra)
    with pytest.raises(SandboxInfraError, match="InfraError"):
        run_rollouts(tasks, output_path=out_path, generate_fn=fake_gen)
    assert out_path.read_text(encoding="utf-8") == ""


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
    assert row["completion"].startswith("<think></think>")


def test_format_sft_completion_matches_official_template() -> None:
    assert format_sft_completion("passo 1", "print(42)") == "<think>\npasso 1</think>print(42)"
    assert format_sft_completion("", "print(42)") == "<think></think>print(42)"
    assert format_sft_completion("  passo 1\n", "\nprint(42)") == "<think>\n  passo 1\n</think>\nprint(42)"


def _export_row(task_id: str, prompt: str, tokens: int = 20, **overrides) -> dict:
    row = {
        "task_id": task_id,
        "prompt": prompt,
        "content": "print(42)",
        "reasoning": "step",
        "completion_tokens": tokens,
        "passed": True,
        "truncated": False,
        "empty": False,
    }
    row.update(overrides)
    return row


def test_export_sft_rejects_residual_tags_special_tokens_and_dedups_prompts(tmp_path: Path) -> None:
    duplicate_prompt = "Resolva este problema exatamente igual para teste de deduplicação."
    rollout_file = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            _export_row("clean/expensive", duplicate_prompt, tokens=80),
            _export_row("clean/cheap", "  resolva   este problema exatamente igual para teste de deduplicação. ", tokens=30),
            _export_row("bad/think", "Prompt limpo 1.", reasoning="vazou </think>"),
            _export_row("bad/special", "Prompt limpo 2.", content="print(42)<|im_end|>"),
            _export_row(
                "bad/mismatch",
                "Prompt limpo 3.",
                completion="<think>\nstep\n</think>\nprint(42)",
            ),
        ],
    )
    sft_out = tmp_path / "sft.jsonl"
    assert export_sft_jsonl(rollout_file, sft_out) == 1
    rows = [json.loads(ln) for ln in sft_out.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in rows] == ["clean/cheap"]
    assert rows[0]["completion"] == "<think>\nstep</think>print(42)"


def test_export_sft_only_respects_holdout_exclude_ids_and_leakage_refs(tmp_path: Path) -> None:
    leaked_prompt = (
        "Given a directed weighted graph with exactly thirteen or more distinct words "
        "find the shortest path cost modulo one billion plus seven"
    )
    rows = [
        _export_row("holdout/id", "Prompt bloqueado por holdout."),
        _export_row("excluded/id", "Prompt bloqueado por exclude ids."),
        _export_row("leak/id", leaked_prompt),
        _export_row("clean/id", "Prompt completamente independente e seguro."),
    ]
    rollout_file = _write_jsonl(tmp_path / "rollouts.jsonl", rows)
    holdout = tmp_path / "holdout.txt"
    holdout.write_text("holdout/id\n", encoding="utf-8")
    exclude = tmp_path / "exclude.txt"
    exclude.write_text("excluded/id\n", encoding="utf-8")
    leakage_ref = _write_jsonl(tmp_path / "leakage.jsonl", [{"task_id": "bench/1", "problem": leaked_prompt}])
    sft_out = tmp_path / "sft.jsonl"

    rc = cli.main([
        "--output", str(rollout_file),
        "--sft-output", str(sft_out),
        "--export-sft-only",
        "--sft-holdout", str(holdout),
        "--exclude-ids", str(exclude),
        "--leakage-ref", str(leakage_ref),
    ])
    assert rc == 0
    exported = [json.loads(ln) for ln in sft_out.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in exported] == ["clean/id"]


def test_script_complies_with_test_critical_ast_guard() -> None:
    """Garante conformidade de `scripts/dory2_rollout.py` com a regra AST de `tests/test_critical.py`."""
    sf = Path(__file__).resolve().parent.parent / "scripts" / "dory2_rollout.py"
    tree = ast.parse(sf.read_text(encoding="utf-8"), filename=str(sf))
    has_main_def = False
    has_main_guard = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            has_main_def = True
        elif isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            assert "__name__" in test_src and "__main__" in test_src, f"If de topo proibido: {test_src}"
            has_main_guard = True
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            raise AssertionError(f"Código solto no nível de módulo: {ast.dump(node)}")
    assert has_main_def and has_main_guard


def test_rollout_provenance_written_and_resume_rejects_presence_mismatch(tmp_path: Path) -> None:
    tasks = [_make_task("taco/prov", "P provenance")]
    fake_gen, _ = _fake_generate_factory()
    out_path = tmp_path / "rollouts.jsonl"
    provenance = dict(
        base_model_id="base/dory2",
        base_model_revision="rev1",
        policy_version="policy-v1",
        adapter_id="base",
        adapter_revision="none",
        quantization="none",
        tokenizer_id="tokenizer/x",
        tokenizer_revision="tokrev",
    )
    run_rollouts(tasks, output_path=out_path, max_tokens=2048, generate_fn=fake_gen, **provenance)
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    for key, value in provenance.items():
        assert row[key] == value

    # Mesma proveniência retoma sem regerar.
    stats = run_rollouts(tasks, output_path=out_path, max_tokens=2048, generate_fn=fake_gen, **provenance)
    assert stats["skipped"] == 1 and stats["generated"] == 0

    # Ausente/presente não se mistura na retomada.
    with pytest.raises(RolloutIntegrityError, match="ausente/presente"):
        run_rollouts(tasks, output_path=out_path, max_tokens=2048, generate_fn=fake_gen)

    changed = {**provenance, "quantization": "int4"}
    with pytest.raises(RolloutIntegrityError, match="proveniência incompatível"):
        run_rollouts(tasks, output_path=out_path, max_tokens=2048, generate_fn=fake_gen, **changed)


def test_invalid_loops_and_kv_mode_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_rollouts([], output_path=tmp_path / "o.jsonl", loops=5)
    with pytest.raises(ValueError):
        run_rollouts([], output_path=tmp_path / "o.jsonl", kv_mode="invalid_mode")
