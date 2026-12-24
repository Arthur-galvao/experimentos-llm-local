"""Testes CPU para `lib.dory2_eval` e `scripts.dory2_eval`."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from lib import dory2_eval
from lib.dory2_eval import (
    REQUIRED_RESULT_FIELDS,
    EvalConfig,
    InfraError,
    ResumeIntegrityError,
    load_tasks,
    run_eval,
    shard_tasks,
)
from scripts import dory2_eval as cli


def _fake_resp(
    content: str,
    *,
    reasoning: str = "pensando...",
    prompt_tokens: int = 40,
    completion_tokens: int = 25,
    reasoning_tokens: int | None = 10,
    elapsed_s: float = 0.12,
    truncated: bool = False,
    empty: bool = False,
) -> dict[str, Any]:
    return {
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "elapsed_s": elapsed_s,
        "truncated": truncated,
        "empty": empty,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_config_validation_and_aliases() -> None:
    cfg = EvalConfig(benchmark="HumanEval_Plus", loops=4, kv_mode="last_loop", shard_index=1, num_shards=3)
    assert cfg.benchmark == "humaneval+"

    with pytest.raises(ValueError):
        EvalConfig(benchmark="desconhecido")
    with pytest.raises(ValueError):
        EvalConfig(benchmark="custom_v4", loops=5)
    with pytest.raises(ValueError):
        EvalConfig(benchmark="custom_v4", loops=0)
    with pytest.raises(ValueError):
        EvalConfig(benchmark="custom_v4", kv_mode="invalid")
    with pytest.raises(ValueError):
        EvalConfig(benchmark="custom_v4", shard_index=2, num_shards=2)
    with pytest.raises(ValueError):
        EvalConfig(benchmark="custom_v4", max_tokens=0)


def test_deterministic_sharding_is_disjoint_and_complete() -> None:
    tasks = [{"task_id": f"t/{i}", "prompt": f"p{i}"} for i in range(17)]
    shards = [shard_tasks(tasks, shard_index=s, num_shards=4) for s in range(4)]

    # Determinístico
    assert shards == [shard_tasks(tasks, shard_index=s, num_shards=4) for s in range(4)]

    # Disjunto e completo
    seen = [t["task_id"] for shard in shards for t in shard]
    assert len(seen) == len(tasks)
    assert set(seen) == {t["task_id"] for t in tasks}

    # Limit aplicado após sharding
    limited = shard_tasks(tasks, shard_index=0, num_shards=4, limit=2)
    assert [t["task_id"] for t in limited] == ["t/0", "t/4"]


def test_custom_v4_sandbox_scoring_and_jsonl_schema(tmp_path: Path) -> None:
    suite = load_tasks("custom_v4")
    assert len(suite) == 126
    sample = suite[:3]

    # Monta uma solução correta apenas para a primeira tarefa (usando a própria lista de casos)
    t0 = sample[0]
    fn0 = t0["entry_point"]
    cases0 = t0["cases"]
    correct_code_0 = (
        "```python\n"
        f"_ANS = {cases0!r}\n"
        f"def {fn0}(*args):\n"
        "    for a, exp in _ANS:\n"
        "        if a == args:\n"
        "            return exp\n"
        "    raise ValueError('unexpected')\n"
        "```"
    )
    wrong_code_1 = f"```python\ndef {sample[1]['entry_point']}(*args):\n    return None\n```"

    calls: list[dict[str, Any]] = []

    def fake_generate(prompt: str, **kwargs: Any) -> dict[str, Any]:
        idx = len(calls)
        calls.append({"prompt": prompt, **kwargs})
        if idx == 0:
            return _fake_resp(correct_code_0, reasoning_tokens=12)
        if idx == 1:
            return _fake_resp(wrong_code_1, reasoning_tokens=None)
        return _fake_resp("", reasoning="", completion_tokens=0, reasoning_tokens=None, empty=True, truncated=True)

    out_path = tmp_path / "custom_v4.jsonl"
    cfg = EvalConfig(
        benchmark="custom_v4",
        arm="k2_last_loop",
        seed=7,
        loops=2,
        kv_mode="last_loop",
        base_url="http://127.0.0.1:8080/v1",
        model="dory",
        max_tokens=2048,
        thinking=False,
        limit=3,
    )
    summary = run_eval(cfg, out_path, tasks=sample, generate_fn=fake_generate)

    assert summary["total"] == 3
    assert summary["passed"] == 1
    assert summary["newly_evaluated"] == 3
    assert summary["resumed"] == 0

    rows = _read_jsonl(out_path)
    assert len(rows) == 3
    for row in rows:
        for field in REQUIRED_RESULT_FIELDS:
            assert field in row
        assert row["benchmark"] == "custom_v4"
        assert row["arm"] == "k2_last_loop"
        assert row["seed"] == 7
        assert row["model"] == "dory"
        assert row["loops"] == 2
        assert row["kv_mode"] == "last_loop"
        assert row["thinking"] is False

    assert rows[0]["passed"] is True
    assert rows[0]["reasoning_tokens"] == 12
    assert rows[1]["passed"] is False
    assert rows[1]["reasoning_tokens"] is None
    assert rows[2]["passed"] is False
    assert rows[2]["empty"] is True
    assert rows[2]["truncated"] is True
    assert rows[2]["error_type"] == "EmptyCode"

    # Verifica assinatura exata passada ao cliente
    assert calls[0]["base_url"] == "http://127.0.0.1:8080/v1"
    assert calls[0]["model"] == "dory"
    assert calls[0]["max_tokens"] == 2048
    assert calls[0]["seed"] == 7
    assert calls[0]["thinking"] is False
    assert calls[0]["temperature"] == 1.0
    assert calls[0]["top_p"] == 0.95


def test_evalplus_differential_grader_base_and_plus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_evalplus = types.ModuleType("evalplus")
    fake_data = types.ModuleType("evalplus.data")

    def fake_get_human_eval_plus() -> dict[str, dict[str, Any]]:
        return {
            "HumanEval/0": {
                "prompt": "def add(a: int, b: int) -> int:\n    '''Return sum.'''\n",
                "canonical_solution": "    return a + b\n",
                "entry_point": "add",
                "base_input": [[1, 2], [0, 0]],
                "plus_input": [[-5, 5], [100, 23]],
                "atol": 0.0,
            },
            "HumanEval/1": {
                "prompt": "def double(x: int) -> int:\n    '''Return 2*x.'''\n",
                "canonical_solution": "    return 2 * x\n",
                "entry_point": "double",
                "base_input": [[2]],
                "plus_input": [[-3]],
                "atol": 0.0,
            },
        }

    fake_data.get_human_eval_plus = fake_get_human_eval_plus  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evalplus", fake_evalplus)
    monkeypatch.setitem(sys.modules, "evalplus.data", fake_data)
    from lib import evals
    evals._EVALPLUS_GT_CACHE.clear()

    def fake_generate(prompt: str, **kwargs: Any) -> dict[str, Any]:
        if "def add(" in prompt:
            return _fake_resp("```python\ndef add(a, b):\n    return a + b\n```")
        # Passa no base_input ([2] -> 4), mas falha no plus_input ([-3] -> 4 != -6)
        return _fake_resp("```python\ndef double(x):\n    return 4\n```")

    out_path = tmp_path / "he_plus.jsonl"
    cfg = EvalConfig(benchmark="humaneval+", arm="ep_test")
    summary = run_eval(cfg, out_path, generate_fn=fake_generate)

    assert summary["total"] == 2
    assert summary["passed"] == 1
    rows = _read_jsonl(out_path)
    assert rows[0]["task_id"] == "HumanEval/0"
    assert rows[0]["passed"] is True
    assert rows[0]["eval_protocol"] == "evalplus_base_plus_v1"
    assert rows[1]["task_id"] == "HumanEval/1"
    assert rows[1]["passed"] is False
    assert "plus" in (rows[1]["error_detail"] or "")


def test_resume_skips_completed_and_repairs_truncated_tail(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "t/0",
            "prompt": "p0",
            "entry_point": "f",
            "test_code": "assert f(2) == 4",
        },
        {
            "task_id": "t/1",
            "prompt": "p1",
            "entry_point": "f",
            "test_code": "assert f(3) == 9",
        },
    ]
    out_path = tmp_path / "resume.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", arm="resume_arm", seed=11, loops=2, kv_mode="per_loop")

    # Execução parcial: só t/0
    calls_1: list[str] = []

    def gen_ok(prompt: str, **kwargs: Any) -> dict[str, Any]:
        calls_1.append(prompt)
        return _fake_resp("```python\ndef f(x):\n    return x * x\n```")

    run_eval(cfg, out_path, tasks=tasks[:1], generate_fn=gen_ok)
    assert len(calls_1) == 1

    # Simula queda no meio da escrita da segunda linha
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write('{"task_id": "t/1", "passed": tr')

    calls_2: list[str] = []

    def gen_resume(prompt: str, **kwargs: Any) -> dict[str, Any]:
        calls_2.append(prompt)
        return _fake_resp("```python\ndef f(x):\n    return x * x\n```")

    summary = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen_resume)
    assert summary["resumed"] == 1
    assert summary["newly_evaluated"] == 1
    assert summary["passed"] == 2
    assert calls_2 == ["p1"]

    rows = _read_jsonl(out_path)
    assert [r["task_id"] for r in rows] == ["t/0", "t/1"]


def test_resume_rejects_midfile_corruption_and_config_mismatch(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / "out.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", arm="a1", loops=2)
    run_eval(
        cfg,
        out_path,
        tasks=tasks,
        generate_fn=lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```"),
    )

    # Incompatibilidade de loops -> ResumeIntegrityError
    cfg_other = EvalConfig(benchmark="custom_v4", arm="a1", loops=4)
    with pytest.raises(ResumeIntegrityError):
        run_eval(
            cfg_other,
            out_path,
            tasks=tasks,
            generate_fn=lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```"),
        )

    # Corrupção no meio do arquivo -> ResumeIntegrityError
    bad_path = tmp_path / "corrupt.jsonl"
    bad_path.write_text('{"broken": \n{"task_id": "t/0"}\n', encoding="utf-8")
    with pytest.raises(ResumeIntegrityError):
        run_eval(
            cfg,
            bad_path,
            tasks=tasks,
            generate_fn=lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```"),
        )


def test_infra_failures_do_not_become_model_errors(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
        {"task_id": "t/1", "prompt": "p1", "entry_point": "f", "test_code": "assert f() == 2"},
    ]
    out_path = tmp_path / "infra.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", arm="infra_test", max_retries=1, retry_backoff_s=0.0)

    attempts = {"p0": 0, "p1": 0}

    def flaky_generate(prompt: str, **kwargs: Any) -> dict[str, Any]:
        attempts[prompt] += 1
        if prompt == "p0":
            # Falha transitória na 1ª tentativa, sucesso na 2ª
            if attempts[prompt] == 1:
                raise ConnectionError("server busy")
            return _fake_resp("```python\ndef f():\n    return 1\n```")
        # Falha persistente em p1
        raise ConnectionError("connection refused")

    with pytest.raises(InfraError):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=flaky_generate)

    assert attempts["p0"] == 2
    assert attempts["p1"] == 2

    # Apenas t/0 (válido) foi gravado; t/1 NÃO virou passed=False!
    rows = _read_jsonl(out_path)
    assert len(rows) == 1
    assert rows[0]["task_id"] == "t/0"
    assert rows[0]["passed"] is True


def test_malformed_client_response_is_infra_error(tmp_path: Path) -> None:
    tasks = [{"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"}]
    out_path = tmp_path / "bad_resp.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0, retry_backoff_s=0.0)

    with pytest.raises(InfraError):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=lambda prompt, **kw: {"content": "x"})

    assert _read_jsonl(out_path) == []


def test_sandbox_oserror_is_infra_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [{"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"}]
    out_path = tmp_path / "sb_err.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0, retry_backoff_s=0.0)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("cannot fork")

    monkeypatch.setattr(dory2_eval, "check_solution", boom)

    with pytest.raises(InfraError):
        run_eval(
            cfg,
            out_path,
            tasks=tasks,
            generate_fn=lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```"),
        )
    assert _read_jsonl(out_path) == []


def test_cli_flags_and_lazy_client_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_path = tmp_path / "cli_out.jsonl"
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps(
            {
                "task_id": "demo/0",
                "prompt": "Return 42",
                "entry_point": "ans",
                "test_code": "assert ans() == 42",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Injeta módulo fake `lib.dory2_client` para testar o import tardio pelo CLI
    fake_client = types.ModuleType("lib.dory2_client")
    received: dict[str, Any] = {}

    def fake_client_generate(prompt: str, **kwargs: Any) -> dict[str, Any]:
        received["prompt"] = prompt
        received.update(kwargs)
        return _fake_resp("```python\ndef ans():\n    return 42\n```")

    fake_client.generate = fake_client_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lib.dory2_client", fake_client)

    rc = cli.main(
        [
            "--benchmark",
            "custom_v4",
            "--arm",
            "cli_arm",
            "--seed",
            "99",
            "--loops",
            "3",
            "--kv-mode",
            "last_loop",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "dory",
            "--max-tokens",
            "1024",
            "--output",
            str(out_path),
            "--no-thinking",
            "--shard-index",
            "0",
            "--num-shards",
            "1",
            "--limit",
            "1",
            "--tasks-file",
            str(tasks_file),
        ]
    )
    assert rc == 0
    assert received["thinking"] is False
    assert received["model"] == "dory"
    assert received["max_tokens"] == 1024
    assert received["seed"] == 99

    rows = _read_jsonl(out_path)
    assert len(rows) == 1
    assert rows[0]["passed"] is True
    assert rows[0]["loops"] == 3
    assert rows[0]["kv_mode"] == "last_loop"


def test_cli_module_help_and_infra_exit_code(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_eval", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in (
        "--shard-index",
        "--num-shards",
        "--limit",
        "--benchmark",
        "--arm",
        "--seed",
        "--loops",
        "--kv-mode",
        "--base-url",
        "--model",
        "--max-tokens",
        "--output",
        "--no-thinking",
    ):
        assert flag in help_proc.stdout

    # Sem lib.dory2_client disponível, CLI deve sair com código 2 (erro de infra)
    rc = cli.main(
        [
            "--benchmark",
            "custom_v4",
            "--limit",
            "1",
            "--output",
            str(tmp_path / "fail.jsonl"),
        ]
    )
    assert rc == 2
    assert not (tmp_path / "fail.jsonl").exists()


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_finish_reason_and_reasoning_absence_are_recorded_without_zero_inference(tmp_path: Path, finish_reason: str) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / f"finish_{finish_reason}.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0)

    resp = _fake_resp("```python\ndef f():\n    return 1\n```", reasoning_tokens=None)
    resp["finish_reason"] = finish_reason
    summary = run_eval(cfg, out_path, tasks=tasks, generate_fn=lambda prompt, **kw: resp)

    row = _read_jsonl(out_path)[0]
    assert row["finish_reason"] == finish_reason
    assert row["reasoning_tokens"] is None
    assert row["reasoning_tokens_reported"] is False
    assert summary["reasoning_tokens_reported"] == 0
    assert summary["reasoning_tokens_missing"] == 1


@pytest.mark.parametrize("finish_reason", ["abort", "error"])
def test_finish_reason_abort_error_is_infra_not_model_result(tmp_path: Path, finish_reason: str) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / f"{finish_reason}.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0, retry_backoff_s=0.0)

    resp = _fake_resp("```python\ndef f():\n    return 1\n```")
    resp["finish_reason"] = finish_reason
    with pytest.raises(InfraError, match="finish_reason"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=lambda prompt, **kw: resp)
    assert _read_jsonl(out_path) == []


def test_extra_meta_persists_checks_resume_and_rejects_reserved_overwrite(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / "meta.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0)
    gen = lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```")
    meta = {
        "host": "PC-01",
        "gguf_sha256": "a" * 64,
        "ctx_size": 4096,
        "gpu_layers": 24,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "git_sha": "abc1234",
        "loops_source": "matrix_server",
        "kv_mode_source": "matrix_server",
    }

    first = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=meta)
    assert first["newly_evaluated"] == 1
    row = _read_jsonl(out_path)[0]
    for key, expected in meta.items():
        assert row[key] == expected

    resumed = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=meta)
    assert resumed["resumed"] == 1 and resumed["newly_evaluated"] == 0
    changed = dict(meta, gpu_layers=28)
    with pytest.raises(ResumeIntegrityError, match="gpu_layers"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=changed)

    omitted_hash = dict(meta)
    del omitted_hash["gguf_sha256"]
    with pytest.raises(ResumeIntegrityError, match="gguf_sha256"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=omitted_hash)

    with pytest.raises(ValueError, match="campos reservados"):
        run_eval(cfg, tmp_path / "bad_meta.jsonl", tasks=tasks, generate_fn=gen, extra_meta={"loops": 4})


def test_cli_restricted_metadata_parser_and_validation(tmp_path: Path) -> None:
    argv = [
        "--benchmark", "custom_v4", "--output", str(tmp_path / "out.jsonl"),
        "--host", "PC-01", "--gguf-sha256", "B" * 64,
        "--ctx-size", "4096", "--gpu-layers", "24",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--git-sha", "ABC1234", "--loops-source", "matrix_server",
        "--kv-mode-source", "matrix_server",
    ]
    args = cli.build_parser().parse_args(argv)
    assert cli._extra_meta_from_args(args) == {
        "host": "PC-01",
        "gguf_sha256": "b" * 64,
        "ctx_size": 4096,
        "gpu_layers": 24,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "git_sha": "abc1234",
        "loops_source": "matrix_server",
        "kv_mode_source": "matrix_server",
    }

    bad_host = cli.build_parser().parse_args([
        "--benchmark", "custom_v4", "--output", "x", "--host", "desktop.local",
    ])
    with pytest.raises(ValueError, match="alias anonimizado"):
        cli._extra_meta_from_args(bad_host)
    bad_hash = cli.build_parser().parse_args([
        "--benchmark", "custom_v4", "--output", "x", "--gguf-sha256", "xyz",
    ])
    with pytest.raises(ValueError, match="64 caracteres"):
        cli._extra_meta_from_args(bad_hash)


def test_manual_jsonl_with_declared_source_resumes_inside_matrix_directory(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / "manual-extra.jsonl"
    (tmp_path / "run.json").write_text(json.dumps({
        "git_sha": "abc1234",
        "gguf_sha256": "a" * 64,
        "context": 4096,
        "gpu_layers": 24,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
    }), encoding="utf-8")
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0)
    gen = lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```")
    manual_meta = {"loops_source": "manual_cli", "kv_mode_source": "manual_cli"}

    first = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=manual_meta)
    assert first["newly_evaluated"] == 1
    resumed = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=manual_meta)
    assert resumed["resumed"] == 1 and resumed["newly_evaluated"] == 0


def test_legacy_matrix_jsonl_uses_manifest_and_rejects_manual_mixture(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / "k2-0000-of-0001.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0)
    gen = lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```")

    first = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen)
    assert first["newly_evaluated"] == 1
    digest = "a" * 64
    (tmp_path / "run.json").write_text(json.dumps({
        "git_sha": "abc1234",
        "gguf_sha256": digest,
        "context": 4096,
        "gpu_layers": 24,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
    }), encoding="utf-8")
    matrix_meta = {
        "git_sha": "abc1234",
        "gguf_sha256": digest,
        "ctx_size": 4096,
        "gpu_layers": 24,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "loops_source": "matrix_server",
        "kv_mode_source": "matrix_server",
    }

    resumed = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=matrix_meta)
    assert resumed["resumed"] == 1 and resumed["newly_evaluated"] == 0

    manual_meta = {**matrix_meta, "loops_source": "manual_cli", "kv_mode_source": "manual_cli"}
    with pytest.raises(ResumeIntegrityError, match="manifesto legado"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=manual_meta)

    omitted_hash = dict(matrix_meta)
    del omitted_hash["gguf_sha256"]
    with pytest.raises(ResumeIntegrityError, match="gguf_sha256"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=omitted_hash)


def test_legacy_manual_jsonl_without_source_fields_can_resume_as_manual_cli(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t/0", "prompt": "p0", "entry_point": "f", "test_code": "assert f() == 1"},
    ]
    out_path = tmp_path / "legacy.jsonl"
    cfg = EvalConfig(benchmark="custom_v4", max_retries=0)
    gen = lambda prompt, **kw: _fake_resp("```python\ndef f():\n    return 1\n```")

    first = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen)
    assert first["newly_evaluated"] == 1
    manual_meta = {"loops_source": "manual_cli", "kv_mode_source": "manual_cli"}
    resumed = run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=manual_meta)
    assert resumed["resumed"] == 1 and resumed["newly_evaluated"] == 0

    matrix_meta = {"loops_source": "matrix_server", "kv_mode_source": "matrix_server"}
    with pytest.raises(ResumeIntegrityError, match="loops_source"):
        run_eval(cfg, out_path, tasks=tasks, generate_fn=gen, extra_meta=matrix_meta)
