"""Contratos entre inventário, matriz, avaliação, TACO e treino."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import socket

import pytest

from lib.dory2_completion import format_dory2_completion, parse_dory2_completion
from lib.dory2_data import BuildConfig, build_sft_dataset
from lib.dory2_grpo import build_grpo_dataset
from lib.dory2_eval import EvalConfig, run_eval
from lib.dory2_rollout import format_sft_completion, load_local_taco, run_rollouts
from lib.dory2_train import Dory2TrainConfig, run_training
from scripts import dory2_matrix as matrix
from scripts import dory2_prepare as prepare
from scripts.dory2_rollout import build_parser


def test_completion_format_is_unified_across_rollout_data_and_grpo():
    reasoning = "some a solucao"
    content = "print(42)"
    expected = "<think>\nsome a solucao</think>print(42)"
    assert format_sft_completion(reasoning, content) == expected
    assert format_dory2_completion(reasoning, content) == expected
    assert parse_dory2_completion(expected) == (reasoning, content)

    rows = []
    for seed, passed in ((1, True), (2, False)):
        rows.append({
            "task_id": "taco/shared", "seed": seed, "passed": passed, "empty": False,
            "truncated": False, "completion_tokens": 20, "loops": 2,
            "prompt": "Resolva.", "reasoning": reasoning, "content": content,
        })
    examples, _ = build_grpo_dataset(rows)
    assert {ex["completion"] for ex in examples} == {expected}


def test_matrix_fleet_resume_and_taco_flags(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    rows = [
        {"host": "pc", "gpu_index": i % 2, "shard_index": i, "num_shards": 4}
        for i in range(4)
    ]
    plan.write_text(json.dumps({"assignments": rows}), encoding="utf-8")
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    tasks = tmp_path / "taco.jsonl"
    tasks.write_bytes(b"sample")
    commands = []
    monkeypatch.setattr(matrix, "server", lambda *args: nullcontext())
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda *a, **kw: "test")
    monkeypatch.setattr(matrix.subprocess, "run", lambda cmd, check: commands.append(cmd))
    args = [
        "--gguf", str(weights), "--plan", str(plan), "--host", "pc", "--gpu", "1",
        "--benchmark", "taco", "--taco-path", str(tasks), "--output", str(tmp_path / "run"),
        "--arms", "k2-direct", "--samples-per-task", "3", "--run",
    ]
    matrix.main(args)
    parsed = [build_parser().parse_args(cmd[3:]) for cmd in commands]
    assert [cfg.shard_index for cfg in parsed] == [1, 3]
    assert all(cfg.samples_per_task == 3 and not cfg.thinking for cfg in parsed)
    assert all("--gguf-sha256" not in cmd and "--loops-source" not in cmd for cmd in commands)
    tasks.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Protocolo"):
        matrix.main(args)
    rows[0]["shard_index"] = 1
    plan.write_text(json.dumps({"assignments": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="repetidos"):
        matrix.shards_for(plan, "pc")


def test_matrix_kv_cache_defaults_and_suffixes(tmp_path, capsys):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    base_args = [
        "--gguf", str(weights), "--arms", "k4-last", "--output", str(tmp_path / "run"),
    ]
    matrix.main(base_args)
    default_out = capsys.readouterr().out
    assert "--cache-type-k f16" in default_out
    assert "--cache-type-v f16" in default_out
    assert "--arm k4-last " in default_out
    assert "k4-last-0000-of-0001.jsonl" in default_out
    assert "k4-last-kv" not in default_out

    matrix.main([*base_args, "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
    q8_out = capsys.readouterr().out
    assert "--cache-type-k q8_0" in q8_out
    assert "--cache-type-v q8_0" in q8_out
    assert "--arm k4-last-kv-q8_0 " in q8_out
    assert "k4-last-kv-q8_0-0000-of-0001.jsonl" in q8_out

    matrix.main([*base_args, "--cache-type-k", "q8_0", "--cache-type-v", "q4_0"])
    mixed_out = capsys.readouterr().out
    assert "--arm k4-last-kv-q8_0-q4_0 " in mixed_out
    assert "k4-last-kv-q8_0-q4_0-0000-of-0001.jsonl" in mixed_out

    assert matrix.kv_arm_id("k4-last") == "k4-last"
    assert matrix.kv_arm_id("k4-last", "q8_0", "q8_0") == "k4-last-kv-q8_0"
    assert matrix.kv_arm_id("k4-last", "q8_0", "q4_0") == "k4-last-kv-q8_0-q4_0"


def test_matrix_kv_cache_manifest_and_resume_guard(tmp_path, monkeypatch):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "assignments": [{"host": "PC-01", "gpu_index": 0, "shard_index": 0, "num_shards": 1}],
    }), encoding="utf-8")
    commands = []
    launches = []

    def fake_server(command, *args):
        launches.append(command)
        return nullcontext()

    monkeypatch.setattr(matrix, "server", fake_server)
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda *a, **kw: "test")
    monkeypatch.setattr(matrix.subprocess, "run", lambda cmd, check: commands.append(cmd))
    base_args = [
        "--gguf", str(weights), "--arms", "k2", "--output", str(tmp_path / "run"),
        "--plan", str(plan), "--host", "PC-01", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--run",
    ]
    matrix.main(base_args)
    manifest = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert manifest["cache_type_k"] == "q8_0"
    assert manifest["cache_type_v"] == "q8_0"
    assert manifest["host"] == "PC-01"
    launch = launches[0]
    assert launch[launch.index("--cache-type-k") + 1] == "q8_0"
    assert launch[launch.index("--cache-type-v") + 1] == "q8_0"

    matrix.main(base_args)
    changed_args = base_args.copy()
    changed_args[changed_args.index("q8_0")] = "f16"
    with pytest.raises(ValueError, match="Protocolo diferente"):
        matrix.main(changed_args)


def test_matrix_passes_manifest_telemetry_to_eval_commands(tmp_path, capsys):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "num_shards": 1,
        "assignments": [{"host": "PC-01", "gpu_index": 0, "shard_index": 0, "num_shards": 1}],
    }), encoding="utf-8")

    matrix.main([
        "--gguf", str(weights), "--plan", str(plan), "--host", "PC-01",
        "--arms", "k2-last", "--output", str(tmp_path / "run"),
        "--gpu-layers", "24", "--context", "4096", "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
    ])
    out = capsys.readouterr().out
    digest = hashlib.sha256(b"model").hexdigest()
    assert f"--gguf-sha256 {digest}" in out
    assert "--ctx-size 4096" in out
    assert "--gpu-layers 24" in out
    assert "--cache-type-k q8_0" in out
    assert "--cache-type-v q8_0" in out
    assert "--loops-source matrix_server" in out
    assert "--kv-mode-source matrix_server" in out
    eval_lines = [line for line in out.splitlines() if " -m scripts.dory2_eval " in line]
    assert len(eval_lines) == 1
    assert "--host PC-01" in eval_lines[0]
    assert "--git-sha " in eval_lines[0]

    matrix.main(["--gguf", str(weights), "--arms", "k2", "--output", str(tmp_path / "single")])
    single_out = capsys.readouterr().out
    single_eval_lines = [line for line in single_out.splitlines() if " -m scripts.dory2_eval " in line]
    assert len(single_eval_lines) == 1
    assert " --host " not in single_eval_lines[0]
    assert "--loops-source matrix_server" in single_eval_lines[0]

    matrix.main([
        "--gguf", str(weights), "--arms", "k2", "--host", "PC-03",
        "--output", str(tmp_path / "single_host"),
    ])
    host_out = capsys.readouterr().out
    host_eval_lines = [line for line in host_out.splitlines() if " -m scripts.dory2_eval " in line]
    assert len(host_eval_lines) == 1
    assert "--host PC-03" in host_eval_lines[0]


def test_matrix_rejects_hostname_instead_of_inventory_alias(tmp_path):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    with pytest.raises(SystemExit):
        matrix.main([
            "--gguf", str(weights), "--host", "desktop.local", "--output", str(tmp_path / "run"),
        ])


def test_matrix_print_only_allows_planned_gguf_path_before_download(tmp_path, capsys):
    missing = tmp_path / "planned.gguf"
    matrix.main(["--gguf", str(missing), "--arms", "k2", "--output", str(tmp_path / "run")])
    captured = capsys.readouterr()
    assert "llama-server" in captured.out
    assert "scripts.dory2_eval" in captured.out
    assert "--gguf-sha256" not in captured.out
    assert "--loops-source matrix_server" in captured.out
    assert "prévia sem --gguf-sha256" in captured.err

    with pytest.raises(SystemExit):
        matrix.main(["--gguf", str(missing), "--output", str(tmp_path / "run"), "--run"])


def test_matrix_preview_uses_unknown_git_sha_without_repository(tmp_path, capsys, monkeypatch):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")

    def missing_git(*args, **kwargs):
        raise matrix.subprocess.CalledProcessError(128, args[0] if args else ["git"])

    monkeypatch.setattr(matrix.subprocess, "check_output", missing_git)
    assert matrix.current_git_sha(allow_unknown=True) == "unknown"
    matrix.main(["--gguf", str(weights), "--arms", "k2", "--output", str(tmp_path / "preview")])
    captured = capsys.readouterr()
    eval_lines = [line for line in captured.out.splitlines() if " -m scripts.dory2_eval " in line]
    assert len(eval_lines) == 1
    assert "--git-sha" not in eval_lines[0]
    assert "prévia sem --git-sha" in captured.err

    with pytest.raises(matrix.subprocess.CalledProcessError):
        matrix.main(["--gguf", str(weights), "--output", str(tmp_path / "run"), "--run"])


def test_matrix_rejects_invalid_kv_cache_type(tmp_path):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    with pytest.raises(SystemExit):
        matrix.main([
            "--gguf", str(weights), "--output", str(tmp_path / "run"),
            "--cache-type-k", "q6_K",
        ])


def test_matrix_rejects_occupied_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(OSError):
            with matrix.server(["unused"], listener.getsockname()[1], 1, 0):
                pytest.fail("Reutilizou servidor alheio")


def test_matrix_uses_setup_server_binary_by_default(tmp_path, capsys):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"model")
    base_args = [
        "--gguf", str(weights), "--arms", "k1", "--output", str(tmp_path / "run"),
    ]
    matrix.main(base_args)
    out = capsys.readouterr().out
    assert "llama.cpp-dory/build-cuda/bin/llama-server" in out

    matrix.main([*base_args, "--server", "/custom/bin/llama-server"])
    out_override = capsys.readouterr().out
    assert "/custom/bin/llama-server" in out_override


def test_prepare_rollout_sft_resume_and_eval(tmp_path: Path, monkeypatch):
    tests = [{"input": str(i), "output": str(i * 2)} for i in range(5)]
    problems = ["reserved", "A", "B", "B", "C", "D"]
    rows = [{"task_id": str(i), "problem": p, "tests": tests} for i, p in enumerate(problems)]
    monkeypatch.setattr(prepare, "taco_rows", lambda paths: iter(rows))
    monkeypatch.setattr(prepare, "holdouts", lambda lcb: [
        {"benchmark": "custom_v4", "task_id": "holdout", "prompt": "reserved"}
    ])
    folder = tmp_path / "pilot"
    prepare.main(["--out-dir", str(folder)])
    tasks = load_local_taco(folder / "taco.jsonl")
    assert [t["problem"] for t in tasks] == ["A", "B", "C", "D"]

    loops = []

    def generate(prompt, **kwargs):
        loops.append(kwargs["num_loops"])
        return dict(content="print(int(input()) * 2)", reasoning="", prompt_tokens=20,
                    completion_tokens=8, reasoning_tokens=None, elapsed_s=0.1, truncated=False, empty=False)

    output = tmp_path / "rollout.jsonl"
    run_rollouts(tasks, output_path=output, generate_fn=generate, per_request_loops=True,
                 loops=1, shard_index=1, num_shards=2, limit=1)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["task_id"] == "2" and row["passed"]
    run_eval(EvalConfig("lcb_quick", loops=4, per_request_loops=True), tmp_path / "eval.jsonl",
             generate_fn=generate, tasks=[dict(task_id="x", prompt="double", io_examples=tests)])
    assert loops == [1, 4]
    sft = tmp_path / "sft"
    build_sft_dataset(rollout_paths=[output], out_dir=sft, config=BuildConfig(val_ratio=0))
    cfg = Dory2TrainConfig(data_path=str(sft / "train.jsonl"), output_dir=str(tmp_path / "checkpoints"),
                           dry_run=True, max_steps=50, resume="auto")
    assert run_training(cfg)["training"]["steps_executed"] == 1
    assert run_training(cfg)["training"]["steps_executed"] == 0
    train = sft / "train.jsonl"
    train.write_text(train.read_text(encoding="utf-8").replace("print", "repr"), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatíveis"):
        run_training(cfg)
