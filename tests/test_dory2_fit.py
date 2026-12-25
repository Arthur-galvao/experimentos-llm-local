"""Testes offline CPU do planejador/executor de fit Dory2.0 em 8 GB."""

from __future__ import annotations

from dataclasses import replace
import json
import socket
import subprocess
from pathlib import Path

import pytest

from lib.dory2_client import Dory2ClientError
from lib.dory2_fit import (
    ERROR_CONTRACT,
    ERROR_OOM,
    FitConfig,
    base_manifest,
    build_fit_plan,
    classify_failure_text,
    estimate_memory,
    execute_fit,
    parse_ngl_ladder,
    validate_fit_config,
)
import scripts.dory2_fit as fit_cli


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def contract_files(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf-fake")
    server = tmp_path / "bin" / "llama-server"
    server.parent.mkdir()
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    return model, server


def make_config(
    model: Path,
    server: Path,
    *,
    ladder: tuple[int, ...] = (4, 2, 0),
    port: int | None = None,
) -> FitConfig:
    return FitConfig(
        model_path=str(model),
        server=str(server),
        ngl_ladder=ladder,
        port=port or unused_port(),
        startup_timeout=2.0,
        request_timeout=2.0,
        attempt_timeout=5.0,
    )


class FakeProcess:
    next_pid = 43000

    def __init__(self, argv: list[str], stderr, *, exit_text: str | None = None) -> None:
        self.argv = list(argv)
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        if exit_text is not None:
            stderr.write(exit_text.encode("utf-8"))
            stderr.flush()
            self.returncode = 1

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout=None) -> int:
        if self.returncode is None:
            if timeout is not None:
                raise subprocess.TimeoutExpired(self.argv, timeout)
            return -1
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9


class FakePopenFactory:
    def __init__(self, *, oom_ngls: set[int] | None = None, plain_failure_ngls: set[int] | None = None) -> None:
        self.oom_ngls = oom_ngls or set()
        self.plain_failure_ngls = plain_failure_ngls or set()
        self.commands: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.processes: list[FakeProcess] = []

    def __call__(self, argv, **kwargs):
        argv = list(argv)
        ngl = int(argv[argv.index("-ngl") + 1])
        exit_text = None
        if ngl in self.oom_ngls:
            exit_text = "ggml_cuda_compute: GGML_CUDA failed to allocate memory: out of memory"
        elif ngl in self.plain_failure_ngls:
            exit_text = "error: unknown argument --definitely-invalid"
        process = FakeProcess(argv, kwargs["stderr"], exit_text=exit_text)
        self.commands.append(argv)
        self.envs.append(dict(kwargs["env"]))
        self.processes.append(process)
        return process


def gpu_sampler_factory(_gpu: int, _pid: int):
    return (lambda: 1234.5), []


def ram_sampler_factory(_gpu: int, _pid: int):
    return (lambda: 2345.5), []


def ready_models(_base_url: str, **_kwargs) -> list[str]:
    return ["dory"]


def valid_generate(prompt: str, **kwargs):
    assert prompt
    return {
        "content": "ok",
        "reasoning": "",
        "empty": False,
        "error": None,
        "finish_reason": "stop",
    }


def execute_with_doubles(config: FitConfig, popen: FakePopenFactory, **overrides):
    kwargs = {
        "popen_factory": popen,
        "list_models_fn": ready_models,
        "generate_fn": valid_generate,
        "gpu_sampler_factory": gpu_sampler_factory,
        "ram_sampler_factory": ram_sampler_factory,
    }
    kwargs.update(overrides)
    return execute_fit(config, **kwargs)


def test_memory_accounting_matches_8gb_reference() -> None:
    estimate = estimate_memory(ngl=28, ctx_size=4096, loops=2, kv_mode="last_loop")
    assert estimate["physical_layers"] == 52
    assert estimate["kv_slots"] == 6
    assert estimate["kv_mib"] == pytest.approx(96.0)
    assert estimate["gdp_conv_state_mib"] == pytest.approx(29.88, abs=0.02)
    assert estimate["gpu_layers"] == 27
    assert estimate["cpu_layers"] == 25
    assert estimate["estimated_vram_mib"] < 7400


def test_print_only_builds_valid_commands_without_process(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    manifest = base_manifest(config, print_only=True)
    plan = manifest["plan"]

    assert manifest["schema_version"] == "dory2_fit.v1"
    assert manifest["pins"]["model_gguf"]["revision"] == "a08b6fd522cfca5b2a5d63cb075073da944125c9"
    assert manifest["pins"]["llama_cpp"]["commit"] == "c7a2009584dce855eb7dece379010e89f1ceb521"
    assert manifest["pins"]["model_bf16"]["revision"] == "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
    assert manifest["attempts"] == []
    assert [item["ngl"] for item in plan["attempts"]] == [4, 2, 0]
    for item in plan["attempts"]:
        argv = item["argv"]
        assert argv[0] == str(server)
        assert argv[argv.index("-m") + 1] == str(model)
        assert argv[argv.index("--alias") + 1] == "dory"
        assert argv[argv.index("--ctx-size") + 1] == "4096"
        assert argv[argv.index("--parallel") + 1] == "1"
        assert "dory2.num_loops=int:2" in argv[argv.index("--override-kv") + 1]
        assert "dory2.recurrent_kv_cache_mode=str:last_loop" in argv[argv.index("--override-kv") + 1]
    assert any("Print-only" in item or "print-only" in item for item in manifest["limitations"])


def test_custom_ladder_is_strictly_descending(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server, ladder=(8, 8, 0))
    with pytest.raises(ValueError, match="estritamente decrescente"):
        validate_fit_config(config)
    assert parse_ngl_ladder("32,28,24") == (32, 28, 24)
    plan = build_fit_plan(make_config(model, server, ladder=(8, 4, 0)))
    assert [item["ngl"] for item in plan["attempts"]] == [8, 4, 0]


def test_rtx2060s_profile_is_conservative_gguf_partial_offload() -> None:
    config = FitConfig(profile="8gb_rtx2060s")
    assert validate_fit_config(config) == (20, 16, 12, 8)
    plan = build_fit_plan(config)
    assert [item["ngl"] for item in plan["attempts"]] == [20, 16, 12, 8]
    assert all(item["ngl"] > 0 for item in plan["attempts"])
    assert all(item["memory_estimate"]["fits_static_vram_budget"] for item in plan["attempts"])
    assert all(item["memory_estimate"]["fits_static_ram_budget"] for item in plan["attempts"])

    manifest = base_manifest(config, print_only=True)
    assert any("SM80+" in item and "Turing" in item for item in manifest["limitations"])


def test_vulkan_fit_plan_uses_vk_env_and_no_cuda(contract_files) -> None:
    model, server = contract_files
    config = replace(
        make_config(model, server),
        llama_gpu_backend="vulkan",
        build_dir="build-vulkan",
    )
    plan = build_fit_plan(config)

    assert plan["protocol"]["llama_gpu_backend"] == "vulkan"
    for item in plan["attempts"]:
        assert item["env"]["GGML_VK_VISIBLE_DEVICES"] == "0"
        assert "CUDA_VISIBLE_DEVICES" not in item["env"]
        assert "GGML_VK_VISIBLE_DEVICES=0" in item["shell"]
        assert "CUDA_VISIBLE_DEVICES" not in item["shell"]
    manifest = base_manifest(config, print_only=True)
    assert any("Vulkan" in item and "draft/pendente" in item for item in manifest["limitations"])

    bad = replace(make_config(model, server), llama_gpu_backend="metal")
    with pytest.raises(ValueError, match="llama_gpu_backend"):
        validate_fit_config(bad)


def test_vulkan_execute_has_no_cuda_env_or_default_nvidia_probe(contract_files) -> None:
    model, server = contract_files
    config = replace(make_config(model, server), llama_gpu_backend="vulkan")
    popen = FakePopenFactory()

    manifest = execute_fit(
        config,
        popen_factory=popen,
        list_models_fn=ready_models,
        generate_fn=valid_generate,
        ram_sampler_factory=ram_sampler_factory,
    )

    assert manifest["status"] == "success"
    assert manifest["attempts"][0]["gpu_peak_mib"] is None
    assert any("sonda NVIDIA" in item for item in manifest["limitations"])
    assert popen.envs
    assert "GGML_VK_VISIBLE_DEVICES" in popen.envs[0]
    assert "CUDA_VISIBLE_DEVICES" not in popen.envs[0]


def test_cli_vulkan_defaults_build_dir_and_preserves_cuda_default(contract_files) -> None:
    model, server = contract_files
    parser = fit_cli.build_parser()
    args = parser.parse_args(
        [
            "--model-path",
            str(model),
            "--server",
            str(server),
            "--llama-gpu-backend",
            "vulkan",
        ]
    )
    config = fit_cli.config_from_args(args)
    assert config.llama_gpu_backend == "vulkan"
    assert config.build_dir == "build-vulkan"

    cuda_args = parser.parse_args(["--model-path", str(model), "--server", str(server)])
    cuda_config = fit_cli.config_from_args(cuda_args)
    assert cuda_config.llama_gpu_backend == "cuda"
    assert cuda_config.build_dir == "build-cuda"


def test_oom_fallback_reduces_ngl_preserves_protocol_and_records_peaks(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory(oom_ngls={4})
    generated: list[dict] = []

    def generate_and_record(prompt: str, **kwargs):
        generated.append(kwargs)
        return valid_generate(prompt, **kwargs)

    manifest = execute_with_doubles(config, popen, generate_fn=generate_and_record)

    assert manifest["status"] == "success"
    assert [attempt["ngl"] for attempt in manifest["attempts"]] == [4, 2]
    first, second = manifest["attempts"]
    assert first["status"] == "failed"
    assert first["error_class"] == ERROR_OOM
    assert second["status"] == "success"
    assert second["readiness_ok"] is True
    assert second["probe_ok"] is True
    assert second["gpu_peak_mib"] == pytest.approx(1234.5)
    assert second["ram_peak_mib"] == pytest.approx(2345.5)
    assert second["probe_elapsed_s"] is not None
    assert manifest["selected"]["ngl"] == 2
    assert len(generated) == 1
    assert generated[0]["model"] == "dory"
    assert generated[0]["max_tokens"] == 64
    assert generated[0]["seed"] == 42
    assert generated[0]["thinking"] is False
    assert "num_loops" not in generated[0]

    assert len(popen.commands) == 2
    stable_flags = ("-m", "--alias", "--ctx-size", "--parallel", "--override-kv")
    for flag in stable_flags:
        first_value = popen.commands[0][popen.commands[0].index(flag) + 1]
        second_value = popen.commands[1][popen.commands[1].index(flag) + 1]
        assert first_value == second_value
    assert popen.commands[0][popen.commands[0].index("-ngl") + 1] == "4"
    assert popen.commands[1][popen.commands[1].index("-ngl") + 1] == "2"
    assert all(env["CUDA_VISIBLE_DEVICES"] == "0" for env in popen.envs)
    assert popen.processes[1].terminated
    assert not any(process.killed for process in popen.processes)


def test_contract_error_missing_gguf_does_not_fallback(contract_files, tmp_path: Path) -> None:
    _model, server = contract_files
    missing = tmp_path / "missing.gguf"
    config = make_config(missing, server)
    popen = FakePopenFactory()

    manifest = execute_with_doubles(config, popen)

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert "GGUF inexistente" in manifest["attempts"][0]["error_detail"]
    assert popen.commands == []


def test_contract_error_occupied_port_does_not_fallback(contract_files) -> None:
    model, server = contract_files
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = int(listener.getsockname()[1])
        config = make_config(model, server, port=port)
        popen = FakePopenFactory()
        manifest = execute_with_doubles(config, popen)

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert "Porta" in manifest["attempts"][0]["error_detail"]
    assert popen.commands == []


def test_contract_error_wrong_alias_does_not_fallback(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory()

    manifest = execute_with_doubles(config, popen, list_models_fn=lambda *_a, **_kw: ["other"])

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert "sem alias" in manifest["attempts"][0]["error_detail"]
    assert len(popen.commands) == 1
    assert popen.processes[0].terminated


def test_plain_exit_or_invalid_flag_is_contract_not_oom(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory(plain_failure_ngls={4})

    manifest = execute_with_doubles(config, popen)

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert classify_failure_text("unknown argument --x") == ERROR_CONTRACT
    assert classify_failure_text("CUDA error out of memory") == ERROR_OOM


def test_empty_probe_response_is_contract_and_does_not_fallback(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory()

    def empty_generate(prompt: str, **kwargs):
        return {"content": "", "empty": True, "error": None}

    manifest = execute_with_doubles(config, popen, generate_fn=empty_generate)

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert manifest["attempts"][0]["readiness_ok"] is True
    assert manifest["attempts"][0]["probe_ok"] is False
    assert popen.processes[0].terminated


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


def test_timeout_kills_only_owned_child_and_is_contract_without_oom(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory()
    clock = FakeClock()

    def never_ready(_base_url: str, **_kwargs):
        raise Dory2ClientError("connection refused")

    manifest = execute_with_doubles(
        config,
        popen,
        list_models_fn=never_ready,
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
    )

    assert manifest["status"] == "contract_error"
    assert len(manifest["attempts"]) == 1
    assert manifest["attempts"][0]["status"] == "timeout"
    assert manifest["attempts"][0]["error_class"] == ERROR_CONTRACT
    assert popen.processes[0].terminated
    assert not popen.processes[0].killed


def test_missing_nvidia_smi_degrades_with_null_gpu_peak(contract_files) -> None:
    model, server = contract_files
    config = make_config(model, server)
    popen = FakePopenFactory()

    def no_gpu_sampler(_gpu: int, _pid: int):
        return None, ["nvidia-smi não encontrado: gpu_peak_mib será null."]

    manifest = execute_with_doubles(config, popen, gpu_sampler_factory=no_gpu_sampler)

    assert manifest["status"] == "success"
    assert manifest["attempts"][0]["gpu_peak_mib"] is None
    assert manifest["attempts"][0]["ram_peak_mib"] == pytest.approx(2345.5)
    assert any("nvidia-smi" in item for item in manifest["limitations"])


def test_print_only_never_calls_popen(monkeypatch, contract_files) -> None:
    model, server = contract_files

    def forbidden_popen(*_args, **_kwargs):
        raise AssertionError("print-only não pode criar processo")

    monkeypatch.setattr(subprocess, "Popen", forbidden_popen)
    manifest = base_manifest(make_config(model, server), print_only=True)
    assert manifest["attempts"] == []
    assert manifest["selected"] is None


def test_cli_print_only_json_and_manifest(contract_files, tmp_path: Path, capsys) -> None:
    model, server = contract_files
    output = tmp_path / "fit-manifest.json"
    rc = fit_cli.main(
        [
            "--model-path",
            str(model),
            "--server",
            str(server),
            "--ngl-ladder",
            "4,2,0",
            "--json",
            "--manifest",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    written = json.loads(output.read_text(encoding="utf-8"))

    assert rc == 0
    assert payload["schema_version"] == "dory2_fit.v1"
    assert payload["attempts"] == []
    assert written == payload
    assert [item["ngl"] for item in payload["plan"]["attempts"]] == [4, 2, 0]


def test_cli_execute_uses_injected_double(monkeypatch, contract_files, capsys) -> None:
    model, server = contract_files
    seen = {}

    def fake_execute(config):
        seen["config"] = config
        return {
            "status": "success",
            "attempts": [
                {
                    "ngl": 4,
                    "status": "success",
                    "error_class": None,
                    "gpu_peak_mib": 1,
                    "ram_peak_mib": 2,
                }
            ],
            "selected": {"ngl": 4, "shell": "fake-server -m model"},
            "limitations": [],
        }

    monkeypatch.setattr(fit_cli, "execute_fit", fake_execute)
    rc = fit_cli.main(
        [
            "--model-path",
            str(model),
            "--server",
            str(server),
            "--ngl-ladder",
            "4,2,0",
            "--execute",
        ]
    )
    captured = capsys.readouterr()

    assert rc == 0
    assert seen["config"].model_path == str(model)
    assert "Comando selecionado" in captured.out


def test_cli_invalid_execute_status_is_nonzero(monkeypatch, contract_files) -> None:
    model, server = contract_files

    def fake_execute(_config):
        return {"status": "contract_error", "attempts": [], "selected": None, "limitations": []}

    monkeypatch.setattr(fit_cli, "execute_fit", fake_execute)
    rc = fit_cli.main(["--model-path", str(model), "--server", str(server), "--execute"])
    assert rc == 2
