"""Testes offline da seleção CUDA/Vulkan no runner de matriz."""

from __future__ import annotations

from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from scripts import dory2_matrix as matrix


def _args(tmp_path, backend: str = "cuda") -> SimpleNamespace:
    gguf = tmp_path / "model.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"gguf")
    return SimpleNamespace(
        output=tmp_path / "out",
        gguf=gguf,
        benchmark="custom_v4",
        taco_path=None,
        limit=None,
        seed=42,
        max_tokens=16,
        context=32,
        samples_per_task=1,
        gpu_layers=1,
        cache_type_k="f16",
        cache_type_v="f16",
        llama_gpu_backend=backend,
        arms=["k2"],
        port=8080,
        server=None,
    )


def test_jobs_passes_vulkan_to_serve_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = []

    def fake_build_serve_command(config):
        captured.append(config)
        return SimpleNamespace(argv=["llama-server"])

    monkeypatch.setattr(matrix, "build_serve_command", fake_build_serve_command)
    list(matrix.jobs(_args(tmp_path, "vulkan"), [(0, 1)]))

    assert captured[0].llama_gpu_backend == "vulkan"
    assert captured[0].build_dir == "build-vulkan"


@pytest.mark.parametrize(
    ("backend", "expected", "removed"),
    [
        ("cuda", "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"),
        ("vulkan", "GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
    ],
)
def test_server_env_selects_exactly_one_gpu_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    expected: str,
    removed: str,
) -> None:
    popen_envs = []

    class FakeProcess:
        def __init__(self, command, env):
            popen_envs.append(dict(env))
            self.returncode = 0
            self._terminated = False

        def poll(self):
            return 0 if self._terminated else None

        def terminate(self):
            self._terminated = True

        def wait(self, timeout=None):
            self._terminated = True
            return 0

        def kill(self):
            self._terminated = True

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "8")
    monkeypatch.setattr(matrix.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(matrix, "list_models", lambda url, timeout=2: ["dory"])

    with matrix.server(["python3"], 0, 5, 3, backend):
        pass

    env = popen_envs[0]
    assert env[expected] == "3"
    assert removed not in env


@pytest.mark.parametrize(
    ("backend", "expected", "build_dir"),
    [
        ("cuda", "CUDA_VISIBLE_DEVICES=0", "build-cuda"),
        ("vulkan", "GGML_VK_VISIBLE_DEVICES=0", "build-vulkan"),
    ],
)
def test_preview_uses_backend_env_and_build_dir(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    expected: str,
    build_dir: str,
) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"gguf")

    matrix.main([
        "--gguf", str(gguf),
        "--output", str(tmp_path / "out"),
        "--llama-gpu-backend", backend,
        "--arms", "k2",
    ])

    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith(f"{expected} ")
    other = "CUDA_VISIBLE_DEVICES" if backend == "vulkan" else "GGML_VK_VISIBLE_DEVICES"
    assert other not in first
    assert build_dir in first


def test_manifest_pins_vulkan_without_changing_default_cuda_schema(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr(matrix, "server", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda *args, **kwargs: "test")
    monkeypatch.setattr(matrix.subprocess, "run", lambda cmd, check: None)

    def run_matrix(backend: str, output) -> None:
        matrix.main([
            "--gguf", str(gguf),
            "--output", str(output),
            "--llama-gpu-backend", backend,
            "--arms", "k2",
            "--run",
        ])

    cuda_output = tmp_path / "cuda-out"
    run_matrix("cuda", cuda_output)
    cuda_manifest = json.loads((cuda_output / "run.json").read_text(encoding="utf-8"))
    assert "llama_gpu_backend" not in cuda_manifest

    vulkan_output = tmp_path / "vulkan-out"
    run_matrix("vulkan", vulkan_output)
    vulkan_manifest = json.loads((vulkan_output / "run.json").read_text(encoding="utf-8"))
    assert vulkan_manifest["llama_gpu_backend"] == "vulkan"
    run_matrix("vulkan", vulkan_output)

    with pytest.raises(ValueError, match="Protocolo diferente"):
        run_matrix("cuda", vulkan_output)
