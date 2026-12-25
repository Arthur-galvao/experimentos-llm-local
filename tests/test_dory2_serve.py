"""Testes CPU para lib/dory2_serve.py e scripts/dory2_serve.py."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import lib.dory2_serve as serve_lib
from lib.dory2_serve import (
    DEFAULT_ALIAS,
    DEFAULT_LLAMA_NGL_8GB,
    DORY2_MAX_CONTEXT,
    LLAMA_CPP_BRANCH,
    LLAMA_CPP_COMMIT,
    LLAMA_CPP_UI_VERSION,
    MODEL_BF16_REPO,
    MODEL_BF16_REV,
    MODEL_GGUF_FILE,
    MODEL_NVFP4_REPO,
    MODEL_NVFP4_REV,
    VLLM_BRANCH,
    VLLM_COMMIT,
    VLLM_PRECOMPILED_WHEEL_COMMIT,
    CommandSpec,
    ServeConfig,
    SetupConfig,
    build_serve_command,
    build_setup_commands,
    collect_hardware_warnings,
    execute_commands,
    get_pins,
    render_shell_script,
    validate_serve_config,
    validate_setup_config,
)
from scripts import dory2_serve as cli


def test_official_pins_present() -> None:
    pins = get_pins()
    assert pins["model_bf16"]["repo"] == MODEL_BF16_REPO
    assert pins["model_bf16"]["revision"] == "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
    assert pins["model_bf16"]["num_hidden_layers"] == 52
    assert pins["model_bf16"]["max_position_embeddings"] == 262144
    assert pins["llama_cpp"]["commit"] == "c7a2009584dce855eb7dece379010e89f1ceb521"
    assert pins["llama_cpp"]["branch"] == LLAMA_CPP_BRANCH
    assert pins["llama_cpp"]["hf_ui_version"] == LLAMA_CPP_UI_VERSION
    assert pins["vllm"]["branch"] == "dory2-rebase-20261103"
    assert (
        pins["vllm"]["precompiled_wheel_commit"]
        == "0b5a44fe08c86883a71223ec2920865ca5c1a227"
    )


def test_setup_llama_cuda_commands() -> None:
    cmds = build_setup_commands(
        SetupConfig(
            backend="llama",
            llama_dir="./llama.cpp-dory",
            cuda_arch="89",
            parallel_jobs=8,
        )
    )
    assert len(cmds) == 5
    assert cmds[0].argv[:4] == ["git", "clone", "--branch", LLAMA_CPP_BRANCH]
    assert "Windows nativo requer WSL2" in cmds[0].description
    assert "llama-server.exe precompilado" in cmds[0].description
    assert cmds[1].argv == ["git", "checkout", "--detach", LLAMA_CPP_COMMIT]
    assert cmds[1].cwd == "./llama.cpp-dory"
    assert cmds[2].env["HF_UI_VERSION"] == LLAMA_CPP_UI_VERSION
    assert "-DGGML_CUDA=ON" in cmds[2].argv
    assert "-DGGML_CUDA_GRAPHS=ON" in cmds[2].argv
    assert "-DCMAKE_CUDA_ARCHITECTURES=89" in cmds[2].argv
    assert cmds[3].argv[-2:] == ["--parallel", "8"]
    assert cmds[4].argv[-1] == "--list-devices"
    assert "LD_LIBRARY_PATH" in cmds[4].env


def test_setup_llama_vulkan_commands_do_not_enable_cuda() -> None:
    cmds = build_setup_commands(
        SetupConfig(
            backend="llama",
            llama_dir="./llama.cpp-dory",
            build_dir="build-vulkan",
            llama_gpu_backend="vulkan",
        )
    )
    assert len(cmds) == 5
    configure = cmds[2].argv
    assert "-DGGML_VULKAN=ON" in configure
    assert "-DGGML_CUDA=OFF" in configure
    assert "-DGGML_CUDA=ON" not in configure
    assert "-DGGML_CUDA_GRAPHS=ON" not in configure
    assert not any(arg.startswith("-DCMAKE_CUDA_ARCHITECTURES=") for arg in configure)
    assert cmds[2].cwd == "./llama.cpp-dory"
    assert "VULKAN" in cmds[3].description
    assert "NVIDIA" not in cmds[4].description

    with pytest.raises(ValueError, match="cuda_arch"):
        validate_setup_config(
            SetupConfig(backend="llama", llama_gpu_backend="vulkan", cuda_arch="89")
        )


def test_serve_llama_vulkan_uses_explicit_build_dir() -> None:
    spec = build_serve_command(
        ServeConfig(
            backend="llama",
            build_dir="build-vulkan",
            llama_gpu_backend="vulkan",
        )
    )
    assert spec.argv[0].endswith("build-vulkan/bin/llama-server")
    assert spec.env["LD_LIBRARY_PATH"].endswith("build-vulkan/bin")
    assert "VULKAN" in spec.description

    with pytest.raises(ValueError, match="llama_gpu_backend"):
        validate_serve_config(ServeConfig(backend="llama", llama_gpu_backend="metal"))


def test_windows_llama_paths_use_exe_and_skip_ld_library_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(serve_lib, "_is_windows", lambda: True)
    monkeypatch.setattr(serve_lib, "_is_posix", lambda: False)

    setup_cmds = build_setup_commands(SetupConfig(backend="llama"))
    assert setup_cmds[4].argv[0].endswith("llama-server.exe")
    assert "LD_LIBRARY_PATH" not in setup_cmds[4].env

    spec = build_serve_command(ServeConfig(backend="llama"))
    assert spec.argv[0].endswith("llama-server.exe")
    assert spec.env == {}

    warnings = collect_hardware_warnings(ServeConfig(backend="llama"))
    assert any("Windows nativo" in warning for warning in warnings)
    assert any("llama-server.exe precompilado" in warning for warning in warnings)


def test_windows_custom_precompiled_server_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve_lib, "_is_windows", lambda: True)
    monkeypatch.setattr(serve_lib, "_is_posix", lambda: False)
    spec = build_serve_command(
        ServeConfig(backend="llama", server=r"C:\tools\llama-server")
    )
    assert spec.argv[0] == r"C:\tools\llama-server.exe"
    assert spec.env == {}

    explicit = build_serve_command(
        ServeConfig(backend="llama", server=r"C:\tools\llama-server.exe")
    )
    assert explicit.argv[0] == r"C:\tools\llama-server.exe"

    dotted_dir = build_serve_command(
        ServeConfig(backend="llama", server=r"C:\tools.dir\llama-server")
    )
    assert dotted_dir.argv[0] == r"C:\tools.dir\llama-server.exe"

    with pytest.raises(ValueError, match="server"):
        validate_serve_config(ServeConfig(backend="llama", server="  "))


def test_posix_custom_server_library_path() -> None:
    custom = build_serve_command(
        ServeConfig(backend="llama", server="/opt/llama/bin/llama-server")
    )
    assert custom.env["LD_LIBRARY_PATH"] == "/opt/llama/bin"

    bare = build_serve_command(ServeConfig(backend="llama", server="llama-server"))
    assert bare.env == {}


def test_setup_vllm_pinned_and_branch() -> None:
    pinned = build_setup_commands(SetupConfig(backend="vllm", pin_vllm_commit=True))
    assert len(pinned) == 1
    assert pinned[0].env["VLLM_USE_PRECOMPILED"] == "1"
    assert pinned[0].env["VLLM_PRECOMPILED_WHEEL_COMMIT"] == VLLM_PRECOMPILED_WHEEL_COMMIT
    assert pinned[0].argv[-1].endswith(f"@{VLLM_COMMIT}")

    branch = build_setup_commands(SetupConfig(backend="vllm", pin_vllm_commit=False))
    assert branch[0].argv[-1].endswith(f"@{VLLM_BRANCH}")


@pytest.mark.parametrize("loops", [1, 2, 3, 4])
@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
def test_serve_llama_matrix(loops: int, kv_mode: str) -> None:
    spec = build_serve_command(
        ServeConfig(
            backend="llama",
            loops=loops,
            kv_mode=kv_mode,
            port=8081,
            n_gpu_layers=30,
            ctx_size=4096,
        )
    )
    argv = spec.argv
    assert argv[0].endswith("build-cuda/bin/llama-server")
    assert argv[argv.index("-m") + 1] == f"./{MODEL_GGUF_FILE}"
    assert argv[argv.index("--alias") + 1] == DEFAULT_ALIAS
    assert argv[argv.index("--port") + 1] == "8081"
    assert argv[argv.index("-ngl") + 1] == "30"
    assert argv[argv.index("--ctx-size") + 1] == "4096"
    assert "--no-context-shift" in argv
    assert "--jinja" in argv
    assert argv[argv.index("--flash-attn") + 1] == "on"
    assert argv[argv.index("--override-kv") + 1] == (
        f"dory2.num_loops=int:{loops},dory2.recurrent_kv_cache_mode=str:{kv_mode}"
    )
    assert spec.env["LD_LIBRARY_PATH"].endswith("build-cuda/bin")


def test_serve_llama_defaults_for_8gb() -> None:
    spec = build_serve_command(ServeConfig(backend="llama"))
    assert spec.argv[spec.argv.index("-ngl") + 1] == str(DEFAULT_LLAMA_NGL_8GB)
    assert spec.argv[spec.argv.index("--ctx-size") + 1] == "4096"
    assert spec.argv[spec.argv.index("--port") + 1] == "8080"
    assert spec.argv[spec.argv.index("--alias") + 1] == "dory"


@pytest.mark.parametrize("loops", [1, 2, 3, 4])
@pytest.mark.parametrize("kv_mode", ["per_loop", "last_loop"])
def test_serve_vllm_matrix(loops: int, kv_mode: str) -> None:
    use_draft = loops >= 2
    spec = build_serve_command(
        ServeConfig(
            backend="vllm",
            loops=loops,
            kv_mode=kv_mode,
            port=8001,
            loop_draft=use_draft,
            draft_loops=1,
            num_speculative_tokens=3,
        )
    )
    argv = spec.argv
    assert argv[:3] == ["vllm", "serve", MODEL_BF16_REPO]
    assert argv[argv.index("--revision") + 1] == MODEL_BF16_REV
    assert argv[argv.index("--served-model-name") + 1] == "dory"
    assert argv[argv.index("--port") + 1] == "8001"
    overrides = json.loads(argv[argv.index("--hf-overrides") + 1])
    assert overrides == {"n_recurrent_loops": loops, "recurrent_kv_cache_mode": kv_mode}
    assert json.loads(argv[argv.index("--attention-config") + 1]) == {
        "backend": "FLASH_ATTN"
    }
    assert argv[argv.index("--reasoning-parser") + 1] == "nemotron_v3"
    assert argv[argv.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert "--enable-auto-tool-choice" in argv
    assert "--enable-prefix-caching" in argv

    if use_draft:
        spec_cfg = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec_cfg == {
            "method": "loop_draft",
            "num_speculative_tokens": 3,
            "draft_loops": 1,
        }
    else:
        assert "--speculative-config" not in argv


def test_serve_vllm_nvfp4_and_local_path() -> None:
    nvfp4 = build_serve_command(ServeConfig(backend="vllm", model_variant="nvfp4"))
    assert nvfp4.argv[2] == MODEL_NVFP4_REPO
    assert nvfp4.argv[nvfp4.argv.index("--revision") + 1] == MODEL_NVFP4_REV

    local = build_serve_command(
        ServeConfig(
            backend="vllm",
            model_variant="custom",
            vllm_model="/models/dory2-local",
            vllm_revision="",
        )
    )
    assert local.argv[2] == "/models/dory2-local"
    assert "--revision" not in local.argv


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"backend": "ollama"}, "backend"),
        ({"backend": "llama", "loops": 0}, "loops"),
        ({"backend": "llama", "loops": 5}, "loops"),
        ({"backend": "llama", "loops": True}, "loops"),
        ({"backend": "llama", "kv_mode": "first_loop"}, "kv_mode"),
        ({"backend": "llama", "port": 0}, "port"),
        ({"backend": "llama", "port": 70000}, "port"),
        ({"backend": "llama", "alias": "bad alias"}, "alias"),
        ({"backend": "llama", "ctx_size": 128}, "ctx_size"),
        ({"backend": "llama", "ctx_size": DORY2_MAX_CONTEXT + 1}, "ctx_size"),
        ({"backend": "llama", "loop_draft": True}, "loop_draft"),
        ({"backend": "llama", "n_gpu_layers": -1}, "n_gpu_layers"),
        ({"backend": "llama", "n_gpu_layers": 1000}, "n_gpu_layers"),
        ({"backend": "llama", "batch_size": 256, "ubatch_size": 512}, "ubatch_size"),
        ({"backend": "llama", "cache_type_k": "int2"}, "cache_type_k"),
        ({"backend": "llama", "flash_attn": "yes"}, "flash_attn"),
        ({"backend": "llama", "reasoning": "maybe"}, "reasoning"),
        ({"backend": "vllm", "loops": 1, "loop_draft": True}, "draft_loops < loops"),
        (
            {"backend": "vllm", "loops": 2, "loop_draft": True, "draft_loops": 2},
            "draft_loops < loops",
        ),
        (
            {"backend": "vllm", "loops": 3, "loop_draft": True, "draft_loops": 0},
            "draft_loops",
        ),
        (
            {
                "backend": "vllm",
                "loops": 3,
                "loop_draft": True,
                "num_speculative_tokens": 0,
            },
            "num_speculative_tokens",
        ),
        ({"backend": "vllm", "gpu_memory_utilization": 0.99}, "gpu_memory_utilization"),
        ({"backend": "vllm", "model_variant": "custom"}, "vllm_model"),
    ],
)
def test_serve_validation_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_serve_config(ServeConfig(**kwargs))


def test_setup_validation_rejects_invalid() -> None:
    with pytest.raises(ValueError, match="cuda_arch"):
        validate_setup_config(SetupConfig(backend="llama", cuda_arch="sm_89"))
    with pytest.raises(ValueError, match="parallel_jobs"):
        validate_setup_config(SetupConfig(backend="llama", parallel_jobs=0))


def test_hardware_warnings_for_8gb_profile() -> None:
    llama_warn = collect_hardware_warnings(
        ServeConfig(backend="llama", loops=4, kv_mode="per_loop", n_gpu_layers=999, ctx_size=16384)
    )
    assert len(llama_warn) == 2

    llama_safe = collect_hardware_warnings(
        ServeConfig(backend="llama", loops=2, kv_mode="last_loop", n_gpu_layers=28, ctx_size=4096)
    )
    assert llama_safe == []

    vllm_warn = collect_hardware_warnings(ServeConfig(backend="vllm", model_variant="bf16"))
    assert any("8 GB" in w for w in vllm_warn)


def test_execute_commands_merges_env_and_handles_failure() -> None:
    calls: list[dict[str, Any]] = []

    def ok_runner(argv: list[str], cwd: str | None, env: dict[str, str], check: bool) -> Any:
        calls.append({"argv": argv, "cwd": cwd, "env": env, "check": check})
        return SimpleNamespace(returncode=0)

    specs = [
        CommandSpec(
            argv=["echo", "ok"],
            env={"LD_LIBRARY_PATH": "/dory/bin", "FOO": "bar"},
            cwd="/tmp",
            description="teste",
        )
    ]
    rcs = execute_commands(
        specs,
        runner=ok_runner,
        base_env={"LD_LIBRARY_PATH": "/usr/lib", "KEEP": "1"},
    )
    assert rcs == [0]
    assert calls[0]["cwd"] == "/tmp"
    assert calls[0]["env"]["LD_LIBRARY_PATH"] == "/dory/bin:/usr/lib"
    assert calls[0]["env"]["FOO"] == "bar"
    assert calls[0]["env"]["KEEP"] == "1"

    def fail_runner(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=127)

    with pytest.raises(RuntimeError, match="127"):
        execute_commands(specs, runner=fail_runner, base_env={})


def test_render_shell_script_windows_uses_powershell_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(serve_lib, "_is_windows", lambda: True)
    monkeypatch.setattr(serve_lib, "_is_posix", lambda: False)
    spec = build_serve_command(
        ServeConfig(backend="llama", server="C:/tools’dir/llama-server")
    )

    script = render_shell_script([spec])

    assert "set -euo pipefail" not in script
    assert "& 'C:/tools’’dir/llama-server.exe'" in script
    assert "'--alias' 'dory'" in script
    assert "LD_LIBRARY_PATH" not in script

    ascii_quote = CommandSpec(argv=["C:/o'clock/llama-server.exe"]).to_powershell()
    assert "o''clock" in ascii_quote


def test_execute_commands_merges_ld_library_path_with_os_pathsep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(os, "pathsep", ";")

    def ok_runner(argv: list[str], cwd: str | None, env: dict[str, str], check: bool) -> Any:
        calls.append({"env": env})
        return SimpleNamespace(returncode=0)

    execute_commands(
        [CommandSpec(argv=["echo", "ok"], env={"LD_LIBRARY_PATH": "C:/dory/bin"})],
        runner=ok_runner,
        base_env={"LD_LIBRARY_PATH": "C:/windows/system32"},
    )
    assert calls[0]["env"]["LD_LIBRARY_PATH"] == "C:/dory/bin;C:/windows/system32"


def test_render_shell_script() -> None:
    script = render_shell_script([build_serve_command(ServeConfig(backend="llama"))])
    assert script.startswith("set -euo pipefail\n")
    assert "--alias dory" in script
    assert "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop" in script


def test_cli_print_only_vs_execute_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    called = False

    def fake_runner(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        return SimpleNamespace(returncode=0)

    rc = cli.main(
        ["--backend", "llama", "--loops", "2", "--kv-mode", "last_loop", "--port", "8080"],
        runner=fake_runner,
    )
    assert rc == 0
    assert called is False
    out = capsys.readouterr().out
    assert "--alias dory" in out
    assert "dory2.recurrent_kv_cache_mode=str:last_loop" in out

    rc_exec = cli.main(
        [
            "--backend",
            "vllm",
            "--loops",
            "4",
            "--kv-mode",
            "per_loop",
            "--loop-draft",
            "--port",
            "8000",
            "--execute",
            "--json",
        ],
        runner=fake_runner,
    )
    assert rc_exec == 0
    assert called is True
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "vllm"
    assert payload["execute"] is True
    assert len(payload["commands"]) == 1
    assert "--speculative-config" in payload["commands"][0]["argv"]


def test_cli_vulkan_defaults_to_build_vulkan(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "--backend",
            "llama",
            "--llama-gpu-backend",
            "vulkan",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    argv = payload["commands"][0]["argv"]
    assert argv[0].endswith("build-vulkan/bin/llama-server")

    rc_setup = cli.main(
        [
            "--action",
            "setup",
            "--backend",
            "llama",
            "--llama-gpu-backend",
            "vulkan",
            "--json",
        ]
    )
    assert rc_setup == 0
    setup_payload = json.loads(capsys.readouterr().out)
    configure_argv = setup_payload["commands"][2]["argv"]
    assert "-DGGML_VULKAN=ON" in configure_argv
    assert "build-vulkan" in configure_argv


def test_cli_server_override_is_passed_to_llama_command(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "--backend",
            "llama",
            "--server",
            "C:/tools/llama-server.exe",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["commands"][0]["argv"][0] == "C:/tools/llama-server.exe"


def test_cli_pins_and_validation_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--action", "pins"]) == 0
    pins = json.loads(capsys.readouterr().out)
    assert pins["model_bf16"]["revision"] == MODEL_BF16_REV

    rc_err = cli.main(["--backend", "llama", "--loops", "2", "--loop-draft"])
    assert rc_err == 2
    assert "loop_draft" in capsys.readouterr().err


def test_cli_module_invocation_smoke() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_serve",
            "--backend",
            "llama",
            "--loops",
            "2",
            "--kv-mode",
            "per_loop",
            "--port",
            "8080",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--alias dory" in proc.stdout
    assert "llama-server" in proc.stdout


def test_no_http_client_imports() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    forbidden = {"urllib", "http", "requests", "httpx", "aiohttp", "openai"}
    for rel in ("lib/dory2_serve.py", "scripts/dory2_serve.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
