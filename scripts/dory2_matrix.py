"""Matriz local do Dory 2.0. Um processo de inferência por configuração e PC."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from lib.dory2_eval import SUPPORTED_BENCHMARKS
from lib.dory2_client import Dory2ClientError, list_models
from lib.dory2_serve import VALID_CACHE_TYPES, VALID_LLAMA_GPU_BACKENDS, ServeConfig, build_serve_command

# Mesmo K em ambas as modalidades de cache quando se mede o efeito do cache.
ARMS = {
    "k2": (2, "per_loop", True),
    "k1": (1, "per_loop", True),
    "k3": (3, "per_loop", True),
    "k4": (4, "per_loop", True),
    "k2-last": (2, "last_loop", True),
    "k4-last": (4, "last_loop", True),
    "k2-direct": (2, "per_loop", False),
}


def kv_arm_id(arm: str, cache_type_k: str = "f16", cache_type_v: str = "f16") -> str:
    """Sufixa o braço apenas quando o KV sai do default f16/f16."""
    if cache_type_k == "f16" and cache_type_v == "f16":
        return arm
    if cache_type_k == cache_type_v:
        return f"{arm}-kv-{cache_type_k}"
    return f"{arm}-kv-{cache_type_k}-{cache_type_v}"


def shards_for(plan: Path | None, host: str | None, gpu: int = 0) -> list[tuple[int, int]]:
    if plan is None and host is None:
        return [(0, 1)]
    if not plan or not host:
        raise ValueError("Informe --plan e --host juntos")
    inventory = json.loads(plan.read_text(encoding="utf-8"))
    rows = inventory["assignments"]
    n = len(rows)
    if inventory.get("num_shards", n) != n:
        raise ValueError("Plano incompleto")
    indices = set()
    selected = []
    for row in rows:
        i = row["shard_index"]
        if type(i) is not int or not 0 <= i < n or i in indices or row["num_shards"] != n:
            raise ValueError("Plano incompleto ou com shards repetidos")
        indices.add(i)
        if row["host"] == host and row.get("gpu_index", 0) == gpu:
            selected.append((i, n))
    if not selected:
        raise ValueError(f"Nenhum shard alocado a {host}")
    return sorted(selected)


def gpu_env_name(llama_gpu_backend: str) -> str:
    if llama_gpu_backend == "vulkan":
        return "GGML_VK_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


@contextmanager
def server(command: list[str], port: int, timeout: int, gpu: int, llama_gpu_backend: str = "cuda"):
    # Uma porta ocupada poderia atribuir respostas de outro modelo ao experimento.
    with socket.socket() as probe:
        if os.name == "posix":
            # Permite reutilizar a porta em TIME_WAIT entre braços consecutivos.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("GGML_VK_VISIBLE_DEVICES", None)
    env[gpu_env_name(llama_gpu_backend)] = str(gpu)
    binary = shutil.which(command[0])
    if binary and os.name == "posix":
        paths = [str(Path(binary).resolve().parent), env.get("LD_LIBRARY_PATH")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in paths if path)
    process = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Servidor encerrou durante startup ({process.returncode})")
            try:
                aliases = list_models(f"http://127.0.0.1:{port}/v1", timeout=2)
                if "dory" not in aliases:
                    raise ValueError(f"Servidor sem alias dory: {aliases}")
                break
            except Dory2ClientError:
                time.sleep(1)
        else:
            raise TimeoutError("Tempo de inicialização do servidor esgotado")
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_run(args, shards):
    """Recusa misturar pesos, protocolo ou revisões ao retomar uma saída."""
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "run.json"
    if not path.exists() and any(args.output.glob("*.jsonl")):
        raise ValueError(f"Resultados sem manifesto em {args.output}")
    manifest = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gguf_sha256": file_digest(args.gguf),
        "num_shards": shards[0][1],
        "benchmark": args.benchmark,
        "taco_sha256": file_digest(args.taco_path) if args.taco_path else None,
        "limit": args.limit,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "context": args.context,
        "samples_per_task": args.samples_per_task,
        "gpu_layers": args.gpu_layers,
        "cache_type_k": args.cache_type_k,
        "cache_type_v": args.cache_type_v,
        **(
            {"llama_gpu_backend": args.llama_gpu_backend}
            if args.llama_gpu_backend != "cuda"
            else {}
        ),
    }
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Protocolo diferente em {path}. Escolha outra pasta.")


def jobs(args, shards):
    runner = "scripts.dory2_rollout" if args.taco_path else "scripts.dory2_eval"
    for arm in args.arms:
        loops, kv_mode, thinking = ARMS[arm]
        config = ["--loops", str(loops), "--kv-mode", kv_mode]
        spec = build_serve_command(ServeConfig(
            backend="llama", loops=loops, kv_mode=kv_mode, port=args.port,
            n_gpu_layers=args.gpu_layers, ctx_size=args.context, model_path=str(args.gguf),
            cache_type_k=args.cache_type_k, cache_type_v=args.cache_type_v,
            llama_gpu_backend=args.llama_gpu_backend,
            build_dir="build-vulkan" if args.llama_gpu_backend == "vulkan" else "build-cuda",
            reasoning="on" if thinking else "off",
        ))
        launch = [args.server, *spec.argv[1:]] if args.server else list(spec.argv)
        commands = []
        run_arm = kv_arm_id(arm, args.cache_type_k, args.cache_type_v)
        for i, n in shards:
            output = args.output / f"{run_arm}-{i:04d}-of-{n:04d}.jsonl"
            cmd = [
                sys.executable, "-m", runner, "--arm", run_arm, *config,
                "--benchmark", args.benchmark, "--model", "dory",
                "--base-url", f"http://127.0.0.1:{args.port}/v1",
                "--max-tokens", str(args.max_tokens), "--seed", str(args.seed),
                "--shard-index", str(i), "--num-shards", str(n), "--output", str(output),
            ]
            if args.taco_path:
                cmd += ["--taco-path", str(args.taco_path), "--samples-per-task", str(args.samples_per_task)]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if not thinking:
                cmd.append("--no-thinking")
            commands.append(cmd)
        yield launch, commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--gpu", type=int, default=0, help="Índice local no inventário")
    parser.add_argument(
        "--llama-gpu-backend",
        choices=VALID_LLAMA_GPU_BACKENDS,
        default="cuda",
        help="Backend GPU do llama.cpp; CUDA usa CUDA_VISIBLE_DEVICES e Vulkan usa GGML_VK_VISIBLE_DEVICES",
    )
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=["k2", "k1"])
    parser.add_argument("--server", default=None, help="Sobrescreve o binário llama-server padrão do setup")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--gpu-layers", type=int, default=24)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--cache-type-k", choices=VALID_CACHE_TYPES, default="f16")
    parser.add_argument("--cache-type-v", choices=VALID_CACHE_TYPES, default="f16")
    parser.add_argument("--benchmark", default="custom_v4", choices=(*SUPPORTED_BENCHMARKS, "taco"))
    parser.add_argument("--taco-path", type=Path)
    parser.add_argument("--samples-per-task", type=int, default=1, help="Amostras TACO com seeds consecutivas")
    parser.add_argument("--limit", type=int, help="Máximo de tarefas por shard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--run", action="store_true", help="Iniciar o servidor e executar os shards")
    args = parser.parse_args(argv)
    if not 0 < args.max_tokens < args.context <= 262144:
        parser.error("Exige 0 < max_tokens < context <= 262144")
    if args.gpu < 0 or args.startup_timeout <= 0:
        parser.error("Exige índice de GPU não negativo e timeout positivo")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit deve ser positivo")
    if args.samples_per_task < 1 or (not args.taco_path and args.samples_per_task != 1):
        parser.error("--samples-per-task deve ser positivo e só vale para TACO")
    if (args.benchmark == "taco") != bool(args.taco_path):
        parser.error("--benchmark taco requer --taco-path e vice-versa")
    shards = shards_for(args.plan, args.host, args.gpu)
    if args.run:
        pin_run(args, shards)
    for launch, commands in jobs(args, shards):
        if not args.run:
            print(f"{gpu_env_name(args.llama_gpu_backend)}={args.gpu}", shlex.join(launch))
            for command in commands:
                print(shlex.join(command))
            continue
        with server(launch, args.port, args.startup_timeout, args.gpu, args.llama_gpu_backend):
            for command in commands:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
