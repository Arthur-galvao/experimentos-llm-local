"""Critical Module: Safe subprocess sandbox for executing untrusted model-generated code
with strict wall-clock timeout and OS-level memory limits (Section 4 F1 & Section 6).
"""

from __future__ import annotations

import dataclasses
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.thinking import split_thinking_final

# Cercas markdown, analisadas linha a linha: uma cerca de fechamento (```) nunca é tratada como abertura.
_FENCE_OPEN_RE = re.compile(r"^\s*```([a-zA-Z0-9_+-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")
_PYTHON_LANGS = {"python", "py", "python3", "py3"}


def _iter_fenced_blocks(text: str) -> list[tuple[str, str, bool]]:
    """Devolve `(linguagem, conteudo, fechado)` de cada bloco com cerca, na ordem do texto."""
    blocks: list[tuple[str, str, bool]] = []
    lang: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        if lang is None:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                lang, buf = m.group(1).lower(), []
        elif _FENCE_CLOSE_RE.match(line):
            blocks.append((lang, "\n".join(buf), True))
            lang, buf = None, []
        else:
            buf.append(line)
    if lang is not None:  # cerca final sem fechamento (saida truncada)
        blocks.append((lang, "\n".join(buf), False))
    return blocks


@dataclass
class SandboxResult:
    """Result of executing candidate code inside the isolated sandbox."""

    passed: bool
    timed_out: bool
    memory_exceeded: bool
    exit_code: int
    stdout: str
    stderr: str
    elapsed_s: float
    error_type: str | None = None


def extract_python_code(text: str, entry_point: str | None = None) -> str:
    """Extract Python solution code from model output.

    If `<think>...</think>` is still attached, strips the thinking block first.
    If markdown fenced code blocks exist, returns the last ````python ... ```` block
    (since reasoning models often refine code and put the final solution last).
    Com `entry_point`, fica o último bloco que define essa função: a resposta pode terminar com um
    bloco de exemplo de uso, que não é a solução.
    """
    if not text:
        return ""
    final_text, _reasoning, closed = split_thinking_final(text)
    if closed:
        text = final_text
    elif final_text != text:
        # Unclosed think block -> no final answer produced
        return ""

    blocks = _iter_fenced_blocks(text)
    tagged = [c for lang, c, _ in blocks if lang in _PYTHON_LANGS]
    untagged = [c for lang, c, _ in blocks if lang == ""]
    matches = tagged + untagged
    if matches:
        if entry_point:
            pat = re.compile(rf"\bdef\s+{re.escape(entry_point)}\b")
            with_def = [c for c in matches if pat.search(c)]
            if with_def:
                # preferimos blocos marcados como python; entre os que definem a funcao, o ultimo
                tagged_def = [c for c in tagged if pat.search(c)]
                return (tagged_def or with_def)[-1].strip()
        return (tagged or untagged)[-1].strip()
    return text.strip()


def _child_env() -> dict[str, str]:
    """Ambiente do processo que roda código gerado pelo modelo, sem tokens nem chaves (HF_TOKEN etc.)."""
    return {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|API_?KEY", k.upper())}


_RUNNER_TEMPLATE = r'''import os
import sys


def _apply_memory_limit(limit_bytes):
    # Mesmo mecanismo do EvalPlus oficial (`reliability_guard` em evalplus/eval/utils.py): limites
    # do SO via `resource`, SEM rastreamento por linha (isso deixava o codigo dezenas de vezes
    # mais lento e reprovava solucoes corretas por timeout).
    if limit_bytes <= 0:
        return
    try:
        import resource
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            lim = getattr(resource, name, None)
            if lim is None:
                continue
            try:
                soft, hard = resource.getrlimit(lim)
                new_hard = limit_bytes if hard == resource.RLIM_INFINITY else min(hard, limit_bytes)
                resource.setrlimit(lim, (new_hard, new_hard))
            except Exception:
                pass
    except Exception:
        pass  # sem `resource` (Windows): so o timeout de processo do pai vale


def _main():
    limit_bytes = int(sys.argv[1])
    target = sys.argv[2]
    tests_path = sys.argv[3] if len(sys.argv) > 3 else None
    # O nonce vem do pai pelo ambiente e fica so numa variavel local: o candidato nao o encontra em
    # os.environ nem no arquivo do candidato, entao nao consegue imprimir o marcador de "testes ok".
    nonce = os.environ.pop("_SBX_NONCE", "")
    _apply_memory_limit(limit_bytes)

    with open(target, "rb") as f:
        code_bytes = f.read()
    tests_bytes = None
    if tests_path:
        with open(tests_path, "rb") as f:
            tests_bytes = f.read()
        try:
            os.unlink(tests_path)  # o candidato nao pode ler os testes pelo disco
        except OSError:
            pass
    try:
        os.unlink(target)
    except OSError:
        pass

    ns = {"__name__": "__main__", "__file__": target, "__builtins__": __builtins__}
    sys.argv = [target]
    exec(compile(code_bytes, target, "exec"), ns)
    if tests_bytes is not None:
        exec(compile(tests_bytes, tests_path, "exec"), ns)
        sys.stdout.write("\n__tests_done_%s__\n" % nonce)
        sys.stdout.flush()


_main()
'''


_CAPTURE_HEAD_BYTES = 2 * 1024 * 1024  # teto de stdout/stderr guardado no pai (evita OOM do pai)
_CAPTURE_TAIL_BYTES = 64 * 1024        # o fim da saida e sempre preservado (marcadores finais)
_CHILD_NONCE_ENV = "_SBX_NONCE"


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Forcefully terminate a child process and any grandchildren."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=3,
                check=False,
            )
        else:
            try:
                os.killpg(proc.pid, 9)  # processo lançado com start_new_session=True
            except Exception:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """POSIX: mata o grupo do processo (netos que sobraram) mesmo apos saida normal. No-op no Windows."""
    if sys.platform == "win32":
        return
    try:
        os.killpg(proc.pid, 9)
    except Exception:
        pass


def _communicate_capped(
    proc: subprocess.Popen[Any],
    *,
    stdin_data: str | None = None,
    timeout: float | None = None,
    head_bytes: int = _CAPTURE_HEAD_BYTES,
    tail_bytes: int = _CAPTURE_TAIL_BYTES,
) -> tuple[str, str, bool]:
    """Como `proc.communicate(timeout=...)`, mas guarda no maximo `head_bytes` (+ `tail_bytes` do fim) de
    cada fluxo. Em timeout mata a arvore de processos; em POSIX mata o grupo tambem na saida normal.
    Devolve `(stdout, stderr, timed_out)` com quebras de linha universais (como `text=True`)."""
    import threading

    heads = {"out": bytearray(), "err": bytearray()}
    tails = {"out": bytearray(), "err": bytearray()}

    def pump(stream: Any, key: str) -> None:
        head, tail = heads[key], tails[key]
        try:
            while True:
                chunk = stream.read1(65536)
                if not chunk:
                    break
                room = head_bytes - len(head)
                if room > 0:
                    head += chunk[:room]
                    chunk = chunk[room:]
                if chunk:
                    tail += chunk
                    if len(tail) > tail_bytes:
                        del tail[: len(tail) - tail_bytes]
        except Exception:
            pass

    def feed() -> None:
        try:
            if proc.stdin is not None:
                if stdin_data:
                    proc.stdin.write(stdin_data.encode("utf-8"))
                proc.stdin.close()
        except Exception:
            pass

    threads = []
    for stream, key in ((proc.stdout, "out"), (proc.stderr, "err")):
        if stream is not None:
            th = threading.Thread(target=pump, args=(stream, key), daemon=True)
            th.start()
            threads.append(th)
    if proc.stdin is not None:
        th = threading.Thread(target=feed, daemon=True)
        th.start()
        threads.append(th)

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass
    finally:
        _kill_process_group(proc)  # netos nao sobrevivem nem na saida normal
    for th in threads:
        th.join(timeout=2.0)
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass

    def render(key: str) -> str:
        data = bytes(heads[key])
        if tails[key]:
            data += b"\n...(saida truncada)...\n" + bytes(tails[key])
        return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")

    return render("out"), render("err"), timed_out


def _popen_sandboxed(argv: list[str], *, cwd: str, env: dict[str, str], stdin: Any, stdout: Any) -> subprocess.Popen[Any]:
    return subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=stdin,
        stdout=stdout,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=(sys.platform != "win32"),
    )


def _run_script_in_sandbox(
    code: str,
    *,
    tests_code: str | None = None,
    nonce: str | None = None,
    stdin_data: str | None = None,
    timeout_s: float = 4.0,
    max_memory_mb: int = 512,
) -> SandboxResult:
    limit_bytes = int(max_memory_mb) * 1024 * 1024 if max_memory_mb > 0 else 0

    with tempfile.TemporaryDirectory(prefix="sandbox_") as tmpdir:
        tmp_path = Path(tmpdir)
        runner_path = tmp_path / "_runner.py"
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        target_path = work_dir / "cand.py"
        tests_path = work_dir / "tests_payload.py"

        runner_path.write_text(_RUNNER_TEMPLATE, encoding="utf-8")
        target_path.write_text(code, encoding="utf-8")
        argv = [sys.executable, "-I", str(runner_path), str(limit_bytes), str(target_path)]
        if tests_code is not None:
            tests_path.write_text(tests_code, encoding="utf-8")
            argv.append(str(tests_path))

        env = _child_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "1"  # como o EvalPlus oficial (evita estourar RLIMIT_AS com threads de BLAS)
        env["OPENBLAS_NUM_THREADS"] = "1"
        if nonce:
            env[_CHILD_NONCE_ENV] = nonce

        t0 = time.perf_counter()
        proc = _popen_sandboxed(
            argv,
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )
        stdout, stderr, timed_out = _communicate_capped(proc, stdin_data=stdin_data, timeout=timeout_s)

        elapsed = time.perf_counter() - t0
        exit_code = proc.returncode if proc.returncode is not None else -1

        mem_exceeded = (
            "MemoryError" in (stderr or "")
            or exit_code in (-9, 137)  # SIGKILL from OOM
            or (sys.platform == "win32" and exit_code in (-1073741801, 3221225495))  # STATUS_NO_MEMORY
        )
        if timed_out:
            mem_exceeded = "MemoryError" in (stderr or "")

        error_type: str | None = None
        if timed_out:
            error_type = "TimeoutError"
        elif mem_exceeded:
            error_type = "MemoryError"
        elif exit_code != 0:
            last_lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
            error_type = last_lines[-1].split(":", 1)[0] if last_lines else f"ExitCode({exit_code})"

        return SandboxResult(
            passed=(not timed_out) and (not mem_exceeded) and (exit_code == 0),
            timed_out=timed_out,
            memory_exceeded=mem_exceeded,
            exit_code=exit_code,
            stdout=stdout or "",
            stderr=stderr or "",
            elapsed_s=elapsed,
            error_type=error_type,
        )


def run_code_in_sandbox(
    code: str,
    *,
    stdin_data: str | None = None,
    timeout_s: float = 4.0,
    max_memory_mb: int = 512,
) -> SandboxResult:
    """Execute Python `code` in an isolated temporary directory and subprocess
    with strict `timeout_s` and `max_memory_mb` limits.
    """
    return _run_script_in_sandbox(
        code, stdin_data=stdin_data, timeout_s=timeout_s, max_memory_mb=max_memory_mb
    )


# --- Execução de testes de entrada/saída no estilo do LiveCodeBench oficial ----------------------
# Referência: lcb_runner/evaluation/testing_util.py e compute_code_generation_metrics.py
# (https://github.com/LiveCodeBench/LiveCodeBench). Um único subprocesso por problema executa os
# testes em sequência e PARA no primeiro que falha; o tempo por teste é `timeout_s` (oficial: 6 s)
# e há um limite global por problema (oficial: (timeout + 1) * n_testes + 5).

# Mesmo prelúdio de imports do oficial (permite soluções que esquecem `import`s comuns).
_LCB_IMPORT_STRING = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\n"
    "from random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\n"
    "from operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\n"
    "from builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\n"
    "import collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\n"
    "import statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\n"
    "import json\nsys.setrecursionlimit(50000)\n"
)

# Teto para o limite global por problema (evita que dezenas de testes lentos explodam o tempo total).
LCB_MAX_TOTAL_TIMEOUT_S = 300.0

_IO_RUNNER_TEMPLATE = r"""import contextlib, faulthandler, io, json, os, signal, subprocess, sys, threading
from decimal import Decimal


class _Timeout(BaseException):  # BaseException: `except Exception` do usuário não engole o timeout
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


_HAS_ALARM = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
if _HAS_ALARM:
    signal.signal(signal.SIGALRM, _on_alarm)


def _arm(timeout):
    if _HAS_ALARM:
        signal.setitimer(signal.ITIMER_REAL, timeout)


def _disarm():
    if _HAS_ALARM:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _limit_memory(limit_bytes):
    if limit_bytes <= 0:
        return
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass


def _trunc(x, n=300):
    x = x if isinstance(x, str) else repr(x)
    return x if len(x) <= n else x[: n // 2] + "...(truncado)..." + x[-n // 2:]


def _stripped_lines(val):
    return [ln.strip() for ln in val.strip().split("\n")]


def _decimals(line):
    try:
        return True, [Decimal(e) for e in line.split()]
    except Exception:
        return False, []


def _outputs_match(pred, expected):
    # Mesma regra do oficial (grade_stdio): linhas com strip; igualdade exata ou, se ambas forem
    # numéricas, igualdade em Decimal; número de linhas precisa coincidir.
    pl, el = _stripped_lines(pred), _stripped_lines(expected)
    if len(pl) != len(el):
        return False
    for a, b in zip(pl, el):
        if a == b:
            continue
        ok_a, da = _decimals(a)
        ok_b, db = _decimals(b)
        if not (ok_a and ok_b and da == db):
            return False
    return True


def _kill_tree(proc):
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=3)
        else:
            os.killpg(proc.pid, 9)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_child(argv, stdin_path, timeout, cwd, env, cap=8 * 1024 * 1024):
    # Candidato stdin/stdout roda num processo filho limpo: ele nao compartilha memoria, argv nem
    # descritores com o runner (que guarda o canal de veredito).
    chunks = {"out": bytearray(), "err": bytearray()}

    def pump(stream, key):
        buf = chunks[key]
        try:
            while True:
                data = stream.read1(65536)
                if not data:
                    break
                room = cap - len(buf)
                if room > 0:
                    buf += data[:room]
        except Exception:
            pass

    with open(stdin_path, "rb") as stdin_fh:
        proc = subprocess.Popen(
            argv, stdin=stdin_fh, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env,
            start_new_session=(sys.platform != "win32"),
        )
        threads = [threading.Thread(target=pump, args=(proc.stdout, "out"), daemon=True),
                   threading.Thread(target=pump, args=(proc.stderr, "err"), daemon=True)]
        for th in threads:
            th.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        if sys.platform != "win32":
            try:
                os.killpg(proc.pid, 9)  # netos nao sobrevivem ao teste
            except Exception:
                pass
        for th in threads:
            th.join(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass
    out = bytes(chunks["out"]).decode("utf-8", errors="replace")
    err = bytes(chunks["err"]).decode("utf-8", errors="replace")
    return out, err, proc.returncode, timed_out


def _run_functional(spec, code_obj, finish):
    timeout = float(spec["timeout"])
    fn_name = spec["fn_name"]
    inputs, outputs = spec["inputs"], spec["outputs"]
    ns = {"__name__": "tmp_sol", "__file__": spec["cand_path"]}
    sink = io.StringIO()
    try:
        _arm(timeout)
        with contextlib.redirect_stdout(sink):
            exec(code_obj, ns)
        _disarm()
        sol = ns["Solution"]() if "class Solution" in spec["code"] else None
        method = getattr(sol, fn_name) if sol is not None else ns.get(fn_name)
        assert method is not None, "funcao %r nao encontrada" % fn_name
    except _Timeout:
        finish("TimeLimit", failed_test=-1, message="timeout ao carregar a solucao")
    except BaseException as exc:
        _disarm()
        finish("RuntimeError", failed_test=-1, message=_trunc(repr(exc)))
    for idx, (raw_in, raw_out) in enumerate(zip(inputs, outputs)):
        try:
            args = [json.loads(line) for line in raw_in.split("\n")]
            expected = json.loads(raw_out)
            _arm(timeout)
            with contextlib.redirect_stdout(sink):
                pred = method(*args)
            _disarm()
        except _Timeout:
            finish("TimeLimit", failed_test=idx, message="Time Limit Exceeded")
        except BaseException as exc:
            _disarm()
            finish("RuntimeError", failed_test=idx, message=_trunc(repr(exc)))
        if isinstance(pred, tuple):  # oficial: não penaliza tuplas no lugar de listas
            pred = list(pred)
        if pred != expected:
            finish("WrongAnswer", failed_test=idx,
                   message="esperado %s, obtido %s" % (_trunc(expected), _trunc(pred)))
    finish("Passed", n_tests=len(inputs))


def _run_stdio(spec, finish):
    timeout = float(spec["timeout"])
    inputs, outputs = spec["inputs"], spec["outputs"]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    argv = [sys.executable, "-I", spec["child_path"], spec["cand_path"]]
    for idx, (raw_in, raw_out) in enumerate(zip(inputs, outputs)):
        with open(spec["stdin_path"], "wb") as fh:
            fh.write(raw_in.encode("utf-8"))
        out, err, rc, timed_out = _run_child(argv, spec["stdin_path"], timeout, spec["work_dir"], env)
        if timed_out:
            finish("TimeLimit", failed_test=idx, message="Time Limit Exceeded")
        if rc in (-9, 137, -1073741801, 3221225495) and "MemoryError" not in err:
            finish("RuntimeError", failed_test=idx, message="MemoryError: processo encerrado pelo SO (memoria)")
        if rc != 0:
            finish("RuntimeError", failed_test=idx, message=_trunc(err.strip()[-400:] or "exit=%s" % rc))
        if not _outputs_match(out, raw_out):
            finish("WrongAnswer", failed_test=idx,
                   message="esperado %s, obtido %s" % (_trunc(raw_out), _trunc(out)))
    finish("Passed", n_tests=len(inputs))


def _main():
    spec_path, result_path = sys.argv[1], sys.argv[2]
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        os.unlink(spec_path)  # o candidato nao pode ler os testes esperados pelo disco
    except OSError:
        pass
    # Nonce so em variavel local/closure: o candidato nao o ve em os.environ nem em arquivos.
    nonce = os.environ.pop("_SBX_NONCE", "")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    result_fd = os.open(result_path, flags)
    write, exit_, dumps = os.write, os._exit, json.dumps

    def finish(status, **extra):
        extra["status"] = status
        extra["nonce"] = nonce
        write(result_fd, dumps(extra).encode("utf-8"))
        exit_(0)

    _limit_memory(int(spec["max_mem_bytes"]))
    faulthandler.disable()
    with open(spec["cand_path"], "rb") as fh:
        cand_bytes = fh.read()
    sys.argv = [spec["cand_path"]]  # argv do candidato nao revela caminhos do runner/resultado
    try:
        code_obj = compile(cand_bytes, spec["cand_path"], "exec")
    except BaseException as exc:
        finish("CompileError", message=_trunc(repr(exc)))
    if spec.get("fn_name"):
        try:
            os.unlink(spec["cand_path"])
        except OSError:
            pass
        _run_functional(spec, code_obj, finish)
    else:
        _run_stdio(spec, finish)


_main()
"""

_STDIO_CHILD_TEMPLATE = r"""import os
import sys
import traceback


def _main():
    path = sys.argv[1]
    with open(path, "rb") as fh:
        data = fh.read()
    sys.argv = [path]
    ns = {"__name__": "__main__", "__file__": path}
    try:
        exec(compile(data, path, "exec"), ns)
    except SystemExit:
        pass
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()


_main()
"""


def run_io_tests_in_sandbox(
    code: str,
    inputs: list[str],
    outputs: list[str],
    *,
    fn_name: str | None = None,
    timeout_s: float = 6.0,
    total_timeout_s: float | None = None,
    max_memory_mb: int = 4096,
) -> SandboxResult:
    """Roda `code` contra pares (entrada, saída esperada) num único subprocesso, parando no
    primeiro teste que falha (como o LiveCodeBench oficial).

    - `fn_name=None`: modo stdin/stdout. Saída comparada linha a linha após `strip` (e igualdade
      numérica em `Decimal` quando ambas as linhas forem números), igual ao oficial. Cada teste roda o
      candidato num processo filho limpo (sem acesso ao canal de veredito do runner).
    - `fn_name="metodo"`: modo funcional/LeetCode. Entradas são JSON (um argumento por linha),
      chama `Solution().metodo(*args)` (ou a função de módulo) e compara com `==`.
    - `timeout_s`: limite POR TESTE (oficial: 6 s). `total_timeout_s`: limite global do problema;
      padrão = min((timeout_s + 1) * n_testes + 5, LCB_MAX_TOTAL_TIMEOUT_S).
    - O veredito só vale se o resultado trouxer o nonce aleatório desta execução (anti-forja).
    """
    n_tests = len(inputs)
    if total_timeout_s is None:
        total_timeout_s = min((timeout_s + 1.0) * n_tests + 5.0, LCB_MAX_TOTAL_TIMEOUT_S)
    limit_bytes = int(max_memory_mb) * 1024 * 1024 if max_memory_mb > 0 else 0

    import json as _json

    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="sandbox_io_") as tmpdir:
        tmp_path = Path(tmpdir)
        runner_path = tmp_path / "_io_runner.py"
        child_path = tmp_path / "_stdio_child.py"
        spec_path = tmp_path / "spec.json"
        result_path = tmp_path / "result.json"
        stdin_path = tmp_path / "stdin.txt"
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        cand_path = work_dir / "cand.py"
        runner_path.write_text(_IO_RUNNER_TEMPLATE, encoding="utf-8")
        child_path.write_text(_STDIO_CHILD_TEMPLATE, encoding="utf-8")
        cand_path.write_text(_LCB_IMPORT_STRING + "\n\n" + code, encoding="utf-8")
        spec_path.write_text(
            _json.dumps(
                {
                    "code": code,
                    "inputs": [str(x) for x in inputs],
                    "outputs": [str(x) for x in outputs],
                    "fn_name": fn_name,
                    "timeout": float(timeout_s),
                    "max_mem_bytes": limit_bytes,
                    "cand_path": str(cand_path),
                    "child_path": str(child_path),
                    "stdin_path": str(stdin_path),
                    "work_dir": str(work_dir),
                }
            ),
            encoding="utf-8",
        )

        env = _child_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env[_CHILD_NONCE_ENV] = nonce

        t0 = time.perf_counter()
        proc = _popen_sandboxed(
            [sys.executable, "-I", str(runner_path), str(spec_path), str(result_path)],
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )
        _, stderr, timed_out = _communicate_capped(proc, timeout=total_timeout_s)
        elapsed = time.perf_counter() - t0
        exit_code = proc.returncode if proc.returncode is not None else -1
        stderr = (stderr or "")[-2000:]

        result: dict[str, Any] | None = None
        forged = False
        if result_path.exists():
            try:
                result = _json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                result = None
        if result is not None and (not isinstance(result, dict) or result.get("nonce") != nonce):
            result, forged = None, True  # veredito sem o nonce desta execução: forjado pelo candidato

        def _res(passed: bool, error_type: str | None, msg: str, *, timeout: bool = False, mem: bool = False):
            return SandboxResult(
                passed=passed,
                timed_out=timeout,
                memory_exceeded=mem,
                exit_code=0 if passed else (exit_code if exit_code not in (0, None) else 1),
                stdout="",
                stderr=msg,
                elapsed_s=elapsed,
                error_type=error_type,
            )

        if result is None:
            # Sem resultado: estourou o limite global, foi morto (ex.: OOM) ou o interpretador caiu.
            if forged:
                return _res(False, "ForgedVerdict", "resultado sem o nonce desta execução (descartado)")
            if timed_out:
                return _res(False, "TimeoutError", f"limite global de {total_timeout_s:.0f}s excedido", timeout=True)
            if "MemoryError" in stderr or exit_code in (-9, 137):
                return _res(False, "MemoryError", stderr or "memória excedida", mem=True)
            return _res(False, "RuntimeError", stderr or f"sem resultado (exit={exit_code})")

        status = str(result.get("status"))
        msg = str(result.get("message", ""))
        if status == "Passed":
            return _res(True, None, "")
        if status == "TimeLimit":
            return _res(False, "TimeoutError", msg, timeout=True)
        if status == "WrongAnswer":
            return _res(False, "WrongAnswer", f"teste {result.get('failed_test')}: {msg}")
        if "MemoryError" in msg:
            return _res(False, "MemoryError", msg, mem=True)
        return _res(False, "RuntimeError" if status == "RuntimeError" else status, msg)


# --- Execução no estilo EvalPlus oficial (HumanEval+ / MBPP+) -------------------------------------
# Referência: https://github.com/evalplus/evalplus/blob/master/evalplus/eval/__init__.py
# (`unsafe_execute`, `untrusted_check`), .../eval/utils.py (`reliability_guard`, `time_limit`),
# .../eval/_special_oracle.py e .../gen/util/__init__.py (`trusted_exec`) e .../evaluate.py
# (`check_correctness`, `get_groundtruth`).
# Teste diferencial: a saída esperada de cada entrada (base_input + plus_input) vem da execução da
# solução canônica ("trusted_exec"); o candidato roda em subprocesso com limite de memória por
# `resource` e limite de tempo por teste = max(1 s, 4 x tempo da solução canônica).

EVALPLUS_DEFAULT_MIN_TIME_LIMIT_S = 1.0       # evalplus.config.DEFAULT_MIN_TIME_LIMIT
EVALPLUS_DEFAULT_GT_TIME_LIMIT_FACTOR = 4.0   # evalplus.config.DEFAULT_GT_TIME_LIMIT_FACTOR
EVALPLUS_TIMEOUT_PER_TASK_S = 60.0            # EVALPLUS_TIMEOUT_PER_TASK (padrão oficial)
EVALPLUS_MAX_MEMORY_MB = 4096                 # EVALPLUS_MAX_MEMORY_BYTES (padrão oficial: 4 GB)
EVALPLUS_GROUNDTRUTH_TIMEOUT_S = 300.0        # o oficial não limita o trusted_exec; aqui há um teto de segurança

# evalplus/eval/_special_oracle.py
MBPP_OUTPUT_NOT_NONE_TASKS = ["check_str", "text_match_three", "text_starta_endb"]
MBPP_OUTPUT_SET_EQ_TASKS = [
    "similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly",
    "larg_nnum", "intersection_array", "find_dissimilar", "Diff",
]

_EVALPLUS_RUNNER_TEMPLATE = r'''import builtins
import faulthandler
import io
import json
import math
import os
import pickle
import signal
import sys
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy

try:
    import numpy as np
except Exception:
    np = None

try:
    import ctypes
except Exception:
    ctypes = None

_exit = os._exit


class TimeoutException(BaseException):  # BaseException: `except Exception` do candidato nao engole
    pass


# Windows nao tem SIGALRM/setitimer: sem este guard o runner morria com AttributeError e todo candidato
# virava "WrongAnswer" (0%). Nesse caso usamos um threading.Timer que injeta TimeoutException na thread
# principal (PyThreadState_SetAsyncExc); o timeout do processo pai continua valendo como rede de seguranca.
_HAS_ALARM = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
_MAIN_TID = threading.get_ident()
_SET_ASYNC_EXC = ctypes.pythonapi.PyThreadState_SetAsyncExc if (ctypes is not None and not _HAS_ALARM) else None
_C_ULONG = ctypes.c_ulong if ctypes is not None else None
_PY_OBJECT = ctypes.py_object if ctypes is not None else None


class _Alarm:
    def __init__(self):
        self._lock = threading.Lock()
        self._live = False
        self._timer = None

    def _fire(self):
        with self._lock:
            if self._live:
                self._live = False
                _SET_ASYNC_EXC(_C_ULONG(_MAIN_TID), _PY_OBJECT(TimeoutException))

    def arm(self, seconds):
        if _HAS_ALARM:
            signal.setitimer(signal.ITIMER_REAL, seconds)
        elif _SET_ASYNC_EXC is not None:
            with self._lock:
                self._live = True
            self._timer = threading.Timer(seconds, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def disarm(self):
        if _HAS_ALARM:
            signal.setitimer(signal.ITIMER_REAL, 0)
        elif self._timer is not None:
            with self._lock:
                self._live = False
            self._timer.cancel()
            self._timer = None


_ALARM = _Alarm()


class _WriteOnly(io.StringIO):
    def read(self, *a, **k):
        raise IOError

    def readline(self, *a, **k):
        raise IOError

    def readlines(self, *a, **k):
        raise IOError

    def readable(self, *a, **k):
        return False


class _Quiet:
    def __enter__(self):
        self._sink = _WriteOnly()
        self._cms = [redirect_stdout(self._sink), redirect_stderr(self._sink)]
        for cm in self._cms:
            cm.__enter__()
        self._old_stdin, sys.stdin = sys.stdin, self._sink
        return self

    def __exit__(self, *exc):
        sys.stdin = self._old_stdin
        for cm in reversed(self._cms):
            cm.__exit__(*exc)
        return False


def _on_alarm(signum, frame):
    raise TimeoutException("Timed out!")


def _limit_memory(limit_bytes):
    # evalplus.eval.utils.reliability_guard: RLIMIT_AS e RLIMIT_DATA (o oficial tambem limita RLIMIT_STACK,
    # omitido aqui porque a stack padrao das threads e herdada do valor inicial e nao faz diferenca pratica).
    if limit_bytes <= 0:
        return
    try:
        import resource
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            lim = getattr(resource, name, None)
            if lim is not None:
                resource.setrlimit(lim, (limit_bytes, limit_bytes))
    except Exception:
        pass


def _reliability_guard():
    # Copia fiel de evalplus.eval.utils.reliability_guard (desativa operacoes destrutivas). NAO e um sandbox de seguranca.
    faulthandler.disable()
    builtins.exit = None
    builtins.quit = None
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in (
        "kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty",
        "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
        "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir",
    ):
        setattr(os, name, None)
    builtins.open = None
    import shutil
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    import subprocess
    subprocess.Popen = None
    builtins.help = None
    for mod in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[mod] = None


def _is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if np is not None and isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def _allclose(a, b, rtol, atol):
    if np is not None:
        return bool(np.allclose(a, b, rtol=rtol, atol=atol))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_allclose(x, y, rtol, atol) for x, y in zip(a, b))
    return abs(a - b) <= atol + rtol * abs(b)


# evalplus/eval/_special_oracle.py
def _surface_Area(base_edge, height):
    slant_height = math.sqrt((base_edge / 2) ** 2 + height ** 2)
    base_area = base_edge ** 2
    lateral_area = 4 * (base_edge * slant_height) / 2
    return round(base_area + lateral_area)


def _digit_distance_nums(num1, num2):
    s1, s2 = str(num1), str(num2)
    n = max(len(s1), len(s2))
    s1, s2 = s1.zfill(n), s2.zfill(n)
    return sum(abs(int(d1) - int(d2)) for d1, d2 in zip(s1, s2))


def _poly(xs, x):
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])


def _run_groundtruth(SPEC, RESULT_PATH):
    # evalplus/gen/util/__init__.py::trusted_exec (codigo canonico, confiavel)
    g = {}
    exec(SPEC["code"], g)
    fn = g[SPEC["entry_point"]]
    out = {}
    for key in ("base", "plus"):
        ret, rtime = [], []
        for inp in SPEC[key + "_input"]:
            inp = deepcopy(inp)
            t0 = time.time()
            ret.append(fn(*inp))
            rtime.append(time.time() - t0)
        if SPEC["output_not_none"]:
            ret = [i is not None for i in ret]
        out[key], out[key + "_time"] = ret, rtime
    with open(RESULT_PATH, "wb") as fh:
        pickle.dump(out, fh)
    sys.stdout.flush()
    _exit(0)


def _run_check(SPEC, finish, code_bytes, cand_path):
    dataset, entry_point = SPEC["dataset"], SPEC["entry_point"]
    inputs, expected, time_limits = SPEC["inputs"], SPEC["expected"], SPEC["time_limits"]
    atol, fast_check = SPEC["atol"], SPEC["fast_check"]
    details = [False] * len(inputs)
    progress = 0
    _limit_memory(int(SPEC["max_mem_bytes"]))
    _reliability_guard()
    if _HAS_ALARM:
        signal.signal(signal.SIGALRM, _on_alarm)
    alarm = _ALARM
    # Namespace limpo do candidato; `__file__` aponta para cand.py (so o codigo do candidato).
    exec_globals = {"__file__": cand_path}
    try:
        with _Quiet():
            exec(compile(code_bytes, cand_path, "exec"), exec_globals)
            fn = exec_globals[entry_point]
        for i, inp in enumerate(inputs):
            try:
                alarm.arm(time_limits[i])
                try:
                    with _Quiet():
                        out = fn(*inp)
                finally:
                    alarm.disarm()
                exp = expected[i]
                exact_match = out == exp

                # ---------------- special oracles (oficial) ----------------
                if dataset == "mbpp":
                    if "are_equivalent" == entry_point:  # Mbpp/164
                        exact_match = exact_match or True
                    elif "sum_div" == entry_point:  # Mbpp/295
                        exact_match = exact_match or out == 0
                    elif "surface_Area" == entry_point:  # Mbpp/581
                        exact_match = exact_match or abs(out - _surface_Area(*inp)) <= atol
                    elif "digit_distance_nums" == entry_point:  # Mbpp/558
                        exact_match = exact_match or out == _digit_distance_nums(*inp)
                    elif entry_point in SPEC["set_eq_tasks"]:
                        exact_match = set(out) == set(exp)
                    elif entry_point in SPEC["not_none_tasks"]:
                        if isinstance(out, bool):
                            exact_match = out == exp
                        else:
                            exact_match = exp == (out is not None)
                if dataset == "humaneval":
                    if "find_zero" == entry_point:  # HumanEval/32
                        assert abs(_poly(*inp, out)) <= atol
                        details[i] = True
                        progress += 1
                        continue
                # -----------------------------------------------------------

                if atol == 0 and _is_floats(exp):
                    atol = 1e-6  # oficial: forca atol para comparacao de floats
                if not exact_match and atol != 0:
                    assert type(out) == type(exp)
                    if isinstance(exp, (list, tuple)):
                        assert len(out) == len(exp)
                    assert _allclose(out, exp, 1e-07, atol)
                else:
                    assert exact_match
            except BaseException:
                details[i] = False
                progress += 1
                if fast_check:
                    raise
                continue
            details[i] = True
            progress += 1
        stat = "pass"
    except TimeoutException:
        stat = "timeout"
    except BaseException:
        stat = "fail"
    finish({"stat": stat, "details": details[:progress]})


def _main():
    spec_path, result_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "rb") as fh:
        spec = pickle.load(fh)
    # Nonce so em variavel local/closure (nunca em os.environ nem em globais do __main__).
    nonce = os.environ.pop("_SBX_NONCE", "")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    result_fd = os.open(result_path, flags)  # aberto antes do guard (open fica None)
    write, exit_, dumps = os.write, os._exit, json.dumps

    def finish(payload):
        payload = dict(payload)
        payload["nonce"] = nonce
        write(result_fd, dumps(payload).encode("utf-8"))
        exit_(0)

    cand_path = spec.get("cand_path")
    code_bytes = b""
    if cand_path:
        with open(cand_path, "rb") as fh:
            code_bytes = fh.read()
    for path in (spec_path, cand_path):  # candidato nao le testes nem o proprio arquivo pelo disco
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
    if spec["mode"] == "groundtruth":
        _run_groundtruth(spec, result_path)
    else:
        _run_check(spec, finish, code_bytes, cand_path)


_main()
'''


def _run_evalplus_runner(
    spec: dict[str, Any], *, timeout_s: float, max_memory_mb: int
) -> tuple[bool, str, dict[str, Any]]:
    """Roda `_EVALPLUS_RUNNER_TEMPLATE` num subprocesso descartável. Retorna `(timed_out, stderr, spec)`;
    o conteúdo do arquivo de resultado (bytes ou None) e o exit code voltam em `spec['_result']` e
    `spec['_exit_code']`, pois o diretório temporário é apagado ao sair.

    Modo `check`: o candidato vai para `cand.py` (fora do pickle do spec) e o resultado só vale se trouxer o
    nonce aleatório desta execução (`spec['_result']` fica `None` caso contrário e `spec['_forged']` = True)."""
    import json as _json
    import pickle as _pickle

    limit_bytes = int(max_memory_mb) * 1024 * 1024 if max_memory_mb > 0 else 0
    spec = dict(spec)
    spec["max_mem_bytes"] = limit_bytes
    nonce = secrets.token_hex(16)
    is_check = spec.get("mode") == "check"
    with tempfile.TemporaryDirectory(prefix="sandbox_ep_") as tmpdir:
        tmp_path = Path(tmpdir)
        runner_path = tmp_path / "_ep_runner.py"
        spec_path = tmp_path / "spec.pkl"
        result_path = tmp_path / "result.bin"
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        runner_path.write_text(_EVALPLUS_RUNNER_TEMPLATE, encoding="utf-8")
        disk_spec = dict(spec)
        if is_check:
            cand_path = work_dir / "cand.py"
            cand_path.write_text(str(spec["code"]), encoding="utf-8")
            disk_spec.pop("code", None)
            disk_spec["cand_path"] = str(cand_path)
        with spec_path.open("wb") as fh:
            _pickle.dump(disk_spec, fh)
        env = _child_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env[_CHILD_NONCE_ENV] = nonce
        proc = _popen_sandboxed(
            [sys.executable, "-I", str(runner_path), str(spec_path), str(result_path)],
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )
        _, stderr, timed_out = _communicate_capped(proc, timeout=timeout_s)
        spec["_exit_code"] = proc.returncode
        raw = result_path.read_bytes() if result_path.exists() else None
        spec["_forged"] = False
        if is_check and raw:
            try:
                parsed = _json.loads(raw.decode("utf-8"))
                valid = isinstance(parsed, dict) and parsed.get("nonce") == nonce
            except Exception:
                valid = False
            if not valid:
                raw, spec["_forged"] = None, True
        spec["_result"] = raw
        return timed_out, (stderr or "")[-2000:], spec


def compute_evalplus_groundtruth(
    code: str,
    *,
    entry_point: str,
    base_input: list[Any],
    plus_input: list[Any],
    output_not_none: bool = False,
    timeout_s: float = EVALPLUS_GROUNDTRUTH_TIMEOUT_S,
    max_memory_mb: int = EVALPLUS_MAX_MEMORY_MB,
) -> dict[str, list[Any]]:
    """Executa a solução canônica (`prompt + canonical_solution`) em todas as entradas e devolve
    `{"base", "base_time", "plus", "plus_time"}` — equivalente a `get_groundtruth` do EvalPlus oficial."""
    import pickle as _pickle

    timed_out, stderr, spec = _run_evalplus_runner(
        {
            "mode": "groundtruth",
            "code": code,
            "entry_point": entry_point,
            "base_input": base_input,
            "plus_input": plus_input,
            "output_not_none": bool(output_not_none),
        },
        timeout_s=timeout_s,
        max_memory_mb=max_memory_mb,
    )
    raw = spec.get("_result")
    if timed_out or not raw:
        raise RuntimeError(
            f"Falha ao calcular a saída esperada (groundtruth) de '{entry_point}': "
            f"{'timeout' if timed_out else stderr.strip()[-500:] or 'sem resultado'}"
        )
    return _pickle.loads(raw)


def evalplus_untrusted_check(
    dataset: str,
    code: str,
    inputs: list[Any],
    entry_point: str,
    expected: list[Any],
    atol: float,
    ref_time: list[float],
    *,
    fast_check: bool = True,
    min_time_limit: float = EVALPLUS_DEFAULT_MIN_TIME_LIMIT_S,
    gt_time_limit_factor: float = EVALPLUS_DEFAULT_GT_TIME_LIMIT_FACTOR,
    max_memory_mb: int = EVALPLUS_MAX_MEMORY_MB,
) -> tuple[str, list[bool], bool]:
    """Equivalente a `untrusted_check` do EvalPlus. Retorna `(stat, details, memory_exceeded)` com
    `stat` em {"pass", "fail", "timeout"}. O tempo do processo inteiro é
    `min(60, soma dos limites por teste) + 1 (+1 sem fast_check)`, como no oficial."""
    import json as _json

    time_limits = [max(min_time_limit, gt_time_limit_factor * t) for t in ref_time]
    timeout = min(EVALPLUS_TIMEOUT_PER_TASK_S, sum(time_limits)) + 1.0
    if not fast_check:
        timeout += 1.0
    timed_out, stderr, spec = _run_evalplus_runner(
        {
            "mode": "check",
            "dataset": dataset,
            "code": code,
            "entry_point": entry_point,
            "inputs": inputs,
            "expected": expected,
            "time_limits": time_limits,
            "atol": atol,
            "fast_check": fast_check,
            "set_eq_tasks": MBPP_OUTPUT_SET_EQ_TASKS,
            "not_none_tasks": MBPP_OUTPUT_NOT_NONE_TASKS,
        },
        timeout_s=timeout + 1.0,
        max_memory_mb=max_memory_mb,
    )
    raw = spec.get("_result")
    exit_code = spec.get("_exit_code")
    mem = "MemoryError" in stderr or exit_code in (-9, 137)
    if spec.get("_forged"):
        return "fail", [], mem
    if not raw:
        # Sem resultado: estourou o tempo (oficial: stat desconhecido -> TIMEOUT) ou o processo morreu.
        return ("timeout" if timed_out else "fail"), [], mem
    res = _json.loads(raw.decode("utf-8"))
    stat, details = str(res["stat"]), [bool(d) for d in res["details"]]
    if stat == "pass" and (len(details) != len(inputs) or not all(details)):
        stat = "fail"
    return stat, details, mem


def check_evalplus_solution(
    candidate_text_or_code: str,
    *,
    dataset: str,
    entry_point: str,
    base_input: list[Any],
    plus_input: list[Any],
    groundtruth: dict[str, list[Any]],
    atol: float = 0.0,
    base_only: bool = False,
    min_time_limit: float = EVALPLUS_DEFAULT_MIN_TIME_LIMIT_S,
    gt_time_limit_factor: float = EVALPLUS_DEFAULT_GT_TIME_LIMIT_FACTOR,
    max_memory_mb: int = EVALPLUS_MAX_MEMORY_MB,
) -> SandboxResult:
    """Avalia um candidato como `check_correctness` do EvalPlus: passa só se TODOS os testes base E plus
    passam. Para economizar tempo, os testes plus são pulados quando os base já falharam (o resultado
    final, pass/fail, é idêntico). `dataset` é "humaneval" ou "mbpp"."""
    code = extract_python_code(candidate_text_or_code, entry_point=entry_point)
    t0 = time.perf_counter()
    if not code.strip():
        return SandboxResult(False, False, False, 1, "", "Empty solution code", 0.0, "EmptyCode")

    stages = [("base", base_input, groundtruth["base"], groundtruth["base_time"])]
    if not base_only:
        stages.append(("plus", plus_input, groundtruth["plus"], groundtruth["plus_time"]))
    for name, inputs, expected, ref_time in stages:
        stat, details, mem = evalplus_untrusted_check(
            dataset, code, inputs, entry_point, expected, atol, ref_time,
            min_time_limit=min_time_limit, gt_time_limit_factor=gt_time_limit_factor,
            max_memory_mb=max_memory_mb,
        )
        if stat != "pass":
            err = "TimeoutError" if stat == "timeout" else ("MemoryError" if mem else "WrongAnswer")
            return SandboxResult(
                passed=False,
                timed_out=(stat == "timeout"),
                memory_exceeded=mem,
                exit_code=1,
                stdout="",
                stderr=f"falhou nos testes {name} (teste {max(len(details) - 1, 0)} de {len(inputs)})",
                elapsed_s=time.perf_counter() - t0,
                error_type=err,
            )
    return SandboxResult(True, False, False, 0, "", "", time.perf_counter() - t0, None)


def _normalize_output(text: str) -> str:
    """Normalize trailing whitespace per line and trailing newlines for competitive programming I/O."""
    lines = [line.rstrip() for line in (text or "").strip().splitlines()]
    return "\n".join(lines)


def check_solution(
    candidate_text_or_code: str,
    *,
    test_code: str | None = None,
    entry_point: str | None = None,
    io_examples: list[dict[str, str]] | None = None,
    timeout_s: float = 4.0,
    max_memory_mb: int = 512,
    fn_name: str | None = None,
) -> SandboxResult:
    """Verify a candidate solution against either:
    - Unit test assertions (`test_code`, optionally calling `check(entry_point)`), or
    - Competitive programming input/output pairs (`io_examples = [{"input": ..., "output": ...}, ...]`).

    Com `io_examples`, todos os testes rodam num único subprocesso, param no primeiro que falha e
    seguem o LiveCodeBench oficial (ver `run_io_tests_in_sandbox`). `fn_name` ativa o modo funcional
    (LeetCode); `timeout_s` passa a ser o limite por teste e `max_memory_mb` o RLIMIT_AS do processo.
    """
    code = extract_python_code(candidate_text_or_code, entry_point=entry_point or fn_name)
    if not code.strip():
        return SandboxResult(False, False, False, 1, "", "Empty solution code", 0.0, "EmptyCode")
    if not io_examples and not test_code:
        # sem teste nenhum o script só carregaria a solução e sairia com 0: isso não é acerto
        return SandboxResult(False, False, False, 1, "", "No tests for this problem", 0.0, "NoTests")

    if io_examples:
        return run_io_tests_in_sandbox(
            code,
            [str(c.get("input", "")) for c in io_examples],
            [str(c.get("output", "")) for c in io_examples],
            fn_name=fn_name,
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
        )

    tests_script = f"{test_code}\n"
    if entry_point and f"check({entry_point})" not in test_code and "def check(" in test_code:
        tests_script += f"\ncheck({entry_point})\n"
    # Código 0 não basta: a solução pode encerrar o processo antes dos testes (sys.exit no bloco __main__).
    # O candidato roda em `cand.py` (namespace limpo, `__file__` sem os testes) e o marcador de "testes ok"
    # leva um nonce aleatório que só o runner conhece (via ambiente, descartado antes do candidato).
    nonce = secrets.token_hex(16)
    marker = f"__tests_done_{nonce}__"
    res = _run_script_in_sandbox(
        code,
        tests_code=tests_script,
        nonce=nonce,
        timeout_s=timeout_s,
        max_memory_mb=max_memory_mb,
    )
    if res.passed and marker not in res.stdout:
        return dataclasses.replace(res, passed=False, error_type="ExitBeforeTests")
    return res
