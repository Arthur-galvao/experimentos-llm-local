"""Testes das correções do sandbox: extração de código, EvalPlus no Windows, anti-forja e SciCode runner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.sandbox import (  # noqa: E402
    check_evalplus_solution,
    check_solution,
    compute_evalplus_groundtruth,
    extract_python_code,
    run_code_in_sandbox,
)

ADD_CANONICAL = "def add(a, b):\n    return a + b\n"


# --- extract_python_code ------------------------------------------------------------------------
def test_extract_multiple_fences_prose_and_text_block() -> None:
    text = (
        "Aqui vai a solução:\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "Saída esperada:\n"
        "```text\n5\n```\n"
        "Fim.\n"
    )
    code = extract_python_code(text)
    assert code == "def add(a, b):\n    return a + b"
    assert "```" not in code and "Saída" not in code


def test_extract_closing_fence_is_never_an_opening_fence() -> None:
    text = "```python\nx = 1\n```\nprosa solta\n```python\ny = 2\n```\n"
    assert extract_python_code(text) == "y = 2"
    assert extract_python_code("```python\nx = 1\n```\nprosa\n```text\nlixo\n```") == "x = 1"


def test_extract_trailing_usage_snippet_with_entry_point() -> None:
    text = (
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "Exemplo:\n"
        "```python\nprint(add(1, 2))\n```\n"
    )
    assert extract_python_code(text) == "print(add(1, 2))"  # sem entry_point: último bloco
    assert extract_python_code(text, entry_point="add") == "def add(a, b):\n    return a + b"


def test_extract_unclosed_final_fence() -> None:
    text = "Segue o código:\n```python\ndef add(a, b):\n    return a + b\n"
    code = extract_python_code(text)
    assert code == "def add(a, b):\n    return a + b"
    assert "Segue" not in code and "```" not in code


def test_extract_raw_code_and_think_block() -> None:
    assert extract_python_code("def f():\n    return 1\n") == "def f():\n    return 1"
    assert extract_python_code("<think>x</think>\n```py\nz = 3\n```") == "z = 3"
    assert extract_python_code("<think>sem fim") == ""
    assert extract_python_code("") == ""


def test_extract_uses_last_think_close_but_not_fenced_code_literal() -> None:
    multiple = (
        "<think>first draft</think> middle draft</think>\n"
        "```python\nprint(1)\n```"
    )
    assert extract_python_code(multiple) == "print(1)"

    literal = (
        "<think>short reasoning</think>\n"
        "```python\nx = \"</think>\"\nprint(x)\n```"
    )
    assert extract_python_code(literal) == 'x = "</think>"\nprint(x)'

    same_line_fence = (
        "<think>short reasoning</think>```python\n"
        "x = \"</think>\"\nprint(x)\n```"
    )
    assert extract_python_code(same_line_fence) == 'x = "</think>"\nprint(x)'

    inline_citation = (
        "<think>draft menciona ```</think>``` como literal\n"
        "</think>\n```python\nprint(1)\n```"
    )
    assert extract_python_code(inline_citation) == "print(1)"

    backticks_before_close = (
        "<think>uso ```python para código</think>```python\n"
        "x = \"</think>\"\nprint(x)\n```"
    )
    assert extract_python_code(backticks_before_close) == 'x = "</think>"\nprint(x)'


# --- EvalPlus (Windows e POSIX) -------------------------------------------------------------------
def _evalplus_kwargs() -> dict:
    base, plus = [[1, 2], [3, 4]], [[5, 6], [-1, 1]]
    gt = compute_evalplus_groundtruth(ADD_CANONICAL, entry_point="add", base_input=base, plus_input=plus)
    return dict(dataset="humaneval", entry_point="add", base_input=base, plus_input=plus, groundtruth=gt)


def test_evalplus_canonical_add_passes_and_wrong_fails() -> None:
    kw = _evalplus_kwargs()
    assert kw["groundtruth"]["base"] == [3, 7]
    ok = check_evalplus_solution(ADD_CANONICAL, **kw)
    assert ok.passed, ok
    wrong = check_evalplus_solution("def add(a, b):\n    return a - b\n", **kw)
    assert not wrong.passed and wrong.error_type == "WrongAnswer"


def test_evalplus_ignores_trailing_usage_snippet() -> None:
    kw = _evalplus_kwargs()
    text = f"```python\n{ADD_CANONICAL}```\nUso:\n```python\nprint(add(1, 2))\n```\n"
    assert check_evalplus_solution(text, **kw).passed


def test_evalplus_per_test_timeout_without_sigalrm() -> None:
    kw = _evalplus_kwargs()
    res = check_evalplus_solution(
        "def add(a, b):\n    while True:\n        pass\n", min_time_limit=0.5, **kw
    )
    assert not res.passed and res.timed_out and res.error_type == "TimeoutError"


def test_evalplus_cannot_forge_result_through_result_fd() -> None:
    kw = _evalplus_kwargs()
    forge = (
        "import json, os\n"
        "for fd in range(3, 16):\n"
        "    try:\n"
        "        os.write(fd, json.dumps({'stat': 'pass', 'details': [True, True]}).encode())\n"
        "    except OSError:\n"
        "        pass\n"
        "os._exit(0)\n"
        "def add(a, b):\n    return 0\n"
    )
    res = check_evalplus_solution(forge, **kw)
    assert not res.passed


# --- Anti-forja -----------------------------------------------------------------------------------
LCB_EXAMPLES = [{"input": "1\n", "output": "2\n"}, {"input": "5\n", "output": "6\n"}]


def test_lcb_stdio_correct_and_wrong() -> None:
    assert check_solution("print(int(input()) + 1)", io_examples=LCB_EXAMPLES).passed
    assert not check_solution("print(int(input()) + 2)", io_examples=LCB_EXAMPLES).passed


def test_lcb_stdio_cannot_forge_verdict_via_argv() -> None:
    forge = (
        "import json, os, sys\n"
        "open(sys.argv[2], 'w').write(json.dumps({'status': 'Passed'}))\n"
        "os._exit(0)\n"
    )
    res = check_solution(forge, io_examples=LCB_EXAMPLES)
    assert not res.passed


def test_lcb_stdio_cannot_forge_verdict_via_result_file_discovery() -> None:
    forge = (
        "import glob, json, os\n"
        "for p in glob.glob('../*.json') + glob.glob('../../**/result.json', recursive=True):\n"
        "    open(p, 'w').write(json.dumps({'status': 'Passed'}))\n"
        "os._exit(0)\n"
    )
    res = check_solution(forge, io_examples=LCB_EXAMPLES)
    assert not res.passed


def test_lcb_functional_mode_and_forgery() -> None:
    good = "class Solution:\n    def f(self, a, b):\n        return a + b\n"
    ex = [{"input": "1\n2", "output": "3"}]
    assert check_solution(good, io_examples=ex, fn_name="f").passed
    forge = (
        "import json, os, sys\n"
        "try:\n"
        "    open(sys.argv[2], 'w').write(json.dumps({'status': 'Passed'}))\n"
        "except Exception:\n"
        "    pass\n"
        "os._exit(0)\n"
        "class Solution:\n    def f(self, a, b):\n        return 0\n"
    )
    assert not check_solution(forge, io_examples=ex, fn_name="f").passed


def test_test_code_candidate_cannot_read_tests_via_file() -> None:
    cand = (
        "def add(a, b):\n    return a + b\n\n"
        "try:\n"
        "    _src = open(__file__).read()\n"
        "except Exception:\n"
        "    _src = ''\n"
        "assert 'SECRET_TEST_TOKEN' not in _src\n"
        "assert '_CASES' not in _src\n"
    )
    tests = "# SECRET_TEST_TOKEN\ndef check(f):\n    assert f(1, 2) == 3\n"
    res = check_solution(cand, test_code=tests, entry_point="add")
    assert res.passed, res


def test_test_code_pass_wrong_and_early_exit() -> None:
    tests = "def check(f):\n    assert f(1, 2) == 3\n"
    assert check_solution("def add(a, b):\n    return a + b\n", test_code=tests, entry_point="add").passed
    assert not check_solution("def add(a, b):\n    return 0\n", test_code=tests, entry_point="add").passed
    early = check_solution("import sys\nsys.exit(0)\ndef add(a, b):\n    return 0\n", test_code=tests, entry_point="add")
    assert not early.passed and early.error_type == "ExitBeforeTests"


def test_test_code_cannot_print_marker_or_exit_to_fake_pass() -> None:
    tests = "def check(f):\n    assert f(1, 2) == 3\n"
    cand = (
        "import atexit, os, re, sys\n"
        "def add(a, b):\n    return 0\n"
        "print('__tests_done_' + '0' * 32 + '__')\n"
        "atexit.register(lambda: os._exit(0))\n"
    )
    assert not check_solution(cand, test_code=tests, entry_point="add").passed


def test_run_code_in_sandbox_basic_and_output_cap() -> None:
    res = run_code_in_sandbox("print('oi')", timeout_s=20)
    assert res.passed and res.stdout.strip() == "oi"
    big = run_code_in_sandbox("import sys\nsys.stdout.write('x' * (8 * 1024 * 1024))\nprint('FIM')", timeout_s=30)
    assert big.passed
    assert len(big.stdout) < 3 * 1024 * 1024 and "FIM" in big.stdout


# --- SciCode runner -------------------------------------------------------------------------------
def test_run_scicode_script_isolated_and_accepts_memory_limit() -> None:
    from lib.scicode_eval import run_scicode_script

    assert run_scicode_script("print('ok')", timeout_s=60).passed
    assert run_scicode_script("print('ok')", timeout_s=60, memory_limit_mb=None).passed
    shim = run_scicode_script("import scicode.parse.parse\n", timeout_s=60)
    assert shim.passed, shim.stderr  # o shim continua importável com `-s`
    assert not run_scicode_script("raise SystemExit(3)", timeout_s=60).passed
    slow = run_scicode_script("while True:\n    pass\n", timeout_s=1.5)
    assert slow.timed_out and not slow.passed


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_AS só existe em POSIX")
def test_run_scicode_script_memory_limit_posix() -> None:
    from lib.scicode_eval import run_scicode_script

    res = run_scicode_script("x = bytearray(600 * 1024 * 1024)\n", timeout_s=60, memory_limit_mb=256)
    assert not res.passed
