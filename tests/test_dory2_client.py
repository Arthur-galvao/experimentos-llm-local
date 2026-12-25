"""CPU tests for lib.dory2_client and scripts.dory2_client using a local fake HTTP server."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_client import (
    Dory2ClientError,
    format_benchmark_report,
    format_raw_completion,
    generate,
    list_models,
    normalize_base_url,
    percentile,
    run_benchmark,
    split_reasoning_and_content,
)
from scripts.dory2_client import main as cli_main


class FakeDoryServer:
    """In-process OpenAI-compatible fake server for testing llama.cpp & vLLM flows."""

    def __init__(self) -> None:
        self.mode: str = "vllm_parsed"
        self.sleep_s: float = 0.0
        self.fail_first_n: int = 0
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._attempt = 0

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": [{"id": "dory"}]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw) if raw else {}
                with parent._lock:
                    parent._attempt += 1
                    attempt = parent._attempt
                    parent.requests.append(
                        {
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "body": body,
                        }
                    )

                if parent.sleep_s > 0:
                    time.sleep(parent.sleep_s)

                if parent.mode == "error_500":
                    self._send_json(500, {"error": "internal server error"})
                    return

                model = body.get("model", "dory")
                thinking = body.get("chat_template_kwargs", {}).get("enable_thinking", True)

                if parent.mode == "flaky_503":
                    if attempt <= parent.fail_first_n:
                        self._send_json(503, {"error": "temporarily unavailable"})
                        return
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-recovered",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "recovered"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                        },
                    )
                    return

                if parent.mode == "vllm_parsed":
                    msg: dict[str, Any] = {"role": "assistant", "content": "391"}
                    usage: dict[str, Any] = {
                        "prompt_tokens": 12,
                        "completion_tokens": 25 if thinking else 4,
                    }
                    if thinking:
                        msg["reasoning_content"] = "17 * 23 = 17*20 + 17*3 = 340 + 51 = 391"
                        usage["completion_tokens_details"] = {"reasoning_tokens": 21}
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-test",
                            "model": model,
                            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": usage,
                        },
                    )
                    return

                if parent.mode == "llamacpp_parsed":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-llama",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "check step by step",
                                        "content": "Final answer.",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 18},
                        },
                    )
                    return

                if parent.mode == "inline_think":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-inline",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "<think>Step A\nStep B</think>\nResult is 42.",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 16},
                        },
                    )
                    return

                if parent.mode == "prompt_injected_think":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-injected",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "Implicit think block</think>\nClean answer",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 14},
                        },
                    )
                    return

                if parent.mode == "truncated_think":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-trunc",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "<think>Still thinking when budget ended...",
                                    },
                                    "finish_reason": "length",
                                }
                            ],
                            "usage": {"prompt_tokens": 15, "completion_tokens": 64},
                        },
                    )
                    return

                if parent.mode == "empty_content":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-empty",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "   \n"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        },
                    )
                    return

                if parent.mode == "timings_fallback":
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-timings",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "timings": {"prompt_n": 7, "predicted_n": 3},
                        },
                    )
                    return

                protocol_modes: dict[str, tuple[dict[str, Any], str | None]] = {
                    "finish_abort": (
                        {"role": "assistant", "content": "partial"},
                        "abort",
                    ),
                    "finish_error": (
                        {"role": "assistant", "content": "partial"},
                        "error",
                    ),
                    "finish_missing": (
                        {"role": "assistant", "content": "partial"},
                        None,
                    ),
                    "implicit_length_no_tags": (
                        {
                            "role": "assistant",
                            "content": "draft reasoning stopped at the token budget",
                        },
                        "length",
                    ),
                    "multiple_close_think": (
                        {
                            "role": "assistant",
                            "content": (
                                "<think>first draft</think> leaked middle</think>\n"
                                "```python\nprint(1)\n```"
                            ),
                        },
                        "stop",
                    ),
                    "fenced_literal_close": (
                        {
                            "role": "assistant",
                            "content": (
                                "<think>short reasoning</think>\n"
                                "```python\nx = \"</think>\"\nprint(x)\n```"
                            ),
                        },
                        "stop",
                    ),
                }
                if parent.mode in protocol_modes:
                    msg, finish_reason = protocol_modes[parent.mode]
                    choice: dict[str, Any] = {"index": 0, "message": msg}
                    if finish_reason is not None:
                        choice["finish_reason"] = finish_reason
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-{parent.mode}",
                            "model": model,
                            "choices": [choice],
                            "usage": {"prompt_tokens": 6, "completion_tokens": 12},
                        },
                    )
                    return

                self._send_json(400, {"error": f"unknown mode {parent.mode}"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture()
def fake_server() -> FakeDoryServer:
    srv = FakeDoryServer()
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080/v1"
    assert normalize_base_url("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080/v1"
    assert (
        normalize_base_url("http://127.0.0.1:8080/v1/chat/completions")
        == "http://127.0.0.1:8080/v1"
    )
    with pytest.raises(ValueError):
        normalize_base_url("   ")


def test_split_and_format_raw_completion() -> None:
    content, reasoning = split_reasoning_and_content("<think>a</think>\nb")
    assert content == "b"
    assert reasoning == "a"
    assert format_raw_completion(reasoning, content) == "<think>\na\n</think>\nb"
    assert format_raw_completion("", "plain") == "plain"


def test_generate_vllm_parsed_and_payload(fake_server: FakeDoryServer) -> None:
    res = generate(
        "What is 17 * 23?",
        base_url=fake_server.base_url,
        model="dory",
        max_tokens=256,
        seed=7,
        thinking=True,
        temperature=1.0,
        top_p=0.95,
        num_loops=2,
    )
    assert res["content"] == "391"
    assert "340 + 51" in res["reasoning"]
    assert res["prompt_tokens"] == 12
    assert res["completion_tokens"] == 25
    assert res["reasoning_tokens"] == 21
    assert res["elapsed_s"] >= 0.0
    assert res["truncated"] is False
    assert res["empty"] is False

    req = fake_server.requests[-1]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer EMPTY"
    assert req["body"]["model"] == "dory"
    assert req["body"]["max_tokens"] == 256
    assert req["body"]["seed"] == 7
    assert req["body"]["temperature"] == 1.0
    assert req["body"]["top_p"] == 0.95
    assert req["body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert req["body"]["vllm_xargs"] == {"num_loops": 2}


def test_generate_thinking_disabled(fake_server: FakeDoryServer) -> None:
    res = generate(
        "What is 17 * 23?",
        base_url=fake_server.base_url.removesuffix("/v1"),
        model="dory",
        max_tokens=64,
        seed=1,
        thinking=False,
    )
    assert res["content"] == "391"
    assert res["reasoning"] == ""
    assert res["reasoning_tokens"] is None
    assert fake_server.requests[-1]["body"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }


def test_generate_llamacpp_reasoning_tokens_none(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "llamacpp_parsed"
    res = generate(
        "Explain.",
        base_url=fake_server.base_url,
        model="dory",
        max_tokens=128,
        seed=42,
    )
    assert res["content"] == "Final answer."
    assert res["reasoning"] == "check step by step"
    assert res["prompt_tokens"] == 10
    assert res["completion_tokens"] == 18
    assert res["reasoning_tokens"] is None
    assert res["truncated"] is False
    assert res["empty"] is False


def test_generate_inline_and_injected_think_tags(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "inline_think"
    res = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=64, seed=1)
    assert res["content"] == "Result is 42."
    assert res["reasoning"] == "Step A\nStep B"
    assert res["reasoning_tokens"] is None

    fake_server.mode = "prompt_injected_think"
    res2 = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=64, seed=2)
    assert res2["content"] == "Clean answer"
    assert res2["reasoning"] == "Implicit think block"


def test_generate_truncated_and_empty_and_timings(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "truncated_think"
    res = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=64, seed=1)
    assert res["truncated"] is True
    assert res["empty"] is True
    assert res["content"] == ""
    assert "Still thinking" in res["reasoning"]

    fake_server.mode = "empty_content"
    res2 = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=64, seed=1)
    assert res2["truncated"] is False
    assert res2["empty"] is True

    fake_server.mode = "timings_fallback"
    res3 = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=64, seed=1)
    assert res3["prompt_tokens"] == 7
    assert res3["completion_tokens"] == 3
    assert res3["reasoning_tokens"] is None


def test_generate_retries_and_errors(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "flaky_503"
    fake_server.fail_first_n = 1
    res = generate(
        "p",
        base_url=fake_server.base_url,
        model="dory",
        max_tokens=32,
        seed=1,
        retries=2,
        retry_backoff_s=0.01,
    )
    assert res["content"] == "recovered"
    assert len(fake_server.requests) == 2

    fake_server.mode = "error_500"
    with pytest.raises(Dory2ClientError) as exc_info:
        generate("p", base_url=fake_server.base_url, model="dory", max_tokens=32, seed=1)
    assert exc_info.value.status_code == 500

    with pytest.raises(ValueError):
        generate(
            "p",
            base_url=fake_server.base_url,
            model="dory",
            max_tokens=32,
            seed=1,
            num_loops=5,
        )


def test_generate_rejects_invalid_or_missing_finish_reason(fake_server: FakeDoryServer) -> None:
    for mode in ("finish_abort", "finish_error", "finish_missing"):
        fake_server.mode = mode
        with pytest.raises(Dory2ClientError, match="finish_reason"):
            generate("p", base_url=fake_server.base_url, model="dory", max_tokens=32, seed=1)


def test_generate_length_without_reasoning_or_tags_is_truncated_draft(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "implicit_length_no_tags"
    res = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=32, seed=1)
    assert res["finish_reason"] == "length"
    assert res["truncated"] is True
    assert res["empty"] is True
    assert res["content"] == ""
    assert res["reasoning"] == "draft reasoning stopped at the token budget"


def test_generate_final_continuation_length_keeps_final_content(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "implicit_length_no_tags"
    res = generate(
        "p",
        base_url=fake_server.base_url,
        model="dory",
        max_tokens=32,
        seed=1,
        extra_body={"add_generation_prompt": False, "continue_final_message": "content"},
    )
    assert res["finish_reason"] == "length"
    assert res["content"] == "draft reasoning stopped at the token budget"
    assert res["reasoning"] == ""
    assert res["empty"] is False


def test_generate_multiple_close_uses_final_close_and_preserves_fenced_literal(
    fake_server: FakeDoryServer,
) -> None:
    fake_server.mode = "multiple_close_think"
    res = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=32, seed=1)
    assert res["content"] == "```python\nprint(1)\n```"
    assert "leaked middle" in res["reasoning"]
    assert "leaked middle" not in res["content"]

    fake_server.mode = "fenced_literal_close"
    res2 = generate("p", base_url=fake_server.base_url, model="dory", max_tokens=32, seed=1)
    assert res2["content"] == '```python\nx = "</think>"\nprint(x)\n```'
    assert res2["reasoning"] == "short reasoning"


def test_list_models_and_percentile(fake_server: FakeDoryServer) -> None:
    assert list_models(fake_server.base_url) == ["dory"]
    assert percentile([], 50.0) == 0.0
    assert percentile([10.0], 95.0) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 95.0) == pytest.approx(3.85)


def test_run_benchmark_concurrency_and_report(fake_server: FakeDoryServer) -> None:
    fake_server.mode = "vllm_parsed"
    fake_server.sleep_s = 0.05

    report = run_benchmark(
        ["prompt A", "prompt B"],
        base_url=fake_server.base_url,
        model="dory",
        max_tokens=64,
        concurrency=4,
        total_requests=8,
        warmup=1,
        seed=100,
    )
    assert report["succeeded"] == 8
    assert report["failed"] == 0
    assert report["completion_tokens_total"] == 8 * 25
    assert report["reasoning_tokens_total"] == 8 * 21
    assert report["throughput_tok_s"] > 0.0
    assert report["latency_s"]["p50"] >= 0.04
    assert report["latency_s"]["p95"] >= report["latency_s"]["p50"]
    # 8 requests * 0.05s at concurrency 4 should take ~0.10s, well below sequential 0.40s
    assert report["wall_time_s"] < 0.35
    # 1 warmup + 8 measured requests
    assert len(fake_server.requests) == 9

    table = format_benchmark_report([report])
    assert "p50_s" in table
    assert "p95_s" in table
    assert "agg_tok/s" in table


def test_cli_subcommands_and_jsonl(
    fake_server: FakeDoryServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli_main(["models", "--base-url", fake_server.base_url, "--json"]) == 0
    out_models = json.loads(capsys.readouterr().out)
    assert out_models == {"models": ["dory"]}

    assert (
        cli_main(
            [
                "generate",
                "--base-url",
                fake_server.base_url,
                "--model",
                "dory",
                "--prompt",
                "What is 17 * 23?",
                "--max-tokens",
                "64",
                "--json",
            ]
        )
        == 0
    )
    out_gen = json.loads(capsys.readouterr().out)
    assert out_gen["content"] == "391"
    assert out_gen["reasoning_tokens"] == 21

    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        json.dumps({"task_id": "t1", "prompt": "P1"})
        + "\n"
        + json.dumps({"task_id": "t2", "prompt": "P2"})
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "bench.json"

    assert (
        cli_main(
            [
                "benchmark",
                "--base-url",
                fake_server.base_url,
                "--model",
                "dory",
                "--prompts-jsonl",
                str(tasks_path),
                "--concurrency",
                "1,2",
                "--requests",
                "4",
                "--max-tokens",
                "64",
                "--json-out",
                str(out_json),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "Dory2 Benchmark" in stdout
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert [r["concurrency"] for r in saved["reports"]] == [1, 2]
    assert all(r["succeeded"] == 4 for r in saved["reports"])


def test_cli_benchmark_all_failed_returns_nonzero(
    fake_server: FakeDoryServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_server.mode = "error_500"
    rc = cli_main(
        [
            "benchmark",
            "--base-url",
            fake_server.base_url,
            "--model",
            "dory",
            "--concurrency",
            "1",
            "--requests",
            "3",
            "--max-tokens",
            "16",
        ]
    )
    assert rc == 1
    assert "0/3" in capsys.readouterr().out


def test_cli_module_invocation(fake_server: FakeDoryServer) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_client",
            "models",
            "--base-url",
            fake_server.base_url,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "dory"
