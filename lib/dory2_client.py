"""Stdlib HTTP OpenAI-compatible client for Dory2.0 (llama.cpp and vLLM).

Targets local OpenAI-compatible servers configured with the Dory2.0 model
(default alias ``dory`` on llama.cpp ``http://127.0.0.1:8080/v1`` or vLLM
``http://127.0.0.1:8000/v1``). Uses only the Python standard library.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any

from lib.thinking import split_thinking_final

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "dory"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95


class Dory2ClientError(RuntimeError):
    """Error raised when an HTTP or protocol failure occurs talking to the server."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def normalize_base_url(base_url: str) -> str:
    """Return a normalized ``.../v1`` base URL without a trailing slash."""
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("base_url must be non-empty")
    if url.endswith("/v1/chat/completions"):
        return url[: -len("/chat/completions")]
    if url.endswith("/chat/completions"):
        return url[: -len("/chat/completions")]
    if url.endswith("/v1"):
        return url
    return f"{url}/v1"


def split_reasoning_and_content(
    content: str | None,
    reasoning_field: str | None = None,
) -> tuple[str, str]:
    """Separate final answer ``content`` and ``reasoning`` text.

    Supports both:
    - Server-parsed fields (vLLM ``--reasoning-parser nemotron_v3`` and
      llama.cpp ``--reasoning on`` via ``reasoning_content`` / ``reasoning``).
    - Inline ``<think>...</think>`` tags (including truncated ``<think>...``
      without a closing tag and prompt-injected ``<think>`` where only
      ``</think>`` appears in the completion).
    """
    raw_content = content or ""
    if reasoning_field is not None and reasoning_field != "":
        return raw_content, str(reasoning_field)

    final, reasoning, _closed = split_thinking_final(raw_content)
    return final.strip(), reasoning.strip()


def format_raw_completion(reasoning: str, content: str) -> str:
    """Reconstruct raw assistant text including ``<think>...</think>``."""
    if reasoning:
        if content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return f"<think>\n{reasoning}\n</think>"
    return content


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int | None:
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        return int(details["reasoning_tokens"])
    if usage.get("reasoning_tokens") is not None:
        return int(usage["reasoning_tokens"])
    return None


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str = "EMPTY",
    timeout: float = 300.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise Dory2ClientError(
            f"HTTP {exc.code} from {url}: {body[:300]}",
            status_code=exc.code,
            body=body,
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise Dory2ClientError(f"Request failed for {url}: {exc}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise Dory2ClientError(
            f"Invalid JSON from {url}: {exc}",
            body=raw[:300],
        ) from exc
    if not isinstance(parsed, dict):
        raise Dory2ClientError(
            f"Expected JSON object from {url}, got {type(parsed).__name__}",
            body=raw[:300],
        )
    return parsed


def list_models(
    base_url: str = DEFAULT_BASE_URL,
    *,
    timeout: float = 10.0,
    api_key: str = "EMPTY",
) -> list[str]:
    """Return model IDs advertised by ``GET /v1/models``."""
    v1 = normalize_base_url(base_url)
    data = _http_json(f"{v1}/models", method="GET", api_key=api_key, timeout=timeout)
    items = data.get("data", [])
    if not isinstance(items, list):
        return []
    return [str(item["id"]) for item in items if isinstance(item, dict) and "id" in item]


def generate(
    prompt: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2048,
    seed: int = 42,
    thinking: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    system_prompt: str | None = None,
    num_loops: int | None = None,
    timeout: float = 300.0,
    api_key: str = "EMPTY",
    extra_body: dict[str, Any] | None = None,
    retries: int = 0,
    retry_backoff_s: float = 0.5,
) -> dict[str, Any]:
    """Call ``POST /v1/chat/completions`` and return a normalized result dict.

    Returns a dict containing:
    - ``content`` (str): final assistant response
    - ``reasoning`` (str): separated thinking/reasoning text
    - ``prompt_tokens`` (int)
    - ``completion_tokens`` (int)
    - ``reasoning_tokens`` (int | None): ``None`` if not reported by server
    - ``elapsed_s`` (float): wall-clock latency in seconds
    - ``truncated`` (bool): ``True`` when ``finish_reason == "length"``
    - ``empty`` (bool): ``True`` when final ``content`` has no non-whitespace text
    - ``finish_reason`` (str | None)
    - ``model`` (str)
    """
    v1 = normalize_base_url(base_url)
    url = f"{v1}/chat/completions"

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if num_loops is not None:
        if not (1 <= int(num_loops) <= 4):
            raise ValueError(f"num_loops must be in 1..4, got {num_loops}")
        payload["vllm_xargs"] = {"num_loops": int(num_loops)}
    if extra_body:
        payload.update(extra_body)

    last_err: Dory2ClientError | None = None
    data: dict[str, Any] | None = None
    t0 = time.perf_counter()
    for attempt in range(max(0, int(retries)) + 1):
        try:
            t0 = time.perf_counter()
            data = _http_json(
                url,
                method="POST",
                payload=payload,
                api_key=api_key,
                timeout=timeout,
            )
            break
        except Dory2ClientError as exc:
            last_err = exc
            retryable = exc.status_code is None or exc.status_code in (429, 500, 502, 503, 504)
            if not retryable or attempt >= retries:
                raise
            time.sleep(retry_backoff_s * (2**attempt))
    elapsed_s = time.perf_counter() - t0
    if data is None:
        assert last_err is not None
        raise last_err

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise Dory2ClientError("Server response missing non-empty 'choices' list")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "length"):
        raise Dory2ClientError(
            f"Invalid or missing finish_reason in real completion: {finish_reason!r}"
        )
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    if not any(key in message for key in ("content", "reasoning", "reasoning_content")):
        raise Dory2ClientError("Missing assistant message in completion")
    for key in ("content", "reasoning", "reasoning_content"):
        if message.get(key) is not None and not isinstance(message[key], str):
            raise Dory2ClientError(f"Invalid assistant message field: {key}")

    reasoning_field = message.get("reasoning_content")
    if reasoning_field is None:
        reasoning_field = message.get("reasoning")

    raw_content = message.get("content") or ""
    content, reasoning = split_reasoning_and_content(
        raw_content,
        reasoning_field=reasoning_field,
    )
    final_continuation = bool(
        extra_body
        and extra_body.get("add_generation_prompt") is False
        and extra_body.get("continue_final_message") == "content"
    )
    if (
        thinking
        and finish_reason == "length"
        and not final_continuation
        and not reasoning
        and content
        and "<think>" not in raw_content
        and "</think>" not in raw_content
    ):
        # O template pode injetar `<think>` no prompt; nesse modo o servidor pode
        # devolver só o rascunho até max_tokens, sem tag alguma. Nunca tratar esse
        # rascunho como resposta final.
        reasoning = content
        content = ""

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}

    prompt_tokens_raw = usage.get("prompt_tokens", timings.get("prompt_n"))
    completion_tokens_raw = usage.get("completion_tokens", timings.get("predicted_n"))
    if any(type(count) is not int or count < 0 for count in (prompt_tokens_raw, completion_tokens_raw)):
        raise Dory2ClientError("Missing or invalid token counts in completion")
    prompt_tokens = int(prompt_tokens_raw or 0)
    completion_tokens = int(completion_tokens_raw or 0)
    reasoning_tokens = _extract_reasoning_tokens(usage)

    truncated = finish_reason == "length"
    empty = not content.strip()

    return {
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "elapsed_s": float(elapsed_s),
        "truncated": truncated,
        "empty": empty,
        "finish_reason": finish_reason,
        "model": str(data.get("model") or model),
    }


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile ``p`` in ``[0, 100]``."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"p must be in [0, 100], got {p}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def run_benchmark(
    prompts: list[str],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    concurrency: int = 1,
    total_requests: int | None = None,
    warmup: int = 0,
    seed: int = 42,
    thinking: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    num_loops: int | None = None,
    timeout: float = 300.0,
    api_key: str = "EMPTY",
    retries: int = 0,
) -> dict[str, Any]:
    """Run a configurable-concurrency throughput/latency benchmark."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    n_requests = len(prompts) if total_requests is None else int(total_requests)
    if n_requests < 1:
        raise ValueError(f"total_requests must be >= 1, got {n_requests}")

    for i in range(max(0, int(warmup))):
        generate(
            prompts[i % len(prompts)],
            base_url=base_url,
            model=model,
            max_tokens=max_tokens,
            seed=seed - 1000 - i,
            thinking=thinking,
            temperature=temperature,
            top_p=top_p,
            num_loops=num_loops,
            timeout=timeout,
            api_key=api_key,
            retries=retries,
        )

    def _one(idx: int) -> dict[str, Any]:
        prompt = prompts[idx % len(prompts)]
        try:
            res = generate(
                prompt,
                base_url=base_url,
                model=model,
                max_tokens=max_tokens,
                seed=seed + idx,
                thinking=thinking,
                temperature=temperature,
                top_p=top_p,
                num_loops=num_loops,
                timeout=timeout,
                api_key=api_key,
                retries=retries,
            )
            return {"index": idx, "ok": True, **res}
        except Exception as exc:
            return {"index": idx, "ok": False, "error": str(exc)}

    t_wall0 = time.perf_counter()
    if concurrency == 1:
        records = [_one(i) for i in range(n_requests)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(_one, range(n_requests)))
    wall_time_s = max(time.perf_counter() - t_wall0, 1e-9)

    ok_records = [r for r in records if r["ok"]]
    err_records = [r for r in records if not r["ok"]]

    latencies = [float(r["elapsed_s"]) for r in ok_records]
    per_req_tok_s = [
        float(r["completion_tokens"]) / max(float(r["elapsed_s"]), 1e-9)
        for r in ok_records
    ]

    prompt_tokens_total = sum(int(r["prompt_tokens"]) for r in ok_records)
    completion_tokens_total = sum(int(r["completion_tokens"]) for r in ok_records)
    known_reasoning = [
        int(r["reasoning_tokens"])
        for r in ok_records
        if r.get("reasoning_tokens") is not None
    ]
    reasoning_tokens_total: int | None = (
        sum(known_reasoning) if known_reasoning else None
    )

    return {
        "base_url": normalize_base_url(base_url),
        "model": model,
        "concurrency": concurrency,
        "total_requests": n_requests,
        "succeeded": len(ok_records),
        "failed": len(err_records),
        "wall_time_s": wall_time_s,
        "requests_per_s": len(ok_records) / wall_time_s,
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "reasoning_tokens_total": reasoning_tokens_total,
        "throughput_tok_s": completion_tokens_total / wall_time_s,
        "latency_s": {
            "min": min(latencies) if latencies else 0.0,
            "mean": (sum(latencies) / len(latencies)) if latencies else 0.0,
            "p50": percentile(latencies, 50.0),
            "p95": percentile(latencies, 95.0),
            "max": max(latencies) if latencies else 0.0,
        },
        "per_request_tok_s": {
            "mean": (sum(per_req_tok_s) / len(per_req_tok_s)) if per_req_tok_s else 0.0,
            "p50": percentile(per_req_tok_s, 50.0),
            "p95": percentile(per_req_tok_s, 95.0),
        },
        "truncated_count": sum(1 for r in ok_records if r["truncated"]),
        "empty_count": sum(1 for r in ok_records if r["empty"]),
        "errors": [r["error"] for r in err_records[:10]],
    }


def format_benchmark_report(reports: list[dict[str, Any]]) -> str:
    """Format one or more benchmark reports as a compact text table."""
    lines = [
        "conc | ok/tot | wall_s | p50_s  | p95_s  | agg_tok/s | req_p50_tok/s | trunc | empty",
        "-----+--------+--------+--------+--------+-----------+---------------+-------+------",
    ]
    for r in reports:
        lat = r["latency_s"]
        rtps = r["per_request_tok_s"]
        lines.append(
            f"{r['concurrency']:>4d} | "
            f"{r['succeeded']:>2d}/{r['total_requests']:<3d} | "
            f"{r['wall_time_s']:>6.2f} | "
            f"{lat['p50']:>6.3f} | "
            f"{lat['p95']:>6.3f} | "
            f"{r['throughput_tok_s']:>9.2f} | "
            f"{rtps['p50']:>13.2f} | "
            f"{r['truncated_count']:>5d} | "
            f"{r['empty_count']:>5d}"
        )
    return "\n".join(lines)
