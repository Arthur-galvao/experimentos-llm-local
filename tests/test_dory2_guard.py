"""Testes CPU com doubles para lib/dory2_guard.py e scripts/dory2_guard.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lib.dory2_eval import EvalConfig, run_eval
from lib.dory2_guard import (
    F3_TELEGRAPHIC_SYSTEM_PROMPT,
    GuardConfig,
    GuardError,
    generate_guarded,
    make_generate_fn,
    normalize_native_url,
)
from lib.dory2_report import build_report_from_files
from scripts import dory2_guard as cli

BOS_ID = 1
IM_START_ID = 10
IM_END_ID = 11
THINK_OPEN_ID = 12
CLOSE_ID = 13
SPECIAL_TOKEN_IDS = {
    "<|im_start|>": IM_START_ID,
    "<|im_end|>": IM_END_ID,
    "<think>": THINK_OPEN_ID,
    "</think>": CLOSE_ID,
    "<s>": BOS_ID,
}


def tokenize_template_double(text: str, *, parse_special: bool) -> list[int]:
    """Tokenizador minimo que preserva IDs especiais quando parse_special=true."""
    ids: list[int] = []
    plain_len = 0

    def flush_plain() -> None:
        nonlocal plain_len
        if plain_len:
            ids.append(100 + plain_len % 50)
            plain_len = 0

    pos = 0
    specials = sorted(SPECIAL_TOKEN_IDS, key=len, reverse=True)
    while pos < len(text):
        matched = None
        if parse_special:
            matched = next((tok for tok in specials if text.startswith(tok, pos)), None)
        if matched is None:
            plain_len += 1
            pos += 1
        else:
            flush_plain()
            ids.append(SPECIAL_TOKEN_IDS[matched])
            pos += len(matched)
    flush_plain()
    return ids


class FakeLlamaServer:
    """Double em memoria para /apply-template, /tokenize e /completion do llama.cpp."""

    def __init__(
        self,
        completions: list[dict[str, Any]],
        *,
        close_tokens: list[int] | None = None,
        emulate_template_tokens: bool = False,
        add_bos_token: bool = False,
        rendered_bos: bool = False,
    ) -> None:
        self.completions = list(completions)
        self.close_tokens = [CLOSE_ID] if close_tokens is None else close_tokens
        self.emulate_template_tokens = emulate_template_tokens
        self.add_bos_token = add_bos_token
        self.rendered_bos = rendered_bos
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        endpoint = "/" + url.rsplit("/", 1)[-1]
        self.calls.append((endpoint, payload))
        if endpoint == "/apply-template":
            msgs = payload["messages"]
            sys_txt = "".join(f"[SYS:{m['content']}]" for m in msgs if m["role"] == "system")
            usr_txt = "".join(m["content"] for m in msgs if m["role"] == "user")
            prompt = f"{sys_txt}<|im_start|>user\n{usr_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            if self.rendered_bos:
                prompt = "<s>" + prompt
            if self.add_bos_token and prompt.startswith("<s>"):
                # No fork pinado, apply-template remove o BOS literal quando a tokenizer metadata já o adiciona.
                prompt = prompt[len("<s>"):]
            return {"prompt": prompt}
        if endpoint == "/tokenize":
            if payload.get("content") == "</think>" and not payload.get("add_special", True):
                return {"tokens": list(self.close_tokens)}
            if self.emulate_template_tokens:
                ids = tokenize_template_double(str(payload.get("content") or ""), parse_special=bool(payload.get("parse_special", True)))
                if payload.get("add_special") and self.add_bos_token:
                    ids.insert(0, BOS_ID)
                return {"tokens": ids}
            return {"tokens": [101, 102, 103, 104]}
        if endpoint == "/completion":
            assert self.completions, "Sem respostas configuradas no FakeLlamaServer"
            return self.completions.pop(0)
        raise AssertionError(f"Endpoint inesperado: {endpoint}")


def test_normalize_native_url() -> None:
    assert normalize_native_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080"
    assert normalize_native_url("http://127.0.0.1:8080/v1/chat/completions") == "http://127.0.0.1:8080"
    assert normalize_native_url("http://127.0.0.1:8080/completion") == "http://127.0.0.1:8080"


def test_prefix_tokenization_makes_parse_special_explicit_and_preserves_template_ids() -> None:
    srv = FakeLlamaServer(
        [{"content": "</think>\nok", "tokens": [CLOSE_ID, 200], "stopped_eos": True}],
        emulate_template_tokens=True,
    )
    generate_guarded("hi", max_tokens=8, guard_config=GuardConfig(min_think_tokens=0), post_fn=srv)

    tok_calls = [p for ep, p in srv.calls if ep == "/tokenize"]
    prefix_call = next(p for p in tok_calls if p.get("content") != "</think>")
    assert prefix_call["add_special"] is True
    assert prefix_call["parse_special"] is True
    assert prefix_call["with_pieces"] is False

    comp_calls = [p for ep, p in srv.calls if ep == "/completion"]
    prompt_ids = comp_calls[0]["prompt"]
    assert IM_START_ID in prompt_ids
    assert IM_END_ID in prompt_ids
    assert THINK_OPEN_ID in prompt_ids
    assert prompt_ids.count(BOS_ID) <= 1
    assert not any(a == b == BOS_ID for a, b in zip(prompt_ids, prompt_ids[1:]))


@pytest.mark.parametrize(("add_bos_token", "rendered_bos"), [(False, True), (True, False), (True, True)])
def test_bos_is_never_duplicated_across_template_and_add_special(add_bos_token: bool, rendered_bos: bool) -> None:
    srv = FakeLlamaServer(
        [{"content": "</think>\nok", "tokens": [CLOSE_ID, 200], "stopped_eos": True}],
        emulate_template_tokens=True,
        add_bos_token=add_bos_token,
        rendered_bos=rendered_bos,
    )
    generate_guarded("hi", max_tokens=8, guard_config=GuardConfig(min_think_tokens=0), post_fn=srv)

    tok_calls = [p for ep, p in srv.calls if ep == "/tokenize"]
    prefix_call = next(p for p in tok_calls if p.get("content") != "</think>")
    assert prefix_call["add_special"] is True
    assert prefix_call["parse_special"] is True

    comp_calls = [p for ep, p in srv.calls if ep == "/completion"]
    prompt_ids = comp_calls[0]["prompt"]
    assert prompt_ids.count(BOS_ID) == 1
    assert not any(a == b == BOS_ID for a, b in zip(prompt_ids, prompt_ids[1:]))


def test_two_phase_guard16_continues_raw_ids_and_respects_budget() -> None:
    p1_ids = list(range(200, 216))  # 16 tokens
    p2_ids = [216, CLOSE_ID, 300, 301]
    srv = FakeLlamaServer(
        [
            {"content": "SPEC: sum\n", "tokens": p1_ids, "stopped_limit": True, "stopped_eos": False},
            {"content": "ok\n</think>\ndef add(a, b):\n    return a + b\n", "tokens": p2_ids, "stopped_eos": True},
        ]
    )
    phase_log: list[dict[str, Any]] = []
    res = generate_guarded(
        "Write add(a, b)",
        base_url="http://127.0.0.1:8080/v1",
        max_tokens=100,
        seed=42,
        guard_config=GuardConfig(min_think_tokens=16, system_prompt_mode="f3_telegraphic"),
        post_fn=srv,
        phase_log=phase_log,
    )

    tpl_calls = [p for ep, p in srv.calls if ep == "/apply-template"]
    assert tpl_calls[0]["messages"][0] == {"role": "system", "content": F3_TELEGRAPHIC_SYSTEM_PROMPT}

    comp_calls = [p for ep, p in srv.calls if ep == "/completion"]
    assert len(comp_calls) == 2
    assert comp_calls[0]["prompt"] == [101, 102, 103, 104]
    assert comp_calls[0]["n_predict"] == 16
    assert comp_calls[0]["logit_bias"] == [[CLOSE_ID, False]]
    assert comp_calls[0]["return_tokens"] is True

    # Fase 2 continua diretamente os IDs brutos (prefixo + fase 1) com orcamento restante.
    assert comp_calls[1]["prompt"] == [101, 102, 103, 104] + p1_ids
    assert comp_calls[1]["n_predict"] == 84
    assert "logit_bias" not in comp_calls[1]

    assert res["prompt_tokens"] == 4
    assert res["completion_tokens"] == 20
    assert res["reasoning_tokens"] == 18  # 16 + 1 + </think>
    assert res["truncated"] is False
    assert res["empty"] is False
    assert "def add(a, b):" in res["content"]
    assert "SPEC: sum" in res["reasoning"]
    assert phase_log[0]["phase1_tokens"] == 16
    assert phase_log[0]["phase2_tokens"] == 4
    assert phase_log[0]["eos_in_phase1"] is False


def test_eos_in_phase1_skips_phase2() -> None:
    srv = FakeLlamaServer(
        [{"content": "curto", "tokens": [201, 202], "stopped_eos": True, "stopped_limit": False}]
    )
    phase_log: list[dict[str, Any]] = []
    res = generate_guarded(
        "hi",
        max_tokens=64,
        guard_config=GuardConfig(min_think_tokens=16),
        post_fn=srv,
        phase_log=phase_log,
    )
    comp_calls = [p for ep, p in srv.calls if ep == "/completion"]
    assert len(comp_calls) == 1
    assert res["truncated"] is False
    assert res["empty"] is True
    assert res["completion_tokens"] == 2
    assert phase_log[0]["eos_in_phase1"] is True
    assert phase_log[0]["phase2_stop"] == "skipped"


def test_truncation_when_budget_exhausted_in_phase1_or_phase2() -> None:
    srv_p1 = FakeLlamaServer(
        [{"content": "pensando...", "tokens": [1, 2, 3, 4], "stopped_limit": True, "stopped_eos": False}]
    )
    res_p1 = generate_guarded(
        "hi",
        max_tokens=4,
        guard_config=GuardConfig(min_think_tokens=16),
        post_fn=srv_p1,
    )
    assert res_p1["truncated"] is True
    assert res_p1["completion_tokens"] == 4

    srv_p2 = FakeLlamaServer(
        [
            {"content": "a", "tokens": [1, 2], "stopped_limit": True},
            {"content": "b", "tokens": [3, 4], "stopped_limit": True},
        ]
    )
    res_p2 = generate_guarded(
        "hi",
        max_tokens=4,
        guard_config=GuardConfig(min_think_tokens=2),
        post_fn=srv_p2,
    )
    assert res_p2["truncated"] is True
    assert res_p2["completion_tokens"] == 4


def test_invalid_close_token_raises_guard_error() -> None:
    srv = FakeLlamaServer([], close_tokens=[13, 14])
    with pytest.raises(GuardError, match="exatamente 1 token"):
        generate_guarded("hi", guard_config=GuardConfig(min_think_tokens=16), post_fn=srv)


def test_run_eval_and_report_compatibility_with_fair_k2_control(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "t1",
            "prompt": "Implement double(x)",
            "test_code": "assert double(3) == 6",
            "entry_point": "double",
        }
    ]
    out_ctrl = tmp_path / "control_k2.jsonl"
    out_guard = tmp_path / "guard16_f3_k2.jsonl"
    phase_file = tmp_path / "phases.jsonl"

    srv_ctrl = FakeLlamaServer(
        [{"content": "r\n</think>\ndef double(x):\n    return x * 2\n", "tokens": [10, CLOSE_ID, 20], "stopped_eos": True}]
    )
    srv_guard = FakeLlamaServer(
        [
            {"content": "SPEC: 2*x\n", "tokens": list(range(30, 46)), "stopped_limit": True},
            {"content": "</think>\ndef double(x):\n    return x * 2\n", "tokens": [CLOSE_ID, 50], "stopped_eos": True},
        ]
    )

    rc_ctrl = cli.main(
        [
            "--benchmark", "custom_v4",
            "--arm", "control_k2",
            "--loops", "2",
            "--output", str(out_ctrl),
        ],
        post_fn=srv_ctrl,
        tasks=tasks,
    )
    assert rc_ctrl == 0

    rc_guard = cli.main(
        [
            "--benchmark", "custom_v4",
            "--arm", "guard16_f3_k2",
            "--loops", "2",
            "--output", str(out_guard),
            "--phase-log", str(phase_file),
        ],
        post_fn=srv_guard,
        tasks=tasks,
    )
    assert rc_guard == 0

    # Verifica compatibilidade direta com lib.dory2_report (pareamento control_k2 vs guard16_f3_k2).
    report = build_report_from_files(
        [out_ctrl, out_guard],
        baseline="control_k2",
        candidate="guard16_f3_k2",
        n_boot=50,
    )
    assert report["schema_version"] == "dory2.report.v1"
    assert report["baseline"] == "control_k2"
    assert report["candidate"] == "guard16_f3_k2"
    assert report["overall"]["baseline_summary"]["pass_at_1"] == 1.0
    assert report["overall"]["candidate_summary"]["pass_at_1"] == 1.0

    # Verifica sidecar de custos por fase.
    phases = [json.loads(line) for line in phase_file.read_text(encoding="utf-8").splitlines()]
    assert len(phases) == 1
    assert phases[0]["phase1_tokens"] == 16
    assert phases[0]["phase2_tokens"] == 2
    assert phases[0]["system_prompt_mode"] == "f3_telegraphic"


def test_direct_run_eval_integration(tmp_path: Path) -> None:
    tasks = [{"task_id": "t2", "prompt": "Return 1", "test_code": "assert f() == 1", "entry_point": "f"}]
    srv = FakeLlamaServer(
        [{"content": "</think>\ndef f():\n    return 1\n", "tokens": [CLOSE_ID, 99], "stopped_eos": True}]
    )
    summary = run_eval(
        EvalConfig(benchmark="custom_v4", arm="control_k2", loops=2, max_tokens=64),
        tmp_path / "direct.jsonl",
        tasks=tasks,
        generate_fn=make_generate_fn(GuardConfig(min_think_tokens=0), post_fn=srv),
    )
    assert summary["passed"] == 1
    assert summary["total"] == 1
