"""Testes unitários das correções/adições da Lane 2 em `lib/` (f1a, rewards, metrics, dory, io, hw).

Tudo offline e em CPU: o Dory usado é um modelo minúsculo com pesos aleatórios; o sandbox, o vLLM e o Hub
nunca são acionados (o que seria lento/rede é substituído por stubs).
"""

from __future__ import annotations

import ast
import json
import math
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lib import f1a, hw, metrics, rewards
from lib import io as lib_io
from lib.io import CheckpointManager, ResumableProgress, setup_drive_and_cache
from lib.metrics import (
    acerto_por_1k_tokens,
    check_phase_gate,
    mcnemar_pvalue,
    paired_bootstrap_diff,
    pass1_se,
    wilson_ci,
)
from lib.rewards import compute_reward, make_grpo_reward_fn

REPO_ROOT = Path(__file__).resolve().parent.parent


class WhitespaceTokenizer:
    """1 token = 1 palavra separada por espaço (contagem exata e previsível)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def _words(n: int, word: str = "w") -> str:
    return " ".join([word] * n)


# ==============================================================================
# lib/f1a.py
# ==============================================================================
class FakeChatTokenizer:
    """Imita o chat template do Dory; com `honor=False` ignora calado `enable_thinking`/`medium_effort`."""

    def __init__(self, honor: bool = True) -> None:
        self.honor = honor
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, medium_effort=False, **kw
    ) -> str:
        self.calls.append({"enable_thinking": enable_thinking, "medium_effort": medium_effort})
        text = "\n".join(m["content"] for m in messages)
        if not self.honor:
            return text + "<think>\n"
        if medium_effort:
            text += " " + f1a.EFFORT_MARK
        return text + ("<think>\n" if enable_thinking else "<think></think>")


def test_f1a_build_prompt_applies_each_stage_mode() -> None:
    tok = FakeChatTokenizer()
    p_no = f1a.build_prompt(tok, "Soma dois numeros.", "nothink")
    p_eff = f1a.build_prompt(tok, "Soma dois numeros.", "efficient")
    p_full = f1a.build_prompt(tok, "Soma dois numeros.", "full")

    assert p_no.endswith("<think></think>") and f1a.EFFORT_MARK not in p_no
    assert p_eff.endswith("<think>\n") and f1a.EFFORT_MARK in p_eff
    assert p_full.endswith("<think>\n") and f1a.EFFORT_MARK not in p_full
    assert "Soma dois numeros." in p_full
    # os kwargs do template vêm de STAGES
    assert tok.calls[0] == {"enable_thinking": False, "medium_effort": False}
    assert tok.calls[1] == {"enable_thinking": True, "medium_effort": True}
    assert tok.calls[2] == {"enable_thinking": True, "medium_effort": False}


def test_f1a_build_prompt_rejects_template_that_ignores_mode() -> None:
    tok = FakeChatTokenizer(honor=False)
    with pytest.raises(RuntimeError, match="não aplicou o modo 'nothink'"):
        f1a.build_prompt(tok, "x", "nothink")
    with pytest.raises(RuntimeError, match="não aplicou o modo 'efficient'"):
        f1a.build_prompt(tok, "x", "efficient")
    # 'full' com template que ignora tudo coincide com o esperado (<think>\n, sem marca): não é erro
    assert f1a.build_prompt(tok, "x", "full").endswith("<think>\n")


def test_f1a_ngram_dedup_flags_copies_and_keeps_unrelated() -> None:
    base = " ".join(f"palavra{i}" for i in range(60))
    other = " ".join(f"outra{i}" for i in range(60))
    assert len(f1a._ngrams(base)) == 60 - f1a.NGRAM + 1
    assert f1a._ngrams("curto demais") == set()

    max_overlap = f1a._overlap_checker({"lcb/q1": base})
    assert max_overlap(base) == pytest.approx(1.0)
    # cópia parcial (primeiros 30 termos) ainda é > 0.3 dos 13-gramas
    assert max_overlap(" ".join(f"palavra{i}" for i in range(30))) >= f1a.OVERLAP_THRESHOLD
    assert max_overlap(other) == 0.0
    # pontuação/caixa não escondem a cópia
    assert max_overlap(base.upper().replace(" ", ", ")) == pytest.approx(1.0)


def test_f1a_bench_texts_include_custom_bench_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    import lib.custom_bench as custom_bench
    import lib.evals as evals

    custom_prompt = " ".join(f"custom{i}" for i in range(50))
    monkeypatch.setattr(
        evals, "load_lcb_v6_dataset", lambda release: [{"question_id": "q1", "question_content": "lcb " * 30}]
    )
    monkeypatch.setattr(evals, "_load_evalplus_problems", lambda bench: [{"task_id": "T/0", "prompt": f"{bench} " * 30}])
    monkeypatch.setattr(custom_bench, "build_custom_suite", lambda tier: [{"task_id": "easy/foo/0", "prompt": custom_prompt}])
    monkeypatch.setattr(f1a, "_scicode_texts", lambda: {})

    assert f1a._custom_bench_texts() == {"custom/easy/foo/0": custom_prompt}
    texts = f1a._bench_texts()
    assert "custom/easy/foo/0" in texts
    assert any(k.startswith("lcb/") for k in texts) and any(k.startswith("humaneval+/") for k in texts)
    assert any(k.startswith("mbpp+/") for k in texts)

    # um problema candidato copiado do bench custom é barrado pelo limiar de sobreposição
    max_overlap = f1a._overlap_checker(texts)
    assert max_overlap(custom_prompt) >= f1a.OVERLAP_THRESHOLD
    assert max_overlap(" ".join(f"inedito{i}" for i in range(50))) < f1a.OVERLAP_THRESHOLD


def test_f1a_bench_texts_merge_scicode_when_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    import lib.custom_bench as custom_bench
    import lib.evals as evals

    monkeypatch.setattr(evals, "load_lcb_v6_dataset", lambda release: [])
    monkeypatch.setattr(evals, "_load_evalplus_problems", lambda bench: [])
    monkeypatch.setattr(custom_bench, "build_custom_suite", lambda tier: [])
    monkeypatch.setattr(f1a, "_scicode_texts", lambda: {"scicode/1": "texto"})
    assert f1a._bench_texts() == {"scicode/1": "texto"}


def _row(spec: list[tuple[int, bool]]) -> dict[str, Any]:
    """spec: [(total de tokens, passou)] -> linha no formato gravado por `generate_samples`."""
    samples = [
        {
            "n_cot_tokens": n // 2,
            "n_total_tokens": n,
            "passed": ok,
            "truncated": False,
            "error_type": None if ok else "WrongAnswer",
            "cot": f"c{n}",
            "answer": f"a{n}",
        }
        for n, ok in spec
    ]
    return {"p_hat": sum(ok for _, ok in spec) / len(spec), "samples": samples}


def _problems(ids: list[str]) -> list[dict[str, str]]:
    return [{"task_id": t, "problem": f"enunciado {t}"} for t in ids]


def test_f1a_cascade_selects_by_total_tokens_not_cot() -> None:
    # amostra A: CoT curta (100) mas resposta enorme (total 900); amostra B: CoT maior (300), total 400.
    # Escolher pela CoT pegaria A (que "lava" o raciocínio na resposta); pelo total pega B.
    laundered = {"n_cot_tokens": 100, "n_total_tokens": 900, "passed": True, "truncated": False,
                 "error_type": None, "cot": "curta", "answer": "resposta enorme"}
    honest = {"n_cot_tokens": 300, "n_total_tokens": 400, "passed": True, "truncated": False,
              "error_type": None, "cot": "longa", "answer": "resposta curta"}
    rows = {"nothink": {}, "efficient": {"p": {"p_hat": 1.0, "samples": [laundered, honest]}}, "full": {}}
    examples, n_cut = f1a.build_sft(_problems(["p"]), rows)
    assert n_cut == 0 and len(examples) == 1
    assert examples[0]["answer"] == "resposta curta" and examples[0]["n_total_tokens"] == 400
    assert examples[0]["stage"] == "efficient" and examples[0]["empty_cot"] is False
    assert examples[0]["n_correct"] == 2 and examples[0]["mean_total_correct"] == 650


def test_f1a_cascade_stage_choice_and_unsolved_problems() -> None:
    ids = ["easy", "flaky", "eff", "full", "none"]
    rows = {
        # `nothink`: só vira CoT vazia quem acertou TODAS (p_hat == 1)
        "nothink": {
            "easy": _row([(30, True), (20, True)]),
            "flaky": _row([(30, True), (20, False)]),
            "eff": _row([(30, False), (20, False)]),
            "full": _row([(30, False)]),
            "none": _row([(30, False)]),
        },
        "efficient": {
            "flaky": _row([(500, True), (300, True)]),
            "eff": _row([(900, False), (400, True)]),
            "full": _row([(800, False)]),
            "none": _row([(800, False)]),
        },
        # no `full` o trace de 3000 tokens é o único certo; "none" nunca resolve
        "full": {"full": _row([(5000, True), (3000, True)]), "none": _row([(8192, False)])},
    }
    examples, n_cut = f1a.build_sft(_problems(ids), rows, empty_frac=0.5)
    by = {e["task_id"]: e for e in examples}
    assert "none" not in by
    assert by["easy"]["empty_cot"] and by["easy"]["stage"] == "nothink" and by["easy"]["answer"] == "a20"
    assert by["flaky"]["stage"] == "efficient" and by["flaky"]["answer"] == "a300"
    assert by["eff"]["answer"] == "a400"
    assert by["full"]["stage"] == "full" and by["full"]["answer"] == "a3000"
    assert by["full"]["mean_total_correct"] == 4000 and by["full"]["n_correct"] == 2
    assert n_cut == 0


def test_f1a_empty_cot_capped_at_20_percent() -> None:
    thinking = [f"t{i}" for i in range(8)]
    empties = [f"e{i}" for i in range(6)]
    rows: dict[str, dict[str, Any]] = {"nothink": {}, "efficient": {}, "full": {}}
    for t in thinking:
        rows["efficient"][t] = _row([(400, True)])
    for t in empties:
        rows["nothink"][t] = _row([(20, True), (25, True)])

    examples, n_cut = f1a.build_sft(_problems(thinking + empties), rows)  # empty_frac padrão = 0.2
    n_empty = sum(e["empty_cot"] for e in examples)
    n_think = sum(not e["empty_cot"] for e in examples)
    assert f1a.EMPTY_COT_FRAC == 0.2
    # 8 com raciocínio -> cabem int(0.2/0.8 * 8) = 2 CoT vazias; as outras 4 são cortadas
    assert n_think == 8 and n_empty == 2 and n_cut == 4
    assert n_empty / len(examples) <= 0.2 + 1e-9
    # as vazias que sobram são as primeiras na ordem dos problemas
    assert [e["task_id"] for e in examples if e["empty_cot"]] == ["e0", "e1"]

    # sem CoT com raciocínio, nenhuma CoT vazia entra
    only_empty = {"nothink": {t: rows["nothink"][t] for t in empties}, "efficient": {}, "full": {}}
    ex2, cut2 = f1a.build_sft(_problems(empties), only_empty)
    assert ex2 == [] and cut2 == 6


def test_f1a_sft_stats() -> None:
    ids = ["easy0", "easy1", "flaky", "eff", "none"]
    problems = _problems(ids)
    rows = {
        "nothink": {
            "easy0": _row([(30, True), (20, True)]),
            "easy1": _row([(30, True), (20, True)]),
            "flaky": _row([(30, True), (20, False)]),
            "eff": _row([(30, False), (20, False)]),
            "none": _row([(30, False), (20, False)]),
        },
        "efficient": {
            "flaky": _row([(500, True), (300, True)]),
            "eff": _row([(900, False), (400, True)]),
            "none": _row([(800, False)]),
        },
        "full": {"none": _row([(5000, False)])},
    }
    examples, n_cut = f1a.build_sft(problems, rows)
    stats = f1a.sft_stats(problems, rows, examples, n_cut)

    assert stats["n_problems"] == 5
    # 2 exemplos com raciocínio (flaky, eff) -> int(0.25 * 2) = 0 CoT vazia cabem; as 2 vazias são cortadas
    assert stats["n_examples"] == 2 and stats["n_empty_cot"] == 0 and stats["n_empty_cot_cut_by_cap"] == 2
    assert stats["examples_by_stage"] == {"efficient": 2}
    assert stats["stages"]["nothink"]["n_problems"] == 5 and stats["stages"]["nothink"]["n_solved"] == 2
    assert stats["stages"]["efficient"]["n_solved"] == 2
    assert stats["stages"]["efficient"]["pass1_mean"] == round((1.0 + 0.5 + 0.0) / 3, 4)
    assert stats["stages"]["efficient"]["tokens_mean_per_sample"] == round((500 + 300 + 900 + 400 + 800) / 5, 1)
    assert stats["stages"]["nothink"]["error_types"] == {"WrongAnswer": 5}
    assert stats["stages"]["full"]["n_problems"] == 1
    # redução pareada: flaky escolheu 300 de média 400 (25%); eff só tem 1 correta (fora do pareado)
    assert stats["reduction_vs_correct_samples"] == pytest.approx(0.25)
    assert stats["cot_mean_kept"] == round((150 + 200) / 2, 1)
    assert stats["n_over_4096_total_tokens"] == 0
    json.dumps(stats)  # serializável para stats.json


def test_f1a_sft_stats_without_examples() -> None:
    stats = f1a.sft_stats([], {s: {} for s in f1a.STAGES}, [], 0)
    assert stats["n_examples"] == 0 and stats["cot_mean_kept"] == 0.0 and stats["cot_median_kept"] == 0
    assert stats["reduction_vs_correct_samples"] == 0.0 and stats["stages"] == {}


def test_f1a_check_sft_truncation(capsys: pytest.CaptureFixture[str]) -> None:
    examples = [{"problem": "p", "n_total_tokens": n} for n in (100, 500, 400)]
    # sem tokenizer: prompt_overhead = 600 -> comprimentos 700, 1100, 1000; só 1100 passa de 1000
    rep = f1a.check_sft_truncation(examples, 1000)
    assert rep == {"n_over": 1, "frac_over": round(1 / 3, 4), "max_seq_length": 1000, "max_len": 1100}
    assert "AVISO" in capsys.readouterr().out

    rep_ok = f1a.check_sft_truncation(examples, 2048)
    assert rep_ok["n_over"] == 0 and rep_ok["frac_over"] == 0.0
    assert capsys.readouterr().out == ""

    # com tokenizer: o prompt (sistema + enunciado) é tokenizado de verdade
    ex_tok = [{"system": "s1 s2", "problem": "a b c", "n_total_tokens": 10}]
    # str(system)+str(problem) = "s1 s2a b c" -> 4 palavras (a concatenação cola "s2" e "a")
    rep_tok = f1a.check_sft_truncation(ex_tok, 13, tok=WhitespaceTokenizer())
    assert rep_tok["max_len"] == 14 and rep_tok["n_over"] == 1

    empty = f1a.check_sft_truncation([], 4096)
    assert empty == {"n_over": 0, "frac_over": 0.0, "max_seq_length": 4096, "max_len": 0}


def test_f1a_self_check_passes() -> None:
    f1a._self_check()


# ==============================================================================
# lib/rewards.py
# ==============================================================================
def _completion(cot_words: int, answer_words: int) -> str:
    return f"<think> {_words(cot_words)} </think>\n{_words(answer_words, 'ans')}"


def test_reward_default_is_total_and_reports_token_breakdown() -> None:
    tok = WhitespaceTokenizer()
    r = compute_reward(_completion(20, 30), passed_tests=True, tokenizer=tok, l_ref=100.0, free_tokens=10, lam=0.2)
    assert r.n_cot_tokens == 20 and r.n_answer_tokens == 30 and r.n_total_tokens == 50
    assert r.total_reward == pytest.approx(math.exp(-0.2 * (50 - 10) / 100.0))
    assert r.pass_score == 1.0 and r.length_factor == pytest.approx(r.total_reward)


def test_reward_total_mode_defeats_early_think_close_laundering() -> None:
    tok = WhitespaceTokenizer()
    kw = dict(passed_tests=True, tokenizer=tok, l_ref=100.0, free_tokens=10, lam=0.2)
    honest = compute_reward(_completion(200, 5), **kw)  # raciocínio longo dentro do <think>
    laundered = compute_reward(_completion(1, 204), **kw)  # fecha </think> cedo e despeja na resposta
    assert honest.n_total_tokens == laundered.n_total_tokens == 205
    assert laundered.total_reward == pytest.approx(honest.total_reward)  # não escapa da penalidade
    assert laundered.total_reward == pytest.approx(math.exp(-0.2 * (205 - 10) / 100.0))
    assert laundered.total_reward < 0.7

    # legado: só a CoT conta, então a lavagem rende ~recompensa máxima (é exatamente o buraco corrigido)
    legacy = compute_reward(_completion(1, 204), length_mode="cot", **kw)
    assert legacy.total_reward == pytest.approx(1.0)
    assert legacy.total_reward > laundered.total_reward


def test_reward_padding_answer_tokens_lowers_reward() -> None:
    tok = WhitespaceTokenizer()
    kw = dict(passed_tests=True, tokenizer=tok, l_ref=100.0, free_tokens=10, lam=0.2)
    short = compute_reward(_completion(5, 3), **kw)
    padded = compute_reward(_completion(5, 300), **kw)
    assert short.total_reward == 1.0  # 8 tokens <= free_tokens
    assert padded.total_reward < short.total_reward
    assert padded.n_cot_tokens == short.n_cot_tokens == 5
    # no modo cot, o padding da resposta é invisível
    assert compute_reward(_completion(5, 300), length_mode="cot", **kw).total_reward == 1.0


def test_reward_cot_mode_preserves_legacy_formula() -> None:
    tok = WhitespaceTokenizer()
    r = compute_reward(
        _completion(110, 40), passed_tests=True, tokenizer=tok, l_ref=100.0, free_tokens=10, lam=0.2, length_mode="cot"
    )
    assert r.total_reward == pytest.approx(math.exp(-0.2 * (110 - 10) / 100.0))
    assert r.n_total_tokens == 150  # o breakdown continua trazendo o total

    with pytest.raises(ValueError, match="length_mode"):
        compute_reward(_completion(1, 1), passed_tests=True, l_ref=1.0, free_tokens=0, length_mode="nope")
    with pytest.raises(ValueError, match="l_ref"):
        compute_reward(_completion(1, 1), passed_tests=True, l_ref=0.0, free_tokens=0)


def test_reward_explicit_token_counts_and_failures() -> None:
    r = compute_reward(
        "irrelevante", passed_tests=True, n_cot_tokens=70, n_answer_tokens=30, l_ref=100.0, free_tokens=0, lam=0.5
    )
    assert r.n_total_tokens == 100 and r.total_reward == pytest.approx(math.exp(-0.5))
    wrong = compute_reward(_completion(5, 5), passed_tests=False, tokenizer=WhitespaceTokenizer(), l_ref=1.0, free_tokens=0)
    assert wrong.total_reward == 0.0 and wrong.pass_score == 0.0
    # reasoning nunca fechado: resposta vazia, não vai ao sandbox e vale 0
    unclosed = compute_reward("<think> " + _words(20), tokenizer=WhitespaceTokenizer(), l_ref=1.0, free_tokens=0)
    assert unclosed.passed_tests is False and unclosed.total_reward == 0.0 and unclosed.n_answer_tokens == 0


def test_reward_fn_name_propagates_to_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake_check(answer: str, **kwargs: Any) -> SimpleNamespace:
        seen.append(kwargs)
        return SimpleNamespace(passed=True)

    monkeypatch.setattr(rewards, "check_solution", fake_check)
    comp = _completion(3, 3)
    compute_reward(comp, l_ref=100.0, free_tokens=10, fn_name="twoSum", io_examples=[{"input": "1", "output": "2"}])
    assert seen[-1]["fn_name"] == "twoSum" and seen[-1]["io_examples"] == [{"input": "1", "output": "2"}]

    compute_reward(comp, l_ref=100.0, free_tokens=10)
    assert seen[-1]["fn_name"] is None

    # via wrapper do GRPOTrainer: lista por completion, ou string única repetida
    fn = make_grpo_reward_fn(l_ref=100.0, free_tokens=10)
    out = fn(prompts=["p", "p"], completions=[comp, comp], fn_name=["a", "b"], test_code=["t", "t"])
    assert out == [1.0, 1.0]
    assert [s["fn_name"] for s in seen[-2:]] == ["a", "b"]
    fn(prompts=["p", "p"], completions=[comp, comp], fn_name="solve")
    assert [s["fn_name"] for s in seen[-2:]] == ["solve", "solve"]


def test_reward_fn_length_mode_forwarded_by_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rewards, "check_solution", lambda *a, **k: SimpleNamespace(passed=True))
    kw = dict(tokenizer=WhitespaceTokenizer(), l_ref=100.0, free_tokens=10, lam=0.2)
    comp = _completion(1, 204)  # fecha </think> cedo e despeja o resto na resposta
    total = make_grpo_reward_fn(**kw)(prompts=["p"], completions=[comp])[0]
    cot = make_grpo_reward_fn(length_mode="cot", **kw)(prompts=["p"], completions=[comp])[0]
    assert cot == pytest.approx(1.0)
    assert total == pytest.approx(math.exp(-0.2 * (205 - 10) / 100.0))
    assert total < cot


# ==============================================================================
# lib/metrics.py
# ==============================================================================
def test_acerto_por_1k_uses_total_tokens_with_cot_fallback() -> None:
    assert acerto_por_1k_tokens(0.45, 1000.0, 1200.0) == pytest.approx(0.375)
    assert acerto_por_1k_tokens(0.45, 1000.0) == pytest.approx(0.45)  # sem total: cai para CoT
    assert acerto_por_1k_tokens(0.45, 1000.0, 0.0) == pytest.approx(0.45)
    assert acerto_por_1k_tokens(0.45, 0.0, 0.0) == 0.0
    assert acerto_por_1k_tokens(0.0, 500.0, 500.0) == 0.0


def test_pass1_se() -> None:
    assert pass1_se(0.5, 100) == pytest.approx(0.05)
    assert pass1_se(0.0, 50) == 0.0 and pass1_se(1.0, 50) == 0.0
    assert pass1_se(1.5, 100) == 0.0  # clip em [0, 1]
    assert math.isnan(pass1_se(0.5, 0)) and math.isnan(pass1_se(0.5, -3))
    assert pass1_se(0.3, 10) > pass1_se(0.3, 1000)


def test_wilson_ci() -> None:
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson_ci(0, 20)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.2  # nunca colapsa para um ponto (ao contrário do IC normal)
    lo1, hi1 = wilson_ci(20, 20)
    assert hi1 == 1.0 and 0.8 < lo1 < 1.0
    assert wilson_ci(999, 10) == wilson_ci(10, 10)  # k é clipado em [0, n]
    assert wilson_ci(-5, 10) == wilson_ci(0, 10)
    assert wilson_ci(50, 100, z=2.576)[0] < wilson_ci(50, 100)[0]  # 99% é mais largo que 95%


def test_mcnemar_pvalue_exact() -> None:
    assert mcnemar_pvalue(0, 0) == 1.0
    assert mcnemar_pvalue(10, 0) == pytest.approx(2.0 / 1024.0)
    assert mcnemar_pvalue(0, 10) == pytest.approx(2.0 / 1024.0)  # simétrico
    assert mcnemar_pvalue(5, 5) == 1.0
    assert mcnemar_pvalue(3, 1) == pytest.approx(2 * (1 + 4) / 16.0)  # n=4, k=1: cauda = 5/16 -> 0.625
    assert mcnemar_pvalue(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024.0)
    assert 0.0 <= mcnemar_pvalue(20, 3) <= 1.0
    with pytest.raises(ValueError):
        mcnemar_pvalue(-1, 3)


def test_paired_bootstrap_diff() -> None:
    a = [1.0] * 40
    b = [0.0] * 40
    res = paired_bootstrap_diff(a, b, n_boot=500, seed=1)
    assert res["diff"] == 1.0 and res["ci95"] == (1.0, 1.0) and res["se"] == 0.0
    assert res["p_value"] == 0.0 and res["n"] == 40 and res["n_boot"] == 500

    same = paired_bootstrap_diff([1, 0, 1, 0], [1, 0, 1, 0], n_boot=200)
    assert same["diff"] == 0.0 and same["p_value"] == 1.0

    # diferença real com ruído: IC contém o valor observado e é determinístico por semente
    a2 = [1.0] * 30 + [0.0] * 20 + [1.0] * 10 + [0.0] * 40
    b2 = [0.0] * 30 + [0.0] * 20 + [1.0] * 10 + [0.0] * 40
    r1 = paired_bootstrap_diff(a2, b2, n_boot=1000, seed=7)
    r2 = paired_bootstrap_diff(a2, b2, n_boot=1000, seed=7)
    assert r1 == r2
    assert r1["diff"] == pytest.approx(0.3)
    lo, hi = r1["ci95"]
    assert lo < r1["diff"] < hi and lo > 0.0 and r1["p_value"] < 0.05 and r1["se"] > 0.0
    # sinal invertido
    assert paired_bootstrap_diff(b2, a2, n_boot=1000, seed=7)["diff"] == pytest.approx(-0.3)

    empty = paired_bootstrap_diff([], [])
    assert empty["n"] == 0 and empty["p_value"] == 1.0 and empty["diff"] == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])


def _rec(run_id: str, pass1: float, tokens_total: float, bench: str, eval_tier: str | None = None, **extra: Any) -> dict:
    rec = {
        "run_id": run_id,
        "pass1": pass1,
        "tokens_total_mean": tokens_total,
        "n_loops": 2,
        "bench": bench,
    }
    if eval_tier is not None:
        rec["eval"] = eval_tier
    rec.update(extra)
    return rec


def test_phase_gate_isolates_pareto_per_bench_and_eval() -> None:
    previous = [
        _rec("prev_a", 0.90, 500.0, "bench_a"),  # fronteira ótima, mas de OUTRO benchmark
        _rec("prev_b", 0.30, 2000.0, "bench_b"),
    ]
    cand_b = _rec("cand_b", 0.40, 1500.0, "bench_b")  # supera prev_b; seria dominado por prev_a se misturasse

    verdict = check_phase_gate([cand_b], previous)
    assert verdict["passed"] is True and verdict["winning_points"] == ["cand_b"]
    # sem isolamento (tudo no mesmo bench) o mesmo candidato reprova
    mixed_prev = [{**r, "bench": "same"} for r in previous]
    assert check_phase_gate([{**cand_b, "bench": "same"}], mixed_prev)["passed"] is False

    # um candidato do bench_a que não melhora o prev_a reprova (isolamento não é "tudo passa")
    cand_a_bad = _rec("cand_a_bad", 0.50, 3000.0, "bench_a")
    assert check_phase_gate([cand_a_bad], previous)["passed"] is False

    # separação por eval tier dentro do mesmo bench
    prev_tier = [
        _rec("prev_quick", 0.80, 400.0, "b", "quick"),
        _rec("prev_gate", 0.20, 4000.0, "b", "gate"),
    ]
    cand_gate = _rec("cand_gate", 0.30, 3000.0, "b", "gate")
    assert check_phase_gate([cand_gate], prev_tier)["passed"] is True
    cand_quick = _rec("cand_quick", 0.30, 3000.0, "b", "quick")
    assert check_phase_gate([cand_quick], prev_tier)["passed"] is False


def test_phase_gate_reports_se_and_ci_when_n_problems_given() -> None:
    previous = [_rec("prev", 0.30, 2000.0, "b")]
    plain = check_phase_gate([_rec("cand", 0.40, 1500.0, "b")], previous)
    assert plain["se"] is None and plain["ci95"] is None and plain["candidate_stats"] == []

    cand = _rec("cand", 0.40, 1500.0, "b", n_problems=100)
    verdict = check_phase_gate([cand], previous)
    assert verdict["passed"] is True
    assert verdict["se"] == pytest.approx(pass1_se(0.40, 100))
    assert verdict["ci95"] == pytest.approx(wilson_ci(40, 100))
    stat = verdict["candidate_stats"][0]
    assert stat["run_id"] == "cand" and stat["n_problems"] == 100

    # metadados são só informativos: a decisão não muda com n_problems
    losing = _rec("loser", 0.20, 3000.0, "b", n_problems=500)
    v_lose = check_phase_gate([losing], previous)
    assert v_lose["passed"] is False and v_lose["se"] == pytest.approx(pass1_se(0.20, 500))
    assert check_phase_gate([{k: v for k, v in losing.items() if k != "n_problems"}], previous)["passed"] is False

    # com vencedor e perdedor, os stats reportados são os do vencedor
    both = check_phase_gate([losing, cand], previous)
    assert both["passed"] is True and both["se"] == pytest.approx(pass1_se(0.40, 100))
    assert [s["run_id"] for s in both["candidate_stats"]] == ["cand"]


# ==============================================================================
# lib/dory.py
# ==============================================================================
torch = pytest.importorskip("torch")

from lib import dory  # noqa: E402
from lib.dory import DoryConfig, DoryForCausalLM, load_dory, verify_hf_cache_equivalence  # noqa: E402

VOCAB = 40


def _tiny_dory(n_loops: int = 2, seed: int = 0) -> DoryForCausalLM:
    torch.manual_seed(seed)
    cfg = DoryConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        num_hidden_layers=8,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=n_loops,
        tie_word_embeddings=False,
    )
    model = DoryForCausalLM(cfg)
    with torch.no_grad():  # pesos perturbados: logits menos degenerados
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model.eval()


def test_dory_logit_lens_defined_once() -> None:
    tree = ast.parse((REPO_ROOT / "lib" / "dory.py").read_text(encoding="utf-8"))
    defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "logit_lens_per_loop"]
    assert len(defs) == 1
    assert dory.logit_lens_per_loop is not None
    import lib

    assert lib.logit_lens_per_loop is dory.logit_lens_per_loop


def test_dory_loss_scales_with_num_items_in_batch() -> None:
    model = _tiny_dory()
    ids = torch.randint(0, VOCAB, (2, 9))
    labels = ids.clone()
    labels[0, :4] = -100  # prompt mascarado
    n_keep = int((labels[..., 1:] != -100).sum())
    assert 0 < n_keep < labels[..., 1:].numel()

    with torch.no_grad():
        mean_loss = model(input_ids=ids, labels=labels).loss
        scaled = model(input_ids=ids, labels=labels, num_items_in_batch=n_keep).loss
        double = model(input_ids=ids, labels=labels, num_items_in_batch=2 * n_keep).loss
        bigger = model(input_ids=ids, labels=labels, num_items_in_batch=torch.tensor(n_keep * 4)).loss

    # soma / total do batch inteiro: com num_items == n_keep equivale à média; com o dobro, metade
    assert torch.allclose(scaled, mean_loss, atol=1e-6)
    assert torch.allclose(double, mean_loss / 2, atol=1e-6)
    assert torch.allclose(bigger, mean_loss / 4, atol=1e-6)


def test_dory_loss_with_all_labels_masked_is_zero_not_nan() -> None:
    model = _tiny_dory()
    ids = torch.randint(0, VOCAB, (2, 6))
    labels = torch.full_like(ids, -100)

    out = model(input_ids=ids, labels=labels)  # eval
    assert out.loss is not None and not torch.isnan(out.loss) and float(out.loss) == 0.0
    out_n = model(input_ids=ids, labels=labels, num_items_in_batch=12)
    assert float(out_n.loss) == 0.0

    # modo treino: loss 0 mas ligada ao grafo (backward/DDP seguem válidos) e sem gradiente real
    model.train()
    out_t = model(input_ids=ids, labels=labels)
    assert float(out_t.loss) == 0.0 and out_t.loss.requires_grad
    out_t.loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any()
            assert float(p.grad.abs().sum()) == 0.0


def test_verify_hf_cache_equivalence_per_loop_matches_uncached() -> None:
    model = _tiny_dory(n_loops=2)
    ids = torch.randint(0, VOCAB, (1, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # per_loop não pode avisar
        rep = verify_hf_cache_equivalence(model, ids, n_loops=2, kv_mode="per_loop")
    assert rep["passed"] is True and rep["expected_equivalent"] is True
    assert rep["max_abs_diff"] <= rep["atol"] == 1e-3
    assert rep["top1_agreement"] == 1.0 and rep["n_positions"] == 12 and rep["prefix_len"] == 6
    # estado original do modelo restaurado
    assert model.config.n_recurrent_loops == 2 and model.config.kv_cache_mode == "per_loop"
    assert not model.training

    # 1D, prefix_len explícito e n_loops diferente do config
    rep1 = verify_hf_cache_equivalence(model, ids[0], n_loops=1, prefix_len=3)
    assert rep1["passed"] is True and rep1["n_loops"] == 1 and rep1["prefix_len"] == 3
    assert model.config.n_recurrent_loops == 2


def test_verify_hf_cache_equivalence_last_loop_warns_and_documents_divergence() -> None:
    model = _tiny_dory(n_loops=2)
    ids = torch.randint(0, VOCAB, (1, 12))
    with pytest.warns(RuntimeWarning, match="last_loop"):
        rep = verify_hf_cache_equivalence(model, ids, n_loops=2, kv_mode="last_loop", raise_on_failure=True)
    # last_loop é aproximação por construção: nunca levanta, nunca se declara equivalente
    assert rep["expected_equivalent"] is False and rep["kv_mode"] == "last_loop"
    assert math.isfinite(rep["max_abs_diff"])
    assert model.config.kv_cache_mode == "per_loop" and model.config.n_recurrent_loops == 2
    assert "last_loop" in (verify_hf_cache_equivalence.__doc__ or "") and "NÃO é equivalente" in verify_hf_cache_equivalence.__doc__

    with pytest.raises(ValueError):
        verify_hf_cache_equivalence(model, ids, kv_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        verify_hf_cache_equivalence(model, ids[:, :1])


def test_verify_hf_cache_equivalence_exported_from_lib() -> None:
    import lib

    assert lib.verify_hf_cache_equivalence is verify_hf_cache_equivalence
    for name in ("verify_hf_cache_equivalence", "pass1_se", "wilson_ci", "mcnemar_pvalue", "paired_bootstrap_diff"):
        assert name in lib.__all__ and hasattr(lib, name)
    assert lib.pass1_se is pass1_se and lib.wilson_ci is wilson_ci
    assert lib.mcnemar_pvalue is mcnemar_pvalue and lib.paired_bootstrap_diff is paired_bootstrap_diff


@pytest.fixture
def saved_tiny_dory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # transformers 5.x rejeita layer_types == "mlp" ao validar a config no save/load
    monkeypatch.setattr(DoryConfig, "validate", lambda self: None, raising=False)
    monkeypatch.setattr(dory, "load_dory_tokenizer", lambda *a, **k: "TOKENIZER")
    model = _tiny_dory()
    model.save_pretrained(tmp_path)
    return tmp_path


def _rewrite_safetensors(path: Path, drop: str | None = None, add: dict[str, Any] | None = None) -> str | None:
    from safetensors.torch import load_file, save_file

    f = path / "model.safetensors"
    sd = load_file(str(f))
    dropped = None
    if drop is not None:
        dropped = next(k for k in sd if drop in k)
        del sd[dropped]
    sd.update(add or {})
    save_file(sd, str(f), metadata={"format": "pt"})
    return dropped


def test_load_dory_clean_checkpoint_no_warning(saved_tiny_dory: Path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, tok = load_dory(str(saved_tiny_dory), torch_dtype=torch.float32, device_map=None, n_loops=3)
    assert tok == "TOKENIZER" and isinstance(model, DoryForCausalLM)
    assert model.config.n_recurrent_loops == 3 and not model.training
    assert not [w for w in caught if "load_dory" in str(w.message)]


def test_load_dory_output_loading_info_supported_by_installed_transformers(saved_tiny_dory: Path) -> None:
    """`from_pretrained(output_loading_info=True)` tem de devolver (model, dict com missing/unexpected_keys)."""
    result = DoryForCausalLM.from_pretrained(str(saved_tiny_dory), output_loading_info=True, torch_dtype=torch.float32)
    assert isinstance(result, tuple) and len(result) == 2
    model, info = result
    assert isinstance(model, DoryForCausalLM) and isinstance(info, dict)
    assert "missing_keys" in info and "unexpected_keys" in info
    assert len(info["missing_keys"]) == 0 and len(info["unexpected_keys"]) == 0


def test_load_dory_missing_keys_strict_raises_and_lenient_warns(saved_tiny_dory: Path) -> None:
    dropped = _rewrite_safetensors(saved_tiny_dory, drop="layers.0.")
    with pytest.raises(RuntimeError, match="missing_keys") as exc:
        load_dory(str(saved_tiny_dory), torch_dtype=torch.float32, device_map=None)
    assert dropped is not None and dropped in str(exc.value)

    with pytest.warns(RuntimeWarning, match="missing_keys"):
        model, _ = load_dory(str(saved_tiny_dory), torch_dtype=torch.float32, device_map=None, strict_load=False)
    assert isinstance(model, DoryForCausalLM)


def test_load_dory_unexpected_keys_only_warn(saved_tiny_dory: Path) -> None:
    _rewrite_safetensors(saved_tiny_dory, add={"extra.weight": torch.zeros(2)})
    with pytest.warns(RuntimeWarning, match="unexpected_keys") as rec:
        model, _ = load_dory(str(saved_tiny_dory), torch_dtype=torch.float32, device_map=None)  # strict não levanta
    assert isinstance(model, DoryForCausalLM)
    assert any("extra.weight" in str(w.message) for w in rec)


def test_check_loading_info_tied_lm_head_tolerated_and_non_dict_ignored() -> None:
    tied = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True))
    untied = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=False))
    info = {"missing_keys": ["lm_head.weight"], "unexpected_keys": []}
    dory._check_loading_info(tied, info, "src")  # tied: não levanta
    with pytest.raises(RuntimeError):
        dory._check_loading_info(untied, info, "src")
    dory._check_loading_info(untied, None, "src")  # sem info (transformers sem suporte): não faz nada
    dory._check_loading_info(untied, {}, "src")


# ==============================================================================
# lib/io.py
# ==============================================================================
def test_checkpoint_state_json_written_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = CheckpointManager(tmp_path / "ck", max_to_keep=2, save_steps=10)
    ckpt = mgr.save_state(10, {"loss": 1.0})
    assert not (ckpt / "state.json.tmp").exists()  # tmp renomeado, nada sobra
    state = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    assert state["loss"] == 1.0 and state["step"] == 10 and "saved_at" in state

    # queda entre escrever o tmp e o rename: o checkpoint novo NÃO fica com state.json (truncado) e é ignorado
    def boom(src: Any, dst: Any) -> None:
        raise OSError("queda de energia")

    monkeypatch.setattr(lib_io.os, "replace", boom)
    with pytest.raises(OSError, match="queda"):
        mgr.save_state(20, {"loss": 0.5})
    monkeypatch.undo()
    assert not (tmp_path / "ck" / "checkpoint-20" / "state.json").exists()
    assert mgr.find_latest_checkpoint() == tmp_path / "ck" / "checkpoint-10"


def test_checkpoint_prune_ignores_incomplete_dirs(tmp_path: Path) -> None:
    root = tmp_path / "ck"
    mgr = CheckpointManager(root, max_to_keep=2, save_steps=10)
    mgr.save_state(10, {})
    mgr.save_state(20, {})
    (root / "checkpoint-30").mkdir()  # pela metade: sem state.json
    (root / "checkpoint-30" / "weights.bin").write_text("x", encoding="utf-8")

    mgr.save_state(40, {})
    names = sorted(p.name for p in root.iterdir())
    # o incompleto nunca conta para o limite nem é apagado; o válido mais antigo (10) sai
    assert names == ["checkpoint-20", "checkpoint-30", "checkpoint-40"]
    assert mgr.find_latest_checkpoint() == root / "checkpoint-40"

    # um incompleto MAIS NOVO que todos os válidos não vira "último"
    (root / "checkpoint-50").mkdir()
    assert mgr.find_latest_checkpoint() == root / "checkpoint-40"
    assert mgr.prune_old_checkpoints() == []
    assert (root / "checkpoint-30").exists() and (root / "checkpoint-50").exists()


def test_resumable_progress_repairs_torn_trailing_line(tmp_path: Path) -> None:
    f = tmp_path / "progress.jsonl"
    f.write_text(json.dumps({"item_id": "a", "v": 1}) + "\n" + '{"item_id": "b", "v"', encoding="utf-8")

    prog = ResumableProgress(f)
    assert prog.is_done("a") and not prog.is_done("b")  # linha truncada ignorada
    prog.record("c", {"v": 3})

    lines = f.read_text(encoding="utf-8").split("\n")
    assert lines[1] == '{"item_id": "b", "v"'  # a linha rasgada fica isolada na sua própria linha
    assert json.loads(lines[2]) == {"v": 3, "item_id": "c"}  # o novo registro não colou nela
    prog.record("d", {"v": 4})  # a correção é feita uma vez só
    assert len(f.read_text(encoding="utf-8").splitlines()) == 4

    again = ResumableProgress(f)
    assert again.is_done("a") and again.is_done("c") and again.is_done("d") and not again.is_done("b")
    assert len(again) == 3


def test_resumable_progress_clean_file_and_empty_file_get_no_extra_newline(tmp_path: Path) -> None:
    clean = tmp_path / "clean.jsonl"
    clean.write_text(json.dumps({"item_id": "a"}) + "\n", encoding="utf-8")
    p = ResumableProgress(clean)
    p.record("b", {})
    assert clean.read_text(encoding="utf-8").count("\n") == 2 and "\n\n" not in clean.read_text(encoding="utf-8")

    empty = tmp_path / "sub" / "empty.jsonl"
    p2 = ResumableProgress(empty)
    p2.record("x", {"k": 1})
    assert empty.read_text(encoding="utf-8").startswith("{")


_HF_VARS = ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE")


def _isdir_content(exists: bool):
    real = os.path.isdir

    def fake(p: Any) -> bool:
        return exists if str(p).replace("\\", "/") == "/content" else real(p)

    return fake


def test_hf_env_vars_only_set_on_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib_io, "is_colab", lambda: False)

    # fora do Colab (/content inexistente): HF_HOME do usuário preservado, o resto intocado
    for v in _HF_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HF_HOME", "/meu/cache")
    monkeypatch.setattr(lib_io.os.path, "isdir", _isdir_content(False))
    setup_drive_and_cache(local_fallback_root=tmp_path / "local")
    assert os.environ["HF_HOME"] == "/meu/cache"
    assert "HF_HUB_CACHE" not in os.environ and "HF_DATASETS_CACHE" not in os.environ

    # no Colab (/content existe) sem variáveis prévias: cache vai para o disco local, nunca para o Drive
    for v in _HF_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(lib_io.os.path, "isdir", _isdir_content(True))
    setup_drive_and_cache(local_fallback_root=tmp_path / "colab")
    assert os.environ["HF_HOME"] == lib_io.DEFAULT_LOCAL_HF_HOME
    assert os.environ["HF_HUB_CACHE"] == f"{lib_io.DEFAULT_LOCAL_HF_HOME}/hub"
    assert os.environ["HF_DATASETS_CACHE"] == f"{lib_io.DEFAULT_LOCAL_HF_HOME}/datasets"
    assert not any("drive" in os.environ[v].lower() for v in _HF_VARS)

    # no Colab com HF_HOME já definido: setdefault respeita o valor do usuário e deriva os demais dele
    for v in _HF_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HF_HOME", "/custom/hf")
    setup_drive_and_cache(local_fallback_root=tmp_path / "colab2")
    assert os.environ["HF_HOME"] == "/custom/hf" and os.environ["HF_HUB_CACHE"] == "/custom/hf/hub"


# ==============================================================================
# lib/hw.py
# ==============================================================================
@pytest.mark.parametrize(
    "vram_gib, expected",
    [
        (0.5, "t4_16"),
        (15.0, "t4_16"),
        (15.99, "t4_16"),
        (19.99, "t4_16"),
        (20.0, "a100_40"),
        (24.0, "a100_40"),
        (39.5, "a100_40"),
        (64.99, "a100_40"),
        (65.0, "a100_80"),
        (79.6, "a100_80"),
        (141.0, "a100_80"),
    ],
)
def test_profile_for_vram_buckets(vram_gib: float, expected: str) -> None:
    assert hw.profile_for_vram(vram_gib) == expected


@pytest.mark.parametrize(
    "mib, expected",
    [(15360, "t4_16"), (16384, "t4_16"), (22528, "a100_40"), (40960, "a100_40"), (81920, "a100_80")],
)
def test_detect_hardware_info_maps_nvidia_smi_vram_to_profile(
    mib: int, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hw, "_query_nvidia_smi", lambda: ("Fake GPU", mib / 1024.0))
    info = hw.detect_hardware_info()
    assert info.profile == expected and info.gpu_name == "Fake GPU" and info.vram_gb == round(mib / 1024.0, 2)
    assert hw.detect_hardware_profile() == expected
    assert hw.get_hw_config("sft")["max_seq_length"] == hw._HW_CONFIGS[expected]["sft"]["max_seq_length"]


def test_detect_hardware_info_cpu_only_falls_back_to_a100_40(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hw, "_query_nvidia_smi", lambda: None)
    monkeypatch.setattr(hw, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    info = hw.detect_hardware_info()
    assert info.profile == "a100_40" and info.vram_gb == 0.0 and info.cuda_available is False


def test_hw_configs_per_profile() -> None:
    assert hw.get_hw_config("sft", profile="t4_16")["precision"] == "fp16"
    assert hw.get_hw_config("sft", profile="t4_16")["max_seq_length"] == hw.SFT_MAX_SEQ_LENGTH_LOW_VRAM
    assert hw.get_hw_config("sft", profile="a100_80")["precision"] == "bf16"
    assert hw.get_hw_config("grpo", profile="t4_16")["num_generations"] == 4
    with pytest.raises(ValueError):
        hw.get_hw_config("sft", profile="h100")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hw.get_hw_config("nope", profile="t4_16")  # type: ignore[arg-type]


def _fake_torch(available: bool = True, capability: tuple[int, int] | Exception = (8, 0)) -> SimpleNamespace:
    def cap(_idx: int) -> tuple[int, int]:
        if isinstance(capability, Exception):
            raise capability
        return capability

    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available, get_device_capability=cap))


@pytest.mark.parametrize(
    "fake, expected",
    [
        (_fake_torch(True, (7, 5)), False),  # T4 / RTX 20xx: sem bf16 nativo
        (_fake_torch(True, (7, 0)), False),  # V100
        (_fake_torch(True, (8, 0)), True),  # A100
        (_fake_torch(True, (8, 9)), True),  # L4 / RTX 40xx
        (_fake_torch(True, (9, 0)), True),  # H100
        (_fake_torch(False, (8, 0)), False),  # sem CUDA
        (_fake_torch(True, RuntimeError("driver")), False),  # erro vira False
        (None, False),  # sem torch
    ],
)
def test_bf16_supported_uses_compute_capability(fake: Any, expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hw, "torch", fake)
    assert hw.bf16_supported() is expected
