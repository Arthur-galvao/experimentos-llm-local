"""Testes CPU (PyTorch) para F1c-v2 básico: lib/dory2_grpo.py e scripts/dory2_grpo.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from lib.dory2_grpo import (
    MIN_PASS_REWARD,
    GrpoRewardConfig,
    build_grpo_dataset,
    compute_group_advantages,
    compute_grpo_reward,
    compute_old_logprobs,
    dr_grpo_loss,
    dr_grpo_step,
    sequence_logprobs,
    write_suffix_cache_input_jsonl,
)


def _rollout(
    task_id: str = "taco/0",
    seed: int = 42,
    passed: bool = True,
    completion_tokens: int = 512,
    loops: int = 2,
    arm: str = "dory2_L2_last",
    truncated: bool = False,
    empty: bool = False,
    old_logprobs: list[float] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": task_id,
        "benchmark": "taco",
        "arm": arm,
        "seed": seed,
        "passed": passed,
        "prompt_tokens": 120,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": completion_tokens // 2,
        "elapsed_s": 1.2,
        "truncated": truncated,
        "empty": empty,
        "model": "dory",
        "loops": loops,
        "kv_mode": "last_loop",
        "prompt": "Solve problem X.",
        "reasoning": "step 1",
        "content": "print(42)",
        "completion": "<think>\nstep 1</think>print(42)",
    }
    if old_logprobs is not None:
        row["old_logprobs"] = old_logprobs
    return row


def _binary_outcome_rows() -> list[dict[str, Any]]:
    return [
        _rollout("taco/all-wrong", seed=1, passed=False, completion_tokens=10),
        _rollout("taco/all-wrong", seed=2, passed=False, completion_tokens=900),
        _rollout("taco/mixed", seed=1, passed=True, completion_tokens=200),
        _rollout("taco/mixed", seed=2, passed=False, completion_tokens=800),
        _rollout("taco/all-correct", seed=1, passed=True, completion_tokens=200),
        _rollout("taco/all-correct", seed=2, passed=True, completion_tokens=1200),
    ]


def test_reward_len_alpha_vs_control() -> None:
    short_ok = _rollout(passed=True, completion_tokens=256, loops=2)
    long_ok = _rollout(passed=True, completion_tokens=2048, loops=2)
    fail_long = _rollout(passed=False, completion_tokens=1024, loops=2, truncated=True)

    ctrl = GrpoRewardConfig(len_alpha=0.0, l_ref=1024.0)
    treat = GrpoRewardConfig(len_alpha=0.1, l_ref=1024.0, free_tokens=0, loop_cost_scale=0.5, truncated_penalty=0.05)

    assert compute_grpo_reward(short_ok, ctrl) == pytest.approx(1.0)
    assert compute_grpo_reward(long_ok, ctrl) == pytest.approx(1.0)
    assert compute_grpo_reward(fail_long, ctrl) == pytest.approx(0.0)

    r_short = compute_grpo_reward(short_ok, treat)
    r_long = compute_grpo_reward(long_ok, treat)
    r_fail = compute_grpo_reward(fail_long, treat)
    # loops=2 -> cost_factor=1.5; short excess=0.25 -> 1 - 0.1*0.25*1.5 = 0.9625
    assert r_short == pytest.approx(0.9625)
    assert r_long == pytest.approx(1.0 - 0.1 * 2.0 * 1.5)
    assert r_fail == 0.0
    assert r_short > r_long > r_fail


def test_reward_extreme_pass_always_beats_short_failure() -> None:
    cfg = GrpoRewardConfig(len_alpha=5.0, l_ref=1024.0, loop_cost_scale=1.0, truncated_penalty=100.0)
    fail_short = _rollout(passed=False, completion_tokens=10, loops=1)

    for tokens in (11_000, 100_000):
        extreme_pass = _rollout(passed=True, completion_tokens=tokens, loops=4, truncated=True)
        r_pass = compute_grpo_reward(extreme_pass, cfg)
        r_fail = compute_grpo_reward(fail_short, cfg)
        assert r_pass == pytest.approx(MIN_PASS_REWARD)
        assert r_pass > r_fail == 0.0


def test_reward_len_alpha_zero_control_even_at_extremes() -> None:
    cfg = GrpoRewardConfig(len_alpha=0.0, l_ref=1024.0, loop_cost_scale=10.0, truncated_penalty=10.0)
    extreme_pass = _rollout(passed=True, completion_tokens=100_000, loops=4, truncated=True)
    extreme_fail = _rollout(passed=False, completion_tokens=100_000, loops=4, truncated=True)

    assert compute_grpo_reward(extreme_pass, cfg) == 1.0
    assert compute_grpo_reward(extreme_fail, cfg) == 0.0


def test_dr_grpo_group_advantages_no_std_bias() -> None:
    rewards = [1.0, 0.8, 0.0, 0.0]
    adv_dr = compute_group_advantages(rewards, normalize_std=False)
    assert sum(adv_dr) == pytest.approx(0.0)
    assert adv_dr == pytest.approx([0.55, 0.35, -0.45, -0.45])

    # Classic std-normalized ablation
    adv_std = compute_group_advantages(rewards, normalize_std=True)
    assert sum(adv_std) == pytest.approx(0.0)
    assert abs(adv_std[0]) > abs(adv_dr[0])

    # Zero-variance group
    assert compute_group_advantages([0.5, 0.5], normalize_std=True) == [0.0, 0.0]


def test_all_wrong_group_has_exactly_zero_advantages() -> None:
    rows = [
        _rollout("taco/all-wrong", seed=1, passed=False, completion_tokens=10, loops=4),
        _rollout("taco/all-wrong", seed=2, passed=False, completion_tokens=100_000, loops=4, truncated=True),
    ]
    examples, summary = build_grpo_dataset(
        rows,
        reward_cfg=GrpoRewardConfig(len_alpha=5.0, loop_cost_scale=1.0, truncated_penalty=100.0),
        min_group_size=2,
    )

    assert [ex["reward"] for ex in examples] == [0.0, 0.0]
    assert [ex["advantage"] for ex in examples] == [0.0, 0.0]
    assert summary["zero_variance_groups"] == 1

    adv_torch = torch.tensor([ex["advantage"] for ex in examples], dtype=torch.float64)
    assert torch.equal(adv_torch, torch.zeros(2, dtype=torch.float64))


def test_binary_disagreement_diagnostics_default_keeps_unanimous_correct() -> None:
    examples, summary = build_grpo_dataset(
        _binary_outcome_rows(),
        reward_cfg=GrpoRewardConfig(len_alpha=0.1, l_ref=1024.0),
        min_group_size=2,
    )

    assert summary["n_groups"] == 3
    assert summary["n_rollouts"] == 6
    assert summary["require_binary_disagreement"] is False
    assert summary["binary_disagreement_filtered_groups"] == 0
    assert summary["pass_outcome_groups_total"] == 3
    assert summary["pass_outcome_all_wrong_groups"] == 1
    assert summary["pass_outcome_mixed_binary_groups"] == 1
    assert summary["pass_outcome_all_correct_groups"] == 1
    assert summary["pass_outcome_all_wrong_fraction"] == pytest.approx(1 / 3)
    assert summary["pass_outcome_mixed_binary_fraction"] == pytest.approx(1 / 3)
    assert summary["pass_outcome_all_correct_fraction"] == pytest.approx(1 / 3)
    assert summary["pass_outcome_all_correct_with_reward_variation_groups"] == 1
    assert summary["pass_outcome_all_correct_with_reward_variation_fraction"] == pytest.approx(1.0)
    assert summary["binary_disagreement_filter_would_drop_groups"] == 2
    assert summary["binary_disagreement_filter_would_drop_group_fraction"] == pytest.approx(2 / 3)
    assert summary["binary_disagreement_filter_would_drop_rollouts"] == 4
    assert summary["binary_disagreement_filter_would_drop_rollout_fraction"] == pytest.approx(2 / 3)
    assert summary["binary_disagreement_filter_would_drop_all_correct_groups"] == 1
    assert summary["binary_disagreement_filter_would_drop_all_wrong_groups"] == 1

    correct = {ex["seed"]: ex for ex in examples if ex["task_id"] == "taco/all-correct"}
    assert set(correct) == {1, 2}
    assert correct[1]["reward"] > correct[2]["reward"]
    assert correct[1]["advantage"] > correct[2]["advantage"]


def test_require_binary_disagreement_opt_in_filters_unanimous_groups() -> None:
    examples, summary = build_grpo_dataset(
        _binary_outcome_rows(),
        reward_cfg=GrpoRewardConfig(len_alpha=0.1, l_ref=1024.0),
        min_group_size=2,
        require_binary_disagreement=True,
    )

    assert summary["require_binary_disagreement"] is True
    assert summary["n_groups"] == 1
    assert summary["n_rollouts"] == 2
    assert {ex["task_id"] for ex in examples} == {"taco/mixed"}
    assert summary["pass_outcome_all_correct_groups"] == 1
    assert summary["pass_outcome_all_correct_with_reward_variation_groups"] == 1
    assert summary["binary_disagreement_filtered_groups"] == 2
    assert summary["binary_disagreement_filtered_rollouts"] == 4
    assert summary["binary_disagreement_filtered_all_correct_groups"] == 1
    assert summary["binary_disagreement_filtered_all_wrong_groups"] == 1
    assert summary["binary_disagreement_filter_would_drop_group_fraction"] == pytest.approx(2 / 3)
    assert summary["binary_disagreement_filter_would_keep_group_fraction"] == pytest.approx(1 / 3)


def test_build_grpo_dataset_grouping_and_no_fake_logprobs() -> None:
    rows = [
        _rollout("taco/1", seed=1, passed=True, completion_tokens=200),
        _rollout("taco/1", seed=2, passed=True, completion_tokens=1200),
        _rollout("taco/1", seed=3, passed=False, completion_tokens=800),
        _rollout("taco/2", seed=1, passed=True, completion_tokens=400),  # group size 1 -> skipped
    ]
    examples, summary = build_grpo_dataset(
        rows,
        reward_cfg=GrpoRewardConfig(len_alpha=0.1, l_ref=1024.0),
        min_group_size=2,
    )
    assert summary["n_groups"] == 1
    assert summary["n_rollouts"] == 3
    assert summary["skipped_small_groups"] == 1
    assert summary["recorded_old_logprobs_count"] == 0
    assert summary["has_all_recorded_old_logprobs"] is False
    assert all(ex["old_logprobs"] is None for ex in examples)
    assert sum(ex["advantage"] for ex in examples) == pytest.approx(0.0)
    # Shorter pass gets higher advantage than longer pass
    by_seed = {ex["seed"]: ex for ex in examples}
    assert by_seed[1]["advantage"] > by_seed[2]["advantage"] > by_seed[3]["advantage"]

    # Duplicate (task_id, seed) rejected
    with pytest.raises(ValueError, match="duplicado"):
        build_grpo_dataset([_rollout("taco/1", seed=1), _rollout("taco/1", seed=1)])


def test_grouping_isolates_prompt_generation_policy_and_presence() -> None:
    rows = []
    for seed, passed in ((1, True), (2, False)):
        rows.append(_rollout("taco/iso", seed=seed, passed=passed))
    prompt_variant = dict(_rollout("taco/iso", seed=1, passed=True))
    prompt_variant["prompt"] = "Solve problem X with a different prompt."
    rows.append(prompt_variant)
    prompt_variant2 = dict(prompt_variant)
    prompt_variant2["seed"] = 2
    prompt_variant2["passed"] = False
    rows.append(prompt_variant2)

    examples, summary = build_grpo_dataset(rows)
    assert summary["n_groups"] == 2
    assert len({ex["group_key"] for ex in examples}) == 2
    assert all(ex["group_size"] == 2 for ex in examples)

    cfg_rows = []
    for extra in ({}, {"temperature": 1.0}, {"adapter_revision": "a1"}, {"adapter_revision": "a2"}):
        for seed, passed in ((1, True), (2, False)):
            row = _rollout("taco/iso-cfg", seed=seed, passed=passed)
            row.update(extra)
            cfg_rows.append(row)
    examples, summary = build_grpo_dataset(cfg_rows)
    assert summary["n_groups"] == 4
    assert len({ex["group_key"] for ex in examples}) == 4
    assert summary["distinct_policy_keys"] == 4
    assert len({ex["cache_key"] for ex in examples}) == len(examples)

    dup_cache = [dict(x) for x in cfg_rows[:2]]
    dup_cache[0]["cache_key"] = "dup-key"
    dup_cache[1]["cache_key"] = "dup-key"
    dup_cache[1]["seed"] = 99
    with pytest.raises(ValueError, match="cache_key duplicada"):
        build_grpo_dataset(dup_cache)

    # A mesma seed pode existir em políticas isoladas; duplicata é rejeitada apenas na mesma identidade.
    a = _rollout("taco/dup", seed=7)
    b = _rollout("taco/dup", seed=7, passed=False)
    b["adapter_revision"] = "a1"
    examples, _ = build_grpo_dataset([a, b], min_group_size=2)
    assert examples == []  # cada política isolada fica com grupo pequeno, sem acusar duplicata
    with pytest.raises(ValueError, match="mesma identidade isolada"):
        build_grpo_dataset([a, dict(a)])


def test_grouping_does_not_mix_absent_and_present_logprobs_or_quantization() -> None:
    rows = []
    for extra in ({}, {"quantization": "none"}, {"quantization": None}):
        for seed, passed in ((1, True), (2, False)):
            row = _rollout("taco/presence", seed=seed, passed=passed)
            row.update(extra)
            rows.append(row)
    examples, _ = build_grpo_dataset(rows)
    assert len({ex["group_key"] for ex in examples}) == 3

    lp_rows = []
    for mode in ("absent", "null", "recorded"):
        for seed, passed in ((1, True), (2, False)):
            row = _rollout("taco/lp-presence", seed=seed, passed=passed)
            if mode == "null":
                row["old_logprobs"] = None
            elif mode == "recorded":
                row["old_logprobs"] = [-0.2, -0.3]
            lp_rows.append(row)
    examples, _ = build_grpo_dataset(lp_rows)
    assert len({ex["group_key"] for ex in examples}) == 3


def test_rollout_token_and_metadata_validation_errors(tmp_path: Path) -> None:
    base = [_rollout("taco/err", seed=1), _rollout("taco/err", seed=2, passed=False)]

    missing = dict(base[0])
    missing.pop("completion_tokens")
    with pytest.raises(ValueError, match="completion_tokens ausente"):
        build_grpo_dataset([missing, base[1]])

    bad_zero = dict(base[0])
    bad_zero["completion_tokens"] = 0
    with pytest.raises(ValueError, match="completion_tokens=0"):
        build_grpo_dataset([bad_zero, base[1]])

    bad_lp = dict(base[0])
    bad_lp["old_logprobs"] = [-0.1, float("nan")]
    with pytest.raises(ValueError, match="NaN/inf"):
        build_grpo_dataset([bad_lp, base[1]])

    bad_positive_lp = dict(base[0])
    bad_positive_lp["old_logprobs"] = [0.5]
    with pytest.raises(ValueError, match="logprob positivo"):
        build_grpo_dataset([bad_positive_lp, base[1]])

    bad_temp = dict(base[0])
    bad_temp["temperature"] = float("inf")
    with pytest.raises(ValueError, match="temperature"):
        build_grpo_dataset([bad_temp, base[1]])

    zero_empty = dict(base[0])
    zero_empty.update(
        {
            "passed": False,
            "empty": True,
            "completion_tokens": 0,
            "reasoning": "",
            "content": "",
            "completion": "",
        }
    )
    examples, summary = build_grpo_dataset([zero_empty, base[1]])
    assert summary["zero_completion_token_rollouts"] == 1
    assert summary["zero_trainable_completion_rollouts"] == 1

    whitespace = dict(base[0])
    whitespace.pop("completion")
    whitespace.update(
        {
            "seed": 3,
            "passed": False,
            "empty": True,
            "completion_tokens": 2,
            "reasoning": "",
            "content": " \n\t",
        }
    )
    examples, summary = build_grpo_dataset([whitespace, base[0]])
    whitespace_ex = next(ex for ex in examples if ex["seed"] == 3)
    assert whitespace_ex["has_trainable_completion"] is False
    assert whitespace_ex["completion"].endswith(" \n\t")
    assert whitespace_ex["completion_tokens"] == 2
    assert whitespace_ex["reward"] == 0.0
    assert whitespace_ex["advantage"] != 0.0
    assert whitespace_ex["group_size"] == 2

    empty_scaffold = dict(base[0])
    empty_scaffold.update(
        {
            "seed": 4,
            "passed": False,
            "empty": True,
            "completion_tokens": 42,
            "reasoning": "",
            "content": "",
            "completion": "<think></think>",
        }
    )
    examples, _summary = build_grpo_dataset([empty_scaffold, base[0]])
    empty_ex = next(ex for ex in examples if ex["seed"] == 4)
    assert empty_ex["completion"] == "<think></think>"
    assert empty_ex["completion_tokens"] == 42
    assert empty_ex["reward"] == 0.0
    assert empty_ex["has_trainable_completion"] is False
    assert empty_ex["advantage"] != 0.0

    cache_input = tmp_path / "cache_input.jsonl"
    write_suffix_cache_input_jsonl(examples, cache_input)
    cache_rows = [json.loads(line) for line in cache_input.read_text(encoding="utf-8").splitlines()]
    assert len(cache_rows) == 1
    assert cache_rows[0]["completion"] == base[0]["completion"]

    reasoning_only = dict(base[0])
    reasoning_only.update(
        {
            "seed": 5,
            "passed": False,
            "empty": True,
            "completion_tokens": 42,
            "reasoning": "step 1",
            "content": "",
            "completion": "<think>\nstep 1</think>",
        }
    )
    examples, _summary = build_grpo_dataset([reasoning_only, base[0]])
    reasoning_ex = next(ex for ex in examples if ex["seed"] == 5)
    assert reasoning_ex["completion_tokens"] == 42
    assert reasoning_ex["reward"] == 0.0
    assert reasoning_ex["advantage"] != 0.0
    assert reasoning_ex["has_trainable_completion"] is False

    bad_passed = dict(empty_scaffold)
    bad_passed["passed"] = True
    with pytest.raises(ValueError, match="aprovado sem resposta final"):
        build_grpo_dataset([bad_passed, base[0]])

    bad_empty = dict(base[0])
    bad_empty.update({"passed": False, "empty": True})
    with pytest.raises(ValueError, match="empty=true contradiz"):
        build_grpo_dataset([bad_empty, base[0]])


def test_build_grpo_dataset_rejects_malformed_or_leaked_completion() -> None:
    base = [_rollout("taco/1", seed=1), _rollout("taco/1", seed=2, passed=False)]

    bad_old_format = dict(base[0])
    bad_old_format["completion"] = "<think>\nstep 1\n</think>\nprint(42)"
    with pytest.raises(ValueError, match="completion inválida"):
        build_grpo_dataset([bad_old_format, base[1]])

    bad_special = dict(base[0])
    bad_special["completion"] = "<think>\nstep 1</think>print(42)<|im_end|>"
    with pytest.raises(ValueError, match="special_token_leak"):
        build_grpo_dataset([bad_special, base[1]])

    bad_parts = dict(base[0])
    bad_parts.pop("completion")
    bad_parts["reasoning"] = "step </think> vazado"
    with pytest.raises(ValueError, match="malformed_tags"):
        build_grpo_dataset([bad_parts, base[1]])


def test_build_grpo_dataset_reconstructs_canonical_completion() -> None:
    rows = []
    for seed, passed in ((1, True), (2, False)):
        row = _rollout("taco/1", seed=seed, passed=passed)
        row.pop("completion")
        rows.append(row)
    examples, _ = build_grpo_dataset(rows)
    assert examples[0]["completion"] == "<think>\nstep 1</think>print(42)"


def test_masked_loss_clipping_and_gradients_cpu() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 6, 10
    logits = torch.randn(B, T, V, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    mask = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.float32)

    new_lp = sequence_logprobs(logits, targets, mask)
    # Shift old_lp so ratio >> 1 + clip_eps on active tokens to trigger clipping
    old_lp = (new_lp.detach() - 0.8) * mask
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)

    loss, metrics = dr_grpo_loss(new_lp, old_lp, adv, mask, clip_eps=0.2, max_completion_len=4)
    loss.backward()

    assert logits.grad is not None
    # Masked-out prompt/padding positions must have strictly zero gradient
    assert torch.all(logits.grad[0, :2] == 0.0)
    assert torch.all(logits.grad[0, 5] == 0.0)
    assert torch.all(logits.grad[1, :2] == 0.0)
    assert torch.all(logits.grad[1, 4:] == 0.0)

    # For row 0: adv > 0 and ratio = exp(0.8) > 1.2 -> clipped! Gradient on row 0 active tokens is 0.
    assert torch.all(logits.grad[0, 2:5] == 0.0)
    # For row 1: adv < 0 and ratio = exp(0.8) > 1.2 -> surr1 = ratio*adv < surr2 = 1.2*adv, NOT clipped -> nonzero grad.
    assert logits.grad[1, 2:4].abs().sum().item() > 0.0
    assert metrics["clip_frac"] == pytest.approx(1.0)

    # KL penalty requires ref_logprobs
    with pytest.raises(ValueError, match="ref_logprobs"):
        dr_grpo_loss(new_lp.detach(), old_lp, adv, mask, kl_beta=0.05)


def test_dr_grpo_step_updates_weights_with_real_old_logprobs() -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Embedding(16, 8), nn.Linear(8, 16))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    input_ids = torch.randint(0, 16, (2, 5))
    target_ids = torch.randint(0, 16, (2, 5))
    mask = torch.tensor([[0, 1, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.float32)

    old_lp = compute_old_logprobs(model, input_ids, target_ids, mask)
    adv = torch.tensor([0.5, -0.5], dtype=torch.float32)
    before = [p.detach().clone() for p in model.parameters()]

    m = dr_grpo_step(
        model,
        opt,
        input_ids=input_ids,
        target_ids=target_ids,
        completion_mask=mask,
        old_logprobs=old_lp,
        advantages=adv,
        kl_beta=0.02,
        ref_logprobs=old_lp,
    )
    assert m["mean_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert m["kl"] == pytest.approx(0.0, abs=1e-5)
    assert m["grad_norm"] > 0.0
    assert any(not torch.equal(p0, p1) for p0, p1 in zip(before, model.parameters()))


def test_cli_build_batch_require_binary_disagreement_dry_run(tmp_path: Path) -> None:
    rollouts = tmp_path / "binary_rollouts.jsonl"
    rollouts.write_text("\n".join(json.dumps(r) for r in _binary_outcome_rows()) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_grpo",
            "build-batch",
            "--len-alpha",
            "0.1",
            "--require-binary-disagreement",
            str(rollouts),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["require_binary_disagreement"] is True
    assert summary["n_groups"] == 1
    assert summary["n_rollouts"] == 2
    assert summary["pass_outcome_groups_total"] == 3
    assert summary["binary_disagreement_filtered_groups"] == 2
    assert summary["binary_disagreement_filter_would_drop_group_fraction"] == pytest.approx(2 / 3)


def test_cli_build_batch_and_smoke_cpu(tmp_path: Path) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _rollout("taco/10", seed=1, passed=True, completion_tokens=300),
                _rollout("taco/10", seed=2, passed=False, completion_tokens=900),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_batch = tmp_path / "grpo_batch.jsonl"
    cache_input = tmp_path / "cache_input.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dory2_grpo",
            "build-batch",
            "--len-alpha",
            "0.1",
            "-o",
            str(out_batch),
            "--cache-input-output",
            str(cache_input),
            str(rollouts),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["n_groups"] == 1
    assert summary["n_rollouts"] == 2
    assert out_batch.is_file()
    cache_rows = [json.loads(ln) for ln in cache_input.read_text(encoding="utf-8").splitlines()]
    assert len(cache_rows) == 2
    assert {row["task_id"] for row in cache_rows} == {
        json.loads(ln)["cache_key"] for ln in out_batch.read_text(encoding="utf-8").splitlines()
    }

    before_input = rollouts.read_text(encoding="utf-8")
    for bad_args in (
        ["--cache-input-output", str(rollouts)],
        ["-o", str(out_batch), "--cache-input-output", str(out_batch)],
    ):
        proc_bad = subprocess.run(
            [sys.executable, "-m", "scripts.dory2_grpo", "build-batch", *bad_args, str(rollouts)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode != 0
    assert rollouts.read_text(encoding="utf-8") == before_input

    proc_smoke = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_grpo", "smoke-cpu", "--steps", "2", "--kl-beta", "0.01"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_smoke.returncode == 0, proc_smoke.stderr
    smoke_out = json.loads(proc_smoke.stdout)
    assert len(smoke_out["steps"]) == 2
    assert smoke_out["steps"][0]["grad_norm"] > 0.0
