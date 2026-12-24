#!/usr/bin/env python3
"""CLI F1c-v2 básico: Dr. GRPO offline a partir de rollouts TACO JSONL do Dory2.0.

Exemplos:
  python -m scripts.dory2_grpo build-batch \
    --len-alpha 0.1 --l-ref 1024 -o results/grpo_batch.jsonl \
    results/dory2_rollout_shard*.jsonl

  python -m scripts.dory2_grpo smoke-cpu --steps 2 --len-alpha 0.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from lib.dory2_grpo import (
    DEFAULT_CLIP_EPS,
    DEFAULT_L_REF,
    DEFAULT_LEN_ALPHA,
    GrpoRewardConfig,
    build_grpo_dataset,
    compute_group_advantages,
    compute_grpo_reward,
    compute_old_logprobs,
    dr_grpo_step,
    load_rollout_jsonl,
    write_grpo_jsonl,
)


class _TinyCausalLM(nn.Module):
    """Modelo mínimo apenas para smoke test CPU da perda mascarada e gradientes."""

    def __init__(self, vocab_size: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.emb(input_ids)))


def _cmd_build_batch(args: argparse.Namespace) -> int:
    rows = load_rollout_jsonl(args.inputs)
    cfg = GrpoRewardConfig(
        len_alpha=args.len_alpha,
        l_ref=args.l_ref,
        free_tokens=args.free_tokens,
        loop_cost_scale=args.loop_cost_scale,
        truncated_penalty=args.truncated_penalty,
    )
    examples, summary = build_grpo_dataset(
        rows,
        reward_cfg=cfg,
        min_group_size=args.min_group_size,
        normalize_std=args.normalize_std,
        arm=args.arm,
        drop_zero_variance=args.drop_zero_variance,
        require_binary_disagreement=args.require_binary_disagreement,
    )
    if args.output is not None:
        write_grpo_jsonl(examples, args.output)
        summary["output"] = str(args.output)
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_smoke_cpu(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    model = _TinyCausalLM(vocab_size=32, hidden=16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    input_ids = torch.randint(1, 32, (4, 12))
    target_ids = torch.randint(1, 32, (4, 12))
    mask = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    old_lp = compute_old_logprobs(model, input_ids, target_ids, mask)
    reward_cfg = GrpoRewardConfig(len_alpha=args.len_alpha, l_ref=1024.0)
    rewards = [
        compute_grpo_reward({"passed": True, "completion_tokens": 256, "loops": 1}, reward_cfg),
        compute_grpo_reward({"passed": True, "completion_tokens": 1024, "loops": 1}, reward_cfg),
        compute_grpo_reward({"passed": False, "completion_tokens": 128, "loops": 1}, reward_cfg),
        compute_grpo_reward({"passed": False, "completion_tokens": 512, "loops": 1}, reward_cfg),
    ]
    adv = torch.tensor(compute_group_advantages(rewards), dtype=torch.float32)

    history = []
    for step in range(args.steps):
        metrics = dr_grpo_step(
            model,
            opt,
            input_ids=input_ids,
            target_ids=target_ids,
            completion_mask=mask,
            old_logprobs=old_lp,
            advantages=adv,
            clip_eps=args.clip_eps,
            kl_beta=args.kl_beta,
            ref_logprobs=old_lp if args.kl_beta > 0 else None,
            max_completion_len=8,
        )
        history.append({"step": step, **metrics})

    sys.stdout.write(json.dumps({"steps": history}, indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_grpo",
        description="F1c-v2 básico: Dr. GRPO offline sobre rollouts TACO JSONL do Dory2.0.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-batch", help="Gera lote JSONL Dr. GRPO com recompensas e vantagens por grupo.")
    b.add_argument("inputs", nargs="+", help="Arquivos JSONL de rollouts de scripts.dory2_rollout.")
    b.add_argument("-o", "--output", type=Path, default=None, help="JSONL de saída do lote Dr. GRPO.")
    b.add_argument("--arm", type=str, default=None, help="Filtra apenas registros deste braço.")
    b.add_argument("--len-alpha", type=float, default=DEFAULT_LEN_ALPHA, help="Peso da penalidade de comprimento (0.0 = controle).")
    b.add_argument("--l-ref", type=float, default=DEFAULT_L_REF, help="Comprimento de referência em tokens.")
    b.add_argument("--free-tokens", type=int, default=0, help="Tokens gratuitos antes da penalidade.")
    b.add_argument("--loop-cost-scale", type=float, default=0.0, help="Fator de custo extra por loop adicional (L-1).")
    b.add_argument("--truncated-penalty", type=float, default=0.0, help="Penalidade fixa adicional em rollouts truncados.")
    b.add_argument("--min-group-size", type=int, default=2, help="Mínimo de seeds distintas por task_id.")
    b.add_argument("--normalize-std", action="store_true", help="Divide vantagens por std (ablation GRPO clássico).")
    b.add_argument("--drop-zero-variance", action="store_true", help="Descarta grupos com vantagem zero.")
    b.add_argument(
        "--require-binary-disagreement",
        action="store_true",
        help="Opt-in: mantém apenas grupos com pelo menos um acerto e uma falha.",
    )
    b.set_defaults(func=_cmd_build_batch)

    s = sub.add_parser("smoke-cpu", help="Smoke test PyTorch CPU do objetivo Dr. GRPO mascarado.")
    s.add_argument("--steps", type=int, default=2, help="Número de passos de otimização.")
    s.add_argument("--seed", type=int, default=0, help="Seed determinística.")
    s.add_argument("--len-alpha", type=float, default=DEFAULT_LEN_ALPHA, help="Peso de penalidade no smoke test.")
    s.add_argument("--clip-eps", type=float, default=DEFAULT_CLIP_EPS, help="Epsilon de clipping PPO/GRPO.")
    s.add_argument("--kl-beta", type=float, default=0.0, help="Coeficiente KL contra pi_old.")
    s.set_defaults(func=_cmd_smoke_cpu)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
