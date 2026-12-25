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
    write_suffix_cache_input_jsonl,
)
from lib.dory2_grpo_suffix import GrpoSuffixUpdateConfig, run_suffix_grpo_update
from lib.dory2_suffix import DEFAULT_TARGETS
from lib.dory2_train import DORY2_HF_REVISION, DORY2_MODEL_ID


class _TinyCausalLM(nn.Module):
    """Modelo mínimo apenas para smoke test CPU da perda mascarada e gradientes."""

    def __init__(self, vocab_size: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.emb(input_ids)))


def _cmd_build_batch(args: argparse.Namespace) -> int:
    input_paths = {Path(raw).expanduser().resolve() for raw in args.inputs}
    output_paths = {
        label: path.expanduser().resolve()
        for label, path in (("output", args.output), ("cache-input-output", args.cache_input_output))
        if path is not None
    }
    for label, path in output_paths.items():
        if path in input_paths:
            raise ValueError(f"--{label} não pode sobrescrever um arquivo de entrada de rollouts: {path}")
    if args.output is not None and args.cache_input_output is not None:
        if output_paths["output"] == output_paths["cache-input-output"]:
            raise ValueError("--cache-input-output não pode ser o mesmo arquivo que --output")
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
    if args.cache_input_output is not None:
        write_suffix_cache_input_jsonl(examples, args.cache_input_output)
        summary["cache_input_output"] = str(args.cache_input_output)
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


def _cmd_suffix_update(args: argparse.Namespace) -> int:
    cfg = GrpoSuffixUpdateConfig(
        batch_path=str(args.batch),
        cache_dir=str(args.cache_dir),
        adapter_output=str(args.adapter_output),
        model_path=str(args.model_path) if args.model_path else None,
        model_id=args.model_id,
        revision=args.revision,
        tokenizer_id=args.tokenizer_id,
        tokenizer_revision=args.tokenizer_revision,
        policy_version=args.policy_version,
        adapter_id=args.adapter_id,
        adapter_revision=args.adapter_revision,
        initial_adapter=str(args.initial_adapter) if args.initial_adapter else None,
        quantization=args.quantization,
        num_loops=args.num_loops,
        max_seq_len=args.max_seq_len,
        system_prompt=args.system_prompt,
        normalize_missing_think=args.normalize_missing_think,
        dtype=args.dtype,
        backend_gdp=args.backend_gdp,
        device=args.device,
        micro_batch_size=args.micro_batch_size,
        updates=args.updates,
        lr=args.lr,
        weight_decay=args.weight_decay,
        clip_eps=args.clip_eps,
        max_grad_norm=args.max_grad_norm,
        ce_chunk_size=args.ce_chunk_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=tuple(args.target_modules),
        checkpoint_group_size=args.checkpoint_group_size,
    )
    result = run_suffix_grpo_update(cfg)
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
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
    b.add_argument(
        "--cache-input-output",
        type=Path,
        default=None,
        help="JSONL auxiliar {task_id,prompt,completion} com task_id=cache_key para gerar cache de sufixo por rollout.",
    )
    b.add_argument("--arm", type=str, default=None, help="Filtra apenas registros deste braço.")
    b.add_argument("--len-alpha", type=float, default=DEFAULT_LEN_ALPHA, help="Peso da penalidade de comprimento (0.0 = controle).")
    b.add_argument("--l-ref", type=float, default=DEFAULT_L_REF, help="Comprimento de referência em tokens.")
    b.add_argument("--free-tokens", type=int, default=0, help="Tokens gratuitos antes da penalidade.")
    b.add_argument("--loop-cost-scale", type=float, default=0.0, help="Fator de custo extra por loop adicional (L-1).")
    b.add_argument("--truncated-penalty", type=float, default=0.0, help="Penalidade fixa adicional em rollouts truncados.")
    b.add_argument("--min-group-size", type=int, default=2, help="Mínimo de seeds distintas por identidade isolada de grupo.")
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

    u = sub.add_parser(
        "suffix-update",
        help="Opt-in estrito: update offline real no sufixo LoRA Dory2 via cache validado (sem geração online).",
    )
    u.add_argument("--batch", type=Path, required=True, help="JSONL produzido por build-batch com metadados de isolamento/proveniência.")
    u.add_argument("--cache-dir", type=Path, required=True, help="Cache de sufixo v2 torch-pt/npz correspondente aos rollouts.")
    u.add_argument("--adapter-output", type=Path, required=True, help="Destino do adapter LoRA de sufixo (.pt).")
    u.add_argument("--model-path", type=Path, default=None, help="Checkout local do checkpoint Dory2; nunca baixa implicitamente.")
    u.add_argument("--model-id", type=str, default=DORY2_MODEL_ID)
    u.add_argument("--revision", type=str, default=DORY2_HF_REVISION)
    u.add_argument("--tokenizer-id", type=str, required=True, help="ID do tokenizer que gerou/tokenizou os rollouts.")
    u.add_argument("--tokenizer-revision", type=str, required=True, help="Revisão do tokenizer que gerou/tokenizou os rollouts.")
    u.add_argument("--policy-version", type=str, required=True, help="Versão externa da política geradora; deve coincidir com o batch.")
    u.add_argument("--adapter-id", type=str, default="base", help="ID do adapter da política geradora ('base' sem adapter).")
    u.add_argument("--adapter-revision", type=str, default="none", help="Revisão do adapter da política geradora ('none' sem adapter).")
    u.add_argument("--initial-adapter", type=Path, default=None, help="Adapter LoRA inicial da política geradora, quando adapter-id não for base.")
    u.add_argument("--quantization", type=str, default="none", help="Somente 'none' é aceito; quantização altera logprobs e é rejeitada.")
    u.add_argument("--num-loops", type=int, default=2)
    u.add_argument("--max-seq-len", type=int, default=1024)
    u.add_argument("--system-prompt", type=str, default="")
    u.add_argument("--normalize-missing-think", action="store_true")
    u.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    u.add_argument("--backend-gdp", choices=("fla", "torch"), default="fla")
    u.add_argument("--device", type=str, default="cuda")
    u.add_argument("--micro-batch-size", type=int, default=1)
    u.add_argument("--updates", type=int, default=1, help="Número de updates offline sobre o mesmo batch; não é geração online.")
    u.add_argument("--lr", type=float, default=1e-4)
    u.add_argument("--weight-decay", type=float, default=0.0)
    u.add_argument("--clip-eps", type=float, default=DEFAULT_CLIP_EPS)
    u.add_argument("--max-grad-norm", type=float, default=1.0)
    u.add_argument("--ce-chunk-size", type=int, default=256)
    u.add_argument("--lora-r", type=int, default=16)
    u.add_argument("--lora-alpha", type=int, default=32)
    u.add_argument("--lora-dropout", type=float, default=0.0)
    u.add_argument("--target-modules", nargs="+", default=list(DEFAULT_TARGETS))
    u.add_argument("--checkpoint-group-size", type=int, default=1)
    u.set_defaults(func=_cmd_suffix_update)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
