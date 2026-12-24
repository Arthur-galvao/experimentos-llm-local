"""F1c-v2 básico: Dr. GRPO offline sobre rollouts TACO JSONL do Dory2.0.

Constrói lotes de treino agrupados por `task_id` (múltiplas seeds de
`scripts.dory2_rollout`), calcula recompensa de acerto com penalidade limitada
de comprimento/custo (`len_alpha=0.1` vs controle `len_alpha=0.0`) e recompensa
fixa `0.0` para falhas, vantagens centradas por grupo sem normalização por
desvio-padrão (Dr. GRPO) e objetivo PPO/GRPO mascarado em PyTorch (CPU/GPU)
sem inventar `old_logprobs`.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from lib.dory2_completion import (
    CompletionFormatError,
    canonical_completion_parts,
    completion_parts_rejection,
    format_dory2_completion,
    validate_dory2_completion,
)

DEFAULT_LEN_ALPHA = 0.1
DEFAULT_L_REF = 1024.0
DEFAULT_CLIP_EPS = 0.2
MIN_PASS_REWARD = 1e-3


@dataclass(frozen=True)
class GrpoRewardConfig:
    len_alpha: float = DEFAULT_LEN_ALPHA
    l_ref: float = DEFAULT_L_REF
    free_tokens: int = 0
    loop_cost_scale: float = 0.0
    truncated_penalty: float = 0.0


def compute_grpo_reward(row: Mapping[str, Any], cfg: GrpoRewardConfig = GrpoRewardConfig()) -> float:
    """Recompensa offline com penalidade apenas em acertos e piso estritamente positivo.

    Falhas valem sempre ``0.0``. Acertos partem de ``1.0`` e recebem a
    penalidade linear de comprimento/custo, limitada inferiormente por
    ``MIN_PASS_REWARD`` para garantir ``reward_pass > reward_fail`` mesmo em
    completions extremamente longas, truncadas ou com ``len_alpha`` alto.
    """
    if cfg.l_ref <= 0:
        raise ValueError(f"l_ref deve ser > 0, recebido {cfg.l_ref}")
    if cfg.len_alpha < 0:
        raise ValueError(f"len_alpha deve ser >= 0, recebido {cfg.len_alpha}")

    passed = bool(row.get("passed")) and not bool(row.get("empty"))
    if not passed:
        return 0.0
    if cfg.len_alpha == 0.0:
        return 1.0

    comp_tokens = max(0, int(row.get("completion_tokens") or 0))
    excess = max(0, comp_tokens - int(cfg.free_tokens)) / float(cfg.l_ref)
    loops = max(1, int(row.get("loops") or 1))
    cost_factor = 1.0 + float(cfg.loop_cost_scale) * (loops - 1)
    penalty = float(cfg.len_alpha) * excess * cost_factor
    if row.get("truncated"):
        penalty += float(cfg.truncated_penalty)
    return max(MIN_PASS_REWARD, 1.0 - max(0.0, penalty))


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    normalize_std: bool = False,
    eps: float = 1e-6,
) -> list[float]:
    """Vantagens por grupo: Dr. GRPO (`r_i - mean(r)`, sem dividir por std por padrão)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    centered = [float(r) - mean_r for r in rewards]
    if not normalize_std:
        return centered
    var = sum(x * x for x in centered) / len(centered)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in centered]
    return [x / (std + eps) for x in centered]


def load_rollout_jsonl(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Carrega registros de rollouts de um ou mais arquivos JSONL de `scripts.dory2_rollout`."""
    if not paths:
        raise ValueError("Informe ao menos um arquivo JSONL de rollouts.")
    rows: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo de rollouts não encontrado: {p}")
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{lineno}: esperado objeto JSON.")
            rows.append(obj)
    return rows


def build_grpo_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    reward_cfg: GrpoRewardConfig = GrpoRewardConfig(),
    min_group_size: int = 2,
    normalize_std: bool = False,
    arm: str | None = None,
    drop_zero_variance: bool = False,
    require_binary_disagreement: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Agrupa rollouts por `task_id`, calcula recompensas/vantagens e diagnostica unanimidade por grupo.

    ``require_binary_disagreement`` é opt-in: quando ativo, mantém apenas grupos
    com pelo menos um acerto e uma falha. O padrão preserva grupos 100% corretos,
    que ainda podem ensinar concisão quando há variação de recompensa por comprimento.
    """
    if min_group_size < 2:
        raise ValueError("min_group_size deve ser >= 2 para estimar vantagens por grupo.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_keys: set[tuple[str, int]] = set()
    for row in rows:
        if arm is not None and row.get("arm") != arm:
            continue
        task_id = str(row.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("Registro de rollout sem task_id válido.")
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"task_id={task_id}: campo 'seed' deve ser inteiro.")
        if (task_id, seed) in seen_keys:
            raise ValueError(f"Rollout duplicado para (task_id={task_id!r}, seed={seed}).")
        seen_keys.add((task_id, seed))

        prompt = str(row.get("prompt") or "")
        reasoning_raw = row.get("reasoning")
        content_raw = row.get("content")
        if reasoning_raw is not None and not isinstance(reasoning_raw, str):
            raise ValueError(f"task_id={task_id} seed={seed}: reasoning deve ser string ou null.")
        if not isinstance(content_raw, str):
            raise ValueError(f"task_id={task_id} seed={seed}: content deve ser string.")
        canonical_reasoning, canonical_content = canonical_completion_parts(reasoning_raw, content_raw)

        is_empty = bool(row.get("empty"))
        passed = bool(row.get("passed")) and not is_empty
        raw_comp_tokens = row.get("completion_tokens")
        completion_tokens = max(0, int(raw_comp_tokens or 0))

        supplied_completion = row.get("completion")
        if supplied_completion not in (None, ""):
            if not isinstance(supplied_completion, str):
                raise ValueError(f"task_id={task_id} seed={seed}: completion deve ser string.")
            try:
                _parsed_reasoning, parsed_content = validate_dory2_completion(
                    supplied_completion,
                    reasoning=canonical_reasoning,
                    content=canonical_content,
                )
            except CompletionFormatError as exc:
                raise ValueError(
                    f"task_id={task_id} seed={seed}: completion inválida ({exc.reason}: {exc})."
                ) from exc
            completion = supplied_completion
        else:
            parts_error = completion_parts_rejection(canonical_reasoning, canonical_content)
            if parts_error is not None:
                raise ValueError(f"task_id={task_id} seed={seed}: completion inválida ({parts_error}).")
            if not passed and not canonical_reasoning.strip() and not canonical_content.strip():
                completion = ""
                parsed_content = ""
            else:
                completion = format_dory2_completion(canonical_reasoning, canonical_content)
                parsed_content = canonical_content

        if not passed and not canonical_reasoning.strip() and not parsed_content.strip():
            completion = ""

        if not prompt.strip():
            raise ValueError(f"task_id={task_id} seed={seed}: prompt vazio.")
        if passed and (not completion.strip() or not parsed_content.strip()):
            raise ValueError(f"task_id={task_id} seed={seed}: rollout aprovado com completion ou content vazio.")

        has_trainable_completion = (
            bool(completion.strip())
            and bool(canonical_reasoning.strip() or parsed_content.strip())
            and (raw_comp_tokens is None or completion_tokens > 0)
        )

        old_lp = row.get("old_logprobs")
        if old_lp is not None:
            if not isinstance(old_lp, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in old_lp):
                raise ValueError(f"task_id={task_id} seed={seed}: old_logprobs deve ser lista de floats ou null.")
            old_lp = [float(v) for v in old_lp]

        grouped[task_id].append(
            {
                "task_id": task_id,
                "benchmark": str(row.get("benchmark") or "taco"),
                "arm": str(row.get("arm") or "unknown"),
                "seed": seed,
                "prompt": prompt,
                "completion": completion,
                "has_trainable_completion": has_trainable_completion,
                "passed": passed,
                "truncated": bool(row.get("truncated")),
                "empty": is_empty,
                "completion_tokens": completion_tokens,
                "loops": max(1, int(row.get("loops") or 1)),
                "old_logprobs": old_lp,
                "reward": compute_grpo_reward(row, reward_cfg),
            }
        )

    examples: list[dict[str, Any]] = []
    skipped_small = 0
    zero_var_groups = 0
    kept_groups = 0
    eligible_groups = 0
    eligible_rollouts = 0
    all_wrong_groups = 0
    mixed_binary_groups = 0
    all_correct_groups = 0
    all_correct_reward_var_groups = 0
    binary_filter_would_drop_groups = 0
    binary_filter_would_drop_rollouts = 0
    binary_filtered_groups = 0
    binary_filtered_rollouts = 0
    binary_filtered_all_wrong_groups = 0
    binary_filtered_all_correct_groups = 0

    for task_id in sorted(grouped):
        grp = sorted(grouped[task_id], key=lambda r: r["seed"])
        if len(grp) < min_group_size:
            skipped_small += 1
            continue

        eligible_groups += 1
        eligible_rollouts += len(grp)
        n_passed = sum(1 for r in grp if r["passed"])
        if n_passed == 0:
            all_wrong_groups += 1
            group_is_mixed = False
        elif n_passed == len(grp):
            all_correct_groups += 1
            group_is_mixed = False
        else:
            mixed_binary_groups += 1
            group_is_mixed = True

        rewards = [r["reward"] for r in grp]
        advs = compute_group_advantages(rewards, normalize_std=normalize_std)
        is_zero_var = all(abs(a) < 1e-12 for a in advs)
        has_reward_variation = any(r != rewards[0] for r in rewards[1:])
        if n_passed == len(grp) and has_reward_variation:
            all_correct_reward_var_groups += 1
        if is_zero_var:
            zero_var_groups += 1

        if not group_is_mixed:
            binary_filter_would_drop_groups += 1
            binary_filter_would_drop_rollouts += len(grp)
            if require_binary_disagreement:
                binary_filtered_groups += 1
                binary_filtered_rollouts += len(grp)
                if n_passed == 0:
                    binary_filtered_all_wrong_groups += 1
                else:
                    binary_filtered_all_correct_groups += 1
                continue
        if is_zero_var and drop_zero_variance:
            continue
        kept_groups += 1
        for rec, adv in zip(grp, advs):
            examples.append({**rec, "group_size": len(grp), "advantage": adv})

    n = len(examples)
    n_with_old_lp = sum(1 for e in examples if e["old_logprobs"] is not None)
    n_zero_trainable = sum(1 for e in examples if not e["has_trainable_completion"])
    drop_group_frac = (binary_filter_would_drop_groups / eligible_groups) if eligible_groups else 0.0
    drop_rollout_frac = (binary_filter_would_drop_rollouts / eligible_rollouts) if eligible_rollouts else 0.0
    summary = {
        "n_groups": kept_groups,
        "n_rollouts": n,
        "skipped_small_groups": skipped_small,
        "zero_variance_groups": zero_var_groups,
        "pass_outcome_groups_total": eligible_groups,
        "pass_outcome_rollouts_total": eligible_rollouts,
        "pass_outcome_all_wrong_groups": all_wrong_groups,
        "pass_outcome_all_wrong_fraction": (all_wrong_groups / eligible_groups) if eligible_groups else 0.0,
        "pass_outcome_mixed_binary_groups": mixed_binary_groups,
        "pass_outcome_mixed_binary_fraction": (mixed_binary_groups / eligible_groups) if eligible_groups else 0.0,
        "pass_outcome_all_correct_groups": all_correct_groups,
        "pass_outcome_all_correct_fraction": (all_correct_groups / eligible_groups) if eligible_groups else 0.0,
        "pass_outcome_all_correct_with_reward_variation_groups": all_correct_reward_var_groups,
        "pass_outcome_all_correct_with_reward_variation_fraction": (
            all_correct_reward_var_groups / all_correct_groups if all_correct_groups else 0.0
        ),
        "require_binary_disagreement": require_binary_disagreement,
        "binary_disagreement_filter_would_drop_groups": binary_filter_would_drop_groups,
        "binary_disagreement_filter_would_drop_group_fraction": drop_group_frac,
        "binary_disagreement_filter_would_drop_rollouts": binary_filter_would_drop_rollouts,
        "binary_disagreement_filter_would_drop_rollout_fraction": drop_rollout_frac,
        "binary_disagreement_filter_would_drop_all_wrong_groups": all_wrong_groups,
        "binary_disagreement_filter_would_drop_all_correct_groups": all_correct_groups,
        "binary_disagreement_filter_would_keep_group_fraction": (
            mixed_binary_groups / eligible_groups if eligible_groups else 0.0
        ),
        "binary_disagreement_filter_would_keep_rollout_fraction": (
            (eligible_rollouts - binary_filter_would_drop_rollouts) / eligible_rollouts if eligible_rollouts else 0.0
        ),
        "binary_disagreement_filtered_groups": binary_filtered_groups,
        "binary_disagreement_filtered_rollouts": binary_filtered_rollouts,
        "binary_disagreement_filtered_all_wrong_groups": binary_filtered_all_wrong_groups,
        "binary_disagreement_filtered_all_correct_groups": binary_filtered_all_correct_groups,
        "pass_rate": (sum(1 for e in examples if e["passed"]) / n) if n else 0.0,
        "mean_reward": (sum(e["reward"] for e in examples) / n) if n else 0.0,
        "mean_completion_tokens": (sum(e["completion_tokens"] for e in examples) / n) if n else 0.0,
        "zero_trainable_completion_rollouts": n_zero_trainable,
        "recorded_old_logprobs_count": n_with_old_lp,
        "has_all_recorded_old_logprobs": n > 0 and n_with_old_lp == n,
        "len_alpha": reward_cfg.len_alpha,
        "l_ref": reward_cfg.l_ref,
        "free_tokens": reward_cfg.free_tokens,
        "loop_cost_scale": reward_cfg.loop_cost_scale,
        "normalize_std": normalize_std,
    }
    return examples, summary


def write_grpo_jsonl(examples: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        for ex in examples:
            fh.write(json.dumps(dict(ex), ensure_ascii=False) + "\n")
    return dst


def sequence_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Log-probs por token em `target_ids`, zerando tokens fora de `completion_mask`."""
    if logits.ndim != 3:
        raise ValueError(f"logits deve ter shape (B, T, V), recebido {tuple(logits.shape)}")
    if target_ids.shape != logits.shape[:2] or completion_mask.shape != logits.shape[:2]:
        raise ValueError("target_ids e completion_mask devem ter shape (B, T) igual a logits[:2].")
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return gathered * completion_mask.to(dtype=gathered.dtype)


@torch.no_grad()
def compute_old_logprobs(
    policy_model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Calcula `old_logprobs` reais sob a política congelada inicial (nunca inventa logprobs)."""
    was_training = policy_model.training
    policy_model.eval()
    try:
        out = policy_model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        return sequence_logprobs(logits, target_ids, completion_mask).detach()
    finally:
        if was_training:
            policy_model.train()


def dr_grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = DEFAULT_CLIP_EPS,
    kl_beta: float = 0.0,
    ref_logprobs: torch.Tensor | None = None,
    max_completion_len: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Objetivo Dr. GRPO mascarado com clipping PPO e normalização sem viés de comprimento."""
    if old_logprobs is None:
        raise ValueError("old_logprobs é obrigatório; use logprobs gravados ou compute_old_logprobs().")
    if new_logprobs.shape != old_logprobs.shape or new_logprobs.shape != completion_mask.shape:
        raise ValueError("new_logprobs, old_logprobs e completion_mask devem ter o mesmo shape (B, T).")
    if advantages.ndim != 1 or advantages.shape[0] != new_logprobs.shape[0]:
        raise ValueError("advantages deve ter shape (B,).")

    mask = completion_mask.to(dtype=new_logprobs.dtype)
    masked_tokens = mask.sum()
    if masked_tokens.item() <= 0:
        raise ValueError("completion_mask não possui tokens ativos.")

    log_ratio = (new_logprobs - old_logprobs.detach()) * mask
    ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
    adv = advantages.to(dtype=new_logprobs.dtype).unsqueeze(-1)

    surr1 = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr2 = clipped_ratio * adv
    pg_token_loss = -torch.minimum(surr1, surr2) * mask

    if max_completion_len is not None:
        if max_completion_len <= 0:
            raise ValueError("max_completion_len deve ser > 0.")
        denom = float(new_logprobs.shape[0] * max_completion_len)
    else:
        denom = masked_tokens.clamp_min(1.0)

    pg_loss = pg_token_loss.sum() / denom

    kl_loss = torch.zeros((), dtype=new_logprobs.dtype, device=new_logprobs.device)
    if kl_beta > 0.0:
        if ref_logprobs is None:
            raise ValueError("ref_logprobs é obrigatório quando kl_beta > 0.")
        ref_diff = (ref_logprobs.detach() - new_logprobs) * mask
        kl_tok = (torch.exp(ref_diff.clamp(min=-20.0, max=20.0)) - ref_diff - 1.0) * mask
        kl_loss = kl_tok.sum() / denom

    total_loss = pg_loss + float(kl_beta) * kl_loss

    with torch.no_grad():
        clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)) & (mask > 0)
        clip_frac = float(clipped.sum().item() / masked_tokens.item())
        mean_ratio = float((ratio * mask).sum().item() / masked_tokens.item())
        row_tokens = mask.sum(dim=-1)
        active_rollouts = float((row_tokens > 0).sum().item())
        zero_token_rollouts = float((row_tokens == 0).sum().item())

    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
        "masked_tokens": float(masked_tokens.item()),
        "active_rollouts": active_rollouts,
        "zero_token_rollouts": zero_token_rollouts,
    }


def dr_grpo_step(
    policy_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = DEFAULT_CLIP_EPS,
    kl_beta: float = 0.0,
    ref_logprobs: torch.Tensor | None = None,
    max_completion_len: int | None = None,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Executa um passo real de otimização Dr. GRPO mascarado com `backward()` e `step()`."""
    policy_model.train()
    optimizer.zero_grad(set_to_none=True)
    out = policy_model(input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    new_lp = sequence_logprobs(logits, target_ids, completion_mask)
    loss, metrics = dr_grpo_loss(
        new_lp,
        old_logprobs,
        advantages,
        completion_mask,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        ref_logprobs=ref_logprobs,
        max_completion_len=max_completion_len,
    )
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_grad_norm).item())
    optimizer.step()
    metrics["grad_norm"] = grad_norm
    return metrics
