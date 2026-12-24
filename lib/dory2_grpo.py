"""F1c-v2 básico: Dr. GRPO offline sobre rollouts TACO JSONL do Dory2.0.

Constrói lotes de treino agrupados por identidade isolada de tarefa/prompt/política
(múltiplas seeds de `scripts.dory2_rollout`), calcula recompensa de acerto com penalidade limitada
de comprimento/custo (`len_alpha=0.1` vs controle `len_alpha=0.0`) e recompensa
fixa `0.0` para falhas, vantagens centradas por grupo sem normalização por
desvio-padrão (Dr. GRPO) e objetivo PPO/GRPO mascarado em PyTorch (CPU/GPU)
sem inventar `old_logprobs`.
"""

from __future__ import annotations

import hashlib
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
GRPO_GROUP_SCHEMA = "dory2.grpo-group.v1"

_TASK_IDENTITY_FIELDS = (
    "benchmark",
    "task_id",
    "tests_sha256",
    "task_sha256",
    "eval_protocol",
)
_GENERATION_CONFIG_FIELDS = (
    "loops",
    "kv_mode",
    "max_tokens",
    "temperature",
    "top_p",
    "thinking",
    "per_request_loops",
)
_POLICY_PROVENANCE_FIELDS = (
    "model",
    "base_model_id",
    "base_model_revision",
    "policy_version",
    "adapter_id",
    "adapter_revision",
    "adapter_sha256",
    "quantization",
    "tokenizer_id",
    "tokenizer_revision",
    "prompt_template_version",
)
_PROVENANCE_OBJECT_FIELDS = ("policy", "generation_config")


def _canonical_json_value(value: Any, *, field: str) -> Any:
    """Canonicaliza metadados JSON-like sem coercion silenciosa de tipos."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Metadado {field!r} deve ser finito, recebido {value!r}.")
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(v, field=f"{field}[]") for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"Metadado {field!r} contém chave não-string.")
        for key in sorted(value):
            out[key] = _canonical_json_value(value[key], field=f"{field}.{key}")
        return out
    raise ValueError(
        f"Metadado {field!r} deve ser JSON-like (string/número/bool/null/lista/objeto), "
        f"recebido {type(value).__name__}."
    )


def _presence_value(row: Mapping[str, Any], field: str) -> dict[str, Any]:
    """Presença explícita de metadado: campo ausente nunca equivale a presente/null/outro valor."""
    if field not in row:
        return {"present": False}
    return {"present": True, "value": _canonical_json_value(row[field], field=field)}


def stable_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_grpo_group_identity(row: Mapping[str, Any]) -> dict[str, Any]:
    """Identidade isolada de um grupo GRPO.

    A vantagem nunca pode misturar tarefas/prompts/políticas/configurações diferentes.
    Ausência de metadado é representada explicitamente e não colide com valor presente
    (inclusive `null`).
    """
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt vazio ou ausente ao construir identidade de grupo GRPO.")
    task = {field: _presence_value(row, field) for field in _TASK_IDENTITY_FIELDS}
    generation = {field: _presence_value(row, field) for field in _GENERATION_CONFIG_FIELDS}
    policy = {field: _presence_value(row, field) for field in _POLICY_PROVENANCE_FIELDS}
    objects = {field: _presence_value(row, field) for field in _PROVENANCE_OBJECT_FIELDS}
    if "old_logprobs" not in row:
        old_logprobs_mode = "absent"
    elif row.get("old_logprobs") is None:
        old_logprobs_mode = "present_null"
    else:
        old_logprobs_mode = "present_value"
    return {
        "schema": GRPO_GROUP_SCHEMA,
        "task": task,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "generation": generation,
        "policy": policy,
        "objects": objects,
        "old_logprobs_mode": old_logprobs_mode,
    }


def grpo_group_key(row: Mapping[str, Any]) -> str:
    return stable_json_sha256(build_grpo_group_identity(row))


def default_grpo_cache_key(row: Mapping[str, Any], *, group_key: str) -> str:
    benchmark = str(row.get("benchmark") or "taco")
    task_id = str(row.get("task_id") or "").strip()
    seed = row.get("seed")
    return f"{benchmark}/{task_id}/group-{group_key[:16]}/seed-{seed}"


def _validate_optional_int(row: Mapping[str, Any], field: str, *, minimum: int = 0) -> None:
    if field not in row or row[field] is None:
        return
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Campo {field!r} deve ser inteiro >= {minimum} quando presente, recebido {value!r}.")


def _validate_optional_float(row: Mapping[str, Any], field: str) -> None:
    if field not in row or row[field] is None:
        return
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Campo {field!r} deve ser número finito quando presente, recebido {value!r}.")


def validate_grpo_rollout_metadata(row: Mapping[str, Any], *, task_id: str, seed: int) -> None:
    """Valida tipos de proveniência sem preencher metadados ausentes com defaults invisíveis."""
    for field in ("loops", "max_tokens", "prompt_tokens", "completion_tokens"):
        _validate_optional_int(row, field, minimum=0)
    for field in ("temperature", "top_p"):
        _validate_optional_float(row, field)
    for field in ("thinking", "per_request_loops"):
        if field in row and row[field] is not None and not isinstance(row[field], bool):
            raise ValueError(f"task_id={task_id} seed={seed}: campo {field!r} deve ser bool quando presente.")
    for field in (
        "benchmark",
        "model",
        "base_model_id",
        "base_model_revision",
        "policy_version",
        "adapter_id",
        "adapter_revision",
        "adapter_sha256",
        "quantization",
        "tokenizer_id",
        "tokenizer_revision",
        "prompt_template_version",
        "kv_mode",
        "tests_sha256",
        "task_sha256",
        "eval_protocol",
    ):
        if field in row and row[field] is not None and not isinstance(row[field], str):
            raise ValueError(f"task_id={task_id} seed={seed}: campo {field!r} deve ser string quando presente.")
    for field in _PROVENANCE_OBJECT_FIELDS:
        if field in row and row[field] is not None and not isinstance(row[field], Mapping):
            raise ValueError(f"task_id={task_id} seed={seed}: campo {field!r} deve ser objeto quando presente.")


def validate_recorded_logprobs(old_lp: Any, *, task_id: str, seed: int) -> list[float] | None:
    """Valida logprobs gravados pelo amostrador sem aceitar NaN/inf ou probabilidade > 1."""
    if old_lp is None:
        return None
    if not isinstance(old_lp, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in old_lp):
        raise ValueError(f"task_id={task_id} seed={seed}: old_logprobs deve ser lista de floats ou null.")
    out = [float(v) for v in old_lp]
    if any(not math.isfinite(v) for v in out):
        raise ValueError(f"task_id={task_id} seed={seed}: old_logprobs contém NaN/inf.")
    if any(v > 1e-6 for v in out):
        raise ValueError(f"task_id={task_id} seed={seed}: old_logprobs contém logprob positivo incompatível.")
    return out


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
    """Agrupa rollouts por identidade isolada de tarefa/prompt/política/geração e diagnostica unanimidade.

    ``require_binary_disagreement`` é opt-in: quando ativo, mantém apenas grupos
    com pelo menos um acerto e uma falha. O padrão preserva grupos 100% corretos,
    que ainda podem ensinar concisão quando há variação de recompensa por comprimento.
    """
    if min_group_size < 2:
        raise ValueError("min_group_size deve ser >= 2 para estimar vantagens por grupo.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_identities: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple[str, int]] = set()
    seen_cache_keys: set[str] = set()
    for row in rows:
        if arm is not None and row.get("arm") != arm:
            continue
        task_id = str(row.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("Registro de rollout sem task_id válido.")
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"task_id={task_id}: campo 'seed' deve ser inteiro.")

        validate_grpo_rollout_metadata(row, task_id=task_id, seed=seed)
        prompt_raw = row.get("prompt")
        if not isinstance(prompt_raw, str) or not prompt_raw.strip():
            raise ValueError(f"task_id={task_id} seed={seed}: prompt vazio.")
        prompt = prompt_raw

        identity = build_grpo_group_identity(row)
        group_key = stable_json_sha256(identity)
        if (group_key, seed) in seen_keys:
            raise ValueError(
                f"Rollout duplicado para a mesma identidade isolada de grupo "
                f"(group_key={group_key[:12]}..., seed={seed})."
            )
        seen_keys.add((group_key, seed))
        group_identities[group_key] = identity

        reasoning_raw = row.get("reasoning")
        content_raw = row.get("content")
        if reasoning_raw is not None and not isinstance(reasoning_raw, str):
            raise ValueError(f"task_id={task_id} seed={seed}: reasoning deve ser string ou null.")
        if not isinstance(content_raw, str):
            raise ValueError(f"task_id={task_id} seed={seed}: content deve ser string.")
        canonical_reasoning, canonical_content = canonical_completion_parts(reasoning_raw, content_raw)

        is_empty = bool(row.get("empty"))
        passed = bool(row.get("passed")) and not is_empty
        if "completion_tokens" not in row or row.get("completion_tokens") is None:
            raise ValueError(f"task_id={task_id} seed={seed}: completion_tokens ausente.")
        raw_comp_tokens = row.get("completion_tokens")
        if isinstance(raw_comp_tokens, bool) or not isinstance(raw_comp_tokens, int) or raw_comp_tokens < 0:
            raise ValueError(
                f"task_id={task_id} seed={seed}: completion_tokens deve ser inteiro >= 0, recebido {raw_comp_tokens!r}."
            )
        completion_tokens = raw_comp_tokens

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

        if passed and (not completion.strip() or not parsed_content.strip()):
            raise ValueError(f"task_id={task_id} seed={seed}: rollout aprovado com completion ou content vazio.")
        if completion_tokens == 0 and completion.strip():
            raise ValueError(
                f"task_id={task_id} seed={seed}: completion_tokens=0 incompatível com completion não vazia."
            )
        if completion_tokens > 0 and not completion.strip():
            raise ValueError(
                f"task_id={task_id} seed={seed}: completion_tokens>0 incompatível com completion vazia."
            )

        has_trainable_completion = (
            bool(completion.strip())
            and bool(canonical_reasoning.strip() or parsed_content.strip())
            and completion_tokens > 0
        )

        old_lp = validate_recorded_logprobs(row.get("old_logprobs"), task_id=task_id, seed=seed)
        cache_key_raw = row.get("cache_key") or row.get("rollout_key")
        if cache_key_raw is not None and not isinstance(cache_key_raw, str):
            raise ValueError(f"task_id={task_id} seed={seed}: cache_key/rollout_key deve ser string quando presente.")
        cache_key = (
            cache_key_raw.strip()
            if isinstance(cache_key_raw, str) and cache_key_raw.strip()
            else default_grpo_cache_key(row, group_key=group_key)
        )
        if cache_key in seen_cache_keys:
            raise ValueError(f"cache_key duplicada entre rollouts: {cache_key!r}.")
        seen_cache_keys.add(cache_key)

        example: dict[str, Any] = {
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
            "group_key": group_key,
            "prompt_sha256": identity["prompt_sha256"],
            "cache_key": cache_key,
            "isolation_schema": GRPO_GROUP_SCHEMA,
        }
        for field in _TASK_IDENTITY_FIELDS + _GENERATION_CONFIG_FIELDS + _POLICY_PROVENANCE_FIELDS + _PROVENANCE_OBJECT_FIELDS:
            if field in row:
                example[field] = row[field]
        example["generation_config_sha256"] = stable_json_sha256(identity["generation"])
        example["policy_key"] = stable_json_sha256(
            {
                "policy": identity["policy"],
                "generation": identity["generation"],
                "objects": identity["objects"],
                "old_logprobs_mode": identity["old_logprobs_mode"],
            }
        )
        grouped[group_key].append(example)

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

    for group_key in sorted(grouped):
        grp = sorted(grouped[group_key], key=lambda r: r["seed"])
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
    n_zero_completion_tokens = sum(1 for e in examples if e["completion_tokens"] == 0)
    distinct_policy_keys = len({e["policy_key"] for e in examples})
    distinct_prompt_keys = len({(e["task_id"], e["prompt_sha256"]) for e in examples})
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
        "zero_completion_token_rollouts": n_zero_completion_tokens,
        "isolation_schema": GRPO_GROUP_SCHEMA,
        "distinct_policy_keys": distinct_policy_keys,
        "distinct_task_prompt_keys": distinct_prompt_keys,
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


def write_suffix_cache_input_jsonl(examples: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
    """Exporta `{task_id,prompt,completion}` com `task_id=cache_key` para gerar cache de sufixo por rollout.

    O pipeline de Fase A existente exige IDs únicos; `cache_key` é a identidade por
    `(tarefa/prompt/política/seed)` usada no casamento estrito do update GRPO.
    Rollouts sem completion treinável são omitidos porque não têm tokens supervisionados.
    """
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        for ex in examples:
            if not ex.get("has_trainable_completion"):
                continue
            row = {
                "task_id": str(ex["cache_key"]),
                "prompt": str(ex["prompt"]),
                "completion": str(ex["completion"]),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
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
