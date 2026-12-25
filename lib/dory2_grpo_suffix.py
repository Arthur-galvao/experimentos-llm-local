"""Update offline mínimo de Dr. GRPO no sufixo LoRA do Dory2.

Este módulo é deliberadamente estrito: usa cache de sufixo validado, re-tokeniza os
rollouts para comparação bit-a-bit com `input_ids`/`labels`, rejeita proveniência ou
precisão incompatível (inclusive quantização) e nunca reivindica treino on-policy.
O caminho real carrega o Dory2 local somente quando a CLI opt-in é invocada; testes
podem injetar um suffix module/tokenizer doubles pequenos em CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from lib.dory2_grpo import DEFAULT_CLIP_EPS, GRPO_GROUP_SCHEMA, dr_grpo_loss
from lib.dory2_suffix import (
    ADAPTER_SCHEMA_VERSION,
    CACHE_SCHEMA_VERSION,
    DEFAULT_TARGETS,
    IGNORE_INDEX,
    SUFFIX_LAYER_RANGE,
    CacheMismatchError,
    Dory2SuffixConfig,
    SuffixValidationError,
    TorchSuffixOnlyModule,
    _local_checkpoint_fingerprint,
    apply_lora_to_suffix,
    collate_suffix_cache_entries,
    load_dory2_cpu_model,
    load_real_tokenizer,
    load_torch_cache_entry,
    load_torch_suffix_adapter,
    move_suffix_to_device,
    read_validated_cache_manifest,
    save_torch_suffix_adapter,
    suffix_logprobs_interface,
)
from lib.dory2_train import (
    DORY2_HF_REVISION,
    DORY2_MODEL_ID,
    NEMO_AUTOMODEL_REVISION,
    SFTTrainingRecord,
    THINK_CLOSE,
    THINK_OPEN,
    encode_sft_example,
)


class GrpoSuffixValidationError(ValueError):
    """Batch, cache, tokenizer, adapter ou política incompatível com o update GRPO."""


@dataclass(frozen=True)
class GrpoSuffixUpdateConfig:
    batch_path: str
    cache_dir: str
    adapter_output: str
    model_path: str | None = None
    model_id: str = DORY2_MODEL_ID
    revision: str = DORY2_HF_REVISION
    automodel_revision: str = NEMO_AUTOMODEL_REVISION
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    policy_version: str | None = None
    adapter_id: str = "base"
    adapter_revision: str = "none"
    initial_adapter: str | None = None
    quantization: str = "none"
    num_loops: int = 2
    max_seq_len: int = 1024
    system_prompt: str = ""
    normalize_missing_think: bool = False
    dtype: str = "bfloat16"
    backend_gdp: str = "fla"
    device: str = "cuda"
    micro_batch_size: int = 1
    updates: int = 1
    lr: float = 1e-4
    weight_decay: float = 0.0
    clip_eps: float = DEFAULT_CLIP_EPS
    max_grad_norm: float = 1.0
    ce_chunk_size: int = 256
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = DEFAULT_TARGETS
    checkpoint_group_size: int = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    src = Path(path)
    if not src.is_file():
        raise GrpoSuffixValidationError(f"batch GRPO não encontrado: {src}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise GrpoSuffixValidationError(f"{src}:{lineno}: JSON inválido: {exc}") from exc
        if not isinstance(obj, dict):
            raise GrpoSuffixValidationError(f"{src}:{lineno}: esperado objeto JSON")
        rows.append(obj)
    if not rows:
        raise GrpoSuffixValidationError(f"batch GRPO vazio: {src}")
    return rows


def _require_string(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise GrpoSuffixValidationError(f"proveniência obrigatória ausente/inválida: {field!r}")
    return value.strip()


def validate_grpo_batch_provenance(rows: Sequence[Mapping[str, Any]], cfg: GrpoSuffixUpdateConfig) -> dict[str, Any]:
    """Exige uma única política geradora comprovada por metadados explícitos."""
    if cfg.quantization != "none":
        raise GrpoSuffixValidationError(
            f"quantization={cfg.quantization!r} incompatível: o update offline exige quantization='none'."
        )
    for name in ("tokenizer_id", "tokenizer_revision", "policy_version"):
        if not getattr(cfg, name) or not str(getattr(cfg, name)).strip():
            raise GrpoSuffixValidationError(f"{name} é obrigatório no caminho real estrito")
    if cfg.initial_adapter is not None and not Path(cfg.initial_adapter).is_file():
        raise GrpoSuffixValidationError(f"adapter inicial não encontrado: {cfg.initial_adapter}")
    if cfg.initial_adapter is not None and cfg.adapter_id in ("base", "none"):
        raise GrpoSuffixValidationError("adapter inicial incompatível com adapter_id base/none da política geradora")

    required = (
        "group_key",
        "policy_key",
        "generation_config_sha256",
        "isolation_schema",
        "cache_key",
        "base_model_id",
        "base_model_revision",
        "policy_version",
        "adapter_id",
        "adapter_revision",
        "quantization",
        "tokenizer_id",
        "tokenizer_revision",
        "advantage",
    )
    policy_keys: set[str] = set()
    group_keys: set[str] = set()
    cache_keys: set[str] = set()
    adapter_sha = _sha256_file(Path(cfg.initial_adapter)) if cfg.initial_adapter else None
    for row in rows:
        for field in required:
            _require_string(row, field) if field != "advantage" else None
        adv = row.get("advantage")
        if isinstance(adv, bool) or not isinstance(adv, (int, float)) or not math.isfinite(float(adv)):
            raise GrpoSuffixValidationError("advantage deve ser número finito em todos os rollouts")
        policy_keys.add(str(row["policy_key"]))
        group_keys.add(str(row["group_key"]))
        cache_key = str(row["cache_key"])
        if cache_key in cache_keys:
            raise GrpoSuffixValidationError(f"cache_key duplicada no batch: {cache_key}")
        cache_keys.add(cache_key)
        comparisons = {
            "base_model_id": cfg.model_id,
            "base_model_revision": cfg.revision,
            "policy_version": str(cfg.policy_version),
            "adapter_id": cfg.adapter_id,
            "adapter_revision": cfg.adapter_revision,
            "quantization": "none",
            "tokenizer_id": str(cfg.tokenizer_id),
            "tokenizer_revision": str(cfg.tokenizer_revision),
        }
        for field, expected in comparisons.items():
            if str(row.get(field) or "") != expected:
                raise GrpoSuffixValidationError(
                    f"proveniência incompatível em {field!r}: batch={row.get(field)!r}, esperado={expected!r}"
                )
        if row.get("isolation_schema") != GRPO_GROUP_SCHEMA:
            raise GrpoSuffixValidationError(
                f"isolation_schema incompatível: {row.get('isolation_schema')!r} != {GRPO_GROUP_SCHEMA!r}"
            )
        loops = row.get("loops")
        if loops != cfg.num_loops:
            raise GrpoSuffixValidationError(f"loops da política geradora incompatível: {loops!r} != {cfg.num_loops}")
        if not isinstance(row.get("thinking"), bool):
            raise GrpoSuffixValidationError("thinking deve ser booleano explícito para isolar tokens template-forced")
        if cfg.initial_adapter:
            if row.get("adapter_sha256") != adapter_sha:
                raise GrpoSuffixValidationError("adapter_sha256 do batch não corresponde ao adapter inicial")
        elif cfg.adapter_id not in ("base", "none"):
            raise GrpoSuffixValidationError("política adaptada exige --initial-adapter correspondente")

    if len(policy_keys) != 1:
        raise GrpoSuffixValidationError(
            f"batch contém {len(policy_keys)} políticas/configurações; execute um update por política isolada"
        )
    old_present = {"old_logprobs" in row and row.get("old_logprobs") is not None for row in rows}
    if len(old_present) != 1:
        raise GrpoSuffixValidationError("não misture rollouts com e sem old_logprobs no mesmo update")
    return {
        "policy_key": next(iter(policy_keys)),
        "group_keys": sorted(group_keys),
        "recorded_old_logprobs": next(iter(old_present)),
        "initial_adapter_sha256": adapter_sha,
    }


def _identity_field(identity: Mapping[str, Any], field: str) -> Any:
    return identity.get(field)


def _load_npz_cache_entry(cache_root: str | Path, item: Mapping[str, Any]) -> dict[str, Any]:
    """Carrega uma entrada NPZ sob demanda e valida shape/digest do manifesto."""
    path = Path(cache_root) / str(item["file"])
    if not path.exists():
        raise CacheMismatchError(f"arquivo de cache ausente: {path}")
    with np.load(path) as data:
        entry: dict[str, Any] = {k: data[k].copy() for k in data.files}
    for key in ("state", "cond", "labels", "attention_mask", "input_ids"):
        if key not in entry:
            raise CacheMismatchError(f"tensor obrigatório ausente no cache {path}: {key}")
        array = np.asarray(entry[key])
        shape_key = f"{key}_shape"
        digest_key = f"{key}_sha256"
        if shape_key not in item or digest_key not in item:
            raise CacheMismatchError(f"manifesto de cache incompleto para {path}: {key}")
        digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        if list(array.shape) != list(item[shape_key]) or digest != item[digest_key]:
            raise CacheMismatchError(f"arquivo de cache corrompido ou trocado: {path} ({key})")
    return entry


@dataclass(frozen=True)
class GrpoCacheEntryRef:
    """Referência manifesto→arquivo que adia a leitura dos tensores grandes."""

    cache_root: Path
    item: Mapping[str, Any]
    fmt: str

    @property
    def task_id(self) -> str:
        return str(self.item.get("task_id") or "")

    def load(self) -> dict[str, Any]:
        if self.fmt == "torch-pt":
            payload = load_torch_cache_entry(self.cache_root, self.item)
        elif self.fmt == "npz":
            payload = _load_npz_cache_entry(self.cache_root, self.item)
        else:
            raise CacheMismatchError(f"formato de cache não suportado para GRPO: {self.fmt!r}")
        payload["task_id"] = self.task_id
        return payload


def load_validated_grpo_cache(cfg: GrpoSuffixUpdateConfig) -> tuple[dict[str, Any], list[GrpoCacheEntryRef]]:
    """Valida manifesto/proveniência e indexa entradas sem carregar os tensores em RAM."""
    root = Path(cfg.cache_dir)
    path = root / "manifest.json"
    if not path.is_file():
        raise GrpoSuffixValidationError(f"manifesto de cache ausente: {path}")
    try:
        raw_manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GrpoSuffixValidationError(f"manifesto de cache inválido: {exc}") from exc
    identity = raw_manifest.get("identity")
    if not isinstance(identity, dict):
        raise GrpoSuffixValidationError("manifesto de cache sem identity objeto")

    expected = {
        "schema": CACHE_SCHEMA_VERSION,
        "model_id": cfg.model_id,
        "revision": cfg.revision,
        "automodel_revision": cfg.automodel_revision,
        "num_loops": cfg.num_loops,
        "max_seq_len": cfg.max_seq_len,
        "system_prompt": cfg.system_prompt,
        "normalize_missing_think": cfg.normalize_missing_think,
        "dtype": cfg.dtype,
        "backend_gdp": cfg.backend_gdp,
    }
    for field, want in expected.items():
        got = _identity_field(identity, field)
        if got != want:
            raise GrpoSuffixValidationError(f"cache incompatível em identity[{field!r}]: {got!r} != {want!r}")
    if identity.get("quantization", "none") != "none":
        raise GrpoSuffixValidationError("cache marcado com quantização incompatível")
    if cfg.model_path:
        expected_fingerprint = _local_checkpoint_fingerprint(cfg.model_path)
        cache_fingerprint = identity.get("checkpoint_fingerprint")
        if expected_fingerprint is None:
            raise GrpoSuffixValidationError(f"model_path não permite fingerprint real de checkpoint: {cfg.model_path}")
        if not cache_fingerprint:
            raise GrpoSuffixValidationError("cache sem checkpoint_fingerprint obrigatório no fluxo real")
        if cache_fingerprint != expected_fingerprint:
            raise GrpoSuffixValidationError("checkpoint_fingerprint do cache diverge do checkpoint local real")

    try:
        manifest = read_validated_cache_manifest(root, identity)
    except CacheMismatchError as exc:
        raise GrpoSuffixValidationError(str(exc)) from exc

    fmt = manifest.get("format")
    if fmt not in ("torch-pt", "npz"):
        raise GrpoSuffixValidationError(f"formato de cache não suportado para GRPO: {fmt!r}")
    items = manifest.get("entries")
    if not isinstance(items, list) or not items:
        raise GrpoSuffixValidationError("cache de sufixo não contém entradas")
    refs = [GrpoCacheEntryRef(root, item, str(fmt)) for item in items if isinstance(item, Mapping)]
    if len(refs) != len(items) or any(not ref.task_id for ref in refs):
        raise GrpoSuffixValidationError("entrada de cache sem task_id/cache_key ou manifesto inválido")
    return manifest, refs


def _tensor_list(value: Any) -> list[int]:
    if hasattr(value, "detach"):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    return [int(x) for x in np.asarray(value).reshape(-1).tolist()]


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(int(x) for x in value.shape)


def _dtype_name(value: Any) -> str:
    return str(value.dtype).replace("torch.", "")


def validate_cache_entry_tokens(
    entry: Mapping[str, Any],
    encoded: Any,
    *,
    cache_key: str,
    dtype: str,
) -> None:
    """Comprova que os tokens supervisionados do cache são exatamente os tokens do rollout."""
    ids = _tensor_list(entry["input_ids"])
    labels = _tensor_list(entry["labels"])
    mask = _tensor_list(entry["attention_mask"])
    if ids != list(encoded.input_ids) or labels != list(encoded.labels) or mask != list(encoded.attention_mask):
        raise GrpoSuffixValidationError(
            f"tokens incompatíveis entre rollout/cache para {cache_key}: input_ids, labels ou attention_mask divergem"
        )
    state_shape = _shape(entry["state"])
    if len(state_shape) != 2 or state_shape[0] != len(ids):
        raise GrpoSuffixValidationError(f"state de cache incompatível para {cache_key}: shape={state_shape}")
    if _shape(entry["labels"]) != (len(ids),) or _shape(entry["attention_mask"]) != (len(ids),):
        raise GrpoSuffixValidationError(f"labels/attention_mask com shape incompatível para {cache_key}")
    state_dtype = _dtype_name(entry["state"])
    if state_dtype != dtype:
        raise GrpoSuffixValidationError(f"dtype do cache incompatível para {cache_key}: {state_dtype} != {dtype}")


def template_forced_think_label_positions(encoded: Any, tokenizer: Any, *, thinking: Any) -> tuple[int, ...]:
    """Posições de labels injetadas pelo chat template, que não foram amostradas pela política.

    O template oficial pré-injeta ``<think>`` no modo thinking e o bloco vazio
    ``<think></think>`` no modo não-thinking. Esses alvos ficam no texto canônico do
    rollout/cache, mas não têm logprob da política geradora e por isso não podem entrar
    no ratio GRPO. O fechamento ``</think>`` de uma trajetória thinking permanece
    supervisionado porque é amostrado pelo modelo.
    """
    prompt_len = int(encoded.prompt_tokens)
    completion_ids = list(encoded.input_ids[prompt_len:])
    open_ids = list(tokenizer.encode(THINK_OPEN, add_special_tokens=False))
    close_ids = list(tokenizer.encode(THINK_CLOSE, add_special_tokens=False))
    if not open_ids or completion_ids[: len(open_ids)] != open_ids:
        raise GrpoSuffixValidationError(
            f"não foi possível comprovar o prefixo template-forced {THINK_OPEN} na tokenização do rollout"
        )
    forced_len = len(open_ids)
    if thinking is False:
        if not close_ids or completion_ids[forced_len : forced_len + len(close_ids)] != close_ids:
            raise GrpoSuffixValidationError(
                "thinking=false incompatível com completion serializada: bloco vazio template-forced não é contíguo"
            )
        forced_len += len(close_ids)
    return tuple(range(prompt_len, min(prompt_len + forced_len, len(encoded.input_ids))))


def _mask_label_positions(labels: Any, positions: Sequence[int]) -> torch.Tensor:
    masked = torch.as_tensor(labels).clone()
    for pos in positions:
        if 0 <= int(pos) < int(masked.shape[0]):
            masked[int(pos)] = IGNORE_INDEX
    return masked


def encode_rows_for_cache(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    cfg: GrpoSuffixUpdateConfig,
) -> tuple[list[tuple[Mapping[str, Any], Any]], int, int]:
    """Tokeniza rollouts treináveis e separa custo zero de outras exclusões de loss."""
    encoded_rows: list[tuple[Mapping[str, Any], Any]] = []
    zero_token = 0
    untrainable_completion = 0
    for row in rows:
        if row.get("truncated"):
            raise GrpoSuffixValidationError(
                "rollout truncado rejeitado: terminador/EOS adicionado na codificação não prova tokens da política geradora"
            )
        if not row.get("has_trainable_completion") or int(row.get("completion_tokens") or 0) == 0:
            untrainable_completion += 1
            if int(row.get("completion_tokens") or 0) == 0:
                zero_token += 1
            continue
        try:
            encoded = encode_sft_example(
                SFTTrainingRecord(
                    task_id=str(row["cache_key"]),
                    prompt=str(row["prompt"]),
                    completion=str(row["completion"]),
                ),
                tokenizer,
                max_seq_len=cfg.max_seq_len,
                system_prompt=cfg.system_prompt,
                normalize_missing_think=cfg.normalize_missing_think,
            )
        except ValueError as exc:
            raise GrpoSuffixValidationError(
                f"completion/tokenização rejeitada para {row['cache_key']}: {exc}"
            ) from exc
        if encoded.truncated:
            final_terminator_index = getattr(encoded, "final_terminator_index", None)
            terminator_retained = (
                final_terminator_index is not None and len(encoded.input_ids) > int(final_terminator_index)
            )
            if not terminator_retained:
                raise GrpoSuffixValidationError(
                    f"sequência supervisionada truncada antes do terminador em max_seq_len para {row['cache_key']}; "
                    "aumente max_seq_len"
                )
        if encoded.supervised_tokens <= 0:
            untrainable_completion += 1
            continue
        encoded_rows.append((row, encoded))
    if not encoded_rows:
        raise GrpoSuffixValidationError("nenhum rollout com tokens supervisionados treináveis no batch")
    return encoded_rows, zero_token, untrainable_completion


def make_suffix_cfg(cfg: GrpoSuffixUpdateConfig) -> Dory2SuffixConfig:
    return Dory2SuffixConfig(
        data_path=cfg.batch_path,
        output_dir=str(Path(cfg.adapter_output).parent),
        cache_dir=cfg.cache_dir,
        model_path=cfg.model_path,
        model_id=cfg.model_id,
        revision=cfg.revision,
        automodel_revision=cfg.automodel_revision,
        system_prompt=cfg.system_prompt,
        normalize_missing_think=cfg.normalize_missing_think,
        num_loops=cfg.num_loops,
        max_seq_len=cfg.max_seq_len,
        micro_batch_size=cfg.micro_batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        checkpoint_group_size=cfg.checkpoint_group_size,
        ce_chunk_size=cfg.ce_chunk_size,
        dtype=cfg.dtype,
        backend_gdp=cfg.backend_gdp,
        device=cfg.device,
        dry_run=False,
    )


def build_real_suffix_module(cfg: GrpoSuffixUpdateConfig) -> tuple[Any, Dory2SuffixConfig]:
    """Carrega o sufixo Dory2 real local; nunca baixa pesos implicitamente."""
    suffix_cfg = make_suffix_cfg(cfg)
    suffix_cfg.validate()
    model = load_dory2_cpu_model(suffix_cfg, suffix_only=True)
    move_suffix_to_device(model, cfg.device)
    apply_lora_to_suffix(
        model,
        target_modules=cfg.target_modules,
        r=cfg.lora_r,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
    )
    suffix = TorchSuffixOnlyModule(model, checkpoint_group_size=cfg.checkpoint_group_size)
    if cfg.initial_adapter:
        load_torch_suffix_adapter(
            suffix,
            cfg.initial_adapter,
            expected_metadata={
                "schema": ADAPTER_SCHEMA_VERSION,
                "layer_range": list(SUFFIX_LAYER_RANGE),
                "num_loops": cfg.num_loops,
                "model_id": cfg.model_id,
                "revision": cfg.revision,
                "r": cfg.lora_r,
                "alpha": cfg.lora_alpha,
                "dropout": cfg.lora_dropout,
                "target_modules": list(cfg.target_modules),
                "lora_dtype": "float32",
            },
        )
    return suffix, suffix_cfg


def _move_batch_tensors(batch: Mapping[str, Any], device: str) -> dict[str, Any]:
    return {
        "state": batch["state"].to(device),
        "labels": batch["labels"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "input_ids": batch["input_ids"].to(device),
    }


def _prepare_microbatch(
    suffix_module: Any,
    micro: Sequence[tuple[Mapping[str, Any], GrpoCacheEntryRef]],
    *,
    device: str,
    chunk_size: int,
    recorded_old: bool,
    old_logprobs_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    entries = []
    try:
        for row, ref in micro:
            entry = ref.load()
            positions = row.get("_grpo_template_forced_label_positions", ())
            if positions:
                entry = dict(entry)
                entry["labels"] = _mask_label_positions(entry["labels"], positions)
            entries.append(entry)
        collated = collate_suffix_cache_entries(entries, torch_module=torch)
    except (CacheMismatchError, SuffixValidationError) as exc:
        raise GrpoSuffixValidationError(str(exc)) from exc
    cond_cpu = torch.as_tensor(entries[0]["cond"]).clone()
    del entries
    batch = _move_batch_tensors(collated, device)
    cond = cond_cpu.to(device)
    labels = batch["labels"]
    completion_mask = (labels[:, 1:] != IGNORE_INDEX).to(dtype=torch.float32)
    if old_logprobs_override is not None:
        old_lp = old_logprobs_override.to(device=device, dtype=torch.float32)
    elif recorded_old:
        old_lp = torch.zeros_like(completion_mask, dtype=torch.float32)
        for row_idx, (row, _entry) in enumerate(micro):
            active = torch.nonzero(completion_mask[row_idx] > 0, as_tuple=False).flatten()
            vals = row.get("old_logprobs")
            if not isinstance(vals, list) or len(vals) != int(active.numel()):
                raise GrpoSuffixValidationError(
                    f"old_logprobs incompatível com tokens supervisionados em {row.get('cache_key')}: "
                    f"{len(vals) if isinstance(vals, list) else 'ausente'} != {int(active.numel())}"
                )
            old_lp[row_idx, active] = torch.tensor(vals, dtype=torch.float32, device=old_lp.device)
    else:
        was_training = suffix_module.training
        suffix_module.eval()
        try:
            with torch.no_grad():
                old_lp = suffix_logprobs_interface(
                    batch["state"], batch["attention_mask"], cond, suffix_module, labels, chunk_size=chunk_size
                ).detach()
        finally:
            if was_training:
                suffix_module.train()
    if old_lp.shape != completion_mask.shape:
        raise GrpoSuffixValidationError(f"shape de old_logprobs incompatível: {tuple(old_lp.shape)} != {tuple(completion_mask.shape)}")
    advantages = torch.tensor([float(row["advantage"]) for row, _entry in micro], dtype=torch.float32, device=device)
    return {**batch, "cond": cond, "completion_mask": completion_mask, "old_logprobs": old_lp, "advantages": advantages}


def run_suffix_grpo_update(
    cfg: GrpoSuffixUpdateConfig,
    *,
    suffix_module: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Executa updates offline mascarados e salve somente o adapter LoRA do sufixo."""
    if cfg.micro_batch_size < 1 or cfg.updates < 1 or cfg.max_seq_len < 2 or cfg.ce_chunk_size < 1:
        raise GrpoSuffixValidationError("micro_batch_size/updates/max_seq_len/ce_chunk_size inválidos")
    rows = _load_jsonl(cfg.batch_path)
    provenance = validate_grpo_batch_provenance(rows, cfg)
    if suffix_module is None and not cfg.model_path:
        raise GrpoSuffixValidationError("model_path local é obrigatório no fluxo real para validar checkpoint_fingerprint")
    _manifest, cache_refs = load_validated_grpo_cache(cfg)

    entries_by_key: dict[str, GrpoCacheEntryRef] = {}
    for ref in cache_refs:
        key = ref.task_id
        if key in entries_by_key:
            raise GrpoSuffixValidationError(f"entrada de cache duplicada para {key}")
        entries_by_key[key] = ref

    if tokenizer is None:
        tokenizer = load_real_tokenizer(make_suffix_cfg(cfg))
    encoded_rows, zero_token, untrainable_completion = encode_rows_for_cache(rows, tokenizer, cfg)

    paired: list[tuple[Mapping[str, Any], GrpoCacheEntryRef]] = []
    active_lens: dict[str, int] = {}
    for row, encoded in encoded_rows:
        key = str(row["cache_key"])
        ref = entries_by_key.get(key)
        if ref is None:
            raise GrpoSuffixValidationError(f"cache_key sem entrada de sufixo correspondente: {key}")
        try:
            entry = ref.load()
        except (CacheMismatchError, SuffixValidationError) as exc:
            raise GrpoSuffixValidationError(str(exc)) from exc
        validate_cache_entry_tokens(entry, encoded, cache_key=key, dtype=cfg.dtype)
        positions = template_forced_think_label_positions(encoded, tokenizer, thinking=row.get("thinking"))
        position_set = set(positions)
        active_lens[key] = sum(
            1
            for label_pos, token in enumerate(encoded.labels[1:], start=1)
            if token != IGNORE_INDEX and label_pos not in position_set
        )
        train_row = dict(row)
        train_row["_grpo_template_forced_label_positions"] = positions
        paired.append((train_row, ref))
        del entry

    if suffix_module is None:
        suffix_module, suffix_cfg = build_real_suffix_module(cfg)
    else:
        suffix_cfg = make_suffix_cfg(cfg)

    trainable = [p for p in suffix_module.parameters() if p.requires_grad]
    if not trainable:
        raise GrpoSuffixValidationError("suffix_module não possui parâmetros LoRA treináveis")
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)

    micros = [paired[i : i + cfg.micro_batch_size] for i in range(0, len(paired), cfg.micro_batch_size)]

    max_completion_len = max(active_lens[str(row["cache_key"])] for row, _ref in paired)
    if max_completion_len <= 0:
        raise GrpoSuffixValidationError("nenhum token ativo na completion_mask")

    # Pré-computa logprobs da política inicial uma microbatch por vez e retém só a
    # matriz pequena [B,T] em CPU. Os estados [B,T,H] são recarregados por microbatch
    # durante o treino em vez de duplicar o cache inteiro no dispositivo.
    recorded_old = bool(provenance["recorded_old_logprobs"])
    initial_old_logprobs: dict[tuple[str, ...], torch.Tensor] = {}
    if not recorded_old:
        for micro in micros:
            micro_key = tuple(str(row["cache_key"]) for row, _entry in micro)
            prep = _prepare_microbatch(
                suffix_module,
                micro,
                device=cfg.device,
                chunk_size=cfg.ce_chunk_size,
                recorded_old=False,
            )
            initial_old_logprobs[micro_key] = prep["old_logprobs"].detach().cpu()
            del prep

    updates: list[dict[str, Any]] = []
    total_rows = len(paired)
    suffix_module.train()
    for update_idx in range(cfg.updates):
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        micro_metrics: list[dict[str, float]] = []
        for micro in micros:
            micro_key = tuple(str(row["cache_key"]) for row, _entry in micro)
            prep = _prepare_microbatch(
                suffix_module,
                micro,
                device=cfg.device,
                chunk_size=cfg.ce_chunk_size,
                recorded_old=recorded_old,
                old_logprobs_override=initial_old_logprobs.get(micro_key),
            )
            batch_rows = int(prep["advantages"].shape[0])
            scale = batch_rows / total_rows
            new_lp = suffix_logprobs_interface(
                prep["state"],
                prep["attention_mask"],
                prep["cond"],
                suffix_module,
                prep["labels"],
                chunk_size=cfg.ce_chunk_size,
            )
            loss, metrics = dr_grpo_loss(
                new_lp,
                prep["old_logprobs"],
                prep["advantages"],
                prep["completion_mask"],
                clip_eps=cfg.clip_eps,
                max_completion_len=max_completion_len,
            )
            (loss * scale).backward()
            weighted_loss += float(metrics["loss"]) * scale
            micro_metrics.append(metrics)
            del prep, new_lp, loss
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm).item())
        optimizer.step()
        updates.append(
            {
                "update": update_idx,
                "loss": weighted_loss,
                "grad_norm": grad_norm,
                "microbatches": len(micros),
                "mean_ratio": sum(m["mean_ratio"] for m in micro_metrics) / len(micro_metrics),
                "clip_frac": sum(m["clip_frac"] for m in micro_metrics) / len(micro_metrics),
            }
        )

    adapter_path = save_torch_suffix_adapter(suffix_module, cfg.adapter_output, cfg=suffix_cfg)
    return {
        "mode": "suffix_grpo_offline_update",
        "adapter_output": str(adapter_path),
        "updates": updates,
        "trainable_rollouts": len(paired),
        "zero_token_rollouts_skipped": zero_token,
        "untrainable_completion_rollouts_skipped": untrainable_completion,
        "cache_entries_total": len(cache_refs),
        "cache_entries_used": len(paired),
        "cache_entries_unused": len(cache_refs) - len(paired),
        "provenance": provenance,
        "behavior_logprobs_source": (
            "recorded_by_sampler" if provenance["recorded_old_logprobs"] else "computed_from_verified_initial_policy"
        ),
        "on_policy_claimed": False,
        "on_policy_note": (
            "update offline; a consistência é limitada à proveniência/tokenização/precisão verificadas, "
            "sem reivindicar on-policy"
        ),
    }
