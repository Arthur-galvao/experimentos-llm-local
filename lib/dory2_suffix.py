"""Treino SFT LoRA apenas no sufixo do Dory2.0-4B (``layers[38:52]``).

A implementação separa estritamente:

* Fase A: prefixo congelado (``embed_tokens`` + ``layers[0:38]`` + módulos de loop)
  executado sob ``torch.no_grad()`` para produzir ``state`` e ``cond_out``;
* transição obrigatória: descarga da Fase A da GPU antes da Fase B;
* Fase B: sufixo real (``layers[38:52]`` + ``norm_f`` + ``lm_head``) com LoRA apenas
  nas projeções lineares das camadas de saída e cross-entropy em chunks.

O código de produção usa PyTorch/NeMo AutoModel quando instalados.  Os testes offline
deste repositório não dependem de pesos nem de GPU: incluem um double NumPy minúsculo
com backpropagation manual que preserva o mesmo contrato numérico de forward, loss e
gradientes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import resource
except ImportError:  # Windows nativo não possui o módulo POSIX `resource`.
    resource = None  # type: ignore[assignment]

import numpy as np

from lib.dory2_train import (
    DORY2_ARCH,
    DORY2_BF16_WEIGHT_GIB,
    DORY2_HF_REVISION,
    DORY2_MODEL_ID,
    IGNORE_INDEX,
    NEMO_AUTOMODEL_REVISION,
    EncodedSFTExample,
    SimpleHashTokenizer,
    check_vram_fits_initialization,
    collate_microbatch,
    build_epoch_order,
    cosine_lr_multiplier,
    encode_dataset,
    encoding_discard_message,
    extract_lora_adapter_state,
    load_training_jsonl,
    split_train_val,
    verify_base_frozen_and_lora_trainable,
)

SUFFIX_LAYER_RANGE = (38, 52)
PREFIX_LAYER_RANGE = (0, 38)
CACHE_SCHEMA_VERSION = "dory2.suffix-cache.v2"
ADAPTER_SCHEMA_VERSION = "dory2.suffix-lora-adapter.v2"
SUFFIX_LAYER_TYPES = (
    "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
    "linear_attention", "mlp",
)
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj", "up_proj", "down_proj")
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    # Perfil conservador padrão: a RTX 5060 Ti alvo tem menos RAM do que a 4060.
    "rtx5060ti-24gb": {"gpu": "RTX 5060 Ti", "vram_gb": 8.0, "ram_gb": 24.0},
    "rtx4060-32gb": {"gpu": "RTX 4060", "vram_gb": 8.0, "ram_gb": 32.0},
}


class SuffixValidationError(ValueError):
    """Configuração, cache ou adapter incompatível com o contrato estrito."""


class CacheMismatchError(SuffixValidationError):
    """Cache de Fase A não corresponde bit-a-bit à identidade requerida."""


@dataclass(frozen=True)
class Dory2SuffixConfig:
    """Configuração da frente suffix-only, deliberadamente separada do treino BF16 completo."""

    data_path: str = ""
    output_dir: str = "outputs/dory2_suffix"
    cache_dir: str = "outputs/dory2_suffix/prefix_cache"
    model_path: str | None = None
    model_id: str = DORY2_MODEL_ID
    revision: str = DORY2_HF_REVISION
    automodel_revision: str = NEMO_AUTOMODEL_REVISION
    split: str = "train"
    val_ratio: float = 0.1
    seed: int = 1111
    system_prompt: str = ""
    normalize_missing_think: bool = False
    num_loops: int = 2
    max_seq_len: int = 1024
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    epochs: int = 1
    max_steps: int | None = None
    lr: float = 1e-4
    min_lr: float = 0.0
    warmup_steps: int = 0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = DEFAULT_TARGETS
    checkpoint_group_size: int = 1
    ce_chunk_size: int = 256
    dtype: str = "bfloat16"
    backend_gdp: str = "fla"
    prefix_streaming: bool = False
    device: str = "cuda"
    hardware_profile: str = "rtx5060ti-24gb"
    vram_gb: float = 8.0
    ram_gb: float = 24.0
    strict_preflight: bool = True
    dry_run: bool = True
    allow_download: bool = False
    resume_adapter: str | None = None
    save_every_steps: int = 100

    def validate(self) -> None:
        if not self.data_path:
            raise SuffixValidationError("data_path é obrigatório")
        if self.split not in ("train", "val", "all"):
            raise SuffixValidationError("split deve ser train, val ou all")
        if not (1 <= self.num_loops <= DORY2_ARCH["loop_conditioning_max_loops"]):
            raise SuffixValidationError("num_loops fora do intervalo oficial 1..4")
        if self.max_seq_len < 16:
            raise SuffixValidationError("max_seq_len deve ser >= 16")
        if self.micro_batch_size < 1 or self.grad_accum_steps < 1 or self.epochs < 1:
            raise SuffixValidationError("micro_batch_size, grad_accum_steps e epochs devem ser >= 1")
        if self.max_steps is not None and self.max_steps < 1:
            raise SuffixValidationError("max_steps deve ser >= 1 quando definido")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise SuffixValidationError("lora_r e lora_alpha devem ser >= 1")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise SuffixValidationError("lora_dropout deve estar em [0, 1)")
        if self.ce_chunk_size < 1:
            raise SuffixValidationError("ce_chunk_size deve ser >= 1")
        if self.checkpoint_group_size < 0:
            raise SuffixValidationError("checkpoint_group_size deve ser >= 0")
        if self.dtype not in ("bfloat16", "float32"):
            raise SuffixValidationError("dtype deve ser bfloat16 ou float32")
        if self.backend_gdp not in ("fla", "torch"):
            raise SuffixValidationError("backend_gdp deve ser fla ou torch")
        if self.backend_gdp == "fla" and (self.dtype != "bfloat16" or not self.device.startswith("cuda")):
            raise SuffixValidationError("backend_gdp=fla exige CUDA e bfloat16; use torch apenas explicitamente para referência")
        if self.save_every_steps < 0:
            raise SuffixValidationError("save_every_steps deve ser >= 0")
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise SuffixValidationError("lr inválido ou min_lr fora de [0, lr]")
        if self.weight_decay < 0 or self.max_grad_norm <= 0:
            raise SuffixValidationError("weight_decay deve ser >= 0 e max_grad_norm > 0")
        if self.hardware_profile not in HARDWARE_PROFILES:
            raise SuffixValidationError(f"hardware_profile deve ser um de {sorted(HARDWARE_PROFILES)}")
        if self.vram_gb <= 0 or self.ram_gb <= 0:
            raise SuffixValidationError("vram_gb e ram_gb devem ser positivos")
        unknown = set(self.target_modules) - set(DEFAULT_TARGETS) - {"a_proj", "b_proj"}
        if unknown:
            raise SuffixValidationError(f"target_modules desconhecidos para Dory2: {sorted(unknown)}")


def _json_canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_hash_json(obj: Any) -> str:
    return hashlib.sha256(_json_canonical(obj).encode("utf-8")).hexdigest()


def _hash_ints(values: Sequence[int]) -> str:
    arr = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def examples_fingerprint(examples: Sequence[EncodedSFTExample]) -> str:
    """Hash rígido dos task_ids, prompts tokens, máscaras e labels codificados."""
    parts = []
    for ex in examples:
        parts.append(
            {
                "task_id": ex.task_id,
                "input_ids_sha256": _hash_ints(ex.input_ids),
                "attention_mask_sha256": _hash_ints(ex.attention_mask),
                "labels_sha256": _hash_ints(ex.labels),
                "length": len(ex.input_ids),
            }
        )
    return stable_hash_json(parts)


def _sha256_file(path: Path, *, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _local_checkpoint_fingerprint(model_path: str | None) -> str | None:
    """Fingerprint de conteúdo dos metadados e de todos os shards de pesos locais.

    Não usa caminho absoluto, mtime ou apenas tamanho: qualquer troca do conteúdo dos
    pesos invalida o cache, enquanto montar o mesmo checkpoint em outro caminho da LAN
    preserva compatibilidade.
    """
    if not model_path:
        return None
    root = Path(model_path).expanduser()
    if not root.exists():
        return None
    if root.is_file():
        return stable_hash_json({"file": root.name, "sha256": _sha256_file(root)})
    meta: dict[str, Any] = {"files": {}, "shards": []}
    for name in ("config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json"):
        fp = root / name
        if fp.is_file():
            meta["files"][name] = _sha256_file(fp)
    shards = sorted(root.glob("*.safetensors")) or sorted(root.glob("pytorch_model*.bin"))
    for shard in shards:
        meta["shards"].append({"name": shard.name, "size": shard.stat().st_size, "sha256": _sha256_file(shard)})
    return stable_hash_json(meta)


def build_cache_identity(cfg: Dory2SuffixConfig, examples: Sequence[EncodedSFTExample]) -> dict[str, Any]:
    """Identidade completa que deve coincidir para permitir reuso da Fase A."""
    return {
        "schema": CACHE_SCHEMA_VERSION,
        "model_id": cfg.model_id,
        "checkpoint_fingerprint": None if cfg.dry_run else _local_checkpoint_fingerprint(cfg.model_path),
        "revision": cfg.revision,
        "automodel_revision": cfg.automodel_revision,
        "num_loops": cfg.num_loops,
        "max_seq_len": cfg.max_seq_len,
        "system_prompt": cfg.system_prompt,
        "normalize_missing_think": cfg.normalize_missing_think,
        "split": cfg.split,
        "dtype": cfg.dtype,
        "backend_gdp": cfg.backend_gdp,
        "examples_sha256": examples_fingerprint(examples),
        "num_examples": len(examples),
        "layer_ranges": {"prefix": list(PREFIX_LAYER_RANGE), "suffix": list(SUFFIX_LAYER_RANGE)},
    }


def identity_digest(identity: Mapping[str, Any]) -> str:
    return stable_hash_json(identity)


# ---------------------------------------------------------------------------
# Medição real de memória por fase
# ---------------------------------------------------------------------------


def current_rss_bytes() -> int | None:
    """RSS atual em Linux/WSL2; fallback POSIX via `resource`, ou `None` sem telemetria (ex.: Windows nativo)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if resource is None:
        return None
    # ru_maxrss é KiB em Linux e bytes em alguns BSDs; este ambiente alvo é Linux/WSL2.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def detect_visible_ram_gib() -> float | None:
    """Lê MemTotal visível em `/proc/meminfo` (Linux/WSL2); retorna `None` fora de Linux."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024.0**2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def is_wsl2() -> bool:
    """Detecta ambiente WSL/WSL2 via `/proc/version` sem executar subprocessos."""
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


class MemoryProbe:
    """Mede pico RSS por polling leve e pico CUDA real quando disponíveis (sem inventar medidas)."""

    def __init__(self, phase: str, device: str = "cpu", interval_s: float = 0.02) -> None:
        self.phase = phase
        self.device = device
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ram_peak: int | None = None
        self._ram_start: int | None = None
        self._ram_measured = False
        self._torch: Any = None
        self._cuda = False

    def _poll(self) -> None:
        while not self._stop.is_set():
            sample = current_rss_bytes()
            if sample is not None:
                self._ram_measured = True
                self._ram_peak = sample if self._ram_peak is None else max(self._ram_peak, sample)
            time.sleep(self.interval_s)

    def __enter__(self) -> "MemoryProbe":
        start = current_rss_bytes()
        if start is not None:
            self._ram_measured = True
            self._ram_start = start
            self._ram_peak = start
        try:
            import torch  # type: ignore

            self._torch = torch
            self._cuda = self.device.startswith("cuda") and bool(torch.cuda.is_available())
            if self._cuda:
                torch.cuda.reset_peak_memory_stats(torch.device(self.device))
        except Exception:
            self._torch = None
            self._cuda = False
        if self._ram_measured:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        sample = current_rss_bytes()
        if sample is not None:
            self._ram_measured = True
            self._ram_peak = sample if self._ram_peak is None else max(self._ram_peak, sample)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)

    def result(self) -> dict[str, Any]:
        ram_delta = (
            max(0, self._ram_peak - self._ram_start)
            if self._ram_measured and self._ram_peak is not None and self._ram_start is not None
            else None
        )
        out: dict[str, Any] = {
            "phase": self.phase,
            "ram_start_bytes": self._ram_start if self._ram_measured else None,
            "ram_peak_bytes": self._ram_peak if self._ram_measured else None,
            "ram_delta_bytes": ram_delta,
            "ram_measured": self._ram_measured,
            "vram_peak_bytes": 0 if self._cuda else None,
            "cuda_measured": self._cuda,
        }
        if not self._ram_measured:
            out["ram_unavailable_reason"] = "telemetria RSS indisponível neste SO (sem /proc/self/status nem módulo POSIX resource)"
        if self._cuda and self._torch is not None:
            out["vram_peak_bytes"] = int(self._torch.cuda.max_memory_allocated(self._torch.device(self.device)))
        return out


# ---------------------------------------------------------------------------
# Cross-entropy causal em chunks: NumPy de referência + autograd Torch real
# ---------------------------------------------------------------------------


def _shift_views_np(hidden: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return hidden[:, :-1, :].reshape(-1, hidden.shape[-1]), labels[:, 1:].reshape(-1)


def numpy_full_cross_entropy(
    hidden: np.ndarray,
    lm_head_weight: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """CE causal completa (`[:-1]` vs `[1:]`) com média sobre labels válidos.

    Retorna `(loss, grad_hidden, logits_dense)`. O double de referência materializa
    logits apenas porque é minúsculo; o caminho chunked não depende desse tensor.
    """
    hidden = np.asarray(hidden, dtype=np.float64)
    weight = np.asarray(lm_head_weight, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    logits = hidden @ weight.T
    sh, sl = _shift_views_np(logits, labels)
    valid = sl != IGNORE_INDEX
    if not np.any(valid):
        raise SuffixValidationError("nenhum label supervisionado válido")
    z = sh[valid]
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    y = sl[valid]
    count = float(len(y))
    loss = float(-np.log(probs[np.arange(len(y)), y]).mean())

    dshift = np.zeros_like(sh)
    dz = probs
    dz[np.arange(len(y)), y] -= 1.0
    dz /= count
    dshift[valid] = dz
    dlogits = dshift.reshape(labels.shape[0], labels.shape[1] - 1, weight.shape[0])
    full_dlogits = np.zeros_like(logits)
    full_dlogits[:, :-1, :] = dlogits
    grad_hidden = full_dlogits @ weight
    return loss, grad_hidden, logits


def numpy_chunked_cross_entropy(
    hidden: np.ndarray,
    lm_head_weight: np.ndarray,
    labels: np.ndarray,
    *,
    chunk_size: int = 256,
) -> tuple[float, np.ndarray]:
    """CE causal sem materializar simultaneamente todos os logits supervisionados.

    O gradiente é acumulado por bloco e é matematicamente igual à CE completa com
    redução de média (`ignore_index=-100`). Para o vocabulário real, `lm_head` fica
    congelado e nenhum gradiente de peso é calculado.
    """
    if chunk_size < 1:
        raise SuffixValidationError("chunk_size deve ser >= 1")
    hidden = np.asarray(hidden, dtype=np.float64)
    weight = np.asarray(lm_head_weight, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    flat_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    flat_y = labels[:, 1:].reshape(-1)
    valid_idx = np.flatnonzero(flat_y != IGNORE_INDEX)
    if valid_idx.size == 0:
        raise SuffixValidationError("nenhum label supervisionado válido")
    count = float(valid_idx.size)
    grad_flat = np.zeros_like(flat_h)
    loss_sum = 0.0
    for start in range(0, int(valid_idx.size), chunk_size):
        idx = valid_idx[start : start + chunk_size]
        hc = flat_h[idx]
        y = flat_y[idx]
        logits = hc @ weight.T
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss_sum += float(-np.log(probs[np.arange(len(y)), y]).sum())
        dlog = probs
        dlog[np.arange(len(y)), y] -= 1.0
        dlog /= count
        grad_flat[idx] += dlog @ weight
    dshift = grad_flat.reshape(labels.shape[0], labels.shape[1] - 1, hidden.shape[-1])
    grad_hidden = np.zeros_like(hidden)
    grad_hidden[:, :-1, :] = dshift
    return loss_sum / count, grad_hidden


def fp32_lm_logits_chunk(hidden_chunk: Any, weight: Any, *, vocab_chunk: int = 4096) -> Any:
    """Logits FP32 de um chunk sem converter os 0,75 GiB do `lm_head` de uma vez."""
    import torch  # type: ignore

    if hidden_chunk.dtype in (torch.float32, torch.float64):
        return torch.matmul(hidden_chunk, weight.t()).float()
    if hidden_chunk.is_cuda and hidden_chunk.dtype in (torch.bfloat16, torch.float16):
        nemo_ops = getattr(torch.ops, "nemo_automodel", None)
        fp32_logits = getattr(nemo_ops, "fp32_logits", None) if nemo_ops is not None else None
        if fp32_logits is not None:
            return fp32_logits(hidden_chunk, weight, None)
    rows = hidden_chunk.shape[0]
    logits = torch.empty((rows, weight.shape[0]), dtype=torch.float32, device=hidden_chunk.device)
    h32 = hidden_chunk.float()
    for start in range(0, weight.shape[0], vocab_chunk):
        end = min(start + vocab_chunk, weight.shape[0])
        logits[:, start:end] = torch.matmul(h32, weight[start:end].float().t())
    return logits


def torch_chunked_cross_entropy(hidden: Any, lm_head_weight: Any, labels: Any, *, chunk_size: int = 256) -> Any:
    """CE causal chunked com autograd customizado; não retém `[B,T,V]` para backward."""
    import torch  # type: ignore

    class _ChunkedCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, hidden_in: Any, weight: Any, labels_in: Any, chunk: int) -> Any:
            import torch.nn.functional as F  # type: ignore

            if chunk < 1:
                raise ValueError("chunk_size deve ser >= 1")
            flat_h = hidden_in[..., :-1, :].reshape(-1, hidden_in.shape[-1])
            flat_y = labels_in[..., 1:].reshape(-1)
            valid_idx = torch.nonzero(flat_y != IGNORE_INDEX, as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                raise ValueError("nenhum label supervisionado válido")
            sup_h = flat_h.index_select(0, valid_idx).contiguous()
            sup_y = flat_y.index_select(0, valid_idx).contiguous()
            count = float(valid_idx.numel())
            loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_in.device)
            for start in range(0, int(valid_idx.numel()), chunk):
                hc = sup_h[start : start + chunk]
                y = sup_y[start : start + chunk]
                logits = fp32_lm_logits_chunk(hc, weight)
                loss_sum = loss_sum + F.cross_entropy(logits, y, reduction="sum")
                # Não deixar o logits FP32 do chunk anterior vivo enquanto o próximo
                # chunk é materializado; esse transitório não cabe no orçamento de 8 GB.
                del logits
            ctx.save_for_backward(weight, sup_h, sup_y, valid_idx)
            ctx.hidden_shape = tuple(hidden_in.shape)
            ctx.chunk = chunk
            ctx.count = count
            return loss_sum / count

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any, None, None]:
            weight, sup_h, sup_y, valid_idx = ctx.saved_tensors
            hidden_shape = ctx.hidden_shape
            flat_shape = (hidden_shape[0] * (hidden_shape[1] - 1), hidden_shape[-1])
            grad_sup = torch.zeros_like(sup_h)
            grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            for start in range(0, int(valid_idx.numel()), ctx.chunk):
                hc = sup_h[start : start + ctx.chunk]
                y = sup_y[start : start + ctx.chunk]
                logits = fp32_lm_logits_chunk(hc, weight)
                probs = torch.softmax(logits, dim=-1)
                del logits
                rows = torch.arange(y.numel(), device=y.device)
                probs[rows, y] -= 1.0
                probs /= ctx.count
                # `weight` é BF16 no caminho real. Acumular o produto em FP32 por fatias
                # do vocabulário preserva estabilidade sem converter os 0,75 GiB do lm_head.
                grad_rows_fp32 = torch.zeros(
                    (probs.shape[0], weight.shape[1]), dtype=torch.float32, device=weight.device
                )
                matmul_workspace = torch.empty_like(grad_rows_fp32)
                vocab_chunk = 4096
                for vstart in range(0, weight.shape[0], vocab_chunk):
                    vend = min(vstart + vocab_chunk, weight.shape[0])
                    torch.matmul(probs[:, vstart:vend], weight[vstart:vend].float(), out=matmul_workspace)
                    grad_rows_fp32 += matmul_workspace
                grad_sup[start : start + ctx.chunk] = (grad_rows_fp32 * grad_output.float()).to(grad_sup.dtype)
                if grad_weight is not None:
                    grad_weight += torch.matmul(probs.t().to(hc.dtype), hc).to(grad_weight.dtype)
                # Liberar explicitamente antes da recomputação do próximo chunk. Sem isto,
                # `probs` do chunk anterior permanecia referenciado durante o novo softmax,
                # adicionando um terceiro transitório FP32 [chunk, vocab] fora do preflight.
                del probs, grad_rows_fp32, matmul_workspace
            grad_flat = torch.zeros(flat_shape, dtype=grad_sup.dtype, device=grad_sup.device)
            grad_flat.index_copy_(0, valid_idx, grad_sup)
            grad_shift = grad_flat.reshape(hidden_shape[0], hidden_shape[1] - 1, hidden_shape[-1])
            grad_hidden = torch.zeros(hidden_shape, dtype=grad_sup.dtype, device=grad_sup.device)
            grad_hidden[:, :-1, :] = grad_shift
            if grad_weight is not None:
                grad_weight *= grad_output
            return grad_hidden, grad_weight, None, None

    return _ChunkedCE.apply(hidden, lm_head_weight, labels, int(chunk_size))


# ---------------------------------------------------------------------------
# Double NumPy minúsculo com backprop manual para prova offline exata
# ---------------------------------------------------------------------------


def _rmsnorm_np(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xhat = x / rms
    return xhat * gamma, (x, rms)


def _rmsnorm_backward_np(dout: np.ndarray, gamma: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x, rms = cache
    xhat = x / rms
    dgamma = np.sum(dout * xhat, axis=tuple(range(dout.ndim - 1)))
    dxhat = dout * gamma
    inner = np.sum(dxhat * x, axis=-1, keepdims=True)
    h = x.shape[-1]
    dx = dxhat / rms - x * inner / (h * (rms**3))
    return dx, dgamma


class TinyNumpyDory2:
    """Double minúsculo com topologia prefixo/loops/sufixo e LoRA no sufixo.

    Não é uma aproximação de camadas Dory reais; é um contrato numérico controlado que
    exercita exatamente a divisão estrutural verificada: o sufixo recebe somente
    `state` + `cond_out`, sem skip de `input_h` ou camadas `0..37`.
    """

    def __init__(self, vocab: int = 13, hidden: int = 5, cond_dim: int = 3, rank: int = 2, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.vocab, self.hidden, self.cond_dim, self.rank = vocab, hidden, cond_dim, rank

        def mat(*shape: int, scale: float = 0.12) -> np.ndarray:
            return rng.normal(0.0, scale, size=shape).astype(np.float64)

        self.base: dict[str, np.ndarray] = {
            "embed": mat(vocab, hidden),
            "w_in": mat(hidden, hidden),
            "b_in": mat(hidden, scale=0.02),
            "w_rec": mat(hidden, hidden),
            "b_rec": mat(hidden, scale=0.02),
            "w_alpha": mat(hidden, hidden),
            "b_alpha": mat(hidden, scale=0.02),
            "suffix1.weight": mat(hidden, hidden),
            "suffix1.bias": mat(hidden, scale=0.02),
            "cond.weight": mat(cond_dim, hidden),
            "suffix2.weight": mat(hidden, hidden),
            "suffix2.bias": mat(hidden, scale=0.02),
            "norm.gamma": np.ones(hidden, dtype=np.float64) + mat(hidden, scale=0.01),
            "lm_head.weight": mat(vocab, hidden),
        }
        self.cond_table = mat(5, cond_dim, scale=0.08)
        scale = 1.0 / math.sqrt(rank)
        self.lora: dict[str, np.ndarray] = {
            "suffix1.lora_A": mat(rank, hidden, scale=0.08),
            "suffix1.lora_B": mat(hidden, rank, scale=0.08),
            "suffix2.lora_A": mat(rank, hidden, scale=0.08),
            "suffix2.lora_B": mat(hidden, rank, scale=0.08),
        }
        self.lora_scale = scale
        self.trainable_flags = {**{k: False for k in self.base}, **{k: True for k in self.lora}}

    @staticmethod
    def _tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def _eff(self, base_name: str, prefix: str) -> np.ndarray:
        return self.base[base_name] + self.lora_scale * (self.lora[f"{prefix}.lora_B"] @ self.lora[f"{prefix}.lora_A"])

    def prefix_forward(self, input_ids: np.ndarray, attention_mask: np.ndarray, *, num_loops: int = 2) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(input_ids, dtype=np.int64)
        mask = np.asarray(attention_mask, dtype=np.float64)[..., None]
        x = self.base["embed"][ids]
        input_h = self._tanh(x @ self.base["w_in"] + self.base["b_in"])
        state = input_h.copy()
        for _ in range(num_loops):
            loop_input = state + input_h
            rec = self._tanh(loop_input @ self.base["w_rec"] + self.base["b_rec"])
            alpha = 1.0 / (1.0 + np.exp(-(loop_input @ self.base["w_alpha"] + self.base["b_alpha"])))
            state = (1.0 - alpha) * state + alpha * rec
        state = state * mask
        return state, self.cond_table[num_loops].copy()

    def suffix_forward(self, state: np.ndarray, cond: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        w1 = self._eff("suffix1.weight", "suffix1")
        w2 = self._eff("suffix2.weight", "suffix2")
        u = state @ w1 + cond @ self.base["cond.weight"] + self.base["suffix1.bias"]
        z = np.tanh(u)
        y = z @ w2 + self.base["suffix2.bias"]
        hidden, norm_cache = _rmsnorm_np(y, self.base["norm.gamma"])
        logits = hidden @ self.base["lm_head.weight"].T
        return logits, {
            "u": u, "z": z, "y": y, "hidden": hidden, "norm_x": norm_cache[0], "norm_rms": norm_cache[1],
            "w1": w1, "w2": w2,
        }

    def end_to_end(self, input_ids: np.ndarray, attention_mask: np.ndarray, *, num_loops: int = 2) -> np.ndarray:
        state, cond = self.prefix_forward(input_ids, attention_mask, num_loops=num_loops)
        logits, _ = self.suffix_forward(state, cond)
        return logits

    def suffix_loss_and_lora_grads(
        self,
        state: np.ndarray,
        cond: np.ndarray,
        labels: np.ndarray,
        *,
        chunk_size: int | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        _, cache = self.suffix_forward(state, cond)
        hidden_states = cache["hidden"]
        if chunk_size is None:
            loss, grad_hidden, _ = numpy_full_cross_entropy(hidden_states, self.base["lm_head.weight"], labels)
        else:
            loss, grad_hidden = numpy_chunked_cross_entropy(
                hidden_states, self.base["lm_head.weight"], labels, chunk_size=chunk_size
            )
        dy, _ = _rmsnorm_backward_np(
            grad_hidden,
            self.base["norm.gamma"],
            (cache["norm_x"], cache["norm_rms"]),
        )
        z = cache["z"]
        u = cache["u"]
        w2 = cache["w2"]
        dw2 = z.reshape(-1, z.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])
        dz = dy @ w2.T
        du = dz * (1.0 - np.tanh(u) ** 2)
        flat_state = state.reshape(-1, state.shape[-1])
        dw1 = flat_state.T @ du.reshape(-1, du.shape[-1])
        grads = {
            "suffix1.lora_A": self.lora_scale * self.lora["suffix1.lora_B"].T @ dw1,
            "suffix1.lora_B": self.lora_scale * dw1 @ self.lora["suffix1.lora_A"].T,
            "suffix2.lora_A": self.lora_scale * self.lora["suffix2.lora_B"].T @ dw2,
            "suffix2.lora_B": self.lora_scale * dw2 @ self.lora["suffix2.lora_A"].T,
        }
        return loss, grads

    def trainable_parameter_names(self) -> list[str]:
        return sorted(k for k, trainable in self.trainable_flags.items() if trainable)


# ---------------------------------------------------------------------------
# Cache estrito de Fase A
# ---------------------------------------------------------------------------


def _safe_entry_name(task_id: str, index: int) -> str:
    digest = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16]
    return f"{index:06d}-{digest}"


def _numpy_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_prefix_cache_npz(
    cache_dir: str | Path,
    identity: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> Path:
    """Escreve cache NumPy `.npz` + manifesto estrito (usado por testes e debug CPU)."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    for i, entry in enumerate(entries):
        arrays: dict[str, np.ndarray] = {}
        for key in ("state", "cond", "attention_mask", "labels", "input_ids"):
            arrays[key] = np.asarray(entry[key])
        name = _safe_entry_name(str(entry["task_id"]), i) + ".npz"
        dest = root / name
        tmp = root / f".{name}.{time.time_ns()}.tmp"
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
        tmp.replace(dest)
        item = {"task_id": str(entry["task_id"]), "file": name}
        for key, array in arrays.items():
            item[f"{key}_shape"] = list(array.shape)
            item[f"{key}_sha256"] = _numpy_digest(array)
        manifest_entries.append(item)
    manifest = {
        "schema": CACHE_SCHEMA_VERSION,
        "identity": dict(identity),
        "identity_sha256": identity_digest(identity),
        "format": "npz",
        "entries": manifest_entries,
    }
    tmp_manifest = root / f".manifest.{time.time_ns()}.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_manifest.replace(root / "manifest.json")
    return root / "manifest.json"


def read_validated_cache_manifest(cache_dir: str | Path, identity: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(cache_dir)
    path = root / "manifest.json"
    if not path.exists():
        raise CacheMismatchError(f"manifesto de cache ausente: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CacheMismatchError(f"manifesto inválido em {path}: {exc}") from exc
    expected = dict(identity)
    if manifest.get("schema") != CACHE_SCHEMA_VERSION or manifest.get("identity") != expected:
        raise CacheMismatchError(
            "cache rejeitado: identidade incompatível "
            f"(esperado {identity_digest(expected)}, encontrado {manifest.get('identity_sha256')})"
        )
    if manifest.get("identity_sha256") != identity_digest(expected):
        raise CacheMismatchError("cache rejeitado: digest do manifesto inconsistente")
    return manifest


def load_prefix_cache_npz(cache_dir: str | Path, identity: Mapping[str, Any]) -> list[dict[str, np.ndarray | str]]:
    manifest = read_validated_cache_manifest(cache_dir, identity)
    out: list[dict[str, np.ndarray | str]] = []
    for item in manifest["entries"]:
        path = Path(cache_dir) / item["file"]
        if not path.exists():
            raise CacheMismatchError(f"arquivo de cache ausente: {path}")
        with np.load(path) as data:
            entry: dict[str, np.ndarray | str] = {k: data[k].copy() for k in data.files}
            for key in ("state", "cond", "labels", "attention_mask", "input_ids"):
                array = np.asarray(entry[key])
                if _numpy_digest(array) != item[f"{key}_sha256"] or list(array.shape) != list(item[f"{key}_shape"]):
                    raise CacheMismatchError(f"arquivo de cache corrompido ou trocado: {path} ({key})")
            entry["task_id"] = item["task_id"]
            out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Persistência de adapters (NumPy nos testes; Torch no caminho real)
# ---------------------------------------------------------------------------


def save_numpy_lora_adapter(path: str | Path, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata)
    meta.setdefault("schema", ADAPTER_SCHEMA_VERSION)
    meta.setdefault("layer_range", list(SUFFIX_LAYER_RANGE))
    payload = {k: np.asarray(v) for k, v in tensors.items()}
    payload["__metadata_json"] = np.asarray(json.dumps(meta, sort_keys=True, ensure_ascii=False))
    np.savez(dest, **payload)
    return dest


def load_numpy_lora_adapter(path: str | Path, expected_metadata: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    src = Path(path)
    if not src.exists():
        raise SuffixValidationError(f"adapter não encontrado: {src}")
    with np.load(src) as data:
        meta = json.loads(str(data["__metadata_json"]))
        tensors = {k: data[k].copy() for k in data.files if k != "__metadata_json"}
    for key, value in expected_metadata.items():
        if meta.get(key) != value:
            raise SuffixValidationError(f"adapter incompatível em metadata[{key!r}]: {meta.get(key)!r} != {value!r}")
    if meta.get("schema") != ADAPTER_SCHEMA_VERSION or meta.get("layer_range") != list(SUFFIX_LAYER_RANGE):
        raise SuffixValidationError("adapter não é um LoRA de sufixo Dory2 38:52 válido")
    if sorted(tensors) != sorted(meta.get("tensor_names", tensors)):
        raise SuffixValidationError("conjunto de tensores LoRA diverge do metadata")
    return tensors, meta


def restore_numpy_lora_adapter(model: TinyNumpyDory2, path: str | Path, expected_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Recarrega um adapter NumPy e prova restauração bit-exata nos parâmetros LoRA."""
    tensors, meta = load_numpy_lora_adapter(path, expected_metadata)
    if sorted(tensors) != sorted(model.lora):
        raise SuffixValidationError("adapter não cobre exatamente os parâmetros LoRA do double/modelo")
    for name, tensor in tensors.items():
        if model.lora[name].shape != tensor.shape:
            raise SuffixValidationError(f"shape divergente ao restaurar {name}")
        model.lora[name][...] = tensor
        if not np.array_equal(model.lora[name], tensor):
            raise SuffixValidationError(f"restauração não-exata de {name}")
    return meta


# ---------------------------------------------------------------------------
# Orquestração obrigatória de descarga entre fases
# ---------------------------------------------------------------------------


def unload_phase_a_before_phase_b(unload_fn: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Descarrega a Fase A e força coleta/limpeza CUDA antes de qualquer trabalho da Fase B."""
    if unload_fn is not None:
        unload_fn()
    gc.collect()
    cuda_emptied = False
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            cuda_emptied = True
    except Exception:
        pass
    return {"phase_a_unloaded": True, "gc_collect_called": True, "cuda_empty_cache_called": cuda_emptied}


def run_two_phase_pipeline(
    phase_a: Callable[[], Any],
    unload: Callable[[], Any],
    phase_b: Callable[[Any], Any],
) -> dict[str, Any]:
    """Orquestrador pequeno e testável que torna a ordem A -> unload -> B explícita."""
    result_a = phase_a()
    transition = unload_phase_a_before_phase_b(unload)
    result_b = phase_b(result_a)
    return {"phase_a": result_a, "transition": transition, "phase_b": result_b}


# ---------------------------------------------------------------------------
# Caminho PyTorch/NeMo real (imports tardios; este módulo permanece importável sem torch)
# ---------------------------------------------------------------------------


def _require_torch() -> Any:
    try:
        import torch  # type: ignore

        return torch
    except ImportError as exc:
        raise RuntimeError("PyTorch é obrigatório para execução real; use --dry-run/offline sem torch") from exc


def validate_gdp_runtime(cfg: Dory2SuffixConfig, torch_module: Any) -> None:
    """Falha cedo se o kernel GDP explícito não tiver sua dependência upstream exata."""
    if cfg.backend_gdp != "fla":
        return
    if not torch_module.cuda.is_available():
        raise SuffixValidationError("backend_gdp=fla exige CUDA disponível; não há fallback silencioso para torch")
    try:
        import importlib.metadata
        from packaging.version import Version  # type: ignore

        version = Version(importlib.metadata.version("fla-core"))
    except Exception as exc:
        raise SuffixValidationError("backend_gdp=fla exige fla-core >= 0.5.2 (nemo-automodel[fla])") from exc
    if version < Version("0.5.2"):
        raise SuffixValidationError(f"fla-core {version} é inferior ao mínimo upstream 0.5.2")


def resolve_model_root(cfg: Dory2SuffixConfig) -> Path:
    """Resolve um checkout local do checkpoint; download é opt-in explícito e nunca usado em testes."""
    if cfg.model_path:
        root = Path(cfg.model_path).expanduser()
        if root.exists():
            return root
        raise SuffixValidationError(f"model_path não existe: {root}")
    if cfg.allow_download:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
        except ImportError as exc:
            raise SuffixValidationError("huggingface_hub ausente para --allow-download") from exc
        return Path(snapshot_download(cfg.model_id, revision=cfg.revision))
    raise SuffixValidationError(
        "execução real exige --model-path local (recomendado na LAN) ou --allow-download explícito"
    )


def _checkpoint_shards(root: Path) -> list[Path]:
    index = root / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        names = sorted(set(data.get("weight_map", {}).values()))
        return [root / name for name in names]
    shards = sorted(root.glob("*.safetensors"))
    if shards:
        return shards
    bins = sorted(root.glob("pytorch_model*.bin"))
    if bins:
        return bins
    raise SuffixValidationError(f"nenhum shard safetensors/pytorch_model encontrado em {root}")


def is_suffix_checkpoint_key(key: str) -> bool:
    """Chave de state_dict pertencente somente a layers[38:52], norm_f ou lm_head."""
    if key.startswith("lm_head.") or key.startswith("model.norm_f."):
        return True
    return any(key.startswith(f"model.layers.{idx}.") for idx in range(38, 52))


def load_dory2_cpu_model(cfg: Dory2SuffixConfig, *, suffix_only: bool = False) -> Any:
    """Instancia em CPU e, na Fase B isolada, materializa somente os pesos do sufixo."""
    torch = _require_torch()
    root = resolve_model_root(cfg)
    try:
        from nemo_automodel.components.models.common import BackendConfig  # type: ignore
        from nemo_automodel.components.models.dory2.config import Dory2Config  # type: ignore
        from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"NeMo AutoModel ausente; instale o pin {NEMO_AUTOMODEL_REVISION} para execução real"
        ) from exc

    config = Dory2Config.from_pretrained(str(root))
    dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch",
        rope_fusion=False,
        gated_delta_product=cfg.backend_gdp,
    )
    # Instanciar já no dtype final evita um pico temporário FP32+BF16 na RAM de 24 GB.
    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("cpu"):
            model = Dory2ForCausalLM(
                config,
                backend,
                checkpoint_group_size=cfg.checkpoint_group_size,
                checkpoint_free_layers=0,
            )
    finally:
        torch.set_default_dtype(previous_default_dtype)
    model = model.to(dtype=dtype)  # permanece em CPU; esta chamada não especifica CUDA
    if suffix_only:
        drop_prefix_weights(model)
    seen: set[str] = set()
    for shard in _checkpoint_shards(root):
        if shard.suffix == ".safetensors":
            try:
                if suffix_only:
                    from safetensors import safe_open  # type: ignore
                else:
                    from safetensors.torch import load_file  # type: ignore
            except ImportError as exc:
                raise RuntimeError("safetensors é obrigatório para carregar o checkpoint BF16") from exc
            if suffix_only:
                part = {}
                with safe_open(str(shard), framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        if is_suffix_checkpoint_key(key):
                            part[key] = sf.get_tensor(key)
            else:
                part = load_file(str(shard), device="cpu")
        else:
            if suffix_only:
                raise SuffixValidationError("Fase B isolada com carga seletiva exige checkpoint safetensors, não pytorch_model.bin")
            part = torch.load(shard, map_location="cpu")
        model.load_state_dict(part, strict=False)
        seen.update(part.keys())
        del part
        gc.collect()
    expected = set(model.state_dict().keys())
    missing = sorted(expected - seen)
    unexpected = sorted(seen - expected)
    if missing or unexpected:
        raise SuffixValidationError(
            f"checkpoint incompatível: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_real_tokenizer(cfg: Dory2SuffixConfig) -> Any:
    """Tokenizer real do checkpoint local; SimpleHashTokenizer é apenas para testes/dry-run."""
    root = resolve_model_root(cfg)
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError("transformers é obrigatório para codificar dados reais") from exc
    return AutoTokenizer.from_pretrained(str(root), use_fast=True, local_files_only=True)


def _move_modules(modules: Iterable[Any], device: str) -> None:
    for module in modules:
        module.to(device)


def prefix_modules(model: Any) -> list[Any]:
    core = model.model
    return [core.embed_tokens, *list(core.layers[:38]), core.loop_conditioner, core.loop_seam, core.state_update]


def suffix_modules(model: Any) -> list[Any]:
    core = model.model
    return [*list(core.layers[38:52]), core.norm_f, model.lm_head]


def move_prefix_to_device(model: Any, device: str) -> None:
    _move_modules(prefix_modules(model), device)


def move_suffix_to_device(model: Any, device: str) -> None:
    _move_modules(suffix_modules(model), device)


def unload_prefix_from_device(model: Any) -> None:
    # Voltar explicitamente para CPU remove a Fase A da VRAM sem descartar os pesos residentes em RAM.
    _move_modules(prefix_modules(model), "cpu")


def drop_prefix_weights(model: Any) -> None:
    """Remove da RAM os pesos do prefixo quando ele não será mais executado neste processo."""
    import torch.nn as nn  # type: ignore

    core = model.model
    for idx in range(38):
        core.layers[idx] = nn.Module()
    core.embed_tokens = nn.Module()
    core.loop_conditioner = nn.Module()
    core.loop_seam = nn.Module()
    core.state_update = nn.Module()
    gc.collect()


def extract_prefix_batch(model: Any, batch: Mapping[str, Any], *, num_loops: int, device: str, streaming: bool = False) -> tuple[Any, Any, Any]:
    """Executa exatamente o contrato upstream até `state` + `conds[num_loops]`, sob no_grad.

    Replica `Dory2Model.forward` apenas até antes de `layers[38:52]`: document ids sobre
    tokens válidos, `_rows_stream`, loops recorrentes e `_scatter_rows`. Não usa
    `position_ids` porque o upstream explicitamente o ignora (sem RoPE).
    """
    torch = _require_torch()
    from nemo_automodel.components.models.dory2.streams import _document_ids, _rows_stream, _scatter_rows  # type: ignore

    core = model.model
    input_ids = torch.as_tensor(batch["input_ids"], dtype=torch.long, device=device)
    attention_mask = torch.as_tensor(batch["attention_mask"], dtype=torch.long, device=device)
    rows, new_tokens = input_ids.shape
    document_ids = _document_ids(attention_mask, None, rows, new_tokens, input_ids.device)
    valid = document_ids > 0

    with torch.no_grad():
        if streaming:
            _move_modules([core.embed_tokens, *list(core.layers[:14])], device)
        inputs_embeds = core.embed_tokens(input_ids)
        stream = _rows_stream(document_ids, None, None)
        layers = list(core.layers)
        h = core._run_segment(layers[:14], inputs_embeds[valid], stream, None, 0, None)
        input_h, state = h, h
        if streaming:
            _move_modules(list(core.layers[:14]) + [core.embed_tokens], "cpu")
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            _move_modules(list(core.layers[14:38]) + [core.loop_conditioner, core.loop_seam, core.state_update], device)
        conds = core.loop_conditions(num_loops)
        for loop in range(num_loops):
            loop_input = state + input_h
            x = loop_input if loop == 0 else core.loop_seam.entry(loop_input, input_h, conds[loop])
            x = core._run_segment(layers[14:38], x, stream, conds[loop], loop * core.config.num_hidden_layers, None)
            new_state = core.state_update(state, x, loop_input)
            state = core.loop_seam.exit(state, new_state, conds[loop], loop)
        cond_out = conds[num_loops].detach().cpu().clone()
        dense_state = _scatter_rows(state, valid).detach().cpu().clone()
        if streaming:
            _move_modules(list(core.layers[14:38]) + [core.loop_conditioner, core.loop_seam, core.state_update], "cpu")
            del state, input_h, x, new_state, conds
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return dense_state, cond_out, attention_mask.detach().cpu().clone()


def make_lora_linear(orig: Any, *, r: int, alpha: int, dropout: float = 0.0) -> Any:
    torch = _require_torch()
    import torch.nn as nn  # type: ignore

    class LoRALinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = orig
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.lora_A = nn.Linear(orig.in_features, r, bias=False, device=orig.weight.device, dtype=torch.float32)
            self.lora_B = nn.Linear(r, orig.out_features, bias=False, device=orig.weight.device, dtype=torch.float32)
            nn.init.zeros_(self.lora_B.weight)
            self.scale = float(alpha) / float(r)
            self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

        def forward(self, x: Any) -> Any:
            base_out = self.base(x)
            lora_in = self.dropout(x.to(dtype=torch.float32))
            delta = self.lora_B(self.lora_A(lora_in)) * self.scale
            return base_out + delta.to(dtype=base_out.dtype)

    return LoRALinear()


def apply_lora_to_suffix(model: Any, *, target_modules: Sequence[str], r: int, alpha: int, dropout: float = 0.0) -> int:
    """Aplica LoRA somente em lineares dentro de `layers[38:52]`; norm/lm_head continuam base congelada."""
    import torch.nn as nn  # type: ignore

    targets = set(target_modules)
    count = 0
    for layer in model.model.layers[38:52]:
        replacements: list[tuple[Any, str, Any]] = []
        for name, module in layer.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            # loop_conditioning.up_proj/down_proj ficam fora por padrão: somente projeções
            # do mixer real (atenção, GDP ou MLP) recebem LoRA.
            if name.startswith("mixer.") and leaf in targets and isinstance(module, nn.Linear):
                parent_name, _, child_name = name.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                replacements.append((parent, child_name, module))
        for parent, child_name, module in replacements:
            setattr(parent, child_name, make_lora_linear(module, r=r, alpha=alpha, dropout=dropout))
            count += 1
    if count == 0:
        raise SuffixValidationError("nenhum linear elegível para LoRA encontrado em layers[38:52]")
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers[38:52]:
        for name, p in layer.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
    return count


class TorchSuffixOnlyModule:
    """Wrapper torch do sufixo real; construído dinamicamente para evitar import torch sem necessidade."""

    def __new__(cls, model: Any, *, checkpoint_group_size: int = 1) -> Any:
        torch = _require_torch()
        import torch.nn as nn  # type: ignore

        class _Suffix(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList(list(model.model.layers[38:52]))
                self.norm_f = model.model.norm_f
                self.lm_head = model.lm_head
                self.checkpoint_group_size = checkpoint_group_size

            def forward(self, state: Any, attention_mask: Any, cond: Any) -> Any:
                from nemo_automodel.components.models.dory2.streams import _document_ids, _rows_stream, _scatter_rows  # type: ignore
                from torch.utils.checkpoint import checkpoint  # type: ignore

                rows, seq_len = state.shape[:2]
                document_ids = _document_ids(attention_mask, None, rows, seq_len, state.device)
                valid = document_ids > 0
                stream = _rows_stream(document_ids, None, None)
                h = state[valid]

                def run_group(x: Any, group: Sequence[Any]) -> Any:
                    for layer in group:
                        x = layer(x, stream, cond, layer.layer_idx)
                    return x

                group_size = int(self.checkpoint_group_size)
                if group_size > 0 and self.training and torch.is_grad_enabled():
                    for start in range(0, len(self.layers), group_size):
                        group = list(self.layers[start : start + group_size])
                        h = checkpoint(run_group, h, group, use_reentrant=False)
                else:
                    h = run_group(h, list(self.layers))
                h = self.norm_f(h)
                return _scatter_rows(h, valid)

        return _Suffix()


def collate_suffix_cache_entries(entries: Sequence[Mapping[str, Any]], *, torch_module: Any) -> dict[str, Any]:
    torch = torch_module
    max_len = max(int(e["attention_mask"].shape[0]) for e in entries)
    first_state = torch.as_tensor(entries[0]["state"])
    hidden = int(first_state.shape[-1])
    batch = len(entries)
    state = torch.zeros(batch, max_len, hidden, dtype=first_state.dtype)
    labels = torch.full((batch, max_len), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(batch, max_len, dtype=torch.long)
    input_ids = torch.zeros(batch, max_len, dtype=torch.long)
    for i, entry in enumerate(entries):
        n = int(entry["state"].shape[0])
        if i and not torch.equal(torch.as_tensor(entry["cond"]), torch.as_tensor(entries[0]["cond"])):
            raise CacheMismatchError("cond divergente entre exemplos do mesmo microbatch de cache")
        state[i, :n] = torch.as_tensor(entry["state"])
        labels[i, :n] = torch.as_tensor(entry["labels"], dtype=torch.long)
        mask[i, :n] = torch.as_tensor(entry["attention_mask"], dtype=torch.long)
        input_ids[i, :n] = torch.as_tensor(entry["input_ids"], dtype=torch.long)
    return {"state": state, "labels": labels, "attention_mask": mask, "input_ids": input_ids, "task_ids": [e["task_id"] for e in entries]}


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Grava `.pt` em arquivo temporário no mesmo diretório e publica por rename atômico."""
    torch = _require_torch()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{time.time_ns()}.tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def save_torch_suffix_adapter(module: Any, path: str | Path, *, cfg: Dory2SuffixConfig) -> Path:
    torch = _require_torch()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tensors = extract_lora_adapter_state(module)
    metadata = {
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
        "tensor_names": sorted(tensors),
    }
    atomic_torch_save({"tensors": tensors, "metadata": metadata}, dest)
    return dest


def load_torch_suffix_adapter(
    module: Any,
    path: str | Path,
    *,
    expected_metadata: Mapping[str, Any],
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    if payload is None:
        payload = torch.load(path, map_location="cpu")
    tensors, meta = payload["tensors"], payload["metadata"]
    for key, value in expected_metadata.items():
        if meta.get(key) != value:
            raise SuffixValidationError(f"adapter Torch incompatível em metadata[{key!r}]")
    current = dict(module.named_parameters())
    expected_names = sorted(name for name, param in current.items() if "lora_" in name and param.requires_grad)
    if sorted(tensors) != expected_names:
        raise SuffixValidationError("adapter Torch não cobre exatamente os parâmetros LoRA treináveis do sufixo")
    if sorted(meta.get("tensor_names", [])) != expected_names:
        raise SuffixValidationError("metadata do adapter Torch diverge dos tensores LoRA esperados")
    restored = 0
    with torch.no_grad():
        for name, tensor in tensors.items():
            if name not in current:
                raise SuffixValidationError(f"tensor LoRA ausente no módulo: {name}")
            if tensor.dtype != current[name].dtype:
                raise SuffixValidationError(f"dtype divergente do tensor LoRA {name}: {tensor.dtype} != {current[name].dtype}")
            current[name].copy_(tensor.to(device=current[name].device))
            if not torch.equal(current[name].detach().cpu(), tensor.detach().cpu()):
                raise SuffixValidationError(f"restauração não-exata do tensor LoRA: {name}")
            restored += 1
    if restored != len(tensors):
        raise SuffixValidationError("restauração incompleta do adapter LoRA")
    return meta


def move_optimizer_state_to_device(opt: Any, device: str) -> None:
    """Move tensores do estado AdamW carregados em CPU para o dispositivo dos parâmetros."""
    torch = _require_torch()
    for state in opt.state.values():
        for key, value in list(state.items()):
            if key != "step" and torch.is_tensor(value):
                state[key] = value.to(device)


def capture_torch_rng_state(device: str) -> dict[str, Any]:
    """Estado RNG necessário para retomada exata quando LoRA dropout > 0."""
    torch = _require_torch()
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if device.startswith("cuda") and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(torch.device(device))
    return state


def restore_torch_rng_state(state: Mapping[str, Any], device: str) -> None:
    torch = _require_torch()
    if "cpu" not in state:
        raise SuffixValidationError("checkpoint retomável não contém rng_state['cpu']")
    torch.set_rng_state(state["cpu"])
    if device.startswith("cuda"):
        if "cuda" not in state:
            raise SuffixValidationError("checkpoint retomável não contém rng_state['cuda']")
        torch.cuda.set_rng_state(state["cuda"], torch.device(device))


def save_torch_training_checkpoint(module: Any, opt: Any, path: str | Path, *, cfg: Dory2SuffixConfig, training: Mapping[str, Any]) -> Path:
    """Checkpoint retomável: adapter LoRA + metadata + otimizador + cursor de época/grupo."""
    tensors = extract_lora_adapter_state(module)
    metadata = {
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
        "tensor_names": sorted(tensors),
    }
    payload = {
        "tensors": tensors,
        "metadata": metadata,
        "optimizer": opt.state_dict(),
        "training": dict(training),
        "rng_state": capture_torch_rng_state(cfg.device),
    }
    return atomic_torch_save(payload, path)


def torch_tensor_digest(tensor: Any) -> str:
    """SHA-256 dos bytes exatos de um tensor CPU; falha em vez de degradar BF16 silenciosamente."""
    torch = _require_torch()
    t = tensor.detach().cpu().contiguous()
    try:
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
    except (TypeError, RuntimeError) as exc:
        raise SuffixValidationError(f"não foi possível hashar bytes exatos do tensor {t.dtype}") from exc
    return hashlib.sha256(raw).hexdigest()


def torch_cache_tensor_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Shapes/digests estritos de todos os tensores que definem uma entrada de cache."""
    out: dict[str, Any] = {}
    for key in ("state", "cond", "labels", "attention_mask", "input_ids"):
        tensor = payload[key]
        out[f"{key}_shape"] = list(tensor.shape)
        out[f"{key}_sha256"] = torch_tensor_digest(tensor)
    return out


def load_torch_cache_entry(cache_root: str | Path, item: Mapping[str, Any]) -> dict[str, Any]:
    """Carrega uma entrada `.pt` sob demanda e valida shape/hash antes do uso."""
    torch = _require_torch()
    path = Path(cache_root) / str(item["file"])
    if not path.exists():
        raise CacheMismatchError(f"arquivo de cache ausente: {path}")
    payload = torch.load(path, map_location="cpu")
    for key in ("state", "cond", "labels", "attention_mask", "input_ids"):
        if key not in payload:
            raise CacheMismatchError(f"tensor obrigatório ausente no cache {path}: {key}")
        shape_key = f"{key}_shape"
        digest_key = f"{key}_sha256"
        if shape_key not in item or digest_key not in item:
            raise CacheMismatchError(f"manifesto de cache v2 incompleto para {path}: {key}")
        tensor = payload[key]
        if list(tensor.shape) != list(item[shape_key]) or torch_tensor_digest(tensor) != item[digest_key]:
            raise CacheMismatchError(f"arquivo de cache corrompido ou trocado: {path} ({key})")
    return payload


# ---------------------------------------------------------------------------
# Orçamento/preflight e pipeline real de alto nível
# ---------------------------------------------------------------------------


def estimate_suffix_lora_params(cfg: Dory2SuffixConfig) -> int:
    """Estimativa exata pela topologia liberada 38:52 e pelas dimensões upstream."""
    h = DORY2_ARCH["hidden_size"]
    inter = DORY2_ARCH["intermediate_size"]
    q_out = DORY2_ARCH["num_attention_heads"] * DORY2_ARCH["head_dim"]
    kv_out = DORY2_ARCH["num_key_value_heads"] * DORY2_ARCH["head_dim"]
    value_dim = DORY2_ARCH["linear_num_value_heads"] * DORY2_ARCH["linear_value_head_dim"]
    key_dim = DORY2_ARCH["linear_num_key_heads"] * DORY2_ARCH["linear_key_head_dim"]
    householder = DORY2_ARCH["linear_num_householder"]
    layer_types = list(SUFFIX_LAYER_TYPES)
    dims_by_type = {
        "full_attention": {
            "q_proj": (h, q_out),
            "k_proj": (h, kv_out),
            "v_proj": (h, kv_out),
            "o_proj": (q_out, h),
        },
        "linear_attention": {
            "z_proj": (h, value_dim),
            "v_proj": (h, householder * value_dim),
            "k_proj": (h, householder * key_dim),
            "q_proj": (h, key_dim),
            "out_proj": (value_dim, h),
            "a_proj": (h, DORY2_ARCH["linear_num_value_heads"]),
            "b_proj": (h, householder * DORY2_ARCH["linear_num_value_heads"]),
        },
        "mlp": {
            "up_proj": (h, inter),
            "down_proj": (inter, h),
        },
    }
    total = 0
    targets = set(cfg.target_modules)
    for layer_type in layer_types:
        for name, (in_features, out_features) in dims_by_type[layer_type].items():
            if name in targets:
                total += cfg.lora_r * (in_features + out_features)
    return total


def estimate_chunked_ce_memory_bytes(
    *,
    batch_tokens: int,
    chunk_size: int,
    activation_bytes_per_weight: int = 2,
    vocab_size: int = DORY2_ARCH["vocab_size"],
    hidden_size: int = DORY2_ARCH["hidden_size"],
    vocab_slice: int = 4096,
) -> dict[str, int]:
    """Orçamento conservador do pico da CE/logprobs chunked após limpeza explícita de lifetimes.

    O pico principal é de **duas** matrizes FP32 `[chunk, vocab]` (`logits` materializados e
    saída de softmax/log-softmax), não três: os loops de forward/backward liberam cada chunk
    antes de recomputar o próximo. Também inclui a conversão FP32 da fatia de vocabulário do
    `lm_head`, dois workspaces FP32 `[chunk, hidden]` do backward, os hidden supervisionados
    retidos para recomputação (`sup_h`) e as cópias de gradiente/saída em dtype de ativação.
    """
    if batch_tokens < 0 or chunk_size < 1:
        raise SuffixValidationError("batch_tokens deve ser >= 0 e chunk_size >= 1")
    effective_chunk = min(chunk_size, batch_tokens) if batch_tokens else 0
    vocab_matrix_bytes = effective_chunk * vocab_size * 4
    hidden_matrix_bytes = effective_chunk * hidden_size * 4
    vocab_slice_conversion_bytes = vocab_slice * hidden_size * 4 if effective_chunk else 0
    activation_hidden_copy_bytes = batch_tokens * hidden_size * activation_bytes_per_weight
    retained_supervised_hidden_bytes = activation_hidden_copy_bytes
    grad_supervised_hidden_bytes = activation_hidden_copy_bytes
    output_gradient_hidden_bytes = 2 * activation_hidden_copy_bytes
    retained_indices_bytes = batch_tokens * 16
    transient_bytes = (
        2 * vocab_matrix_bytes
        + vocab_slice_conversion_bytes
        + 2 * hidden_matrix_bytes
    )
    total_bytes = (
        transient_bytes
        + retained_supervised_hidden_bytes
        + grad_supervised_hidden_bytes
        + output_gradient_hidden_bytes
        + retained_indices_bytes
    )
    return {
        "effective_chunk": effective_chunk,
        "vocab_matrix_fp32_bytes": vocab_matrix_bytes,
        "logits_plus_probs_fp32_bytes": 2 * vocab_matrix_bytes,
        "vocab_slice_conversion_bytes": vocab_slice_conversion_bytes,
        "hidden_workspaces_fp32_bytes": 2 * hidden_matrix_bytes,
        "retained_supervised_hidden_bytes": retained_supervised_hidden_bytes,
        "grad_supervised_hidden_bytes": grad_supervised_hidden_bytes,
        "output_gradient_hidden_bytes": output_gradient_hidden_bytes,
        "retained_indices_bytes": retained_indices_bytes,
        "transient_bytes": transient_bytes,
        "total_bytes": total_bytes,
    }


def suffix_preflight(cfg: Dory2SuffixConfig, *, num_examples: int = 0, mode: str = "all") -> dict[str, Any]:
    """Orçamento explícito para os alvos de 8 GB VRAM com 24/32 GB RAM."""
    if mode not in {"all", "phase_a", "phase_b"}:
        raise SuffixValidationError(f"mode inválido no preflight: {mode}")
    bytes_per_weight = 2 if cfg.dtype == "bfloat16" else 4
    scale = bytes_per_weight / 2
    cuda_overhead_gib = 0.55
    prefix_resident_gib = (0.75 + 1.63 + 2.81) * scale
    suffix_weights_gib = (1.72 + 0.75) * scale
    streaming_prefix_weights_gib = max(0.75 + 1.63, 2.81) * scale
    state_bytes_per_token = DORY2_ARCH["hidden_size"] * bytes_per_weight
    cache_gib = num_examples * cfg.max_seq_len * state_bytes_per_token / (1024**3)
    cache_resident_gib = cfg.micro_batch_size * cfg.max_seq_len * state_bytes_per_token / (1024**3)
    lora_params_est = estimate_suffix_lora_params(cfg)
    optim_gib = lora_params_est * 16 / (1024**3)
    num_suffix_layers = len(SUFFIX_LAYER_TYPES)
    effective_group = min(cfg.checkpoint_group_size or num_suffix_layers, num_suffix_layers)
    batch_tokens = cfg.micro_batch_size * cfg.max_seq_len
    torch_gdp_bytes_per_layer = (
        batch_tokens
        * 4
        * (DORY2_ARCH["linear_num_householder"] + 1)
        * DORY2_ARCH["linear_num_value_heads"]
        * DORY2_ARCH["linear_key_head_dim"]
        * DORY2_ARCH["linear_value_head_dim"]
    )
    # Fase A sob torch.no_grad(): ativações forward do microbatch + estado temporário de 1 camada
    # GDP quando backend_gdp=torch + overhead CUDA, somados aos pesos do estágio ativo.
    phase_a_activation_bytes = batch_tokens * DORY2_ARCH["hidden_size"] * bytes_per_weight * 8
    phase_a_torch_gdp_bytes = torch_gdp_bytes_per_layer if cfg.backend_gdp == "torch" else 0
    phase_a_weights_gib = streaming_prefix_weights_gib if cfg.prefix_streaming else prefix_resident_gib
    checkpoint_inputs_bytes = math.ceil(num_suffix_layers / effective_group) * batch_tokens * DORY2_ARCH["hidden_size"] * bytes_per_weight
    # Multiplicador estático conservador: cobre projeções/estados intermediários do mixer
    # e temporários de backward por camada recomputada, sem pretender modelar workspaces de driver.
    recompute_working_bytes = effective_group * batch_tokens * DORY2_ARCH["hidden_size"] * 24
    ce_memory = estimate_chunked_ce_memory_bytes(
        batch_tokens=batch_tokens,
        chunk_size=cfg.ce_chunk_size,
        activation_bytes_per_weight=bytes_per_weight,
    )
    effective_ce_chunk = ce_memory["effective_chunk"]
    ce_chunk_bytes = ce_memory["total_bytes"]
    if cfg.backend_gdp == "torch":
        group_size_for_gdp = effective_group
        max_gdp_in_group = 0
        for start in range(0, len(SUFFIX_LAYER_TYPES), group_size_for_gdp):
            max_gdp_in_group = max(
                max_gdp_in_group,
                sum(1 for kind in SUFFIX_LAYER_TYPES[start : start + group_size_for_gdp] if kind == "linear_attention"),
            )
        torch_gdp_state_bytes = max_gdp_in_group * torch_gdp_bytes_per_layer
    else:
        torch_gdp_state_bytes = 0
    activation_bytes = checkpoint_inputs_bytes + recompute_working_bytes + ce_chunk_bytes + torch_gdp_state_bytes
    activation_gib = activation_bytes / (1024**3)
    ram_model_gib = DORY2_BF16_WEIGHT_GIB * scale
    uses_cuda = cfg.device.startswith("cuda")
    if uses_cuda:
        phase_a_peak_gib = (
            phase_a_weights_gib
            + (phase_a_activation_bytes + phase_a_torch_gdp_bytes) / (1024**3)
            + cuda_overhead_gib
        )
        phase_b_peak_gib = suffix_weights_gib + optim_gib + activation_gib + cuda_overhead_gib
        fits_a = phase_a_peak_gib < cfg.vram_gb - 0.45
        fits_b = phase_b_peak_gib < cfg.vram_gb - 0.45
        cpu_working_gib = 0.0
    else:
        # Em --device cpu não há alocação em VRAM; os temporários/estados residem na RAM host.
        phase_a_peak_gib = 0.0
        phase_b_peak_gib = 0.0
        fits_a = True
        fits_b = True
        cpu_working_a_gib = (phase_a_activation_bytes + phase_a_torch_gdp_bytes) / (1024**3) if mode != "phase_b" else 0.0
        cpu_working_b_gib = (optim_gib + activation_gib) if mode != "phase_a" else 0.0
        cpu_working_gib = max(cpu_working_a_gib, cpu_working_b_gib)
    # O cache completo fica em SSD; somente o microbatch corrente é materializado na RAM.
    # Nos modos que carregam o prefixo (all/phase_a), load_file de um shard safetensors soma ~4,1 GiB temporários.
    shard_load_peak_gib = 4.1 if mode != "phase_b" else 0.0
    required_ram_gib = ram_model_gib + cache_resident_gib + 4.0 + shard_load_peak_gib + cpu_working_gib
    visible_ram_gib = detect_visible_ram_gib()
    wsl2_detected = is_wsl2()
    # Em execução real (--execute), respeitar o teto de RAM efetivamente visível no SO/WSL2
    # (o WSL2 limita por padrão a ~50% da RAM do Windows se .wslconfig não for ajustado).
    effective_ram_gb = (
        min(cfg.ram_gb, visible_ram_gib)
        if (not cfg.dry_run and visible_ram_gib is not None)
        else cfg.ram_gb
    )
    fits_ram = required_ram_gib < effective_ram_gb
    check_a = mode in {"all", "phase_a"}
    check_b = mode in {"all", "phase_b"}
    fits_vram_mode = (fits_a if check_a else True) and (fits_b if check_b else True)
    hardware_targets = {
        name: {
            **profile,
            "fits_vram_estimates": fits_vram_mode,
            "fits_ram_cache": required_ram_gib < float(profile["ram_gb"]),
            "ram_headroom_gib": round(float(profile["ram_gb"]) - required_ram_gib, 3),
        }
        for name, profile in HARDWARE_PROFILES.items()
    }
    warnings = []
    if cfg.backend_gdp == "torch":
        warnings.append("backend_gdp=torch é referência FP32 explícita e pode ser inviável em 8 GB; FLA é o caminho operacional")
    if check_a and not fits_a:
        warnings.append(f"Fase A estimada em {phase_a_peak_gib:.2f} GiB; ative prefix_streaming ou reduza max_seq_len")
    if check_b and not fits_b:
        warnings.append(f"Fase B estimada em {phase_b_peak_gib:.2f} GiB; reduza max_seq_len/rank/checkpoint_group_size")
    if not fits_ram:
        if not cfg.dry_run and visible_ram_gib is not None and visible_ram_gib < cfg.ram_gb:
            wsl_hint = " (WSL2 limita por padrão a 50% da RAM do Windows; aumente memory= em .wslconfig)" if wsl2_detected else ""
            warnings.append(
                f"RAM/cache estimada ({required_ram_gib:.2f} GiB) excede a RAM efetivamente visível "
                f"({effective_ram_gb:.2f} GiB vs {cfg.ram_gb:.1f} GiB configurados){wsl_hint}"
            )
        else:
            warnings.append(f"RAM/cache estimada alta ({required_ram_gib:.2f} GiB); use cache em SSD e streaming por microbatch")
    fits_full_bf16, full_bf16_msg = check_vram_fits_initialization(cfg.vram_gb, cfg.dtype)
    fits_mode = (fits_a or not check_a) and (fits_b or not check_b) and fits_ram
    result = {
        "mode": mode,
        "fits": fits_mode,
        "fits_phase_a": fits_a,
        "fits_phase_b": fits_b,
        "fits_ram_cache": fits_ram,
        "phase_a_estimated_vram_gib": round(phase_a_peak_gib, 3),
        "phase_a_activation_estimated_gib": round(phase_a_activation_bytes / (1024**3), 3),
        "phase_a_torch_gdp_state_estimated_gib": round(phase_a_torch_gdp_bytes / (1024**3), 3),
        "phase_b_estimated_vram_gib": round(phase_b_peak_gib, 3),
        "activation_estimated_gib": round(activation_gib, 3),
        "lora_params_estimate": lora_params_est,
        "ce_chunk_estimated_gib": round(ce_chunk_bytes / (1024**3), 3),
        "ce_chunk_memory_breakdown_gib": {
            key: round(value / (1024**3), 6)
            for key, value in ce_memory.items()
            if key.endswith("_bytes")
        },
        "ce_effective_chunk_tokens": effective_ce_chunk,
        "checkpoint_input_estimated_gib": round(checkpoint_inputs_bytes / (1024**3), 3),
        "recompute_working_estimated_gib": round(recompute_working_bytes / (1024**3), 3),
        "torch_gdp_state_estimated_gib": round(torch_gdp_state_bytes / (1024**3), 3),
        "cache_estimated_gib": round(cache_gib, 3),
        "cache_ssd_estimated_gib": round(cache_gib, 3),
        "cache_ram_microbatch_estimated_gib": round(cache_resident_gib, 3),
        "cpu_resident_model_gib": round(ram_model_gib, 3),
        "required_ram_estimate_gib": round(required_ram_gib, 3),
        "effective_ram_limit_gib": round(effective_ram_gb, 3),
        "visible_ram_gib": round(visible_ram_gib, 3) if visible_ram_gib is not None else None,
        "wsl2_detected": wsl2_detected,
        "hardware_profile": cfg.hardware_profile,
        "configured_memory_gb": {"vram": cfg.vram_gb, "ram": cfg.ram_gb},
        "backend_gdp": cfg.backend_gdp,
        "hardware_targets": hardware_targets,
        "full_bf16_initialization_blocked": not fits_full_bf16,
        "full_bf16_block_message": full_bf16_msg if not fits_full_bf16 else "ok",
        "warnings": warnings,
    }
    if cfg.strict_preflight and not result["fits"]:
        raise SuffixValidationError("preflight suffix-only falhou: " + "; ".join(warnings))
    return result


def encode_suffix_dataset(cfg: Dory2SuffixConfig, tokenizer: Any | None = None) -> tuple[list[EncodedSFTExample], dict[str, Any]]:
    records, stats = load_training_jsonl(cfg.data_path)
    train, val = split_train_val(records, cfg.val_ratio, cfg.seed)
    chosen = {"train": train, "val": val, "all": records}[cfg.split]
    tok = tokenizer or SimpleHashTokenizer()
    examples, enc_summary = encode_dataset(
        chosen,
        tok,
        max_seq_len=cfg.max_seq_len,
        system_prompt=cfg.system_prompt,
        normalize_missing_think=cfg.normalize_missing_think,
    )
    if chosen and not examples:
        raise SuffixValidationError(
            "todo o dataset/split foi descartado por sequência supervisionada incompleta ("
            + encoding_discard_message(enc_summary)
            + "); aumente max_seq_len ou corrija os dados"
        )
    return examples, {"records": stats, "encoding": enc_summary, "train": len(train), "val": len(val)}


def build_dry_run_plan(cfg: Dory2SuffixConfig, *, mode: str = "all") -> dict[str, Any]:
    cfg.validate()
    if mode not in {"all", "phase_a", "phase_b"}:
        raise SuffixValidationError(f"mode inválido no dry-run: {mode}")
    examples: list[EncodedSFTExample] = []
    data_summary: dict[str, Any] = {}
    if cfg.data_path and Path(cfg.data_path).exists():
        examples, data_summary = encode_suffix_dataset(cfg)
    identity = build_cache_identity(cfg, examples) if examples else None
    return {
        "mode": "dry_run",
        "requested_mode": mode,
        "architecture_contract": {
            "prefix": "embed_tokens + layers[0:38] + loop_conditioner/loop_seam/state_update sob no_grad",
            "suffix": "layers[38:52] + norm_f + lm_head; LoRA FP32 somente em projeções mixer.* de layers[38:52]",
            "output_condition": "conds[num_loops] (linha de progresso 1 do loop_conditioner)",
            "causal_loss": "hidden[..., :-1, :] contra labels[..., 1:], ignore_index=-100",
            "position_ids": "não usado pelo Dory2 (sem RoPE); alinhamento por attention_mask/document_ids/stream",
        },
        "cache_identity_sha256": identity_digest(identity) if identity else None,
        "preflight": suffix_preflight(cfg, num_examples=len(examples), mode=mode) if examples else None,
        "data_summary": data_summary,
        "real_lan_commands": {
            "phase_a": "python -m scripts.dory2_suffix --mode phase_a --execute --prefix-streaming --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
            "phase_b": "python -m scripts.dory2_suffix --mode phase_b --execute --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
            "all": "python -m scripts.dory2_suffix --mode all --execute --prefix-streaming --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
        },
    }


def prepare_cache_entries_from_encoded(examples: Sequence[EncodedSFTExample]) -> list[dict[str, Any]]:
    """Entrada de cache para doubles/testes CPU a partir de exemplos SFT codificados."""
    entries = []
    for ex in examples:
        ids = np.asarray(ex.input_ids, dtype=np.int64)
        entries.append(
            {
                "task_id": ex.task_id,
                "input_ids": ids,
                "attention_mask": np.asarray(ex.attention_mask, dtype=np.int64),
                "labels": np.asarray(ex.labels, dtype=np.int64),
                "state": np.zeros((len(ids), DORY2_ARCH["hidden_size"]), dtype=np.float32),
                "cond": np.zeros((256,), dtype=np.float32),
            }
        )
    return entries


def suffix_logprobs_interface(state_batch: Any, attention_mask: Any, cond: Any, suffix_module: Any, labels: Any, *, chunk_size: int = 256) -> Any:
    """Logprobs supervisionados do sufixo para futuro Dr. GRPO, com backward chunked.

    A `torch.autograd.Function` recompute os logits por bloco no backward; nenhum chunk
    `[N, vocab]` fica retido no grafo. Posições `ignore_index` recebem logprob zero.
    """
    hidden = suffix_module(state_batch, attention_mask, cond)
    lm_weight = suffix_module.lm_head.weight if hasattr(suffix_module, "lm_head") else suffix_module["lm_head_weight"]
    if not hasattr(hidden, "new_zeros"):
        raise TypeError("suffix_logprobs_interface espera tensores Torch no backend real")
    import torch  # type: ignore

    class _ChunkedLogProbs(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, hidden_in: Any, weight: Any, labels_in: Any, chunk: int) -> Any:
            flat_h = hidden_in[..., :-1, :].reshape(-1, hidden_in.shape[-1])
            flat_y = labels_in[..., 1:].reshape(-1)
            valid_idx = torch.nonzero(flat_y != IGNORE_INDEX, as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                raise ValueError("nenhum label supervisionado válido")
            sup_h = flat_h.index_select(0, valid_idx).contiguous()
            sup_y = flat_y.index_select(0, valid_idx).contiguous()
            out_valid = torch.empty(valid_idx.numel(), dtype=torch.float32, device=hidden_in.device)
            for start in range(0, int(valid_idx.numel()), chunk):
                hc = sup_h[start : start + chunk]
                y = sup_y[start : start + chunk]
                logits = fp32_lm_logits_chunk(hc, weight)
                chosen = logits.gather(1, y.unsqueeze(1)).squeeze(1)
                out_valid[start : start + chunk] = chosen - torch.logsumexp(logits, dim=-1)
                del logits
            out_flat = torch.zeros_like(flat_y, dtype=torch.float32)
            out_flat.index_copy_(0, valid_idx, out_valid)
            ctx.save_for_backward(weight, sup_h, sup_y, valid_idx)
            ctx.hidden_shape = tuple(hidden_in.shape)
            ctx.chunk = chunk
            return out_flat.reshape(labels_in.shape[0], labels_in.shape[1] - 1)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any, None, None]:
            weight, sup_h, sup_y, valid_idx = ctx.saved_tensors
            hidden_shape = ctx.hidden_shape
            flat_upstream = grad_output.reshape(-1).float().index_select(0, valid_idx)
            grad_sup = torch.zeros_like(sup_h)
            grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            for start in range(0, int(valid_idx.numel()), ctx.chunk):
                hc = sup_h[start : start + ctx.chunk]
                y = sup_y[start : start + ctx.chunk]
                upstream = flat_upstream[start : start + ctx.chunk].unsqueeze(1)
                logits = fp32_lm_logits_chunk(hc, weight)
                dlogits = torch.softmax(logits, dim=-1)
                del logits
                dlogits *= -1.0
                rows = torch.arange(y.numel(), device=y.device)
                dlogits[rows, y] += 1.0
                dlogits *= upstream
                grad_rows_fp32 = torch.zeros(
                    (dlogits.shape[0], weight.shape[1]), dtype=torch.float32, device=weight.device
                )
                matmul_workspace = torch.empty_like(grad_rows_fp32)
                vocab_chunk = 4096
                for vstart in range(0, weight.shape[0], vocab_chunk):
                    vend = min(vstart + vocab_chunk, weight.shape[0])
                    torch.matmul(dlogits[:, vstart:vend], weight[vstart:vend].float(), out=matmul_workspace)
                    grad_rows_fp32 += matmul_workspace
                grad_sup[start : start + ctx.chunk] = grad_rows_fp32.to(grad_sup.dtype)
                if grad_weight is not None:
                    grad_weight += torch.matmul(dlogits.t().to(hc.dtype), hc).to(grad_weight.dtype)
                del dlogits, grad_rows_fp32, matmul_workspace
            flat_shape = (hidden_shape[0] * (hidden_shape[1] - 1), hidden_shape[-1])
            grad_flat = torch.zeros(flat_shape, dtype=grad_sup.dtype, device=grad_sup.device)
            grad_flat.index_copy_(0, valid_idx, grad_sup)
            grad_hidden = torch.zeros(hidden_shape, dtype=grad_sup.dtype, device=grad_sup.device)
            grad_hidden[:, :-1, :] = grad_flat.reshape(
                hidden_shape[0], hidden_shape[1] - 1, hidden_shape[-1]
            )
            return grad_hidden, grad_weight, None, None

    return _ChunkedLogProbs.apply(hidden, lm_weight, labels, int(chunk_size))


def run_real_suffix_pipeline(cfg: Dory2SuffixConfig, *, mode: str = "all") -> dict[str, Any]:
    """Pipeline real LAN. É propositalmente explícito e falha cedo sem dependências/pesos locais."""
    cfg.validate()
    if cfg.dry_run:
        return build_dry_run_plan(cfg, mode=mode)
    torch = _require_torch()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(cfg.seed)
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    validate_gdp_runtime(cfg, torch)
    if not cfg.model_path:
        cfg = replace(cfg, model_path=str(resolve_model_root(cfg)))
    tokenizer = load_real_tokenizer(cfg)
    examples, data_summary = encode_suffix_dataset(cfg, tokenizer=tokenizer)
    if not examples:
        raise SuffixValidationError(f"nenhum exemplo selecionado para split={cfg.split!r}")
    identity = build_cache_identity(cfg, examples)
    preflight = suffix_preflight(cfg, num_examples=len(examples), mode=mode)
    prevalidated_cache_manifest = None
    if mode == "phase_b":
        prevalidated_cache_manifest = read_validated_cache_manifest(Path(cfg.cache_dir), identity)
        if not prevalidated_cache_manifest.get("entries"):
            raise SuffixValidationError("cache de Fase A não contém entradas para treino")
    model = load_dory2_cpu_model(cfg, suffix_only=mode == "phase_b")
    memory: dict[str, Any] = {}

    def phase_a() -> dict[str, Any]:
        with MemoryProbe("phase_a", cfg.device) as probe:
            if not cfg.prefix_streaming:
                move_prefix_to_device(model, cfg.device)
            root = Path(cfg.cache_dir)
            root.mkdir(parents=True, exist_ok=True)
            manifest_path = root / "manifest.json"
            prev_owned_dir: Path | None = None
            if manifest_path.is_file():
                try:
                    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(prev_manifest, dict) and prev_manifest.get("schema") in {
                        "dory2.suffix-cache.v1",
                        CACHE_SCHEMA_VERSION,
                    }:
                        prev_entries = prev_manifest.get("entries")
                        if isinstance(prev_entries, list) and prev_entries:
                            subdirs: set[str] = set()
                            valid_owned = True
                            for item in prev_entries:
                                rel = item.get("file") if isinstance(item, dict) else None
                                parts = Path(rel).parts if isinstance(rel, str) else ()
                                if len(parts) == 2 and parts[0].startswith("entries_") and parts[1].endswith(".pt"):
                                    subdirs.add(parts[0])
                                else:
                                    valid_owned = False
                                    break
                            if valid_owned and len(subdirs) == 1:
                                candidate = root / next(iter(subdirs))
                                if candidate.is_dir() and candidate.resolve().parent == root.resolve():
                                    prev_owned_dir = candidate
                except (OSError, json.JSONDecodeError, ValueError):
                    prev_owned_dir = None
            run_subdir = f"entries_{time.time_ns()}"
            entries_dir = root / run_subdir
            entries_dir.mkdir(parents=True, exist_ok=True)
            entries_meta = []
            for start in range(0, len(examples), cfg.micro_batch_size):
                group = list(examples[start : start + cfg.micro_batch_size])
                batch = collate_microbatch(group)
                state, cond, mask = extract_prefix_batch(
                    model, batch, num_loops=cfg.num_loops, device=cfg.device, streaming=cfg.prefix_streaming
                )
                for row, ex in enumerate(group):
                    n = len(ex.input_ids)
                    idx = start + row
                    fname = _safe_entry_name(ex.task_id, idx) + ".pt"
                    rel_path = f"{run_subdir}/{fname}"
                    payload = {
                        "state": state[row, :n].detach().cpu().contiguous().clone(),
                        "cond": cond.detach().cpu().contiguous().clone(),
                        "attention_mask": torch.as_tensor(ex.attention_mask, dtype=torch.long),
                        "labels": torch.as_tensor(ex.labels, dtype=torch.long),
                        "input_ids": torch.as_tensor(ex.input_ids, dtype=torch.long),
                        "task_id": ex.task_id,
                    }
                    atomic_torch_save(payload, entries_dir / fname)
                    tensor_meta = torch_cache_tensor_manifest(payload)
                    entries_meta.append({"task_id": ex.task_id, "file": rel_path, **tensor_meta})
            manifest = {
                "schema": CACHE_SCHEMA_VERSION,
                "identity": identity,
                "identity_sha256": identity_digest(identity),
                "format": "torch-pt",
                "entries": entries_meta,
            }
            tmp_manifest = root / f".manifest.{time.time_ns()}.tmp"
            tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_manifest.replace(manifest_path)
            if prev_owned_dir is not None and prev_owned_dir != entries_dir:
                shutil.rmtree(prev_owned_dir, ignore_errors=True)
        memory["phase_a"] = probe.result()
        return {"examples": len(examples), "cache_dir": str(root)}

    def unload() -> None:
        unload_prefix_from_device(model)

    def phase_b(_: Any) -> dict[str, Any]:
        with MemoryProbe("phase_b", cfg.device) as probe:
            drop_prefix_weights(model)
            move_suffix_to_device(model, cfg.device)
            n_lora = apply_lora_to_suffix(
                model, target_modules=cfg.target_modules, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
            )
            # Wrapper criado após o patching para refletir exatamente os módulos LoRA substituídos.
            suffix = TorchSuffixOnlyModule(model, checkpoint_group_size=cfg.checkpoint_group_size)
            suffix.train()
            resume_payload = None
            resume_training: dict[str, Any] = {}
            resume_optimizer = None
            if cfg.resume_adapter:
                resume_payload = torch.load(cfg.resume_adapter, map_location="cpu")
                if "training" not in resume_payload or "optimizer" not in resume_payload:
                    raise SuffixValidationError(
                        "retomada exata exige checkpoint_latest.pt com adapter+otimizador+cursor; adapter final isolado não basta"
                    )
                resume_training = dict(resume_payload["training"])
                resume_optimizer = resume_payload["optimizer"]
                if "rng_state" not in resume_payload:
                    raise SuffixValidationError("checkpoint retomável incompleto: rng_state ausente")
                restore_torch_rng_state(resume_payload["rng_state"], cfg.device)
                load_torch_suffix_adapter(
                    suffix,
                    cfg.resume_adapter,
                    payload=resume_payload,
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
            contract = verify_base_frozen_and_lora_trainable(suffix)
            opt = torch.optim.AdamW(
                [p for p in suffix.parameters() if p.requires_grad],
                lr=cfg.lr,
                betas=(0.9, 0.95),
                weight_decay=cfg.weight_decay,
            )
            if resume_optimizer is not None:
                opt.load_state_dict(resume_optimizer)
                move_optimizer_state_to_device(opt, cfg.device)
            cache_root = Path(cfg.cache_dir)
            manifest = prevalidated_cache_manifest or read_validated_cache_manifest(cache_root, identity)
            cache_items = list(manifest["entries"])
            if not cache_items:
                raise SuffixValidationError("cache de Fase A não contém entradas para treino")

            def groups_for_epoch(epoch: int) -> list[list[list[Mapping[str, Any]]]]:
                order = build_epoch_order(len(cache_items), cfg.seed, epoch)
                ordered = [cache_items[i] for i in order]
                micros = [ordered[i : i + cfg.micro_batch_size] for i in range(0, len(ordered), cfg.micro_batch_size)]
                return [micros[i : i + cfg.grad_accum_steps] for i in range(0, len(micros), cfg.grad_accum_steps)]

            updates_per_epoch = len(groups_for_epoch(0))
            planned_steps = cfg.epochs * updates_per_epoch
            total_steps = min(cfg.max_steps, planned_steps) if cfg.max_steps is not None else planned_steps
            metrics_path = Path(cfg.output_dir) / "metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path = Path(cfg.output_dir) / "checkpoint_latest.pt"
            step = int(resume_training.get("step", 0))
            start_epoch = int(resume_training.get("next_epoch", 0))
            start_group_index = int(resume_training.get("next_group_index", 0))
            if step < 0 or start_epoch < 0 or start_group_index < 0 or step > total_steps:
                raise SuffixValidationError("cursor de retomada inválido ou além do total planejado")
            resume_cfg = {
                "cache_identity_sha256": identity_digest(identity),
                "seed": cfg.seed,
                "micro_batch_size": cfg.micro_batch_size,
                "grad_accum_steps": cfg.grad_accum_steps,
                "lr": cfg.lr,
                "min_lr": cfg.min_lr,
                "warmup_steps": cfg.warmup_steps,
                "weight_decay": cfg.weight_decay,
                "max_grad_norm": cfg.max_grad_norm,
                "lora_dropout": cfg.lora_dropout,
                "checkpoint_group_size": cfg.checkpoint_group_size,
                "ce_chunk_size": cfg.ce_chunk_size,
                "epochs": cfg.epochs,
                "max_steps": cfg.max_steps,
            }
            if cfg.resume_adapter:
                for key, value in resume_cfg.items():
                    if key not in resume_training or resume_training[key] != value:
                        raise SuffixValidationError(f"retomada não-exata: training[{key}] diverge da configuração atual")
            losses: list[float] = []
            current_cursor = {
                "step": step,
                "next_epoch": start_epoch,
                "next_group_index": start_group_index,
                **resume_cfg,
            }
            for epoch in range(start_epoch, cfg.epochs):
                epoch_groups = groups_for_epoch(epoch)
                first_group = start_group_index if epoch == start_epoch else 0
                if first_group >= len(epoch_groups) and epoch_groups:
                    raise SuffixValidationError("cursor de grupo de retomada fora da época")
                for group_index in range(first_group, len(epoch_groups)):
                    if step >= total_steps:
                        break
                    group_micros = epoch_groups[group_index]
                    opt.zero_grad(set_to_none=True)
                    update_loss = 0.0
                    total_group_examples = sum(len(m) for m in group_micros)
                    for micro_items in group_micros:
                        batch_entries = [load_torch_cache_entry(cache_root, item) for item in micro_items]
                        batch = collate_suffix_cache_entries(batch_entries, torch_module=torch)
                        state = batch["state"].to(cfg.device)
                        labels = batch["labels"].to(cfg.device)
                        mask = batch["attention_mask"].to(cfg.device)
                        cond = torch.as_tensor(batch_entries[0]["cond"]).to(cfg.device)
                        hidden = suffix(state, mask, cond)
                        raw_loss = torch_chunked_cross_entropy(
                            hidden, suffix.lm_head.weight, labels, chunk_size=cfg.ce_chunk_size
                        )
                        weight = len(micro_items) / total_group_examples
                        (raw_loss * weight).backward()
                        update_loss += float(raw_loss.detach().cpu()) * weight
                        del batch_entries, batch, state, labels, mask, cond, hidden, raw_loss
                    torch.nn.utils.clip_grad_norm_([p for p in suffix.parameters() if p.requires_grad], cfg.max_grad_norm)
                    for group in opt.param_groups:
                        group["lr"] = cfg.lr * cosine_lr_multiplier(step, total_steps, cfg.warmup_steps, cfg.min_lr / cfg.lr)
                    opt.step()
                    step += 1
                    losses.append(update_loss)
                    next_epoch = epoch
                    next_group_index = group_index + 1
                    if next_group_index >= len(epoch_groups):
                        next_epoch = epoch + 1
                        next_group_index = 0
                    training_cursor = {
                        "step": step,
                        "next_epoch": next_epoch,
                        "next_group_index": next_group_index,
                        **resume_cfg,
                    }
                    current_cursor = dict(training_cursor)
                    rec = {
                        "step": step,
                        "epoch": epoch,
                        "group_index": group_index,
                        "loss": losses[-1],
                        "memory": probe.result(),
                    }
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if cfg.save_every_steps and step % cfg.save_every_steps == 0:
                        save_torch_training_checkpoint(suffix, opt, checkpoint_path, cfg=cfg, training=training_cursor)
                if step >= total_steps:
                    break
            final_cursor = dict(current_cursor)
            final_cursor["step"] = step
            checkpoint = save_torch_training_checkpoint(suffix, opt, checkpoint_path, cfg=cfg, training=final_cursor)
            adapter = save_torch_suffix_adapter(suffix, Path(cfg.output_dir) / "suffix_lora_adapter.pt", cfg=cfg)
        memory["phase_b"] = probe.result()
        return {
            "steps": step,
            "losses": losses,
            "adapter": str(adapter),
            "checkpoint": str(checkpoint),
            "lora_modules": n_lora,
            "contract": contract,
        }

    if mode == "phase_a":
        result_a = phase_a()
        transition = unload_phase_a_before_phase_b(unload)
        result = {"phase_a": result_a, "transition": transition}
    elif mode == "phase_b":
        result = {"phase_b": phase_b({"cache_reused": True})}
    elif mode == "all":
        result = run_two_phase_pipeline(phase_a, unload, phase_b)
    else:
        raise SuffixValidationError(f"mode inválido: {mode}")
    result.update({"memory": memory, "preflight": preflight, "data_summary": data_summary})
    return result
