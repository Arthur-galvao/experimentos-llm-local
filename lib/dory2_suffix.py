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
import resource
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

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
    cosine_lr_multiplier,
    encode_dataset,
    extract_lora_adapter_state,
    load_training_jsonl,
    split_train_val,
    verify_base_frozen_and_lora_trainable,
)

SUFFIX_LAYER_RANGE = (38, 52)
PREFIX_LAYER_RANGE = (0, 38)
CACHE_SCHEMA_VERSION = "dory2.suffix-cache.v1"
ADAPTER_SCHEMA_VERSION = "dory2.suffix-lora-adapter.v1"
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
    prefix_streaming: bool = False
    device: str = "cuda"
    hardware_profile: str = "rtx5060ti-24gb"
    vram_gb: float = 8.0
    ram_gb: float = 24.0
    strict_preflight: bool = True
    dry_run: bool = True
    allow_download: bool = False
    resume_adapter: str | None = None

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
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise SuffixValidationError("lr inválido ou min_lr fora de [0, lr]")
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


def _local_checkpoint_fingerprint(model_path: str | None) -> str | None:
    """Fingerprint leve de config/índice/shards locais para invalidar cache se pesos forem trocados."""
    if not model_path:
        return None
    root = Path(model_path).expanduser()
    if not root.exists():
        return None
    if root.is_file():
        st = root.stat()
        return stable_hash_json({"file": root.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    meta: dict[str, Any] = {"files": {}, "shards": []}
    for name in ("config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json"):
        fp = root / name
        if fp.is_file():
            meta["files"][name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    shards = sorted(root.glob("*.safetensors")) or sorted(root.glob("pytorch_model*.bin"))
    for shard in shards:
        st = shard.stat()
        meta["shards"].append({"name": shard.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    return stable_hash_json(meta)


def build_cache_identity(cfg: Dory2SuffixConfig, examples: Sequence[EncodedSFTExample]) -> dict[str, Any]:
    """Identidade completa que deve coincidir para permitir reuso da Fase A."""
    return {
        "schema": CACHE_SCHEMA_VERSION,
        "model_id": cfg.model_id,
        "model_path": str(Path(cfg.model_path).expanduser()) if cfg.model_path else None,
        "checkpoint_fingerprint": None if cfg.dry_run else _local_checkpoint_fingerprint(cfg.model_path),
        "revision": cfg.revision,
        "automodel_revision": cfg.automodel_revision,
        "num_loops": cfg.num_loops,
        "max_seq_len": cfg.max_seq_len,
        "system_prompt": cfg.system_prompt,
        "normalize_missing_think": cfg.normalize_missing_think,
        "split": cfg.split,
        "dtype": cfg.dtype,
        "prefix_streaming": bool(cfg.prefix_streaming),
        "examples_sha256": examples_fingerprint(examples),
        "num_examples": len(examples),
        "layer_ranges": {"prefix": list(PREFIX_LAYER_RANGE), "suffix": list(SUFFIX_LAYER_RANGE)},
    }


def identity_digest(identity: Mapping[str, Any]) -> str:
    return stable_hash_json(identity)


# ---------------------------------------------------------------------------
# Medição real de memória por fase
# ---------------------------------------------------------------------------


def current_rss_bytes() -> int:
    """RSS atual em Linux; fallback para pico de `resource` quando /proc não existe."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    # ru_maxrss é KiB em Linux e bytes em alguns BSDs; este ambiente alvo é Linux.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class MemoryProbe:
    """Mede pico RSS por polling leve e pico CUDA real quando torch/CUDA existem."""

    def __init__(self, phase: str, device: str = "cpu", interval_s: float = 0.02) -> None:
        self.phase = phase
        self.device = device
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ram_peak = 0
        self._ram_start = 0
        self._torch: Any = None
        self._cuda = False

    def _poll(self) -> None:
        while not self._stop.is_set():
            self._ram_peak = max(self._ram_peak, current_rss_bytes())
            time.sleep(self.interval_s)

    def __enter__(self) -> "MemoryProbe":
        self._ram_start = current_rss_bytes()
        self._ram_peak = self._ram_start
        try:
            import torch  # type: ignore

            self._torch = torch
            self._cuda = self.device.startswith("cuda") and bool(torch.cuda.is_available())
            if self._cuda:
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            self._torch = None
            self._cuda = False
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._ram_peak = max(self._ram_peak, current_rss_bytes())
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)

    def result(self) -> dict[str, Any]:
        out = {
            "phase": self.phase,
            "ram_start_bytes": self._ram_start,
            "ram_peak_bytes": self._ram_peak,
            "ram_delta_bytes": max(0, self._ram_peak - self._ram_start),
            "vram_peak_bytes": 0,
            "cuda_measured": self._cuda,
        }
        if self._cuda and self._torch is not None:
            out["vram_peak_bytes"] = int(self._torch.cuda.max_memory_allocated())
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
                logits = torch.matmul(hc, weight.t()).float()
                loss_sum = loss_sum + F.cross_entropy(logits, y, reduction="sum")
            ctx.save_for_backward(hidden_in, weight, sup_h, sup_y, valid_idx)
            ctx.chunk = chunk
            ctx.count = count
            return loss_sum / count

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any, None, None]:
            hidden_in, weight, sup_h, sup_y, valid_idx = ctx.saved_tensors
            flat_shape = (hidden_in.shape[0] * (hidden_in.shape[1] - 1), hidden_in.shape[-1])
            grad_sup = torch.zeros_like(sup_h)
            grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            for start in range(0, int(valid_idx.numel()), ctx.chunk):
                hc = sup_h[start : start + ctx.chunk]
                y = sup_y[start : start + ctx.chunk]
                logits = torch.matmul(hc, weight.t()).float()
                probs = torch.softmax(logits, dim=-1)
                rows = torch.arange(y.numel(), device=y.device)
                probs[rows, y] -= 1.0
                probs /= ctx.count
                # `weight` é BF16 no caminho real. Acumular o produto em FP32 por fatias
                # do vocabulário preserva estabilidade sem converter os 0,75 GiB do lm_head.
                grad_rows_fp32 = torch.zeros(
                    (probs.shape[0], weight.shape[1]), dtype=torch.float32, device=weight.device
                )
                vocab_chunk = 4096
                for vstart in range(0, weight.shape[0], vocab_chunk):
                    vend = min(vstart + vocab_chunk, weight.shape[0])
                    grad_rows_fp32 += torch.matmul(probs[:, vstart:vend], weight[vstart:vend].float())
                grad_sup[start : start + ctx.chunk] = grad_rows_fp32.to(grad_sup.dtype)
                if grad_weight is not None:
                    grad_weight += torch.matmul(probs.t().to(hc.dtype), hc).to(grad_weight.dtype)
            grad_flat = torch.zeros(flat_shape, dtype=grad_sup.dtype, device=grad_sup.device)
            grad_flat.index_copy_(0, valid_idx, grad_sup)
            grad_shift = grad_flat.reshape(hidden_in.shape[0], hidden_in.shape[1] - 1, hidden_in.shape[-1])
            grad_hidden = torch.zeros_like(hidden_in)
            grad_hidden[:, :-1, :] = grad_shift.to(hidden_in.dtype)
            if grad_weight is not None:
                grad_weight *= grad_output
            return grad_hidden * grad_output, grad_weight, None, None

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
        np.savez(root / name, **arrays)
        manifest_entries.append(
            {
                "task_id": str(entry["task_id"]),
                "file": name,
                "shape": list(arrays["state"].shape),
                "state_sha256": hashlib.sha256(np.ascontiguousarray(arrays["state"]).tobytes()).hexdigest(),
            }
        )
    manifest = {
        "schema": CACHE_SCHEMA_VERSION,
        "identity": dict(identity),
        "identity_sha256": identity_digest(identity),
        "format": "npz",
        "entries": manifest_entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
            state = np.asarray(entry["state"])
            digest = hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()
            if digest != item["state_sha256"] or list(state.shape) != item["shape"]:
                raise CacheMismatchError(f"arquivo de cache corrompido ou trocado: {path}")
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


def load_dory2_cpu_model(cfg: Dory2SuffixConfig) -> Any:
    """Instancia e carrega o Dory2 completo **somente em CPU**; nunca move o modelo inteiro para CUDA."""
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
    gdp_backend = "fla" if str(cfg.device).startswith("cuda") else "torch"
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch",
        rope_fusion=False,
        gated_delta_product=gdp_backend,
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
    seen: set[str] = set()
    for shard in _checkpoint_shards(root):
        if shard.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file  # type: ignore
            except ImportError as exc:
                raise RuntimeError("safetensors é obrigatório para carregar o checkpoint BF16") from exc
            part = load_file(str(shard), device="cpu")
        else:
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
            self.lora_A = nn.Linear(orig.in_features, r, bias=False, device=orig.weight.device, dtype=orig.weight.dtype)
            self.lora_B = nn.Linear(r, orig.out_features, bias=False, device=orig.weight.device, dtype=orig.weight.dtype)
            nn.init.zeros_(self.lora_B.weight)
            self.scale = float(alpha) / float(r)
            self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scale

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
            if leaf in targets and isinstance(module, nn.Linear):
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
        state[i, :n] = torch.as_tensor(entry["state"])
        labels[i, :n] = torch.as_tensor(entry["labels"], dtype=torch.long)
        mask[i, :n] = torch.as_tensor(entry["attention_mask"], dtype=torch.long)
        input_ids[i, :n] = torch.as_tensor(entry["input_ids"], dtype=torch.long)
    return {"state": state, "labels": labels, "attention_mask": mask, "input_ids": input_ids, "task_ids": [e["task_id"] for e in entries]}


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
        "target_modules": list(cfg.target_modules),
        "tensor_names": sorted(tensors),
    }
    torch.save({"tensors": tensors, "metadata": metadata}, dest)
    return dest


def load_torch_suffix_adapter(module: Any, path: str | Path, *, expected_metadata: Mapping[str, Any]) -> dict[str, Any]:
    torch = _require_torch()
    payload = torch.load(path, map_location="cpu")
    tensors, meta = payload["tensors"], payload["metadata"]
    for key, value in expected_metadata.items():
        if meta.get(key) != value:
            raise SuffixValidationError(f"adapter Torch incompatível em metadata[{key!r}]")
    current = dict(module.named_parameters())
    restored = 0
    with torch.no_grad():
        for name, tensor in tensors.items():
            if name not in current:
                raise SuffixValidationError(f"tensor LoRA ausente no módulo: {name}")
            current[name].copy_(tensor.to(device=current[name].device, dtype=current[name].dtype))
            if not torch.equal(current[name].detach().cpu(), tensor.detach().cpu()):
                raise SuffixValidationError(f"restauração não-exata do tensor LoRA: {name}")
            restored += 1
    if restored != len(tensors):
        raise SuffixValidationError("restauração incompleta do adapter LoRA")
    return meta


def torch_tensor_digest(tensor: Any) -> str:
    """SHA-256 dos bytes exatos de um tensor CPU, incluindo BF16 sem depender de NumPy."""
    torch = _require_torch()
    t = tensor.detach().cpu().contiguous()
    try:
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
    except (TypeError, RuntimeError):
        # Fallback deterministico para runtimes PyTorch sem view/NumPy de bf16.
        raw = t.to(torch.float32).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def load_torch_cache_entry(cache_root: str | Path, item: Mapping[str, Any]) -> dict[str, Any]:
    """Carrega uma entrada `.pt` sob demanda e valida shape/hash antes do uso."""
    torch = _require_torch()
    path = Path(cache_root) / str(item["file"])
    if not path.exists():
        raise CacheMismatchError(f"arquivo de cache ausente: {path}")
    payload = torch.load(path, map_location="cpu")
    state = payload["state"]
    if list(state.shape) != list(item["shape"]) or torch_tensor_digest(state) != item["state_sha256"]:
        raise CacheMismatchError(f"arquivo de cache corrompido ou trocado: {path}")
    return payload


# ---------------------------------------------------------------------------
# Orçamento/preflight e pipeline real de alto nível
# ---------------------------------------------------------------------------


def suffix_preflight(cfg: Dory2SuffixConfig, *, num_examples: int = 0, mode: str = "all") -> dict[str, Any]:
    """Orçamento explícito para os alvos de 8 GB VRAM com 24/32 GB RAM."""
    if mode not in {"all", "phase_a", "phase_b"}:
        raise SuffixValidationError(f"mode inválido no preflight: {mode}")
    bytes_per_weight = 2 if cfg.dtype == "bfloat16" else 4
    scale = bytes_per_weight / 2
    prefix_resident_gib = (0.75 + 1.63 + 2.81) * scale
    suffix_weights_gib = (1.72 + 0.75) * scale
    streaming_prefix_peak_gib = max(0.75 + 1.63, 2.81) * scale + 0.15
    phase_a_peak_gib = streaming_prefix_peak_gib if cfg.prefix_streaming else prefix_resident_gib + 0.7
    state_bytes_per_token = DORY2_ARCH["hidden_size"] * bytes_per_weight
    cache_gib = num_examples * cfg.max_seq_len * state_bytes_per_token / (1024**3)
    cache_resident_gib = cfg.micro_batch_size * cfg.max_seq_len * state_bytes_per_token / (1024**3)
    lora_params_est = 12_000_000 * (cfg.lora_r / 16) * (len(cfg.target_modules) / len(DEFAULT_TARGETS))
    optim_gib = lora_params_est * 16 / (1024**3)
    activation_gib = (14 / max(1, cfg.checkpoint_group_size or 14)) * cfg.max_seq_len * DORY2_ARCH["hidden_size"] * 8 / (1024**3)
    phase_b_peak_gib = suffix_weights_gib + optim_gib + activation_gib + 0.55
    ram_model_gib = DORY2_BF16_WEIGHT_GIB * scale
    fits_a = phase_a_peak_gib < cfg.vram_gb - 0.45
    fits_b = phase_b_peak_gib < cfg.vram_gb - 0.45
    # O cache completo fica em SSD; somente o microbatch corrente é materializado na RAM.
    required_ram_gib = ram_model_gib + cache_resident_gib + 4.0
    fits_ram = required_ram_gib < cfg.ram_gb
    hardware_targets = {
        name: {
            **profile,
            "fits_vram_estimates": fits_a and fits_b,
            "fits_ram_cache": required_ram_gib < float(profile["ram_gb"]),
            "ram_headroom_gib": round(float(profile["ram_gb"]) - required_ram_gib, 3),
        }
        for name, profile in HARDWARE_PROFILES.items()
    }
    check_a = mode in {"all", "phase_a"}
    check_b = mode in {"all", "phase_b"}
    warnings = []
    if check_a and not fits_a:
        warnings.append(f"Fase A estimada em {phase_a_peak_gib:.2f} GiB; ative prefix_streaming ou reduza max_seq_len")
    if check_b and not fits_b:
        warnings.append(f"Fase B estimada em {phase_b_peak_gib:.2f} GiB; reduza max_seq_len/rank/checkpoint_group_size")
    if not fits_ram:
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
        "phase_b_estimated_vram_gib": round(phase_b_peak_gib, 3),
        "cache_estimated_gib": round(cache_gib, 3),
        "cache_ssd_estimated_gib": round(cache_gib, 3),
        "cache_ram_microbatch_estimated_gib": round(cache_resident_gib, 3),
        "cpu_resident_model_gib": round(ram_model_gib, 3),
        "required_ram_estimate_gib": round(required_ram_gib, 3),
        "hardware_profile": cfg.hardware_profile,
        "configured_memory_gb": {"vram": cfg.vram_gb, "ram": cfg.ram_gb},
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
    return examples, {"records": stats, "encoding": enc_summary, "train": len(train), "val": len(val)}


def build_dry_run_plan(cfg: Dory2SuffixConfig) -> dict[str, Any]:
    cfg.validate()
    examples: list[EncodedSFTExample] = []
    data_summary: dict[str, Any] = {}
    if cfg.data_path and Path(cfg.data_path).exists():
        examples, data_summary = encode_suffix_dataset(cfg)
    identity = build_cache_identity(cfg, examples) if examples else None
    return {
        "mode": "dry_run",
        "architecture_contract": {
            "prefix": "embed_tokens + layers[0:38] + loop_conditioner/loop_seam/state_update sob no_grad",
            "suffix": "layers[38:52] + norm_f + lm_head; LoRA somente em lineares de layers[38:52]",
            "output_condition": "conds[num_loops] (linha de progresso 1 do loop_conditioner)",
            "causal_loss": "hidden[..., :-1, :] contra labels[..., 1:], ignore_index=-100",
            "position_ids": "não usado pelo Dory2 (sem RoPE); alinhamento por attention_mask/document_ids/stream",
        },
        "cache_identity_sha256": identity_digest(identity) if identity else None,
        "preflight": suffix_preflight(cfg, num_examples=len(examples)) if examples else None,
        "data_summary": data_summary,
        "real_lan_commands": {
            "phase_a": "python -m scripts.dory2_suffix --mode phase_a --execute --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
            "phase_b": "python -m scripts.dory2_suffix --mode phase_b --execute --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
            "all": "python -m scripts.dory2_suffix --mode all --execute --data <train.jsonl> --model-path /lan/models/Dory2-BF16",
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
    """Interface limpa para futuro Dr. GRPO: logprobs do sufixo sobre `state` cacheado.

    Contrato previsto: `suffix_module(state, attention_mask, cond)` produz hidden do
    sufixo; o retorno são log-probabilities dos tokens supervisionados com o mesmo shift
    causal da SFT. A implementação Torch final reutilizará exatamente este ponto de
    integração, sem reexecutar o prefixo para `pi_ref`/`pi_old`.
    """
    hidden = suffix_module(state_batch, attention_mask, cond)
    lm_weight = suffix_module.lm_head.weight if hasattr(suffix_module, "lm_head") else suffix_module["lm_head_weight"]
    if hasattr(hidden, "new_zeros"):
        import torch  # type: ignore

        flat_h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        flat_y = labels[..., 1:].reshape(-1)
        valid = flat_y != IGNORE_INDEX
        out = torch.zeros_like(flat_y, dtype=torch.float32)
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        vals = []
        for start in range(0, int(idx.numel()), chunk_size):
            part = idx[start : start + chunk_size]
            logits = torch.matmul(flat_h.index_select(0, part), lm_weight.t()).float()
            vals.append(torch.log_softmax(logits, dim=-1).gather(1, flat_y.index_select(0, part).unsqueeze(1)).squeeze(1))
        if vals:
            out[idx] = torch.cat(vals)
        return out.reshape(labels.shape[0], labels.shape[1] - 1)
    raise TypeError("suffix_logprobs_interface espera tensores Torch no backend real")


def run_real_suffix_pipeline(cfg: Dory2SuffixConfig, *, mode: str = "all") -> dict[str, Any]:
    """Pipeline real LAN. É propositalmente explícito e falha cedo sem dependências/pesos locais."""
    cfg.validate()
    if cfg.dry_run:
        return build_dry_run_plan(cfg)
    torch = _require_torch()
    tokenizer = load_real_tokenizer(cfg)
    examples, data_summary = encode_suffix_dataset(cfg, tokenizer=tokenizer)
    if not examples:
        raise SuffixValidationError(f"nenhum exemplo selecionado para split={cfg.split!r}")
    identity = build_cache_identity(cfg, examples)
    preflight = suffix_preflight(cfg, num_examples=len(examples), mode=mode)
    model = load_dory2_cpu_model(cfg)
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
                    if isinstance(prev_manifest, dict) and prev_manifest.get("schema") == CACHE_SCHEMA_VERSION:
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
                    torch.save(payload, entries_dir / fname)
                    digest = torch_tensor_digest(payload["state"])
                    entries_meta.append({"task_id": ex.task_id, "file": rel_path, "shape": list(payload["state"].shape), "state_sha256": digest})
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
            move_suffix_to_device(model, cfg.device)
            n_lora = apply_lora_to_suffix(
                model, target_modules=cfg.target_modules, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
            )
            # Wrapper criado após o patching para refletir exatamente os módulos LoRA substituídos.
            suffix = TorchSuffixOnlyModule(model, checkpoint_group_size=cfg.checkpoint_group_size)
            suffix.train()
            if cfg.resume_adapter:
                load_torch_suffix_adapter(
                    suffix,
                    cfg.resume_adapter,
                    expected_metadata={
                        "schema": ADAPTER_SCHEMA_VERSION,
                        "layer_range": list(SUFFIX_LAYER_RANGE),
                        "num_loops": cfg.num_loops,
                        "model_id": cfg.model_id,
                        "revision": cfg.revision,
                        "r": cfg.lora_r,
                        "alpha": cfg.lora_alpha,
                        "target_modules": list(cfg.target_modules),
                    },
                )
            contract = verify_base_frozen_and_lora_trainable(suffix)
            opt = torch.optim.AdamW(
                [p for p in suffix.parameters() if p.requires_grad],
                lr=cfg.lr,
                betas=(0.9, 0.95),
                weight_decay=cfg.weight_decay,
            )
            cache_root = Path(cfg.cache_dir)
            manifest = read_validated_cache_manifest(cache_root, identity)
            cache_items = list(manifest["entries"])
            if not cache_items:
                raise SuffixValidationError("cache de Fase A não contém entradas para treino")
            epoch_micros = [
                cache_items[i : i + cfg.micro_batch_size]
                for i in range(0, len(cache_items), cfg.micro_batch_size)
            ]
            epoch_groups = [
                epoch_micros[i : i + cfg.grad_accum_steps]
                for i in range(0, len(epoch_micros), cfg.grad_accum_steps)
            ]
            updates_per_epoch = len(epoch_groups)
            planned_steps = cfg.epochs * updates_per_epoch
            total_steps = min(cfg.max_steps, planned_steps) if cfg.max_steps is not None else planned_steps
            metrics_path = Path(cfg.output_dir) / "metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            step = 0
            losses: list[float] = []
            for _epoch in range(cfg.epochs):
                for group_micros in epoch_groups:
                    if step >= total_steps:
                        break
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
                    losses.append(update_loss)
                    rec = {"step": step + 1, "loss": losses[-1], "memory": probe.result()}
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    step += 1
                if step >= total_steps:
                    break
            adapter = save_torch_suffix_adapter(suffix, Path(cfg.output_dir) / "suffix_lora_adapter.pt", cfg=cfg)
        memory["phase_b"] = probe.result()
        return {"steps": step, "losses": losses, "adapter": str(adapter), "lora_modules": n_lora, "contract": contract}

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
