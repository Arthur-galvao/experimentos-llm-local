"""Offline analytical memory budgets for Dory2.0-4B on 8 GiB VRAM lan-house PCs.

The constants are pinned to the official checkpoint metadata:
`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`
and to `NVIDIA-NeMo/Automodel@5ce6040c0b56a48999b97042c4f4cc0f5de63b41`.

Every result is an analytical lower bound plus explicit, unmeasured overheads.  It is not a
GPU measurement and must not be read as a promise that a configuration will run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

GIB = 1024.0**3
MIB = 1024.0**2

HF_MODEL_SOURCE = (
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@"
    "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
)
NEMO_SOURCE = "NVIDIA-NeMo/Automodel@5ce6040c0b56a48999b97042c4f4cc0f5de63b41"
SAFETENSORS_INDEX_TOTAL_BYTES = 8_232_405_632

# Official config.json values at the pinned checkpoint revision.
VOCAB_SIZE = 131_072
HIDDEN_SIZE = 3_072
INTERMEDIATE_SIZE = 12_288
NUM_HIDDEN_LAYERS = 52
N_INPUT_LAYERS = 14
N_RECURRENT_LAYERS = 24
N_OUTPUT_LAYERS = 14
MAX_LOOPS = 4
NUM_ATTENTION_HEADS = 24
NUM_KEY_VALUE_HEADS = 8
HEAD_DIM = 128
LINEAR_NUM_VALUE_HEADS = 96
LINEAR_VALUE_HEAD_DIM = 32
LINEAR_NUM_KEY_HEADS = 8
LINEAR_KEY_HEAD_DIM = 64
LINEAR_CONV_KERNEL_DIM = 4
LINEAR_NUM_HOUSEHOLDER = 3
LOOP_CONDITIONING_HIDDEN_SIZE = 256
LOOP_ADAPTER_RANK = 256
LOOP_INPUT_MIXING = True

# Exact layer_types order from config.json.  Counts per segment are:
# input: 6 GDP / 2 attention / 6 MLP; recurrent loop: 11 / 3 / 10; output: 6 / 1 / 7.
LAYER_TYPES = (
    # índices 0-6
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # índices 7-13
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # índices 14-20
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # índices 21-27
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # índices 28-34
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # índices 35-41
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
    # índices 42-51
    "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
    "mlp", "linear_attention", "mlp",
)

VALID_LOOPS = (1, 2, 3, 4)
VALID_KV_MODES = ("per_loop", "last_loop")
# ggml block sizes: q8_0 stores 32 int8 values plus one fp16 scale; q4_0 stores 16 packed
# bytes plus one fp16 scale per 32 values.  Allocator/metadata slack is not included here.
CACHE_TYPE_BYTES_PER_ELEMENT = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}
VALID_CACHE_TYPES = tuple(CACHE_TYPE_BYTES_PER_ELEMENT)

FULL_ATTN_INPUT = 2
FULL_ATTN_RECURRENT = 3
FULL_ATTN_OUTPUT = 1
GDP_INPUT = 6
GDP_RECURRENT = 11
GDP_OUTPUT = 6

VALUE_WIDTH = LINEAR_NUM_VALUE_HEADS * LINEAR_VALUE_HEAD_DIM
KEY_WIDTH = LINEAR_NUM_KEY_HEADS * LINEAR_KEY_HEAD_DIM
CONV_CHANNELS = (
    LINEAR_NUM_HOUSEHOLDER * VALUE_WIDTH
    + (LINEAR_NUM_HOUSEHOLDER + 1) * KEY_WIDTH
)

# Em shan18/llama.cpp@c7a20095 (src/llama-model.cpp:3528-3529), tanto recurrent_type_k (conv_state)
# quanto recurrent_type_v (ssm_state) são alocados em GGML_TYPE_F32 (4 bytes/elemento).
GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE = (
    LINEAR_NUM_VALUE_HEADS * LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM * 4
)
GDP_CONV_STATE_BYTES_PER_SEQUENCE = CONV_CHANNELS * (LINEAR_CONV_KERNEL_DIM - 1) * 4
MAX_GPU_LAYERS = NUM_HIDDEN_LAYERS + 1  # 52 camadas decoder + 1 unidade para lm_head (dev_output)

MACHINE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx4060-32gb": {
        "label": "RTX 4060 8 GiB VRAM / 32 GiB RAM",
        "gpu_name": "RTX 4060 8 GB",
        "vram_gb": 8.0,
        "ram_gb": 32.0,
        "gpu_os_slack_gib": 0.75,
        "ram_os_slack_gib": 4.0,
    },
    "rtx5060ti-24gb": {
        "label": "RTX 5060 Ti 8 GiB VRAM / 24 GiB RAM",
        "gpu_name": "RTX 5060 Ti 8 GB",
        "vram_gb": 8.0,
        "ram_gb": 24.0,
        "gpu_os_slack_gib": 0.75,
        "ram_os_slack_gib": 3.0,
    },
}

LORA_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "gdp": ("q_proj", "k_proj", "v_proj", "z_proj", "out_proj", "a_proj", "b_proj"),
    "mlp": ("up_proj", "down_proj"),
    "attn_gdp_mlp": (
        "q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj", "up_proj", "down_proj"
    ),
    "all_mixers": (
        "q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj", "a_proj", "b_proj",
        "up_proj", "down_proj"
    ),
}

TRAINING_BASE_PRECISIONS = {
    "bf16": 2.0,
    "hypothetical_int8": 1.0,
    "hypothetical_int4": 0.5,
}


def gib(num_bytes: float) -> float:
    return float(num_bytes) / GIB


def mib_bytes(mebibytes: float) -> int:
    return int(round(mebibytes * MIB))


def gib_bytes(gibibytes: float) -> int:
    return int(round(gibibytes * GIB))


def component(name: str, num_bytes: float, location: str, basis: str, note: str = "") -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "bytes": int(round(num_bytes)),
        "gib": round(gib(num_bytes), 4),
        "location": location,
        "basis": basis,
    }
    if note:
        row["note"] = note
    return row


def attention_mixer_params() -> int:
    q_width = NUM_ATTENTION_HEADS * HEAD_DIM
    kv_width = NUM_KEY_VALUE_HEADS * HEAD_DIM
    return HIDDEN_SIZE * q_width + 2 * HIDDEN_SIZE * kv_width + q_width * HIDDEN_SIZE


def mlp_mixer_params() -> int:
    return 2 * HIDDEN_SIZE * INTERMEDIATE_SIZE


def gdp_mixer_params() -> int:
    m = LINEAR_NUM_HOUSEHOLDER
    projection_params = (
        HIDDEN_SIZE * VALUE_WIDTH
        + HIDDEN_SIZE * m * VALUE_WIDTH
        + HIDDEN_SIZE * m * KEY_WIDTH
        + HIDDEN_SIZE * KEY_WIDTH
        + HIDDEN_SIZE * m * LINEAR_NUM_VALUE_HEADS
        + HIDDEN_SIZE * LINEAR_NUM_VALUE_HEADS
        + VALUE_WIDTH * HIDDEN_SIZE
    )
    small_params = (
        CONV_CHANNELS * LINEAR_CONV_KERNEL_DIM
        + LINEAR_NUM_VALUE_HEADS
        + LINEAR_NUM_VALUE_HEADS
        + VALUE_WIDTH
    )
    return projection_params + small_params


def loop_conditioning_params_per_layer() -> int:
    h = HIDDEN_SIZE
    cond = LOOP_CONDITIONING_HIDDEN_SIZE
    rank = LOOP_ADAPTER_RANK
    dense_heads = 3 * (cond * h + h)
    adapter_gate = cond * rank + rank
    adapter_projections = 2 * h * rank
    return dense_heads + adapter_gate + adapter_projections


def loop_global_params() -> dict[str, int]:
    h = HIDDEN_SIZE
    cond = LOOP_CONDITIONING_HIDDEN_SIZE
    conditioner = (2 * cond * cond + cond) + (cond * cond + cond)
    seam_norm = h
    seam_heads = 4 * (cond * h + h) if LOOP_INPUT_MIXING else 3 * (cond * h + h)
    state_update = h * h + h + h
    final_norm = h
    return {
        "loop_conditioner": conditioner,
        "loop_seam": seam_norm + seam_heads,
        "state_update": state_update,
        "final_norm": final_norm,
    }


def weight_inventory() -> dict[str, Any]:
    """Exact BF16 parameter-byte decomposition tied to model.safetensors.index.json.

    The decomposition is dimensionally derived from the pinned config and NeMo modules.  Its
    `total_bytes` must equal the pinned index total exactly; the test suite guards that identity.
    """
    mixer_params = {
        "full_attention": attention_mixer_params(),
        "mlp": mlp_mixer_params(),
        "linear_attention": gdp_mixer_params(),
    }
    layers = []
    total_layer_params = 0
    for index, layer_type in enumerate(LAYER_TYPES):
        params = mixer_params[layer_type] + HIDDEN_SIZE
        conditioned = index >= N_INPUT_LAYERS
        if conditioned:
            params += loop_conditioning_params_per_layer()
        total_layer_params += params
        layers.append(
            {
                "index": index,
                "segment": (
                    "input" if index < N_INPUT_LAYERS else
                    "recurrent" if index < N_INPUT_LAYERS + N_RECURRENT_LAYERS else "output"
                ),
                "layer_type": layer_type,
                "params": params,
                "bf16_bytes": params * 2,
                "loop_conditioned": conditioned,
            }
        )
    globals_params = loop_global_params()
    embedding_params = VOCAB_SIZE * HIDDEN_SIZE
    lm_head_params = VOCAB_SIZE * HIDDEN_SIZE
    total_params = embedding_params + lm_head_params + total_layer_params + sum(globals_params.values())
    return {
        "layers": layers,
        "embedding_params": embedding_params,
        "lm_head_params": lm_head_params,
        "global_params": globals_params,
        "total_params": total_params,
        "total_bytes": total_params * 2,
        "safetensors_index_total_bytes": SAFETENSORS_INDEX_TOTAL_BYTES,
    }


WEIGHT_INVENTORY = weight_inventory()


def effective_layers(num_loops: int) -> int:
    if num_loops not in VALID_LOOPS:
        raise ValueError(f"num_loops deve estar em {VALID_LOOPS}, recebido {num_loops!r}")
    return N_INPUT_LAYERS + N_RECURRENT_LAYERS * num_loops + N_OUTPUT_LAYERS


def full_attention_slots(num_loops: int, kv_mode: str) -> int:
    if num_loops not in VALID_LOOPS:
        raise ValueError(f"num_loops deve estar em {VALID_LOOPS}")
    if kv_mode not in VALID_KV_MODES:
        raise ValueError(f"kv_mode deve ser per_loop ou last_loop, recebido {kv_mode!r}")
    recurrent_multiplier = num_loops if kv_mode == "per_loop" else 1
    return FULL_ATTN_INPUT + FULL_ATTN_OUTPUT + FULL_ATTN_RECURRENT * recurrent_multiplier


def gdp_state_slots(num_loops: int, kv_mode: str) -> int:
    if num_loops not in VALID_LOOPS:
        raise ValueError(f"num_loops deve estar em {VALID_LOOPS}")
    if kv_mode not in VALID_KV_MODES:
        raise ValueError(f"kv_mode deve ser per_loop ou last_loop, recebido {kv_mode!r}")
    # Em llama.cpp (src/models/dory2.cpp:75), apenas o KV de atenção completa é compartilhado
    # em last_loop; estados GDP e histórico de convolução permanecem por loop em ambos os modos.
    return GDP_INPUT + GDP_OUTPUT + GDP_RECURRENT * num_loops


def _validate_non_negative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} deve ser finito e >= 0")


def _validate_positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} deve ser finito e > 0")


def llama_gpu_layer_start(n_gpu_layers: int) -> int:
    """Índice físico inicial na GPU segundo llama.cpp (limitado a 0..52)."""
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or not 0 <= n_gpu_layers <= MAX_GPU_LAYERS:
        raise ValueError(f"n_gpu_layers deve estar em 0..{MAX_GPU_LAYERS}")
    return min(max(NUM_HIDDEN_LAYERS + 1 - n_gpu_layers, 0), NUM_HIDDEN_LAYERS)


def cache_slot_placement(num_loops: int, kv_mode: str, n_gpu_layers: int) -> dict[str, int]:
    """Hipótese de placement por camada física para slots de KV/estado.

    Camadas recorrentes repetidas K vezes são associadas à mesma entrada física da pilha de 52
    camadas.  Segue ``i_gpu_start = max(53 - n_gpu_layers, 0)`` de ``shan18/llama.cpp@c7a20095``
    (``src/llama-model.cpp:1926-1952``), onde ``lm_head`` consome a unidade ``+1``.
    """
    if num_loops not in VALID_LOOPS:
        raise ValueError(f"num_loops deve estar em {VALID_LOOPS}")
    if kv_mode not in VALID_KV_MODES:
        raise ValueError(f"kv_mode deve ser per_loop ou last_loop, recebido {kv_mode!r}")
    first_gpu_layer = llama_gpu_layer_start(n_gpu_layers)
    attn_recurrent_multiplier = num_loops if kv_mode == "per_loop" else 1
    result = {
        "full_attention_gpu": 0,
        "full_attention_host": 0,
        "gdp_gpu": 0,
        "gdp_host": 0,
    }
    for index, layer_type in enumerate(LAYER_TYPES):
        if layer_type == "mlp":
            continue
        is_recurrent = N_INPUT_LAYERS <= index < N_INPUT_LAYERS + N_RECURRENT_LAYERS
        if layer_type == "full_attention":
            count = attn_recurrent_multiplier if is_recurrent else 1
        else:
            count = num_loops if is_recurrent else 1
        location = "gpu" if index >= first_gpu_layer else "host"
        key = f"{'full_attention' if layer_type == 'full_attention' else 'gdp'}_{location}"
        result[key] += count
    return result


def estimate_lora_trainable_params(lora_r: int, target_preset: str = "attn_gdp_mlp") -> int:
    if lora_r < 1:
        raise ValueError("lora_r deve ser >= 1")
    if target_preset not in LORA_TARGET_PRESETS:
        raise ValueError(f"target_preset desconhecido: {target_preset!r}")
    targets = set(LORA_TARGET_PRESETS[target_preset])
    r = lora_r
    h = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    q_width = NUM_ATTENTION_HEADS * HEAD_DIM
    kv_width = NUM_KEY_VALUE_HEADS * HEAD_DIM
    value_width = VALUE_WIDTH
    key_width = KEY_WIDTH
    m = LINEAR_NUM_HOUSEHOLDER
    n_attn = LAYER_TYPES.count("full_attention")
    n_gdp = LAYER_TYPES.count("linear_attention")
    n_mlp = LAYER_TYPES.count("mlp")

    total = 0
    if "q_proj" in targets:
        total += n_attn * r * (h + q_width) + n_gdp * r * (h + key_width)
    if "k_proj" in targets:
        total += n_attn * r * (h + kv_width) + n_gdp * r * (h + m * key_width)
    if "v_proj" in targets:
        total += n_attn * r * (h + kv_width) + n_gdp * r * (h + m * value_width)
    if "o_proj" in targets:
        total += n_attn * r * (q_width + h)
    if "z_proj" in targets:
        total += n_gdp * r * (h + value_width)
    if "out_proj" in targets:
        total += n_gdp * r * (value_width + h)
    if "a_proj" in targets:
        total += n_gdp * r * (h + LINEAR_NUM_VALUE_HEADS)
    if "b_proj" in targets:
        total += n_gdp * r * (h + m * LINEAR_NUM_VALUE_HEADS)
    if "up_proj" in targets:
        total += n_mlp * r * (h + inter)
    if "down_proj" in targets:
        total += n_mlp * r * (inter + h)
    return total


@dataclass(frozen=True)
class InferenceInputs:
    machine: str = "rtx4060-32gb"
    num_loops: int = 2
    ctx: int = 4096
    kv_mode: str = "last_loop"
    cache_type: str = "f16"
    n_gpu_layers: int = 28
    parallel_sequences: int = 1
    embedding_on_gpu: bool = False
    lm_head_on_gpu: bool | None = None
    loop_modules_on_gpu: bool | None = None
    compute_buffer_mib: float = 512.0
    gpu_runtime_overhead_mib: float = 384.0
    host_process_overhead_mib: float = 512.0
    gguf_container_overhead_mib: float = 64.0
    gpu_os_slack_gib: float | None = None
    ram_os_slack_gib: float | None = None
    vram_gb: float | None = None
    ram_gb: float | None = None

    def validate(self) -> None:
        if self.machine not in MACHINE_PROFILES and self.machine != "custom":
            raise ValueError(f"machine desconhecida: {self.machine!r}")
        if isinstance(self.num_loops, bool) or self.num_loops not in VALID_LOOPS:
            raise ValueError(f"num_loops deve estar em {VALID_LOOPS}")
        if isinstance(self.ctx, bool) or not 1 <= self.ctx <= 262_144:
            raise ValueError("ctx deve estar em 1..262144")
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"kv_mode deve ser um de {VALID_KV_MODES}")
        if self.cache_type not in VALID_CACHE_TYPES:
            raise ValueError(f"cache_type deve ser um de {VALID_CACHE_TYPES}")
        llama_gpu_layer_start(self.n_gpu_layers)
        if isinstance(self.parallel_sequences, bool) or self.parallel_sequences < 1:
            raise ValueError("parallel_sequences deve ser >= 1")
        for name, val in (
            ("compute_buffer_mib", self.compute_buffer_mib),
            ("gpu_runtime_overhead_mib", self.gpu_runtime_overhead_mib),
            ("host_process_overhead_mib", self.host_process_overhead_mib),
            ("gguf_container_overhead_mib", self.gguf_container_overhead_mib),
        ):
            _validate_non_negative(val, name)
        if self.gpu_os_slack_gib is not None:
            _validate_non_negative(self.gpu_os_slack_gib, "gpu_os_slack_gib")
        if self.ram_os_slack_gib is not None:
            _validate_non_negative(self.ram_os_slack_gib, "ram_os_slack_gib")
        if self.vram_gb is not None:
            _validate_positive(self.vram_gb, "vram_gb")
        if self.ram_gb is not None:
            _validate_positive(self.ram_gb, "ram_gb")


@dataclass(frozen=True)
class TrainingInputs:
    machine: str = "rtx4060-32gb"
    num_loops: int = 2
    max_seq_len: int = 1024
    micro_batch_size: int = 1
    checkpoint_group_size: int = 4
    checkpoint_free_layers: int = 0
    lora_r: int = 16
    lora_target_preset: str = "attn_gdp_mlp"
    base_precision: str = "bf16"
    base_offload_ratio: float = 0.0
    optimizer_offload_ratio: float = 0.0
    fragmentation_ratio: float = 0.15
    cuda_runtime_overhead_mib: float = 768.0
    host_process_overhead_mib: float = 1024.0
    gpu_os_slack_gib: float | None = None
    ram_os_slack_gib: float | None = None
    vram_gb: float | None = None
    ram_gb: float | None = None

    def validate(self) -> None:
        if self.machine not in MACHINE_PROFILES and self.machine != "custom":
            raise ValueError(f"machine desconhecida: {self.machine!r}")
        if self.num_loops not in VALID_LOOPS:
            raise ValueError(f"num_loops deve estar em {VALID_LOOPS}")
        if self.max_seq_len < 1 or self.micro_batch_size < 1:
            raise ValueError("max_seq_len e micro_batch_size devem ser >= 1")
        if self.checkpoint_group_size < 0 or self.checkpoint_free_layers < 0:
            raise ValueError("checkpoint_group_size/free_layers devem ser >= 0")
        if self.base_precision not in TRAINING_BASE_PRECISIONS:
            raise ValueError(f"base_precision deve ser uma de {tuple(TRAINING_BASE_PRECISIONS)}")
        for name, ratio in (
            ("base_offload_ratio", self.base_offload_ratio),
            ("optimizer_offload_ratio", self.optimizer_offload_ratio),
            ("fragmentation_ratio", self.fragmentation_ratio),
        ):
            if isinstance(ratio, bool) or not math.isfinite(float(ratio)) or not 0.0 <= ratio <= 1.0:
                raise ValueError(f"{name} deve estar em [0, 1]")
        _validate_non_negative(self.cuda_runtime_overhead_mib, "cuda_runtime_overhead_mib")
        _validate_non_negative(self.host_process_overhead_mib, "host_process_overhead_mib")
        if self.gpu_os_slack_gib is not None:
            _validate_non_negative(self.gpu_os_slack_gib, "gpu_os_slack_gib")
        if self.ram_os_slack_gib is not None:
            _validate_non_negative(self.ram_os_slack_gib, "ram_os_slack_gib")
        if self.vram_gb is not None:
            _validate_positive(self.vram_gb, "vram_gb")
        if self.ram_gb is not None:
            _validate_positive(self.ram_gb, "ram_gb")
        estimate_lora_trainable_params(self.lora_r, self.lora_target_preset)


def machine_values(inputs: InferenceInputs | TrainingInputs) -> dict[str, float | str]:
    profile = MACHINE_PROFILES.get(inputs.machine, {})
    vram = inputs.vram_gb if inputs.vram_gb is not None else float(profile.get("vram_gb", 8.0))
    ram = inputs.ram_gb if inputs.ram_gb is not None else float(profile.get("ram_gb", 32.0))
    gpu_slack = inputs.gpu_os_slack_gib
    ram_slack = inputs.ram_os_slack_gib
    if gpu_slack is None:
        gpu_slack = float(profile.get("gpu_os_slack_gib", 0.75))
    if ram_slack is None:
        ram_slack = float(profile.get("ram_os_slack_gib", 4.0))
    return {
        "label": str(profile.get("label", "custom")),
        "vram_gb": vram,
        "ram_gb": ram,
        "gpu_os_slack_gib": gpu_slack,
        "ram_os_slack_gib": ram_slack,
    }


def common_sources() -> dict[str, str]:
    return {
        "hf_model": HF_MODEL_SOURCE,
        "nemo_automodel": NEMO_SOURCE,
        "safetensors_index": (
            f"{HF_MODEL_SOURCE}/model.safetensors.index.json; "
            f"total_size={SAFETENSORS_INDEX_TOTAL_BYTES} bytes"
        ),
    }


def estimate_inference(inputs: InferenceInputs) -> dict[str, Any]:
    inputs.validate()
    machine = machine_values(inputs)
    layers = WEIGHT_INVENTORY["layers"]
    first_gpu_layer = llama_gpu_layer_start(inputs.n_gpu_layers)
    host_layer_bytes = sum(row["bf16_bytes"] for row in layers[:first_gpu_layer])
    gpu_layer_bytes = sum(row["bf16_bytes"] for row in layers[first_gpu_layer:])
    embedding_bytes = WEIGHT_INVENTORY["embedding_params"] * 2
    lm_head_bytes = WEIGHT_INVENTORY["lm_head_params"] * 2
    global_bytes = sum(WEIGHT_INVENTORY["global_params"].values()) * 2
    lm_head_on_gpu = (inputs.n_gpu_layers >= 1) if inputs.lm_head_on_gpu is None else inputs.lm_head_on_gpu
    loop_modules_on_gpu = (inputs.n_gpu_layers >= 1) if inputs.loop_modules_on_gpu is None else inputs.loop_modules_on_gpu

    components = [
        component(
            "decoder_layers_on_gpu",
            gpu_layer_bytes,
            "gpu",
            "analytical_lower_bound",
            "camadas físicas [max(53 - n_gpu_layers, 0) .. 51] (convenção llama.cpp -ngl; lm_head usa a unidade +1)",
        ),
        component(
            "decoder_layers_on_host",
            host_layer_bytes,
            "host",
            "analytical_lower_bound",
            "camadas restantes por offload parcial; não duplica o arquivo GGUF mmapado",
        ),
        component(
            "embedding",
            embedding_bytes,
            "gpu" if inputs.embedding_on_gpu else "host",
            "explicit_placement_hypothesis",
            "tok_embd (dev_input) permanece na CPU por padrão em llama.cpp (src/llama-model.cpp:1942)",
        ),
        component(
            "lm_head",
            lm_head_bytes,
            "gpu" if lm_head_on_gpu else "host",
            "explicit_placement_hypothesis",
            "dev_output consome a unidade +1 de -ngl em llama.cpp (GPU por padrão quando n_gpu_layers >= 1)",
        ),
        component(
            "loop_conditioning_and_final_norm",
            global_bytes,
            "gpu" if loop_modules_on_gpu else "host",
            "explicit_placement_hypothesis",
        ),
    ]

    cache_bytes_per_element = CACHE_TYPE_BYTES_PER_ELEMENT[inputs.cache_type]
    kv_slots = full_attention_slots(inputs.num_loops, inputs.kv_mode)
    gdp_slots = gdp_state_slots(inputs.num_loops, inputs.kv_mode)
    placement = cache_slot_placement(inputs.num_loops, inputs.kv_mode, inputs.n_gpu_layers)
    kv_bytes_per_slot = (
        inputs.ctx
        * inputs.parallel_sequences
        * 2
        * NUM_KEY_VALUE_HEADS
        * HEAD_DIM
        * cache_bytes_per_element
    )
    recurrent_bytes_per_slot = inputs.parallel_sequences * GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE
    conv_bytes_per_slot = inputs.parallel_sequences * GDP_CONV_STATE_BYTES_PER_SEQUENCE

    for location in ("gpu", "host"):
        placed_kv_slots = placement[f"full_attention_{location}"]
        placed_gdp_slots = placement[f"gdp_{location}"]
        components.extend(
            [
                component(
                    f"full_attention_kv_cache_{location}",
                    placed_kv_slots * kv_bytes_per_slot,
                    location,
                    "explicit_backend_placement_hypothesis",
                    f"{placed_kv_slots} de {kv_slots} slots; packing q8_0/q4_0 por bloco ggml",
                ),
                component(
                    f"gdp_recurrent_states_{location}",
                    placed_gdp_slots * recurrent_bytes_per_slot,
                    location,
                    "explicit_backend_placement_hypothesis",
                    f"{placed_gdp_slots} de {gdp_slots} slots FP32 [value_heads,key_dim,value_dim]",
                ),
                component(
                    f"gdp_convolution_history_{location}",
                    placed_gdp_slots * conv_bytes_per_slot,
                    location,
                    "explicit_dtype_and_placement_hypothesis",
                    "histórico causal de 3 taps em FP32 no llama.cpp (src/llama-model.cpp:3528-3529)",
                ),
            ]
        )

    components.extend(
        [
            component(
                "llama_compute_buffer",
                mib_bytes(inputs.compute_buffer_mib),
                "gpu",
                "configurable_overhead_hypothesis",
                "depende de batch/ubatch/ctx/kernels; não é medição",
            ),
            component(
                "gpu_runtime_overhead",
                mib_bytes(inputs.gpu_runtime_overhead_mib),
                "gpu",
                "configurable_overhead_hypothesis",
            ),
            component(
                "gpu_os_and_display_slack",
                gib_bytes(float(machine["gpu_os_slack_gib"])),
                "gpu",
                "reserved_budget_slack",
            ),
            component(
                "host_process_overhead",
                mib_bytes(inputs.host_process_overhead_mib),
                "host",
                "configurable_overhead_hypothesis",
            ),
            component(
                "host_os_slack",
                gib_bytes(float(machine["ram_os_slack_gib"])),
                "host",
                "reserved_budget_slack",
            ),
            component(
                "gguf_container_and_alignment",
                mib_bytes(inputs.gguf_container_overhead_mib),
                "host",
                "configurable_overhead_hypothesis",
                "payload tensorial usa o total BF16 exato do índice; metadados GGUF são estimados separadamente",
            ),
        ]
    )

    gpu_required = sum(row["bytes"] for row in components if row["location"] == "gpu")
    host_required = sum(row["bytes"] for row in components if row["location"] == "host")
    gpu_budget = gib_bytes(float(machine["vram_gb"]))
    host_budget = gib_bytes(float(machine["ram_gb"]))
    exceeds = gpu_required > gpu_budget or host_required > host_budget
    status = "infeasible_lower_bound" if exceeds else "unverified_hypothesis_requires_gpu_measurement"

    host_decoder_layers = min(first_gpu_layer, NUM_HIDDEN_LAYERS)
    gpu_decoder_layers = NUM_HIDDEN_LAYERS - host_decoder_layers

    return {
        "schema_version": "dory2_budget.v1",
        "kind": "inference_gguf",
        "status": status,
        "status_meaning": (
            "lower bound analítico já excede orçamento" if exceeds else
            "estimativa dentro do orçamento apenas sob hipóteses; exige medição real em GPU antes de uso"
        ),
        "machine": machine,
        "inputs": inputs.__dict__,
        "sources": common_sources(),
        "components": components,
        "totals": {
            "gpu_required_gib": round(gib(gpu_required), 4),
            "gpu_budget_gib": float(machine["vram_gb"]),
            "gpu_margin_gib": round(gib(gpu_budget - gpu_required), 4),
            "host_required_gib": round(gib(host_required), 4),
            "host_budget_gib": float(machine["ram_gb"]),
            "host_margin_gib": round(gib(host_budget - host_required), 4),
            "weight_payload_total_gib": round(gib(WEIGHT_INVENTORY["total_bytes"]), 4),
        },
        "derived": {
            "effective_layers_per_token": effective_layers(inputs.num_loops),
            "first_gpu_layer_index": first_gpu_layer,
            "gpu_decoder_layers": gpu_decoder_layers,
            "host_decoder_layers": host_decoder_layers,
            "lm_head_on_gpu": lm_head_on_gpu,
            "loop_modules_on_gpu": loop_modules_on_gpu,
            "full_attention_slots": kv_slots,
            "gdp_state_slots": gdp_slots,
            "cache_bytes_per_element_effective": cache_bytes_per_element,
            "cache_slot_placement": placement,
        },
        "assumptions": [
            "O payload BF16 do GGUF é aproximado pelo total_size exato do safetensors index.",
            "n_gpu_layers (0..53) segue llama.cpp (i_gpu_start = max(53 - ngl, 0)): lm_head (dev_output) "
            "consome a unidade +1 e tok_embd (dev_input) fica em CPU por padrão.",
            "KV e estados GDP são particionados pela camada física associada; o backend real pode "
            "alocá-los de outra forma.",
            "last_loop compartilha apenas o KV de full_attention entre loops; estados GDP e convolução "
            "(FP32 no llama.cpp) permanecem por loop em ambos os modos.",
            "A capacidade de KV é calculada para ctx inteiro e parallel_sequences sequências.",
        ],
        "unknown_gaps": [
            "layout real de tensores e placement de embedding/output no fork llama.cpp Dory2",
            "buffers CUDA/ggml, batch/ubatch, fragmentação e comportamento mmap/page cache",
            "suporte e overhead reais de KV q8_0/q4_0 no caminho recorrente Dory2",
        ],
        "measurements": [],
    }


def estimate_training(inputs: TrainingInputs) -> dict[str, Any]:
    inputs.validate()
    machine = machine_values(inputs)
    precision_bytes = TRAINING_BASE_PRECISIONS[inputs.base_precision]
    base_total_bytes = SAFETENSORS_INDEX_TOTAL_BYTES * (precision_bytes / 2.0)
    base_gpu_bytes = base_total_bytes * (1.0 - inputs.base_offload_ratio)
    base_host_bytes = base_total_bytes * inputs.base_offload_ratio

    lora_params = estimate_lora_trainable_params(inputs.lora_r, inputs.lora_target_preset)
    # Conservative continuation of lib/dory2_train.py's 16 bytes/param budgeting: FP32 LoRA
    # weights and gradients (4+4) plus FP32 Adam m/v (8).  This is a hypothesis, not a guarantee
    # about the dtype chosen by NeMo/PEFT in every version.
    lora_weight_bytes = lora_params * 4
    lora_gradient_bytes = lora_params * 4
    adam_total_bytes = lora_params * 8
    adam_gpu_bytes = adam_total_bytes * (1.0 - inputs.optimizer_offload_ratio)
    adam_host_bytes = adam_total_bytes * inputs.optimizer_offload_ratio

    exec_layers = effective_layers(inputs.num_loops)
    tokens = inputs.micro_batch_size * inputs.max_seq_len
    phys_free = min(inputs.checkpoint_free_layers, NUM_HIDDEN_LAYERS)
    free_input = min(phys_free, N_INPUT_LAYERS)
    free_recurrent = max(0, min(phys_free, N_INPUT_LAYERS + N_RECURRENT_LAYERS) - N_INPUT_LAYERS)
    free_output = max(0, phys_free - (N_INPUT_LAYERS + N_RECURRENT_LAYERS))
    free_layers = free_input + free_recurrent * inputs.num_loops + free_output
    ckpt_layers = exec_layers - free_layers
    if inputs.checkpoint_group_size > 0 and ckpt_layers > 0:
        n_saved = math.ceil(ckpt_layers / inputs.checkpoint_group_size)
        activation_bytes = (
            n_saved * tokens * HIDDEN_SIZE * 2
            + min(inputs.checkpoint_group_size, ckpt_layers) * tokens * HIDDEN_SIZE * 16
            + free_layers * tokens * HIDDEN_SIZE * 18
        )
    else:
        activation_bytes = exec_layers * tokens * HIDDEN_SIZE * 18
    logits_bytes = tokens * VOCAB_SIZE * 4

    gpu_subtotal = (
        base_gpu_bytes
        + lora_weight_bytes
        + lora_gradient_bytes
        + adam_gpu_bytes
        + activation_bytes
        + logits_bytes
    )
    fragmentation_bytes = gpu_subtotal * inputs.fragmentation_ratio

    components = [
        component("base_weights_on_gpu", base_gpu_bytes, "gpu", "analytical_lower_bound"),
        component("base_weights_offloaded_to_host", base_host_bytes, "host", "explicit_offload_hypothesis"),
        component("lora_adapters_fp32_hypothesis", lora_weight_bytes, "gpu", "dtype_hypothesis"),
        component("lora_gradients_fp32_hypothesis", lora_gradient_bytes, "gpu", "dtype_hypothesis"),
        component("adam_m_v_on_gpu", adam_gpu_bytes, "gpu", "analytical_fp32_lower_bound"),
        component("adam_m_v_offloaded_to_host", adam_host_bytes, "host", "explicit_offload_hypothesis"),
        component("activations", activation_bytes, "gpu", "reused_analytical_heuristic"),
        component("logits_fp32", logits_bytes, "gpu", "analytical_lower_bound"),
        component("fragmentation_and_temporary_cuda", fragmentation_bytes, "gpu", "ratio_hypothesis"),
        component("cuda_runtime_overhead", mib_bytes(inputs.cuda_runtime_overhead_mib), "gpu", "overhead_hypothesis"),
        component(
            "gpu_os_and_display_slack",
            gib_bytes(float(machine["gpu_os_slack_gib"])),
            "gpu",
            "reserved_budget_slack",
        ),
        component("host_process_overhead", mib_bytes(inputs.host_process_overhead_mib), "host", "overhead_hypothesis"),
        component("host_os_slack", gib_bytes(float(machine["ram_os_slack_gib"])), "host", "reserved_budget_slack"),
    ]

    gpu_required = sum(row["bytes"] for row in components if row["location"] == "gpu")
    host_required = sum(row["bytes"] for row in components if row["location"] == "host")
    gpu_budget = gib_bytes(float(machine["vram_gb"]))
    host_budget = gib_bytes(float(machine["ram_gb"]))
    exceeds = gpu_required > gpu_budget or host_required > host_budget
    status = "infeasible_lower_bound" if exceeds else "unverified_hypothesis_requires_gpu_measurement"

    return {
        "schema_version": "dory2_budget.v1",
        "kind": "training_sft_lora",
        "status": status,
        "viability": "never_marked_viable_by_estimator",
        "machine": machine,
        "inputs": inputs.__dict__,
        "sources": common_sources(),
        "components": components,
        "totals": {
            "gpu_required_gib": round(gib(gpu_required), 4),
            "gpu_budget_gib": float(machine["vram_gb"]),
            "gpu_margin_gib": round(gib(gpu_budget - gpu_required), 4),
            "host_required_gib": round(gib(host_required), 4),
            "host_budget_gib": float(machine["ram_gb"]),
            "host_margin_gib": round(gib(host_budget - host_required), 4),
        },
        "derived": {
            "effective_layers_per_forward": exec_layers,
            "lora_trainable_params": lora_params,
            "activation_bytes": int(round(activation_bytes)),
            "logits_bytes": int(round(logits_bytes)),
            "base_weight_total_gib_at_precision": round(gib(base_total_bytes), 4),
        },
        "assumptions": [
            "SFT LoRA BF16 é o caminho base; precisões int8/int4 são hipóteses não suportadas pelo guard existente.",
            "Offload por bloco/CPU exigiria FSDP2 + DeviceMesh + meta-init antes da carga e permanece "
            "não implementado.",
            "Ativações reutilizam a heurística analítica já existente em lib/dory2_train.py, sem medição real.",
            "Logits FP32 usam exatamente micro_batch_size * max_seq_len * vocab_size * 4 bytes.",
        ],
        "unknown_gaps": [
            "kernels CUDA/FLA do GDP e seus estados internos de backward",
            "alocador PyTorch/CUDA, fragmentação real, temporários de TE/SDPA e autograd",
            "estado e coletivas FSDP2/DeviceMesh/CPUOffloadPolicy",
            "dtype real de LoRA/gradientes e eventual master weights do otimizador",
        ],
        "measurements": [],
    }


PRESETS: dict[str, dict[str, Any]] = {
    "infer-rtx4060-32gb-k2-f16": {
        "kind": "inference",
        "machine": "rtx4060-32gb",
        "inputs": {"num_loops": 2, "ctx": 4096, "kv_mode": "last_loop", "cache_type": "f16", "n_gpu_layers": 28},
    },
    "infer-rtx4060-32gb-k4last-q8": {
        "kind": "inference",
        "machine": "rtx4060-32gb",
        "inputs": {"num_loops": 4, "ctx": 4096, "kv_mode": "last_loop", "cache_type": "q8_0", "n_gpu_layers": 24},
    },
    "infer-rtx5060ti-24gb-k2-f16": {
        "kind": "inference",
        "machine": "rtx5060ti-24gb",
        "inputs": {"num_loops": 2, "ctx": 4096, "kv_mode": "last_loop", "cache_type": "f16", "n_gpu_layers": 28},
    },
    "infer-rtx5060ti-24gb-k4last-q8": {
        "kind": "inference",
        "machine": "rtx5060ti-24gb",
        "inputs": {"num_loops": 4, "ctx": 4096, "kv_mode": "last_loop", "cache_type": "q8_0", "n_gpu_layers": 24},
    },
    "train-rtx4060-32gb-bf16-no-offload": {
        "kind": "training",
        "machine": "rtx4060-32gb",
        "inputs": {"base_precision": "bf16", "base_offload_ratio": 0.0, "optimizer_offload_ratio": 0.0},
    },
    "train-rtx4060-32gb-block-offload-hypothesis": {
        "kind": "training",
        "machine": "rtx4060-32gb",
        "inputs": {"base_precision": "bf16", "base_offload_ratio": 0.75, "optimizer_offload_ratio": 0.5},
    },
    "train-rtx5060ti-24gb-bf16-no-offload": {
        "kind": "training",
        "machine": "rtx5060ti-24gb",
        "inputs": {"base_precision": "bf16", "base_offload_ratio": 0.0, "optimizer_offload_ratio": 0.0},
    },
    "train-rtx5060ti-24gb-block-offload-hypothesis": {
        "kind": "training",
        "machine": "rtx5060ti-24gb",
        "inputs": {"base_precision": "bf16", "base_offload_ratio": 0.75, "optimizer_offload_ratio": 0.5},
    },
}


def preset_names() -> list[str]:
    return sorted(PRESETS)


def run_preset(name: str) -> dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"preset desconhecido {name!r}; use o subcomando list-presets")
    spec = PRESETS[name]
    machine = spec["machine"]
    values = dict(spec["inputs"])
    values["machine"] = machine
    if spec["kind"] == "inference":
        result = estimate_inference(InferenceInputs(**values))
    else:
        result = estimate_training(TrainingInputs(**values))
    result["preset"] = name
    return result


def format_bytes_gib(num_bytes: int | float) -> str:
    return f"{gib(num_bytes):.2f} GiB"


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"Dory2 budget ({result['kind']}): {result['status']}",
        f"Máquina: {result['machine']['label']} | VRAM {result['machine']['vram_gb']:.1f} GiB | "
        f"RAM {result['machine']['ram_gb']:.1f} GiB",
        "",
        "Totais:",
        f"  GPU : {result['totals']['gpu_required_gib']:.2f} / {result['totals']['gpu_budget_gib']:.2f} GiB "
        f"(margem {result['totals']['gpu_margin_gib']:.2f} GiB)",
        f"  RAM : {result['totals']['host_required_gib']:.2f} / {result['totals']['host_budget_gib']:.2f} GiB "
        f"(margem {result['totals']['host_margin_gib']:.2f} GiB)",
        "",
        "Componentes:",
    ]
    for row in result["components"]:
        lines.append(f"  {row['location']:4s}  {row['gib']:7.3f} GiB  {row['name']} [{row['basis']}]")
    lines.extend(["", "Gaps desconhecidos:"])
    lines.extend(f"  - {item}" for item in result["unknown_gaps"])
    lines.append("")
    lines.append("Estimativa analítica/lower bound; nenhuma medição real foi executada.")
    return "\n".join(lines)
