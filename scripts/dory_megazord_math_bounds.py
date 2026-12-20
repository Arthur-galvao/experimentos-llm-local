#!/usr/bin/env python3
"""Verifiable mathematical optimization ceiling for Dory 1.0 4B (CPU-only, 0 CU).

Three stacked models, all exact-arithmetic and stdlib-only:

1. **Roofline** (decode): ``tok/s = min(memory_ceiling, compute_ceiling)`` with
   ``memory_ceiling = batch * bandwidth / bytes_per_step`` where
   ``bytes_per_step = weight_read_bytes + batch * kv_cache_bytes``.
   The looped transformer executes ``S(L) = 32 + 40L`` sublayers per token, so
   the 40 recurrent sublayer weights are touched ``L`` times.  Two bounds:
     * **pessimistic** -- the recurrent block is re-read from VRAM on every loop
       (the physically honest one: ~3.7 GB of recurrent weights never fit in a
       48/32/8 MB L2 cache);
     * **optimistic** -- the recurrent block is L2-resident and read once per
       token from VRAM.
2. **Megazord equation**: multiplicative axes with explicit overlap discounts
   ``eta in [0, 1]`` (token axes compete for the same redundant spans; the
   per-token axes are near-orthogonal).
3. **Amdahl**: once CoT shrinks, prefill + answer tokens are the serial residue
   that caps every further speedup.

Architecture constants mirror ``lib/dory.py`` (DoryConfig defaults):
vocab 131072, hidden 2560, 72 sublayers, intermediate 7168, 16 heads,
4 KV heads, head_dim 256, untied embeddings, 16 input + 40 recurrent + 16
output sublayers, 2 loops, sliding window 1024 on 3 of every 4 attention
sublayers (42/56 = 75% of attention slots).

CLI::

    python scripts/dory_megazord_math_bounds.py            # human report
    python scripts/dory_megazord_math_bounds.py --json     # machine report
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Iterable

# ---------------------------------------------------------------------------
# Architecture (lib/dory.py DoryConfig defaults -- do not drift)
# ---------------------------------------------------------------------------
VOCAB_SIZE = 131_072
F5_PRUNED_VOCAB = 32_768
HIDDEN_SIZE = 2_560
N_SUBLAYERS = 72
INTERMEDIATE_SIZE = 7_168
N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 256
N_INPUT = 16
N_RECURRENT = 40
N_OUTPUT = 16
N_LOOPS = 2
SLIDING_WINDOW = 1_024

# The repeating 8-sublayer pattern of DoryConfig.layer_types:
# [sliding, mlp, sliding, mlp, sliding, mlp, full, mlp] -> 4 attention
# (3 sliding + 1 full) and 4 MLP per cycle of 8 sublayers.
PATTERN_LEN = 8
ATTN_PER_CYCLE = 4
SLIDING_PER_CYCLE = 3
MLP_PER_CYCLE = 4

# 42 sliding attention slots out of 56 attention slots == 3/4, matching the
# 72-sublayer default pattern (27 sliding of 36 attention sublayers).
SLIDING_SLOTS = 42
ATTENTION_SLOTS = 56

# ---------------------------------------------------------------------------
# Precision and hardware
# ---------------------------------------------------------------------------
PRECISION_BYTES: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}
KV_DTYPE = "bf16"


@dataclass(frozen=True)
class Hardware:
    key: str
    label: str
    bandwidth_gbs: float          # GB/s, decimal (10^9 bytes)
    peak_tflops: float            # TFLOP/s at the model's matmul dtype
    memory_type: str
    l2_bytes: float

    @property
    def bandwidth(self) -> float:
        """Bytes per second."""
        return self.bandwidth_gbs * 1e9

    @property
    def peak_flops(self) -> float:
        """FLOPs per second."""
        return self.peak_tflops * 1e12


HARDWARE: dict[str, Hardware] = {
    "colab_nvidia_l4": Hardware(
        "colab_nvidia_l4", "Colab NVIDIA L4", 300.0, 121.0, "GDDR6", 48e6
    ),
    "local_amd_rx_7600": Hardware(
        "local_amd_rx_7600", "Local AMD RX 7600", 288.0, 43.0, "GDDR6", 32e6
    ),
    "lab_rtx_2060_super": Hardware(
        "lab_rtx_2060_super", "Lab RTX 2060 SUPER", 448.0, 57.0, "GDDR6", 8e6
    ),
}


# ---------------------------------------------------------------------------
# Exact parameter and byte accounting
# ---------------------------------------------------------------------------
def attention_sublayer_params() -> int:
    """One DoryAttention sublayer: q/k/v/g/o projections + sqk + s_gate + alpha."""
    q_size = N_HEADS * HEAD_DIM
    kv_size = N_KV_HEADS * HEAD_DIM
    q_proj = HIDDEN_SIZE * q_size
    k_proj = HIDDEN_SIZE * kv_size
    v_proj = HIDDEN_SIZE * kv_size
    g_proj = HIDDEN_SIZE * q_size
    o_proj = q_size * HIDDEN_SIZE
    return q_proj + k_proj + v_proj + g_proj + o_proj + 2 * q_size + HIDDEN_SIZE


def mlp_sublayer_params() -> int:
    """One SwiGLU MLP sublayer: gate/up/down + suv_gate + suv_up + alpha."""
    gate = HIDDEN_SIZE * INTERMEDIATE_SIZE
    up = HIDDEN_SIZE * INTERMEDIATE_SIZE
    down = INTERMEDIATE_SIZE * HIDDEN_SIZE
    return gate + up + down + 2 * INTERMEDIATE_SIZE + HIDDEN_SIZE


def sublayer_counts(n_sublayers: int = N_SUBLAYERS) -> dict[str, int]:
    cycles, rest = divmod(n_sublayers, PATTERN_LEN)
    attention = cycles * ATTN_PER_CYCLE
    sliding = cycles * SLIDING_PER_CYCLE
    mlp = cycles * MLP_PER_CYCLE
    # Remainder follows the pattern prefix (no remainder for the 72 default).
    for i in range(rest):
        if i % 2 == 1:
            mlp += 1
        else:
            attention += 1
            if (i // 2) % 4 != 3:
                sliding += 1
    return {
        "attention": attention,
        "sliding_attention": sliding,
        "full_attention": attention - sliding,
        "mlp": mlp,
    }


def param_breakdown(vocab: int = VOCAB_SIZE) -> dict[str, int]:
    """Exact parameter count of Dory 1.0 4B, component by component."""
    counts = sublayer_counts()
    attn = counts["attention"] * attention_sublayer_params()
    mlp = counts["mlp"] * mlp_sublayer_params()
    embeddings = vocab * HIDDEN_SIZE
    lm_head = vocab * HIDDEN_SIZE
    logit_scale = vocab
    total = embeddings + attn + mlp + lm_head + logit_scale
    return {
        "embeddings": embeddings,
        "attention_sublayers": attn,
        "mlp_sublayers": mlp,
        "lm_head_weight": lm_head,
        "lm_head_logit_scale": logit_scale,
        "total": total,
    }


def total_params(vocab: int = VOCAB_SIZE) -> int:
    return param_breakdown(vocab)["total"]


def param_bytes(n_params: float, precision: str) -> int:
    if precision not in PRECISION_BYTES:
        raise ValueError(f"unknown precision {precision!r}")
    return int(round(n_params * PRECISION_BYTES[precision]))


def weight_bytes(precision: str = "bf16", vocab: int = VOCAB_SIZE) -> int:
    """Bytes of the full model weights (all parameters, embeddings included)."""
    return param_bytes(total_params(vocab), precision)


def block_param_counts(start: int, n: int) -> dict[str, int]:
    """Attention/MLP sublayer split of sublayers ``[start, start+n)``."""
    attn = mlp = 0
    for i in range(start, start + n):
        if i % PATTERN_LEN in (1, 3, 5, 7):
            mlp += 1
        else:
            attn += 1
    return {"attention": attn, "mlp": mlp}


def block_params(start: int, n: int) -> int:
    c = block_param_counts(start, n)
    return c["attention"] * attention_sublayer_params() + c["mlp"] * mlp_sublayer_params()


def sublayer_executions(loops: int = N_LOOPS) -> int:
    """``S(L) = 32 + 40L`` sublayer executions per generated token."""
    if loops < 1:
        raise ValueError(f"loops must be >= 1, got {loops}")
    return N_INPUT + N_RECURRENT * loops + N_OUTPUT


def executed_params(loops: int = N_LOOPS, vocab: int = VOCAB_SIZE) -> int:
    """Parameters touched by one token (recurrent block counted ``loops`` times)."""
    return (
        block_params(0, N_INPUT)
        + loops * block_params(N_INPUT, N_RECURRENT)
        + block_params(N_INPUT + N_RECURRENT, N_OUTPUT)
        + vocab * HIDDEN_SIZE
        + vocab
    )


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------
def kv_bytes_per_token_layer(dtype: str = KV_DTYPE) -> int:
    """K and V, one token, one attention sublayer slot."""
    return int(2 * N_KV_HEADS * HEAD_DIM * PRECISION_BYTES[dtype])


def _is_sliding(i: int) -> bool:
    return i % PATTERN_LEN in (0, 2, 4)


def _block_of(i: int) -> str:
    if i < N_INPUT:
        return "input"
    if i < N_INPUT + N_RECURRENT:
        return "recurrent"
    return "output"


def kv_slots(i: int, loops: int, mode: str) -> int:
    """Per-token KV slots of attention sublayer ``i`` (per_loop vs last_loop)."""
    if mode == "per_loop" and _block_of(i) == "recurrent":
        return loops
    return 1


def kv_cache_bytes(
    seq_len: float,
    loops: int = N_LOOPS,
    mode: str = "per_loop",
    dtype: str = KV_DTYPE,
) -> int:
    """Total KV bytes at context ``seq_len`` (sliding layers capped at window)."""
    if mode not in ("per_loop", "last_loop"):
        raise ValueError(f"unknown kv cache mode {mode!r}")
    if seq_len < 0:
        raise ValueError("seq_len must be >= 0")
    per_token = kv_bytes_per_token_layer(dtype)
    total = 0
    for i in range(N_SUBLAYERS):
        if i % PATTERN_LEN in (1, 3, 5, 7):  # MLP: no KV
            continue
        span = min(seq_len, SLIDING_WINDOW) if _is_sliding(i) else seq_len
        total += kv_slots(i, loops, mode) * span * per_token
    return int(round(total))


# ---------------------------------------------------------------------------
# Roofline decode ceiling
# ---------------------------------------------------------------------------
def weights_per_decode_step(
    precision: str = "bf16",
    vocab: int = VOCAB_SIZE,
    loops: int = N_LOOPS,
    l2_resident: bool = False,
) -> int:
    """VRAM bytes of weights streamed for one decode step.

    ``l2_resident=False`` (pessimistic): each of the ``S(L)`` sublayer
    executions streams its own weights.  ``l2_resident=True`` (optimistic): the
    recurrent block is cached in L2 and streamed once per token.
    """
    b = PRECISION_BYTES[precision]
    in_b = block_params(0, N_INPUT) * b
    rec_b = block_params(N_INPUT, N_RECURRENT) * b
    out_b = block_params(N_INPUT + N_RECURRENT, N_OUTPUT) * b
    head_b = (vocab * HIDDEN_SIZE + vocab) * b
    if l2_resident:
        return int(round(in_b + rec_b + out_b + head_b))
    return int(round(in_b + loops * rec_b + out_b + head_b))


def attention_flops_per_token(seq_len: float, loops: int = N_LOOPS) -> float:
    """QK^T + AV matmul FLOPs for one token against the cached context."""
    # Per attention execution, per token: 2 matmuls * 2 * heads * head_dim * span.
    flops = 0.0
    for i in range(N_SUBLAYERS):
        if i % PATTERN_LEN in (1, 3, 5, 7):
            continue
        span = min(seq_len, SLIDING_WINDOW) if _is_sliding(i) else seq_len
        flops += 4.0 * N_HEADS * HEAD_DIM * span
    # Recurrent attention layers run `loops` times.
    rec_attn = sum(
        1
        for i in range(N_INPUT, N_INPUT + N_RECURRENT)
        if i % PATTERN_LEN not in (1, 3, 5, 7)
    )
    flops += (loops - 1) * rec_attn * 4.0 * N_HEADS * HEAD_DIM * min(seq_len, SLIDING_WINDOW)
    return flops


def flops_per_token(
    seq_len: float, loops: int = N_LOOPS, vocab: int = VOCAB_SIZE
) -> float:
    """Linear-layer MACs (2 * params) plus attention matmuls."""
    return 2.0 * executed_params(loops, vocab) + attention_flops_per_token(seq_len, loops)


@dataclass
class RooflineResult:
    hardware: str
    precision: str
    batch: int
    seq_len: int
    loops: int
    kv_mode: str
    l2_resident: bool
    weight_bytes: int
    kv_bytes: int
    bytes_per_step: int
    flops_per_token: float
    memory_tok_s: float
    compute_tok_s: float
    tokens_per_s: float
    bottleneck: str


def decode_ceiling(
    hardware: Hardware | str,
    precision: str = "bf16",
    batch: int = 1,
    seq_len: int = 2_048,
    loops: int = N_LOOPS,
    kv_mode: str = "per_loop",
    l2_resident: bool = False,
    vocab: int = VOCAB_SIZE,
) -> RooflineResult:
    if isinstance(hardware, str):
        hardware = HARDWARE[hardware]
    if batch < 1:
        raise ValueError("batch must be >= 1")
    w = weights_per_decode_step(precision, vocab, loops, l2_resident)
    kv = kv_cache_bytes(seq_len, loops, kv_mode)
    bytes_step = w + batch * kv
    memory_tok_s = batch * hardware.bandwidth / bytes_step
    fpt = flops_per_token(seq_len, loops, vocab)
    compute_tok_s = hardware.peak_flops / fpt
    tok_s = min(memory_tok_s, compute_tok_s)
    return RooflineResult(
        hardware=hardware.key,
        precision=precision,
        batch=batch,
        seq_len=int(seq_len),
        loops=loops,
        kv_mode=kv_mode,
        l2_resident=l2_resident,
        weight_bytes=w,
        kv_bytes=kv,
        bytes_per_step=bytes_step,
        flops_per_token=fpt,
        memory_tok_s=memory_tok_s,
        compute_tok_s=compute_tok_s,
        tokens_per_s=tok_s,
        bottleneck="memory" if memory_tok_s <= compute_tok_s else "compute",
    )


# ---------------------------------------------------------------------------
# Megazord equation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Axis:
    key: str
    label: str
    low: float
    mid: float
    high: float
    resource: str          # "tokens" | "compute" | "latency" | "bandwidth"
    verified: bool


AXES: tuple[Axis, ...] = (
    Axis("A", "CoT brevity / Think-Guard", 2.4, 2.4, 2.4, "tokens", True),
    Axis("B1", "Semantic density (Fathom-Code)", 1.3, 1.55, 1.8, "tokens", False),
    Axis("B2", "Dead-vocab macro-tokens", 1.12, 1.18, 1.25, "tokens", False),
    Axis("C", "Adaptive loops (Move 37 / F2 v2)", 1.30, 1.42, 1.556, "compute", True),
    Axis("D", "Step-level speculative (ConfSpec)", 1.8, 2.0, 2.2, "latency", False),
)

# Overlap discounts (eta in [0, 1]): token axes share the same redundant spans;
# C x F share the draft model's looped core.
DISCOUNTS: dict[str, float] = {
    "token_overlap": 0.65,   # B1 x B2 against A
    "spec_overlap": 0.90,    # D against C
}


def megazord(
    profile: str = "realistic",
    discount_token: float = DISCOUNTS["token_overlap"],
    discount_spec: float = DISCOUNTS["spec_overlap"],
    quant_multiplier: float = 1.0,
) -> dict[str, float]:
    """Product of the axes with overlap discounts.

    ``profile`` selects low/mid/high of every axis.  ``quant_multiplier`` is
    axis E (bandwidth), reported separately from the token/latency product.
    """
    if profile not in ("conservative", "realistic", "ceiling"):
        raise ValueError(f"unknown profile {profile!r}")
    pick = {"conservative": "low", "realistic": "mid", "ceiling": "high"}[profile]
    vals = {ax.key: getattr(ax, pick) for ax in AXES}
    token = vals["A"] * (vals["B1"] * vals["B2"]) ** discount_token
    per_token = vals["C"] * vals["D"] ** discount_spec
    raw = vals["A"] * vals["B1"] * vals["B2"] * vals["C"] * vals["D"]
    return {
        "A": vals["A"],
        "B1": vals["B1"],
        "B2": vals["B2"],
        "C": vals["C"],
        "D": vals["D"],
        "token_axis": token,
        "per_token_axis": per_token,
        "raw_product": raw,
        "discounted_product": token * per_token,
        "with_quantization": token * per_token * quant_multiplier,
        "quant_multiplier": quant_multiplier,
    }


def quantization_multiplier(
    seq_len: int = 2_048,
    loops: int = N_LOOPS,
    kv_mode: str = "per_loop",
    l2_resident: bool = False,
) -> float:
    """Axis E: BF16/131k-vocab bytes over INT4/32k-vocab bytes at ``seq_len``.

    Includes KV cache (BF16 in both cases), so the multiplier shrinks as the
    context grows and KV becomes the dominant stream.
    """
    base = weights_per_decode_step("bf16", VOCAB_SIZE, loops, l2_resident) + kv_cache_bytes(
        seq_len, loops, kv_mode
    )
    opt = weights_per_decode_step("int4", F5_PRUNED_VOCAB, loops, l2_resident) + kv_cache_bytes(
        seq_len, loops, kv_mode
    )
    return base / opt


def quantization_multiplier_weights_only(
    loops: int = N_LOOPS, l2_resident: bool = False
) -> float:
    return weights_per_decode_step("bf16", VOCAB_SIZE, loops, l2_resident) / (
        weights_per_decode_step("int4", F5_PRUNED_VOCAB, loops, l2_resident)
    )


# ---------------------------------------------------------------------------
# Amdahl
# ---------------------------------------------------------------------------
BASE_TOTAL_TOKENS = 5_465.6   # Base L2 HE+ OOD gate (cot + answer)
GUARD_TOTAL_TOKENS = 2_219.9  # F1c + Think-Guard 16 HE+
ANSWER_TOKENS = 300.0
PREFILL_TOKENS = 512.0
PREFILL_COST_RATIO = 0.1      # prefill token costs ~1/10 of a decode token


@dataclass
class AmdahlResult:
    cot_tokens: float
    per_token_speed: float
    base_time: float
    optimized_time: float
    speedup: float
    cot_share: float
    answer_share: float
    prefill_share: float


def amdahl(
    cot_tokens: float,
    per_token_speed: float = 1.0,
    answer_tokens: float = ANSWER_TOKENS,
    prefill_tokens: float = PREFILL_TOKENS,
    prefill_cost_ratio: float = PREFILL_COST_RATIO,
    base_total_tokens: float = BASE_TOTAL_TOKENS,
) -> AmdahlResult:
    """Wall-time speedup in decode-token equivalents.

    ``per_token_speed`` must only carry per-token axes (C, D, E); token-count
    axes (A, B) act by lowering ``cot_tokens``.
    """
    if per_token_speed <= 0:
        raise ValueError("per_token_speed must be > 0")
    prefill_eq = prefill_tokens * prefill_cost_ratio
    base_cot = base_total_tokens - answer_tokens
    base_time = prefill_eq + base_cot + answer_tokens
    decode = (cot_tokens + answer_tokens) / per_token_speed
    opt_time = prefill_eq + decode
    return AmdahlResult(
        cot_tokens=cot_tokens,
        per_token_speed=per_token_speed,
        base_time=base_time,
        optimized_time=opt_time,
        speedup=base_time / opt_time,
        cot_share=cot_tokens / per_token_speed / opt_time,
        answer_share=answer_tokens / per_token_speed / opt_time,
        prefill_share=prefill_eq / opt_time,
    )


def amdahl_limit(
    per_token_speed: float = 1.0,
    answer_tokens: float = ANSWER_TOKENS,
    prefill_tokens: float = PREFILL_TOKENS,
    prefill_cost_ratio: float = PREFILL_COST_RATIO,
    base_total_tokens: float = BASE_TOTAL_TOKENS,
) -> float:
    """Speedup as CoT -> 0: the serial residue is prefill + answer."""
    return amdahl(
        0.0,
        per_token_speed,
        answer_tokens,
        prefill_tokens,
        prefill_cost_ratio,
        base_total_tokens,
    ).speedup


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024.0
    return f"{n:.2f} TiB"


def _fmt_params(n: int) -> str:
    return f"{n / 1e9:.4f} B" if n >= 1e9 else f"{n / 1e6:.2f} M"


def build_report(
    seq_lens: Iterable[int] = (512, 2_048, 4_096),
    batches: Iterable[int] = (1, 16),
    loops: int = N_LOOPS,
    kv_mode: str = "per_loop",
) -> dict:
    seq_lens = list(seq_lens)
    batches = list(batches)
    pb = param_breakdown()
    roofline = []
    for hw_key in HARDWARE:
        for prec in ("bf16", "int4"):
            for batch in batches:
                for t in seq_lens:
                    for resident in (False, True):
                        r = decode_ceiling(
                            hw_key, prec, batch, t, loops, kv_mode, resident
                        )
                        roofline.append(asdict(r))
    quant = {
        f"T={t}": quantization_multiplier(t, loops, kv_mode) for t in seq_lens
    }
    megazord_rows = {}
    for profile in ("conservative", "realistic", "ceiling"):
        q = quantization_multiplier(2_048, loops, kv_mode)
        megazord_rows[profile] = megazord(profile, quant_multiplier=q)
    amdahl_rows = []
    for cot, s, label in _amdahl_scenarios(megazord_rows):
        a = amdahl(cot, s)
        amdahl_rows.append({"label": label, **asdict(a)})
    return {
        "architecture": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "sublayers": N_SUBLAYERS,
            "intermediate_size": INTERMEDIATE_SIZE,
            "heads": N_HEADS,
            "kv_heads": N_KV_HEADS,
            "head_dim": HEAD_DIM,
            "input_recurrent_output": [N_INPUT, N_RECURRENT, N_OUTPUT],
            "loops": loops,
            "kv_mode": kv_mode,
            "sublayer_executions": sublayer_executions(loops),
            "sliding_share": SLIDING_SLOTS / ATTENTION_SLOTS,
        },
        "parameters": pb,
        "weight_bytes": {
            prec: {
                "vocab_131k": weight_bytes(prec, VOCAB_SIZE),
                "vocab_32k": weight_bytes(prec, F5_PRUNED_VOCAB),
            }
            for prec in PRECISION_BYTES
        },
        "kv_bytes_per_token_layer": kv_bytes_per_token_layer(),
        "roofline": roofline,
        "quantization_multiplier": quant,
        "quantization_multiplier_weights_only": quantization_multiplier_weights_only(loops),
        "megazord": megazord_rows,
        "amdahl": amdahl_rows,
        "amdahl_limit": amdahl_limit(),
    }


def _amdahl_scenarios(megazord_rows: dict) -> list[tuple[float, float, str]]:
    base_cot = BASE_TOTAL_TOKENS - ANSWER_TOKENS
    real = megazord_rows["realistic"]
    ceil = megazord_rows["ceiling"]
    a_only = real["A"]
    return [
        (base_cot, 1.0, "base"),
        (base_cot / a_only, 1.0, "A guard"),
        (base_cot / a_only, real["C"], "A x C"),
        (base_cot / a_only, real["C"] * real["D"] ** DISCOUNTS["spec_overlap"], "A x C x D"),
        (base_cot / a_only, real["per_token_axis"] * real["quant_multiplier"], "A x C x D x E"),
        (base_cot / ceil["token_axis"], ceil["per_token_axis"] * ceil["quant_multiplier"], "physical ceiling"),
    ]


def print_report(rep: dict) -> None:
    pb = rep["parameters"]
    arch = rep["architecture"]
    print("=" * 78)
    print("Dory 1.0 4B -- verifiable optimization ceiling")
    print("=" * 78)
    print(
        f"params total {_fmt_params(pb['total'])}  "
        f"embeddings {_fmt_params(pb['embeddings'])}  "
        f"lm_head {_fmt_params(pb['lm_head_weight'])}  "
        f"attn {_fmt_params(pb['attention_sublayers'])}  "
        f"mlp {_fmt_params(pb['mlp_sublayers'])}"
    )
    print(
        f"S(L={arch['loops']}) = {arch['sublayer_executions']} sublayer executions/token "
        f"(32 + 40L); sliding share {arch['sliding_share']:.3f}"
    )
    wb = rep["weight_bytes"]
    print(
        f"weights: BF16 {_fmt_bytes(wb['bf16']['vocab_131k'])} | "
        f"INT8 {_fmt_bytes(wb['int8']['vocab_131k'])} | "
        f"INT4 {_fmt_bytes(wb['int4']['vocab_131k'])} | "
        f"INT4+F5-32k {_fmt_bytes(wb['int4']['vocab_32k'])}"
    )
    print()

    print("-- Roofline decode ceiling (tok/s) --------------------------------------")
    hdr = f"{'hardware':<22} {'prec':<5} {'B':>3} {'T':>6} {'VRAM':>8} {'L2':>8} {'bound':>7}"
    print(hdr)
    for r in rep["roofline"]:
        if r["batch"] not in (1, 16) or r["seq_len"] not in (512, 2048, 4096):
            continue
        if r["batch"] == 16 and r["seq_len"] == 512:
            continue
        if r["precision"] == "int4" and r["seq_len"] != 2048:
            continue
        vram = next(
            x["tokens_per_s"]
            for x in rep["roofline"]
            if x["hardware"] == r["hardware"] and x["precision"] == r["precision"]
            and x["batch"] == r["batch"] and x["seq_len"] == r["seq_len"] and not x["l2_resident"]
        )
        l2 = next(
            x["tokens_per_s"]
            for x in rep["roofline"]
            if x["hardware"] == r["hardware"] and x["precision"] == r["precision"]
            and x["batch"] == r["batch"] and x["seq_len"] == r["seq_len"] and x["l2_resident"]
        )
        if r["l2_resident"]:
            continue
        print(
            f"{HARDWARE[r['hardware']].label:<22} {r['precision']:<5} {r['batch']:>3} "
            f"{r['seq_len']:>6} {vram:>8.2f} {l2:>8.2f} {r['bottleneck']:>7}"
        )
    print()

    print("-- Megazord (multiplicative, eta-discounted) -----------------------------")
    for profile, m in rep["megazord"].items():
        print(
            f"{profile:<13} A {m['A']:.2f} B1 {m['B1']:.2f} B2 {m['B2']:.2f} "
            f"C {m['C']:.3f} D {m['D']:.2f} | raw {m['raw_product']:.2f}x -> "
            f"discounted {m['discounted_product']:.2f}x | xE {m['with_quantization']:.2f}x"
        )
    print(
        f"axis E (bandwidth, INT4+F5 vs BF16): "
        f"weights-only {rep['quantization_multiplier_weights_only']:.2f}x | "
        + " ".join(f"{k} {v:.2f}x" for k, v in rep["quantization_multiplier"].items())
    )
    print()

    print("-- Amdahl (decode-token equivalents) -------------------------------------")
    print(f"{'scenario':<20} {'CoT':>8} {'s/tok':>6} {'speedup':>8} {'CoT%':>6} {'ans%':>6} {'pre%':>6}")
    for a in rep["amdahl"]:
        print(
            f"{a['label']:<20} {a['cot_tokens']:>8.0f} {a['per_token_speed']:>6.2f} "
            f"{a['speedup']:>8.2f} {100 * a['cot_share']:>5.1f}% "
            f"{100 * a['answer_share']:>5.1f}% {100 * a['prefill_share']:>5.1f}%"
        )
    print(f"Amdahl limit (CoT -> 0, no per-token gain): {rep['amdahl_limit']:.2f}x")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit JSON instead of the text report")
    parser.add_argument("--loops", type=int, default=N_LOOPS)
    parser.add_argument("--kv-mode", choices=("per_loop", "last_loop"), default="per_loop")
    parser.add_argument("--seq-lens", default="512,2048,4096")
    parser.add_argument("--batch", default="1,16")
    args = parser.parse_args(argv)
    rep = build_report(
        seq_lens=[int(x) for x in args.seq_lens.split(",") if x],
        batches=[int(x) for x in args.batch.split(",") if x],
        loops=args.loops,
        kv_mode=args.kv_mode,
    )
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print_report(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
