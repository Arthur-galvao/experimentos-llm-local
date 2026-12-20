2026-12-20

# Megazord theoretical ceiling for Dory 1.0 4B

**Date anchor: 2026-12-20.** Model: `scripts/dory_megazord_math_bounds.py` (CPU-only, 0 CU,
stdlib only). Tests: `tests/test_megazord_math_bounds.py` — **52/52 PASS**. Every number in
this document is produced by that script; nothing here is hand-estimated.

Inputs fixed from `lib/dory.py` (`DoryConfig` defaults): vocab 131,072, hidden 2,560,
72 sublayers, intermediate 7,168, 16 heads / 4 KV heads / head_dim 256, untied embeddings,
16 input + 40 recurrent + 16 output sublayers, 2 loops, sliding window 1,024 on 3 of every
4 attention sublayers (42/56 = 75%).

---

## 1. Executive summary

| Claim | Number | Basis |
|---|---:|---|
| Exact parameter count | **3,975,229,440** (3.9752 B) | exact sum, §2 |
| BF16 weights | **7.95 GB** (7.40 GiB) | ×2 bytes/param |
| INT4 weights | **1.99 GB** | ×0.5 bytes/param |
| INT4 + F5 vocab 131k→32k | **1.74 GB** | §2 |
| Sublayers executed per token | **S(L) = 32 + 40L** → 112 at L=2 | identity, §3 |
| Single-stream L4 BF16 ceiling, T=2k | **26.7 tok/s** (39.6 L2-optimistic) | Roofline, §4 |
| Megazord, realistic (η-discounted) | **9.4×** token/latency product | §6 |
| × axis E (INT4+F5 bandwidth) | **36.4×** per-token product | §6 |
| Amdahl-limited, realistic | **19.0× wall** | §7 |
| Amdahl hard limit at CoT→0, no per-token gain | **15.71×** | §7 |
| Physical-ceiling row (all axes high) | **30.7× wall** | §7 |

The decisive finding: **after CoT collapses, the answer tokens and prefill are the serial
residue.** At CoT = 500 tokens the answer already takes 35% of the remaining wall time; at
CoT = 0 it takes 85% and prefill 15%. No token-side or per-token axis can beat that floor.

---

## 2. Exact parameter and byte accounting

Per sublayer (from the module definitions, biases off):

| Sublayer | Terms | Params |
|---|---|---:|
| Attention | q 10,485,760 + k 2,621,440 + v 2,621,440 + g 10,485,760 + o 10,485,760 + sqk 4,096 + s_gate 4,096 + α 2,560 | **36,710,912** |
| MLP | gate 18,350,080 + up 18,350,080 + down 18,350,080 + suv_gate 7,168 + suv_up 7,168 + α 2,560 | **55,067,136** |

| Component | Count | Params |
|---|---:|---:|
| Embeddings (131,072 × 2,560) | 131,072 × 2,560 | 335,544,320 |
| Attention sublayers | 36 | 1,321,592,832 |
| MLP sublayers | 36 | 1,982,416,896 |
| LM head weight (untied) | 131,072 × 2,560 | 335,544,320 |
| LM head logit_scale | 131,072 | 131,072 |
| **Total** | | **3,975,229,440** |

Byte accounting (weights; INT4 excludes per-group scales):

| Precision | Vocab 131,072 | Vocab 32,768 (F5) |
|---|---:|---:|
| BF16 / FP16 | 7.95 GB | 6.94 GB |
| INT8 | 3.98 GB | 3.47 GB |
| INT4 | 1.99 GB | **1.74 GB** |

F5 pruning removes 98,304 rows from each of the two untied matrices plus the logit scale:
**503,414,784 params** (12.7% of the model) with no change to the 72-sublayer body.

---

## 3. Sublayer executions and KV cache

`S(L) = 16 + 40·L + 16 = 32 + 40L`: the 40 recurrent sublayers are executed `L` times per
token. At L=2, **112 sublayer executions**; at L=1, 72; at L=4, 192. The recurrent block is
**3.67 GB in BF16**, which exceeds the L2 cache of all three devices (48 MB L4, 32 MB
RX 7600, 8 MB RTX 2060 SUPER) by ~76× or more. **The optimistic "L2-resident" bound is a
bound, not a plan**; the pessimistic VRAM re-read is the physically honest number.

KV cache, BF16, `2 × 4 KV heads × 256 head_dim = 4,096 bytes` per token per attention slot
(sliding layers capped at 1,024):

| Context T | `per_loop` (L=2) | `last_loop` (L=2) |
|---:|---:|---:|
| 512 | 112 MiB | 72 MiB |
| 2,048 | 280 MiB | 180 MiB |
| 4,096 | 392 MiB | 252 MiB |

Identities verified by the tests: `kv(last_loop, L) == kv(per_loop, L=1)`, and
`kv(per_loop, L) = A + L·R` is linear in `L`. Past T=1,024 only the 9 full-attention slots
grow, so KV growth is linear with a 4× smaller slope, not quadratic.

---

## 4. Roofline decode ceiling (tok/s)

`tok/s = min( batch · BW / (weights + batch · KV),  peak FLOPs / FLOPs-per-token )`.
On all three devices and every configuration tested, the bottleneck is **memory**; the
compute ceiling is never reached at batch 1.

| Device | BW | BF16 T=512 B1 | BF16 T=2k B1 | BF16 T=4k B1 | BF16 T=2k B16 | BF16 T=4k B16 | INT4 T=2k B1 | INT4 T=2k B16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Colab NVIDIA L4 | 300 GB/s | 27.1 | 26.7 | 26.4 | 306.8 | 273.9 | 99.0 | 645.6 |
| Local AMD RX 7600 | 288 GB/s | 26.0 | 25.6 | 25.4 | 294.5 | 262.9 | 95.0 | 619.8 |
| Lab RTX 2060 SUPER | 448 GB/s | 40.5 | 39.8 | 39.4 | 458.1 | 409.0 | 147.8 | 964.1 |

Parenthetical optimistic (recurrent block L2-resident), BF16 B1 T=2k: L4 **39.6**, RX 7600
**38.0**, 2060 SUPER **59.2** tok/s. The ceiling scales exactly with bandwidth
(RTX/L4 = 448/300) and falls slowly with context because weights dominate the stream.

### 4.1 Reality check: where 141–178 tok/s on L4 (vLLM BF16) sits

| Quantity | Value |
|---|---:|
| L4 single-stream BF16 ceiling, L=2, T=2k | 26.7 tok/s |
| Even at L=1 (all weights read once) | 41.2 tok/s |
| Reported vLLM BF16 throughput | **141–178 tok/s** |
| Ratio to single-stream L=2 ceiling | **5.3×–6.7×** |
| Implied batch size at T=2k | **≈ 6–8** |

**141–178 tok/s cannot be single-stream.** It is aggregate batched throughput (or a
different loop setting); the single-stream physical bound is 26.7 tok/s at L=2. Treat those
numbers as batch-sized throughput and compare them to the batch-16 ceiling (307 tok/s),
where they sit at 46–58%. That is the honest headroom statement: **~1.7–2.2× left to the
BF16 batched roofline, and ~2.1× on top of that from INT4+F5.**

---

## 5. Compute side

FLOPs per token = `2 · executed_params + attention matmuls`. At T=2,048, L=2 the attention
term is ~10% of the linear term (~13% at T=4,096), so the compute ceiling stays 32×
(INT4, RTX 2060 SUPER) to 377× (BF16, L4) above the memory ceiling on every device.
Quantization (E) is therefore a pure bandwidth multiplier until the dequantization cost
catches up — which the roofline says it has room to do.

---

## 6. Megazord equation

```
Speedup = [ A · (B1 · B2)^η_token ] · [ C · D^η_spec ] · E
η_token = 0.65   (token axes consume the same redundancy the guard already removed)
η_spec  = 0.90   (the draft model also runs the looped core)
E        = axis E, bandwidth ratio BF16/131k -> INT4/32k
```

| Axis | Mechanism | Low | Mid | High | Resource | Status |
|---|---|---:|---:|---:|---|---|
| A | CoT brevity / Think-Guard | 2.4 | 2.4 | 2.4 | tokens | verified local |
| B1 | Semantic density / Fathom-Code | 1.30 | 1.55 | 1.80 | tokens | projected |
| B2 | Dead-vocab macro-tokens | 1.12 | 1.18 | 1.25 | tokens | projected |
| C | Adaptive loops (Move 37 / F2 v2) | 1.30 | 1.42 | 1.556 | compute | verified / spec |
| D | Step-level speculative (ConfSpec) | 1.8 | 2.0 | 2.2 | latency | projected |
| E | Quantization + F5 pruning | 3.76 | 3.87 | 4.19 | bandwidth | derived |

- **C high = 1.556** is the F2 v2 arithmetic ceiling: `S(L2)/S(L1) = 112/72 = 1.5556`.
- **E** is the weight+KV byte ratio at T=2,048: **3.87×** (4.19× weights-only, 4.06× at
  T=512, 3.76× at T=4,096). It shrinks with context because KV stays BF16.

| Profile | Raw product | η-discounted | × E |
|---|---:|---:|---:|
| Conservative | 8.18× | **6.76×** | 26.2× |
| Realistic | 12.47× | **9.42×** | 36.4× |
| Physical ceiling | 18.49× | **12.86×** | 49.8× |

The raw product is not a speedup; the η-discounted column is. E is listed separately
because it is a per-token bandwidth multiplier, not a token-count axis.

---

## 7. Amdahl: what actually saturates

Decode-token equivalents: `time = 512·0.1 + CoT + 300` (prefill costs ~1/10 of a decode
token). Base is the HE+ gate, 5,465.6 tokens = 5,165.6 CoT + 300 answer.

| Scenario | CoT | s/token | Speedup | CoT share | Answer share | Prefill share |
|---|---:|---:|---:|---:|---:|---:|
| Base | 5,166 | 1.00 | 1.00× | 93.6% | 5.4% | 0.9% |
| A guard | 2,152 | 1.00 | 2.20× | 86.0% | 12.0% | 2.0% |
| A × C | 2,152 | 1.42 | 3.10× | 85.2% | 11.9% | 2.9% |
| A × C × D | 2,152 | 2.65 | 5.65× | 83.2% | 11.6% | 5.2% |
| A × C × D × E | 2,152 | 10.26 | 19.00× | 72.3% | 10.1% | 17.6% |
| Physical ceiling | 1,271 | 12.24 | **30.74×** | 57.8% | 13.7% | 28.5% |

The pure Amdahl tail as CoT is squeezed, at s = 1:

| CoT | Speedup | CoT share | Answer share | Prefill share |
|---:|---:|---:|---:|---:|
| 1,000 | 4.08× | 74.0% | 22.2% | 3.8% |
| 500 | 6.48× | 58.7% | 35.2% | 6.0% |
| 200 | 10.01× | 36.3% | 54.4% | 9.3% |
| 0 | **15.71×** | 0% | 85.4% | 14.6% |

**Hard limit at CoT→0 with no per-token gain: 15.71×.** Every further token-axis gain is
worth less than it looks, and the answer tokens (300) plus prefill become the dominant
serial cost. The only ways past it are per-token axes (C, D, E) or fewer/cheaper answer
tokens and prefill.

---

## 8. Where each axis saturates

| Axis | Saturates at | Why |
|---|---|---|
| A (guard) | 2.4× | minimum 16 reasoning tokens + the answer is irreducible |
| B (alphabet) | ~1.25× marginal | η = 0.65 against A: the guard already removed the redundant spans |
| C (loops) | 1.556× | F2 v2: 112/72 sublayer executions; below that L=1 |
| D (speculation) | 2.2× | draft acceptance under 42/56 sliding-window verification |
| E (bandwidth) | 4.19× weights-only | KV stays BF16, so 3.87× at T=2k and 3.76× at T=4k |
| Amdahl | 15.71× at s=1 | prefill + answer residue; only per-token speed moves it |

The stack is real but sub-multiplicative. A realistic **9.4× token/latency product**,
**19× Amdahl-limited wall speedup**, and a **30.7× physical ceiling** is the honest picture;
the 36–50× figures are per-token products that ignore the serial residue.

---

## 9. Reproduce

```bash
python scripts/dory_megazord_math_bounds.py          # text report
python scripts/dory_megazord_math_bounds.py --json   # machine report
python -m unittest tests.test_megazord_math_bounds   # 52 tests
```

The test suite pins the exact parameter count, sublayer counts, `S(L) = 32 + 40L`,
KV identities (`last_loop(L) == per_loop(1)`, linearity in L, sliding-window cap),
Roofline identities (`bytes = weights + batch·KV`, `tok/s = min(memory, compute)`,
bandwidth scaling, batching amortization, L2-resident upper bound), Megazord ordering
and discount behavior, the quantization-multiplier identity, Amdahl monotonicity and
limits, and CLI execution in both output modes.
