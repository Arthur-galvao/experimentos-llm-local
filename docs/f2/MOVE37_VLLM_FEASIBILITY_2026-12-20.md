# Move 37 (`l1_think_l2_code`) in vLLM: feasibility study

**Date:** 2026-12-20 · **Model:** Dory 1.0 4B · **vLLM:** PR #60149 (`vllm/model_executor/models/dory.py`)
**Scope:** read-only on code. Files read: `scripts/patch_vllm_dory.py`, `scripts/eval_move37_ood_gate.py`,
`scripts/eval_ood_ablations_vllm.py`, `lib/dory.py`, `lib/gen.py`, `tests/fixtures/vllm_dory_pr60149.py`
(the PR's `dory.py`), `RESULTADOS_F0.md`.

**Verdict: GO on the Two-Phase vLLM Split. NO-GO on mixed loop depths inside one vLLM batch.**

---

## 1. How vLLM PR #60149 executes Dory's recurrent loops today

Loop depth is an **engine-build-time constant**, unrolled in Python, not a runtime value:

| Fact | Location |
|---|---|
| `self.num_loops = config.n_recurrent_loops` read once in the backbone constructor | `tests/fixtures/vllm_dory_pr60149.py:237` |
| Only the 40 recurrent layers get `num_loops=self.num_loops`; input/output layers get 1 | `tests/fixtures/vllm_dory_pr60149.py:249` |
| In `per_loop` KV mode each recurrent attention layer builds **`num_loops` separate `Attention` modules** with virtual layer indices `loop_idx * num_hidden_layers + layer_idx` | `tests/fixtures/vllm_dory_pr60149.py:109-133` |
| The loop itself is a plain Python `for i in range(self.num_loops)`: `combined = justnorm(state + input_h)`, run the 40 recurrent layers with `loop_idx=i`, `state = justnorm(h)`; input block once before, output block once after | `tests/fixtures/vllm_dory_pr60149.py:265-280` |
| Attention dispatch: `self.attn[loop_idx if self.per_loop_kv else 0](q, k, v)` | `tests/fixtures/vllm_dory_pr60149.py:155` |
| The whole backbone is `@support_torch_compile` → the loop is unrolled into a static graph captured by CUDA graphs | `tests/fixtures/vllm_dory_pr60149.py:232` |
| Loop count is injected via `hf_overrides={"n_recurrent_loops": k, "recurrent_kv_cache_mode": ...}` at engine creation | `lib/gen.py:20-35`; engine call `scripts/eval_ood_ablations_vllm.py:242-249` |
| The engine cache is keyed by `(model, n_loops, kv_mode, max_model_len)` → **one engine per loop count** | `lib/gen.py:680`; stated in `RESULTADOS_F0.md:78` |
| `patch_vllm_dory.py` patches **weight loading only** (SupportsQuant/GPTQ), not the loop machinery | `scripts/patch_vllm_dory.py:25-157` |

So: L=1 and L=2 are two different compiled engines. Nothing in the forward path can look at a request and decide "this sequence has finished thinking".

---

## 2. Mixed loop depths per sequence in one batch? **No.**

A batch where sequence A runs L=1 and sequence B runs L=2 would require per-request control flow inside `DoryBackbone.forward`, and none of the pieces exist:

1. **No per-request metadata reaches the model.** `DoryBackbone.forward` takes only `input_ids, positions, inputs_embeds` (`tests/fixtures/vllm_dory_pr60149.py:255-260`). Loop count was frozen at `__init__` (`:237`) and is unrolled under `@support_torch_compile` (`:232`); a data-dependent loop count is a graph break and kills CUDA-graph capture for the decode path.
2. **`per_loop` KV makes a mixed batch *incorrect*, not just slow.** Loop 1 owns a disjoint set of cache blocks (`:113-117`). Think tokens are never processed by loop 1, so their loop-1 slots are **unwritten/uninitialized**. Any loop-1 query attending over think positions reads garbage. In `last_loop` mode the shared slot holds loop-0 KV for think tokens (the HF semantics, `scripts/eval_move37_ood_gate.py:76`), but then a per-sequence decision "run loop 1 or not" is still needed inside one graph.
3. **The scheduler has no notion of a per-request loop count.** It is an engine-level `hf_overrides` field (`lib/gen.py:23-35`), one engine per `k` (`lib/gen.py:680`).
4. To make it work you would need: a request flag, two sub-forwards per step (loop-0 for all, loop-1 for the subset), phase-aware attention metadata over two cache sets, zero-fill of unused slots, and two graph shapes. That is a fork of the model *and* the attention metadata, to save a fraction of one loop.

**The Two-Phase Split instead** (Phase 1: engine `n_loops=1`, `stop_token_ids=[13]` → all CoTs batched; Phase 2: engine `n_loops=2`, prompt = `prompt + cot + "</think>"` → all code answers batched) keeps every request in a batch at the *same* loop depth, so both phases are ordinary, fully batched, fully CUDA-graph-captured vLLM runs. This exact two-stage generate pattern already exists in the repo (the min-think guard, `scripts/eval_ood_ablations_vllm.py:360-429`), just with one engine; here it is two engines from the cache key at `lib/gen.py:680`.

**Equivalence of two-phase vs true per-token Move 37 (close, not exact):**

* Loop 0 of an L=2 run is **identical in exact arithmetic** to the L=1 run: at `i=0`, `state = input_h`, so `justnorm(state + input_h) = justnorm(input_h)` (scale-invariant), and the whole loop-0 trajectory, hence loop-0 KV, is the same (`lib/dory.py:852-858`, fixture `:270-275`). Only **loop 1** of the CoT is genuinely new work.
* Differences: (a) true Move 37 processes `</think>` at L1 (the step that predicts it is think), two-phase re-prefills it at L2; (b) true Move 37's loop-1 queries attend loop-0 KV of CoT tokens (`last_loop`) or nothing (`per_loop`), two-phase attends loop-1 KV recomputed at L2; (c) at T>0 the RNG stream after the split differs (greedy is exactly pairable).
* Empty CoT is handled naturally (Phase 1 emits only `</think>`); CoT truncated without `</think>` must be flagged and dropped from Phase 2.
* Note an existing parity gap: the HF gate runs `last_loop` (`scripts/eval_move37_ood_gate.py:76`) while the vLLM OOD script runs `per_loop` (`scripts/eval_ood_ablations_vllm.py:60`). Worth aligning before claiming equivalence.

Recommend validating with: first-code-token top-1 agreement / KL between true HF Move 37 and a two-phase HF emulation, plus paired pass@1 on 30-50 problems.

---

## 3. KV-cache and FLOP math: true Move 37 vs Two-Phase Split

Units: L1 = `n_in+n_rec+n_out` = 16+40+16 = **72** sublayers/token, L2 = **112** (`scripts/eval_move37_ood_gate.py:373-378`). With 4.0B params, 1 sublayer-token ≈ 2·4.0e9/72 ≈ **0.111 GFLOP**. Per problem, after the prompt prefill (T_p, ~300 tokens), with **T_cot** think tokens and **T_code = 250** code tokens:

| Scheme | Work per problem |
|---|---|
| True Move 37 (per-token, hypothetical) | `72·T_cot + 112·T_code` |
| Two-phase | `72·T_cot` (Phase 1) `+ 112·(T_p + T_cot + 1)` (Phase 2 prefill) `+ 112·T_code` (Phase 2 decode) |
| Plain L2 baseline | `112·(T_p + T_cot + T_code)` |

* **Extra work of two-phase vs true Move 37** = `112·(T_cot+1) + 40·T_p` sublayer-tokens.
  T_cot=1500 → **180k sublayer-tokens ≈ 20.0 TFLOP**; T_cot=2000 → **236k ≈ 26.2 TFLOP**.
* **Decode saving from thinking at L1** = `40·T_cot`: 60k (6.7 TFLOP) / 80k (8.9 TFLOP).
  Ratio = 112/40 ≈ **2.8×**: in raw FLOPs the recompute costs more than the L1 thinking saves.
* **Why it still wins**: the recompute is a dense batched *prefill* (compute-bound, high MFU), while the saved work is *decode* (memory-bound: every step re-reads the ~8 GB of weights regardless of loop count). Phase 2 prefill totals for 542 problems: **12.2 PFLOP** (T_cot=1500) / **15.5 PFLOP** (2000).
* **KV cache** (`per_loop`, 36 attention layers, 4 KV heads × 256 dim × 2 (K,V) × 2 bytes = 4 KB/token/layer): L1 = 144 KB/token, L2 = **288 KB/token** (2×, `tests/fixtures/vllm_dory_pr60149.py:109-133`). At 2k context: 288 MB vs 576 MB per sequence → on an L4 (~13 GB free KV) ≈ 45 concurrent seqs at L1, ≈ 22 at L2. `last_loop` halves L2 KV but changes semantics.

**Wall-clock estimate** (542 problems; prefill assumed 40% MFU, decode memory-bound ~35 ms/step on L4):

| T_cot | L4 (121 TFLOPS peak, 300 GB/s) | A100-80G (312 TFLOPS, 2 TB/s) |
|---|---|---|
| 1500 | prefill 252 s + P1 decode 52 s + P2 decode 9 s ≈ **5.2 min** | ≈ **1.8 min** |
| 2000 | 321 + 70 + 9 ≈ **6.7 min** | ≈ **2.2 min** |

So "~4 minutes" is realistic on A100-class hardware, or on L4 if T_cot≈1500, MFU ≥50%, or the two phases overlap across engines (then wall time ≈ max(phase1, phase2) ≈ phase-2 prefill). On L4 at T_cot=2000, budget ~7 min, not 4. Actual OOD CoTs are longer (Base L2: 5.3k HE+ / 4.2k MBPP+, `RESULTADOS_F0.md`): at T_cot=4000 Phase-2 prefill alone is ~11 min on L4, so cap the Phase-1 budget or use bigger hardware.

---

## 4. Verdict and implementation blueprint (v1, no fork)

**GO: Two-Phase vLLM Split.** No-GO: mixed loop depths in one batch.

1. **Engines.** Two `_get_or_create_vllm_engine` calls (`lib/gen.py:661`) with `n_loops=1` and `n_loops=2`, `recurrent_kv_cache_mode="per_loop"`, `max_model_len = prompt + max_new + slack`, `gpu_memory_utilization=0.90`, prefix caching and chunked prefill on. The cache holds one engine (`lib/gen.py:675-707`): either run phases sequentially (release/rebuild, ~1-2 min reload) or hold both on an 80 GB GPU.
2. **Phase 1 (L=1).** `format_chat_prompt(..., enable_thinking=True)`; `SamplingParams(temperature=1.0, top_p=0.95, max_tokens=cot_budget, stop_token_ids=[think_close_id], include_stop_str_in_output=True, skip_special_tokens=False, seed=...)`. Keep per-problem text + token ids. `think_close_id` resolved as in `scripts/eval_ood_ablations_vllm.py:185-207` (13 for Dory).
3. **Phase 2 (L=2).** Only for `finish_reason == "stop"` with `</think>` in the text: prompt = `prompt + cot + "</think>"`; `max_tokens=code_budget`, same sampling, stop on EOS / `<|im_end|>`. Flag length-truncated CoTs as `truncated` and skip them.
4. **Grade** post-`</think>` text with the existing path (`scripts/eval_ood_ablations_vllm.py:332-341`, `split_cot_and_answer` at `:438`), on HE+ 164 and MBPP+ 378.
5. **Before the full run,** equivalence check on 30-50 problems: true HF Move 37 vs two-phase HF emulation (first-code-token agreement, paired pass@1). Align `kv_cache_mode` between HF (`last_loop`, `scripts/eval_move37_ood_gate.py:76`) and vLLM (`per_loop`, `scripts/eval_ood_ablations_vllm.py:60`) or report both.
6. **Optional v2 saving (needs a model fork, not v1):** loop-0 KV of the CoT is identical between Phase 1 and a Phase 2 prefill, so a Phase-2 prefill that reuses it and computes only loop 1 would cut Phase-2 prefill by 72/112 ≈ **64%** (12.2 → 4.4 PFLOP at T_cot=1500). Not available through stock vLLM block tables across engines; note it as a follow-up.
7. **Report** per-mode pass@1, CoT/code token counts, wall time and tok/s, paired with the L2 baseline; no background processes left running.
