# Two-Axis Compression of a Latent-Recurrent Looped Language Model: Chain-of-Thought Length and Recurrent Depth in Dory 1.0 4B

**Draft status:** structured scientific draft synthesizing only verified empirical results recorded in the repository ledgers listed in the Evidence Provenance note at the end. No number in this draft is extrapolated beyond its declared protocol. Results that have been run as pipeline smoke tests but not as publishable paired gates are marked `[PENDING]`, as are the uncensored out-of-distribution (OOD) evaluations still outstanding (the 126-problem `custom_quick` suite and LCB/SciCode; the 2026-12-16 OOD vLLM HumanEval+/MBPP+ evaluation of F1c and the 2026-12-20 eight-arm OOD sweep are complete, Section 4.5).

---

## Abstract

Latent-recurrent (looped) language models offer two orthogonal compression axes that are usually studied in isolation: the *depth* of recurrent computation applied to each token, and the *length* of the chain-of-thought (CoT) generated before an answer. We study both axes in Dory 1.0 4B, a 4B-parameter nGPT looped model, under a paired, anti-benchmaxxing protocol in which training uses TACO problems only and evaluation uses held-out OOD suites. First, varying recurrent loop count at fixed token budget (`custom_v3`, $n=126$, 81,920-token budget, 0% truncation) shows that two loops improve pass@1 over one loop (0.9127 vs.\ 0.8492), while four loops add nothing over two (0.9127 vs.\ 0.9127); at equal *compute* (layer-tokens), however, one loop dominates throughout the measurable range, indicating that extra loops are paid for on every token without shortening CoT. Second, we compress CoT length by cascade self-distillation (F1a: 339 solved problems distilled to 338 shortest-correct examples) followed by LoRA SFT (F1b, $r=16$, A100, 8,192 context). On the paired fast gate (`custom_quick`, $n=18$, 4,096-token cap, identical sampling), F1b merged and the base model at two loops tie exactly on pass@1 (0.3889 vs.\ 0.3889; 18/18 per-problem concordant), while mean CoT falls 18.4% overall — driven almost entirely by the easy tier ($-71.5\%$ mean CoT, with 2/6 easy problems answered with empty CoT, both correct). This fast-gate comparison is budget-censored (11/18 truncated in both models) and is **not** a final capability claim. Dr.\ GRPO length-RL (F1c, 10-step) on the same fast gate preserves pass@1 exactly (0.3889, 18/18 concordant vs.\ base L2 and F1b) while extending the easy-tier effect to complete CoT elimination (6/6 spontaneous empty-CoT, $-100\%$ mean CoT) and $-25.5\%$ overall CoT, under the same 4K censoring caveat. Move 37 phase-asymmetric routing (`L1`-think $\rightarrow$ `L2`-code) cuts effective layers/token by 30.2% at $1.42\times$ decode throughput on built-in coding prompts; its functional OOD pass@1 remains `[PENDING]`. Two speculative inference-time mechanisms — a parallel L1$\rightarrow$L2 draft/verify scheme ("Floodgates") and an nGPT geodesic velocity exit gate — are refuted by direct measurement, as is zero-shot direct logit-lens early exit (F2: 0.0% probe/final top-1 agreement), and are reported as negative results; a zero-train spherical hyper-token substitution gate is inconclusive (negative controls reach the same near-ceiling scores). On OOD EvalPlus via vLLM (PR #60149; $L{=}2$, $T{=}1.0$, `top_p=0.95`, `max_new_tokens=16000`, 141.2–178.4 tok/s on L4), F1c s10 trades pass@1 for a large token reduction vs F0 Base L2 (gate rows): HumanEval+ ($n=164$) 0.9024 $\rightarrow$ 0.8598 ($-4.27$ pp) with CoT $5{,}315.6 \rightarrow 958.8$ ($-81.96\%$) and total $5{,}465.6 \rightarrow 1{,}226.0$ ($-77.57\%$, $4.46\times$), 0% truncated, 47.56% empty-CoT; MBPP+ ($n=378$) 0.7857 $\rightarrow$ 0.7222 ($-6.35$ pp) with CoT $4{,}150.0 \rightarrow 707.8$ ($-82.95\%$) and total $4{,}216.0 \rightarrow 853.8$ ($-79.75\%$, $4.94\times$), 0% truncated for F1c (Base 1.32%, 5/378), 48.68% empty-CoT (Section 4.5). The accuracy drop is concentrated in spontaneous `nothink` (zero-CoT) answers: conditional on emitting CoT, F1c exceeds Base L2 on both suites at a fraction of the token budget, while zero-CoT answers supply 73.9% (HE+) / 70.5% (MBPP+) of all failures — a bimodal premature-`nothink` failure mode shaped in part by length pressure (`len_alpha=0.3`). A seven-arm OOD sweep (Base L2, F1b, F1c, F1b+F3-Prompt, F1c+Think-Guard16, F3-Structural-Clean, Fathom-Code) attributes the mode: F1b alone already emits empty CoT on 43.90% (HE+) / 40.48% (MBPP+) of problems, so Dr.\ GRPO is not its sole cause; a 16-token inference-time end-of-think guard (F1c+Think-Guard16) eliminates empty CoT and recovers Base accuracy (HE+ 0.9146 vs.\ 0.9024, $+1.22$ pp; MBPP+ 0.7857 vs.\ 0.7857, $0.00$ pp) at $-59.38\%$ / $-58.08\%$ total tokens ($2.46\times$ / $2.39\times$), while heuristic structural pruning (F3-Structural-Clean) is a documented negative (HE+ 0.8476, MBPP+ 0.7011); the extreme-compression Fathom-Code LoRA (CoT 121.7 / 115.5, 0% empty) reaches $15.50\times$ / $16.35\times$ token reduction at 0.7073 / 0.5661 pass@1, the Pareto endpoint that locates the guard near the knee. `[PENDING]` The uncensored 126-problem `custom_quick` evaluation, Move 37 functional OOD pass@1, LCB/SciCode, and a powered perturbation check remain outstanding (Section 4.6).

**Keywords:** looped transformers; latent recurrence; chain-of-thought compression; self-distillation; LoRA SFT; GRPO; test-time compute; speculative decoding; negative results

---

## 1. Introduction and Research Questions

### 1.1 Motivation

A looped (weight-tied recurrent) language model reuses the same transformer block stack multiple times per token. It therefore exposes a compute axis that conventional feed-forward models do not: *recurrent depth* — how many times the latent state is iterated before a token is emitted. Independently, reasoning models expose a *generation-length* axis: how many CoT tokens are produced before the final answer. Both axes consume the same finite resource (inference compute per solved problem), but they are rarely optimized jointly, and neither is free: extra loops multiply the cost of *every* token, while long CoT multiplies the number of tokens to which that cost applies. Total compute per item is, to first order,

$$
\text{layer-tokens} \;=\; \text{(total tokens)} \times \text{(effective layers)} = \text{(total tokens)} \times \text{(effective layers per loop pass)} \times L,
$$

where $L$ is the recurrent loop count. Compression can therefore be sought along either factor — fewer tokens, fewer loops, or a routed mixture of both — and a claim of "compression" is only meaningful when accuracy, token count, *and* compute are reported together under an identical protocol.

### 1.2 Research questions

- **RQ1 (loop-depth axis).** At fixed token budget and at fixed compute, how does pass@1 vary with recurrent loop count $L \in \{1, 2, 4\}$, and does extra depth shorten CoT enough to pay for itself?
- **RQ2 (CoT-length axis).** Can cascade self-distillation plus short-CoT SFT (F1a $\rightarrow$ F1b) reduce generated CoT length at constant pass@1, and on which difficulty tiers does the reduction occur?
- **RQ3 (length-RL axis).** Does Dr.\ GRPO length-reward fine-tuning on top of F1b (F1c) further reduce tokens conditional on passing, without inducing premature answer emission on hard problems? On the censored fast gate, yes on easy problems (all six emit empty CoT; Section 4.4); on uncensored OOD EvalPlus it does so at a 4.46–4.94$\times$ total-token reduction but induces (or inherits from F1b) a premature-`nothink` failure mode concentrated in zero-CoT answers; a 16-token end-of-think guard removes that mode and recovers Base accuracy at $2.39$–$2.46\times$ token reduction (Section 4.5). Uncensored confirmation on the 126-problem suite remains `[PENDING]` (P3).
- **RQ4 (inference-time routing).** Can loop depth be routed by generation phase (e.g., shallow loops while thinking, deeper loops while coding — "Move 37"; or adaptively per token — F2) to recover the accuracy of $L{=}2$ at a cost closer to $L{=}1$? Move 37 recovers a measured compute/throughput saving (Section 4.4), and its two-phase vLLM arm now measures functional OOD pass@1 (89.02% HE+ / 76.46% MBPP+ at $3.56\times$ / $3.76\times$ compute reduction, Section 4.5); the F2 direct per-token probe is refuted (Section 5.2).

### 1.3 Contributions and honest scope

1. A compute-matched characterization of the loop axis (equal-token *and* equal-layer-token comparisons, with exact McNemar tests and paired bootstrap intervals where item-level data exist).
2. A paired F1b-vs-base fast-gate result with an explicit censoring caveat, a per-tier breakdown, and a CoT autopsy that delimits what the saved outputs can and cannot support.
3. Refuted mechanisms and heuristics, reported with the numbers that killed them (Floodgates parallel drafting, the nGPT geodesic exit gate, the F2 direct probe, and heuristic language pruning for F3), so that the design space is narrowed rather than silently pruned.
4. An explicit `[PENDING]` registry (Section 4.6) separating finished gates from smoke tests and unrun evaluations, an OOD premature-`nothink` failure attribution (Section 4.5), and recorded contamination / perturbation audits (Sections 3.2, 4.5). Nothing in this draft should be cited for the pending items.

---

## 2. Background (minimal)

Dory 1.0 4B is a looped model in the style of latent-recurrent transformers with nGPT-style parameterization (normalized hidden states / hyperspherical geometry). Recurrence is applied in the latent stream: the same block stack is iterated $L$ times per token, so quality-per-token can rise with $L$ while cost-per-token rises proportionally. The training-side compression pipeline follows the now-standard "sample many modes, keep the shortest correct" self-distillation recipe: a cascade of prompting modes with increasing CoT budgets generates candidate solutions; the shortest correct sample per problem becomes supervised data for compressing the model's *own* distribution, rather than distilling from a larger teacher. Length-RL (GRPO with a token-length penalty) is used afterwards, if at all, as a policy-shaping stage on top of the SFT model. This draft does not re-derive looped-model theory; it reports measurements.

---

## 3. Methodology

### 3.1 Model: Dory 1.0 4B nGPT looped architecture

- Base model: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (4,007,669,760 total parameters).
- Architecture (looped): $16 + 40 \times L + 16$ layers, i.e., a 16-layer stem, a 40-layer recurrent block iterated $L$ times, and a 16-layer head; $L \in \{1, 2, 4\}$ denotes the loop configurations compared ("L1", "L2", "L4").
- For compute accounting we use the repository's effective-layer proxy, $\text{eff\_layers} = 36 / 56 / 96$ for $L = 1 / 2 / 4$ (the `8 + 20k + 8` effective-layer model), giving $\text{layer-tokens} = \text{total tokens} \times \text{eff\_layers}$. Measured latencies track this proxy (Section 4.1).
- Loop configurations are selected at inference via `n_loops` with `kv_cache_mode=per_loop` unless otherwise stated.

### 3.2 Anti-benchmaxxing evaluation protocol

To prevent test-set adaptation and protocol shopping, the project uses a fixed discipline:

- **Train/test separation.** Training data (F1a cascade, F1b SFT, F1c GRPO rollouts) are drawn from TACO problems only. TACO is never used as an evaluation gate.
- **OOD gates.** Model selection uses the OOD `custom_quick` suite (fast gate, $n=18$: 6 easy / 6 medium / 6 hard) and, for publishable claims, the full 126-problem custom suite plus the `eval_gate` public benches (LiveCodeBench, HumanEval+, MBPP+, SciCode).
- **Paired comparisons only.** Every comparison holds fixed: problem set, sampling (official F0: temperature $1.0$, `top_p=0.95`, `top_k=0`, `presence_penalty=0.0`, `seed=42`), prompt budget, and `n_loops$. Levels are never compared across protocols (`custom_v1`/`v2`/`v3`/`v4`, `custom_quick` $q18$ vs.\ the 126-problem suite) or across caps (4,096 vs.\ 81,920).
- **Truncation counts as failure**, and token savings are reported conditional on passing where the data allow. A compression gain counts only if it beats the no-training baseline of *selecting the shortest correct sample* (Section 3.4).
- **Statistics.** Paired item outcomes are tested with exact two-sided McNemar; paired bootstrap 95% CIs use 20,000 resamples for the loop-axis/E1_E4 tests (Section 4.1) and 10,000 resamples for the q18 paired gates (Sections 4.3–4.4) (seed 42) where item-level results exist. Where no Base per-problem rows exist (OOD HE+/MBPP+, Section 4.5), deltas are reported unpaired and no McNemar statistic is fabricated.

**Contamination audit (2026-12-16, 0-CU; `docs/status/CONTAMINATION_AUDIT_2026-12-16.md`).** Train prompts (878 rows over a 500-problem TACO-derived pool; stdin/stdout style) were compared against the custom OOD suites (quick $n=126$ and full $n=504$; function style, `taco/*` vs `easy|medium|hard/*` task-id namespaces disjoint) under normalized exact matching and word-shingle Jaccard/containment (raw and header-stripped): **0 exact matches, 0 pairs above 0.2 Jaccard/containment at 8- or 13-grams, 0 shared 13-grams, 0/17 OOD `entry_point`s occurring in any train prompt, and maximum 8-gram containment 0.0108** (maximum Jaccard 0.0019; the single shared 8-gram is the generic phrase "one can be obtained from the other by" across unrelated problems). The recorded fast-gate artifacts likewise show no benchmaxxing markers (no pass with empty/broken or truncated code; no `assert`/`test` text in CoT previews); generated code was not saved, so code-level cheating cannot be excluded from those artifacts alone. **HE+/MBPP+ OOD contamination audit (2026-12-16, 0-CU; `docs/status/CONTAMINATION_AUDIT_OOD_2026-12-16.md`).** Against the same 500-problem deduplicated training pool: HE+ ($n=164$, 82,000 pairs) **0 exact matches, 0 shared 13-grams, maximum 8-gram containment 0.0405, 0 pairs >0.2**; MBPP+ ($n=378$, 189,000 pairs) **0 exact matches, 0 shared 13-grams, maximum 8-gram containment 0.1667 (numeric sequences only), 0 pairs >0.2**; 20 coincidental generic `entry_point` hits (11 HE+ + 9 MBPP+) manually verified as **0 true leaks**. This supersedes the previous "not assessable locally" verdict: EvalPlus prompts are now fetched from the official releases, verified, and cached.

### 3.3 F1a: cascade self-distillation (data selection, no training)

A cascade of generation modes with increasing CoT allowance is run over 500 TACO problems: `nothink` (no CoT), `efficient` (compressed CoT), `full` (uncompressed CoT), and anti-truncation rounds at 12k/20k caps for problems still unsolved. A problem enters the solved set if any recorded sample passes. From the 339 solved problems, the selection policy `seer_shortest_correct` (empty-CoT fraction target 0.2) keeps one shortest-correct example per problem; one solved problem had no usable sample (`taco/1279`), yielding **338 SFT examples** (Section 4.2). This selection step alone banks a no-training length reduction (Section 4.2); F1b must beat it to count as a win.

### 3.4 F1b: short-CoT SFT with LoRA (A100, 8K)

The 338 selected examples are used for supervised fine-tuning of the base model (merged evaluation vs.\ base L2):

- Hardware/context: NVIDIA A100-SXM4-40GB, `max_seq_len=8192`.
- Adapter: LoRA $r=16$, $\alpha=32$, dropout $0.05$, target modules `down_proj, g_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj`; 32,440,320 trainable / 4,007,669,760 total parameters (0.81%).
- Schedule: 2 epochs, lr $2\times10^{-4}$, seed 42, micro-batch 1, grad-accum 8, gradient checkpointing on. Of 338 dataset lines, 18 exceeded 8,192 tokens and were skipped, leaving **320 effective training examples** and 80 optimizer steps.
- Evaluation of the merged adapter uses the paired fast gate of Section 3.2 (`custom_quick`, $n=18$, `max_new_tokens=4096`, `n_loops=2`, backend `hf`).

### 3.5 F1c: Dr. GRPO length-RL on top of F1b

F1c applies Dr. GRPO (group-relative advantage $r_i - \mathrm{mean}(r)$, no std normalization) with a length-shaped reward on the F1b adapter: group size 4, `lr=5e-6`, `kl_beta=0.04`, `len_alpha=0.3`, `l_ref=1024`, `free_tokens=512`, `lam=0.2`, temperature matched to the gate's official sampling, $L{=}2$ (`per_loop`). Reward-design constraints derived from the F1b autopsy (Section 4.3) require length bonuses to be gated on `passed=True` and non-truncation, with budget tightened by tier rather than globally. The 10-step run on an L4 GPU (Section 4.4, Appendix A) was first validated as a pipeline smoke test; the resulting s10 checkpoint has now also been evaluated on the paired fast gate (`custom_quick` $n=18$, 4,096-token budget, $L2$, $T=1.0$, `top_p=0.95`; Section 4.4). That gate is budget-censored (same caveat as F1b, Section 6) and is not an uncensored capability claim.

### 3.6 Inference-time loop routing: Move 37 and F2 adaptive loops

Two inference-time ideas route loop depth instead of fixing it globally:

- **Move 37 (`L1`-think $\rightarrow$ `L2`-code).** Generate the CoT ("think") segment at $L{=}1$ and switch to $L{=}2$ for the code segment. Rationale: RQ1 shows $L{=}2$ buys accuracy over $L{=}1$ at equal tokens, but the purchase may only be needed where the answer is materialized. Measured on F1b ($n=6$ built-in coding prompts, greedy, 2,048-token cap; Section 4.4) it reduces effective layers/token and raises decode throughput. The two-phase vLLM arm (F1c + guard 16) now measures functional OOD pass@1 on EvalPlus: 89.02% HE+ / 76.46% MBPP+ at 0% empty-CoT and $3.56\times$ / $3.76\times$ compute reduction (Section 4.5); sandboxed `custom_quick` pass@1 is still outstanding.
- **F2 adaptive loops.** Per-token adaptive loop allocation probed directly from the post-first-loop latent (`lm_head(h_loop1)`, confidence threshold 0.85), alongside a spherical/geodesic exit signal in nGPT latent space. Both the geodesic gate and the direct probe are refuted (Section 5.2); no working F2 early-exit rule is claimed.

### 3.7 Speculative parallel drafting (Floodgates) — evaluated and rejected

"Floodgates" drafts $K=8$ tokens in parallel with a shallow ($L{=}1$) pass under a mask, then verifies them with the full $L{=}2$ model, hoping draft/target agreement is high enough ($\approx$90.5% at acceptance $a\approx0.9$ in the motivating theory) to repay draft+verify cost. It is described here because it was run and rejected on measurement (Section 5.1); it is not part of the proposed method.

### 3.8 Systems/engineering: lossless HF decode optimizations

The HF decode path in `lib/dory.py` + `lib/gen.py` applies three optimizations that do not change the model's logits (up to floating-point associativity): (i) a sliding-window KV cap of 1,024 tokens on 42/56 cache slots, bounding decode-time KV memory/attention cost; (ii) SDPA with `enable_gqa=True`, exploiting grouped-query attention rather than materializing expanded KV heads; and (iii) `logits_to_keep=1`, computing lm_head logits only for the last position during incremental decode. Parity was verified on CPU: maximum absolute logit difference $\le 1.49\times10^{-8}$ (fp32) across optimized paths, and 0.000e+00 for `logits_to_keep=1`. These are systems optimizations only; they do not by themselves support any accuracy or compression claim, and protocol comparisons in this draft hold backend fixed within each paired gate.

---

## 4. Empirical Results

### 4.1 RQ1 — The loop axis: equal tokens vs.\ equal compute

**Headline protocol `custom_v3`** (126 problems, 81,920-token budget, 0% truncated, identical sampling; only $L$ varies). Because nothing truncates, pass@1 here is not budget-censored — this is the cleanest loop comparison in the repository. (No item-level dump exists for `custom_v3`, so no McNemar $p$-value can be computed for it; testing is done on the public benches below.)

| Config | eff. layers | pass@1 | $\Delta$ vs L2 | CoT mean | Total mean | Layer-tokens/item | Layer-tokens/solved | pass@1 per 1M layer-tokens | Measured tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dory L1 | 36 | 0.8492 | $-0.0635$ | 12,304 | 12,528 | 451,002 | 531,087 | 1.88 | 1,213 |
| Dory L2 | 56 | 0.9127 | $+0.0000$ | 10,460 | 10,676 | 597,837 | 655,022 | 1.53 | 927 |
| Dory L4 | 96 | 0.9127 | $+0.0000$ | 10,344 | 10,572 | 1,014,905 | 1,111,984 | 0.90 | 535 |

Readings: (i) at equal tokens, $L2 > L1$ by +6.3 pp (`custom_v3`); (ii) $L4$ adds +0.0 pp over $L2$ for +71% layer-FLOPs/token; (iii) token counts are essentially flat across $L$, so every extra loop is paid on ~100% of tokens; (iv) accuracy-per-compute peaks at L1 (1.88 vs.\ 1.53 vs.\ 0.90). The older truncation-bound protocols (`custom_v1`/`v2`, 16k budget) are not level-comparable, but all three protocols agree on the ordering $L2 \ge L4 > L1$.

**Paired public-bench tests** (`eval_quick`, item-level, truncated = fail; exact two-sided McNemar; paired bootstrap 95% CI, 20,000 resamples):

| Bench | Comparison | $\Delta$ pass@1 | McNemar $p$ | Bootstrap 95% CI | Verdict |
|---|---|---:|---:|---|---|
| LCB v6 quick ($n=200$) | L2 vs L1 | $+0.0800$ | 0.0015 | $[+0.0350;\ +0.1300]$ | L2 $>$ L1 (sig.) |
| LCB v6 quick ($n=200$) | L4 vs L2 | $-0.0250$ | 0.3018 | $[-0.0650;\ +0.0100]$ | no difference |
| LCB v6 quick ($n=200$) | L4 vs L1 | $+0.0550$ | 0.0347 | $[+0.0100;\ +0.1050]$ | L4 $>$ L1 (sig.) |
| HumanEval+ ($n=164$) | L2 vs L1 | $-0.0305$ | 0.2266 | $[-0.0732;\ +0.0061]$ | no difference (saturated) |
| HumanEval+ ($n=164$) | L4 vs L2 | $+0.0000$ | 1.0000 | $[-0.0366;\ +0.0366]$ | no difference |

Raw pass@1 (`eval_quick`): HumanEval+ — L1 0.9451, L2 0.9146, L4 0.9146; LCB v6 quick — L1 0.4550, L2 0.5350, L4 0.5100. The only significant loop effect is $L2 > L1$. (Cross-check: an earlier internal note reports $p=0.002$ for L2$>$L1 on the same LCB set, reproduced here within rounding; its $p=0.68$ for L4 vs L2 does not reproduce — recomputation from item-level files gives $p=0.30$; the conclusion is unchanged. Absolute LCB levels are upper bounds due to a pre-fix sandbox scorer bug, Section 6.)

**Compute-matched view.** Re-expressing each config's at-budget curve at equal layer-tokens: in every all-unclamped region ($\le$576,000 layer-tokens/item on LCB; $\le$1.15M on `custom_v3`'s 32k-capped at-budget curves), **L1 wins at every budget tested** (e.g., `custom_v3` at 1.0M layer-tokens/item: L1 0.7819 vs.\ L2 0.7298 vs.\ L4 0.5480). L2 overtakes only where L1 is clamped at its generation ceiling, i.e., where the comparison degenerates to native operating points. Measured latencies corroborate the proxy: L2/L1 $=1.41$–$1.48\times$ and L4/L2 $=1.72$–$1.84\times$ vs.\ model ratios $1.56\times$/$1.71\times$.

**Consequence adopted for the rest of the study:** $L{=}2$ is used as the base operating point because it maximizes quality at a fixed *token* budget; nothing in the data supports $L{=}4$ as a default, and no efficiency claim is made for extra loops.

### 4.2 F1a cascade and the selection baseline (RQ2, data stage)

Cumulative cascade coverage over the 500 TACO problems (union across A100 BF16 and lab INT8 sources; see Section 6 for the hardware caveat):

| After stage | Attempted (cum.) | Newly solved | Cumulative solved | % of 500 |
|---|---:|---:|---:|---:|
| `nothink` | 500 | 251 | 251 | 50.2% |
| `+efficient` | 500 | 81 | 332 | 66.4% |
| `+full` | 500 | 2 | 334 | 66.8% |
| `+antitrunc_12k` | 500 | 5 | 339 | 67.8% |
| `+antitrunc_20k` | 500 | 0 | 339 | 67.8% |

Mode economics (A100 BF16): `nothink` pass@1 0.2495 at 1,259 total tokens/sample (44.2% truncated at its 2,048 window); `efficient` pass@1 0.4343 at 6,261 tokens/sample (45.8% truncated at 8,192); `full` pass@1 0.0027 at 8,040 tokens/sample (92.8% truncated — same 8,192 window as `efficient`, but uncompressed, so it exhausts the budget). More tokens did not buy accuracy; the mode label, not the budget, does the work. On `efficient`, 177/186 unsolved problems (95.2%) touched the 8,192 window on at least one sample — i.e., the residual gap is predominantly budget/truncation, with a 9-problem never-truncated capability floor.

Selected SFT dataset (338 examples from 339 solved; stages: efficient 252, nothink 78, full 3, antitrunc_12k 5; empty-CoT 78/338 = 23.08%):

| Quantity | Value |
|---|---:|
| Thinking examples | 260 |
| CoT (thinking): mean / median / p90 / max | 3,990.0 / 3,599.5 / 6,678 / 11,895 |
| Total (thinking): mean / median / p90 / max | 4,229.4 / 3,809.5 / 6,954 / 12,111 |
| Examples with total $>4{,}096$ / $>8{,}192$ tokens | 124 / 4 |
| `reduction_vs_correct_samples` | 0.2248 |

Selection headroom (no training): the shortest-correct-per-problem selection averages 3,783 CoT tokens (265 A100-solved problems; median 3,398), vs.\ 4,175 for the sample-weighted average passing sample ($-9.4\%$) at identical accuracy. **F1b therefore counts as a genuine compression win only if the trained model generates at or below the selection baseline in one shot.** (A related ledger statistic reports `cot_mean_kept=3,803`, reduction 0.2274 against a $\approx$4,923-token denominator from an earlier problem-set revision; the denominator must be quoted whenever that figure is cited.)

### 4.3 RQ2 — F1b SFT LoRA: paired fast-gate result (censored; read with Section 6)

Training (all values from the released training metrics JSON; 9.10 CU is the ledger's brief value, not a JSON field):

| Item | Value |
|---|---|
| Base model | `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` |
| Hardware / `max_seq_len` | A100-SXM4-40GB (39.49 GB) / 8,192 |
| LoRA | $r=16$, $\alpha=32$, dropout 0.05; 32,440,320 / 4,007,669,760 trainable (0.81%) |
| Epochs / lr / seed | 2 / $2\times10^{-4}$ / 42 |
| Dataset | 338 lines; 18 skipped ($>8{,}192$); 320 effective examples |
| Dataset tokens | total 1,167,854; assistant 972,739 (avg 3,649.5 / 3,039.8) |
| Optimizer steps / loss first $\rightarrow$ last | 80 / 0.678026 $\rightarrow$ 0.374578 |
| Tokens seen / wall time / throughput | 2,335,708 / 3,277.58 s / 712.6 tok/s |
| Peak VRAM / NaN micro-batches | 23.888 GB / 0 |

**Paired gate** (`custom_quick`, $n=18$, `max_new_tokens=4096`, $T=1.0$, `top_p=0.95`, seed 42, `n_loops=2`, `per_loop`, backend `hf`, batch 6; F1b merged vs.\ base L2). The field `official_f0_max_new_tokens=81920` present in both files is **not** the cap used here.

| Metric (overall, $n=18$) | F1b merged | Base L2 | $\Delta$ |
|---|---:|---:|---:|
| pass@1 | 0.3889 (7/18) | 0.3889 (7/18) | 0.0 pp |
| CoT mean | 2,862.17 | 3,509.28 | $-18.4\%$ (derived) |
| Total mean | 2,884.78 | 3,531.56 | $-18.3\%$ (derived) |
| CoT / total median | 4,096.0 / 4,096.0 | 4,096.0 / 4,096.0 | — (cap-pinned) |
| Truncation rate | 61.11% (11/18) | 61.11% (11/18) | 0.0 pp |
| Empty-CoT rate | 11.11% (2/18) | 0.0% | $+11.11$ pp |
| Eval tokens/s (wall) | 30.3 (1,715.5 s) | 30.9 (2,054.5 s) | — |

**Paired inference (derived from the verified 18/18 per-problem concordance: 7 pass-both, 11 fail-both, 0 discordant pairs):** $\Delta$ pass@1 $= 0.0000$; exact two-sided McNemar $p = 1.0000$ (0 discordant pairs — the test is uninformative at this $n$ precisely because the outcomes are identical); paired bootstrap 95% CI is degenerate at $[0.0000;\ 0.0000]$, since every resample reproduces a zero difference. This degeneracy is a property of the censored fast gate, not evidence of a proven null effect at full budget.

| Tier ($n=6$ each) | pass@1 F1b / Base | CoT mean F1b / Base ($\Delta$) | Truncated F1b / Base | Empty-CoT F1b / Base |
|---|---|---|---|---|
| easy | 1.0000 / 1.0000 (0.0 pp) | 690.0 / 2,419.17 ($-71.5\%$) | 0% / 0% | 33.33% (2/6) / 0% |
| medium | 0.1667 / 0.1667 (0.0 pp) | 3,800.5 / 4,012.67 ($-5.3\%$) | 83.33% (5/6) / 83.33% | 0% / 0% |
| hard | 0.0000 / 0.0000 (0.0 pp) | 4,096.0 / 4,096.0 (0.0%) | 100% (6/6) / 100% | 0% / 0% |

The supported narrow claims are: (a) on easy problems F1b preserves pass@1 (6/6 both) while cutting mean CoT by 71.5% (non-empty per-problem ratios 0.35–0.65), including two spontaneous empty-CoT answers (`easy/long_runs/0`: 0 vs.\ 2,393 CoT tokens; `easy/mod_sum/0`: 0 vs.\ 2,929 — both correct, neither truncated); (b) the single non-truncated medium pass (`avoid_patterns`) is 35.4% shorter with the same outcome (3,596 $\rightarrow$ 2,323 CoT tokens). The overall $-18.4\%$ is driven by easy + that one medium case; hard shows no measurable change.

**CoT autopsy (what was actually cut).** Saved outputs contain only a 1,000-char `cot_preview` ($\approx$150 words) per non-empty row, so marker/repetition statistics describe the trace head only. In that head, F1b cut **no** hesitation markers: requested markers total Base 2 vs.\ F1b 4 (smaller denominator for F1b; tiny counts, opposite sign to a "less hesitation" claim), repeated exact lines are 0 in both, and on the 11 truncated medium/hard problems F1b is marginally *more* 4-gram-duplicated (45 vs.\ 39 duplicate 4-grams; unique-word ratios 0.5815 vs.\ 0.5726). The measured cut is earlier termination on problems that finish, not visible hesitation removal. Loop-vs-budget on truncated problems is unresolved from a 1,000-char head (Section 6). A follow-up diagnostic — re-running the identical 11 truncated problems at an 8,192 cap in both models with full CoT logged — is specified but not yet run: `[PENDING]` (diagnostic, not a headline gate).

> **Mandatory caveat.** 11/18 problems truncate at the 4,096 cap in *both* models (hard 6/6, medium 5/6; median CoT pinned at 4,096.0 in both). The 0.3889-vs-0.3889 tie and the $-71.5\%$ easy-tier figure are therefore a budget-censored fast-gate measurement, **not a publishable final result**. Final numbers require the 126-problem suite at `max_new_tokens=81920` plus LCB/SciCode under the same pairing (`[PENDING]`, Section 4.6); the OOD HE+/MBPP+ vLLM evaluation now exists for F1c and for the F1b-merged, guarded and structurally pruned arms (Section 4.5; P6 DONE). For scale only (protocol not comparable): under `custom_v3` (81,920 budget, 0% truncation) base L2 scores pass@1 0.9127 with mean CoT 10,460.

### 4.4 RQ3/RQ4 — F1c paired fast gate and Move 37 phase-asymmetric routing

**F1c Dr. GRPO, 10-step training (s10) on L4** (init from F1b adapter; $L{=}2$ `per_loop`; group 4; `max_new_tokens=2048`; `lr=5e-6`; `kl_beta=0.04`; length shaping as in Section 3.5; dataset 40/40 usable; NVIDIA L4 22.03 GB). Summary (exact JSON fields): 10 optimizer steps, 48 rollouts generated, 2 zero-variance groups skipped, 0 rollouts skipped as too-long, 6,196.32 s elapsed, peak VRAM 13.848 GB; per-step KL means range 0.000374–0.000858. First$\rightarrow$last pass rate (0.5 $\rightarrow$ 0.75) and mean passing tokens (320.5 $\rightarrow$ 558.0) are **not** paired improvements — each step is a distinct task (Appendix A). A prior 2-step dry run (8 rollouts, 757.37 s, peak 10.343 GB) likewise exercised the pipeline only.

**F1c paired fast gate** (`custom_quick`, $n=18$, budget 4,096, $L2$, $T=1.0$, `top_p=0.95`; F1c s10 merged vs.\ base L2; paired stats in `docs/status/PAIRED_STATS.md`, source `results/eval_out/f1c_s10_q18_4k.json`): pass@1 $=0.3889$ (7/18), identical to base L2 and to F1b, with 18/18 per-problem concordant outcomes (7 pass-both, 11 fail-both, 0 discordant; exact McNemar $p=1.000$). Overall mean CoT falls 3,509.3 $\rightarrow$ 2,615.8 tokens ($-25.5\%$; paired difference 95% CI $[-1{,}439.0,\ -370.9]$; sign $p=0.016$; $1.39\times$ wall speedup). By tier: easy CoT 2,419.2 $\rightarrow$ 0.0 ($-100.0\%$, sign $p=0.031$; 6/6 spontaneous empty-CoT, all correct, 74.2 mean total tokens, $-97.0\%$, $23.27\times$ wall speedup); medium CoT 4,012.7 $\rightarrow$ 3,751.3 ($-6.5\%$); hard unchanged (4,096.0 $\rightarrow$ 4,096.0, 100% truncated in both). Empty-CoT rate rises 0.0% $\rightarrow$ 33.3% overall (all on easy).

> **4K censoring caveat (applies to F1c exactly as to F1b).** 11/18 problems truncate at the 4,096-token cap in both models (61.11%; hard 6/6, medium 5/6), so the pass@1 tie and the medium/hard token figures are budget-censored fast-gate measurements, **not** uncensored capability claims. The verified claim is narrow: on easy problems F1c preserves pass@1 while eliminating CoT entirely, and overall CoT falls $-25.5\%$ under this censored protocol.

**Move 37 phase-asymmetric routing (`L1`-think $\rightarrow$ `L2`-code) on F1b** (`results/eval_out/move37_f1b_n6_2k.json`; $n=6$ built-in coding prompts, greedy, 2,048-token cap, `last_loop` KV): effective layers/token 116.94 $\rightarrow$ 81.64 ($-30.2\%$; $l1\_exit$ rate 83.2%, i.e., think tokens at $L{=}1$), decode 5.85 $\rightarrow$ 8.31 tok/s ($1.42\times$), wall 194.16 s $\rightarrow$ 149.05 s ($1.30\times$) vs.\ pure L2. This is a compute/throughput measurement on built-in prompts, not a functional accuracy gate: `[PENDING]` functional OOD pass@1 on sandboxed `custom_quick` remains outstanding, and no pass@1 claim is made for Move 37. **Execution note (Exp C, 2026-12-20):** an attempted functional OOD gate (`eval_move37_ood_gate.py`, HF PyTorch single-stream) hit the 90-minute safety cap at problem 6/18; the runtime was deleted cleanly and no process was left running. Functional Move 37 gating should run through vLLM; the two-phase vLLM arm in Section 4.5 is the first functional OOD measurement of the routing.

**F2 adaptive probe:** see Section 5.2 (refuted; no throughput or accuracy gain).

### 4.5 RQ3 (OOD) — eight-arm EvalPlus Pareto via vLLM: premature-`nothink`, its F1b origin, its guard, the extreme-compression endpoint, and phase-routed loops

**Protocol.** Eight arms on the identical vLLM EvalPlus protocol (PR #60149): Base L2 gate rows, F1b merged, F1c s10, F1b+F3 telegraphic prompt, F1c+end-of-think guard (minimum 16 think tokens, 2-stage logit bias; HE+ and MBPP+), F3-Structural-Clean (SFT on the structural-pruned corpus; HE+ and MBPP+), Fathom-Code LoRA (SFT on the 338-row distilled cognitive-protocol corpus; HE+ and MBPP+), and Move 37 Two-Phase (F1c + guard 16, `L{=}1` think $\rightarrow$ `L{=}2` code; HE+ and MBPP+). Every arm uses $L{=}2$ (`per_loop`) except the Move 37 think phase, official F0 sampling ($T{=}1.0$, `top_p=0.95`, `top_k=0`, `presence_penalty=0.0`, seed 42), `max_new_tokens=16000`, batch 4, on L4 (141.2 tok/s HE+, 178.4 tok/s MBPP+; sources `results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json`, `results/eval_out/night1_ablations/*_summary.json`, `results/eval_out/wave3_fathom_move37/*_summary.json` and `results/eval_out/wave6_pareto_move37_f1d/*_summary.json`; F1b+F3-Prompt was measured on HE+ only). Comparator: F0 Base L2 *gate* rows (primary; the second HE+ Base row, `quick`, would give 0.9146 and $\Delta=-5.49$ pp — the two Base HE+ rows differ by 2 problems at $T{=}1.0$). No Base per-problem JSONL exists, so $\Delta$pass@1 is **unpaired and exact McNemar is N/A** — discordant counts are not fabricated; batch differs (F1c 4 vs F0 8), a minor vLLM-numerics caveat at $T{=}1.0$; single seed (Section 6). The primary-source HE+/MBPP+ contamination check is DONE/CLEAN (Section 3.2).

| Bench ($n$) | Arm | pass@1 | $\Delta$ pp | CoT mean | $\Delta$ CoT | Total mean | $\Delta$ total ($\times$) | trunc | empty-CoT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HE+ (164) | Base L2 (gate) | 0.9024 (148/164) | — | 5,315.6 | — | 5,465.6 | — | 0.00% | N/A |
| HE+ (164) | F1b merged | 0.8659 (142/164) | $-3.66$ | 1,010.8 | $-80.98\%$ | 1,259.2 | $-76.96\%$ ($4.34\times$) | 0.00% | 43.90% |
| HE+ (164) | F1c s10 | 0.8598 (141/164) | $-4.27$ | 958.8 | $-81.96\%$ | 1,226.0 | $-77.57\%$ ($4.46\times$) | 0.00% | 47.56% |
| HE+ (164) | F1b+F3-Prompt | 0.8841 (145/164) | $-1.83$ | 1,436.3 | $-72.98\%$ | 1,597.6 | $-70.77\%$ ($3.42\times$) | 0.00% | 0.00% |
| HE+ (164) | **F1c+Think-Guard16** | **0.9146** (150/164) | $\mathbf{+1.22}$ | 2,044.0 | $-61.55\%$ | 2,219.9 | $-59.38\%$ ($2.46\times$) | 0.00% | **0.00%** |
| HE+ (164) | F3-Structural-Clean | 0.8476 (139/164) | $-5.49$ | 1,014.3 | $-80.92\%$ | 1,171.6 | $-78.56\%$ ($4.67\times$) | 0.00% | 0.00% |
| HE+ (164) | Fathom-Code LoRA | 0.7073 (116/164) | $-19.51$ | 121.65 | $-97.71\%$ | 352.68 | $-93.55\%$ ($15.50\times$) | 0.00% | 0.00% |
| HE+ (164) | Move 37 Two-Phase (L1→L2) | 0.8902 (146/164) | $-1.22$ | 2,116.9 | $-60.17\%$ | 2,291.3 | $-58.08\%$ ($2.39\times$; $3.56\times$ compute) | 9.76% | 0.00% |
| MBPP+ (378) | Base L2 (gate) | 0.7857 (297/378) | — | 4,150.0 | — | 4,216.0 | — | 1.32% (5/378) | N/A |
| MBPP+ (378) | F1b merged | 0.7249 (274/378) | $-6.08$ | 940.1 | $-77.35\%$ | 1,071.6 | $-74.58\%$ ($3.93\times$) | 0.00% | 40.48% |
| MBPP+ (378) | F1c s10 | 0.7222 (273/378) | $-6.35$ | 707.8 | $-82.95\%$ | 853.8 | $-79.75\%$ ($4.94\times$) | 0.00% | 48.68% |
| MBPP+ (378) | F1b+F3-Prompt | not run (HE+ only) | — | — | — | — | — | — | — |
| MBPP+ (378) | **F1c+Think-Guard16** | **0.7857** (297/378) | $\mathbf{0.00}$ | 1,697.4 | $-59.10\%$ | 1,767.2 | $-58.08\%$ ($2.39\times$) | 0.00% | **0.00%** |
| MBPP+ (378) | F3-Structural-Clean | 0.7011 (265/378) | $-8.47$ | 860.0 | $-79.28\%$ | 934.2 | $-77.84\%$ ($4.51\times$) | 0.00% | 0.00% |
| MBPP+ (378) | Fathom-Code LoRA | 0.5661 (214/378) | $-21.96$ | 115.49 | $-97.22\%$ | 257.81 | $-93.89\%$ ($16.35\times$) | 0.00% | 0.00% |
| MBPP+ (378) | Move 37 Two-Phase (L1→L2) | 0.7646 (289/378) | $-2.12$ | 1,634.5 | $-60.62\%$ | 1,704.3 | $-59.57\%$ ($2.47\times$; $3.76\times$ compute) | 7.67% | 0.00% |

Exact deltas vs Base (gate rows; unpaired): F1b HE+ $-3.66$ pp ($-6$ problems), MBPP+ $-6.08$ pp ($-23$); F1c HE+ $-4.27$ pp ($-7$), MBPP+ $-6.35$ pp ($-24$); F1b+F3-Prompt HE+ $-1.83$ pp ($-3$); F1c+Think-Guard16 HE+ $+1.22$ pp ($+2$), MBPP+ $0.00$ pp ($0$); F3-Structural-Clean HE+ $-5.49$ pp ($-9$), MBPP+ $-8.47$ pp ($-32$); Fathom-Code HE+ $-19.51$ pp ($-32$), MBPP+ $-21.96$ pp ($-83$); Move 37 Two-Phase HE+ $-1.22$ pp ($-2$), MBPP+ $-2.12$ pp ($-8$). All pass@1 / CoT / total / empty-CoT values were cross-checked against the summary JSONs (and per-problem counts against `docs/status/AUTOFA_NIGHT1_F3_COMPLETE_2026-12-20.md`); `empty_cot` $\equiv$ zero CoT tokens. No cross-arm McNemar test is computed: Base per-problem rows do not exist.

**Seventh arm — Fathom-Code LoRA (extreme semantic compression; negative accuracy result / Pareto endpoint).** SFT LoRA ($r=16$, alpha 32, dropout 0.05, 32,440,320 trainable parameters $=0.81\%$ of 4,007,669,760) on `data/f3/fathom_code_sft_338.jsonl`: 338 rows, 0 skipped, 0 too long, 0 dropped CoT; 343,697 tokens (135,739 assistant). The corpus report (`docs/f3/FATHOM_CODE_DATASET_REPORT_2026-12-20.md`) records 0 empty CoTs and an exact Dory-token CoT reduction of 1,037,365 $\rightarrow$ 48,060 ($-95.37\%$; median 2,677 $\rightarrow$ 142; p90 197.3; max 272; 100% inside the 1,024-token sliding window). Training converged cleanly (`fathom_code_train_metrics.json`): 2 epochs, lr 0.0002, `max_seq_len` 4,096, grad accumulation 8, seed 42, L4 peak 12.277 GB; 85 optimizer steps, loss 1.558657 $\rightarrow$ 0.448654, 0 NaN micro-batches, 687,394 tokens in 1,912.87 s (359.4 tok/s). OOD: HE+ 0.7073 (116/164), CoT 121.65 / total 352.68 ($15.50\times$); MBPP+ 0.5661 (214/378), CoT 115.49 / total 257.81 ($16.35\times$); truncation and empty-CoT 0.00% on both. Read honestly: even with clean convergence and **0% empty CoT**, squeezing a 4B looped model to $\approx$115–122 CoT tokens by SFT appears to cross the **serial-compute floor** (no room left for step-by-step code simulation/verification), which is why this is the Pareto *endpoint* rather than the knee. It is consistent with the guard arm (2.39–2.46$\times$, $+1.22$ / $0.00$ pp) sitting near the true knee of single-axis CoT compression on a 4B model: the guard buys accuracy back with tokens, extreme semantic compression pays in accuracy. Caveats: single training run, single seed, unpaired deltas, self-selected thinking subgroup.

**Eighth arm — Move 37 Two-Phase (`F1c + Guard16 + L1→L2`; phase-routed loops).** Generate the think segment at $L{=}1$ and switch to $L{=}2$ for code, keeping the 16-token end-of-think guard (`results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_{he_plus,mbpp_plus}_summary.json`). HE+ ($n=164$): pass@1 0.8902 (146/164, $-1.22$ pp vs Base L2 0.9024), CoT 2,116.9 / total 2,291.3, effective sublayers per token 75.04 versus 112.0 at pure $L{=}2$ ($3.56\times$ compute reduction), empty-CoT 0.00%, think truncation 9.76% (16/164 hit the 4,096 cap; clean-closed subset 135/148 $=91.22\%$, truncated 11/16 $=68.75\%$), 270.3 tok/s. MBPP+ ($n=378$): 0.7646 (289/378, $-2.12$ pp vs 0.7857), CoT 1,634.5 / total 1,704.3, 73.64 effective sublayers per token ($3.76\times$ compute reduction), empty-CoT 0.00%, think truncation 7.67% (29/378; clean-closed 282/349 $=80.80\%$, truncated 7/29 $=24.14\%$), 390.7 tok/s. Read honestly: phase routing keeps almost all of Base L2 accuracy at $\approx$2.4$\times$ fewer total tokens and $3.6$–$3.8\times$ less effective compute with zero empty-CoT; the price is $-1.22$ / $-2.12$ pp and a $\approx$8–10% truncated think phase. The delta remains unpaired (no Base per-problem rows).

**Premature `nothink`: over-compression as a bimodal failure mode (key finding).** Splitting each arm's own outputs by whether it emitted any CoT (within-arm, self-selected subgroups; not causal):

| Bench | Thinking ($n$) | pass@1 | `nothink` / empty-CoT ($n$) | pass@1 | Share of failures in empty-CoT | Fisher exact (2-sided) |
|---|---|---:|---|---:|---|---:|
| HE+ | F1b: 92 | 95.65% (88/92) | 72 (43.90%) | 75.00% (54/72) | **81.8%** (18/22) | $p=1.4\times10^{-4}$ |
| HE+ | F1c: 86 | **93.02%** (80/86) | 78 (47.56%) | 78.21% (61/78) | **73.9%** (17/23) | $p=0.0072$, OR$=0.269$ |
| MBPP+ | F1b: 225 | 81.33% (183/225) | 153 (40.48%) | 59.48% (91/153) | **59.6%** (62/104) | $p=4.1\times10^{-6}$ |
| MBPP+ | F1c: 194 | **84.02%** (163/194) | 184 (48.68%) | 59.78% (110/184) | **70.5%** (74/105) | $p=1.7\times10^{-7}$, OR$=0.283$ |

F1b+F3-Prompt, F1c+Think-Guard16 and F3-Structural-Clean have zero empty-CoT rows on every suite they were run on, so this split is undefined for them (their AutoFA Fisher tests are $p=1.0000$ with an empty `nothink` cell).

The **median CoT of failing problems is 0 tokens on both benchmarks** (passing medians 671 / 593): failures are bimodal — a spike at zero CoT plus a long right tail when F1c thinks long and still fails — not a uniform shortening; truncation is 0 in both groups, i.e. these are wrong direct answers, not budget cutoffs. Read honestly: Dr.\ GRPO length-RL (`len_alpha=0.3`; Section 3.5) appears to reward the inherited F1b `nothink` mode without a difficulty gate, so on OOD problems the model answers directly where it cannot distinguish easy from hard. **Conditional on emitting CoT, the compressed model exceeds Base L2 on both suites** (HE+ 93.02% vs 90.24% gate; MBPP+ 84.02% vs 78.57%) at a fraction of Base's token budget — but this is a self-selected subgroup (which problems trigger `nothink` is model-chosen), not a causal claim, and without Base per-problem outcomes the causal share of the $-4.27$/$-6.35$ pp attributable to `nothink` cannot be verified; the equal-difficulty excess-failure accounting in the autopsy ($\approx$11.6 / $\approx$44.6 excess problems) is an upper-bound heuristic. The discriminator between "GRPO did it" and "F1b SFT already did it" is now answered by the F1b-merged OOD ablation (P6 DONE): F1b alone shows the empty-CoT mode on both suites, so SFT, not only GRPO, installs it. The F1c-v2 inference-time guard (`</think>` masked for the first 16 think tokens) was then run against the pre-registered bar: pass@1 within 1 pp of Base at $\ge$50% total-token reduction and empty-CoT $\le$20%. The guard meets the token and empty-CoT bars (0.00% empty) and MBPP+ accuracy exactly; its HE+ accuracy is $+1.22$ pp above Base — outside the $\pm1$ pp band on the favorable side — so it clears the bar except for a positive overshoot on HE+.

**MaxxBench-style perturbation check** (`f1c_perturb_n12.json`; `custom_quick`, $n=12$, cap 8,192, L2, seed 42; whitespace / phrasing wrapper / heading reword): pass@1 $0.3333 \rightarrow 0.3333$ ($\Delta$pass@1 $=0.0$), `total_mean_ratio=0.9989`, `cot_mean_ratio=0.8914` — no surface-overfit signal. **Caveat (load-bearing):** $n=12$ has essentially no power, only 4/12 pass, and the check is truncation-dominated (trunc $0.667 \rightarrow 0.583$ at the 8,192 cap vs 16,000 OOD); perturbed prompts were not stored, so per-problem overlap cannot be verified. This is "no evidence of benchmaxxing", not proof of robustness.

### 4.6 `[PENDING]` registry — what is not yet measured

| ID | Pending measurement | Protocol required before the claim can be made |
|---|---|---|
| P1 | Move 37 functional OOD pass@1 | HE+/MBPP+ vLLM two-phase arm **DONE** (89.02% / 76.46%, $3.56\times$ / $3.76\times$ compute reduction, Section 4.5). Still pending: sandboxed `custom_quick` pass@1 for `L1`-think $\rightarrow$ `L2`-code vs.\ pure L2 at matched decoding (the compute/throughput gain in Section 4.4 is not itself an accuracy claim). The attempted HF PyTorch single-stream run hit its 90-minute cap at problem 6/18 (Exp C, Section 4.4); run via vLLM |
| P2 | Remaining OOD benches (HE+/MBPP+ contamination DONE/CLEAN) | LCB/SciCode paired F1b/F1c vs.\ base L2 on the production `vllm` backend with wall time / tok/s recorded. The prompt-level train-vs-EvalPlus contamination check is **DONE/CLEAN** (2026-12-16; Section 3.2): HE+ 0 exact / 0 shared 13g / max 8g cont. 0.0405, MBPP+ 0 exact / 0 shared 13g / max 8g cont. 0.1667 numeric-only, 0 pairs >0.2, 0 true leaks among 20 generic `entry_point` hits. F1c HE+/MBPP+ at 16k is **done** (Section 4.5), unpaired vs Base gate rows |
| P3 | Uncensored `custom_quick` $n=126$ | 126-problem suite at `max_new_tokens=81920` (0%-truncation protocol as in `custom_v3`), paired per-tier pass@1 $\times$ tokens $\times$ truncation for F1b/F1c vs.\ base L2 |
| P4 | Adequately powered perturbation check (HE+/MBPP+ contamination part DONE/CLEAN) | Contamination part **DONE/CLEAN** (labelled P4 in `docs/status/CONTAMINATION_AUDIT_OOD_2026-12-16.md`; Section 3.2). Powered perturbation part **still pending**: the $n=12$ check (cap 8,192) shows $\Delta$pass@1 $=0.0$ but is truncation-dominated and near-powerless (Section 4.5); a powered version ($n\ge126$, uncensored cap, perturbed prompts stored) is required before any robustness claim for the F1c empty-CoT behavior |
| P5 | Truncation diagnostic | The 11 cap-truncated problems re-run at 8,192 tokens, both models, full CoT logged — separates "needs more budget" from "loops after char 1,000" |
| P6 | ~~F1b-merged OOD ablation / F1c-v2~~ **DONE (2026-12-20)** | F1b merged on the identical HE+/MBPP+ vLLM protocol: empty-CoT 43.90% / 40.48%, pass@1 0.8659 / 0.7249 (Section 4.5), so premature `nothink` is not GRPO-specific. F1c-v2 inference-time end-of-think guard (min 16 think tokens): empty-CoT 0.00%, pass@1 0.9146 / 0.7857, total $-59.38\%$ / $-58.08\%$. The `len_alpha=0.1` retrain was not run; the guard variant was. |

Completed since the previous revision (no longer pending): F1c s10 paired fast gate (Section 4.4); F1c OOD HE+/MBPP+ vLLM evaluation with premature-`nothink` attribution, custom-suite and HE+/MBPP+ OOD contamination audits (CLEAN, Section 3.2), and the $n=12$ perturbation check (Sections 3.2, 4.5); Move 37 compute/throughput measurement on built-in prompts and two-phase OOD arm (Sections 4.4–4.5; sandboxed `custom_quick` pass@1 still P1); F2 direct probe — refuted, not pending (Section 5.2); P6 (F1b-merged OOD ablation and F1c-v2 inference-time guard) DONE (Section 4.5). Phase F3 0-CU foundation completed (no trained-generation claim): real Dory 131K tokenizer audit (`docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`; 338 traces, 1,037,365 think tokens) finds lexical swaps alone save only 1.66% combined (14 intuitive rules rejected by BPE, not strictly cheaper, not applied); structural-telegraphic pruning (`scripts/build_f3_structural_sft.py`) cuts exact Dory tokens 1,037,365 $\rightarrow$ 523,266 ($-49.56\%$), stripping 747 fenced code drafts from `<think>` with 338/338 answers bit-identical (260/260 in `data/f3/f3_structural_noempty_260.jsonl`, 260 rows, 0 empty-CoT); GBNF grammar `docs/f3/f3_dsl_v1.gbnf`, parser/reverse-parser `lib/f3_dsl.py`, unit tests `tests/test_f3_dsl.py` 17/17 PASS. Trained F3 generation remains outside P1–P6 and is not claimed here.

---

## 5. Negative Results and Ablations

### 5.1 Floodgates L1$\rightarrow$L2 parallel-mask drafter — REJECTED

Configuration: draft $K=8$ tokens with a shallow parallel $L{=}1$ pass, verify with $L{=}2$; $n=4$ problems, `max_new_tokens=256`, `max_seq_len=1024` (JSON `config.steps=200`; a brief value of 150 steps is superseded by the JSON).

| Field | Value |
|---|---:|
| Acceptance rate | 0.1387 (13.87%) |
| Accepted per verify | 1.0978 |
| Decode speedup vs.\ baseline | 0.527$\times$ (reported as 0.53$\times$) |
| Token match rate vs.\ baseline | 0.3291 |

Per prompt, speedup spans 0.484–0.557$\times$ (acceptance 11.59–15.43%; baseline $\approx$5.90–5.98 tok/s vs.\ Floodgates $\approx$2.86–3.31 tok/s). At 0.53$\times$ baseline speed the draft/verify cost is not repaid: the motivating $\approx$90.5% agreement theory ($a\approx0.9$) did not materialize (13.87% acceptance). Decision: **REJECTED**. No further Floodgates claim is made; any revival would need a draft-agreement mechanism, not more verify parallelism.

### 5.2 nGPT geodesic velocity gate — REFUTED

Hypothesis: cosine similarity between the latent entering a loop iteration, $h_{in}$, and the latent after the first loop, $h_{loop1}$, signals convergence and can gate early loop exit at zero extra sublayers. Measurement (Move 37 bench, modes `geodesic_gate` / `l1_think_l2_code`, gate evaluated on $\cos(h_{in}, h_{loop1})$): $\cos \approx 0.02$–$0.09$ (observed range across the measurement; mean_cos_in_l1 0.036–0.038) — the loop-1 update rotates the latent by roughly 85–89° ($\approx$87°) from its input, i.e., the representation is nearly orthogonal after one iteration throughout the measured range. There is no usable exit signal in this statistic. Decision: **REFUTED** as an early-exit gate. (Scope note: this refutes the specific $\cos(h_{in}, h_{loop1})$ gate; it does not refute all latent-geometry signals, but no alternative signal has been measured.)

**F2 adaptive per-token direct probe (`lm_head(h_loop1)`, conf $=0.85$) — REFUTED.** Configuration: $n=6$, greedy, 2,048-token cap, probe `direct` (`results/eval_out/f2_adaptive_f1b_n6_2k.json`). Results: `direct_top1_agreement_with_final` $=0.0\%$, mean probe top-1 probability $0.330$ (adaptive row, 0.329572; 0.328 is the L2 row, 0.328067), $l1\_exit\_rate = 0.0\%$, and $1.00\times$ speedup (every token escalates to $L2$; adaptive mode is token-identical to pure $L2$). Architectural finding: in Dory's 16-in / 40-rec / 16-out nGPT design, $h_{loop1}$ (latent immediately after the first recurrent pass, before the 16-layer output block) is misaligned with `lm_head`, which is trained to read the post-output-block latent. Applying `lm_head` directly to $h_{loop1}$ therefore yields near-chance, final-disagreeing predictions — zero-shot logit-lens early exit at the loop boundary is ruled out for this architecture; a usable probe would need to traverse (or be trained to predict) the output block.

### 5.3 F3 heuristic language pruning as a training-data compressor — NEGATIVE (no accuracy benefit)

The F3 structural-telegraphic pruner rewrites only the think span (markdown code drafts, meta/hesitation/budget sentences, near-duplicates) and leaves the final answer bit-identical: 338/338 rows verified, exact Dory think tokens 1,037,365 $\rightarrow$ 523,266 ($-49.56\%$), yielding a 260-row corpus with 0 empty-CoT (Section 4.6). As a data-selection result this is real. As an accuracy compressor it fails: the F3-Structural-Clean arm trained on the structural-pruned corpus scores HE+ 0.8476 (139/164) and MBPP+ 0.7011 (265/378) on the OOD protocol of Section 4.5, i.e. $-5.49$ / $-8.47$ pp vs Base and $-1.83$ / $-2.38$ pp vs F1b, with 0.00% empty-CoT and CoT 1,014.3 / 860.0 (total 1,171.6 / 934.2, $4.67\times$ / $4.51\times$). Its zero empty-CoT is the one clear behavioral gain (it never collapses to `nothink`), but its MBPP+ pass@1 is below every arm except the extreme Fathom-Code compressor. Decision: **NOT ADOPTED** as an accuracy compressor. The $-49.56\%$ corpus reduction is a tokenizer-level fact, not an OOD-quality claim; no statistical test is computed because Base per-problem rows do not exist.

### 5.4 What the F1b autopsy also refuses to claim

For completeness, three tempting claims are explicitly *not* supported by the saved F1b/base outputs and are excluded from this draft's conclusions: (i) hesitation-marker reduction (Base 2 vs.\ F1b 4 markers in the observable head — opposite sign, tiny counts); (ii) a loop cure on hard problems (truncation set identical, all 11 pinned at 4,096/4,096); (iii) any hard-tier benefit (pass@1 0.0000 in both models, $n=6$).

### 5.5 Zero-train spherical hyper-token gate — INCONCLUSIVE

Hypothesis: a hidden state inside a CoT span can be replaced by a spherical summary (chordal mean on the unit sphere) with negligible change to the next-token distribution, giving a zero-train hyper-token compressor. Measurement (`results/eval_out/wave3_fathom_move37/move37_spherical_gate.json`; Colab L4; 64 prompts, 109 spans, $L{=}2$, `per_loop`, renumbered positions, NLL over 32 tokens): conditions C0 baseline full-span, C1 last-token, C2 first-token, C4 chordal mean, C5 Karcher mean, and the negative controls C6 shuffled mean and C7 random unit. C4 chordal mean reaches top-1 0.9450, top-5 0.9908, median KL 0.00227 and dNLL(32) $+0.0034$; it beats C1 on the paired bootstrap CI $[-0.0047, -0.0004]$ (clustered by prompt), though the Wilcoxon signed-rank test is not significant ($W=2494.0$, $p=0.128$). 7 of 8 pre-registered GO checks pass, but **GO-5 (effect size vs.\ shuffled mean) fails**: C6 shuffled mean has median KL 0.00238 (ratio 0.952 vs the $\le 0.50$ threshold) and C7 random unit reaches top-1 0.9266 with KL 0.00279. With single-span substitution the prefix is redundant enough that shuffled or random vectors preserve almost the whole next-token distribution (a ceiling effect), so the test cannot distinguish the spherical gate from a trivial control. Verdict: **INCONCLUSIVE**, not a positive result and not a refutation of spherical methods. Future tests should compress multi-span fractions (50–80% of the CoT), measure dNLL on post-`</think>` code tokens, and/or use attention-weighted spherical warm-start plus micro-training.

### 5.6 Zero-train spherical hyper-token gate v2 — NO_GO

A second protocol (`results/eval_out/wave5_hypotheses/move37_spherical_gate_v2.json`; 48 prompts, $K{=}16$ hyper-tokens, NLL over 64 post-`</think>` code tokens, $L{=}2$) addresses exactly those gaps and returns a definitive negative. Anti-ceiling controls pass: cross-shuffled CoT (C6) gives dNLL $+0.3111$ at top-1 0.5833, and dropping the CoT (C8) gives dNLL $+0.3586$ at top-1 0.1667, so the CoT is demonstrably used. The boundary distribution does improve: directional-salience weighting (C4 salience) reaches top-1 0.8333 and median KL 0.6723, versus 0.5417 / 1.4719 for the uniform chordal mean and 0.5833 / 1.0318 for C1 block-last, and it beats C1 on the paired prompt-clustered 95% bootstrap CI $[-0.0179, -0.0000]$ (check V2-2 passes). But code NLL does not recover: C4 salience gives dNLL(code) $+0.2915$ against $+0.3111$ for the C6 control, i.e.\ only 6.3% of the gap (ratio 0.937, failing the pre-registered $\le 0.50$; V2-1). At $K{=}16$ hyper-tokens per span ($\approx 150{:}1$ averaging) the code distribution collapses to the level of a negative control even though the boundary distribution looks better. Verdict: **NO_GO** for zero-train spherical averaging at this extreme ratio. The next diagnostic is a bottom-up Pareto sweep of the compression ratio ($2{:}1 \rightarrow 32{:}1$), measuring code dNLL at each point instead of attacking the extreme directly.

### 5.7 Bottom-up spherical Pareto sweep v3 — constructive-to-destructive phase transition

The sweep prescribed by Section 5.6 (`results/eval_out/wave6_pareto_move37_f1d/move37_spherical_pareto_v3.{md,json}`; 32 prompts, fixed block sizes $m\in\{2,4,8,16,32\}$, 64 code-NLL tokens, $L{=}2$) passes both anti-ceiling controls (C8 drop-CoT dNLL $+0.4055$; every C6 cross-shuffled $\ge +0.2873$) and maps the curve point by point. At $m{=}2$ the salience mean (C4) gives dNLL $+0.0549$ (**90.9%** gap recovery) and strictly beats top-1 pruning (C_keep_top1, $+0.0740$ / 87.7%) with paired 95% CI $[-0.0294,-0.0083]$: **constructive spherical superposition** — averaging combines complementary information that pruning discards. At $m{=}4$ both are at the Pareto knee (**60.0%** vs **62.1%**, **TIE**; CI $[-0.0024,+0.0171]$), and at $m{=}8$ recovery falls to **25–28%** (TIE; CI $[-0.0095,+0.0269]$). At $m{=}16$ the ordering **inverts** (**PRUNING\_WINS**: C_keep_top1 $+0.2375$ / 18.2% vs C4 salience $+0.2577$ / 11.3%; CI $[+0.0005,+0.0425]$) and at $m{=}32$ both collapse (**3.7%** vs **5.5%**, TIE). Verdict: spherical averaging is **constructive** at shallow compression, neutral around the knee, and **destructive** past $m{\approx}16$ — a measured constructive-to-destructive phase transition of superposition, not a single extreme-ratio failure.

### 5.8 Zero-train adaptive surprise/angle compression, depth-vs-superposition, and vertical-loop filler replacement (Exp B v4) — NO-GO

Three zero-train hypotheses tested together (`results/eval_out/wave7_f1d_adaptive_v4/move37_adaptive_v4.{md,json}`; 24 prompts, $L{=}2$; NO-GO on all three). **T1 (adaptive anchors + merging vs.\ hard drop vs.\ fixed v3) NO-GO:** fixed blocks (`C_fixed_v3`) recover **90.0%** at $2{:}1$ and **56.6%** at $4{:}1$, while all six adaptive variants (surprise/angle/hybrid $\times$ sphere-merge/hard-drop) reach only **41.3–47.5%** at $4{:}1$, every one losing to fixed with paired 95% CIs entirely $>0$ (e.g.\ A|angle $[+0.0003,+0.0570]$, B|surprise $[+0.0247,+0.0735]$). The angular signal (**88.5%** at $2{:}1$) beats raw surprise (**74.3%**): low-surprise tokens often carry predictable conclusions/results, and irregular anchor gaps create destructive 15–50-token merges plus RoPE discontinuities; spherical merge (A) matches or beats hard drop (B) at much lower KL (e.g.\ $4{:}1$ surprise KL 0.0166 vs.\ 0.1075). **T2 (recurrent depth vs.\ superposition) NO-GO:** at $4{:}1$, $L{=}1/2/4$ is flat (fixed **62.8% / 66.4% / 65.0%**; adaptive **53.2% / 57.0% / 56.5%**) — there is no $m{=}L$ law, and extra zero-train loops do not unwrap spherical superposition. **T3 (vertical loops replacing dropped filler) NO-GO:** all 48 low-surprise spans degraded the next-16-token NLL when dropped; raising loops to $L{=}4$ (CI $[-0.0647,-0.0057]$) and $L{=}6$ ($[-0.0668,-0.0039]$) gives a real, statistically significant improvement, but only **1.3%** recovery (median $L{=}4$ 1.28%, $L{=}6$ 1.21%) against the 50% required without training.

---

## 6. Limitations and Threats to Validity

1. **4096-token gate censoring (load-bearing).** The F1b fast gate caps generation at 4,096 tokens: 11/18 problems truncate in both models (61.11%; hard 6/6, medium 5/6), medians are cap-pinned at 4,096.0, and all 11 truncated problems fail in both models. Pass@1 and mean-token comparisons on medium/hard are therefore censored measurements, not capability comparisons. Easy-tier savings dominate the overall mean; means must always be reported per tier and conditional on pass.
2. **Small fast gate; unpaired OOD deltas.** $n=18$ (6 per tier) with 0 discordant pairs: the McNemar test is uninformative ($p=1.0000$) and the bootstrap CI degenerates to $[0,0]$. The OOD HE+/MBPP+ comparison (Section 4.5) is likewise unpaired — no Base per-problem rows exist, so no McNemar statistic can be computed — and is single-seed at $T{=}1.0$ (the two Base HE+ rows already span 1.22 pp; batch 4 vs 8). Publishable final claims still require the full 126-problem suite at 81,920 tokens and LCB/SciCode, paired, on the production `vllm` backend (`[PENDING]` P2–P3). The fast gate exists for pipeline/regime checks, not for headline numbers. HE+/MBPP+ prompt-level contamination is DONE/CLEAN (2026-12-16 OOD audit; Section 3.2), and the $n=12$ perturbation check is truncation-dominated and near-powerless (Section 4.5).
3. **Partial CoT observability.** Only a 1,000-char `cot_preview` is saved per row; marker, repetition, and looping claims beyond the head are unobservable in current artifacts. Full-CoT (or tail-window repetition detector) logging is required before any loop-breaking claim (P5).
4. **No item-level data for `custom_v3`.** The cleanest loop comparison (0% truncation) survives only as aggregates + at-budget curves; its pooled median is the mean of stratum medians, and its L2$-$L1 gap carries no $p$-value. Paired inference for the loop axis rests on LCB v6 quick / HumanEval+ only, whose generation caps (16k) censor the iso-compute curves beyond the marked clamping points; claims are confined to all-unclamped regions.
5. **Scorer-history caveat.** The F0 LCB path was scored before a sandbox fix (an exit-code-0 acceptance bug) that can only inflate LCB pass rates; orderings are preserved, absolute LCB levels are upper bounds, and no rescoring was performed.
6. **Mixed hardware/precision in F1a.** A100 BF16 results are unioned with lab INT8 (RTX 2060 SUPER) shards for solved sets (40 of 251 `nothink` solves, and the lab's 49-problem `efficient` subset at 100% solved, are selection/hardware-confounded). Token statistics are taken from A100 files only. F1a stage coverage is also unequal (`antitrunc_12k`: 18/176 planned; `antitrunc_20k`: 1/161), so 339/500 is a collection-limited floor, not a capability ceiling; and F1a modes ran on different problem subsets, so no cross-mode paired test exists.
7. **Fast gates are not uncensored gates, and throughput is not accuracy.** The F1c 10-step training run itself (10 distinct tasks, unpaired first$\rightarrow$last) remains a pipeline exercise; the F1c fast-gate claim rests on its paired gate, which is 4K-censored (item 1), and its OOD claim on the unpaired, single-seed vLLM evaluation (Section 4.5, item 2) — including the premature-`nothink` attribution, which is observational (self-selected subgroup) now that the F1b-merged ablation (P6, DONE) shows F1b alone installs the mode, though the guard result is still single-seed and unpaired. Move 37's built-in-prompt measurement supports a compute/throughput claim, and its two-phase vLLM arm is a functional OOD measurement (unpaired, single seed; Section 4.5); sandboxed `custom_quick` pass@1 remains `[PENDING]` (P1). F2's direct probe is refuted outright (Section 5.2), not merely unproven.
8. **Single-model, single-family scope.** All training uses TACO problems and one 4B checkpoint; loop-routing and length-RL conclusions may not transfer across scales, tokenizers, or looped architectures. The effective-layer compute proxy (36/56/96) is validated against measured latency on this model only.

---

## 7. Conclusion

On the loop axis, depth pays once (L1$\rightarrow$L2 at equal tokens: $+8.0$ pp on LCB v6 quick, McNemar $p=0.0015$, 95% CI $[+0.035, +0.130]$; $+6.3$ pp on the uncensored `custom_v3`) and not again (L2$\rightarrow$L4: null at +71% compute), while at equal compute the shallowest configuration wins throughout the measurable range — extra loops currently buy accuracy only when tokens, not FLOPs, are the currency, and they do not shorten CoT. On the CoT-length axis, cascade self-distillation plus LoRA SFT (F1b) compresses generation exactly where compression is safe: easy problems terminate far earlier ($-71.5\%$ mean CoT, pass@1 unchanged, including two correct empty-CoT answers), with no measurable effect where the 4,096-token gate censors both models. Dr.\ GRPO length-RL (F1c s10) extends this on the same censored gate — pass@1 unchanged (0.3889, 18/18 concordant), easy-tier CoT eliminated entirely (6/6 empty-CoT, $-100\%$), overall CoT $-25.5\%$ — and on uncensored OOD EvalPlus buys $4.46\times$ (HE+) / $4.94\times$ (MBPP+) total-token reduction for $-4.27$ / $-6.35$ pp, a loss concentrated not in general compression but in a bimodal premature-`nothink` mode (73.9% / 70.5% of failures at zero CoT; conditional on thinking, F1c exceeds Base on both suites). The eight-arm OOD sweep attributes that mode to F1b SFT itself (F1b empty-CoT 43.90% / 40.48%), and a 16-token end-of-think guard removes it, restoring Base accuracy (HE+ $+1.22$ pp, MBPP+ $0.00$ pp) at $2.46\times$ / $2.39\times$ total-token reduction; heuristic F3 structural pruning, by contrast, is a documented negative (0.8476 / 0.7011), and the Fathom-Code extreme-compression arm marks the Pareto endpoint ($15.50\times$ / $16.35\times$ at 0.7073 / 0.5661, 0% empty-CoT). Move 37 routing cuts effective layers/token by 30.2% at $1.42\times$ decode throughput on built-in prompts, and its two-phase vLLM arm holds 89.02% / 76.46% OOD pass@1 at $3.56\times$ / $3.76\times$ compute reduction (0% empty-CoT, unpaired, sandboxed `custom_quick` still pending). Three inference-time mechanisms (parallel-mask drafting at 0.53$\times$ with 13.87% acceptance; a geodesic exit gate at $\cos\approx0.02$–$0.09$ observed range, mean_cos_in_l1 0.036–0.038; zero-shot direct logit-lens exit at 0.0% probe/final agreement) are refuted and removed from the design space. The decisive remaining experiments — Move 37 functional OOD pass@1 (P1), the remaining LCB/SciCode OOD benches (P2; HE+/MBPP+ contamination audit DONE/CLEAN, Section 3.2), the uncensored $n=126$ suite (P3), a powered perturbation check (P4) — are enumerated as `[PENDING]` in Section 4.6 and remain to be run before any final compression claim is published.

---

## Appendix A. F1c 10-step smoke run (exact per-step JSON values; distinct task per step — not paired)

| Step | Task | Pass rate | Mean reward | Passing tok | Total tok | Loss | KL mean | Peak VRAM (GB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | taco/3610 | 0.5 | 0.626526 | 320.5 | 1184.0 | $-0.058453$ | 0.000546 | 10.136 |
| 2 | taco/1024 | 0.5 | 0.505760 | 1107.0 | 1537.5 | $-0.052025$ | 0.000595 | 13.848 |
| 3 | taco/6420 | 0.5 | 0.626160 | 325.5 | 748.0 | $-0.010347$ | 0.000573 | 13.848 |
| 4 | taco/3778 | 0.75 | 0.883862 | 593.0 | 956.2 | $-0.063013$ | 0.000584 | 13.848 |
| 5 | taco/5229 | 0.25 | 0.266218 | 993.0 | 1784.0 | $-0.068150$ | 0.000822 | 13.848 |
| 6 | taco/682 | 1.0 | 1.121925 | 777.0 | 777.0 | $-0.024171$ | 0.000565 | 13.848 |
| 7 | taco/3665 | 1.0 | 1.252026 | 327.5 | 327.5 | $-0.000512$ | 0.000374 | 13.848 |
| 8 | taco/5245 | 0.5 | 0.610024 | 526.5 | 1287.2 | $-0.058698$ | 0.000858 | 13.848 |
| 9 | taco/98 | 0.25 | 0.315222 | 267.0 | 675.8 | $-0.002500$ | 0.000802 | 13.848 |
| 10 | taco/377 | 0.75 | 0.906818 | 558.0 | 521.2 | $0.024115$ | 0.000480 | 13.848 |

Dry run (2 steps, 8 rollouts, `max_new_tokens=4096`, 60/60 usable): elapsed 757.37 s, peak VRAM 10.343 GB, pass rate 0.5 $\rightarrow$ 0.75, passing tokens 1084.0 $\rightarrow$ 240.3 — pipeline exercise only.

## Appendix B. Reproduction anchors

- Loop-axis paired tests: recomputed from item-level `eval_cache/` files by `scripts/analyze_e1_e4_zero_cu.py` (exact McNemar; 20,000-resample paired bootstrap, seed 42).
- F1a/F1b numbers: `data/f1a/stats_339.json`; `checkpoints/f1b_lora_r16_a100_8k/train_metrics.json`.
- F1b paired gate: `results/eval_out/f1b_a100_8k_q18_4k.json` vs.\ `results/eval_out/base_l2_q18_4k.json` (plus `.jsonl` per-problem join on `task_id`, 18/18 matched).
- F1c smoke: `checkpoints/f1c_lora_r16_s10/grpo_metrics.json`; `results/f1c_dryrun_metrics.json`.
- Floodgates: `checkpoints/floodgates_dory_k8/floodgates_bench.json`.
- F1c paired gate: `results/eval_out/f1c_s10_q18_4k.json` (vs.\ base L2 `results/eval_out/base_l2_q18_4k.jsonl`); paired stats `docs/status/PAIRED_STATS.md`.
- Move 37 method/results: `results/eval_out/move37_f1b_n6_2k.json` (built-in prompts); two-phase OOD arm `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_{he_plus,mbpp_plus}_summary.json` (sandboxed `custom_quick` pass@1 `[PENDING]`, P1).
- Move 37 spherical Pareto sweep v3: `results/eval_out/wave6_pareto_move37_f1d/move37_spherical_pareto_v3.{md,json}` (Section 5.7).
- Move 37 adaptive v4 (surprise/angle + depth + vertical loops): `results/eval_out/wave7_f1d_adaptive_v4/move37_adaptive_v4.{md,json}` (Section 5.8); F1d RS truncation stats `results/eval_out/wave7_f1d_adaptive_v4/f1d_rs_stats.json`.
- F2 adaptive direct probe: `results/eval_out/f2_adaptive_f1b_n6_2k.json` (refuted, Section 5.2).
- F1c OOD vLLM evaluation: `results/eval_out/vllm_ood_f1c/he_plus_summary.json`, `mbpp_plus_summary.json`, `f1c_perturb_n12.json`; autopsy `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md` (Section 4.5).
- Six-arm OOD sweep (2026-12-20): `results/eval_out/night1_ablations/{f1b_ood_he_plus,f1b_ood_mbpp_plus,f3_struct_ood_he_plus,f3_struct_ood_mbpp_plus,f1c_guard16_he_plus,f1c_guard16_mbpp_plus,f1b_f3prompt_he_plus}_summary.json`; per-failure autopsy `docs/status/AUTOFA_NIGHT1_F3_COMPLETE_2026-12-20.md` (Section 4.5).
- Contamination audits: `docs/status/CONTAMINATION_AUDIT_2026-12-16.md` (custom suites) and `docs/status/CONTAMINATION_AUDIT_OOD_2026-12-16.md` (HE+/MBPP+, CLEAN) (Sections 3.2, 4.6 P2/P4).
- Phase F3 0-CU foundation: `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`; `scripts/build_f3_structural_sft.py` → `data/f3/f3_structural_noempty_260.jsonl` + `data/f3/stats_f3_noempty.json` (lexical-only −1.66%; structural −49.56%, 1,037,365 → 523,266 Dory tokens, 747 fenced drafts stripped, answers bit-identical); `docs/f3/f3_dsl_v1.gbnf`; `lib/f3_dsl.py`; `tests/test_f3_dsl.py` (17/17 PASS).
- HF decode optimizations: `lib/dory.py`, `lib/gen.py` (Section 3.8).

## Evidence provenance

This draft synthesizes only: `docs/status/MEGAZORD_LEDGER_2026-12-15.md`, `docs/status/F1B_COT_AUTOPSY_2026-12-15.md`, `docs/status/E1_E4_ZERO_CU_2026-12-14.md`, `docs/status/STATUS_2026-11-30.md` (lab collection context: 339/500 F1a solved at that date; INT8 lab shards are data-generation/operational validation only, final gates on A100 BF16), `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md`, and `docs/status/CONTAMINATION_AUDIT_2026-12-16.md`, `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md` (Phase F3 0-CU foundation only, Section 4.6), `docs/status/AUTOFA_NIGHT1_F3_COMPLETE_2026-12-20.md`, with the F1c OOD summary/perturbation JSONs under `results/eval_out/vllm_ood_f1c/`, the six-arm OOD summaries under `results/eval_out/night1_ablations/`, and the Wave 3 Fathom-Code / spherical-gate artifacts under `results/eval_out/wave3_fathom_move37/` (with the v2 spherical-gate artifacts under `results/eval_out/wave5_hypotheses/`). Derived percentages are computed from the published means in those ledgers and labeled "(derived)" where they appear. No external literature numbers are introduced.
