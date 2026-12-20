# Fathom: Break the Ceiling — what actually beats −15% on reasoning compression, and what stacks on Dory
Date anchor: 2026-12-20

**Method:** Fathom 1.8.2 (card → primer → instruments → discovery → shortlist/hops → verify → fit → decide).
**Scope:** public 2025–2026 literature (arXiv, ACL/ICML/ICLR/COLM), fetched at the arXiv abstract; local Dory artifacts (`docs/status/STATUS_2026-12-20.md`, `F3_DSL_SPEC_v1.md`, prior `FATHOM_DENSE_COT_LOOP_2026-12-20.md`).
**Evidence labels:** `[V]` verified on the primary artifact opened in this run (arXiv abstract + id + date, or local status file); `[E]` estimate / secondary summary (incl. numbers verified in the prior Fathom run but not re-opened here); `[U]` unverified.

---

## 0. Constraint / acceptance card

- **Question.** Arthur rejects the first report's ceiling (pure vocabulary macro-tokens: −8% to −15%, max −27%). Which 2025–2026 mechanisms get **40–80% reasoning compression** or **3×–10× effective speedup at no accuracy loss**, and which of them **compose multiplicatively** on **Dory 1.0 4B** (nGPT looped transformer, 72 sublayers, L ∈ {1,2,4}, 42/56 layers sliding-window 1024, 131,072 vocab with 982 unassigned `<SPECIAL_n>` and ~47k dead rows)?
- **Objective.** A Pareto claim (accuracy × tokens × layer-tokens × wall-clock), not a token number. A token win bought with accuracy is a FAIL (`F3_DSL_SPEC_v1.md` §6).
- **Already banked (Axis A, verified local).** `F1c + Think-Guard 16`: HE+ **91.46%** (+1.22 pp) at **2,219.9** total tokens vs Base 5,465.6 (**2.46×**); MBPP+ **78.57%** (0.00 pp) at **1,767.2** vs 4,216.0 (**2.39×**); 0% empty-CoT, 0% truncation. `[V]` `STATUS_2026-12-20.md`.
- **Hard limits.** One 4B model; TACO-only SFT data; OOD gates HE+/MBPP+; untied embeddings + `logit_scale`; no new pretraining; no tokenizer retrain.
- **Kill criteria.** Needs tokenizer retrain, >4B-token continued pretraining, or has no public accuracy measurement.

---

## 1. Decision (read first)

**The −8% to −15% ceiling was a *vocabulary-axis* ceiling, not a reasoning-efficiency ceiling.** The 2026 literature reaches 40–80% only when it changes a *different resource* than the token alphabet: saliency-based trace pruning (**50–60%**, CRISP `[V]`), latent pair superposition with fallback (**20–36%**, SuperThoughts `[E]`), or a verifier-backed speculative stack (**2.07–2.64× latency**, PIPO `[V]`; **2.24×**, ConfSpec `[V]`).

1. **Boldest verified single-axis wins:** CRISP **50–60%** token cut at no accuracy loss `[V]` arXiv:2604.17297 (2026-04-19, ACL 2026 Findings); PIPO **2.07× per-token / 2.64× TTFT**, **+7.15 pass@4** on a **4B** backbone `[V]` arXiv:2605.27255 (2026-05-26); MemoSight **+56% speed / −66% KV at <3% accuracy drop** `[V]` arXiv:2604.14889 (2026-04-16).
2. **Dory's own depth axis is real but unproven on accuracy:** Move 37 `l1_think_l2_code` gives **−30.2% layers/token, 1.42× decode, 1.30× wall** `[V]` local, with **OOD pass@1 still `[PENDING]`**. A trained-free halt rule (converged-token stopping) reaches depth-8 quality at **4.94 loops (38% less)** `[V]` arXiv:2607.14427.
3. **The stack is real but sub-multiplicative on the token axis.** Depth (C) and decoding (F) are orthogonal to the guard (A) and multiply; token-alphabet compression (B) and latent steps (D) reuse the *same* redundancy the guard already removed, so they discount. **Realistic Megazord: 3.1–3.4× verified-safe, 6.5–7.6× with the speculative layer, ~5× net at equal accuracy after re-spending budget.** 10× requires B or D to be genuinely free, which is not yet demonstrated.

---

## 2. Primer summary (vocabulary, this run)

- **Axes of compression** are distinct *resources*: (A) tokens emitted, (B) information per token (alphabet / superposition), (C) compute per token (depth / width), (D) steps of latent computation, (E) how the budget is allocated (rollouts, voting, effort), (F) wall-clock per token (speculative decoding, MTP, batching).
- **Multiplicativity** holds only across different resources. Two methods that both shorten the same trace compete for the same redundant tokens.
- **"Lossless"** in this literature usually means *verifier-exact* (speculative decoding) or *distribution-preserving* (top-k voting), not *information-theoretically lossless*. Papers saying "without compromising accuracy" are self-reported `[V abstract]` until independently replicated.
- **Traps:** (i) token-count ratios are not wall-clock ratios (batching, draft cost, memory-bound decode); (ii) FLOP proxies are not realized speedups (the fixed-point paper says this itself `[V]`); (iii) MATH-500-only results do not transfer to code; (iv) a 4B backbone is not a 70B backbone; (v) a compression that lowers accuracy and then "recovers" it with more rollouts has not won, it has re-spent.

---

## 3. Beyond plain BPE macro-tokens: what 2025–2026 actually achieves

| Mechanism | ID / venue | Date | Measured result | Accuracy | Label |
|---|---|---|---|---|---|
| **CRISP** (intrinsic saliency pruning of CoT) | arXiv:2604.17297, ACL 2026 Findings | 2026-04-19 | **50–60% token reduction** | "without compromising accuracy" (math datasets, several backbones, self-reported) | `[V]` abs |
| **PIPO** (latent input fold + MTP + confidence head) | arXiv:2605.27255 | 2026-05-26 | **2.64× TTFT, 2.07× per-token latency** (Qwen3.5-4B/9B) | **+7.15 pass@4** over regular decoding (AIME 2025, GPQA-D, LCB v6, LongBench v2) | `[V]` abs |
| **ConfSpec** (step-level speculative reasoning, confidence-gated) | arXiv:2602.18447 | 2026-01-28 | **2.24× end-to-end** | matches target-model accuracy; "orthogonal to token-level speculative decoding" | `[V]` abs |
| **MemoSight** (context compression + MTP, unified) | arXiv:2604.14889 | 2026-04-16 (v2 05-28) | **−66% KV, +56% inference speed** | **<3% average drop** on 4 reasoning benchmarks | `[V]` abs |
| **PRICE** (adaptive rollouts + voting-rule choice under budget) | arXiv:2612.23018 | 2026-10-07 | **2.8–3.5× fewer tokens** at comparable accuracy (MATH-500) | dominates every fixed voting rule's frontier | `[V]` abs |
| **Soft-MTP** (KL gradient-recovery for MTP) | arXiv:2610.38331 | 2026-10-28 (v2 11-23) | better speculative decoding, **no extra parameters**, 167M→1.2B | higher zero-shot, stronger math/code after FT | `[V]` abs |
| **Per-Token Fixed-Point** (training-free halt on converged tokens) | arXiv:2607.14427 | 2026-07-15 | **4.94 avg loops vs 8 = 38% less depth** | matches uniform depth-8 across the range (135M, one seed) | `[V]` abs |
| **Conformal Thinking** (risk control for early stopping) | arXiv:2602.03814, ICML 2026 | 2026-02-03 (v2 05-14) | distribution-free risk target, lower+upper stopping thresholds | no headline multiplier in abstract; efficiency gains reported | `[V]` abs |
| **SuperThoughts** (pair → 1 latent, MTP decode 2) | arXiv:2606.13862 | 2026-06-11 | uniform **−47–54%** length; with fallback **−20–36%** | uniform **−14.7–21.3 pp** (1.5B), **−5.6–12.1 pp** (7B); fallback **−1–2 pp** | `[E]` prior run |
| **CODI** (continuous self-distillation) | EMNLP 2025 | 2025 | **3.1×** compression | matches explicit CoT on GSM8K at GPT-2 scale | `[E]` prior run |
| **PUA-BPE** (reasoning-BPE → PUA ids, 1:1 reversible) | arXiv:2611.27326 | 2026-11-20 | **−14.7%** avg, up to **−27.1%** trace | **−1.6 pp** avg (8B–32B) | `[E]` prior run |
| **Shorthand for Thought** (cross-word merges on own traces) | arXiv:2604.26355, COLM 2026 | 2026-09-14 | **−8.1%** mean | TOST ±2 pp: 3/15 equivalent, 11 inconclusive, 1 fails (−3.3 pp) | `[E]` prior run |
| **Multi-Agent Pareto TTS** | arXiv:2605.01566 | 2026 | 34 configs, Pareto front | **+7.1 pp over CoT** at the highest (20×) compute budget | `[E]` snippet |

**Reading.** The 40–80% band is populated by *trace-content* methods (CRISP) and *latent* methods (SuperThoughts-with-fallback), not by alphabet methods. The 3×–10× band is populated by *decoding* methods (PIPO, ConfSpec, MemoSight) and *budget* methods (PRICE). Vocabulary macro-tokens remain the weakest axis of the four.

---

## 4. The Megazord budget equation for Dory

### 4.1 Definition

Effective compute for one solved task:

```
C_eff = (T_think + T_answer) × L̄ × c_layer
```

`T` = tokens, `L̄` = mean loops per token, `c_layer` = FLOPs of one recurrent pass per token. Base L2 has `L̄₀ = 2`. Wall-clock adds a per-token latency factor `s` (speculative/MTP) and a batching factor.

Everything below is a **factor relative to Base L2**:

```
C_eff / C_0 = A × B × D × C × F × E⁻¹
A = token brevity (guard)      B = info per token (alphabet / superposition)
D = latent steps              C = depth per token (loops)
F = wall-clock per token      E = budget re-spent to recover accuracy
```

`A, B, D, E` act on **token count**; `C` acts on **compute per token**; `F` acts on **wall-clock per token**. `A×B×D` are *not* independent (same trace), `C` and `F` are.

### 4.2 Measured values available today

| Axis | Best grounded number | Basis | Label |
|---|---|---|---|
| **A** guard | **2.4×** (2.46× HE+, 2.39× MBPP+) | Dory `F1c + Think-Guard 16`, +1.22 pp / 0.00 pp | `[V]` local |
| **B** alphabet / superposition | **1.15×** (PUA-BPE, −1.6 pp) … **1.6×** (SuperThoughts fallback, −1–2 pp); CRISP's **2.0–2.5×** is a different mechanism (see B′) | multi-model, math-heavy | `[E]` |
| **B′** trace-content pruning | **2.0–2.5×** (CRISP 50–60%) | self-reported, math | `[V]` abs |
| **C** depth | **1.42×** decode / **1.30×** wall (Move 37); **1.62×** (8 → 4.94 loops, fixed-point) | Dory n=6; 135M single seed | `[V]` local / `[V]` |
| **D** latent steps | **1.3–2.0×** (Coconut/CODI class; SuperThoughts 1.25–1.56× with fallback) | small models, GSM8K | `[E]` |
| **F** decoding | **2.07×** per-token (PIPO), **2.24×** (ConfSpec) | 4B backbone for PIPO | `[V]` |
| **E** re-spend | **1/1.3** cost of recovering ~2 pp (PRICE gives 2.8–3.5× token efficiency) | MATH-500 | `[V]` abs |

### 4.3 Stack arithmetic

```
A alone                          = 2.4×
A × C        (decode)             = 2.4 × 1.42 = 3.41×      wall: 2.4 × 1.30 = 3.12×
A × C × F    (wall)               = 3.12 × 2.07 = 6.46×     (or 2.4×1.42×2.24 = 7.63× step-level)
A × B        (discounted 0.5–0.8) = 2.4 × 1.15…1.6 × 0.65 ≈ 1.8–2.5× marginal → 2.4→~3.5–4.0×
A × B′       (CRISP-class)        = 2.4 × 2.0 = 4.8×  (if code transfer holds; unproven)
A × D        (replacement)        ≈ 2.4 × 1.3 = 3.1×  (D partly replaces A; see 4.4)
```

- **5× at equal accuracy** needs `A × C × B` ≈ 2.4 × 1.42 × 1.47, i.e. a *marginal* 1.47× from B/D on top of the guard. Reachable only if B′ (content pruning) transfers to code, or B (fallback latent) keeps −1 pp.
- **10×** needs `A × C × F × B` ≈ 2.4 × 1.42 × 2.07 × 1.4 ≈ 9.9×, i.e. every axis at its optimistic end **and** the accuracy ledger staying ≥ Base. That is a frontier option, not a plan.
- **Net after re-spend (E):** the stack that wins 6.5× wall will have spent ~2 pp of accuracy in B/D; PRICE-style voting buys ~2 pp back for ~1.3× tokens. Net ≈ **5× at equal accuracy**. This is the honest "Megazord" target.

### 4.4 Interference matrix (composition risk)

| Pair | Multiplicative? | Why | Discount |
|---|---|---|---|
| **A × C** | **Yes** | tokens vs loops are different resources; the guard does not change per-token depth | none (0.95–1.0) |
| **A × F** | **Yes** | speculative decoding is verifier-exact and acts per token; fewer tokens × faster per token | none |
| **C × F** | Mostly | the draft model also runs the looped core, so draft cost scales with `L̄` | 0.8–0.9 |
| **A × B** | **No, sub-multiplicative** | both delete the same redundant spans; the guard already removed filler, so macro-token headroom shrinks (PUA-BPE's −14.7% was measured on unguarded traces) | 0.5–0.8 |
| **A × D** | **Replacement, not stack** | the guard is a discrete `</think>` policy; latent CoT has no discrete think tokens to guard. Stack only if the guard runs at the latent-exit boundary | 0.4–0.6 |
| **B × C** | **Synergy (the open gap)** | class-conditioned routing: give macro/latent tokens more loops, ordinary tokens 1 loop. This is the one pair where the product can exceed either factor | 1.0–1.2 |
| **E** | Not a multiplier | a reallocation of the savings; it consumes them | divides |

### 4.5 What this says about Dory's specific anatomy

- **982 `<SPECIAL_n>` + ~47k dead rows** make axis B nearly *capacity-free* (rows already exist) but *training-expensive* (dead rows are untrained; mean-init needs norm calibration on nGPT's normalized embeddings). Capacity is not the bottleneck; data and drift are.
- **42/56 sliding-window 1024** means long traces are already cheap in KV; the guard's win is mostly in generated tokens and per-token latency, and speculative decoding must respect the window when verifying drafts.
- **nGPT normalization** makes averaged/new embedding rows small-norm; any B or D route needs input-side norm calibration (prior run's recipe).
- **Looped core, L ∈ {1,2,4}** is the asset no other 4B model has: axis C is free compute that does not touch the token stream, which is exactly why it is the cleanest multiplier on top of A.

---

## 5. The single boldest mechanism to target

**Token-class-conditioned loop budget with step-level speculative verification** — one policy that gives dense/latent/macro tokens *more* recurrent passes and ordinary tokens *one*, while a confidence-gated draft verifies each reasoning step.

Why it is the boldest *grounded* pick:
- It is the only pair in the interference matrix with **positive** interaction (B × C synergy, §4.4) and it uses Dory's unique asset (the loop).
- Each limb has a verified number on a comparable or smaller model: per-token depth **4.94 vs 8** `[V]` 2607.14427; Move 37 **1.42× decode** `[V]` local; step-level speculation **2.24×** `[V]` 2602.18447; MTP with confidence head **2.07× on 4B** `[V]` 2605.27255.
- The composition is unproven, which is exactly what an experiment is for. Existing routers (T-LoopFormer, TaH, Ouro) are *not* class-conditioned on a compressed token stream; the prior run found no paper combining them.

Product if it works: `A 2.4 × C 1.42 × F 2.07 ≈ 7.0×` wall at equal accuracy after a small re-spend. Even the pessimistic case (`C` fails accuracy, keep `A × F`) is `2.4 × 2.07 = 5.0×`.

---

## 6. #1 experiment to run next

**Three-arm, decode-only, paired A/B on Dory, Think-Guard 16 held fixed** (`n ≥ 126` per arm, HE+/MBPP+, cap 16k, greedy, per-problem JSONL for McNemar):

| Arm | Config | Expected | Pre-registered gate |
|---|---|---|---|
| 0 | `F1c + Think-Guard 16` | 2.4× (control) | HE+ 91.46 / MBPP+ 78.57 |
| 1 | + Move 37 `l1_think_l2_code` | 3.1–3.4× | **≥ Base** (90.24 / 78.57), 0% empty, 0% trunc |
| 2 | + step-level speculative draft (ConfSpec/PIPO-style confidence head) | 6.5–7.6× wall | same accuracy gate, report wall not just token ratio |

Gating pre-step (P1, already `[PENDING]`): Move 37 OOD pass@1 on n=9→126 sandboxed. If arm 1 fails accuracy, keep arm 0 × arm 2 (5.0×) and drop depth from the stack.

Why this and not a vocabulary arm: the vocabulary ceiling is already measured at −15%; every further point there costs accuracy. The depth and decoding axes are where the 2026 record actually lives.

---

## 7. Recommendations (ranked)

1. **Run the three-arm stack test (§6).** It is inference-only, uses no new SFT data, and every arm has a pre-registered gate. It answers "5×?" in one session.
2. **Treat CRISP as the content-pruning arm of F3** (not as a vocabulary arm): train Dory's saliency signal (termination-token attention) on TACO traces, gate on HE+/MBPP+. `[V]` 50–60% on math needs an OOD code check before any claim.
3. **Only after C×F is banked**, spend on axis B (macro-tokens / fallback latents) with the prior run's asymmetric-init + norm-calibration + 50-step probe, and expect a *marginal* 1.15–1.3×, not 1.6×.
4. **Use PRICE-style adaptive voting as the accuracy-recovery valve**, not as a speedup: it is the cheapest way to buy back the ~2 pp the B/D axes cost.
5. **Do not pursue latent-only CoT (D) as a stack** until the guard interface is resolved; it replaces A rather than multiplying it.

---

## 8. Unresolved / conflicting

- CRISP's 50–60% is self-reported on mathematical datasets; no independent replication and no code-benchmark number found. `[V]` claim, `[U]` transfer.
- PIPO is verified at 4B (Qwen3.5-4B) but on a standard dense transformer, not a looped nGPT with sliding-window attention; the draft/verify path under 42/56 sliding-window layers is untested. `[U]`
- Move 37's accuracy is `[PENDING]`; the 1.42× decode is verified but n=6 and greedy. `[V]` speed / `[U]` accuracy.
- The fixed-point halt result is one 135M model, one seed, FLOP proxy only; the authors explicitly make no FLOP-matched parity claim. `[V]`
- SuperThoughts (fallback −1–2 pp) and SPOT (+2.3 pp) disagree in sign on accuracy; unresolved. `[E]`
- Whether the guard's 2.4× and a content pruner's 2.0× really multiply at 0.65 discount or worse is unknown; only the paired experiment settles it. `[U]`

---

## 9. Coverage receipt

1. **Primer:** ignorance triggers fired on the 2026 vocabulary (latent/soft tokens, MTP, step-level speculative reasoning, risk-controlled stopping, Pareto TTS). Sources: prior local Fathom report + arXiv listing searches. Attributes extracted: token ratio, accuracy delta, layers/token, wall-clock, KV. Vocabulary kept for search only, never as candidates.
2. **Channels:** (a) authority/curated — arXiv cs.CL/cs.AI/cs.LG listings 2026, ACL/ICML/ICLR venue tags; (b) practitioner/community — GitHub project pages cited inside abstracts (PIPO, Soft-MTP, depth-recurrent-convergence); (c) property-first enumerated queries on arXiv/web by attribute (`compression × accuracy`, `speedup × matching accuracy`, `loops × reduction`, `fewer tokens × same accuracy`) rather than by name. No offline arXiv index with facets was available in this lane; enumeration was search-based, stated as such.
3. **Instruments found → used:** arXiv abstract pages as the primary artifact (8 opened this run); local status docs as the primary artifact for Dory numbers. Limits: HTML/PDF full texts not read; only abstracts verified, so method-level details (datasets, seeds) are `[U]` where the abstract is silent.
4. **Enumerated property-first query:** `arXiv 2026 × {reasoning compression, speculative chain-of-thought, token merging, latent/soft thinking, loop depth reduction, test-time budget, vocabulary pruning}` sorted by relevance; N = top 10 per query; named results are the table in §3. Re-runnable as the exact query strings in this file.
5. **Relation + brand/catalogue hops:** CRISP → SCA → ChainPrune → CRAFT-Rewrite (trace-content family); PIPO → MemoSight → SuperThoughts → Soft-MTP (compression + MTP family); ConfSpec → DREAM-R → Ocyroe (step-level speculation family); Move 37 → fixed-point halt → CDB → SwiftLoop (depth family). Promoted neighbours: CRISP, ConfSpec, PIPO, MemoSight, per-token fixed-point.
6. **Excluded:** anything needing tokenizer retraining or new pretraining (card kill criteria); items verified only in snippets are labelled `[E]`, not dropped silently. No candidate was cut merely for being unknown.
