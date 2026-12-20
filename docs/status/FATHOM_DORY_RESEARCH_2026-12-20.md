# Fathom research for Dory 1.0 4B compression — 2026-12-20

**Method:** Fathom 1.8.2 funnel (card → primer → instruments → discovery → shortlist/hops → verify → fit → decide).
**Scope:** `~/.agents/memory`, `community-memo` (collection 2026-12-19), `coder-comprimido/docs`. No unbounded scan of `Documents`.
**Evidence labels:** `[V]` verified on a primary artifact I read locally (exact file, date); `[E]` estimate/secondary summary (community-memo abstract, self-reported number); `[U]` unverified.

---

## 0. Constraint / acceptance card

- **Question.** Which concrete 2026 methods and which locally recorded facts should drive Dory's next experiments on F3 (dense/telegraphic CoT), F2/Move 37 (adaptive loop depth), F4 (Coconut latent reasoning) and F5 (vocab pruning) — and what must be reported so that negative results are publishable?
- **Objective.** A Pareto shift: equal accuracy with fewer tokens/layer-tokens, or better accuracy at equal tokens. A token win bought with accuracy loss is a fail (project rule, `F3_DSL_SPEC_v1.md` §6 [V]).
- **Hard limits.** One 4B nGPT looped model, 72 sublayers (16 in / 40×L rec / 16 out), L ∈ {1,2,4}; TACO-only training; OOD gates on HE+/MBPP+/custom; Dory tokenizer 131,072 vocab [V, `F5_VOCAB_AUDIT_2026-12-16.md`].
- **Unknowns that would change the plan.** (a) Is the F1c `nothink` collapse caused by GRPO or already by F1b? (P6 ablation, pending [V]). (b) Does F3 structural compression preserve *reasoning* quality, or only answers? (c) Does a trained DSL beat the English prior at 4B?

---

## 1. Decision (read this first)

1. **F3:** do **not** fund more lexical DSL work. The measured lexical ceiling on real Dory traces is **−1.66% tokens** (1,037,365 → 1,020,129), with **14 intuitive rules rejected by BPE** because the "symbolic" form was equal or more expensive [V, `F3_TOKENIZER_AUDIT_2026-12-16.md` §6]. The only F3 arm worth GPU time is the already-built **structural-telegraphic** corpus (−49.56% tokens, 338/338 answers bit-identical, 260/260 no-empty) [V, `STATUS_2026-12-16.md`] trained and gated against the F1b/F1c frontier with an explicit `nothink` guard.
2. **F2 / Move 37:** stop zero-shot probes. Both were refuted on Dory: geodesic gate `mean_cos_in_l1 = 0.036–0.038`; `lm_head(h_loop1)` top-1 agreement **0.0%** [V, `STATUS_2026-12-16.md` §5]. The literature is consistent: adaptive depth pays only when a **decider/stop head is trained** (Think-at-Hard, TaH2, LoopFormer, InfiLoop) [E, community-memo 2026]. Keep Move 37 (`L1` think → `L2` code: 1.42× decode, 1.30× wall, −30.2% effective layers, n=6 built-in) [V] and spend the next CU on its **functional OOD pass@1** plus a trained L1-exit head.
3. **F4:** Coconut is not a general win. The original paper's own numbers are CoT 42.9% vs Coconut 34.1% on GSM8K, while latent wins on search-heavy logic (ProntoQA/ProsQA) [E, arXiv:2412.06769 via community-memo]. For Dory, treat F4 as a **search/logic compression** experiment, not a math one, use the `h_out` feedback arm (the `h_rec` arm is contradicted by F2 geometry) [V, `F4_SPHERICAL_COCONUT_SPEC.md` §1], and add auxiliary step supervision rather than outcome-only reward.
4. **F5:** defer. Pruning to K=32k saves **4.60% of L2 decode MACs** and 0.938 GiB BF16; K=64k saves only 3.07% [V, `F5_VOCAB_AUDIT_2026-12-16.md` §4]. It is a deployment-memory knob, not a research headline, and its gate (accuracy within 1 pp, ≤+5% token inflation, SciCode not −2 pp) is [V, `F5_VOCAB_PRUNING_SPEC.md` §5].

---

## 2. Primer summary (vocabulary used below)

- **Dense / telegraphic CoT:** compressed reasoning surface — filler deletion, symbol substitution, block DSL (`spec:`/`goal:`/`inv:`/`ALGO:`/`edge:`/`chk:`). Distinct from **latent CoT** (continuous states, no tokens).
- **BPE token-cost trap:** a visually symbolic form can be 2–4 tokens in Dory's tokenizer (`∀∈` = 4, `∀` = 2, `∧` = 2) [V, audit §3]; standalone costs are not additive in context (±1 token at boundaries) [V, audit §7].
- **Premature `nothink`:** the model emits `</think>` immediately; on F1c it is ~48% of OOD rows and 70.5–73.9% of failures [V].
- **Looped / recurrent-depth LM:** shared block applied L times; effective depth ≠ parameter count.
- **Latent overthinking:** later recurrent iterations overwrite correct early deductions (InfiLoop, arXiv:2610.11570) [E].
- **Coconut:** feed the last hidden state back as the next input embedding instead of decoding a token [E, 2412.06769].
- **Vocab pruning:** removing embedding + `lm_head` rows; on Dory they are **untied** (two matrices + `logit_scale`) [V, F5 audit §4].

---

## 3. F3 — dense / telegraphic / DSL CoT

### 3.1 What the local evidence says [V]

| Artifact | Number | Reading |
|---|---|---|
| `F3_TOKENIZER_AUDIT_2026-12-16.md` §6 | lexical delete+replace = **−1.66%** (17,236 / 1,037,365) | Pure phrase substitution is nearly exhausted. |
| same §2 | verbose/hesitation load = **2.42%** greedy non-overlapping | The de-duplicated ceiling is below 2.5%. |
| same §3 | ASCII/math cheapest-or-tied 27/48; telegraphic 34/48; CJK 20/48 | No single notation family wins; measure per concept. |
| `STATUS_2026-12-16.md` | structural corpus **−49.56%** (1,037,365 → 523,266), 747 fenced drafts removed, 338/338 answers identical | Most of the win is removing code drafts and structure, not synonyms. |
| `F3_DSL_SPEC_v1.md` §6 | Gate: Pareto left of F1b/F1c, OOD only, ≤ truncation/empty rates | The gate already forbids the obvious cheats. |

### 3.2 What works elsewhere [E]

- **Chain of Draft** (arXiv:2502.18600): minimalistic intermediate thoughts; up to **7.6% of CoT tokens** with matching accuracy.
- **Sketch-of-Thought** (arXiv:2503.05179): conceptual chaining / chunked symbolism / expert lexicons; up to **84%** token reduction with minimal loss, sometimes accuracy gain on math and multi-hop.
- **C3oT** (arXiv:2412.11664): conditioned compressor + short/long joint training; **>50%** compression without effectiveness loss.
- **TokenSkip** (arXiv:2502.12067): skip low-importance CoT tokens; **−40%** on GSM8K with **<0.4%** drop.
- **SEER** (arXiv:2509.14093): self-generated concise data + filter; **−34.6%** on software-engineering benchmarks with *improved* task performance and fewer loops.
- **Self-training concise reasoning** (arXiv:2502.20122): best-of-N + few-shot conditioning; **−30%** average across five families on GSM8K/MATH at maintained accuracy.

### 3.3 What fails, and why

1. **Lexical-only compression plateaus below 2% on Dory.** The verbose words are not where the tokens are; the long tail is code, identifiers, and restated problem text [V, audit §2: `code within delimiters` 1,116 occurrences etc.].
2. **"Symbolic" is not "cheap".** 14 rules were rejected after exact measurement; a dense-looking DSL can *increase* tokens (`for example` → `e.g.` = 2 → 3) [V, audit §6].
3. **Compression without content selection removes reasoning, not just words.** The structural corpus strips 747 fenced code drafts while keeping answers identical [V]; that is safe for answer-identity but untested for *generalization* — the model may have been relying on the draft.
4. **Dense formats can lower accuracy by shifting the model off its pretrained distribution.** Short/compressed CoTs are known to reduce accuracy even when key information is kept (motivation stated in arXiv:2412.11664) [E]; CoT accuracy follows an inverted-U in length (arXiv:2502.07266) [E].
5. **Length pressure creates the `nothink` shortcut.** F1c reached −25.5% CoT but produced 47.6%/48.7% empty CoT and a significant pass gap (Fisher p=0.0072 / 1.7e−7) [V]. A denser format makes `</think>` cheaper still; without a guard, F3 can "win" on tokens by collapsing to no reasoning.
6. **Faithfulness/monitorability trade.** Under length pressure, CoT faithfulness falls in most settings while monitorability is more robust (arXiv:2610.03509) [E]. Dense DSL should therefore log a reversibility spot-check (already required, spec §6.7).

### 3.4 Actionable F3 experiments

- **F3-A (must do):** train the structural-noempty corpus (260 rows), evaluate OOD HE+/MBPP+ at 16k, and compare `(accuracy, mean think tokens, empty-CoT)` against F1b and F1c. Pre-register: pass if Pareto-left of both. `[V]` data exists; gate exists.
- **F3-B (cheap, high information):** ablate *format* vs *content*: same 260 traces (a) DSL, (b) plain telegraphic English (no markers), (c) original English. This isolates whether the gain comes from the block grammar or from the removed drafts.
- **F3-C (anti-collapse):** at inference, mask the `</think>` logit for the first N tokens (or until ≥1 `chk:` block) and measure accuracy/token delta. This tests whether the empty-CoT is a decoding shortcut or a learned mode. Pair with a length-aware reward that pays only on `passed=True` and non-truncated (already implied by paper §3.5 [V]).
- **F3-D (paper framing):** report F3 as a **third compression axis** (representation density) alongside CoT length and recurrent depth; always report layer-tokens = total tokens × effective layers, so a DSL win cannot hide behind loop count.

---

## 4. F2 / Move 37 — looped transformers, test-time recurrence, adaptive depth

### 4.1 Local evidence [V]

- Move 37 `l1_think_l2_code`: layers/token 116.94 → 81.64 (**−30.2%**), decode 5.85 → 8.31 tok/s (**1.42×**), wall 1.30×, `l1_exit_rate` 0.832, n=6 built-in, greedy, 2,048 cap. Functional OOD pass@1 **pending** (P1).
- Geodesic exit gate: `mean_cos_in_l1` **0.036–0.038** → refuted.
- Direct probe `lm_head(h_loop1)`, threshold 0.85: top-1 agreement **0.0%**, `l1_exit_rate` **0.0%**, speedup 1.00× → refuted. Architectural reading: `h_loop1` is pre-output-block and misaligned with `lm_head`.
- Floodgates K=8: acceptance 13.87%, **0.53×** → rejected.
- Loop axis (custom_v3, n=126, 0% truncation): L1 0.8492 / L2 0.9127 / L4 0.9127; at equal layer-tokens L1 wins in every unclamped region [V, paper §4.1].

### 4.2 What the 2026 looped-LM literature adds [E]

| Paper (arXiv) | Finding relevant to Dory |
|---|---|
| *How much is one recurrence worth?* (2604.21106) | recurrence-equivalence exponent **φ=0.46**: one extra loop ≈ 0.46 unique blocks; truncation lowers φ to 0.38, hyperconnections raise it to 0.65. Dory's L2→L4 null is exactly the "loops are not free depth" regime. |
| *Truncate or not* (2610.26030) | Across ~600 runs, full BPTT through fewer loops beats truncated BPTT at matched compute; compute-optimal is **two loops**. Aligns with Dory's L2 choice. |
| *Closing the loop* (2610.00673) | Practical recipe; a learned input-mixing scalar + smoothed exit loss converts dense → looped. Suggests cheap retrofit tricks if Dory ever changes training. |
| *DeepLoop* (2607.13491) | Residual scaling must account for parameter visits; exponent rises 1/4 → 1/2 with loop count. Explains instability at high L. |
| *Think-at-Hard* (2511.08577) | Latent overthinking is real: oracle iteration policy gains up to 7.3%; a **trained decider** skips 93% of tokens and still gains 3.8–4.4%. This is the positive version of Dory's refuted zero-shot probe. |
| *TaH2* (2609.35748) | Trained iteration decider improves the accuracy–compute slope by 53%; fixed-depth looping wastes iterations on tokens that do not benefit. |
| *InfiLoop* (2610.11570) | Loop-native residual connections suppress latent overthinking; keeps improving past 20,000 test-time steps on Sudoku. Relevant to Dory's 40-layer recurrent block at L4. |
| *LoopFormer* (2602.11451) | Budget-conditioned loops via shortcut consistency; elastic depth at inference. |
| *Jacobian lens on looped transformers* (2609.01924) | One lens **per iteration** is required; Ouro cancels and rewrites its state each loop, so edits in loop 2 are largely undone later. A warning against single-lens probes. |
| *LOTUS* (2606.31779) | Looped backbone + parallel supervision on latent CoT steps is the first latent-CoT method to match explicit CoT at 3B. Directly relevant to F4. |
| *LoopVQ* (2611.05304) | KV across loops is highly redundant; 0.5 bit/element works. Relevant to Dory's `per_loop` vs `last_loop` KV finding. |
| *MixLoop* (2612.15467), *ARLoop* (2611.05234), *LoopDistill* (2612.12385), *LoopSpec* (2609.17184), *DAS* (2609.34538), *LoopAhead* (2610.21594) | Depth-specific adapters, attention-residual aggregation, depth-aware distillation, and self-speculative decoding all exploit the same fact: different loop depths solve different sub-problems. Move 37 is the hand-designed version of this. |

### 4.3 Actionable F2/Move 37 experiments

- **F2-A (train the exit head):** attach a small head to the **post-output-block** state (`h_out`) at L1 and L2, label by "L2 changes the answer / L1 is already correct" on TACO rollouts, and gate at inference. The zero-shot probe failed for a specific architectural reason [V]; a trained head is the supported path [E, TaH/TaH2].
- **F2-B (Move 37 functional gate):** run the pending OOD pass@1 for `l1_think_l2_code`. A 1.42× throughput win is not a compression result until accuracy is measured [V, P1].
- **F2-C (phase asymmetry, not per-token):** Move 37's 83.2% L1 exit during think suggests the useful signal is *phase*, not token confidence. Test `L1` for the whole think block + `L2` for code vs per-token deciders; the phase policy is cheaper and more stable.
- **F2-D (report the null):** L4 = L2 at +71% layer-FLOPs is a clean negative result [V]; pair it with φ=0.46 [E] to explain why, rather than treating it as a failure.

---

## 5. F4 — Coconut / latent-space reasoning

### 5.1 What is already decided locally [V]

- Dory's hidden states live on the unit sphere `S^2559` (nGPT slerp + `justnorm`), so Coconut's usual norm-blowup failure is removed [V, `F4_SPHERICAL_COCONUT_SPEC.md` §1].
- Primary arm = `h_out` feedback; `h_rec` is a pre-registered ablation because the F2 probe showed `lm_head(h_loop1)` is near-orthogonal to the final space [V, §1].
- Fixed-K schedule; no learned exit in v1 because F1c's premature `nothink` is exactly the failure mode to avoid [V, §4].
- Gate mirrors F1c-v2: ≤1 pp loss overall and per level, ≥30% fewer total positions, empty-CoT ≤20% [V, §5].

### 5.2 What the literature says [E]

- **Coconut (2412.06769):** GSM8K CoT 42.9% vs Coconut 34.1%; wins on ProntoQA/ProsQA. Latent BFS/superposition is the mechanism [E].
- **Reasoning by superposition (2505.12514):** proves continuous thoughts can encode multiple search frontiers; discrete CoT must commit to one path. This is the strongest theoretical reason to use F4 on search-heavy code tasks.
- **Dropout-GRPO (2606.10184):** latent rollouts are deterministic → GRPO advantage collapses; a shared Bernoulli mask across latent steps restores variance. Coconut 27.29 → 29.01 on GSM8K. If Dory RL-trains F4, this is mandatory, not optional.
- **ReGuLaR (2601.23184):** VAE formulation with rendered-CoT guidance; latent compression without guidance degrades.
- **Geometric decomposition (2612.28819):** outcome-only latent training converges to an "ideal exit"; principal/orthogonal decomposition auxiliary loss gives 12.7–35.5% relative Pass@1 gains on hard math.
- **Discrete Latent Reasoning (2606.29712):** continuous latents are hard to train; converting them to discrete latent tokens gives up to 20× compression and interpretability.
- **Adversarial robustness of latent reasoning (2609.22228):** latent reasoning models are generally *less* robust than explicit CoT under perturbation, especially white-box. Dory's MaxxBench-style perturbation check should be mandatory for F4.
- **Survey (2507.06203)** and **LOTUS (2606.31779)** give the taxonomy and the one recipe that matched explicit CoT at 3B.

### 5.2 Actionable F4 experiments

- **F4-A (cheapest informative):** geometry smoke on the existing F1b/F3 checkpoint: K=0 equivalence, `‖h‖`, `cos(h_out,h_rec)`, `W_lat` drift, `per_loop` vs `last_loop` KV. All CPU/tiny GPU, no training [V, spec §6].
- **F4-B (task choice):** first gate on a **search/logic** slice of the custom benchmark (grid_passes, pile_game, step_ways, spiral, intervals_gap are the discriminative families [V, memory `bench-custom-decisao`]), not on math. Coconut's own evidence is strongest there [E].
- **F4-C (supervision):** if outcome-only F4 stalls, add per-latent-step gold supervision (LOTUS-style) or the geometric-decomposition auxiliary before scaling K. This is the difference between "Coconut" and "working latent CoT" in 2026 [E].
- **F4-D (RL):** if GRPO is used, use structured dropout across latent steps (dropout-GRPO) [E].
- **F4-E (report):** always report latent_steps as tokens-equivalent, sublayer-evals, GFLOP, KV bytes, and wall time (already in spec §5.1 [V]).

---

## 6. F5 — vocabulary pruning

### 6.1 Local facts [V]

- Vocab 131,072, untied embeddings + `lm_head` + `logit_scale`; lm_head = **6.13%** of L2 decode MACs.
- K=16,384: OOD combined occurrence coverage **95.62%**, unique recall **80.19%**, −5.36% decode MACs, 1.094 GiB BF16.
- K=32,768: 98.25% / 89.50%, −4.60%, 0.938 GiB.
- K=49,152: 99.31% / 94.24%, −3.83%, 0.781 GiB.
- K=65,536: 99.73% / 97.29%, −3.07%, 0.625 GiB.
- At K=16k the kept set already covers **100%** of train-positive ids; larger K buys only unseen-text ASCII insurance.
- Frequency-selected sets are **not merge-closed**: at 32k, 98.8% of kept merge results have a fully kept split, 389 do not; full ancestor closure would need 41,115 ids at 32k.

### 6.2 Relevant literature [E]

- Tokenizer choice affects fairness/cost across languages; the same text can differ up to 15× in tokens (arXiv:2305.15425) [E]. Dory's 131k vocab has 47,781 non-ASCII ids [V], so aggressive pruning is also a multilingual-capability decision.
- No single tokenizer feature reliably predicts downstream performance (arXiv:2610.21679) [E] → coverage tables are diagnostics, not gates; generation gates are required.
- Rank-factorized **tied** embeddings cut vocabulary weights by 74.5% in a small-model report (arXiv:2611.28502) [E]; Dory is untied, which is why pruning saves two matrices but also why tying is a separate, larger design question.

### 6.3 Actionable F5 experiments

- **F5-A (defer):** do not spend a GPU session on F5 until F2/F3/F4 settle or VRAM binds [V, spec §6].
- **F5-B (if run):** primary arm K=32,768; rebuild tokenizer with merges filtered to all-three-kept; short fine-tune; gate on HE+/MBPP+ within 1 pp, ≤+5% token inflation, SciCode −2 pp max [V, spec §4–5].
- **F5-C (cheap side experiment):** measure the *exact* pruned re-encode inflation on the F1/F3 corpora before any weight surgery; the audit's +1.77% at 32k is a merge-tree estimate [V, §3 caveat].
- **F5-D (paper framing):** F5 is a memory/Pareto knob, not a compression-of-reasoning result; keep it in the deployment section.

---

## 7. Empirical hypotheses to test (pre-registered style)

Each: **prediction**, **falsifier**, **why it matters**.

- **H1 (dense DSL helps only structurally).** Prediction: F3-structural beats F3-lexical on tokens by >10×, and beats English F1b at equal accuracy. Falsifier: accuracy drop >1 pp on HE+/MBPP+ while tokens fall. Matters: decides whether F3 is a paper axis or a dead end.
- **H2 (BPE trap).** Prediction: on Dory, median per-concept saving of "telegraphic" over verbose is ≤1 token, and ≥25% of intuitive rules are non-cheaper. Falsifier: a symbol set with >2-token median saving. Matters: stops designing DSL by intuition. Already partly confirmed [V].
- **H3 (premature `nothink` is a length-reward artifact).** Prediction: F1b-merged OOD empty-CoT ≪ 48% (closer to its 11% fast-gate), implicating GRPO `len_alpha=0.3`. Falsifier: F1b ≈ F1c empty rate → blame the SFT `nothink` stage. Matters: fixes the F1c-v2 design (P6) [V, paper §4.5].
- **H4 (dense format increases the collapse risk).** Prediction: F3-SFT has higher empty-CoT than F1b at equal length reward. Falsifier: no increase. Matters: the F3 gate must include an inference-time `</think>` guard arm.
- **H5 (trained exit beats zero-shot).** Prediction: a post-output-block L1/L2 decider reaches ≥70% of Move 37's layer saving at ≤1 pp accuracy loss. Falsifier: no better than the 0.0% zero-shot probe. Matters: the only supported path for F2.
- **H6 (latent wins on search, loses on math).** Prediction: F4 ≥ F3 on search-heavy custom families, F4 < F3 on arithmetic/math. Falsifier: uniform win or uniform loss. Matters: task selection for F4 and the paper's scope.
- **H7 (outcome-only latent training underperforms).** Prediction: adding step supervision (LOTUS/geometric) improves F4 Pass@1 by ≥10% relative over outcome-only at the same K. Falsifier: no difference. Matters: avoids repeating Coconut's small-scale failure [E].
- **H8 (vocab pruning is a memory knob, not a speed knob).** Prediction: K=32k gives <5% decode speedup but ≥0.9 GiB BF16 saving. Falsifier: >10% speedup. Matters: sets expectations and avoids overclaiming [V, F5 audit §4].
- **H9 (structural pruning removes real reasoning).** Prediction: a model trained on F3-structural has lower OOD accuracy than one trained on the same traces with drafts kept but compressed, despite identical training answers. Falsifier: equal OOD accuracy. Matters: the honest negative-result control for F3.

---

## 8. Honest failure analysis for the paper

**When dense CoT compression fails or plateaus (and why):**

1. **Token accounting is not information accounting.** A dense trace can be shorter yet *harder* to model: rare symbols sit in low-frequency embedding regions, and each symbol must carry the semantics that English spread over several tokens. The compression is real in tokens, possibly negative in learnability.
2. **The tokenizer, not the language, sets the floor.** With a 131k vocab that has no cheap merge for `∀`, `∈`, `∧` [V], a math-symbol DSL pays a BPE tax before any reasoning happens. A DSL designed for a different tokenizer does not transfer.
3. **Shortening can delete the scaffold the model uses.** Structural pruning removed 747 code drafts [V]. Answer-identity on the training set does not prove the model can re-derive the answer OOD (H9).
4. **Length pressure is an adversarial selector for `nothink`.** F1c is the local proof: tokens −82%, accuracy −4.3/−6.4 pp, with failures concentrated at zero CoT [V]. A dense format makes the exit token cheaper, so the same pressure is more dangerous, not less.
5. **Latent compression fails at small scale without dense supervision.** Coconut loses to CoT on GSM8K at GPT-2 scale [E]; LOTUS only closes the gap at 3B with per-step supervision [E]. Dory is 4B, but only 338 SFT rows.
6. **Adaptive depth fails when the signal is zero-shot.** Dory's own probes are the counterexample: two independent signals, both ~0 [V]. The 2026 looped-LM literature independently converged on *trained* deciders and loop-native residuals [E].
7. **Overthinking is a real failure mode, not just verbosity.** Marginal returns fall and models can abandon correct answers at higher budgets (arXiv:2604.10739) [E]; latent overthinking is the looped analogue (InfiLoop) [E]. Report accuracy–tokens–latency Pareto points, never a single token number.

**Recommended paper framing.** "Four compression axes of a looped LM: CoT length, representation density, recurrent depth, latent steps, plus a deployment vocab axis. Each is measured in layer-tokens and gated on OOD accuracy × tokens × truncation, with pre-registered negative results." That framing lets the F2 refutations and the L4 null be contributions rather than gaps.

---

## 9. Insights from Arthur's local memory / community-memo

- **Dory memory (2026-12-16) is the authoritative state** [V]: F1b/F1c checkpoints, 157.79 CU, OOD numbers, Move 37, refuted probes, F3 foundation, and the "pronto p/ disparar" list. Any report must supersede, not silently contradict, `STATUS_2026-12-16.md`.
- **`bench-custom-decisao`** [V]: only 5 families discriminate; hard at 16k measured tokens, not reasoning; official sampling config must be checked for every model. This is why F3/F4 gates should use the discriminative families and cap generously.
- **`f1a-decisoes`** [V]: the theoretical doc assumes B=15–22, L_ref=35–45, while Dory uses 5–11k CoT; `L_ref` must be calibrated to the real median or the reward is ~0. Relevant to any F3/F4 length reward.
- **`openai-distillation-post-dory`** [E]: after light RL, summary-trained students beat exact-CoT students at low inference budgets. Indirect motivation only; do not distill from closed APIs.
- **`community-memo`** (2,742 papers, 757 posts, 731 models, collection 2026-12-19) [V, counts from memory note]: the vault is a discovery index, not a primary source. Every paper number above is [E] because I read the vault abstract, not the paper. Before citing any in the Dory paper, open the arXiv full text.
- **`bookmarks-candidatos-2026-12-17`** [V]: StepJEPA wins only on synthetic iGSM and loses to CoT on GSM8k; NanoQuant needs CUDA. Relevant caution against adopting latent-reasoning wins from synthetic domains.

---

## 10. Unresolved / conflicting

- **F3 trained generation:** no F3 checkpoint exists yet; all F3 numbers are corpus/estimator, not generation [V]. Any claim is `[U]` until the gate runs.
- **F1b vs GRPO cause of `nothink`:** unresolved; P6 ablation pending [V]. F1b empty-CoT is 11.11% on the censored gate but OOD F1b is not measured.
- **Move 37 accuracy:** pending (P1) [V]; the literature predicts a phase-dependent trade-off but does not settle it.
- **Coconut vs Dory geometry:** the `h_out` arm is a design choice, not a measured result; `h_rec` could still work after training [V, spec].
- **Vocab pruning multilingual cost:** the audit's OOD corpus is English/code only; 47,781 non-ASCII ids exist [V] and their downstream value is unmeasured [U].
- **Community-memo entries** are AI-written abstract summaries (the vault says so) [V, `community-memo.md`]; dates/IDs were taken from filenames and are reliable as catalogue keys, but numbers must be checked at the arXiv source.

---

## 11. Coverage receipt

1. **Primer:** ignorance triggers fired on Dory's looped/nGPT geometry, latent-CoT vocabulary, and vocab-pruning mechanics. Primer sources: `F3_TOKENIZER_AUDIT`, `F3_DSL_SPEC`, `F4_SPHERICAL_COCONUT_SPEC`, `F5_VOCAB_AUDIT`, `F5_VOCAB_PRUNING_SPEC`, `STATUS_2026-12-16`, `DRAFT_DORY_COMPRESSION`, plus community-memo topic maps for latent reasoning and looped architectures. Attributes extracted: tokens, layer-tokens, empty-CoT, truncation, pass@1, KV mode, merge closure, OOD coverage. Still unknown: trained-F3 behavior, F1b OOD, F4 trained behavior.
2. **Channels:** (a) authority/curated — community-memo `Papers/` maps and `Temas/`; (b) practitioner/community — community-memo `Posts/` and Arthur's memory notes; (c) property-first local enumeration — exact greps over `Papers/` by capability terms (looped/recurrent, latent/Coconut, CoT compression, pruning, overthinking). New candidates per channel: looped 23 matching lines; latent/Coconut 29; CoT compression 3 (+ related 30); pruning 15; overthinking 30 (some channels capped/truncated by the grep limit).
3. **Instruments found → used:** Dory custom benchmark (`lib/custom_bench.py`, discriminative families) as harness reference; the F3/F4/F5 gate specs as checklists; community-memo `Temas/` and `Mapas/` as graph indexes. Limits: no HF/arXiv network access was used, so paper-level verification is [E].
4. **Enumerated property-first query per index:** `community-memo/Papers/**/*.md` with ripgrep patterns `looped transformer|recurrent depth|test-time recurrence`, `Coconut|latent reasoning|continuous thought`, `telegraphic|CoT compression|reasoning compression`, `vocab(ulary)? prun|embedding.*prun|tokenizer.*prun`, `overthinking|budget forcing|early exit`, sorted by file path (the index has no attribute facets offline), N = all matches up to the tool cap. Total candidate corpus 2,742 papers [V, memory note]. Blocked: no arXiv/HF network in this lane; routed through the vault's local abstracts instead.
5. **Relation + brand/catalogue hops:** from Coconut (2412.06769) → dropout-GRPO, ReGuLaR, geometric decomposition, DLR, survey, LOTUS; from looped transformers → MixLoop, ARLoop, DeepLoop, LoopDistill, LoopVQ, TaH/TaH2, InfiLoop, LoopFormer, Jacobian lens; from Chain of Draft → Sketch-of-Thought, C3oT, TokenSkip, SEER, concise self-training. Promoted neighbours that rival the shortlist: TaH2, InfiLoop, LOTUS, dropout-GRPO.
6. **Excluded:** unverified [U] items are flagged in §10 (F3 generation, Move 37 accuracy, F1b OOD, multilingual pruning cost). Failed criteria: none of the shortlisted local methods; Floodgates and the two F2 probes were already refuted on measurement [V] and are reported as negatives, not re-litigated.
