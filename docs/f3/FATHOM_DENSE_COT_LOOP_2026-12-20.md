# Fathom survey: dense CoT macro-tokens, warm-start init, macro-token × adaptive loop depth
Date anchor: 2026-12-20

**Method:** Fathom 1.8.2 (card → primer → instruments → discovery → shortlist/hops → verify → fit → decide).
**Scope:** public literature 2023–2026 (arXiv, COLM/ICML/NeurIPS/TMLR, GitHub), plus the two local Dory artifacts named in the brief. No unbounded scan of `Documents`.
**Evidence labels:** `[V]` verified on the primary artifact I opened (arXiv abstract/HTML, proceedings page, repo); `[E]` estimate or secondary summary (search snippet, vault note); `[U]` unverified.

---

## 0. Constraint / acceptance card

- **Question.** For Dory 1.0 4B (looped nGPT, 72 sublayers, L ∈ {1,2,4}, 131,072 vocab, 982 unassigned `<SPECIAL_n>` ids):
  (1) is there a literature-backed way to collapse recurring CoT spans into few macro-tokens for **≥33% CoT compression without accuracy loss**; (2) does **warm-start initialization** of the new `embed_tokens` / untied `lm_head` rows buy **5–10× fewer SFT/LoRA steps** or work zero-shot; (3) is **macro-tokens + per-token adaptive loop depth** novel?
- **Objective.** Report a Pareto claim (accuracy × tokens × layer-tokens), not a token number. A token win bought with accuracy is a fail (project rule, `F3_DSL_SPEC_v1.md` §6).
- **Hard limits.** One 4B model; TACO-only SFT data; OOD gates HE+/MBPP+/custom; untied embeddings + `logit_scale`; no new pretraining.
- **Kill criteria.** Method needs a tokenizer retrain, needs >4B-token continued pretraining, or has no public accuracy measurement.

---

## 1. Decision (read first)

1. **Macro-tokens:** the **≥33% lossless** target is **not demonstrated** in the public record. The best verified *vocabulary-level* macro-token results are **8.1% mean trace shortening** (Shorthand for Thought, COLM 2026) and **14.7% mean / 27.1% max** (PUA-BPE, 2026-11-20), the latter at **−1.6 pp** mean accuracy. 33%+ appears only with lossy latents + adaptive fallback (30–36%, 1–2 pp), an external text compressor (73%, math-only, paper-reported), or an inference-only span-merge module (40% sequence length). **Decision: target 10–15% as the defensible lossless band; ≥33% requires an adaptive fallback and a pre-registered accuracy gate.**
2. **Warm start:** real and cheap, but the honest multiplier is **~6–7×**, not a blanket 5–10×: the strongest 2026 study reports **6× fewer CPT steps** to comparable loss and **7× fewer steps** to match the baseline's downstream score (one model, Hindi, Nemotron-3-Nano-30B-A3B). Zero-shot transfer is real only for tokenizer swap (ZeTT), not for reasoning macro-tokens. **Decision: asymmetric init (uniform subword mean for `embed_tokens`, char-length-weighted for `lm_head`) + input-side norm calibration; select by a 50-step probe, never by init loss.**
3. **Novelty:** per-token adaptive loop depth **already exists** (T-LoopFormer, 2026-09-14; Ouro exit gate, 2025; TaH/TaH2 deciders), and macro-token CoT compression **already exists** (above). Their **joint use keyed to token class** (macro vs ordinary) was **not found** in any paper, repo or abstract as of 2026-12-20. **Verdict: the combination is a genuine open gap, but it is "not found", not proven novel; the mechanism alone is not a contribution.**

---

## 2. Primer summary (vocabulary)

- **Macro-token / super-token:** one vocabulary id that stands for a recurring multi-token span. Two families: (a) **vocabulary macro-tokens** (new ids, need `embed_tokens` + `lm_head` rows), (b) **surrogate/merge modules** (no new ids, collapse hidden states on the fly).
- **CoT-BPE:** running BPE merges over a model's own reasoning traces (not over pretraining text) to derive reasoning-specific merges. Cross-word merges require a post-processing step over the base tokenizer.
- **Action chunking:** in robotics/VLA, predicting a chunk of actions per step; analogous here as "one token per reasoning move" rather than per subword.
- **Warm start:** initializing the new rows from existing parameters (mean of constituent subword embeddings, FVT/mean, Focus/sparsemax overlap, hypernetwork like ZeTT/HyperOfa, norm calibration, Procrustes alignment).
- **Looped transformer:** a shared block applied L times; **per-token adaptive depth** means each position chooses its own number of iterations (exit gate, token-choice router, halting head).
- **Failure modes/traps:** (i) token accounting ≠ information accounting — macro-tokens widen the alphabet and shift the bottleneck to vocabulary coverage/data; (ii) mean-init rows have smaller norm than trained rows; (iii) initialisation loss is a bad predictor of downstream convergence; (iv) LoRA can adopt new tokens without actually compressing; (v) paper-reported math-only numbers do not transfer to code.

---

## 3. Q1 — Dense CoT via macro-tokens / CoT-BPE / super-tokens / action chunking

### 3.1 What exists, with dates and measured numbers

| Work | ID / venue | Date | Mechanism | Measured compression vs accuracy | Label |
|---|---|---|---|---|---|
| **Shorthand for Thought** | arXiv:2604.26355; COLM 2026 | v3 2026-09-14; proceedings 2026-10-15 | SuperBPE cross-word merges on the model's own traces; K=250 new ids; mean-of-constituents init; SFT unfreezing embed + LM head + a few layers | **−8.1% mean** trace length (6–12% per model); TOST ±2 pp: 3/15 equivalent, 11/15 inconclusive, 1/15 fails (R1-Distill-Llama-70B, MATH-500 **−3.3 pp**). **LoRA adopted tokens but did not compress**; partial layer unfreezing did. | `[V]` |
| **Reasoning in Fewer Tokens (PUA-BPE)** | arXiv:2611.27326 | 2026-11-20 | BPE over reasoning corpus → PUA token ids; FVT mean init for input+output; 1:1 reversible; fine-tune only new rows | **−14.7%** average total generated tokens; trace length **up to −27.1%**; **−1.6 pp** average accuracy (Llama-3.1-8B, Qwen2.5-14B/32B, 4 benchmarks) | `[V]` |
| **MacroCoT** | TMLR Beyond; `azminewasi/MacroCoT` | 2026 | Order-k **macro transitions**: k machine transitions → 1 token; exact recognition proof | Trace **T → ⌈T/k⌉** exactly; vocab worst case O(\|Δ\|^k) but reachable ~linear (15 vs 1,554 at k=4, mod 3); **accuracy degrades** when compression is aggressive relative to counting range; data requirement rises with k | `[V]` |
| **Distilling Sequential Computation** | arXiv:2609.27233 | 2026-09-23 | Lightweight **merge module** collapses input spans into one surrogate embedding; rollback KV substitution | **Up to −40% effective sequence length** with minimal degradation on LM/QA/summary/commonsense/math; **inference-only, no retraining** | `[V]` |
| **SuperThoughts** | arXiv:2606.13862 | 2026-06-11 | Pair of CoT tokens → one latent; MTP decodes 2 tokens/step + confidence fallback | Uniform: **−47–54%** length but **−14.7–21.3 pp** (1.5B), **−5.6–12.1 pp** (7B). With fallback: **−20–36%** at **−1–2 pp** | `[V]` |
| **Extra-CoT** | arXiv:2602.08324; ICML 2026 | v1 2026-02-09; v5 2026-06-12 | Dedicated semantic CoT compressor + mixed-ratio SFT + CHRPO RL | **>73% token reduction, +0.6 pp** on MATH-500 (Qwen3-1.7B); math-only, paper-reported | `[V]` abstract, `[E]` transfer |
| **LightThinker** | arXiv:2502.15589 | 2025 | Compress thought steps to gist tokens, discard originals, attention masks | Peak memory and inference time reduced, "competitive accuracy"; no single lossless ratio | `[V]` abstract |
| **Heima** | arXiv:2501.19201 | 2025 | One thinking token per CoT stage, progressive distillation | Stage-level, not span-level; accuracy preserved or better zero-shot (MLLM) | `[V]` abstract |
| **CODI** | EMNLP 2025 | 2025 | Continuous self-distillation, align hidden state of a designated token | **3.1×** compression, matches explicit CoT on GSM8K at GPT-2 scale | `[V]` abstract |
| **MUX** | arXiv:2607.18264 | 2026-05-19 | Multiplexed continuous tokens via lossless linear superposition | Beats latent baselines across 32 settings; lossless-by-construction local targets | `[V]` abstract |
| **SPOT** | arXiv:2603.06222 | 2026-03-06 | Span-level pause tokens, Sinkhorn alignment, frozen-head decoding | **−37.5%** generated tokens and **+2.3 pp** accuracy (paper-reported) | `[V]` abstract |

### 3.2 Reading

1. **The verified lossless ceiling is ~8–15%**, not 33%. Both vocabulary-level papers that actually measure on real reasoning traces land there. The 33%+ results are either latent (SuperThoughts), externally rewritten text (Extra-CoT), or a hidden-state merge at inference (2609.27233). `[V]`
2. **The accuracy cliff is driven by content entropy, not by the tokenizer.** MacroCoT proves the machine-level compression is exact but still loses accuracy when the alphabet dominates the counting range. Shorthand's one failure is the model with the most alien tokenizer. `[V]`
3. **LoRA is not enough.** Shorthand reports that LoRA adopts the new tokens but does not yield compression; partial unfreezing does. This is directly relevant to a Dory LoRA plan. `[V]`
4. **Mean-of-constituents is the standard init**, and random init of macro-token rows "failed to train stably" in Shorthand's qualitative note. `[V]`
5. **Dory's 982 `<SPECIAL_n>` ids** are an affordance, not evidence: no paper found assigns reasoning macro-spans to pre-existing unassigned special ids; all use new merged ids or PUA ids. `[V]` (absence)

### 3.3 Verdict for Q1

**Conditional.** A 10–15% macro-token compression is supported with a real but small accuracy risk; **≥33% at equal accuracy is unsupported for pure vocabulary macro-tokens.** The only 2026 routes to 33%+ that keep accuracy are (a) latent pair superposition with a confidence fallback, or (b) an external compressor + RL, both lossy and both measured on math, not code.

---

## 4. Q2 — Geometric / Platonic warm-start initialization for new tokens

### 4.1 Evidence

| Method | ID / venue | Date | What it proves | Label |
|---|---|---|---|---|
| **Focus** | arXiv:2305.14481; EMNLP 2023 | 2023-11-06 | New tokens = sparsemax combination of overlapping source tokens in an auxiliary static embedding space; beats random and prior heuristics on XLM-R (LM + NLI/QA/NER) | `[V]` |
| **ZeTT** | arXiv:2405.07883; NeurIPS 2024 | HTML 2025-10-28 | Hypernetwork maps a tokenizer to embeddings; near-original performance zero-shot on XLM-R, Mistral-7B; gap closed by **<1B tokens** continued training; one hypernetwork transfers to fine-tuned variants | `[V]` |
| **HyperOfa** | arXiv:2504.21018 | 2025-07-11 | Hypernetwork from multilingual word-vector space; beats random, matches/exceeds Ofa on convergence and downstream | `[V]` |
| **Beyond Initialization Loss** | arXiv:2608.03494 | 2026-08-04 | **20+ strategies**, Nemotron-3-Nano-30B-A3B, Hindi extension: subword composition beats vocab averaging and Focus/top-k/residual-MLP; **asymmetric** input/output init wins; best pipeline = **6× fewer CPT steps** for comparable val loss and **7× fewer steps** to match baseline downstream (MILU-Hindi); **init loss / init BPB are unreliable selectors**, a 50-step probe is | `[V]` |
| **SambaLingo** | ACL 2024 | 2024 | After 10B tokens all init methods converge to similar loss; `avg_subwords` converges faster; final accuracy impact minimal | `[V]` |
| **Vocabulary expansion with 0.01 GB** | arXiv:2406.11477 | 2025-11-25 | Mean init helps mainly in high-resource continued-pretraining regimes (≥200M–2.5B tokens); hierarchical merge/align variants | `[V]` |

### 4.2 What is proven vs hype

- **Proven:** warm-start beats random init in convergence; subword-composition is the strongest simple family; input and output matrices want *different* initializers when untied; norm calibration on the input side matters because averaged vectors have low norm; a short probe predicts the winner better than init loss. The measured speedup is **6–7×**, in one model/language. `[V]`
- **Plausible but unproven for macro-tokens:** mean-pooled *hidden states* (as opposed to subword embeddings) as init. No paper found doing this for reasoning macro-tokens; it is an inference from the embedding-init literature. `[U]`
- **Unproven / no direct evidence:** spherical normalization of new rows as a warm start (nGPT normalizes embeddings, but no ablation shows it speeds adaptation); Procrustes alignment for new CoT tokens (Procrustes is standard in cross-lingual embedding alignment, not in vocabulary extension for reasoning); hypernetworks beating subword composition at this scale (HyperOfa only matches Ofa). `[U]`
- **Zero-shot:** only ZeTT-style tokenizer transfer is near-zero-shot, and even it needs <1B tokens to close the gap. There is no zero-shot evidence for reasoning macro-tokens. `[V]`

### 4.3 Verdict for Q2

**Partially proven.** The 5–10× band is **supported at its low end (6–7×)** by one 2026 systematic study, not established as a general law; zero-shot is not supported outside tokenizer transfer. The highest-value, lowest-risk recipe for Dory is asymmetric subword-mean init + input norm calibration + 50-step probe selection.

---

## 5. Q3 — Novelty check: macro-tokens × dynamic loop depth in looped transformers

### 5.1 What already exists

**Per-token adaptive depth in looped transformers (mechanism: exists).**
- **T-LoopFormer** (arXiv:2609.15160, 2026-09-14): explicit **token-choice router**; each token gets its own nested loop depth `m_τ` from its initial hidden state; recursion-wise KV cache; average depth **3.69**, most tokens ≤4 loops; 2.24× faster decode than LoopFormer. `[V]`
- **Ouro** (arXiv:2510.25741, 2025-10-29; v6 2026-10-11): per-step **exit gate** `λ_t = σ(Linear(h_t))`, entropy-regularized training + Q-exit; stage-II gate fine-tune. `[V]`
- **Think-at-Hard / TaH** (PMLR v306, 2026-09-29): trained neural decider skips iterations on **93%** of tokens; +3.8–4.4% over always-iterate. **TaH2** (arXiv:2609.35748, 2026-09-28): on-policy iteration decider; 53% better accuracy–compute slope. `[V]`
- **LoopFormer** (arXiv:2602.11451, 2026-04-20; ICLR 2026): **budget-conditioned** elastic depth via shortcut consistency (sequence-level budget, not per-token class). `[V]`
- **SwiftLoop** (arXiv:2611.31481, 2026-11-23): position-wise freezing policies; 1.80 loops per latent on average. `[V]`
- **CDB** (arXiv:2608.09444, 2026-08-10): continuous-depth batching for depth-adaptive looped LMs; up to 99% of estimated max speedup. `[V]`
- **Adaptive-depth diagnostics** (arXiv:2607.20519, 2026-11-01): learned halting gates entangle exit selection and trajectory supervision; post-hoc confidence readouts often match learned gates. `[V]`
- **Huginn** (Geiping et al., 2025): fixed-depth recurrent core with input injection; **no per-token gate**. `[V]` via secondary summary
- Dory's own evidence (`STATUS_2026-12-16`): both zero-shot depth probes refuted (`mean_cos_in_l1` 0.036–0.038; `lm_head(h_loop1)` top-1 agreement 0.0%). `[V]` local

**Macro-token / vocabulary CoT compression (mechanism: exists).** See §3 (Shorthand, PUA-BPE, MacroCoT, SuperThoughts, merge modules).

### 5.2 What was not found

No paper, repo or abstract found combines (a) compressed macro/dense CoT tokens with (b) per-token adaptive loop depth, let alone a routing rule that gives **more loops to dense/macro tokens and fewer to ordinary tokens**. Every search on the combination returned the two lines separately. `[V]` (absence, 2026-12-20)

### 5.3 Verdict for Q3

**Joint design: open gap, not proven novel.** Each ingredient is published; the *composition* and the *token-class-conditioned routing rule* are not. Because "not found" is an absence claim, the defensible paper claim is "we are first to our knowledge", backed by a documented search, not "no one has done this". The routing rule also needs a trained decider: Dory's zero-shot probes are refuted, and TaH/T-LoopFormer/Ouro all train their routers/gates.

---

## 6. Top 3 actionable recommendations for Dory

1. **F3 macro-token arm (lossless band, not 33%).** Mine spans with cross-word BPE over Dory's own 338 traces (Shorthand recipe), allocate them to the existing `<SPECIAL_n>` ids, initialize `embed_tokens` by uniform subword mean and `lm_head` by char-length-weighted subword mean, add input-side norm calibration, and **unfreeze embeddings + a small set of layers** (LoRA alone did not compress in the one paper that tested it). Pre-register the gate as: OOD HE+/MBPP+ within 1 pp, trace tokens −10% or better, empty-CoT not increased. Only then try an adaptive fallback for ≥33%.
2. **Warm-start selection by probe, not by init loss.** Run the 50-step probe (2608.03494 methodology) on Dory and compare mean-all vs composite vs composite+norm; expect ~6–7× fewer steps, not zero-shot. Do not spend a GPU session on hypernetworks or Procrustes before the simple recipe is measured.
3. **F2 routing with a token-type feature.** Reuse Move 37's phase policy and add "is this a macro token?" to the decider input (a T-LoopFormer-style router trained jointly). Report per-token depth distribution and layer-tokens; do not claim per-token adaptive depth as novel. The contribution is the *class-conditioned* policy, and it must be measured against fixed L1/L2 and against a depth-only baseline.

---

## 7. Unresolved / conflicting

- Exact compression trade-offs of Shorthand and PUA-BPE are on math benchmarks and 8–70B models; nothing measured on a 4B looped nGPT or on code. `[U]`
- Whether macro-token rows are better initialized from **hidden states** (mean-pooled at the span) than from subword embeddings is untested anywhere found. `[U]`
- SuperThoughts and SPOT report different signs for accuracy (SPOT +2.3 pp, SuperThoughts −1–2 pp) with different supervision; the conflict is unresolved. `[V]`
- Extra-CoT's +0.6 pp at >73% compression is paper-reported on MATH-500 only; no independent replication found. `[E]`
- T-LoopFormer's router is decided once from the initial hidden state, which its own limitations section flags as context-constrained. `[V]`
- Dory's `<SPECIAL_n>` ids: whether they are accepted as BOS/EOS-adjacent or are fully inert at generation is not settled in the local audit. `[U]`

---

## 8. Coverage receipt

1. **Primer:** ignorance triggers fired on macro-token terminology (macro/super/PUA/span-merge/action chunking), warm-start families (Focus, ZeTT, HyperOfa, FVT, norm calibration), and looped-LM routing (exit gate, token-choice, shortcut consistency). Sources: the local `F3_TOKENIZER_AUDIT`, `F5_VOCAB_AUDIT`, `FATHOM_DORY_RESEARCH` reports plus arXiv/venue listings. Attributes extracted: trace-token reduction, accuracy delta, steps-to-loss, loops per token, vocab growth, data requirement.
2. **Channels:** (a) authority/curated — arXiv listings, COLM/ICML/NeurIPS/TMLR proceedings; (b) practitioner/community — GitHub repos (`Writer/shorthand-for-thought`, `azminewasi/MacroCoT`, `thu-nics/TaH`, `YuMingQian1234/T-LoopFormer`); (c) property-first search over arXiv/web for "macro/super-token + CoT compression", "token embedding initialization + vocabulary extension", "per-token adaptive loop depth" (no offline index with attribute facets was available in this lane).
3. **Instruments found → used:** arXiv abstract/HTML as the primary artifact; proceedings pages (COLM, ICML, NeurIPS, TMLR Beyond) for venue/date; GitHub repo pages for artifact existence. Limits: search engine snippets were used only to nominate; every number in §3–§5 was read on an arXiv abstract, arXiv HTML or proceedings page. No HF model-card verification was needed.
4. **Enumerated property-first query:** web/arXiv search with filters `2025..2026`, terms `macro token | supertoken | CoT-BPE | span merge | action chunking` × `compression`; `vocabulary expansion` × `embedding initialization` × `warm start`; `looped transformer` × `per-token | token-choice | adaptive depth`. N = top 10 per query; named results are the tables in §3–§5. A dedicated index with attribute facets was not available; this is a search-based enumeration, not a registry query.
5. **Relation + brand/catalogue hops:** Shorthand → SuperBPE → PUA-BPE → MacroCoT → span-merge distillation; Focus → ZeTT → HyperOfa → Beyond-Initialization-Loss → SambaLingo; Ouro → T-LoopFormer → TaH/TaH2 → LoopFormer → SwiftLoop → CDB → adaptive-depth diagnostics. Promoted neighbours that rival the shortlist: PUA-BPE, T-LoopFormer, Beyond-Initialization-Loss.
6. **Excluded:** items requiring tokenizer retraining or >4B-token continued pretraining (kill criteria); unverified items are flagged in §7, not silently dropped. No candidate was cut for being merely unknown.
