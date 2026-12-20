# F4 Step 1 (0-CU) — Spherical Coconut over Dory 1.0 4B nGPT: Architecture & Feasibility

Status: **design-only, 0 CU authorized.** No training, no GPU run, no quality claim
in this step. Companion prototype: `scripts/f4_spherical_coconut_proto.py`
(`--analyze-compute` is pure Python; the torch hook is lazy-imported for a later smoke).
Aligned with `VISAO_GERAL.md` §4.1/§8/§10: F4 is conditional ("Coconut só entra se
F1–F3 saturarem"), gate = Pareto curve strictly left of F3 at equal accuracy.

## 1. What changes vs standard Coconut

Standard Coconut: last-layer hidden state → next `inputs_embeds`, no token sampled.
Dory is not a plain stack: `DoryModel.forward` ([lib/dory.py:788](../../lib/dory.py)) runs
**input(16) → recurrent(40)×L → output(16)** over 72 sublayers, and every sublayer is an
nGPT `slerp_alpha` update ending in `justnorm` ([lib/dory.py:109](../../lib/dory.py)):
hidden states live on the **unit sphere** `S^2559`. Embeddings are the exception — the
input embedding rows are *not* unit-norm and are fed raw. So a Dory latent state is
already "spherical": that removes Coconut's usual norm-blowup failure mode, but creates a
**feedback-point choice** that plain GPT does not have:

| feedback source | cost per latent step | geometry | evidence |
|---|---|---|---|
| `h_out` after output block (16) | `32+40L` sublayers | lm_head-aligned space; the state the code decoder actually reads | safe default arm |
| `h_rec` = last recurrent-loop state (`collect_loop_states`) | `16+40L` (−16: **L1 −22.2%**, **L2 −14.3%**) | pre-output space; loop reinjection `justnorm(state+input_h)` keeps it in a cone around the input-block state | **risk:** F2 zero-shot probe refuted — `lm_head(h_loop1)` top-1 concordance **0.0%**, `mean_cos_in_l1` 0.036–0.038 (near-orthogonal). `h_rec` is demonstrably *not* in lm_head/embedding-readable geometry without training. |

**Decision:** primary arm = `h_out` feedback. `h_rec` is a pre-registered ablation arm
only, trained with the same `W_lat` and accepted only if its own smoke diagnostics
(§6) pass. No hybrid interpolation in Stage 1–K (keeps the comparison attributable).

## 2. Cost equations (exact; calculator reproduces them)

Notation: `L` loops, `P` prompt positions, `K` latent positions, `T` final seq length.
Pair = one attn sublayer (28,835,840 params: q4096,kv1024×3,o4096 @ h2560) + one mlp
sublayer (55,050,240) = **83,886,080**; matmul FLOPs = 2×params touched (norms/gates/softmax excluded, calculator adds causal QK/AV separately).

```
sublayers/pos            S(L)      = 32 + 40L                 (L1=72, L2=112, L4=192)
matmul GFLOP/pos         M(L)      = 2·(16+20L)·83,886,080/1e9 (L1≈6.04, L2≈9.40, L4≈16.11)
vertical L2→L4           Δ         = +40 sublayers/pos, +6.71 GFLOP/pos, +0 new positions
Coconut episode (fixed K) cost     = (K+2)·S(L)   [bot + K latent + eot positions]
Coconut net vs keeping r visible think tokens at same L: Δ = (K+2−r)·S(L)  → break-even K+2=r
lm_head                  = 0.671 GFLOP per *visible generated* position only (335,544,320 params);
                           latent steps pay 0 unless eot-exit probing is enabled (default: off)
```

KV cache — the one place the naive claim ("loops don't grow KV") is **wrong under the
default**. Per attention slot per position: `2(K+V)·4·256·2B = 4096 B` (bf16). Slots:
input 6 sliding+2 full, recurrent 15 sliding+5 full **per loop**, output 6+2
(from the 8-sublayer pattern, [lib/dory.py:133](../../lib/dory.py)).

```
bytes(T,L) = 4096 · [ full_slots·T + sliding_slots·min(T,1024) ]
per_loop (default, lib/dory.py:182): recurrent slots ×L  → L4 physical KV > L2 physical KV
last_loop:                            recurrent slots ×1  → physical KV flat in L
```
For mixed-loop policies the calculator is segment-aware: recurrent loop-`j` slots store only
positions executed with loops `> j` (Move37 think-at-L1 has no loop-1 KV; Coconut-L1 prompt/latent likewise).
Logical `seen_tokens` never grows with `L` in either mode; physical bytes grow with `L`
only in `per_loop`. Coconut latent positions **always** grow logical length by `K`
(they are real positions with RoPE ids) in both modes. Consequence: any F4 run must
pin and report `kv_cache_mode`; switching `per_loop→last_loop` for Coconut is a
distribution change that needs its own equivalence smoke (§6), not a free optimisation.
Horizontal×vertical interaction: `per_loop` Coconut at L2 pays `20·2` recurrent slots
per latent+visible position; `last_loop` pays 20. Calculator prints both columns.

## 3. Vertical vs horizontal latent compute

- **Vertical (loops):** more compute *at the same position*. No new positions, no RoPE
  advance, no extra sequential step in the *sequence* axis — but in `per_loop` it does
  multiply physical recurrent KV slots (§2). Bounded expressivity: same-position depth
  cannot hold K sequential intermediate results the way K positions can (VISAO §4.1).
- **Horizontal (Coconut):** compute at *new positions*. Each latent step can attend to
  all previous latent states (they are in KV), i.e. a chain, not just depth. Costs
  `+K` positions of KV and `K` sequential steps of latency (cannot parallelise across K).
- Combined (Coconut at L2) multiplies both: `K·(32+40·2)`. The cheap corner is
  **Coconut L1** (`72·K` sublayers + `K` KV positions) vs **Vertical L4**
  (`+80` sublayers/pos over L2, 0 positions). Calculator break-even example (defaults):
  K=16 replacing r=240 think tokens at L1 nets hugely negative sublayers — but that is
  an accounting identity, **not** evidence those 240 tokens are functionally replaceable;
  that is exactly what stages 1..K measure, one replaced block at a time.

## 4. Spherical feedback: `W_lat`

Latent fed back as `inputs_embeds` next position:

```
z_{i+1} = scale · justnorm( W_lat · justnorm(z_i) ),   W_lat ∈ R^{2560×2560}, init I + 0.01·N(0,1)
```
Near-identity init ⇒ step-0 rollout ≈ identity feedback ≈ current model behaviour with
the think block removed (a measurable floor, not a random projection). `scale` two modes:
`unit` (1.0, on-sphere) or `embedding_median` (median `‖emb_row‖`, norm-matched to what
the input block normally sees — the first sublayer consumes raw `h`, only its *output*
is normalised, so magnitude mismatch is a real input-distribution shift). Default for
smoke: report both norms; default for training Stage 1: `embedding_median` unless the
smoke shows unit-scale inputs already match embedding statistics. `W_lat` (6.55M params)
is trained **with** LoRA (r=16, as F1b) on attention/mlp; backbone otherwise frozen in
Stage 1. Optional low-rank `W_lat = I + BA` is *not* in v1 — keep the map full-rank and
attributable; revisit only if `W_lat` overfits the tiny stage corpora.

`<bot>`/`<eot>`: two new embedding rows via `resize_token_embeddings` (existing support,
[lib/dory.py:922](../../lib/dory.py)), init = mean embedding row; untied `lm_head` rows
init likewise. Fixed-K schedule (model must emit latent segment; no learned early exit in
v1) — a learned `</think>`-style exit is precisely the F1c premature-`nothink` failure
(≈48% empty-CoT, 70.5–73.9% of OOD failures), so exit learning is out of scope until
fixed-K passes its gate.

## 5. Curriculum (anti-benchmaxxing by construction)

Teacher for every stage: **Stage 0 = F3-clean SFT** — structural telegraphic DSL
(`spec:`/`goal:`/`inv:`/`ALGO:`/`edge:`/`CASE:`/`chk:` blocks, −49.56% think tokens vs
F1a originals, answers bit-identical 338/338, no empty-CoT; `docs/f3/F3_DSL_SPEC_v1.md`).
Latent replacement is defined on **blocks**, parsed with `lib/f3_dsl.py`, never free text:

```
Stage s (s=1..K_max): replace the first s blocks of each F3-clean trace
  (order fixed: spec: → ALGO: → goal: → inv: → edge:/CASE: → chk:), each replaced
  block ↦ m latent positions (m fixed across stages, pre-registered; start m=4),
  wrapped <bot>…<eot>; all later blocks and the code stay visible.
Loss: visible tokens only (remaining DSL + code + eot). Latent positions: label −100,
no lm_head loss there (no vocab-bottleneck auxiliary in v1; offline probe later, VISAO §6).
Trainable: LoRA r16 + W_lat + bot/eot rows. Frozen: everything else (Stage 1..2).
```

Anti-benchmaxxing rules (violations void the stage, thresholds pre-registered):
1. **Accounting honesty:** report `latent_steps` as tokens-equivalent everywhere —
   visible tokens, latent positions, sublayer-evals, matmul GFLOP, wall tok/s, KV bytes.
   A "token saving" that hides K latent steps is a FAIL.
2. **Selection on dev, claims on OOD:** K/m/stage chosen on the censored dev gate only;
   promotion claims require the OOD gate (HE+/MBPP+, vLLM, cap 16k, `T=1.0/top_p=0.95/seed=42`)
   vs F3-clean at the same protocol. HE+/MBPP+/LCB tasks never enter any stage corpus.
3. **Gate bar (mirrors F1c-v2):** ≤1 pp of F3-clean pass@1 overall *and* per
   easy/medium/hard level (no level may hide a collapse), ≥30% fewer *total evaluated
   positions* (visible+latent), `empty_cot ≤20%`, truncation/extraction-failure ≤ F3 rates.
4. **Perturbation check** (MaxxBench-style, cf. F1c Δ0.0 n=12) on the promoted checkpoint;
   a perturb-collapse > dev-gate noise voids promotion.
5. **One variable per stage:** stages differ only in `s`. Changing `m`, `L`, feedback arm,
   `kv_cache_mode`, or `scale` mid-ladder restarts the affected comparison.
6. **Revert rule:** if a stage fails, F4 stops at the last passing stage; the failed
   stage's artifacts stay as the record (same discipline as F3 §6).

## 6. Feasibility gates before any training CU (all must pass)

1. **Calculator reproduced:** `--analyze-compute` runs on CPU with no torch installed
   (this step) and prints both KV modes + break-even lines.
2. **Zero-latent equivalence:** `K=0` rollout reproduces the base model's greedy output
   bit-exactly on a fixed smoke prompt set (proves the hook adds no drift).
3. **Geometry diagnostics:** per latent step report `‖h‖`, `cos(h_out,h_rec)`,
   `cos(z_i, emb-nearest-row)` distribution, and `W_lat` deviation from identity after
   smoke steps. Expect `h_rec` arm to look misaligned (F2 precedent) — that is a
   *finding*, not a blocker for the `h_out` arm.
4. **KV-mode smoke:** `per_loop` vs `last_loop` at L∈{1,2} over K=8 latent steps:
   logical lengths equal, physical bytes match §2 formulas, outputs compared and recorded
   (divergence is allowed but must be *known* before training pins a mode).
5. **Trainability probe (tiny, dev-only):** one Stage-1 batch, loss only on visible
   tokens, grads reach `W_lat` + LoRA and not the frozen backbone; peak memory recorded.
   Backprop multiplies `loops × K` sequential depth — gradient checkpointing is already
   wired per-layer in `DoryModel` ([lib/dory.py:837](../../lib/dory.py)); if OOM, cut `m`
   before touching anything else.

**Verdict:** feasible to *prototype* at 0 CU now; training is a **conditional GO** only
after (a) F3-clean exists as a trained checkpoint (Stage 0 teacher), (b) gates 2–5 pass,
and (c) VISAO's "F1–F3 saturate" condition is actually met. Until then F4 remains the
deferred bonus axis, and no number from `--analyze-compute` may be cited as a result —
it is accounting under stated workload assumptions, exactly like the F3 estimator.

## 7. Files / next step

- This spec: `docs/f4/F4_SPHERICAL_COCONUT_SPEC.md`
- Prototype: `scripts/f4_spherical_coconut_proto.py`
  (`--analyze-compute`, `--help`, `--smoke-model` GPU hook: prefix → `<bot>` →
  K × `justnorm(W_lat·h)` latent steps → logits; `forward_spherical_coconut`).
- Next (not authorized here): GPU smoke gates §6.2–6.4 on existing F1b/F3-clean
  checkpoint when a session exists; then human checkpoint before any Stage-1 training.
