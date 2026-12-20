2026-12-20 · Repository: `coder-comprimido` · Base model: NVIDIA Nemotron-Labs Dory 1.0 4B (nGPT, looped) · Status: **pre-registration / design spec, no training run authorized by this document**.

# Move 37: Spherical Hyper-Tokens + Dynamic Loop Depth (F3 × F2 v2 × nGPT)

Evidence labels follow the repo convention (`docs/f6_evolution/SPHERICAL_EVOLUTION_PLATONIC_SPEC.md`): `[V]` verified on a primary artifact (repo code/docs, paper full text), `[E]` estimate or derivation from stated assumptions, `[U]` unverified.

---

## 0. Acceptance card and verdict

**Question.** Can Dory 1.0 4B trade *horizontal* tokens for *vertical* loops at a single position — compressing a span of `m` ordinary tokens into one spherical macro-token drawn from the 982 unused `<SPECIAL_n>` slots, then buying back the lost information with `L ∈ {1,2,3,4}` recurrent loops — and does a trained depth router allocate that depth better than a fixed policy?

**Objective function.** A result counts only if it is (i) measured on the project's Pareto metric (accuracy × reasoning tokens × sublayer-evals), (ii) paired and OOD, and (iii) cheaper than the alternative use of the same compute. A compression that hides extra latent steps in its accounting is a FAIL (`docs/f4/F4_SPHERICAL_COCONUT_SPEC.md` §5.1).

**Hard limits.** L4 24 GB; BF16 weights only; no new benchmark downloads without approval; no background processes; every claim either `[V]` or explicitly `[E]`/`[U]`.

**Verdict now.** The architecture is *unusually* suited (unit-sphere states, a scalar loop knob, 982 free vocabulary rows, a sliding window that compression directly extends), but the central premise is **untested**: a spherical mean at the embedding/hidden boundary may not carry the span's predictive information. Section 4 is therefore a **zero-train falsification gate (~0.5 CU)** that must run and pass *before* any fine-tuning. Sections 5–6 are conditional on it.

**Kill criteria (decided in advance).**
- Gate (§4) fails → no training; the negative result is the deliverable.
- Curriculum (§5) fails its OOD gate at any stage → stop at the last passing stage, keep artifacts.
- Depth routing (§3 Stage B) does not beat the deterministic policy (§3 Stage A) at matched accuracy → keep Stage A, drop the head.
- Any stage that needs a threshold tuned after seeing the result is void.

---

## 1. Core thesis and why Dory is uniquely suited

### 1.1 The thesis

A single macro-token position can carry the *spherical mean* of a span, and Dory can spend extra recurrent loops **at that same position** to unpack it. Formally, for a span `x_{a..b}` of length `m = b−a+1`:

```
horizontal:  m ordinary positions  →  1 macro position μ        (ratio m, no new RoPE step count)
vertical:    L(μ) = L_macro ≥ L_base                              (same position, more loops)
net:         m · S(L_base)  vs  S(L_macro)     (S(L) = 32 + 40L)
```

The two axes are not additive conveniences; they interact. Compression *creates* a position whose job is summarization, which is exactly the kind of position where extra depth is worth paying for. Dory's own results bracket the depth term honestly: at equal tokens, `L=2` beats `L=1` (pass@1 0.9127 vs 0.8492, `custom_v3`, n=126, 81,920-token budget) while `L=4` adds nothing over `L=2` (0.9127 vs 0.9127); at equal *layer-tokens*, `L=1` dominates throughout the measurable range `[V]` (`docs/paper/DRAFT_DORY_COMPRESSION.md`, RQ1). So depth is not a free accuracy knob. The only defensible claim is narrower: **depth may be worth more at a compressed position than at an ordinary one**, and that is what Sections 3–6 test.

### 1.2 Why this model, specifically

1. **The state already lives on a sphere.** Every sublayer ends in `slerp_alpha` → `justnorm` (`lib/dory.py:116-130`, `:688`, `:698`), so hidden states are unit vectors on `S^2559` at every depth. A spherical mean is the architecture's native operation, not a bolt-on; there is no norm-blowup failure mode of the kind plain Coconut has. The one exception is the input embedding, which is fed **raw** (`lib/dory.py:803`; `docs/f4/...:15`) — a fact that shapes §2.3.
2. **Depth is one scalar, shared across 40 sublayers.** `DoryModel.forward` runs `input(16) → recurrent(40)×L → output(16)` and takes `n_loops` per call (`lib/dory.py:788-869`, `:833`). The recurrent block is weight-shared, so L is a knob on a single repeated function, not on 40 independent stacks. That makes "depth at this position" a low-dimensional control problem (exactly what an F2 v2 head can learn) and makes the FLOP accounting exact (§2.4).
3. **982 free vocabulary slots already exist.** The tokenizer's 1,000 added tokens (ids 0–999) include 982 `<SPECIAL_n>` placeholders `[V]` (`docs/status/F5_VOCAB_AUDIT_2026-12-16.md:17`). They already have rows in both `backbone.embeddings` and the **untied** `lm_head` (plus `lm_head.logit_scale`, `lib/dory.py:707-711`), so no tokenizer surgery and no `resize_token_embeddings` is required. Capacity is 982 macro symbols; this spec uses at most 512 (§5), leaving ≥470 spare.
4. **A 1,024-token sliding window on 42/56 attention slots at L=2.** Six sliding + two full attention slots in the input block, fifteen sliding + five full per loop, six + two in the output block (`lib/dory.py:133-150`; `docs/f4/...:46-48`). Compression multiplies the *effective* memory reach of that window: a window of `W` positions that are all macros at ratio `m` summarizes up to `W·m` source tokens. The multiplier is exactly `m` on an all-macro segment and between 1 and `m` otherwise; it is a bound on reach, **not** a claim that the mean preserves the content (that is §4's job).
5. **Both horizontal and vertical axes are already measured in this repo.** Horizontal: F3 DSL compression (−49.56% think tokens, answers bit-identical 338/338) `[V]`. Vertical: F2 v2 post-output decider (39/39 tests) and Move 37 phase routing (`L1`-think → `L2`-code: effective layers/token 116.94 → 81.64, −30.2%, decode 1.42×, but OOD pass@1 not demonstrated: 0/9 at a 2,048 cap) `[V]`. This spec is the first design that couples them at the same position.

### 1.3 What is *not* claimed

- Not that the Platonic Representation Hypothesis is confirmed. PRH is a kernel-convergence hypothesis; Procrustes is a stronger assumption than PRH, and CKA invariance does not identify an orthogonal map (`docs/f6_evolution/...:52-59`). The gate in §4 tests a narrow operational premise: *the spherical mean of a span is predictively sufficient for the next token in the space the output block and `lm_head` read.*
- Not that rotations of the residual stream are gauge. Dory's per-coordinate `α`, `s_qk`, `s_gate`, `s_uv`, `logit_scale` break the continuous symmetry (`docs/f6_evolution/...:90-121`). A spherical mean is therefore **not** invariant under an arbitrary rotation; no gauge argument is used anywhere below.
- Not that more loops are better. Section 3's Stage A uses `L_macro > L_base` only as a hypothesis with an exact cost, and Section 6 measures whether it pays.

---

## 2. Mathematical formulation (exact Dory nGPT geometry)

### 2.1 Notation and verified architecture constants

| Symbol | Value | Source |
|---|---|---|
| `V` | 131,072 | `lib/dory.py:160` |
| `d` | 2,560 (state on `S^2559`) | `lib/dory.py:161` |
| `H` | 16 heads, 4 KV heads, `head_dim` 256 | `lib/dory.py:164-166` |
| `I` | 7,168 (SwiGLU) | `lib/dory.py:163` |
| `n_in`, `n_rec`, `n_out` | 16, 40, 16 | `lib/dory.py:173-175` |
| `L_0` (default) | 2 | `lib/dory.py:176` |
| `W` (sliding window) | 1,024 | `lib/dory.py:179` |
| `tie_word_embeddings` | `False` | `lib/dory.py:168`, `:882` |
| `α_scale` | `0.05 / 0.0177 = 2.8249` | `lib/dory.py:169`, `:657` |
| KV mode default | `per_loop` | `lib/dory.py:182`, `:232-236` |

Sublayer pattern (8-repeat): `SA, MLP, SA, MLP, SA, MLP, FA, MLP` (`lib/dory.py:133-150`). Hence per block: input 8 attn (6 sliding, 2 full) + 8 MLP; recurrent 20 attn (15 sliding, 5 full) + 20 MLP **per loop**; output 8 + 8.

```
S(L) = n_in + L·n_rec + n_out = 32 + 40L          sublayers/position
A(L) = 8 + 20L                                    attention sublayers/position
S(1)=72   S(2)=112   S(3)=152   S(4)=192
```

At `L=2`: 56 attention slots, 42 of them sliding (the "42/56" of the brief); at L=1/3/4: 36/76/96 slots (27/57/72 sliding).

### 2.2 The spherical mean

Let `h_1..h_m ∈ S^{d−1}` be states at a chosen boundary (embedding output, input-block output, or output-block output), with weights `w_i ≥ 0`, `Σw_i = 1`.

**Chordal (extrinsic) mean** — primary, one shot, exactly what `justnorm` implements:

```
h̄ = justnorm( Σ_i w_i h_i ) = (Σ w_i h_i) / ‖Σ w_i h_i‖
```

**Karcher (intrinsic/Fréchet) mean** — ablation, minimizes `Σ w_i θ_i²`, `θ_i = arccos⟨h_i, x⟩`, by the fixed point

```
x_{t+1} = justnorm( Σ_i w_i (θ_i / sin θ_i) h_i ),   x_0 = h̄
```

with `θ_i → 0` handled by the limit `θ_i/sin θ_i → 1`. The two coincide to first order and differ by `O(θ³)`; reporting both is what tells us whether curvature matters.

Weights: `w_i = 1/m` (uniform) is the default; `w_i ∝ exp(⟨q, h_i⟩)` with `q` the suffix query is a pre-registered ablation, and "last token only" (`w_m = 1`) is the strong trivial baseline the mean must beat.

### 2.3 Spherical warm start of the `<SPECIAL_n>` rows

A macro row is **three** objects, not one: `E[μ] ∈ R^d` (`backbone.embeddings.weight`), `U[μ] ∈ R^d` (`lm_head.weight`), and `s_μ ∈ R` (`lm_head.logit_scale`). The effective logit for the macro at state `h` is

```
logit_μ(h) = ⟨h, U[μ]⟩ · s_μ / 0.0177            (lib/dory.py:721-724, fp32)
```

**Embedding row.** The input block sees the raw embedding (`lib/dory.py:803`), and only its *output* is normalized. So matching a unit hidden mean directly is a first-order choice, not an identity:

```
E[μ] = ρ · h̄_in ,       ρ = median_i ‖E[x_i]‖ over the span
```

with `h̄_in` the spherical mean of input-block-output states over the span. `ρ` preserves the magnitude statistics the first sublayer was trained on (a unit vector would be a distribution shift if `ρ ≠ 1`); always report `ρ` and the tokenizer's embedding-norm distribution. Optional Stage-0 refinement (cheap, CPU/GPU): solve `min_e ‖InBlock(e) − h̄_in‖²` over `e` initialized at `ρ·h̄_in` with 10–20 L-BFGS steps; accept only if it beats the closed form on held-out spans.

**`lm_head` row.** Because `tie_word_embeddings=False`, `E[μ]` says nothing about `U[μ]`; both must be set. Two constructions, blended:

1. *Ridge on span-start states* (primary). Collect `X ∈ R^{n×d}`, the post-output states `h_out(p)` at positions `p` immediately before a span, on the training split. With `n ≪ d`, use the dual form for the target `1_n`:
   ```
   U_ridge = Xᵀ (X Xᵀ + λ I_n)^{−1} 1_n ,    λ = 1e−2 · tr(X Xᵀ)/n
   ```
   This is the minimum-norm linear readout that scores span starts highly; it is "mean pre-logit projection" generalized from the mean to the covariance.
2. *Procrustes from the embedding space* (secondary). Estimate the orthogonal map between paired active rows `E_act` and `U_act` (same token ids):
   ```
   M = U_actᵀ E_act = U Σ Vᵀ  ⇒  Q = U Vᵀ,   alignment s = Σσ_i / √(tr(EᵀE) tr(UᵀU))
   U_proc = Q E[μ]
   ```
   If `s` is low (below the 95th percentile of a permutation null), set the blend weight `γ = 0`.
3. *Blend and calibrate:*
   ```
   U[μ] = justnorm( (1−γ) U_ridge + γ U_proc ),   γ ∈ {0, 0.5, 1} chosen on held-out span starts
   s_μ  = argmin_s  CE( softmax(⟨h, U[μ]⟩ s/0.0177),  target = span-start )
   ```
   Initialize `s_μ` at the median `s` over train-positive tokens, then do a 1-D grid search. Never leave it at the `initializer_range` default by accident: the per-row scale *is* the macro's temperature.

**Why not `resize_token_embeddings`.** All 982 rows already exist; calling it (`lib/dory.py:922-987`) would be a no-op at equal size but a mean-init trap at any other size. Do not call it.

**Slot hygiene before warm start.** These rows were never trained on text. Audit `E[μ]`, `U[μ]`, `s_μ` for NaN/Inf, norm distribution and scale outliers; record the audit JSON. A degenerate row is overwritten, not trusted.

### 2.4 Exact FLOPs, sublayers and KV-cache accounting

**Matmul MACs per sublayer** `[V]` (`docs/status/F5_VOCAB_AUDIT_2026-12-16.md:95`; same convention in `scripts/f2_spherical_move37_bench.py:93-106`):

```
attention:  h·q + 2·h·kv + h·q + q·h = 2,560·4,096 + 2·2,560·1,024 + 2·4,096·2,560
          = 36,700,160 MACs
MLP:        3·h·I = 3·2,560·7,168 = 55,050,240 MACs
pair:       91,750,400 MACs
```

Per position:

```
M(L) = 2·(8·attn + 8·mlp) + L·(20·attn + 20·mlp)
     = 1,468,006,400 + 1,835,008,000·L      MACs
```

| L | sublayers `S(L)` | attn slots | linear MACs | GFLOP (2/MAC) |
|---:|---:|---:|---:|---:|
| 1 | 72 | 36 | 3,303,014,400 | 6.606 |
| 2 | 112 | 56 | 5,138,022,400 | 10.276 |
| 3 | 152 | 76 | 6,973,030,400 | 13.946 |
| 4 | 192 | 96 | 8,808,038,400 | 17.616 |

`lm_head` = `131,072·2,560 = 335,544,320` MACs = **0.671 GFLOP per visible position** (not paid on latent positions). Attention-score/AV matmuls, norms, softmax and gates are excluded from the table, as in the F5 audit; at `T=1024` they add ≈120 G MAC total at L=2 versus 5,260 G MAC of linear work, and at `T=8192` ≈3.4 T versus 42 T `[E]` (computed from the causal QK shapes), so the loop multiplier hits the linear term, while long-context cost is dominated by KV traffic.

**KV cache.** Per attention slot per position: `2·4·256·2 B = 4,096 B` (K and V, 4 KV heads, `head_dim` 256, BF16). Slots (`per_loop`): full `4+5L`, sliding `12+15L`; (`last_loop`): full 9, sliding 27.

```
per_loop:   bytes(T,L) = 4,096 · [ (4+5L)·T + (12+15L)·min(T,1024) ]
last_loop:  bytes(T,L) = 4,096 · [    9·T   +    27·min(T,1024) ]
```

| T | mode | L=1 | L=2 | L=3 | L=4 |
|---:|---|---:|---:|---:|---:|
| 1,024 | per_loop | 144 MiB | 224 MiB | 304 MiB | 384 MiB |
| 1,024 | last_loop | 144 MiB | 144 MiB | 144 MiB | 144 MiB |
| 8,192 | per_loop | 396 MiB | 615.9 MiB | 836 MiB | 1,056 MiB |
| 8,192 | last_loop | 396 MiB | 396 MiB | 396 MiB | 396 MiB |

Logical `seen_tokens` never grows with L; only physical bytes do, and only in `per_loop` (`lib/dory.py:239-427`).

**Macro accounting (m ordinary tokens at `L_b` vs one macro at `L_m`).**

```
Δsublayers = m·S(L_b) − S(L_m)
ΔMACs      = m·M(L_b) − M(L_m)
ΔKV(T)     = m·[slots(L_b) per position] − [slots(L_m) per position]     (T ≤ W, per_loop)
```

| m | `L_b` | `L_m` | normal sublayers | macro sublayers | saving |
|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 2 | 448 | 112 | 75.0% |
| 4 | 2 | 3 | 448 | 152 | 66.1% |
| 4 | 2 | 4 | 448 | 192 | 57.1% |
| 8 | 2 | 2 | 896 | 112 | 87.5% |
| 8 | 2 | 3 | 896 | 152 | 83.0% |
| 8 | 2 | 4 | 896 | 192 | 78.6% |
| 16 | 2 | 4 | 1,792 | 192 | 89.3% |
| 2 | 2 | 4 | 224 | 192 | 14.3% |
| 1 | 2 | 4 | 112 | 192 | −71.4% |

Break-even span length `m*(L_b→L_m) = S(L_m)/S(L_b)`: `m*(2→3)=1.36`, `m*(2→4)=1.71`, `m*(1→4)=2.67`. Since `m` is an integer, **a macro at L=4 pays only for `m ≥ 2` when `L_b=2`, and `m ≥ 3` when `L_b=1`.** A macro is never worth it at `m=1`.

KV break-even at `T ≤ W`, `per_loop`: `m > slots(L_m)/slots(L_b)`, e.g. `2→4`: `96/56 = 1.71`; `last_loop`: ratio `1/m` always, so compression is a pure `m×` KV win in that mode.

### 2.5 RoPE and sliding-window bookkeeping

Replacing `m` positions with one shifts every suffix position by `m−1`. RoPE is applied per attention sublayer with absolute `position_ids` (`lib/dory.py:430-472`, `:813-829`; sliding θ=1e4, full θ=1e7). Two protocols, both reported:

- **Renumbered** (deployment-realistic): positions are contiguous, `pos' = pos − (m−1)` for the suffix. This is what generation actually does.
- **Preserved** (diagnostic): pass the original `position_ids` explicitly, isolating content effects from the RoPE shift.

Sliding-window membership also changes: with `T > W`, tokens that fell out of the 1,024 window may re-enter after compression. The §4 gate uses prefixes `≤ 1,024` so that every sliding slot sees the whole prefix and the effect is not confounded; the long-context protocol (§6) reports windowed effects separately.

---

## 3. Coupling with the dynamic loop depth head (F2 v2 × F3)

### 3.1 What "per-token depth" can and cannot mean in Dory

`n_loops` is a **scalar per forward call** (`lib/dory.py:833`): the recurrent block runs L times over the whole sequence. There is no per-position loop gate inside one forward. Therefore `L(t)` is implementable only as:

- **Decode-step routing (exact, and the existing Move 37 mechanism):** during generation `q_len = 1`, so each step is one token and `n_loops` can be chosen per step before the call. This is how `scripts/f2_spherical_move37_bench.py` and `scripts/eval_move37_ood_gate.py` already route phases.
- **Segment routing (prefill/context):** split the prefix at macro boundaries and run each segment with its own L, sharing one `DoryLoopCache`. This is exactly the "segment-aware" mixed-loop policy priced in `docs/f4/...:55-63`. It is correct only if `past_seen_tokens`/`seen_tokens` are advanced per segment (`lib/dory.py:812`, `:867`) and the KV mode is pinned.

Anything else (e.g. "run L=4 but only use the depth for macro positions") pays for the full sequence and is rejected by the accounting rules.

### 3.2 Stage A — deterministic baseline

```
L(t) = L_macro  if t is a macro position (or inside a macro-routed segment)
     = L_base   otherwise
L_base = 2 (the pretrained default) or 1 (the equal-compute reference)
L_macro = 3 or 4 (pre-registered per run; 4 is the maximum supported by the loop interface)
```

Cost for a sequence with a fraction `φ` of positions at `L_macro` and the rest at `L_base`, `loop_delta` accounting (the output block runs once at the end):

```
E[S] = S(L_base) + (L_macro − L_base)·40·φ
```

Example: `L_base=2`, `L_macro=4`, `φ=0.25` → `112 + 2·40·0.25 = 132` sublayers/token (vs 112), i.e. **+17.9% compute for 25% of positions at double depth**. Stage A is only interesting if `φ` is small (few macro positions) and those positions are where the reasoning actually is.

Stage A gate (dev, paired): pass@1 within 1 pp of fixed L=2 **and** sublayer-evals ≥ 15% lower at the same token budget, or the policy is dead.

### 3.3 Stage B — learned 4-class depth router

Extend `scripts/f2_train_post_output_decider.py` from binary exit (L1 vs L2) to a 4-class router over `L ∈ {1,2,3,4}`.

**Features.** Per position, concatenate:
- the state at the probe point: `h_out(L1)` (post output block, F2 v2's choice, `scripts/f2_train_post_output_decider.py:509-521`) for the F2-v2-compatible arm, or `h_rec(L1)` (pre-output, cheaper) for the compute-optimal arm;
- confidence features from `lm_head(probe)`: `top1_prob`, `top1−top2` margin, entropy (`:204-211`);
- context flags: `is_macro ∈ {0,1}`, phase (`think`/`code`, `</think>` detection as in the Move 37 bench), token index bucket, and the running mean log-prob of the last 16 tokens.

**Labels.** Teacher-forced runs at `L = 1..4` on the same prefix give `p_k = softmax(logits_k(pos))`. Define the *sufficient depth*

```
y(pos) = min{ k : KL(p_k ‖ p_4) ≤ τ_kl  and  argmax p_k = argmax p_4 },   τ_kl = 0.01 nats
```

and the *best-NLL depth* `k* = argmin_k NLL_k(true next token)`. If `NLL_4 > NLL_{k*} + 0.02`, mark the position `depth_unstable` and use `k*` as the label (the model must not be taught to pay for a loop that hurts). Macro positions get `y = L_macro` by construction (they are the treatment, not a prediction).

**Head and loss.** MLP `(2560+5) → 256 → 4` (GELU), `L2`-normalized input. Primary loss = cross-entropy with cost weights `c_k = (S(k) − S(k−1))/40 = {2.0, 1.0, 1.0, 1.0}` (first class includes the free input/output block, so weight it by `S(1)/40 = 1.8` relative to each extra loop), i.e. `Σ_k c_k p_k` inside CE via class weights. Secondary (pre-registered ablation) = cost-aware soft loss

```
L = Σ_k π_k · [ (S(k)−S(2))/40 + β · max(0, NLL_k − min_j NLL_j) ],   β = 0.5
```

which directly penalizes regret instead of a proxy label. Calibrate with temperature on the validation split; report per-class ECE.

**Cost model.** If the probe is `h_rec(L1)`, escalation costs only `40·(L−1)` extra sublayers:
`E[S] = 72 + 40·Σ_{k≥2} P(L ≥ k)`.
If the probe is `h_out(L1)` (F2 v2), the L1 output block is wasted on escalation:
`E[S] = 72 + Σ_{k≥2} P(L ≥ k)·(40 + 16)`.
Both formulas are exact extensions of `expected_effective_layers` (`scripts/f2_train_post_output_decider.py:87-108`, `cost_model ∈ {loop_delta, probe_wasted}`) and must be printed for the chosen threshold/policy.

**Stage B gate.** At matched pass@1 (≤ 1 pp drop on the paired dev set): ≥ 25% sublayer savings vs fixed L=2, and ≥ 5 pp more savings than Stage A at equal accuracy. Otherwise keep Stage A.

**Data discipline.** Router training uses only dev/train traces, never benchmark problems. Report AUROC for `y ≥ 2`, `y ≥ 3`, `y ≥ 4` separately; a router that only learns "macro → deep" is not a result (Stage A already does that) — report the macro-only uplift separately from the ordinary-token uplift.

---

## 4. Zero-train falsification gate (~0.5 CU): test the spherical hypothesis FIRST

### 4.1 Question and hypothesis

**H_sph:** for a span `x_{a..b}` in a real CoT prefix, the spherical mean state at a boundary is a sufficient stand-in for the span: the model's next-token distribution after the compressed prefix is close to the uncompressed one. **H_0:** any single vector loses the span's predictive information; the mean is no better than trivial baselines.

This tests *representational sufficiency*, not PRH. A positive result licenses §5; a negative result refutes the compression premise for this geometry and ends the branch.

### 4.2 Protocol

- **Prompts.** 64 prefixes of 256–1,024 tokens from held-out F3-clean DSL traces (`data/f3/f3_structural_noempty_260.jsonl`, split by problem) and F1a short CoT (`data/f1a/short_cot_sft_339.jsonl`), `n_loops=2`, `kv_cache_mode=per_loop` (the repo's official protocol mode; `last_loop` is a different function, see §7), greedy, BF16, `torch ≥ 2.5` pinned (GQA fast path, `lib/dory.py:59-85`).
- **Spans.** 5 per prompt at F3 block boundaries (`spec:`, `ALGO:`, `inv:`, `edge:`/`CASE:`, `chk:`; `docs/f3/F3_DSL_SPEC_v1.md` §2), `m ∈ {4, 8, 16}`, chosen so the span is a whole block and never crosses a code fence. Total 320 spans.
- **Injection.** For each span, rebuild the prefix as `[..., x_{a−1}, μ, x_{b+1}, ...]` and run it. `μ`'s embedding is set per condition; the suffix is kept, with positions renumbered (primary) or preserved (secondary, §2.5).
- **Reference.** Uncompressed prefix, same protocol; cache the reference distribution once per prompt position.

**Conditions** (7 per span, all norm-matched where applicable):

| id | condition | what it controls |
|---|---|---|
| C1 | last token only (span → `x_b`) | strongest trivial baseline |
| C2 | span deleted | information-loss floor |
| C3 | Euclidean mean, unnormalized | is normalization the win? |
| C4 | **spherical chordal mean**, hidden boundary (`h_in`) | **primary** |
| C5 | Karcher mean, hidden boundary | curvature ablation |
| C6 | shuffled-mean: mean of the same multiset in random order, renormalized | correspondence control |
| C7 | random unit vector, norm-matched, 5 draws | chance floor |

Plus two secondaries: C4 at `L_macro=4` (does depth help unpack?) and C4 at the embedding boundary (the actual warm-start object). All conditions use `L=2` except the stated `L_macro=4` arm.

### 4.3 Metrics and statistics

At the final prefix position (both sequences end on the same token, so no alignment problem):

```
KL( p_ref ‖ p_cond ),  top-1 agreement,  top-5 agreement
```

and over the next 32 teacher-forced continuation tokens:

```
ΔNLL(32) = mean_{t≤32} [ −log p_cond(y_t) ] − [ −log p_ref(y_t) ]
```

Aggregate per span, then bootstrap 10,000 resamples **clustered by prompt** (not by span) for 95% CIs; paired Wilcoxon signed-rank for C4 vs C1 and C4 vs C6. Report median and p95 of KL (the tail is what breaks reasoning), not only the mean.

### 4.4 GO / NO-GO (pre-registered)

**GO** only if all hold:
1. mean top-1 agreement ≥ **0.90** and top-5 ≥ **0.98**;
2. median KL ≤ **0.05 nats** and p95 KL ≤ **0.25**;
3. mean `ΔNLL(32) ≤ 0.05` nats;
4. C4 beats C1 (last token) on KL with the 95% CI of the paired difference excluding 0;
5. effect size: median `KL(C4) ≤ 0.5 × median KL(C6)`;
6. the win is not confined to one block type: at least 4 of the 5 block types have median KL ≤ 0.10.

**NO-GO** if any hold: mean top-1 < **0.80**, or median KL > **0.15**, or C4 is not better than C1.

**INCONCLUSIVE** otherwise (0.05 < median KL ≤ 0.15 or 0.80 ≤ top-1 < 0.90): no training; optionally repeat with more spans under the same 0.5 CU cap, with the thresholds unchanged.

Why these numbers: a 10% top-1 disagreement at a span boundary propagates through an autoregressive chain (survival `(1−p)^T`); 0.90 is already generous for a *prefix* substitution, and 0.80 is the point where the compressed prefix is no better than a strong truncation baseline and training would be fitting a broken representation.

### 4.5 Budget arithmetic (why ~0.5 CU)

Assumptions `[E]`: L4 24 GB, BF16, batch 1, prefix 1,024, `L=2` inference only. Effective throughput ~30 TFLOP/s (≈25% of a ~121 TFLOP/s BF16 peak). One 1,024-token pass = `1,024 · 2 · M(2) = 1,024 · 20.552 GFLOP = 21.0 TFLOP` → ≈0.70 s. Passes: 64 references + 64 prompts × 5 spans × 7 conditions = 2,304 → ≈1,613 s ≈ 27 min ≈ **0.45 CU** if 1 CU ≈ 1 L4 GPU-hour. Add model load, feature extraction and JSONL I/O → **~0.5 CU** envelope. The 1,024 cap is what makes it fit; at 2,048 the same grid is ~0.9 CU, so 2,048 is a secondary arm only if the primary is inconclusive. The CU↔wall-clock rate is platform-defined and must be logged from the session, not assumed.

### 4.6 Interpretation table

| outcome | meaning | next action |
|---|---|---|
| GO at hidden boundary | the mean carries span information in a readable space | §5 curriculum |
| GO only at embedding boundary | the input block can be trained to read the macro | §5 with the embedding-boundary warm start as primary |
| C4 ≈ C6 | any vector works → the "information" is positional, not content | stop; the hyper-token thesis is refuted |
| C4 ≈ C1 | last token is enough → no need for a mean | stop; use truncation-style compression instead |
| C7 ≈ C4 | chance → geometry claim false | stop |

---

## 5. Curriculum training plan (if the gate passes, ~2–4 CU)

### 5.1 Data and span construction

- Source: F3-clean DSL traces (`f3_structural_noempty_260.jsonl`, 260 problems) with F1a short CoT (`short_cot_sft_339.jsonl`) as a secondary pool; split by problem, 80/20.
- Spans: whole parsed blocks via `lib/f3_dsl.py` (never free text), length `m ~ log-uniform[4, 32]` (mean ≈ 12), capped at the block length. A span is eligible only if its block parses.
- Length bucket: the macro id encodes a bucket `b ∈ {short: 4–8, mid: 9–16, long: 17–32}` so the model can infer the compression ratio; bucket-free is a pre-registered ablation.

### 5.2 Stages

```
Stage 1: 32 active macro rows   (k-means, k=32, on unit-norm mean span states; buckets off or 32 total)
         1 epoch ≈ 500 traces · ~1k tokens, input-only (R1): macro in the prefix, loss on visible tokens after it
         trainable: LoRA r=16 (attn+mlp) + 32 embedding rows
Stage 2: 128 active rows (k=128) + lm_head rows, generation (R2): 50% of examples ask the model to emit the macro
         trainable: LoRA r=16 + 128 embedding rows + 128 lm_head rows + 128 logit_scale
Stage 3: 256–512 active rows (k=256/512 × buckets) + depth coupling: L_macro ∈ {3,4} on macro positions
         trainable: same set, ≤ 512 rows per matrix
```

Two arms at every stage, **paired by seed**: `init=random` (`N(0, 0.0177)` as the checkpoint's own initializer) vs `init=spherical` (§2.3). Everything else identical.

**Loss.** Standard causal LM on visible tokens; macro positions are `−100` in R1 (they are inputs). In R2 the macro emission is a normal token target (the macro id) and its following positions are scored normally. `lib/dory.py:1060-1074` already implements the masked loss; no code change to the loss is needed.

**LoRA.** `r=16`, `α=32`, on `q/k/v/g/o` and MLP `gate/up/down`, as F1b. Macro rows are trained as plain parameters (not LoRA) with their own LR (recommended 10× lower than the LoRA LR to avoid destroying the warm start in the first 100 steps; log the row drift `1−cos(E_0, E_t)`).

### 5.3 The convergence hypothesis (spherical warm start ⇒ 5–10× faster)

Pre-register the measurement: tokens-to-target, where target = the random-init arm's final smoothed train loss + 0.02, interpolated from a 3-seed average curve. Report the ratio `R = tokens_random / tokens_spherical` with a bootstrap CI over seeds.

- **Supported in direction:** point estimate `R ≥ 2`.
- **5–10× claimed:** `R ≥ 5` **and** the CI lower bound `≥ 2` (a point estimate alone never licenses "5–10×").
- **Refuted:** CI includes 1.
This is Arthur's hypothesis, tested, not assumed; a null is a legitimate result.

### 5.4 Gates and anti-benchmaxxing

Same discipline as F3/F4: selection on the censored dev gate, claims only on OOD (`custom_quick` fast gate, then HE+/MBPP+ at 16k, vLLM, `T=1.0/top_p=0.95/seed=42`). Stage promotion requires ≤1 pp pass@1 drop overall **and per tier**, with either ≥30% fewer evaluated positions or a strictly-left Pareto point. Report empty-CoT and truncation rates; no benchmark problem enters any stage corpus; one variable per stage; revert rule on failure.

### 5.5 Budget envelope

Training FLOPs/token ≈ `3 × forward = 6·M(L̄)` (standard fwd+bwd ≈ 3× fwd). At `L̄ ≈ 2`, `61.7 GFLOP/token`. With the same `[E]` 30 TFLOP/s effective:

| CU | GPU-hours | ≈ token-passes at L2 | what it buys |
|---:|---:|---:|---|
| 0.5 | 0.5 | 3.5 M fwd-only (gate) / 1.75 M train | §4 gate |
| 2 | 2 | 3.5 M train | Stage 1 (2 arms) + part of Stage 2 |
| 4 | 4 | 7.0 M train | Stages 1–2 (2 arms), Stage 3 only if 2-arm budget shrinks |

These are envelopes, not promises; the first session must log measured step time and recompute before allocating the rest.

---

## 6. Budget-matched deep reasoning frontier protocol

### 6.1 Conditions

Fixed **generated-token budgets** `B ∈ {2K, 4K, 8K}`, identical decoding, paired per problem:

| id | policy | purpose |
|---|---|---|
| P0 | Base, fixed L=2 | reference |
| P1 | fixed L=1 | compute floor |
| P2 | fixed L=4 | depth ceiling at equal tokens |
| P3 | Stage A: macro at `L_macro`, rest `L_base` | deterministic coupling |
| P4 | Stage B: learned 4-class router | adaptive coupling |
| P5 | Move 37 prior (`L1`-think → `L2`-code) | existing best routing baseline |

Two compression regimes are reported separately and never pooled:
- **R1 (context compression):** macro spans in the prompt/prefix only.
- **R2 (CoT compression):** model generates macros in the CoT (requires Stage 2+).

### 6.2 Benchmarks

- `custom_quick` (126-problem suite, sandboxed, in-repo) — dev/selection, hard tier for the frontier.
- LiveCodeBench v6, Hard subset (`VISAO_GERAL.md:110-111`) — main coding metric, OOD.
- SciCode (in repo) — secondary.
- AIME / GPQA-math (diamond, math subset) — **proposed external math suites**, not in the repo: they need approval, a contamination audit, and exact-match parsing before use. `[U]` until then.
- HLE — **secondary only, with the caveat**: HLE mixes knowledge with reasoning, and a 4B model's score is dominated by knowledge gaps, so a depth-routing gain cannot be attributed to reasoning on HLE. Report it, never use it as the primary claim.

### 6.3 Metrics and matched-compute analysis

Per condition and budget: pass@1, solved × tokens, **sublayer-evals**, wall time, peak KV bytes, truncation rate, empty-CoT rate, and per-tier breakdown. The frontier is `pass@1` vs sublayer-evals, not vs tokens.

Equal-compute exchange rate (exact): one macro at `L_m` costs `S(L_m)`; one ordinary position at `L_b` costs `S(L_b)`. So at equal sublayers the macro policy can afford

```
N_macro = N_base · S(L_b) / S(L_m)      extra macro positions (or deeper ones)
```

e.g. `L_b=2, L_m=4`: each macro at L4 costs 1.714 ordinary L2 positions; at `m=8` it replaces 8, a net 4.67× compute reduction for that span. A frontier claim requires a point strictly left of P0's frontier with non-overlapping paired CIs.

### 6.4 The truncation question (the actual hypothesis)

Let `T_B` = problems truncated by Base L2 at budget `B`. Report solve rate on `T_B` for every condition (paired McNemar), plus the full set. Pre-register: a gain confined to `T_B` is consistent with "compression buys reasoning room", but only counts if it also does not lose on the non-truncated set. A gain on `T_B` driven by shorter *answers* (not shorter CoT) is not a reasoning gain and must be reported as such.

### 6.5 Anti-benchmaxxing

OOD only; no benchmark tasks in training; truncation and empty-CoT are failures, never neutral; report mean/median/p95 tokens per solved and per unsolved problem; one protocol per comparison (no mixing caps or loop counts across levels); every threshold fixed before the run.

---

## 7. Subtle architectural gotchas found in `lib/dory.py`

1. **Embeddings are raw; everything after the first sublayer is normalized.** `h = self.embeddings(input_ids)` (`:803`) feeds the first (sliding) attention with an unnormalized `v` and residual. Warm-start magnitude `ρ` matters for exactly that first sublayer; using a unit vector when the embedding-norm distribution is far from 1 is a real input-distribution shift.
2. **Per-token loops do not exist inside one forward.** `active_loops` is a scalar for the call (`:833`). Per-token depth = decode-step routing (`q_len=1`) or segment forwards sharing a cache. Any "L(t)" figure must state which mechanism it means.
3. **The loop is an anchored iteration, not a stack.** Each loop starts with `h = justnorm(state + input_h)` (`:854`) and ends with `state = justnorm(h)` (`:857`). At `L=1` this still performs one reinjection (`justnorm(2·input_h) = justnorm(input_h)`); at `L≥2` the input anchor is re-added every loop. Extra loops are not "more layers of the same function", which is why L=4 can equal L=2 (RQ1) and why depth must be measured, not assumed.
4. **`is_last_loop` is passed to the cache but unused; `kv_cache_mode` is what changes semantics.** In `per_loop` each `(layer, loop)` keeps its own history and physical KV grows with L; in `last_loop` all loops share slot 0 and the current chunk is overwritten loop by loop (`:330-427`, `:348`). `last_loop` is *not* numerically equivalent to `per_loop` even at fixed L; pin the mode and run the F4 §6.4 equivalence smoke before comparing anything.
5. **`past_seen_tokens` is captured once per forward and passed to every layer and loop** (`:812`, `:838`), and `seen_tokens` is advanced once at the end (`:867`). Segment routing must manage this manually; a segment that forgets to advance it corrupts both the cache slot bookkeeping and the RoPE positions.
6. **The `lm_head` row is not the embedding row, and has its own temperature.** `tie_word_embeddings=False` (`:168`), `logit_scale` per token (`:708-709`), logits computed in fp32 (`:722`). A macro needs all three objects set (§2.3); copying only the embedding silently leaves the macro's output logit at a random temperature.
7. **`resize_token_embeddings` is a trap here.** All 982 rows already exist (`docs/status/F5_VOCAB_AUDIT_2026-12-16.md:17`); the resize path mean-initializes new rows in *both* matrices and `logit_scale` (`:922-987`). Do not call it for macro creation.
8. **Training skips logits when labels are given.** `logits = None if (labels is not None and self.training)` (`:1057`); the loss projects only kept positions (`:1060-1074`). Macro rows trained through an auxiliary logit loss need `logits_to_keep`/no labels or a separate head call, or their gradient silently never flows.
9. **Sliding window changes what compression means.** 42/56 slots are windowed at L=2 (`:133-150`). A compressed prefix keeps more content inside a 1,024 window, but the cache truncates stored K/V to the suffix (`:330-427`). Keep the §4 gate at `T ≤ 1,024`; for longer contexts report windowed and unwindowed numbers separately.
10. **Shared, cached causal masks.** `_causal_mask` is `lru_cache`d and returns a tensor shared across layers (`:475-488`); never modify it in place (the docstring says so; a bug here would be silent).
11. **GQA numerics depend on the torch version.** `enable_gqa` is introspected (`:59-85`); pin the environment for the gate, or the same seed can give different attention numerics across sessions.
12. **The 982 special rows are untrained placeholders.** They have weights and `logit_scale` values but no text semantics; audit for degenerate values before warm start (§2.3).
13. **Per-coordinate scales break rotation gauge.** `α`, `s_qk`, `s_gate`, `s_uv`, `logit_scale` (`:522`, `:525-531`, `:631-632`, `:657-667`, `:708-709`) mean a spherical mean is not rotation-invariant; never justify a result with a gauge argument (`docs/f6_evolution/...:90-121`).

---

## 8. Evidence table

| Claim | Grade | Source |
|---|---|---|
| Dory = 72 sublayers (16/40/16), 2 loops default, 2560 hidden, 131072 vocab, untied | `[V]` | `lib/dory.py:153-236` |
| `S(L) = 32 + 40L`; 56 attention slots at L=2, 42 sliding | `[V]` | `lib/dory.py:133-150`, `:831-864` |
| Attention 36,700,160 / MLP 55,050,240 MACs; 5,138,022,400 MACs/token at L2; lm_head 0.671 GFLOP/position | `[V]` | `docs/status/F5_VOCAB_AUDIT_2026-12-16.md:95`; `lib/dory.py:491-639` |
| KV 4,096 B/slot/position; `per_loop` multiplies recurrent slots by L, `last_loop` does not | `[V]` | `lib/dory.py:239-427`; `docs/f4/F4_SPHERICAL_COCONUT_SPEC.md:45-63` |
| 982 `<SPECIAL_n>` placeholders inside ids 0–999 | `[V]` | `docs/status/F5_VOCAB_AUDIT_2026-12-16.md:17` |
| Embeddings raw; hidden states unit-norm after every sublayer | `[V]` | `lib/dory.py:109-130`, `:803` |
| RQ1: L2 > L1 at equal tokens (0.9127 vs 0.8492); L4 = L2 (0.9127); L1 dominates at equal layer-tokens | `[V]` | `docs/paper/DRAFT_DORY_COMPRESSION.md`, RQ1 |
| Move 37 phase routing: −30.2% layers, 1.42× decode, OOD pass@1 not demonstrated | `[V]` | `RESULTADOS_F1.md:118`; `docs/status/STATUS_2026-12-16.md:74` |
| F2 v2 decider trains on post-output `h_out(L1)`; cost models `loop_delta`/`probe_wasted` | `[V]` | `scripts/f2_train_post_output_decider.py:1-24`, `:81-117` |
| Per-coordinate scales break the continuous residual gauge | `[V]` | `docs/f6_evolution/SPHERICAL_EVOLUTION_PLATONIC_SPEC.md:90-121` |
| Spherical mean preserves span information | `[U]` | this spec §4 (the gate) |
| 0.5 CU gate fits 2,304 passes at 1,024 tokens | `[E]` | §4.5 arithmetic, 30 TFLOP/s assumption |
| 2–4 CU curriculum envelope | `[E]` | §5.5 arithmetic |
| AIME/GPQA/HLE runnable here | `[U]` | not in repo; approval + contamination audit required |

## 9. References

- nGPT: Loshchilov, Hsieh, Sun, Ginsburg. *nGPT: Normalized Transformer with Representation Learning on the Hypersphere.* arXiv:2410.01131 (2024-10-01).
- PRH: Huh, Cheung, Wang, Isola. *The Platonic Representation Hypothesis.* arXiv:2405.07987 (ICML 2024).
- Coconut: Hao et al. *Training Language Models to Reason in a Continuous Latent Space.* arXiv:2412.06769.
- Repo anchors: `lib/dory.py`, `scripts/f2_train_post_output_decider.py`, `scripts/f2_spherical_move37_bench.py`, `scripts/eval_move37_ood_gate.py`, `lib/f3_dsl.py`, `docs/f3/F3_DSL_SPEC_v1.md`, `docs/f4/F4_SPHERICAL_COCONUT_SPEC.md`, `docs/f5/F5_VOCAB_PRUNING_SPEC.md`, `docs/f6_evolution/SPHERICAL_EVOLUTION_PLATONIC_SPEC.md`, `docs/status/F5_VOCAB_AUDIT_2026-12-16.md`, `docs/paper/DRAFT_DORY_COMPRESSION.md`.
