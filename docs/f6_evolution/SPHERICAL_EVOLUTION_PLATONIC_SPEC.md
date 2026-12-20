# F6-A/B — Spherical Evolution × Platonic Transfer: Feasibility Spec

Date anchor: **2026-12-20** · Repository: `coder-comprimido` · Base model: NVIDIA Nemotron-Labs Dory 1.0 4B (nGPT, looped) · Status: **pre-registration / feasibility study, no training run authorized**.

Evidence labels: `[V]` verified on a primary artifact (repo code, paper full text, official page), `[E]` estimate or self-reported, `[U]` unverified.

---

## 0. Constraint / acceptance card and verdict

**Question.** Can (A) high-variance random-weight evolution of a 4B nGPT, guided by an LLM judge plus a deterministic code verifier, and (B) the Platonic Representation Hypothesis (PRH) plus hyperspherical `SO(d)` rotations, be turned into a research program that produces a defensible, measured result inside a Colab L4 (24 GB) / lab RTX 2060S (8 GB) budget?

**Objective function.** A result is useful only if it is (i) a measured improvement or a clean refutation on the project's own Pareto metric (accuracy × reasoning tokens), (ii) reproducible with a fixed protocol and logged seeds, and (iii) cheap enough that a failed branch does not consume the remaining Colab balance (161.65 CU on 2026-12-16 `[V]`, `VISAO_GERAL.md`).

**Hard limits.** L4 24 GB; 2060S 8 GB; BF16 gates only (project rule `[V]`); Dory 4B with LoRA-sized adapters must fit; judge access only to already-approved models; no paid HTTP API; no new benchmark downloads without approval.

**Kill criteria (decided in advance).** A branch is cut if: the model cannot fit with the planned adapter on the target GPU; the canary set has no rank correlation with the full eval; the judge fails calibration against unit tests; a mutation kernel produces < 5% viable children with no outlier; or the alignment score is indistinguishable from the permutation null.

**Verdict A (evolution): FEASIBLE ONLY AS STRUCTURED, LOW-DIMENSIONAL ES.** Full-weight isotropic high-σ Gaussian ES on a 4B model is not a credible method on one L4, for mathematical and compute reasons (§2). The defensible version is rank-`r` / LoRA-space / Dory-native scalar ES with a σ ladder, canary racing, and a hybrid verifier+judge fitness (§3–§5).

**Verdict B (Platonic + rotation): MATHEMATICALLY SOUND AS A DIAGNOSTIC; TRANSFER AND ROTATION-ES ARE UNPROVEN.** The gauge-versus-functional distinction is exact and cheap to audit (§2.3). PRH motivates orthogonal alignment but does **not** imply it (§2.1). Whether rotations are a better ES kernel is an open empirical question with a clean falsification test (§2.4, §4).

**Key mathematical insight.** In nGPT every vector is unit-norm, so an orthogonal `Q` is the only mutation that respects the architecture's defining constraint without a retraction. But **norm preservation is not functional neutrality**. A rotation is *gauge* only when it is applied consistently to a whole symmetry orbit **and** commutes with every per-coordinate scaling vector (`α`, `s_qk`, `s_gate`, `s_uv`) and every elementwise nonlinearity. In Dory as implemented those vectors break the continuous gauge, so almost every random rotation is a *functional* mutation. The right program is to **measure the gauge fraction**, then use deliberately functional, norm-preserving rotations (low-rank Cayley), instead of assuming rotations are free.

---

## 1. The object: Dory 1.0 4B in this repository

All facts in the table are `[V]` from `lib/dory.py` (line references) unless noted.

| Property | Value | Source |
|---|---|---|
| Layers | 72 = 16 input + 40 recurrent + 16 output | `lib/dory.py:173-175` |
| Loops | 2 default, adjustable at inference (1/2/4) | `lib/dory.py:176`, `VISAO_GERAL.md` |
| Hidden size `d` | 2560 | `lib/dory.py:160` |
| Attention | 16 heads, 4 KV heads, `head_dim` 256, GQA | `lib/dory.py:164-166` |
| MLP | SwiGLU, intermediate 7168 | `lib/dory.py:163`, `:623-639` |
| Vocab | 131,072, untied embeddings | `lib/dory.py:159,167` |
| Residual | `h ← Norm(h + α ⊙ (f(h) − h))`, α per coordinate | `lib/dory.py:116-130, :688, :698` |
| Normalization | `justnorm` on `h`, attention output, MLP hidden; Q/K normalized | `lib/dory.py:109-113, :552-553, :620, :639` |
| Loop reinjection | `h ← justnorm(state + input_h)` every loop | `lib/dory.py:854` |
| Per-coordinate scales | `α_A`, `α_M`, `s_qk`, `s_gate`, `s_uv_gate`, `s_uv_up`, `lm_head.logit_scale` | `lib/dory.py:522,525,631-632,660-667,708-709` |

Two consequences matter throughout:

1. **The state is on the sphere, the weights are not renormalized at forward time in this HF implementation.** `justnorm` is applied to activations and to the MLP hidden state, not to every linear weight row. So a rotation is exactly norm-preserving for weights (it preserves each row norm), while a Gaussian perturbation is not; and radial weight changes are only partially absorbed downstream.
2. **The recurrent block is weight-shared across loops.** A mutation in the 40 recurrent layers is applied 2–4 times consistently, so its effect compounds with loop count. This is an argument for block-selective ES, not for full-weight ES.

---

## 2. Part A / B shared mathematics

### 2.1 What PRH actually says (and does not say)

PRH defines a representation `f: X → R^n` and its kernel `K(x,x') = ⟨f(x), f(x')⟩`. Alignment is a similarity between kernels (CKA, SVCCA, mutual k-NN). The hypothesis is that as models become more competent, their kernels converge to a shared limit `K*` `[V]` (Huh et al., arXiv:2405.07987, 2024-05-13; ICML 2024).

It does **not** say that hidden coordinates coincide, nor that the map between two models is orthogonal. If `f = g A` with `A` invertible, then `K_f = Aᵀ K_g A`; kernel equality forces `Aᵀ K_g A = K_g`, which gives an orthogonal `A` only when `K_g` is isotropic (whitened). Model stitching itself uses a learned **affine** layer, not an orthogonal one `[V]` (same paper, §2.1). CKA is invariant to orthogonal transforms and isotropic scaling `[V]` (Kornblith et al., 2019), so a high CKA score is *consistent with* an orthogonal map but does not identify one.

The honest statement is therefore: **Procrustes is a stronger hypothesis than PRH**, and it must be tested against (a) a permutation null, (b) a random Haar rotation, and (c) CCA, which allows two different linear maps and will beat Procrustes whenever the relation is anisotropic.

### 2.2 Orthogonal Procrustes, principal angles, and the geodesic

Given centered paired activations `X ∈ R^{n×d1}` (donor) and `Y ∈ R^{n×d2}` (target), the orthogonal Procrustes problem is

```
min_Q || X Q − Y ||_F²   s.t.  Qᵀ Q = I.
```

Expanding, `||XQ−Y||² = ||X||² + ||Y||² − 2 tr(Qᵀ XᵀY)`. With `XᵀY = U Σ Vᵀ`, the maximizer is

```
Q* = U Vᵀ        (rectangular Q* ∈ R^{d1×d2} if d1 ≠ d2),
Q* = U diag(1,…,1,det(UVᵀ)) Vᵀ   for the SO(d) version.
```

The alignment score `s = Σ σ_i / sqrt(tr(XᵀX) tr(YᵀY))` is a cosine-like quantity; the residual `1 − s²` is the fraction of energy not explained by the rotation.

The **principal angles** are the invariant object behind this: take orthonormal bases `U_X`, `U_Y` of the column spaces and compute the SVD `U_Xᵀ U_Y = Ũ C Ṽᵀ`; `cos θ_i = C_ii`. They are invariant to rotations inside either subspace and are the correct diagnostic when `d` is large relative to `n`. Procrustes is one particular rotation derived from the same SVD.

**Overfitting is the main trap.** With `n` samples and `d = 2560`, a full `Q` has `d(d−1)/2` parameters and can fit sample-specific noise. Mandatory protocol: split prompts 70/30, fit on train, evaluate on held-out, and compare against (i) shuffled pairs (same marginals, correspondence destroyed) and (ii) a random Haar `Q`. Report the percentile. Also report reduced-rank Procrustes `Q_k = U_k V_kᵀ` for `k = 8, 32, 128, 512`: if the alignment lives in a few directions, `k` small will match the full fit and prove it.

**Geodesic interpolation on SO(d).** `so(d)` is the Lie algebra of skew-symmetric matrices. For `Q0, Q1 ∈ SO(d)`:

```
A = log(Q0ᵀ Q1) ∈ so(d),      Q(t) = Q0 exp(t A),  t ∈ [0,1].
```

For vectors, SLERP is `sin((1−t)θ)/sin θ · a + sin(tθ)/sin θ · b`. For subspaces, interpolate along the Grassmann geodesic using the principal angles. The matrix exponential at `d = 2560` costs `O(d³)` (seconds on CPU); the Cayley alternative below is cheaper and is the one recommended for ES.

### 2.3 Gauge symmetries in Dory: exact, broken, approximate

This is the central section. It corrects the naive claim "rotating `W_in` and `W_out` by the same `Q` leaves the function identical".

**Local linear gauge (exact).** For a single linear map `y = W x`, rotating the input space `x → Qx` and the weight `W → W Qᵀ` leaves `y` identical. This is trivial and useless for exploration: it changes nothing observable.

**Residual-stream gauge (exact only under a centralizer condition).** Let `h' = Q h`. To keep every reader unchanged, set `W_read → W_read Qᵀ`; to keep every writer's output rotated, set `W_write → Q W_write`; embeddings `E → Q E`; `lm_head → lm_head Qᵀ`. Because `Norm(Qx) = Q Norm(x)` and Dory's residual is `Norm(h + α ⊙ (f(h) − h))`, the whole network commutes with `Q` only if

```
Q diag(α_l) = diag(α_l) Q   for every sublayer l.
```

With per-coordinate `α_l` (Dory has `α_A` and `α_M` per sublayer, `lib/dory.py:660-667`) and distinct entries, the exact centralizer is only signed permutations. If `α` were a scalar, the full `SO(d)` would be an exact gauge. This is a decisive Dory-specific point: the eigenlearning rates, not the normalization, are what break the continuous residual symmetry.

**Attention Q/K gauge (broken by `s_qk`).** Rotate `q_raw` and `k_raw` by `R ∈ O(head_dim)`. Then `q = s_qk² ⊙ Norm(q_raw)` becomes `s_qk² ⊙ R Norm(q_raw)`, and `q·k` is invariant only if `R` commutes with `diag(s_qk²)`. If `s_qk` were constant on a head, `O(head_dim)` would be an exact gauge.

**Attention V/O gauge (broken by the sigmoid gate).** Rotating `v` by `R` and the corresponding `o_proj` input block by `Rᵀ` is exact for the attention weighted sum and for `justnorm`, but the elementwise gate `σ(s_gate² ⊙ g)` (`lib/dory.py:618-620`) breaks it unless `R` commutes with `diag(s_gate²)`.

**MLP gauge (broken by SiLU).** Rotating the MLP hidden space by `R` requires `SiLU(Rg) = R SiLU(g)` for all `g`, which for elementwise SiLU holds only for signed permutations (and `s_uv` must rotate consistently). So the MLP hidden space has no continuous gauge.

**Summary.**

| Symmetry | Exact? | Obstruction | Consequence for F6 |
|---|---|---|---|
| Input rotation of one linear map | yes | none | trivial, no exploration value |
| Residual stream `SO(2560)` | only if `Q` commutes with all `diag(α_l)` | per-coordinate α | measure the gauge fraction; generic `Q` is functional |
| Attention `Q/K` per head | only if `R` commutes with `diag(s_qk²)` | `s_qk` | generic `R` changes attention logits |
| Attention `V/O` per head | only if `R` commutes with `diag(s_gate²)` | sigmoid gate | generic `R` changes output |
| MLP hidden `O(7168)` | no | SiLU, `s_uv` | always functional |
| Sign flip `α_i ↔ −α_i` | yes | Dory applies `abs(α)` (`lib/dory.py:130`); nGPT App. A.2 discusses the same sign redundancy | gauge direction in α-space |

**Gauge audit protocol (cheap, decisive).** Sample `Q` from Haar `SO(d)` (or low-rank Cayley), apply it consistently to all residual-stream readers/writers, and measure `KL(p_original || p_rotated)` on 32 fixed prompts. Compare with (i) the same `Q` applied to a single matrix only, (ii) `Q` commuting with `α` (constructed by block-diagonal rotations inside near-equal-α blocks). Prediction: the exact gauge has near-zero KL; the generic consistent `Q` has non-zero but perhaps small KL; the single-matrix `Q` has large KL. The measured curve is the answer, not the prediction.

### 2.4 Functional rotations

**(i) Cross-model transfer.** If `X` (donor hidden) and `Y` (Dory hidden) are Procrustes-aligned by `Q`, then `Q` is a candidate coordinate bridge. Apply it consistently: for a reader `W`, `W → W Qᵀ`; for a writer, `W → Q W`; embeddings `E → Q E`; `lm_head → lm_head Qᵀ`. Then interpolate along the geodesic:

```
W(t) = (1−t) W_Dory + t (Q(t) W_donor),   Q(t) = exp(t log Q),  t ∈ [0,1].
```

At `t=0` this is Dory; at `t=1` it is a donor transplanted into Dory's coordinate system. Measure held-out next-token KL, top-1 agreement on shared tokens, and code pass@1 at `t = 0, 0.25, 0.5, 0.75, 1`. A monotone improvement is the only outcome that supports the transfer hypothesis; a monotone degradation is a clean refutation. Layer matching is non-trivial because Dory is looped: use per-layer CKA to find mutual nearest neighbours, and align the recurrent block per loop, not as one layer. Tokenizer mismatch means embedding transfer must be restricted to shared token strings, never to token ids.

**(ii) Low-rank Cayley rotation as an ES mutation.** Parameterize a skew-symmetric generator in the tangent space of `SO(d)` by

```
A = U Vᵀ − V Uᵀ,    U, V ∈ R^{d×r},    Q = (I − A/2)(I + A/2)^{−1}.
```

`Q` is orthogonal because `A` commutes with every polynomial in `A`; `det Q = +1` by continuity from `I`. The eigenvalues of `A` are `± i λ_j`, and the Cayley transform rotates each 2-plane by the exact angle

```
θ_j = 2 arctan(λ_j / 2) ∈ (−π, π).
```

With `r = 1`, `A = u vᵀ − v uᵀ` is a single 2-plane rotation; with `r = 8`, eight coupled planes. Applying `Q` to `W ∈ R^{d×n}` costs `O(d n r)` and never forms `Q`; using the Woodbury identity with `C = [U V]` and a `2r × 2r` solve gives

```
(I + ½ C S Cᵀ)^{−1} = I − C (S^{−1} + CᵀC)^{−1} Cᵀ,   S = ½ [[0, I],[−I, 0]]  (so that A/2 = C S Cᵀ),
```

so the per-application cost is `O(d n r + d r²)` (for a square weight, `O(d² r)`), and the parameter storage is `2dr` (e.g., `r=8`, `d=2560` → 40,960 numbers per matrix, versus 6.5M for the full matrix).

This is the natural norm-preserving mutation for nGPT: for skew `A`, `⟨w, A w⟩ = 0`, so each weight row moves in its tangent space and keeps its norm. It is also the Riemannian view that the nGPT paper itself adopts (Appendix A.3, retraction onto the sphere) `[V]`.

**Matched-norm comparison (the clean experiment).** For a weight matrix `W ∈ R^{m×n}` compare three arms at the same Frobenius norm `δ = ||ΔW||_F`:

1. **Raw Gaussian:** `ΔW = σ G`, `G ~ N(0,1)` (changes row norms).
2. **Tangent Gaussian:** project each row onto `w_i^⊥`: `Δw_i = σ (g_i − (g_i·ŵ_i) ŵ_i)` (norm-preserving, unstructured).
3. **Low-rank Cayley:** `ΔW = (Q − I) W`, scale `τ` so `||ΔW||_F = δ`.

Arms 2 and 3 differ only in *structure*, not in norm preservation; that isolates the Platonic/rotation hypothesis from the trivial benefit of staying on the sphere. Without arm 2, any win of arm 3 is confounded.

**First 0-CU check (2026-12-20, toy only).** The existing prototype `scripts/f6_spherical_evolution_proto.py` implements all three arms, Householder chains, Procrustes, `SO(d)` interpolation, a canary hook and a judge hook; its CPU invariants pass (`python -m pytest tests/test_f6_spherical_evolution.py -q` → **22 passed in 2.38 s**). Its un-matched toy demo (`dim=32`, pop 24, 20 generations, seed 0) gives best fitness 0.7510 (Gaussian), 0.7389 (tangent), 0.8698 (Cayley) — but the arms are not norm-matched, so this is confounded and not evidence. A matched-norm probe (same prototype, `dim=32`, rank-4 Cayley, 300 batches of 16, one start/target, median `||ΔW||` calibrated per arm) gives:

| `δ = ||ΔW||` | arm | median gain | best-of-16 gain |
|---:|---|---:|---:|
| 0.1 | Gaussian / tangent / Cayley | +0.0007 / +0.0007 / +0.0012 | +0.0320 / +0.0322 / +0.0354 |
| 0.3 | Gaussian / tangent / Cayley | +0.0051 / +0.0050 / +0.0062 | +0.0990 / +0.0984 / +0.1084 |
| 0.7 | Gaussian / tangent / Cayley | +0.0246 / +0.0253 / +0.0284 | +0.2339 / +0.2271 / +0.2267 |

Reading honestly: Cayley has a small median edge (~20–25% at `δ = 0.1–0.3`), the best-of-16 edge disappears at `δ = 0.7`, and the target is a single linear dot-product objective — the easiest possible landscape. No confidence intervals were computed. This is a prompt to run the pre-registered F6.1 test, **not** evidence about Dory.

**Prototype gaps.** `procrustes_align` requires `X` and `Y` to have the same shape (no rectangular Procrustes for `d1 ≠ d2`); `so_interpolate` uses the polar retraction of `(1−α)I + αQ`, which is orthogonal at every α but not constant-angular-velocity, unlike the exact `exp(t log Q)` geodesic; the judge is a hook and is never called. These are the first things F6.0 must extend, without modifying the existing tests.

### 2.5 What would make Part B REFUTED

- **B0 (gauge):** if a Haar-consistent `Q` has KL comparable to a single-matrix rotation for all tested `Q`, the "mostly gauge" premise is wrong. Report the measured gauge fraction either way; this is a diagnostic, not a failure.
- **B1 (PRH bridge):** if held-out Procrustes alignment is below the 95th percentile of the permutation null, or CKA is high while Procrustes is null, then an orthogonal bridge is **REFUTED** at this scale (the relation is not orthogonal or not measurable).
- **B2 (rotation ES):** if low-rank Cayley at matched norm has no higher viable-child fraction and no higher best fitness than tangent Gaussian over ≥ 20 generations, rotation-ES is **REFUTED** for that budget.
- **B3 (transfer):** if interpolation from Dory to aligned donor is monotonically worse in held-out KL/pass@1 at every `t > 0`, cross-model transfer is **REFUTED** for that pair.

"Inconclusive" (confidence interval crossing the threshold) is not "refuted"; the report must say which.

---

## 3. Part A: high-variance evolution on a 4B nGPT

### 3.1 Why pure full-weight isotropic Gaussian noise at high σ destroys a 4B model

Let `θ ∈ R^D`, `D ≈ 4×10^9`, and perturb `θ + ε`, `ε ~ N(0, σ² I_D)`. The second-order expansion of a smooth loss is

```
L(θ+ε) − L(θ) = gᵀε + ½ εᵀ H ε + O(||ε||³).
```

Averaged over the perturbation, the quadratic term has mean `½ σ² tr(H)` and standard deviation `≈ √2 σ² ||H||_F` (for symmetric `H` and Gaussian `ε`, since `Var(εᵀHε) = 2σ⁴||H||_F²`), while the linear signal has standard deviation `σ ||g||`. The noise-to-signal ratio for *ranking children* is therefore

```
ρ(σ) ≈ √2 σ ||H||_F / ||g||.
```

Since `||H||_F` grows like `√D · h_rms` for a typical spectrum, `ρ` grows with `√D`: to keep `ρ = O(1)` one needs `σ = O(D^{−1/2})`. This is exactly the critical scaling established rigorously for Gaussian ES by EGGROLL: there is a critical noise `σ_d = o(d^{−1/2})`, with linearization, critical and divergence regimes `[V]` (Sarkar et al., arXiv:2511.16652, ICML 2026). Above the critical scale the update is no longer a gradient estimate; it is dominated by curvature and higher-order terms.

Three architecture-specific amplifiers make this worse in Dory:

1. **Depth and loops.** Effective depth is `16 + 40·L + 16 = 112` at `L = 2`. A per-layer relative perturbation `ρ_l` accumulates: `||δh_{l+1}|| ≲ ||δh_l|| + α_l (||δW_l|| ||h|| + ||W_l|| ||δh_l||)`. With `||h|| = 1` and 112 steps, even 1% per-layer relative error can produce `O(1)` angular deviation `[E]`. Normalization caps the *norm*, not the *direction*.
2. **Autoregressive survival.** If a token has probability `p` of being fatal, a `T`-token rollout survives with probability `(1−p)^T`. At `p = 0.01`, `T = 256`, survival is 7.6% `[E]`. Fitness becomes a spike at zero plus a heavy right tail: exactly the "some children collapse" regime, but with too few survivors to rank.
3. **The per-coordinate scale vectors.** `α`, `s_qk`, `s_gate`, `s_uv`, `logit_scale` have no norm constraint. A Gaussian of scale σ on `logit_scale` (131k entries) or on `α` can push the model outside the interpolation regime (`α > 1` extrapolates past both `h` and `f(h)`), which normalization cannot undo.

This is why "high σ on all weights" is not a bold exploration strategy but an almost-sure destruction strategy. The EGGROLL paper's own experiments use 7B–14B models on many GPUs, not a 4B looped nGPT on one L4; its theory is a statement about when ES *linearizes*, not a promise that high σ is good `[V]`.

### 3.2 What actually finds superior outliers

| Family | Effective dimension | Why it works | Evidence | Cost on L4 |
|---|---|---|---|---|
| Full-weight Gaussian ES | `D ≈ 4e9` | only if `σ` is at the critical scale; then it is a noisy gradient | EGGROLL theory `[V]` | `N` full forwards per step; high |
| LoRA-space ES | `~1e5–1e7` | matches the low intrinsic dimension of fine-tuning; each random direction has far larger projection on the task gradient | Aghajanyan et al. 2020 `[V]`; F1b LoRA r=16 works in this repo `[V]` | low |
| Block/layer-selective ES | `~1e5` per block | recurrent block is reused 2–4×; gradient energy is concentrated; noise in insensitive layers adds variance without signal | project structure `[V]` | low |
| EGGROLL rank-`r` | population update rank `min(Nr,m,n)` | `E = (1/√r) ABᵀ`; base GEMM shared, correction cheap; rank-`r` converges to full ES as `d → ∞` with `O(r^{−1})` approximation | arXiv:2511.16652 `[V]`; LOO-ROLL arXiv:2609.10980 `[V]` | near batched inference |
| Model-merge coefficient evolution | `~10²–10⁴` | endpoints are good models; the search stays in a mostly functional hull; merge recipe is a low-dimensional, smooth objective | Sakana, arXiv:2403.13187, Nature Mach. Intell. `[V]` | low (no training) |
| Dory-native scalars (`α`, `s_qk`, `s_gate`, `s_uv`, `logit_scale`) | `~1e6` | directly tunes the eigenlearning rates and effective temperatures the architecture was built around; cheap to store and apply | repo `[V]`; nGPT `[V]` | low |

The unifying reason is **effective rank**, not "low rank is magic". ES estimates the gradient's projection onto the sampled subspace. For a random `q`-dimensional subspace in `D` dimensions, `E||P g||² = (q/D)||g||²`. Even `q = 1e6` is only `2.5e-4` of `D`, but the task-relevant gradient energy is itself concentrated in a subspace of dimension `d_eff ≪ D`; if the sampled subspace covers `d_eff`, the captured fraction is large, whereas a full-rank perturbation spreads the same norm over `D` mostly-irrelevant coordinates. The right comparison is *fraction of task-relevant energy per unit perturbation norm*, and that is what LoRA/block/merge spaces maximize.

### 3.3 Making high-variance exploration viable

The premise "some children collapse, rare outliers beat the parent" is correct, but only if the outliers are (a) reachable, (b) detectable cheaply, and (c) not killed by the gate. Concrete design:

- **σ ladder, not one σ.** Population of `N = 32–64` split into 4 buckets at `{0.25, 1, 2, 4} σ*` (σ* from a pilot). Rank shaping then uses the near-parent children for exploitation and the far children for exploration. This is the cheap version of "multi-sigma".
- **Heavy tails only in the far bucket.** Gaussian in high dimension concentrates on a shell and touches all coordinates. A Cauchy or Student-t (`ν ≈ 3`) perturbation is dominated by a few coordinates, i.e., it behaves like a random sparse subspace and can jump basins `[E]` (classical heavy-tailed ES: Yao & Liu, 1997; Yao, Liu & Lin, 1999). Practical guard: clip each coordinate at `k × RMS` (k = 5–10), reject non-finite losses, and never use heavy tails on `logit_scale`/`α` without box constraints.
- **Common random numbers.** Evaluate all children on the same prompts with the same decoding seed; only weights differ. Paired differences cancel prompt and sampling noise. This is the single largest variance reduction available and costs nothing.
- **Antithetic pairs.** `+ε` and `−ε` share a base forward when using the EGGROLL decomposition; the pair difference removes the even-order curvature term to leading order.
- **Canary racing.** 5 problems, deterministic tests, max 128 tokens, stratified easy/medium/hard, rotated from a pool of 20. Keep the top 50% by canary, **plus** the top 10% by judge (exploration quota), **plus** one random child. The quota is what prevents the gate from executing every outlier.
- **Canary validity check.** Measure Spearman(canary rank, full-eval rank) each generation. If it is below 0.5, the canary is a crash filter only, never a ranking instrument.
- **Adaptive σ.** If the best child does not beat the parent for `k = 3` generations, anneal σ by 0.7; if the best child beats the parent by more than 2 SE, grow σ by 1.2. Record every change.

### 3.4 Fitness: deterministic verifier first, judge second

For child `i` on a batch of problems define:

```
c_i  = canary pass count (0..5)
p_i  = full pass@1 (executed unit tests, sandbox, fixed timeout)
j_i  = judge score in [0,1] (pairwise, order-randomized, temperature 0, 2 orders averaged)
t_i  = generated reasoning + answer tokens
```

**Fitness is a lexicographic rank**, not a weighted sum: `(c_i ≥ 2, p_i, j_i, −t_i)`. ES with rank shaping needs only an ordering, so no scale calibration is required `[E]`. A scalar form `F = p_i + 0.1 j_i − 10^{−4} t_i` is allowed only after the judge is calibrated; the lexicographic form is the default because it makes unit-test failures dominate.

**Verifier.** Unit tests are the only ground truth for code. Use the repo sandbox (`lib/sandbox.py`), fixed timeout, 3 repeats for flaky tests, record exit codes and failures. Truncation and empty-`think` are failures, not neutral (the F1c lesson: ~48% premature `nothink` explained 70–74% of failures `[V]`, `VISAO_GERAL.md`).

**Judge.** Muse Ember 1.1 or DeepSeek V4.1 Flash are *candidates*, not validated judges `[U]`. Protocol: rubric with four axes (approach correctness, reasoning density, instruction following, verbosity), reference solution visible, only code and test output shown (never the model's self-description), pairwise against the parent, both orders. Calibrate on a held-out set with unit-test labels: Spearman ρ, AUC, disagreement rate. If ρ < 0.3, the judge is dropped to a tie-breaker. Goodhart mitigations: cap its weight, re-validate every N generations, and blind human spot-check 20 examples.

### 3.5 Budget arithmetic (assumptions marked)

`[E]`, L4 24 GB, Dory 4B BF16 = 8 GB, LoRA r=8 adapters ~20 MB, batch 8, 512-token prompts, 256-token generations, 500–1500 generated tok/s with batching.

- One canary generation (5 prompts × 256 tokens × 16 children = 20k tokens): ~15–40 s.
- 40 generations: ~10–30 min plus evaluation overhead → comfortably inside 1–2 CU.
- Full-weight ES without the EGGROLL factorization: `N` different weight matrices cannot share a batched GEMM, so cost is ~`N×`; the same experiment becomes ~4–10 CU with worse sample quality.
- 2060S 8 GB: Dory BF16 does not fit. INT8 (~4 GB) + LoRA + small KV cache may fit at batch 1; use it for gauge and Procrustes diagnostics, not for ES at scale.

Proposed F6 allocation (a recommendation, to be approved by Arthur, not a fact): **≤ 5 CU for F6.0–F6.2**, with F6.3+ gated.

---

## 4. Phase F6 roadmap

Every step has an entry condition, a cost, an exit gate and a kill rule. No step runs until the previous gate is logged with a `git_sha`, seeds and JSONL results (repo convention `[V]`).

### F6.0 — 0-CU diagnostics (local 2060S/CPU, no training)

**Entry condition:** the existing instrument `scripts/f6_spherical_evolution_proto.py` passes its 22 CPU invariants (2026-12-20). Extend it (new code, new tests; never edit the existing tests) with rectangular Procrustes, the exact `exp/log` geodesic, and held-out/null evaluation.

| Test | What | Pass | Kill |
|---|---|---|---|
| F6.0a Gauge audit | Apply Haar `Q` consistently vs single-matrix vs α-commuting; measure KL on 32 prompts | measured gauge fraction reported with CI | non-finite logits; implementation bug |
| F6.0b Procrustes Dory Base ↔ F1b | 128 prompts, last-token hidden states, per layer; held-out split; CKA, principal angles, reduced-rank `Q_k` | held-out `s` > 95th pct of permutation null for ≥ 1 layer pair | no layer above null → orthogonal bridge REFUTED for this pair |
| F6.0c Procrustes vs CCA | Same pairs; compare held-out residuals | Procrustes within 10% of CCA, or report that the relation is anisotropic | CCA ≫ Procrustes → `SO(d)` premise weakened |
| F6.0d Norm audit | Verify `||Qw|| = ||w||` and `Norm(Qh) = Q Norm(h)` to 1e-5 | exact | any deviation → invalid operator |

### F6.1 — 1-CU rotation vs Gaussian on a LoRA adapter

Train one small LoRA adapter (rank 8, one recurrent block, F1 train mix, fixed seed) to a fixed canary baseline. Then, without further training, mutate the adapter with the three matched-norm arms of §2.4 (raw Gaussian, tangent Gaussian, low-rank Cayley `r ∈ {1,8}`), 32 mutations per arm, and evaluate the 5-problem canary plus judge.

- **Pass:** Cayley has a higher viable-child fraction (`≥ 1.5×`, bootstrap CI excluding 1) **or** a higher best canary pass count than tangent Gaussian.
- **Kill:** all arms < 5% viable, or Cayley is indistinguishable from tangent Gaussian.
- This test is cheap because adapters are small; it answers the rotation-kernel question without touching 4B weights.

### F6.2 — 1-CU ES smoke with judge + canary

ES on the same adapter space, `N = 32`, 20 generations, lexicographic rank, σ ladder, canary racing, judge calibrated on 50 held-out items.

- **Pass:** best child beats parent by ≥ 2 pp canary pass@1 with McNemar `p < 0.05`, **and** judge is non-inferior; or best child beats parent on the judge by ≥ 0.1 with pass@1 not worse.
- **Kill:** no child beats parent for 10 generations, or judge–test Spearman < 0.3, or viable fraction < 5%.
- **Report either way:** the full fitness trace, σ schedule, and the canary–full correlation.

### F6.3 — 1-CU cross-model Procrustes transfer (conditional on F6.0b)

Use Dory L2 and one donor (Qwen3.5-4B if a valid control run exists, otherwise Dory Base). Align final hidden states on 512 prompts with a 70/30 split. Transfer only the residual interface (embeddings and `lm_head` over shared token strings) and interpolate at `t = 0, 0.25, 0.5, 0.75, 1`. Measure held-out KL, top-1 agreement, and a 30-problem code smoke.

- **Pass:** any `t > 0` improves held-out KL or pass@1 without a canary regression.
- **Kill:** monotone degradation at every `t`, or alignment null.

### F6.4+ (not authorized here)

Scale ES to more adapters/blocks, or merge-coefficient evolution across Base/F1b/F3 checkpoints, only if F6.1–F6.3 pass. The merge-coefficient branch is the safest scale-up because its search space is small and its endpoints are pretrained.

---

## 5. Evidence table

| Claim | Grade | Source |
|---|---|---|
| Dory is a looped nGPT with 72 layers, 40 recurrent, `d=2560`, per-coordinate `α`, `s_qk`, `s_gate`, `s_uv` | `[V]` | `lib/dory.py:109-130,158-185,522-709,854` |
| `justnorm`/slerp are norm-preserving and equivariant under orthogonal `Q` | `[V]` | `lib/dory.py`; nGPT arXiv:2410.01131 |
| nGPT normalizes all vectors to unit norm and views residual updates as Riemannian retractions | `[V]` | arXiv:2410.01131 (2024-10-01) |
| Per-coordinate `α` breaks the continuous residual gauge | `[V]` (derivation in §2.3) | this spec; `lib/dory.py` |
| EGGROLL uses rank-`r` perturbations, proves critical scaling `σ_d = o(d^{−1/2})` and `O(r^{−1})` approximation | `[V]` | arXiv:2511.16652 (2025-11-20; ICML 2026) |
| EGGROLL fine-tunes 7B–14B models at scale; not on one L4 | `[V]` | arXiv:2511.16652 |
| Rank-one perturbations have identity covariance but zero-volume support; finite-rank mean field is a resolvent | `[V]` | arXiv:2609.10980 (2026-09-10) |
| MeZO tunes up to 66B with inference memory (12× memory, up to 2× GPU-hour reduction) | `[V]` | arXiv:2305.17333 (NeurIPS 2023) |
| Fine-tuning has low intrinsic dimension | `[V]` | arXiv:2012.13255 (ACL 2021) |
| PRH is a kernel-convergence hypothesis; stitching uses affine maps; CKA is orthogonal-invariant | `[V]` | arXiv:2405.07987 (2024-05-13); Kornblith et al. 2019 |
| Rotation symmetry extends permutation symmetry in transformer model fusion | `[V]` | arXiv:2502.00264 (ICML 2025) |
| Evolutionary merge of model coefficients is effective | `[V]` | arXiv:2403.13187 (Nature Mach. Intell.) |
| Cayley transform parameterizes orthogonal/unitary weights | `[V]` | arXiv:1901.08428 (ICML 2019) |
| F1b LoRA r=16 trained and dev-gated; F2 probe and naive geodesic gate refuted | `[V]` | `VISAO_GERAL.md` §8 |
| Existing F6 prototype passes 22 CPU invariants; matched-norm toy Cayley edge is small and δ-dependent | `[V]` | measured 2026-12-20, `tests/test_f6_spherical_evolution.py`, §2.4 |
| Colab balance 161.65 CU, 0 active sessions (2026-12-16) | `[V]` | `VISAO_GERAL.md` |
| Compute per canary generation, expected effect sizes, canary–full correlation | `[E]` | §3.5, §4 (not measured) |
| Muse Ember 1.1 / DeepSeek V4.1 Flash judge quality | `[U]` | no calibration run yet |

---

## 6. Unresolved / conflicting

1. **Is the residual-stream rotation mostly gauge in Dory?** The derivation says only the centralizer of `α` is exact, but the *magnitude* of the KL for a generic `Q` is unknown. F6.0a measures it.
2. **Does PRH give an orthogonal bridge at 4B?** PRH is a kernel statement; Procrustes is a stronger hypothesis. F6.0b/c decides.
3. **Is the donor representation even comparable?** Dory is looped; Qwen is not; tokenizers differ. Last-token hidden states avoid token alignment but may not capture the loop structure. The Move 37 result (`h_loop1` vs final top-1 agreement 0%, geodesic cosine 0.036–0.038 `[V]`) already shows that naive geodesic correspondence between loop states is refuted; per-loop Procrustes may still find structure.
4. **Judge validity.** Both named judges are unvalidated here `[U]`. The unit-test primacy design means a bad judge degrades gracefully to a tie-breaker.
5. **Compute estimates.** The CU arithmetic is an estimate from the project's hardware and typical batching `[E]`; the first real session must log actual CU.
6. **Full-weight high-σ outliers.** Whether any rare outlier can beat the parent at high σ is not settled by theory. The honest position: it is possible in principle, but the probability is too low to justify the cost on this hardware; the structured spaces are where the evidence is.

---

## 7. Coverage receipt (Fathom-adapted)

1. **Primer.** Sources: nGPT (arXiv:2410.01131) for the architecture's own vocabulary; EGGROLL (arXiv:2511.16652) for ES-at-scale; PRH (arXiv:2405.07987) for alignment. Attributes extracted: norm preservation, effective rank, gauge orbit, curvature noise, canary validity, held-out alignment. Ignorance trigger that fired: Dory's per-coordinate scaling vectors are not in the papers' idealized descriptions, so the gauge analysis had to be re-derived from `lib/dory.py`.
2. **Channels.** (a) Repo primary code and docs (`lib/dory.py`, `VISAO_GERAL.md`, `README.md`, `RESULTADOS_F0/F1.md`); (b) arXiv/web search for primary papers (EGGROLL, PRH, MeZO, nGPT, rotation fusion, merge, Cayley, intrinsic dimension); (c) relation hops from those papers (LOO-ROLL, orthogonal merging, Procrustes merging, nGPT follow-ups). New candidates per channel: repo 4 constraints, web ~20 papers, hops ~8.
3. **Instruments.** arXiv listings and paper HTML (used for full text), the repo's HF Dory implementation (used as an executable instrument for the gauge and norm arguments), the repo's F6 prototype `scripts/f6_spherical_evolution_proto.py` (run on CPU: 22 invariant tests passed, plus an un-matched dry-run and a matched-norm toy probe), and CKA/Procrustes/principal angles (standard linear-algebra instruments). Limits: no Dory weights were loaded; no benchmark was executed; every quantitative claim about Dory behavior is a derivation, not a measurement.
4. **Enumerated property-first query.** Attempted the arXiv API (`export.arxiv.org`, both http and https) with `all:"evolution strategies" AND all:"language model"` and `all:"orthogonal" AND all:"model merging"`, sorted by relevance, N=15. Both routes were blocked by the fetch layer, so no total count or named list could be recorded. Substitute: exact-phrase web searches on the same terms. This is a coverage gap; the verdict is therefore **best found so far**, not "best".
5. **Hops.** EGGROLL → LOO-ROLL (arXiv:2609.10980); PRH → CKA/SVCCA/model stitching; rotation symmetry → orthogonal model merging (arXiv:2602.05943) and Procrustes merging (LREC 2026); nGPT → "Training nGPT" (arXiv:2608.01284, seen, not read).
6. **Excluded.** Unverified: "Evolution of Residual Populations in nGPT" (arXiv:2612.14983) was seen but not read; "Training nGPT" (2608.01284) was not read. Not needed after the shortlist: MeZO-SVRG (arXiv:2404.08080), Sparse MeZO (arXiv:2402.15751), ZO-LLM benchmark (arXiv:2402.11592). Nothing was excluded for failing the card except full-weight isotropic ES, which fails on both theory and compute.

---

## 8. References (primary artifacts)

- Huh, Cheung, Wang, Isola. *The Platonic Representation Hypothesis.* arXiv:2405.07987, 2024-05-13; ICML 2024 (PMLR 235:20617-20642).
- Loshchilov, Hsieh, Sun, Ginsburg. *nGPT: Normalized Transformer with Representation Learning on the Hypersphere.* arXiv:2410.01131, 2024-10-01.
- Sarkar et al. *Evolution Strategies at the Hyperscale (EGGROLL).* arXiv:2511.16652, 2025-11-20; ICML 2026.
- *EGGROLL, Unrolled: Understanding and Improving Low-Rank Evolution Strategies at Scale.* arXiv:2609.10980, 2026-09-10.
- Malladi et al. *Fine-Tuning Language Models with Just Forward Passes (MeZO).* arXiv:2305.17333, 2023-05-27; NeurIPS 2023.
- Aghajanyan, Zettlemoyer, Gupta. *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* arXiv:2012.13255, 2020-12-22; ACL 2021.
- Zhang, Zheng, Chen, Li. *Beyond the Permutation Symmetry of Transformers: The Role of Rotation for Model Fusion.* arXiv:2502.00264, 2025-02-01; ICML 2025.
- Akiba et al. *Evolutionary Optimization of Model Merging Recipes.* arXiv:2403.13187, 2024-03-21; Nature Machine Intelligence.
- Lezcano-Casado, Martínez-Rubio. *Cheap Orthogonal Constraints in Neural Networks: A Simple Parametrization of the Orthogonal and Unitary Group.* arXiv:1901.08428, 2019-01-12; ICML 2019.
- Trockman, Kolter. *Orthogonalizing Convolutional Layers with the Cayley Transform.* arXiv:2104.07167, 2021.
- Kornblith, Norouzi, Lee, Hinton. *Similarity of Neural Network Representations Revisited.* ICML 2019 (CKA).
- Björck, Golub. *Numerical methods for computing angles between linear subspaces.* Math. Comp., 1973 (principal angles).
- Salimans et al. *Evolution Strategies as a Scalable Alternative to Reinforcement Learning.* arXiv:1703.03864, 2017 (rank shaping).
- Yao, Liu, Lin. *Evolutionary Programming Made Faster.* IEEE Trans. Evol. Comput., 1999 (heavy-tailed mutation).
- Repo: `lib/dory.py`, `VISAO_GERAL.md`, `README.md`, `docs/f5/F5_VOCAB_PRUNING_SPEC.md` (style precedent).
