# OOD Autopsy — F1c s10 merged (vLLM) vs F0 Base L2 — 2026-12-16

**Verdict (0-CU, empirical):** F1c buys a **4.46×–4.94× total-token reduction** on OOD
EvalPlus for **−4.27 pp (HE+)** and **−6.35 pp (MBPP+)** vs the F0 Base L2 *gate* rows.
The drop is **concentrated in spontaneous `nothink`**: problems where F1c emits zero CoT
pass at 78.2% (HE+) / 59.8% (MBPP+) vs 93.0% / 84.0% when it actually thinks, and they
supply **73.9% / 70.5% of all failures**. When F1c thinks, it *beats* Base on both suites
(self-selected subgroup — not a causal claim). No truncation anywhere at cap 16,000.

## 0. Method & provenance (recomputed from raw JSONL, Python stdlib)

- F1c inputs: `results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}.jsonl` (n=164 / 378) +
  `*_summary.json` + `f1c_perturb_n12.json`. Recomputed `pass@1`, `cot_mean`, `total_mean`,
  `empty_cot_rate` match the summaries to all printed digits.
- The JSONL has **no `empty_cot` field**; `empty_cot ≡ n_cot_tokens == 0` (78/164 HE+,
  184/378 MBPP+ — exactly the summary rates 0.47561 / 0.486772). `answer = total − cot`.
- F0 Base: `results/results.jsonl` aggregate rows only. **No per-problem HE+/MBPP+ JSONL
  exists in `results/lab_backup_2026-11-30/`** — full-text search of all 130 JSONL + JSON/MD/TXT
  for `humaneval|mbpp|he_plus|mbpp_plus` returned 0 hits. ⇒ **paired McNemar: N/A** (cannot
  compute discordant counts `base_pass&f1c_fail` vs `base_fail&f1c_pass` from collected files).
- Percentiles: linear interpolation (type-7). Sampling matches F0 (T=1.0, top_p=0.95, seed=42,
  L2, cap 16,000); batch differs (F1c 4 vs F0 8) — a minor vLLM numerics caveat at T=1.0.
- "Token speedup" = Base `total_mean` / F1c `total_mean` (token-count ratio). F0 stores no
  aggregate `tok_per_s`/`wall_s` for these rows (only per-seq `latency_mean_s`); the implied
  per-seq rates (≈1,066 tok/s HE+, ≈1,137 tok/s MBPP+) are **not** comparable to F1c's batched
  aggregate `tok_per_s`, so they are not used as a speedup.

## 1. Pareto vs F0 Base L2 (primary comparator = F0 *gate* rows, sha `91b55a4`)

F0 source rows: `results/results.jsonl` **line 9** (`F0_dory_L2`, eval=`gate`, `humaneval+`)
and **line 10** (eval=`gate`, `mbpp+`). F0 stores no `empty_cot_rate` ⇒ N/A below.

| Bench (n) | Model | pass@1 | CoT mean | Total mean | trunc | empty_cot | tok/s | wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HE+ (164) | Base L2 (gate, line 9) | 0.902439 (148/164) | 5,315.61 | 5,465.604 | 0.000000 | N/A | N/A | N/A |
| HE+ (164) | **F1c s10** | **0.859756 (141/164)** | **958.82** | **1,226.02** | 0.0 | 0.47561 | 141.223 | 1,423.765 |
| MBPP+ (378) | Base L2 (gate, line 10) | 0.785714 (297/378) | 4,150.048 | 4,215.987 | 0.013228 (5/378) | N/A | N/A | N/A |
| MBPP+ (378) | **F1c s10** | **0.722222 (273/378)** | **707.79** | **853.76** | 0.0 | 0.486772 | 178.404 | 1,808.933 |

Exact deltas (F1c − Base, gate rows):

| Bench | Δpass@1 | CoT reduction | Total reduction | Token speedup (total) | CoT speedup |
|---|---:|---:|---:|---:|---:|
| HE+ | **−4.27 pp** (−7 problems) | **−81.96%** | **−77.57%** | **4.46×** | 5.54× |
| MBPP+ | **−6.35 pp** (−24 problems) | **−82.95%** | **−79.75%** | **4.94×** | 5.86× |

Notes: (a) HE+ has a second Base L2 row (`results.jsonl` **line 3**, eval=`quick`, sha `2dc939b`):
pass@1 0.914634, CoT 5,285.695, Total 5,436.963, trunc 0.0 ⇒ Δpass@1 = −5.49 pp, CoT −81.86%,
Total −77.45%, 4.43×. The two Base HE+ rows differ by 2 problems at T=1.0; gate is primary
because it is the same run family/sha as the only MBPP+ Base row. (b) McNemar N/A — see §0.

## 2. Over-compression breakdown: premature `nothink` is the failure mode

`empty_cot` (zero-CoT, spontaneous `nothink`) vs with-CoT, recomputed per problem:

| Bench | Group | n (%) | pass@1 | CoT mean | Total mean | Answer mean |
|---|---|---:|---:|---:|---:|---:|
| HE+ | empty_cot=True | 78 (47.56%) | **0.782051 (61/78)** | 0 | 390.05 | 390.05 |
| HE+ | empty_cot=False | 86 (52.44%) | **0.930233 (80/86)** | 1,828.45 | 1,984.23 | 155.78 |
| HE+ | all | 164 | 0.859756 (141/164) | 958.82 | 1,226.02 | 267.20 |
| MBPP+ | empty_cot=True | 184 (48.68%) | **0.597826 (110/184)** | 0 | 235.21 | 235.21 |
| MBPP+ | empty_cot=False | 194 (51.32%) | **0.840206 (163/194)** | 1,379.09 | 1,440.42 | 61.34 |
| MBPP+ | all | 378 | 0.722222 (273/378) | 707.79 | 853.76 | 145.97 |

Failure concentration (the headline):

- **HE+: 17 of 23 failures (73.9%) are empty-CoT**; only 6/23 occur when F1c thinks.
- **MBPP+: 74 of 105 failures (70.5%) are empty-CoT**; only 31/105 occur when F1c thinks.
- Empty-vs-thinking gap: HE+ −14.82 pp (Fisher exact two-sided p≈0.0072, OR=0.269);
  MBPP+ −24.24 pp (p≈1.7e-07, OR=0.283). Truncation is 0 in both groups — these are
  wrong direct answers, not budget cutoffs.
- Excess-failure accounting (assumes equal difficulty across groups — an upper-bound
  heuristic, since the model self-selects into `nothink`): at the thinking-group failure
  rate, expected empty-group failures would be 5.4 (HE+) / 29.4 (MBPP+) vs actual 17 / 74
  ⇒ **excess ≈11.6 problems (7.05 pp of 164) / ≈44.6 problems (11.80 pp of 378)** — larger
  than the net −4.27 / −6.35 pp vs Base. Caveat: without Base per-problem outcomes we cannot
  verify how many empty-CoT F1c failures Base actually passed; selection (which problems
  trigger `nothink`) confounds causality. But the thinking subgroup beating Base
  (HE+ 93.02% vs 90.24% gate; MBPP+ 84.02% vs 78.57%) shows the loss is *not* a uniform
  capability regression — it is localized to the zero-CoT mode.

Token percentiles, passing vs failing (p10/p25/p50/p75/p90/max):

| Bench | Outcome | n | CoT tokens | Total tokens |
|---|---|---:|---|---|
| HE+ | pass | 141 | 0 / 0 / 671 / 1,546 / 2,406 / 6,022 | 188 / 264 / 845 / 1,709 / 2,562 / 6,305 |
| HE+ | fail | 23 | 0 / 0 / **0** / 684 / 2,933 / 9,515 | 170 / 235 / **333** / 2,210 / 4,419 / 9,671 |
| MBPP+ | pass | 273 | 0 / 0 / 593 / 1,109 / 1,730 / 4,456 | 95 / 157 / 620 / 1,191 / 1,794 / 4,524 |
| MBPP+ | fail | 105 | 0 / 0 / **0** / 918 / 2,339 / 10,367 | 122 / 171 / **318** / 1,519 / 2,438 / 10,431 |

Read: failures are **bimodal** — median CoT = 0 (majority `nothink`) with a long right tail
(p90 CoT ≈2,900/2,300, max ≈9,500/10,400) when F1c thinks long and still fails. Passing
problems have median CoT 671 (HE+) / 593 (MBPP+). Overall CoT p50 is only 555.5 / 380 tokens,
i.e. the distribution is a spike at 0 (≈48%) plus a compressed-thinking mode — not a uniform
shortening. Direct answers are also longer than thinking-mode answers (answer mean
390 vs 156 HE+; 235 vs 61 MBPP+), so `nothink` saves CoT but pays it back partly in code.

## 3. MaxxBench perturbation check (`f1c_perturb_n12.json`, custom_quick, n=12, cap 8,192)

| Arm | pass@1 | CoT mean | Total mean | trunc | empty_cot |
|---|---:|---:|---:|---:|---:|
| Original | 0.333333 (4/12) | 6,469.75 | 6,519.33 | 0.666667 (8/12) | 0.083333 (1/12) |
| Perturbed (whitespace / phrasing wrapper / heading reword) | 0.333333 (4/12) | 5,767.33 | 6,512.17 | 0.583333 (7/12) | 0.166667 (2/12) |

`delta_pass1 = 0.0`, `cot_mean_ratio = 0.891431`, `total_mean_ratio = 0.998901`,
`wall_s = 1,235.013`, `tok_per_s = 126.62`, cap 8,192, seed 42, L2.
**Anti-benchmaxxing conclusion:** no surface-overfit signal — rewording/whitespace does not
move pass@1 or total length at all (Δ=0.0 pp, total ratio ≈0.999), consistent with F1c not
keying on prompt cosmetics. **Caveats (load-bearing):** n=12 has essentially no power;
only 4/12 pass and 58–67% truncate at the 8,192 cap (vs 16,000 OOD), so the check is
truncation-dominated; perturbed prompts/per-problem rows were not collected locally
(`perturbed_prompts_in_jsonl=false`), so per-problem overlap (same 4 vs different 4)
cannot be verified. Treat as "no evidence of benchmaxxing", not proof of robustness.

## 4. Hypothesis & next low-CU test (F1c-v2 / F1b OOD)

**Hypothesis (strictly from §2):** the OOD accuracy drop is primarily premature `nothink`,
not general compression. Evidence: ~48% zero-CoT rate OOD (vs 8.3% on the in-distribution
perturb set), 70–74% of failures in the zero-CoT group, Fisher p≤0.007 on both suites, and
the thinking subgroup *above* Base. The suspect mechanism is the length-RL pressure
(F1c: `len_alpha=0.3`, `l_ref=1024`, `free_tokens=512`, `lam=0.2` per
`docs/status/MEGAZORD_LEDGER_2026-12-15.md:108`) rewarding the inherited F1b `nothink` mode
without a difficulty gate — on OOD problems the model cannot tell "easy" from "hard",
so it answers directly and errs. Alternative explanations to rule out: (i) F1b SFT alone
already does this (GRPO innocent); (ii) `nothink`-triggering problems are intrinsically
harder for F1c (selection, causal effect smaller than §2 accounting).

**Concrete low-CU tests, in order:**

1. **0-CU:** nothing further — Base per-problem rows do not exist; do not fabricate McNemar.
2. **Cheap eval (the discriminator):** run the *merged F1b* (pre-GRPO) checkpoint on the
   identical HE+/MBPP+ vLLM script (seed 42, cap 16,000). Pre-register the decision:
   F1b empty-rate ≪48% with pass@1 within ~1 pp of Base ⇒ GRPO `len_alpha` is the cause →
   go to (3). F1b ≈ F1c on empty-rate/pass ⇒ the F1b `nothink` stage is the cause → retrain
   SFT mix, not GRPO. Cost ≈ one OOD eval (~25–35 min wall), no training CU.
3. **F1c-v2 (only if (2) indicts GRPO):** `len_alpha 0.3 → 0.1`, keep `l_ref/free_tokens`,
   and **clamp the empty-CoT bonus**: length reward for `cot=0` only on easy-tier rollouts
   (or zero bonus when empty), plus an explicit penalty for empty-and-wrong. Success bar,
   pre-registered: HE+/MBPP+ pass@1 within 1 pp of Base gate at ≥50% total-token reduction
   and empty_cot ≤20% — i.e. keep most of the 4.5–4.9× speedup without the `nothink` cliff.

## 5. Limits

- No Base per-problem data ⇒ no McNemar/discordant counts; Δpass@1 is unpaired (two Base
  HE+ rows already span 1.22 pp). Empty-group comparisons are observational (self-selected).
- Single seed (42), T=1.0 ⇒ ±1–2 pp sampling noise on HE+ (n=164) is expected; MBPP+ (n=378)
  is stabler but still single-draw.
- F1c evaluated merged at L2, batch 4; F0 batch 8. Perturbation check: n=12, cap 8,192,
  truncation-dominated (§3).
