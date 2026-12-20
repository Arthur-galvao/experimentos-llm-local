# Sliding-Window Autopsy: does the 1,024-token window explain Dory's OOD errors? (2026-12-20)

Date anchor: 2026-12-20. Repo: `coder-comprimido`. Analysis script:
[`scripts/f3_sliding_window_autopsy.py`](../../scripts/f3_sliding_window_autopsy.py).
CPU-only, no model loaded, no eval file modified.

## 1. The claim under test

`lib/dory.py` builds Dory with 3 `sliding_attention` blocks + 1 `full_attention`
block, and `sliding_window` defaults to **1024** (`lib/dory.py:179`,
`lib/dory.py:135`). With 56 attention slots that gives **42/56 = 75% sliding**.

The hypothesis: once CoT exceeds 1,024 tokens, early reasoning falls out of local
attention, so error rate rises. Consequence claimed: compressing CoT by 33-50%
does not merely save tokens, it pulls hard problems *back inside* working memory.

A hypothesis that predicts a *mechanism* makes a sharper prediction than "longer
CoT has lower pass rate". It predicts a **step at the boundary**. We test both.

## 2. Data and method

Per-problem JSONLs read (all that exist on disk):

| arm | file | n |
|---|---|---|
| f1c_guard16 | `night1_ablations/f1c_guard16_he_plus.jsonl` | 164 |
| f1c_guard16 | `night1_ablations/f1c_guard16_mbpp_plus.jsonl` | 378 |
| f1b_ood | `night1_ablations/f1b_ood_he_plus.jsonl` | 164 |
| f1b_ood | `night1_ablations/f1b_ood_mbpp_plus.jsonl` | 378 |
| f3_struct_ood | `night1_ablations/f3_struct_ood_he_plus.jsonl` | 164 |
| f3_struct_ood | `night1_ablations/f3_struct_ood_mbpp_plus.jsonl` | 378 |
| vllm_f1c | `vllm_ood_f1c/he_plus.jsonl` | 164 |
| vllm_f1c | `vllm_ood_f1c/mbpp_plus.jsonl` | 378 |

(The brief names `f3_struct_he_plus.jsonl`; the file on disk is
`f3_struct_ood_he_plus.jsonl`, same for mbpp.)

Each row has only `task_id, passed, error_type, n_cot_tokens, n_total_tokens,
empty_cot, truncated, latency_s, backend` (plus `loop_score` in the vllm_f1c
files). **No generated text is stored anywhere**, which limits the n-gram
analysis (section 7).

Tests run per arm:
- pass@1 per CoT bucket `(0,512] (512,1024] (1024,2048] (2048,4096] (4096,inf)`, Wilson 95% CI;
- exact Fisher test and odds ratio for `<=1024` vs `>1024`;
- **boundary discontinuity**: pass@1 in `(1024-b, 1024]` vs `(1024, 1024+b]` for b=128, 256;
- **paired within-problem check**: for the same `task_id`, is the failing attempt
  longer than the passing one? This controls problem difficulty directly;
- **compression simulation**: how many currently `>1024` problems would land
  `<=1024` at 15/33/50% compression, and what their current pass rate is.

## 3. Bucket tables for `f1c_guard16` (the clean arm, `empty_cot = 0%`)

### HumanEval+ (n=164, pass@1 91.5%, CoT median 1729)

| CoT bucket | n | passed | pass@1 | 95% Wilson CI | mean CoT |
|---|---|---|---|---|---|
| (0, 512] | 6 | 6 | 100.0% | [61.0%, 100.0%] | 386 |
| (512, 1024] | 28 | 28 | 100.0% | [87.9%, 100.0%] | 788 |
| (1024, 2048] | 69 | 66 | 95.7% | [88.0%, 98.5%] | 1534 |
| (2048, 4096] | 48 | 41 | 85.4% | [72.8%, 92.8%] | 2724 |
| (4096, inf) | 13 | 9 | 69.2% | [42.4%, 87.3%] | 5709 |

`<=1024`: 34/34 = 100%. `>1024`: 116/130 = 89.2%. Fisher exact two-sided **p = 0.077**,
raw OR = inf (zero failures below), Haldane-corrected OR = **8.59**.

### MBPP+ (n=378, pass@1 78.6%, CoT median 1234)

| CoT bucket | n | passed | pass@1 | 95% Wilson CI | mean CoT |
|---|---|---|---|---|---|
| (0, 512] | 20 | 19 | 95.0% | [76.4%, 99.1%] | 395 |
| (512, 1024] | 105 | 97 | 92.4% | [85.7%, 96.1%] | 782 |
| (1024, 2048] | 173 | 138 | 79.8% | [73.2%, 85.1%] | 1406 |
| (2048, 4096] | 52 | 30 | 57.7% | [44.2%, 70.1%] | 2755 |
| (4096, inf) | 28 | 13 | 46.4% | [29.5%, 64.2%] | 5898 |

`<=1024`: 116/125 = 92.8%. `>1024`: 181/253 = 71.5%. Fisher exact two-sided
**p = 5.9e-07**, OR = **5.13** (Haldane 4.90).

So in `f1c_guard16` the pass rate does fall monotonically with CoT length, on
both benchmarks, and the `<=1024` vs `>1024` contrast is large. That is
consistent with the hypothesis, but it is equally consistent with "hard problems
take longer to think about". Sections 4 and 5 separate the two.

### The other arms (summary)

| arm | n | pass@1 | empty_cot | pass <=1024 | pass >1024 | OR (Haldane) | Fisher p |
|---|---|---|---|---|---|---|---|
| f1c_guard16 he | 164 | 91.5% | 0% | 100.0% | 89.2% | 8.59 | 0.077 |
| f1c_guard16 mbpp | 378 | 78.6% | 0% | 92.8% | 71.5% | 4.90 | 5.9e-07 |
| f1b_ood he | 164 | 86.6% | 43.9% | 82.4% | 93.5% | 0.35 | 0.057 |
| f1b_ood mbpp | 378 | 72.5% | 40.5% | 72.3% | 72.9% | 0.98 | 1.000 |
| f3_struct_ood he | 164 | 84.8% | 0% | 89.5% | 76.3% | 2.62 | 0.040 |
| f3_struct_ood mbpp | 378 | 70.1% | 0% | 79.0% | 44.3% | 4.69 | 5.4e-10 |
| vllm_f1c he | 164 | 86.0% | 0% | 83.7% | 90.0% | 0.60 | 0.352 |
| vllm_f1c mbpp | 378 | 72.2% | 0% | 70.9% | 75.7% | 0.79 | 0.370 |

Two honest observations:

- `f1b_ood` is the nothink confounder in action: ~40-44% empty CoT sits in the
  `<=1024` pool and passes at 75% (he) / 59% (mbpp), which *flattens or inverts*
  the contrast (OR 0.35 and 0.98). Its numbers should not be read as evidence
  about the window either way.
- The two `vllm_f1c` arms show **no decline at all** (OR 0.60 and 0.79, p > 0.35),
  even though they are the same checkpoint as `f1c_guard16` evaluated through a
  different harness with much shorter CoTs (median 556 / 380). The "long is bad"
  signal is therefore not stable across evaluations of the same model.

## 4. The sharp-step test at the boundary (the decisive negative)

If the 1,024 window were the mechanism, pass@1 should step down as CoT crosses
1,024, not slope smoothly. Comparing the 256 tokens just below against the 256
just above:

| arm | n below | pass below | n above | pass above | OR | Fisher p |
|---|---|---|---|---|---|---|
| f1c_guard16 he | 15 | 100.0% | 14 | 100.0% | 1.07 | 1.000 |
| f1c_guard16 mbpp | 53 | 88.7% | 72 | 90.3% | 0.84 | 0.776 |
| f3_struct_ood he | 23 | 82.6% | 20 | 75.0% | 1.54 | 0.711 |
| f3_struct_ood mbpp | 59 | 61.0% | 34 | 61.8% | 0.98 | 1.000 |
| vllm_f1c he | 14 | 100.0% | 9 | 100.0% | 1.53 | 1.000 |
| vllm_f1c mbpp | 36 | 86.1% | 28 | 96.4% | 0.31 | 0.219 |

With a ±128 band the picture is the same (e.g. `f1c_guard16 mbpp`: 91.7% below
vs 92.3% above, p = 1.000).

**No arm shows a step at 1,024.** The pass-rate decline in section 3 is a smooth
function of length, with the same slope on both sides of the window. That is what
"length is a difficulty proxy" looks like, and it is not what a hard working-memory
cliff looks like.

Note also that `n_cot_tokens` excludes the prompt, while the window covers the
whole sequence. `n_total - n_cot` is ~175 tokens (he) and ~70 (mbpp), so the CoT
that actually fits inside a 1,024-token window is closer to 850-950 tokens. If a
cliff existed it should be visible *before* 1,024; nothing there either.

## 5. Paired within-problem check (difficulty controlled directly)

Same `task_id`, one arm passes and another fails: is the failing attempt longer
than the passing one? Under a causal "long CoT is the problem" reading, yes.
Under "hard problems are long", it should be ~0 or even negative.

| pair | common | discordant | mean len(fail) - len(pass) | t | p |
|---|---|---|---|---|---|
| f1c_guard16 he vs f3_struct_ood he | 164 | 17 | **-1174.5** | -3.43 | 0.003 |
| f1c_guard16 mbpp vs f3_struct_ood mbpp | 378 | 46 | **-856.3** | -3.44 | 0.001 |
| f1c_guard16 he vs vllm_f1c he | 164 | 17 | **-2233.8** | -2.68 | 0.017 |
| f1c_guard16 mbpp vs vllm_f1c mbpp | 378 | 34 | **-1763.8** | -4.92 | 2.3e-05 |

Within the same problem, the **failing** attempt is systematically *shorter*,
not longer, by 850-2,200 CoT tokens. So the long-CoT/low-pass association in
section 3 is driven by which problems are hard, not by a long attempt damaging
itself. If anything, the shorter attempt is the one that got lost early.

## 6. Compression simulation: what fraction comes back inside 1,024?

Uniform compression of the *token count* of currently `>1024` problems (a
projection, not a measured accuracy: no per-token trace exists to replay).

### f1c_guard16 he (130 problems >1024)

| compression | moved inside / n>1024 | frac | pass@1 of moved pool | fails moved | pass@1 staying >1024 |
|---|---|---|---|---|---|
| 15% | 12 / 130 | 9.2% | 100.0% | 0 | 88.1% |
| **33%** | 35 / 130 | **26.9%** | 100.0% | 0 | 85.3% |
| **50%** | 69 / 130 | **53.1%** | 95.7% | 3 | 82.0% |

### f1c_guard16 mbpp (253 problems >1024)

| compression | moved inside / n>1024 | frac | pass@1 of moved pool | fails moved | pass@1 staying >1024 |
|---|---|---|---|---|---|
| 15% | 54 / 253 | 21.3% | 90.7% | 5 | 66.3% |
| **33%** | 114 / 253 | **45.1%** | 83.3% | 19 | 61.9% |
| **50%** | 173 / 253 | **68.4%** | 79.8% | 35 | 53.8% |

So the arithmetic part of the claim is right: 33% compression moves roughly a
quarter (HE) to nearly half (MBPP) of the `>1024` population inside the window,
and 50% moves over half to two thirds. But the *pool that moves* is mostly
already-passing problems (100% / 83.3% pass at 33%), so the number of *failing*
problems that could be rescued is 0 (HE) and 19 (MBPP) at 33%, 3 and 35 at 50%.
And since there is no cliff at 1,024 (section 4), the expected gain is the
ordinary gain from shorter generation, not a discrete "back in working memory"
bonus.

## 7. Sliding-window amnesia signal: repetition / n-gram loops

`loop_score` (repeated n-gram fraction, from the eval harness) is stored only in
the `vllm_ood_f1c` JSONLs. The `night1_ablations` JSONLs store no text, so n-gram
repetition cannot be recomputed for them: we report that instead of inventing a
proxy.

| arm | <=1024 median | >1024 median | MWU p | >1024 fail median (n) | >1024 pass median (n) | MWU p fail vs pass |
|---|---|---|---|---|---|---|
| vllm_f1c he | 0.000 | 0.061 | <1e-3 | 0.0496 (6) | 0.0670 (54) | 0.252 |
| vllm_f1c mbpp | 0.000 | 0.049 | <1e-3 | 0.0410 (25) | 0.0515 (78) | 0.030 |

Repetition does rise with length (`>1024` vs `<=1024`, p < 1e-3 in both). But
that is exactly what any n-gram metric does on longer text, and it is the wrong
comparison. The amnesia hypothesis predicts that **failing** long traces loop
more than **passing** long traces. They do not: on HumanEval+ the failing ones
are indistinguishable (0.050 vs 0.067, p = 0.25), and on MBPP+ they are
*significantly less* repetitive (0.041 vs 0.052, p = 0.03). No amnesia signature.

## 8. Verdict

- **Length correlates with errors**: yes, strongly and monotonically in
  `f1c_guard16` (100% -> 95.7% -> 85.4% -> 69.2% on HE; 95% -> 92% -> 80% -> 58%
  -> 46% on MBPP).
- **The 1,024 window is the mechanism**: not supported. No discontinuity at the
  boundary in any of the six clean arms, and within-problem the failing attempts
  are *shorter*, not longer.
- **Compression would bring 27%/45% of `>1024` problems inside at 33% and
  53%/68% at 50%**: arithmetically yes, but that moves mostly already-correct
  problems, and there is no cliff to fall back inside of.
- **Repetition as an amnesia fingerprint**: repetition grows with length, but
  failing long traces are not loopier than passing long traces.

The honest summary: the window hypothesis is currently **not falsified by
correlation but falsified as a cliff mechanism**. The cheapest alternative
explanation, difficulty driving length, survives the paired test the window
hypothesis fails.

## 9. Limitations

- Token counts only: no CoT text, so no per-token attribution, no exact
  "which reasoning fell out of the window at step k", and n-gram loops only
  where `loop_score` was precomputed.
- Single sample per problem per arm (pass@1, n=1): no pass@k, no variance
  estimate within a problem.
- The compression simulation is a token-count projection. Actual CoT
  compression usually costs accuracy on its own, which this cannot model.
- Attention over the prompt also consumes the window, so the effective CoT
  budget is ~850-950, not 1,024. That makes the sharp-step test slightly
  conservative in location, not in conclusion.
- `f1b_ood` is contaminated by ~40-44% empty CoT and is not evidence either way.

## 10. What would settle it

A direct, cheap experiment: take the `>2048`-token failing problems from
`f1c_guard16`, re-run with the same weights, and compare (a) full CoT,
(b) the CoT truncated to its first ~900 tokens, (c) the same length but with the
*early* reasoning replaced by a summary. If the window is the mechanism, keeping
early reasoning and dropping the middle should beat dropping the beginning at
equal length. The JSONL data already on disk cannot distinguish these.

## 11. Reproduce

```
python scripts/f3_sliding_window_autopsy.py          # Markdown tables
python scripts/f3_sliding_window_autopsy.py --json   # machine-readable dump
```

Script: [scripts/f3_sliding_window_autopsy.py](../../scripts/f3_sliding_window_autopsy.py)
