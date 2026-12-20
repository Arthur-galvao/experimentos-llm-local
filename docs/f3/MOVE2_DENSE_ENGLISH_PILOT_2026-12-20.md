# Move 2 pilot: Natural Ultra-Dense English CoT (no new tokens, no DSL)

Date: 2026-12-20 · CPU-only · 0 CU

## Blocker and source substitution

The `f1c_guard16_{he_plus,mbpp_plus}.jsonl` files contain only per-problem metadata
(`task_id`, `passed`, `n_cot_tokens`, `n_total_tokens`, `latency_s`, ...). They do **not**
contain the generated CoT text, and no CoT dump for that run exists anywhere in the repo
(the run was executed in Colab, `/content/f1c_merged`; only the metadata came back).
So the requested 12 HE+ + 12 MBPP+ `f1c_guard16` traces cannot be extracted or rewritten.

Proxy corpus used instead: the 24 traces come from `data/f1a/short_cot_sft_339.jsonl`
(passing Dory "efficient" CoTs on TACO problems, full text available), stratified by Dory
CoT length into 8 short / 8 medium / 8 long with fixed `seed=42` (task ids and exact
counts are in `data/f3/move2_pilot_24.jsonl`). For context, `f1c_guard16` means are
already much leaner: HE+ 2,044 CoT tokens, MBPP+ 1,697 (from the summary JSONs), versus
a 3,599.5-token median in this proxy corpus.

## Method

- Each original CoT was rewritten by hand into natural, lossless, ultra-dense
  engineering/math notation (equations, `⇒`, compact Python/math phrasing), preserving
  every deduction, algorithm step, invariant, complexity check and edge case.
- No artificial tokens, no DSL, no new vocabulary.
- Token counts are exact Dory counts via the local HF-cache `tokenizer.json`
  (`scripts/f3_move2_dense_english_pilot.py`, same lookup as `f3_tokenizer_audit.py`).
- 1,024-token fit = exact Dory token count ≤ 1,024 (Dory's sliding window).

## Results (exact Dory tokens)

| Slice | n | orig | dense | aggregate reduction | mean row reduction | median row reduction |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 24 | 97,032 | 6,341 | **93.47%** | **90.94%** | 92.43% |
| short | 8 | 12,939 | 1,840 | 85.78% | 84.66% | 85.44% |
| medium | 8 | 29,492 | 2,022 | 93.14% | 92.82% | 92.43% |
| long | 8 | 54,601 | 2,479 | 95.46% | 95.33% | 95.38% |
| HE+ (f1c_guard16) | — | — | — | N/A | N/A | N/A |
| MBPP+ (f1c_guard16) | — | — | — | N/A | N/A | N/A |

Sliding-window fit (≤1,024 Dory tokens):

| | before | after |
|---|---:|---:|
| rows fitting | 1/24 (4.2%) | 24/24 (100.0%) |

Empty `dense_cot` rows: **0**. Per-row minimum reduction: 73.73% (`taco/6124`,
963 → 253); maximum: 96.82% (`taco/1887`, 9,123 → 290).

## Two concrete before/after examples

`taco/6124` (short bucket, 963 → 253 tokens, −73.73%), original excerpt (first ~700 chars):

> The user wants a Python program that reads student data lines in format "s_i, w_i, h_i",
> computes BMI = weight / (height^2) presumably. BMI >= 25 output student ID in input order.
> Need to provide final answer in backticks with code only? ... We need solve. Let's reason
> specifics: Input lines like "1001,50.0,1.60". Weight real numbers, height real numbers.
> BMI formula standard likely BMI = weight / (height**2). Height in meters? Given hi 1.0 to
> 2.0, yes meters. Suspected obese if BMI >= 25. Output studen…

Dense version:

```
Task: stdin lines "s_i,w_i,h_i" → print s_i (input order) iff BMI=w/h² ≥ 25.
Parse: sys.stdin.buffer.read().splitlines(); skip blank; p=line.split(','); s=int(p[0]), w=float(p[1]), h=float(p[2]) (h∈[1,2] m, format guaranteed).
Select: bmi=w/(h*h); if bmi>=25.0: out.append(str(s)).
Emit: '\n'.join(out) (+'\n' if out else '') → one ID per line, nothing when none.
Sanity: 1004 w80 h1.70 → 80/2.89=27.68≥25 ✓; 1005 90/2.56=35.16 ✓; 50/2.56=19.53 ✗ → matches sample (1004,1005).
Complexity: O(#lines); O(#obese) space.
Final: single ```python code block only (requested format).
```

`taco/3656` (long bucket, 5,666 → 239 tokens, −95.78%), original excerpt:

> We need answer user asks produce final program only? ... We need solve math problem:
> coordinate line, start X integer, K moves each ±D. After K moves net displacement =
> a*D - b*D? Let number of positive moves p, negative moves n, p+n=K. Net displacement =
> (p-n)D = (2p-K)D = m D where m integer with |m| ≤ K same parity? Since p=(K+m)/2 must
> be integer 0..K => m integer sam…

Dense version:

```
Task: start X, exactly K moves of ±D; minimize |final|.
Net = X + tD, t=(#right−#left) ∈ [−K,K], t ≡ K (mod 2) (#right=(K+t)/2 integer), step 2 ⇒ t* = closest feasible t to −X/D.
Candidates suffice: t=±K (boundary if ideal outside) and 5 integers around q=⌊−X/D⌋ (nearest parity candidate included); evaluate all valid, take min |X+tD|.
Complexity O(1) time/memory; Python ints (X,K,D≤1e15).
Checks: X6 K2 D4: t∈{−2,0,2} → |−2|,6,14 → 2 ✓; X0 K1 D5 → t=±1 → 5 ✓; X0 K2 D5 → t=0 → 0 ✓.
Input: read().split() → X,K,D; empty → return.
Final: single ```python code block only.
```

## Honest verdict

**Does Move 2 reach ≥33% on top of F1c + Think-Guard 16?** Not established by this pilot:
the champion's per-trace CoT text was never persisted, so it cannot be measured directly
here. On the available Dory-CoT proxy, natural dense rewriting is far past the target:
90.94% mean row reduction (worst row 73.73%, every row > 33%), and 24/24 rows fit the
1,024-token window versus 1/24 before.

Caveats that keep this from being the champion-level answer:

- Proxy traces are pre-GRPO F1a CoTs (very verbose); `f1c_guard16` is already ~2× leaner
  (HE+ mean 2,044 vs this corpus' 3,599.5 median). Expect a smaller relative gain there,
  though 33% remains plausible.
- The rewrites were made by me (frontier-level rewriter), not by the 4B Dory model. This
  measures an upper bound on compressibility, not quality the model can actually generate.
- Losslessness is by construction (all steps/invariants/edge cases kept), but there is no
  automated semantic check; the real test is downstream pass@1 when the model reasons from
  the dense CoT.

Strengths vs Move 1 (CoT-BPE / DSL): no new tokens or grammar to learn, fully in the
pretrained distribution, human-readable, and likely better OOD generalization. Limits:
manual rewriting does not scale, quality is rewriter-dependent, and the measured 93% is an
optimistic upper bound (Move 1's F3 structural example compressed 3,147 → 1,745 = 44.5% on
the same kind of data).

Artifacts: `data/f3/move2_pilot_24.jsonl`, `scripts/f3_move2_dense_english_pilot.py`,
this report. No other files touched.
