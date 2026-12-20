# F1b vs Base L2 — CoT autopsy (paired, 0-CU)

Date: 2026-12-15 · Sources (only): `results/eval_out/{f1b_a100_8k_q18_4k,base_l2_q18_4k}.{jsonl,json}`
Method: inline Python over the 4 files; per-problem join on `task_id` (18/18 matched).
Eval: temp 1.0, top_p 0.95, seed 42, `max_new_tokens=4096`, n_loops=2.

## 0. Load-bearing caveat — full CoT is NOT in these files

`cot_preview` is exactly 1000 chars for every non-empty row (Base 18×1000, F1b 16×1000) and 0 for empty CoT.
So all marker/repetition counts below describe only the **first ~1000 chars (~150 words)** of each CoT, not the
full ≤4096-token trace. Token/pass/truncation fields are complete; marker/loop claims beyond char 1000 are
**unobservable in this data** and must not be asserted.

Headline (JSON summaries, confirmed per-problem): pass@1 identical **7/18 = 0.3889** in both; per-problem
pass/fail concordant on **18/18** (7 pass both, 11 fail both). Truncation 0.6111 both; empty-CoT 0.0 Base vs 0.1111 F1b.

## 1. Per-problem table (all 18)

`ratio` = F1b CoT / Base CoT. Tokens = `n_total_tokens`; CoT = `n_cot_tokens`. Empty = `empty_cot` (Base/F1b).

| task_id | tier | Base pass | Base tok | Base CoT | F1b pass | F1b tok | F1b CoT | ratio | empty B/F |
|---|---|---|---|---|---|---|---|---|---|
| easy/digit_sum/0 | easy | T | 2226 | 2176 | T | 789 | 753 | 0.346 | F/F |
| easy/kth_char/0 | easy | T | 1848 | 1806 | T | 1100 | 1059 | 0.586 | F/F |
| easy/long_runs/0 | easy | T | 2504 | 2393 | T | 129 | 0 | 0.000 | F/T |
| easy/mod_sum/0 | easy | T | 2979 | 2929 | T | 50 | 0 | 0.000 | F/T |
| easy/pair_count/0 | easy | T | 2732 | 2657 | T | 1295 | 1219 | 0.459 | F/F |
| easy/sort_words/0 | easy | T | 2586 | 2554 | T | 1142 | 1109 | 0.434 | F/F |
| medium/digit_count/0 | medium | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| medium/avoid_patterns/0 | medium | T | 3637 | 3596 | T | 2365 | 2323 | 0.646 | F/F |
| medium/tree_spread/0 | medium | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| medium/group_values/0 | medium | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| medium/split_game/0 | medium | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| medium/distinct_subseq/0 | medium | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/min_cut_grid/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/monotone_fit/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/chase_game/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/rings/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/consecutive_runs/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |
| hard/k_overlap/0 | hard | F | 4096 | 4096 | F | 4096 | 4096 | 1.000 | F/F |

Tier means (CoT tokens): easy Base 2419.2 → F1b 690.0 (**−71.5%**, pass 6/6 both);
medium 4012.7 → 3800.5 (−5.3%, entirely the one passing case; pass 1/6 both);
hard 4096 → 4096 (0%, pass 0/6 both). Overall mean CoT 3509.3 → 2862.2 is driven by easy + `avoid_patterns`, not by hard.

## 2. What did F1b actually cut? (hesitation markers, preview head only)

Case-insensitive substring counts in `cot_preview`:

| marker | Base (18k chars) | F1b (16k chars) | Base /1k chars | F1b /1k chars |
|---|---|---|---|---|
| Wait | 1 | 2 | 0.06 | 0.13 |
| Actually | 1 | 2 | 0.06 | 0.13 |
| Let me double check | 0 | 0 | 0.00 | 0.00 |
| Hold on | 0 | 0 | 0.00 | 0.00 |
| Alternatively | 0 | 0 | 0.00 | 0.00 |
| **Requested sum** | **2** | **4** | **0.11** | **0.25** |
| (extra) maybe | 3 | 1 | 0.17 | 0.06 |
| (extra) double check / reconsider / hmm / let me think / let me verify / recheck / check again | 0 | 0 | 0.00 | 0.00 |

Per-problem requested-marker sum is 0 for 16/18 Base and 14/18 F1b previews (F1b: `easy/kth_char` 2, `medium/avoid_patterns` 1, `medium/tree_spread` 1; Base: `easy/long_runs` 1, `hard/rings` 1).

**Answer:** in the observable head, F1b cut **no** hesitation/self-doubt markers — they are essentially absent in
both models and, if anything, F1b's rate is higher (2 vs 4 on a smaller denominator, tiny counts). Repeated exact
lines in preview: **0 in both**. The real, measured cut is **total length on problems that terminate**: easy CoT
ratios 0.35–0.65 for the 4 non-empty cases, plus 2 empty (§3), and `avoid_patterns` 3596→2323. Whatever F1b removed
happens after char 1000 or by terminating earlier — this dataset cannot show it, and the paper must not claim a
"hesitation-marker reduction" from these files.

## 3. Spontaneous `nothink` (empty CoT): 2 easy problems, both correct

| task_id | F1b pass | F1b total tok | F1b CoT | Base pass | Base CoT |
|---|---|---|---|---|---|
| easy/long_runs/0 | **T** | 129 | 0 | T | 2393 |
| easy/mod_sum/0 | **T** | 50 | 0 | T | 2929 |

Yes — **2/2 got 100% right** (passed=True, not truncated). This is an existence proof that F1b can skip CoT on
easy problems without losing the answer (2/6 easy empty; 0/12 medium/hard empty). n=2: report as 2/6 easy, not as a general rate.

## 4. The 11 truncated medium/hard: loops or just >4096 tokens needed?

Truncated set is **identical** in both models: 5 medium (`digit_count`, `tree_spread`, `group_values`, `split_game`, `distinct_subseq`)
+ all 6 hard. All 11 fail in both, all pinned at 4096/4096 (ratio 1.000) — the cap hides any length effect there.

Repetition on the observable 1000-char head of those 11 (identical chars=11000 each):

| metric (preview head) | Base | F1b |
|---|---|---|
| mean unique-word ratio | 0.5726 | 0.5815 |
| mean dup 4-gram rate | 0.0229 | 0.0271 |
| total duplicate 4-grams (Σ(c−1)) | 39 | 45 |
| repeated exact lines | 0 | 0 |
| repeated exact sentences (Σ(c−1)) | 6 | 6 |
| requested markers (Wait/Actually/…) | 1 (Actually×1) | 1 (Actually×1) |
| maybe | 2 | 0 |

**Answer:** no evidence of looping in the head for either model — openings are problem restatement/algorithm
derivation, unique-word ratios ~0.57–0.58, zero repeated lines, and F1b ≈ Base on every repetition statistic
(F1b marginally *more* 4-gram duplication: 45 vs 39, driven by `consecutive_runs` 12 and `min_cut_grid` 10).
But this **cannot distinguish** "needs >4096 tokens" from "loops after char 1000", because the full trace was not
saved. The honest conclusion is: truncation at 4096 is shared and unchanged by F1b; loop-vs-budget is unresolved
until (a) full CoT is logged and (b) the same 11 are re-run at a larger cap (e.g. 8192) with identical seed/prompts.

## 5. Actionable takeaways — F1c GRPO and the paper (anti-benchmaxxing)

**For F1c GRPO reward design**

1. Reward length only **conditional on passing and not truncating** — at the 4096 ceiling (11/18 here) token
   penalties are uninformative and teach early-code-emission on hard problems. Penalize truncation explicitly;
   gate any efficiency bonus on `passed=True`.
2. Reinforce the observed good mode, guard the bad mode: bonus for correct empty/short CoT on easy (the 2 `nothink`
   successes), **no** length bonus for empty CoT on medium/hard unless it passes (collapse risk).
3. Curriculum by tier: tighten budget on easy, keep/raise budget on hard; or make budget tier-conditional.
   A single global length penalty will be gamed exactly where thinking is needed.
4. Fix observability first: save full CoT (or at least tail + rolling repeated-8-gram detector over the last
   window) in eval. A 1000-char head cannot supervise loop-breaking.

**For the paper (claims these files do / do not support)**

- Supported: "F1b preserves paired pass@1 (7/18, 18/18 concordant) while cutting easy CoT by 71.5% on average
  (2419→690; non-empty ratios 0.35–0.65) and spontaneously emitting empty CoT on 2/6 easy, both correct."
- Supported, narrow: the single non-truncated medium pass got 35.4% shorter (3596→2323 CoT), same result.
- **Not supported:** any hesitation-marker reduction (Base 2 vs F1b 4 in head — opposite sign, tiny n);
  any loop-cure claim on hard (truncation set and 4096 pinning unchanged); any hard-tier benefit (0/6 both).
- Anti-benchmaxxing reporting: always paired same-seed/same-cap tables; report pass at 4096 **and** at a larger
  cap for the truncated subset, tokens *conditional on pass*, truncation and empty-CoT rates by tier. Mean-token
  savings alone flatter the method because easy problems dominate the average.
- Required follow-up experiment (paired diagnostic, not a bigger headline number): re-run the 11 truncated
  problems at 8192 tokens in both models and log full CoT. That single run separates "needs more budget" from
  "stuck in a loop" — the question this autopsy cannot answer from a 1000-char preview.
