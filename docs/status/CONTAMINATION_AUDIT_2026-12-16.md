# Contamination & Anti-Benchmaxxing Audit — 2026-12-16 (0-CU, local only)

Scope: train (`data/f1a/short_cot_sft_339.jsonl`, `problems_v2_grpo_sweetspot.jsonl`,
`problems_v2.jsonl`) vs OOD `lib.custom_bench.build_custom_suite("quick")` (126) and
`("full")` (504; quick is exactly `full[:126]` by task_id). Method: normalized exact
match (lowercase, non-alnum→space, collapse ws) + word shingle Jaccard/containment
via inverted index, raw prompts and with the fixed OOD header stripped. No network/GPU.

## Corpus facts

- Train rows: 338 + 40 + 500 = 878; **500 unique normalized prompts**. The 40 sweetspot
  rows are a strict subset of the 500; SFT `problem` texts are a subset of the 500
  (338/338 task_ids in v2). I.e. one 500-problem TACO-derived pool, not 878 distinct tasks.
- SFT `user` = `### Question:` + problem + stdin/stdout instructions; checking the
  `problem` field and the `user` field both give 0 exact OOD hits (below).
- OOD: boilerplate header `Solve the following programming problem in Python 3.
  Implement the function with exactly the given signature...` precedes every prompt;
  478/504 stripped prompts unique (same-family instances can share prompt text but
  differ in `cases`/params — parametric variants, not train leakage).

## Contamination results (train prompts vs OOD prompts)

| Suite | Exact normalized | >0.2 Jaccard | >0.2 containment |
|---|---|---|---|
| quick (126), stripped | 0 | 0 (8g and 13g) | 0 (8g and 13g) |
| full (504), raw | 0 | 0 (8g and 13g) | 0 (8g and 13g) |
| full (504), stripped | 0 | 0 (8g and 13g) | 0 (8g and 13g) |

- 8-gram, full/stripped: only **28/252000 pairs share ≥1 shingle**; max containment
  **0.0108**, max Jaccard **0.0019**. 13-gram: **0 shared shingles** (max = 0.0000).
- Top-3 pairs are the same train doc (`taco/3234`, circle-track barriers problem)
  against `hard/rings/{6,4,3}` (quick) / `{27,25,23}` (full), sharing exactly **1**
  8-gram: the generic math phrase *"one can be obtained from the other by"*. Different
  problems (barriers on a track vs counting bead-ring colorings) — a coincidental
  English collocation, not boilerplate instructions and not leakage.
- Function-signature check: **0 of 17** OOD `entry_point`s appear as a call/def in any
  train prompt (train pool is stdin/stdout style; OOD is function style). Task-id
  namespaces are disjoint (`taco/*` vs `easy|medium|hard/*`).
- HE+/MBPP+: **not assessable locally** — no prompt caches on disk and `evalplus` is
  not installed (only result-cache rows with `item_id`, no prompts, in `eval_cache/`).
  No download was attempted (0-CU/offline constraint). Treat HE+/MBPP+ contamination
  as *unknown*, not clean, until run against the real EvalPlus item sets.

## Anti-benchmaxxing check (`results/eval_out/f1b_a100_8k_q18_4k.jsonl`, `f1c_s10_q18_4k.jsonl`)

Both files: n=18 (6 easy / 6 medium / 6 hard, instance 0 of each family), identical
pass pattern **7/18** (easy 6/6, medium 1/6, hard 0/6), 0 discordant tasks.

- No degenerate passes in recorded fields: `passed & error_type` = 0, `passed &
  truncated` = 0 in both files. All 11 failures per file are `EmptyCode` at exactly
  4096 tokens (budget-truncated, no code emitted) — the opposite of broken-code-passing.
- Empty-CoT passes exist and are legitimate-looking: f1b 2 (easy, 50–129 total tok),
  f1c 6 (all easy, 33–124 total tok). Direct answers to trivial parametric tasks are
  plausible; nothing recorded contradicts them.
- No test-cheating text: `cot_preview` contains 0× `assert`, 0× `test`; ```` ```python ````
  appears in 16/18 (f1b) and 12/18 (f1c) previews as formatting talk. Previews are
  mostly a shared prompt-echo opening ("We need answer user asks solve…"), max pairwise
  8-gram Jaccard 0.088 (f1b) / 0.208 (f1c, one passed vs one truncated-failed row) —
  model boilerplate, not identical solution templates.
- **Limit:** these files store no generated code (`answer_text` absent; only a
  1000-char `cot_preview`, empty when CoT is empty). Hardcoded-answer / template
  cheating therefore **cannot be excluded from these artifacts alone**; verdict below
  covers only what is recorded. Re-audit needs the eval cache rows with full text.

## Verdict

- **Custom-suite contamination: none found.** 0 exact matches, 0 pairs above 0.2
  Jaccard/containment at 8- or 13-grams, and the single shared 8-gram is a generic
  phrase across unrelated problems. Train and OOD suites are cleanly disjoint in
  source (TACO stdin/stdout vs synthetic function tasks), style, and signatures.
- **Benchmaxxing: no evidence in recorded fields** for f1b/f1c (no empty/broken code
  passing, no truncated passes, no cheating markers); code-level cheating is
  unverifiable from these two files because generated code was not saved.
- **Open item:** HE+/MBPP+ contamination remains unchecked (no local prompts).
  Recommendation: run this same script against EvalPlus items when a cache/network
  is available, and persist `answer_text` in future eval outputs.
