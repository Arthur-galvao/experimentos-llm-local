# Contamination Audit — HumanEval+ / MBPP+ vs local training sets (2026-12-16, 0-CU)

Paper Pending Item P4. Companion script: `scripts/audit_contamination_ood.py`
(stdlib `urllib.request` + `gzip` + `json` for the fetch path; no GPU, no
paid compute). Commands run from repo root:

```
python scripts/audit_contamination_ood.py --fetch-evalplus   # downloads + audits (run 1)
python scripts/audit_contamination_ood.py                    # cache auto-use rerun (run 2, identical numbers)
```

## Verdict

**CLEAN at every measured threshold — P4 closed.** Against the union of the
three Dory training sets (500 deduplicated problems): **0 exact normalized
matches, 0 shared 13-grams, and 0 pairs above 0.2 (or ≥ 0.3) containment or
Jaccard at either 8-gram or 13-gram level, for both HE+ (164) and MBPP+
(378).** Max 8-gram containment is 0.0405 (HE+) / 0.1667 (MBPP+), and every
top shared 8-gram is a bare numeric sequence (`1 2 3 4 5 6 7 8`,
`0 0 1 2 3 4 5 6`, …), not problem text. All 20 `entry_point` call/def hits
(11 HE+ + 9 MBPP+) were manually inspected and are coincidental generic
names/helpers in unrelated TACO tasks (detailed below) — no true leak.

This supersedes the previous "NOT ASSESSABLE locally" verdict in this file:
EvalPlus prompts are now fetched from the official releases, verified
(counts + task_ids), and cached under `data/evalplus_cache/`.

## OOD sources fetched and verified

| Suite | Official source | Downloaded | Rows | Verification |
|---|---|---|---|---|
| HE+ | `github.com/evalplus/humanevalplus_release` v0.1.10 `HumanEvalPlus.jsonl.gz` | 925,932 bytes → `data/evalplus_cache/HumanEvalPlus.jsonl.gz` | **164** | n=164 expected=164; task_ids match `results/eval_out/vllm_ood_f1c/he_plus.jsonl` (**164/164**) |
| MBPP+ | `github.com/evalplus/mbppplus_release` v0.2.0 `MbppPlus.jsonl.gz` | 336,032 bytes → `data/evalplus_cache/MbppPlus.jsonl.gz` | **378** | n=378 expected=378; task_ids match `results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl` (**378/378**) |

`--fetch-evalplus` fails loudly (raises) if the count or task-id set does not
match. Without the flag, the script auto-uses `data/evalplus_cache/` when
present (run 2 above reproduced run 1 exactly). Fallbacks unchanged: prompt
fields in the eval JSONLs → installed `evalplus` package → local HF cache.

## Methodology (identical to the custom-suite audit)

Source: `docs/status/CONTAMINATION_AUDIT_2026-12-16.md`; definitions also in
`lib/f1a.py` (`_ngrams`, `_overlap_checker`, `OVERLAP_THRESHOLD = 0.3`).

| Metric | Definition |
|---|---|
| Exact prompt match | Normalized equality: lowercase, non-alnum → space, collapse whitespace (`[a-z0-9]+` word tokens joined); checked against train `problem` and `user` texts, raw and header-stripped |
| 8-gram / 13-gram sharing | Word-shingle sets; inverted index over deduplicated train docs; distinct shared shingles, pairs sharing ≥ 1, max containment, max Jaccard |
| Containment | `shared / min(|train shingles|, |OOD shingles|)` (same as `lib/f1a._overlap_checker`) |
| Thresholds | Pairs with containment or Jaccard > 0.2 (custom-audit reporting threshold) and ≥ 0.3 (F1a pool-dedup threshold) |
| `entry_point` overlap | OOD entry point occurring as a call/def (`name(` / `def name(`) in any train prompt (`problem`/`user`) **or solution** (`answer` code); any-word hits reported secondarily |
| Header handling | Raw prompts primary; header-stripped variant also computed. Raw EvalPlus prompts carry none of the fixed instruction headers, so stripped == raw for both suites |

## Corpus facts

Train (all `taco/*`, stdin/stdout style):

| File | Rows |
|---|---|
| `data/f1a/short_cot_sft_339.jsonl` | 338 (file named "339"; contains 338 rows — pre-existing naming caveat, unchanged) |
| `data/f1a/problems_v2.jsonl` | 500 |
| `data/f3/f3_structural_noempty_260.jsonl` | 260 |

- Deduplicated union: **500 unique normalized problems**; plus **338
  deduplicated `user` texts** and **338 deduplicated solution (`answer`)
  texts** for the exact/entry-point checks. One 500-problem TACO-derived
  pool, three views of it.
- Denominators: 500 × 164 = **82,000** HE+ pairs; 500 × 378 = **189,000**
  MBPP+ pairs. Zero OOD items had empty 13-gram sets (short-prompt edge
  case does not arise: `ood_zero_shingles=0` at both n=8 and n=13).

## Results (exact measured numbers)

| Suite | n | task_id overlap | Exact normalized (raw / stripped) | Shared 13-grams (distinct) | Pairs ≥1 shared 13g | Max 13g cont. / Jac. | Shared 8g (distinct) | Pairs ≥1 shared 8g | Max 8g cont. / Jac. | Pairs >0.2 or ≥0.3 (cont./Jac., 8g & 13g) | `entry_point` call/def hits | any-word hits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE+ | 164 | **0** | **0 / 0** | **0** | **0/82,000** | **0.0000 / 0.0000** | 14 | 39/82,000 | 0.0405 / 0.0148 | **0 / 0** | 11 of 158 distinct | 25 |
| MBPP+ | 378 | **0** | **0 / 0** | **0** | **0/189,000** | **0.0000 / 0.0000** | 10 | 124/189,000 | 0.1667 / 0.0180 | **0 / 0** | 9 of 373 distinct | 25 |

Top shared 8-gram pairs (all numeric-sequence boilerplate):

- HE+: `HumanEval/116`–`taco/3450` cont=0.0405 jac=0.0148 shared=3
  (`2 3 4 5 6 6 5 4`); `HumanEval/21`–`taco/2078` cont=0.0339 shared=2;
  `HumanEval/107`–`taco/3610` cont=0.0306 shared=3 (`1 2 3 4 5 6 7 8`).
- MBPP+: `Mbpp/426`–`taco/6893` and –`taco/3542` cont=0.1667 shared=3
  (`1 2 3 4 5 6 7 8`); `Mbpp/635`–`taco/3306` cont=0.1667 shared=4
  (`0 0 1 2 3 4 5 6`); `Mbpp/743`–`taco/3542` cont=0.1176 shared=4. The
  0.1667 values come from tiny MBPP+ shingle sets (3–4 shared numeric
  8-grams out of a small min-set), not from shared problem text — Jaccard
  stays ≤ 0.0180.

## `entry_point` hits — inspected, all coincidental

Call/def hits (full lists; every context manually read):

- HE+ (11): `HumanEval/31 is_prime`–`taco/3665`, `HumanEval/34 unique`–
  `taco/5412`, `HumanEval/48 is_palindrome`–`taco/5702`,
  `HumanEval/53 add`–`taco/224`, `HumanEval/84 solve`–`taco/1887`,
  `HumanEval/85 add`–`taco/224`, `HumanEval/93 encode`–`taco/5643`,
  `HumanEval/106 f`–`taco/1739`, `HumanEval/127 intersection`–`taco/3160`,
  `HumanEval/131 digits`–`taco/4659`, `HumanEval/161 solve`–`taco/1887`.
- MBPP+ (9): `Mbpp/84 sequence`–`taco/4789`, `Mbpp/93 power`–`taco/1622`,
  `Mbpp/96 divisor`–`taco/4202`, `Mbpp/105 count`–`taco/4227`,
  `Mbpp/126 sum`–`taco/6555`, `Mbpp/292 find`–`taco/3253`,
  `Mbpp/555 difference`–`taco/3156`, `Mbpp/565 split`–`taco/4979`,
  `Mbpp/781 count_divisors`–`taco/6234`.

Classification — **no true leak in any of the 20**:

- Generic stdin-driver / method / builtin names: `def solve():` reading
  stdin (`taco/1887`), set `.add(i)` calls (`taco/224`, for HE+ `add`),
  builtin `sum(...)` / `s.count(...)` / `data.split()` calls (MBPP+ `sum`,
  `count`, `split`), a union-find `def find(x):` (`taco/3253`), and a local
  grid-index helper `def encode(i, j):` (`taco/5643`).
- Prose/math occurrences of the name with `(`: "the answer is unique (if it
  exists)" (`taco/5412`), "$f(x)$ and $f(y)$" (`taco/1739`), "near the
  intersection (1, 1)" (`taco/3160`), "consisting of digits (0, …, 9)"
  (`taco/4659`), "bad sequence (sorted by first elements)" (`taco/4789`),
  "2 to the nth power (n = 0, …)" (`taco/1622`), "greatest common divisor
  (GCD)" (`taco/4202`), a comment containing `difference (` (`taco/3156`),
  "wants to split (1 ≤ n ≤ 1000)" (`taco/4979`).
- Generic helper subroutines inside *different* tasks (the three nearest
  neighbours, still not leaks): a sieve-based `def is_prime(x):` inside a
  Dirichlet arithmetic-progression problem (`taco/3665`, vs HE+ `is_prime`
  primality test); a one-line `def is_palindrome(sub): return sub ==
  sub[::-1]` inside a longest-palindromic-substring problem (`taco/5702`,
  vs HE+ palindrome predicate); a `def count_divisors(n):` helper inside
  "smallest natural number whose divisor count is exactly N"
  (`taco/6234`, vs MBPP+ `count_divisors` parity check). Different problem
  statements, different I/O contracts — corroborated by 0 shared 13-grams
  and ≤ 0.1667 (numeric-only) 8-gram containment globally.

The 25+25 any-word hits are weaker still (common English/code words:
`longest`, `common`, `search`, `check`, `power`, …) and need no individual
listing; they are printed by the script on every run.

## Caveats

- `entry_point` name overlap alone is a weak contamination signal (generic
  names like `solve`, `add`, `f`, `sum` collide by construction); the
  verdict rests on exact + 13-gram/8-gram prompt-level metrics, with
  entry-point hits used only as a tripwire and then manually adjudicated
  above.
- Shared 8-grams are exclusively numeric sequences from examples/tests;
  no prose, signature docstring, or test-assertion text is shared at
  13-gram level anywhere in 271,000 pairs.
- Scope is the three current training files (500-problem pool). Any future
  training set added to `TRAIN_FILES` in the script gets the same audit on
  rerun; the cached EvalPlus files make reruns offline.
- Consistent with (but now independently of) the intended pool-selection
  dedup in `lib/f1a.py` (≥ 0.3 13-gram containment vs LCB v6, HE+, MBPP+,
  custom bench): whatever produced `problems_v2.jsonl`, the surviving pool
  measures clean against the official HE+/MBPP+ prompts.

## Paper citation line

> Prompt-level contamination audit of the 500-problem Dory training pool
> against the official HumanEval+ (164) and MBPP+ (378) prompts:
> 0 exact normalized matches, 0 shared 13-grams, max 8-gram containment
> 0.041 (HE+) / 0.167 (MBPP+, numeric sequences only), 0 pairs above 0.2
> containment/Jaccard; all `entry_point` name collisions are generic
> helpers in unrelated tasks.
