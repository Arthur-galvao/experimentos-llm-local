# F3 Tokenizer Audit — Dory exact token costs (2026-12-16)

Phase F3 Step 1 (CPU-only, 0 CU). All numbers below are measured with Dory's real tokenizer; nothing is estimated from another tokenizer. Reproduce: `python scripts/f3_tokenizer_audit.py`.

## Provenance

- Tokenizer repo: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` — source: HF cache (C:\Users\Arthur\.cache\huggingface\hub\models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16\snapshots\ee517dd388a9b348890ae1e00dacc5eb4d0c750d\tokenizer.json).
- `tokenizer.json` size: 17,077,484 bytes; vocab size: 131,072.
- `tokenizer_config.json` (relevant keys): `{"add_bos_token": false, "add_eos_token": false, "model_max_length": 262144, "tokenizer_class": "PreTrainedTokenizerFast"}`.
- Data: `data/f1a/short_cot_sft_339.jsonl` — 338 traces.
- **Important data fact:** the `cot` field in this file contains the think *content* with `<think>`/`</think>` tags already stripped (0/338 rows contain the tags). The audit therefore measures the full `cot` field as the think content (and extracts between tags if ever present).
- Empty think blocks: **78/338** (stored `empty_cot` flag agrees where present). All distribution stats below are over all 338 rows unless marked 'non-empty'.
- Counting rule: `len(tok.encode(s, add_special_tokens=False).ids)` for candidate strings; `encode_batch(..., add_special_tokens=False)` for whole think blocks. Standalone candidate costs are *context-free* (no leading space) unless stated — in-context BPE costs can differ by ±1 token at boundaries, so the savings estimator (§6) re-tokenizes full transformed texts.

## 1. Token distribution of think content (Dory exact)

| stat | tokens |
|---|---|
| min | 0 |
| p10 | 0.0 |
| p25 | 1,260.0 |
| median | 2,677.0 |
| mean | 3,069.1 |
| p75 | 4,907.0 |
| p90 | 6,422.9 |
| p95 | 7,051.1 |
| p99 | 8,291.7 |
| max | 11895 |
| **total (all 338)** | **1,037,365** |
| mean (non-empty, 260 traces) | 3,989.9 |
| median (non-empty) | 3,599.5 |
| total (non-empty) | 1,037,365 |

Histogram (think-token buckets over all 338 rows):

| bucket | traces | share |
|---|---|---|
| 0 (empty) | 78 | 23.1% |
| 1–500 | 0 | 0.0% |
| 501–1,000 | 4 | 1.2% |
| 1,001–2,000 | 41 | 12.1% |
| 2,001–3,000 | 56 | 16.6% |
| 3,001–4,000 | 41 | 12.1% |
| 4,001–6,000 | 66 | 19.5% |
| 6,001–8,000 | 48 | 14.2% |
| 8,001+ | 4 | 1.2% |

Validation vs stored `n_cot_tokens` field: Pearson r = 1.0000, mean |Δ| = 0.1 tokens/trace — the stored field was evidently computed with the same Dory tokenizer; this audit recomputes counts independently and does not use the field.

## 2. Verbose phrases / hesitation / transitions — top 100 by occurrence

Curated candidate set: 149 phrases. Occurrences are case-insensitive, word-boundary matched, counted independently per phrase (gross share therefore double-counts overlaps such as `we need to` ⊃ `need to`). The **greedy non-overlapping** share (longest-phrase-first) is the de-duplicated estimate.

- Gross occurrences (all candidates): **14,111**; gross token share ≈ **26,018 / 1,037,365 = 2.51%** (standalone phrase costs × occurrences; upper bound).
- Greedy non-overlapping: **13,651** accepted matches ≈ **25,119 tokens = 2.42%** of all think tokens (de-duplicated estimate).

| rank | phrase | occurrences | traces | tok/phrase | gross tokens | gross share % |
|---|---|---|---|---|---|---|
| 1 | let's | 1,763 | 256 | 2 | 3,526 | 0.340 |
| 2 | for each | 1,482 | 220 | 2 | 2,964 | 0.286 |
| 3 | we can | 1,229 | 238 | 2 | 2,458 | 0.237 |
| 4 | we need | 1,112 | 252 | 2 | 2,224 | 0.214 |
| 5 | where | 781 | 200 | 1 | 781 | 0.075 |
| 6 | actually | 740 | 220 | 2 | 1,480 | 0.143 |
| 7 | okay | 509 | 174 | 2 | 1,018 | 0.098 |
| 8 | cannot | 459 | 141 | 1 | 459 | 0.044 |
| 9 | ensure that | 415 | 236 | 2 | 830 | 0.080 |
| 10 | we should | 405 | 229 | 2 | 810 | 0.078 |
| 11 | returns | 384 | 134 | 1 | 384 | 0.037 |
| 12 | consider | 382 | 204 | 1 | 382 | 0.037 |
| 13 | wait | 371 | 155 | 1 | 371 | 0.036 |
| 14 | such that | 273 | 122 | 2 | 546 | 0.053 |
| 15 | for all | 254 | 118 | 2 | 508 | 0.049 |
| 16 | if we | 238 | 109 | 2 | 476 | 0.046 |
| 17 | thus | 214 | 112 | 1 | 214 | 0.021 |
| 18 | need to | 198 | 64 | 2 | 396 | 0.038 |
| 19 | greedy | 197 | 37 | 2 | 394 | 0.038 |
| 20 | recursion | 176 | 48 | 2 | 352 | 0.034 |
| 21 | hmm | 143 | 69 | 2 | 286 | 0.028 |
| 22 | if there | 135 | 84 | 2 | 270 | 0.026 |
| 23 | edge cases | 117 | 112 | 2 | 234 | 0.023 |
| 24 | let me | 112 | 37 | 2 | 224 | 0.022 |
| 25 | check if | 103 | 86 | 2 | 206 | 0.020 |
| 26 | binary search | 98 | 19 | 2 | 196 | 0.019 |
| 27 | the algorithm | 91 | 71 | 2 | 182 | 0.018 |
| 28 | we must | 86 | 72 | 2 | 172 | 0.017 |
| 29 | brute force | 83 | 53 | 3 | 249 | 0.024 |
| 30 | we need to | 81 | 38 | 3 | 243 | 0.023 |
| 31 | e.g. | 79 | 56 | 3 | 237 | 0.023 |
| 32 | let's verify | 75 | 64 | 3 | 225 | 0.022 |
| 33 | for every | 63 | 41 | 2 | 126 | 0.012 |
| 34 | initialize | 62 | 40 | 1 | 62 | 0.006 |
| 35 | only if | 60 | 46 | 2 | 120 | 0.012 |
| 36 | recursive | 60 | 20 | 2 | 120 | 0.012 |
| 37 | do not | 54 | 45 | 2 | 108 | 0.010 |
| 38 | initially | 54 | 32 | 2 | 108 | 0.010 |
| 39 | test case | 51 | 23 | 2 | 102 | 0.010 |
| 40 | however | 47 | 34 | 2 | 94 | 0.009 |
| 41 | test cases | 41 | 26 | 2 | 82 | 0.008 |
| 42 | since we | 38 | 29 | 2 | 76 | 0.007 |
| 43 | all elements | 37 | 18 | 2 | 74 | 0.007 |
| 44 | make sure | 35 | 34 | 2 | 70 | 0.007 |
| 45 | assuming | 34 | 28 | 1 | 34 | 0.003 |
| 46 | let's think | 34 | 31 | 3 | 102 | 0.010 |
| 47 | can't | 33 | 26 | 2 | 66 | 0.006 |
| 48 | if the | 32 | 24 | 2 | 64 | 0.006 |
| 49 | first, | 29 | 22 | 2 | 58 | 0.006 |
| 50 | let's check | 28 | 24 | 3 | 84 | 0.008 |
| 51 | won't | 28 | 23 | 2 | 56 | 0.005 |
| 52 | does not | 27 | 19 | 2 | 54 | 0.005 |
| 53 | double-check | 26 | 26 | 2 | 52 | 0.005 |
| 54 | each element | 26 | 13 | 2 | 52 | 0.005 |
| 55 | so we | 24 | 16 | 2 | 48 | 0.005 |
| 56 | so that | 21 | 16 | 2 | 42 | 0.004 |
| 57 | so the | 21 | 18 | 2 | 42 | 0.004 |
| 58 | let's consider | 19 | 18 | 3 | 57 | 0.005 |
| 59 | think about | 18 | 15 | 2 | 36 | 0.003 |
| 60 | iterate over | 17 | 14 | 2 | 34 | 0.003 |
| 61 | for example | 16 | 10 | 2 | 32 | 0.003 |
| 62 | therefore | 16 | 13 | 2 | 32 | 0.003 |
| 63 | but note | 15 | 13 | 2 | 30 | 0.003 |
| 64 | dynamic programming | 14 | 11 | 2 | 28 | 0.003 |
| 65 | we could | 13 | 10 | 2 | 26 | 0.003 |
| 66 | hence | 12 | 10 | 2 | 24 | 0.002 |
| 67 | ok, | 12 | 9 | 2 | 24 | 0.002 |
| 68 | step by step | 12 | 5 | 3 | 36 | 0.003 |
| 69 | we need to find | 12 | 10 | 4 | 48 | 0.005 |
| 70 | what if | 11 | 11 | 2 | 22 | 0.002 |
| 71 | for each element | 10 | 3 | 3 | 30 | 0.003 |
| 72 | that means | 10 | 9 | 2 | 20 | 0.002 |
| 73 | because we | 9 | 9 | 2 | 18 | 0.002 |
| 74 | edge case | 9 | 9 | 2 | 18 | 0.002 |
| 75 | this means | 9 | 9 | 2 | 18 | 0.002 |
| 76 | when we | 9 | 6 | 2 | 18 | 0.002 |
| 77 | iterating over | 8 | 6 | 3 | 24 | 0.002 |
| 78 | second, | 8 | 4 | 2 | 16 | 0.002 |
| 79 | two pointers | 8 | 6 | 2 | 16 | 0.002 |
| 80 | we want to | 8 | 7 | 3 | 24 | 0.002 |
| 81 | consider the | 7 | 6 | 2 | 14 | 0.001 |
| 82 | we can think | 6 | 5 | 3 | 18 | 0.002 |
| 83 | consider a | 5 | 5 | 2 | 10 | 0.001 |
| 84 | note that | 5 | 4 | 2 | 10 | 0.001 |
| 85 | then we | 5 | 4 | 2 | 10 | 0.001 |
| 86 | we get | 5 | 5 | 2 | 10 | 0.001 |
| 87 | alternative approach | 4 | 4 | 3 | 12 | 0.001 |
| 88 | key insight | 4 | 4 | 2 | 8 | 0.001 |
| 89 | the elements | 4 | 3 | 2 | 8 | 0.001 |
| 90 | this gives | 4 | 4 | 2 | 8 | 0.001 |
| 91 | we will | 4 | 4 | 2 | 8 | 0.001 |
| 92 | in time | 3 | 2 | 2 | 6 | 0.001 |
| 93 | wait, | 3 | 3 | 2 | 6 | 0.001 |
| 94 | we have to | 3 | 3 | 3 | 9 | 0.001 |
| 95 | assume that | 2 | 2 | 3 | 6 | 0.001 |
| 96 | for instance | 2 | 1 | 2 | 4 | 0.000 |
| 97 | given that | 2 | 1 | 2 | 4 | 0.000 |
| 98 | go through | 2 | 2 | 2 | 4 | 0.000 |
| 99 | in this case | 2 | 2 | 3 | 6 | 0.001 |
| 100 | algorithm is | 1 | 1 | 2 | 2 | 0.000 |

### Data-driven check: most frequent word n-grams in the CoTs (2–4 words, lowercased)

| n-gram | occurrences |
|---|---|
| code within | 1,743 |
| code block | 1,741 |
| a b | 1,728 |
| should be | 1,489 |
| for each | 1,482 |
| sys stdin | 1,417 |
| up to | 1,399 |
| within delimiters | 1,238 |
| with backticks | 1,230 |
| we can | 1,229 |
| final answer | 1,207 |
| a i | 1,203 |
| in range | 1,159 |
| delimiters as | 1,149 |
| need ensure | 1,144 |
| format with | 1,142 |
| final should | 1,135 |
| code within delimiters | 1,116 |
| we need | 1,112 |
| within delimiters as | 1,100 |
| provided format | 1,098 |
| provided format with | 1,089 |
| format with backticks | 1,079 |
| your code | 1,062 |
| answer use | 1,061 |
| stdin buffer | 1,059 |
| sys stdin buffer | 1,059 |
| read split | 1,058 |
| provided format with backticks | 1,040 |
| python program | 1,039 |

## 3. Token-cost comparison — 48 concepts × 4 candidate forms (Dory exact, standalone)

Cheapest form(s) listed in the 'cheapest' column. Recommendation tie-break (token ties only): telegraphic > ASCII/math > CJK > verbose (readability/reverse-mapping stability); a strictly cheaper form always wins regardless of tie-break order.

| concept | verbose (tok) | telegraphic (tok) | ASCII/math (tok) | CJK (tok) | cheapest | recommended |
|---|---|---|---|---|---|---|
| for each element | for each element (3) | each (1) | ∀∈ (4) | 每 (1) | telegraphic, CJK | telegraphic = `each` |
| time complexity | time complexity (2) | O() (2) | O(n) (3) | 复杂度 (3) | verbose, telegraphic | telegraphic = `O()` |
| space complexity | space complexity (2) | mem (1) | O(1) (4) | 空间复杂度 (5) | telegraphic | telegraphic = `mem` |
| if and only if | if and only if (4) | iff (1) | <=> (2) | 若且唯若 (4) | telegraphic | telegraphic = `iff` |
| therefore | therefore (2) | so (1) | => (1) | 所以 (1) | telegraphic, ascii/math, CJK | telegraphic = `so` |
| because (causal arrow) | because (1) | bec (1) | -> (1) | 因为 (1) | verbose, telegraphic, ascii/math, CJK | telegraphic = `bec` |
| check edge case | check edge case (3) | edge: (2) | chk edge (2) | 检查边界 (5) | telegraphic, ascii/math | telegraphic = `edge:` |
| initialize | initialize (1) | init (1) | :=0 (2) | 初始化 (3) | verbose, telegraphic | telegraphic = `init` |
| return | return (1) | ret (1) | ->> (2) | 返回 (1) | verbose, telegraphic, CJK | telegraphic = `ret` |
| iterate over | iterate over (2) | loop (1) | for: (2) | 遍历 (2) | telegraphic | telegraphic = `loop` |
| for all | for all (2) | all (1) | ∀ (2) | 对所有 (2) | telegraphic | telegraphic = `all` |
| there exists | there exists (2) | ex (1) | ∃ (2) | 存在 (1) | telegraphic, CJK | telegraphic = `ex` |
| not equal | not equal (2) | ne (1) | != (1) | 不等 (2) | telegraphic, ascii/math | telegraphic = `ne` |
| less than or equal | less than or equal (4) | le (1) | <= (1) | 小于等于 (4) | telegraphic, ascii/math | telegraphic = `le` |
| greater than or equal | greater than or equal (4) | ge (1) | >= (1) | 大于等于 (4) | telegraphic, ascii/math | telegraphic = `ge` |
| implies | implies (1) | imp (1) | => (1) | 蕴含 (4) | verbose, telegraphic, ascii/math | telegraphic = `imp` |
| equivalent | equivalent (1) | equiv (1) | <=> (2) | 等价 (2) | verbose, telegraphic | telegraphic = `equiv` |
| logical and | and (1) | & (1) | ∧ (2) | 且 (1) | verbose, telegraphic, CJK | telegraphic = `&` |
| logical or | or (1) | \| (1) | ∨ (2) | 或 (1) | verbose, telegraphic, CJK | telegraphic = `\|` |
| logical not | not (1) | ! (1) | ¬ (2) | 非 (1) | verbose, telegraphic, CJK | telegraphic = `!` |
| empty case | empty case (2) | empty (1) | ∅ (2) | 空情况 (2) | telegraphic | telegraphic = `empty` |
| base case | base case (2) | base: (2) | base (1) | 基础情形 (5) | ascii/math | ascii/math = `base` |
| sort ascending | sort ascending (2) | sort↑ (4) | sort_asc (3) | 升序排序 (4) | verbose | verbose = `sort ascending` |
| deduplicate | deduplicate (3) | dedup (2) | uniq (2) | 去重 (2) | telegraphic, ascii/math, CJK | telegraphic = `dedup` |
| loop invariant | loop invariant (2) | INV: (3) | inv (1) | 不变量 (3) | ascii/math | ascii/math = `inv` |
| specification | specification (2) | SPEC: (3) | spec (1) | 规格说明 (3) | ascii/math | ascii/math = `spec` |
| algorithm | algorithm (1) | ALGO: (3) | algo (2) | 算法 (2) | verbose | verbose = `algorithm` |
| verify step | verify (1) | CHK: (3) | chk (1) | 验证 (2) | verbose, ascii/math | ascii/math = `chk` |
| for example | for example (2) | e.g. (3) | ex: (2) | 例如 (1) | CJK | CJK = `例如` |
| however | however (2) | but (1) | ; (1) | 然而 (1) | telegraphic, ascii/math, CJK | telegraphic = `but` |
| actually | actually (2) | act (1) | := (1) | 其实 (1) | telegraphic, ascii/math, CJK | telegraphic = `act` |
| wait / reconsider | wait (1) | ? (1) | ?? (1) | 等一下 (2) | verbose, telegraphic, ascii/math | telegraphic = `?` |
| notice that | notice that (2) | note: (2) | note (1) | 注意 (1) | ascii/math, CJK | ascii/math = `note` |
| check whether | check if (2) | if? (2) | if: (2) | 检查是否 (5) | verbose, telegraphic, ascii/math | telegraphic = `if?` |
| we need to | we need to (3) | need: (2) | must (1) | 需要 (1) | ascii/math, CJK | ascii/math = `must` |
| we can use | we can use (3) | use: (2) | use (1) | 使用 (1) | ascii/math, CJK | ascii/math = `use` |
| let us consider | let us consider (3) | let: (2) | given: (2) | 考虑 (2) | telegraphic, ascii/math, CJK | telegraphic = `let:` |
| solution | solution (1) | ans: (2) | ans (1) | 答案 (1) | verbose, ascii/math, CJK | ascii/math = `ans` |
| input | input (1) | inp (1) | in: (2) | 输入 (1) | verbose, telegraphic, CJK | telegraphic = `inp` |
| output | output (1) | out (1) | out: (2) | 输出 (2) | verbose, telegraphic | telegraphic = `out` |
| constraint | constraint (1) | constr (2) | <= (1) | 约束 (2) | verbose, ascii/math | ascii/math = `<=` |
| proof | proof (1) | pf (1) | QED (2) | 证明 (1) | verbose, telegraphic, CJK | telegraphic = `pf` |
| by contradiction | by contradiction (2) | contra (1) | ⊥ (3) | 反证 (2) | telegraphic | telegraphic = `contra` |
| modulo | modulo (2) | mod (1) | % (1) | 取模 (2) | telegraphic, ascii/math | telegraphic = `mod` |
| sum over all | sum over all (3) | Σ (1) | sum (1) | 求和 (2) | telegraphic, ascii/math | telegraphic = `Σ` |
| product over all | product over all (3) | Π (1) | prod (1) | 连乘 (3) | telegraphic, ascii/math | telegraphic = `Π` |
| in the set | in the set (3) | ∈set (3) | ∈ (2) | 属于 (2) | ascii/math, CJK | ascii/math = `∈` |
| edge cases (plural) | edge cases (2) | edges: (2) | edge (1) | 边界情况 (3) | ascii/math | ascii/math = `edge` |

## 4. DSL block-marker costs (standalone / leading-space / leading-newline)

DSL markers appear at line starts, so ranking uses the **newline-context** cost; ties broken by candidate-list order (uppercase+colon preferred for readability).

| block | candidate | standalone | ' '+form | '\n'+form |
|---|---|---|---|---|
| SPEC | `SPEC:` | 3 | 3 | 4 |
| SPEC | `SPEC ` | 3 | 3 | 4 |
| SPEC | `spec:` **← chosen** | 2 | 2 | 3 |
| SPEC | `#SPEC` | 3 | 3 | 4 |
| SPEC | `SPEC>` | 3 | 3 | 4 |
| SPEC | `[SPEC]` | 4 | 4 | 5 |
| GOAL | `GOAL:` | 3 | 3 | 4 |
| GOAL | `GOAL ` | 3 | 3 | 4 |
| GOAL | `goal:` **← chosen** | 2 | 2 | 3 |
| GOAL | `#GOAL` | 3 | 3 | 4 |
| GOAL | `GOAL>` | 3 | 3 | 4 |
| GOAL | `[GOAL]` | 4 | 4 | 5 |
| INV | `INV:` | 3 | 3 | 4 |
| INV | `INV ` | 3 | 3 | 4 |
| INV | `inv:` **← chosen** | 2 | 2 | 3 |
| INV | `#INV` | 3 | 3 | 4 |
| INV | `INV>` | 3 | 3 | 4 |
| INV | `[INV]` | 4 | 4 | 5 |
| ALGO | `ALGO:` **← chosen** | 3 | 3 | 4 |
| ALGO | `ALGO ` | 3 | 3 | 4 |
| ALGO | `algo:` | 3 | 2 | 4 |
| ALGO | `#ALGO` | 3 | 3 | 4 |
| ALGO | `ALGO>` | 3 | 3 | 4 |
| ALGO | `[ALGO]` | 4 | 4 | 5 |
| EDGE | `EDGE:` | 3 | 3 | 4 |
| EDGE | `EDGE ` | 3 | 3 | 4 |
| EDGE | `edge:` **← chosen** | 2 | 2 | 3 |
| EDGE | `#EDGE` | 3 | 3 | 4 |
| EDGE | `EDGE>` | 3 | 3 | 4 |
| EDGE | `[EDGE]` | 4 | 4 | 5 |
| CHK | `CHK:` | 3 | 3 | 4 |
| CHK | `CHK ` | 3 | 3 | 4 |
| CHK | `chk:` **← chosen** | 2 | 2 | 3 |
| CHK | `#CHK` | 3 | 3 | 4 |
| CHK | `CHK>` | 3 | 3 | 4 |
| CHK | `[CHK]` | 4 | 4 | 5 |
| STEP | `STEP:` | 3 | 3 | 4 |
| STEP | `STEP ` | 3 | 3 | 4 |
| STEP | `step:` **← chosen** | 2 | 2 | 3 |
| STEP | `#STEP` | 3 | 3 | 4 |
| STEP | `STEP>` | 3 | 3 | 4 |
| CASE | `CASE:` **← chosen** | 2 | 2 | 3 |
| CASE | `CASE ` | 2 | 2 | 3 |
| CASE | `case:` | 2 | 2 | 3 |
| CASE | `#CASE` | 2 | 2 | 3 |
| CASE | `CASE>` | 2 | 2 | 3 |

Chosen markers (newline-context cheapest): SPEC=`spec:` (3 tok), GOAL=`goal:` (3 tok), INV=`inv:` (3 tok), ALGO=`ALGO:` (4 tok), EDGE=`edge:` (3 tok), CHK=`chk:` (3 tok), STEP=`step:` (3 tok), CASE=`CASE:` (3 tok).

## 5. What the tokenizer data says (interpretation)

- Form wins (ties counted for each tied form): ASCII/math cheapest-or-tied in 27/48 concepts, telegraphic in 34/48, CJK in 20/48. Empirically: most single-concept wins are 1-token in *some* form; the differentiator is which form — measured per concept in §3, not assumed.
- Multi-token Unicode/math forms exist despite looking 'symbolic' (e.g. `∀∈`=4 tok, `∀`=2 tok, `∃`=2 tok, `∧`=2 tok, `∨`=2 tok, `¬`=2 tok) — each candidate was measured, none was assumed cheap.
- The think blocks are long: median 2,677.0, mean 3,069.1 tokens (incl. 78 empty); the top decile starts at p90 = 6,422.9. Any per-phrase saving therefore compounds over a large base — see §6 for the exact estimator.
- De-duplicated verbose-phrase load is 2.42% of think tokens (25,119 tokens). This is the *lexical* headroom reachable by pure phrase substitution without changing reasoning content; a trained DSL goes further (it also shortens syntax), but that part is NOT measured here and must not be claimed from this audit.

## 6. Lexical-substitution savings estimator (exact re-tokenization)

Method: apply the substitution/deletion rules of the DSL spec (only rules whose replacement is strictly cheaper standalone in Dory are applied — rejected rules are listed), then re-tokenize the full transformed texts with Dory and compare totals. This is an exact measurement *of those lexical rewrites on these texts*, not a prediction of trained-F3 generation length.

| variant | total think tokens | saved vs original | saved % |
|---|---|---|---|
| original (338 traces) | 1,037,365 | — | — |
| filler-deletion only | 1,023,974 | 13,391 | 1.29% |
| phrase-replacement only | 1,020,335 | 17,030 | 1.64% |
| combined (delete + replace) | 1,020,129 | 17,236 | 1.66% |

Applied substitution rules: 30 (10 deletions, 20 replacements). Rejected (not cheaper standalone, NOT applied): 14: `time complexity`→`O()` (2→2); `space complexity`→`mem O()` (2→3); `base case`→`base:` (2→2); `edge cases`→`edges:` (2→2); `edge case`→`edge:` (2→2); `for example`→`e.g.` (2→3); `thus`→`so` (1→1); `notice that`→`note:` (2→2); `note that`→`note:` (2→2); `check if`→`if?` (2→2); `check whether`→`if?` (2→2); `initialize`→`init` (1→1); `loop invariant`→`INV:` (2→3); `ensure that`→`chk:` (2→2).

## 7. Caveats

- Standalone token counts are not perfectly additive in context (BPE merges across boundaries); §2 shares are therefore estimates, while §6 totals are exact for the transformed texts.
- The estimator rewrites *existing English* CoTs lexically. A model trained to *generate* F3-DSL may produce shorter (or, if it rambles in DSL, longer) traces — F3's gate (§spec) decides on measured generations, not on this estimator.
- `cot` content is the stripped think body (see Provenance); `<think>` tag tokens themselves (2 tokens) are excluded from all counts.

