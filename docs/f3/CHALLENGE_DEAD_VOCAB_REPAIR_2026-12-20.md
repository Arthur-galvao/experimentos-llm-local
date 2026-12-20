# Challenge: dead-vocab repair vs the macro-token ceiling (2026-12-20)

CPU-only (0 CU). Dory's exact tokenizer, BPE trained **only** on the train CoTs. Every number below is measured by this run; none is estimated from another tokenizer. Reproduce: `python scripts/f3_dead_vocab_repair_ceiling.py`.

## Provenance

- Tokenizer: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` — HF cache (C:\Users\Arthur\.cache\huggingface\hub\models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16\snapshots\ee517dd388a9b348890ae1e00dacc5eb4d0c750d\tokenizer.json); vocab 131,072.
- Train CoTs: `data/f1a/short_cot_sft_339.jsonl` — 338 rows, 260 non-empty traces, **1,037,365 Dory tokens** (exact re-tokenization). The stored `n_cot_tokens` field sums to 1,037,401 (Delta +36, 0.003%); the stored field is not used for any compression number here.
- OOD CoTs `results\eval_out\night1_ablations\f1c_guard16_he_plus.jsonl`: **unavailable** — 164 rows, 0 with CoT text (the JSONL stores only metrics). Their `n_cot_tokens` are used for the window table only; no OOD CoT compression is claimed.
- OOD CoTs `results\eval_out\night1_ablations\f1c_guard16_mbpp_plus.jsonl`: **unavailable** — 378 rows, 0 with CoT text (the JSONL stores only metrics). Their `n_cot_tokens` are used for the window table only; no OOD CoT compression is claimed.
- Held-out CoT proxy: problems in `data/f1a/samples_efficient_L2_n8_t1_p0.95_m8192.jsonl` disjoint from the 338 train task ids, one CoT per problem — 162 traces, 1,266,778 Dory tokens.
- OOD code text: EvalPlus HE+/MBPP+ `prompt` + `canonical_solution` from `data/evalplus_cache/*.jsonl.gz` — 1084 texts, 67,359 Dory tokens.
- Merge budget: K_max = **16384**; sliding window = **1024** tokens.

## 1. Dead-vocabulary budget (Dory 1.0 4B)

| category | ids |
|---|---:|
| vocab size | 131,072 |
| added/special tokens (`get_added_tokens_decoder`) | 1,000 |
| of which `<SPECIAL_n>` placeholders | 982 |
| non-ASCII token ids (byte-level decoded text) | 49,216 |
| non-ASCII ids with **zero** use in train CoTs | 49,113 |
| all ids with zero use in train CoTs | 119,816 |
| **free slots (SPECIAL placeholders + dead non-ASCII)** | **50,095** |
| requested macros K_max | 16,384 |

Reading: 50,095 slots are available for 16,384 macros (fits). Reassigning an id keeps the embedding/lm_head row count unchanged, so it costs 0 extra parameters/VRAM; the row still has to be re-initialized and trained, and that is not measured here.

The pooled F5 audit (`docs/status/F5_VOCAB_AUDIT_2026-12-16.md`) reports 47,781 non-ASCII ids over a broader corpus; this run classifies by byte-decoded text and CoT-only usage, so its counts (49,216 non-ASCII / 49,113 dead) differ slightly and are the ones used here.

## 2. Exact lossless compression (1 - compressed/original)

Base = Dory tokens. Macros are BPE merges over Dory ids, learned on train only. Held-out and EvalPlus columns apply those merges out-of-sample.

| K | Train (in-sample) | Held-out CoTs | OOD code (EvalPlus p+c) | F1c OOD CoTs |
|---:|---:|---:|---:|---:|
| 256 | 16.49% | 9.90% | 9.86% | n/a (textless) |
| 512 | 20.29% | 12.09% | 11.86% | n/a (textless) |
| 1,024 | 24.10% | 14.65% | 13.70% | n/a (textless) |
| 2,048 | 28.08% | 17.49% | 16.56% | n/a (textless) |
| 4,096 | 32.24% | 20.32% | 18.50% | n/a (textless) |
| 8,192 | 36.69% | 23.14% | 20.33% | n/a (textless) |
| 16,384 | 41.59% | 25.92% | 22.08% | n/a (textless) |

Reference: literature macro-token ceiling ~14.7% (PUA-BPE mean trace); the challenge barrier is 33%.

- Cross-check with the companion K=982 run (`docs/f3/MOVE1_COT_BPE_CEILING_2026-12-20.md`): 14.50% held-out there vs 14.65% at K=1,024 here - same band, independent implementation.
- The ~14.7% literature ceiling IS beaten on the text-bearing held-out proxy from K=2,048 on (17.49% -> 25.92% at K=16,384).

## 3. Sliding-window fit (share of traces <= 1,024 tokens)

| K | Held-out CoTs before | Held-out CoTs after | EvalPlus code after | F1c OOD CoTs (Dory count) |
|---:|---:|---:|---:|---:|
| 0 | 0.00% | - | 100.00% | 29.34% |
| 256 | - | 0.00% | 100.00% | n/a |
| 512 | - | 0.00% | 100.00% | n/a |
| 1,024 | - | 0.00% | 100.00% | n/a |
| 2,048 | - | 0.00% | 100.00% | n/a |
| 4,096 | - | 0.00% | 100.00% | n/a |
| 8,192 | - | 0.00% | 100.00% | n/a |
| 16,384 | - | 0.00% | 100.00% | n/a |

F1c OOD CoTs are textless: only their Dory token counts exist, so no post-BPE fit can be computed for them without inventing text. Held-out CoTs and EvalPlus code are text-bearing and measured exactly.

- Held-out CoT median length: 8,192 Dory tokens before -> 6,114 at K=16,384. Even 25.92% compression leaves the median far above 1024, hence 0% window fit at every K; the window is not the binding constraint for this held-out pool, the compression rate is.
- F1c OOD CoTs already fit the 1024-token window in 29.34% of cases (159/542) before any macro compression; post-BPE fit is n/a (textless).

## 4. Utilization / long-tail (held-out CoTs)

Distinct macros of ranks < K that actually survive in held-out encodings, and the marginal held-out gain of the last block of 1,024 merges.

| K | distinct macros used | share of K | held-out compression | marginal pp / 1k merges |
|---:|---:|---:|---:|---:|
| 256 | 254 | 99.22% | 9.90% | 39.60 |
| 512 | 503 | 98.24% | 12.09% | 8.75 |
| 1,024 | 992 | 96.88% | 14.65% | 5.12 |
| 2,048 | 1,961 | 95.75% | 17.49% | 2.84 |
| 4,096 | 3,760 | 91.80% | 20.32% | 1.42 |
| 8,192 | 6,830 | 83.37% | 23.14% | 0.71 |
| 16,384 | 11,819 | 72.14% | 25.92% | 0.35 |

- Interpolated K for 50% / 75% / 90% of the K_max held-out saving (25.92%): **687** / **3,463** / **8,744**.
- Knee by the pre-declared rule (smallest K whose next 1,024 merges add < 0.5 pp): **8,192**. Beyond it the dictionary is mostly long tail: at K=16,384 only 11,819/16,384 macros (72.14%) appear in held-out text.
- Diminishing returns: 25.92% at K=16,384; 2,048 -> 16,384 adds 8.44 pp while K grows 8x. The train/held-out gap at K_max is 15.67 pp (dictionary overfits the train CoTs).

## 5. Lossless round-trip (held-out sample)

- Merge-tree expansion reproduces the exact base id sequence: **24/24**.
- Text round-trip (only where Dory's own decode already equals the source text): **24/24**.

## 6. Verdict

**NO: max text-bearing OOD compression 25.92% at K=16,384 (below 33%).**

Dead-vocab reassignment changes the *cost* of macros (0 extra parameters/VRAM), not the *rate* they achieve: the rate is set by how much the train CoT dictionary generalizes to OOD text. 
- At the 8,192-slot budget requested by the challenge: **23.14%** held-out, 9.86 pp short of 33%.
- At the full 16,384-slot budget: **25.92%**, 7.08 pp short of 33%.
- The literature's ~14.7% mean-trace ceiling is beaten from K=2,048 on, but pushing K 16x past the 1,024-merge point buys only 11.28 pp: the curve is in clear diminishing returns.

Caveats:

- The exact F1c OOD CoT compression is **not measurable from this checkout**: those result files are textless. The held-out CoT pool is the available text-bearing proxy; it is in the same model/data distribution but disjoint by task, not the F1c generation distribution.
- Compression is a token-count ratio, not an accuracy claim. A compressed trace can still be wrong; any macro-token deployment needs the F3 accuracy gate before claiming a Pareto win.
- The held-out CoT proxy is much longer (mean 7,820 Dory tokens) than the F1c OOD CoTs (mean 1,802), so its ratio need not transfer exactly. The shorter EvalPlus code proxy lands lower (22.08% at K=16,384), which is a second independent signal that the barrier is not near.
- BPE merges are learned greedily on train CoTs; a different dictionary (e.g. joint dead-vocab + structural DSL) could differ, but no such dictionary was measured here.
- Wall time: 11.3s (BPE training 4.8s).

