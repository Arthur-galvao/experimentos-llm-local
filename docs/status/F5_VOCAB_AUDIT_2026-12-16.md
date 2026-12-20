# F5 Vocab Pruning Audit — Dory 1.0 4B, real counts (2026-12-16)

Phase F5 Step 1 (CPU-only, 0 CU). All numbers measured with Dory's real tokenizer; no model weights were downloaded or loaded. Reproduce: `python scripts/f5_vocab_pruning_audit.py`. Companion spec: `docs/f5/F5_VOCAB_PRUNING_SPEC.md`.

## Provenance

- Tokenizer repo: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` — source: HF cache (C:\Users\Arthur\.cache\huggingface\hub\models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16\snapshots\ee517dd388a9b348890ae1e00dacc5eb4d0c750d\tokenizer.json).
- Snapshot files present locally: `tokenizer.json, tokenizer_config.json` (tokenizer files only; no weights).
- `tokenizer.json`: 17,077,484 bytes, sha256[:16] = `623c34567aebb185`, vocab = 131,072, BPE merges listed = 269,443, `byte_fallback = False`, `unk_token = None`.
- Config source: lib/dory.py DoryConfig (imported): hidden_size=2560, vocab_size=131072, intermediate_size=7168, layers=72 (input 16 / recurrent 40 / output 16), n_recurrent_loops=2, heads=16 kv_heads=4 head_dim=256, **tie_word_embeddings=False** (untied: separate `embeddings` and `lm_head` matrices, plus per-token `logit_scale`). no HF config.json in the local snapshot (tokenizer files only); config taken from lib/dory.py.
- Byte-level decode of token strings validated against `tokenizer.decode([id])` on 142 sampled strict-UTF8 ids (exact match asserted).

## 1. Anti-peek protocol (how kept tokens were selected)

Selection is a function of the TRAIN counter, mandatory set, and ASCII set ONLY. OOD counters are computed before selection in code order but are never read by the selection code path; candidate sizes and the ranking rule were fixed before any OOD number was printed. OOD is a held-out coverage check — **zero benchmaxxing**.

1. **Mandatory (1,256 ids, always kept):** all 1,000 added tokens (ids 0–999; 994 special-flagged, 6 chat/tool tokens, 982 `<SPECIAL_n>` placeholders) ∪ all 256 single-byte ByteLevel tokens (ids 1000–1255). These 256 bytes are the string-coverage guarantee because `byte_fallback=False` (full reasoning in spec §3).
2. **Eligible pool:** every remaining id that is ASCII/Python-safe (decoded text non-empty, all chars printable ASCII or `\t\n\r`; 80,728 ids) OR has train frequency > 0 (14,509 train-positive ids overall).
3. **Ranking:** descending train frequency, tiebreak ascending token id. BPE ids follow merge order (pretraining-frequency proxy), so zero-frequency ASCII fill at large budgets takes the generally most frequent English/code pieces first — a train-blind, OOD-blind prior. Fill mandatory-first until the budget is exact.

Text fields used per source (duplicates = exact-string dedup within the pool; harness-side fields such as tests/contract/test_code excluded by design):

| pool | source | texts (raw field values) |
|---|---|---|
| train | data/f1a/short_cot_sft_339.jsonl (system/problem/cot/answer) | 1,274 |
| train | data/f1a/problems_v2.jsonl (problem) | 500 |
| train | data/f3/f3_structural_noempty_260.jsonl (system/problem/cot/answer) | 1,040 |
| train | **pooled after global exact-string dedup** | **1,359 unique texts (2,814 raw; 1,455 exact duplicates removed)** |
| OOD | EvalPlus prompt only (HE+ + MBPP+) | 542 |
| OOD | EvalPlus prompt+canonical_solution (HE+ + MBPP+) | 1,084 |
| OOD | custom_bench quick prompts (build_custom_suite('quick')) | 126 |
| OOD | F1c generations `results/eval_out/vllm_ood_f1c/*.jsonl` | see §5 (textless) |

Train token total (deduped pool): **1,901,849** occurrences, **14,509 unique ids**. OOD combined (EvalPlus prompt+canonical + custom prompts): **94,829** occurrences, **3,610 unique ids** (794 unique ids never seen in train).

## 2. Vocab classification (all 131,072 tokens)

| category | ids | share |
|---|---|---|
| added_tokens | 1,000 | 0.76% |
| single_byte_tokens | 256 | 0.20% |
| ascii_python_safe | 80,728 | 61.59% |
| invalid_utf8_byte_fragments | 1,307 | 1.00% |
| non_ascii | 47,781 | 36.45% |

Non-ASCII tokens by script of first non-ASCII char (top 15; remainder lumped):

| script group (unicodedata name prefix) | ids |
|---|---|
| LATIN | 9,994 |
| ARABIC | 9,347 |
| CYRILLIC | 7,684 |
| HANGUL | 4,406 |
| CJK | 3,544 |
| DEVANAGARI | 1,552 |
| GREEK | 1,503 |
| ARMENIAN | 1,096 |
| HEBREW | 962 |
| TELUGU | 899 |
| HIRAGANA | 859 |
| BENGALI | 820 |
| THAI | 563 |
| KANNADA | 556 |
| KATAKANA | 538 |
| other non-ASCII scripts (lumped) | 3,458 |

Reading: ASCII/Python-safe pieces alone are 80,728 ids — more than the 64k candidate budget — so 'keep all ASCII' is not a candidate; the ranking in §1 decides which ASCII pieces survive. Non-Latin-script pieces (CJK/Hangul/Cyrillic/Arabic/…) are the bulk of the prunable mass and enter a kept set only via mandatory bytes or positive train frequency.

## 3. Candidate results (exact)

Coverage = share of ORIGINAL-tokenizer token occurrences (resp. unique ids) whose id is in the kept set, with NO BPE re-merge fallback. Fallback inflation = merge-tree decomposition estimate (§4): each uncovered OOD occurrence replaced by its kept descendant pieces — an upper-bound-style estimate of pruned-BPE length growth, labelled as such, not an exact pruned re-encode.

| kept vocab K | train occ cov | OOD comb. occ cov | OOD comb. unique recall | EvalPlus(p+c) occ | EvalPlus prompt-only occ | custom occ | OOD prompt-only comb. occ | fallback inflation (OOD comb.) |
|---|---|---|---|---|---|---|---|---|
| 16,384 | 100.000% | 95.621% | 80.194% | 94.635% | 93.616% | 98.038% | 95.361% | +4.60% |
| 32,768 | 100.000% | 98.245% | 89.501% | 98.085% | 98.023% | 98.639% | 98.266% | +1.77% |
| 49,152 | 100.000% | 99.312% | 94.238% | 99.191% | 99.169% | 99.610% | 99.343% | +0.69% |
| 65,536 | 100.000% | 99.727% | 97.285% | 99.697% | 99.722% | 99.800% | 99.753% | +0.27% |

Kept-set composition per candidate:

| K | mandatory | ASCII/Python-safe kept | non-ASCII train-positive kept | rows removed |
|---|---|---|---|---|
| 16,384 | 1,256 | 14,682 | 446 | 114,688 |
| 32,768 | 1,256 | 31,066 | 446 | 98,304 |
| 49,152 | 1,256 | 47,450 | 446 | 81,920 |
| 65,536 | 1,256 | 63,834 | 446 | 65,536 |

Key train-side fact: at K=16,384 the kept set already contains **every train-positive id**: train occurrence coverage 100.000% and unique recall 100.00% (mandatory ∪ train-positive fits in 16k; all larger budgets add only zero-train-frequency ASCII insurance, ranked by merge order). Any K>16k therefore buys unseen-text ASCII words, not train coverage — and its OOD gain in the table above is the honest, held-out price of that insurance.

## 4. Parameters, VRAM, decode compute (exact, untied embeddings)

Untied: embeddings AND lm_head each hold V×H = 335,544,320 params (plus 131,072 `logit_scale` params in lm_head). Removing R=V−K rows removes 2·R·H matrix params (embeddings + lm_head) and R scale params (≤ 114,688 params, excluded from the byte columns below and <0.2 MiB at BF16 — stated, not hidden).

Decode MACs per token at L2 (2 loops), matmul-only convention (2 FLOPs/MAC; attention scores, norms, softmax excluded): executed sublayers = 16 input + 40×2 recurrent + 16 output = 112 (56 attention, 56 MLP). Attention sublayer = 36,700,160 MACs (q/g/o at 4,096 cols + k/v at 1,024 cols, no biases), MLP sublayer = 55,050,240 MACs. Backbone = **5,138,022,400 MACs/token**; original lm_head = 335,544,320 MACs/token (6.13% of total decode MACs).

| K | params removed (embed+lm_head matrices) | lm_head logit_scale params removed | VRAM saved BF16 | VRAM saved INT8 | VRAM saved INT4 (packed) | lm_head MACs saved / decode token | saved as % of total L2 decode MACs | lm_head share after pruning |
|---|---|---|---|---|---|---|---|---|
| 16,384 | 587,202,560 | 114,688 | 1.094 GiB | 0.547 GiB | 0.273 GiB | 293,601,280 | 5.36% | 0.81% |
| 32,768 | 503,316,480 | 98,304 | 0.938 GiB | 0.469 GiB | 0.234 GiB | 251,658,240 | 4.60% | 1.61% |
| 49,152 | 419,430,400 | 81,920 | 0.781 GiB | 0.391 GiB | 0.195 GiB | 209,715,200 | 3.83% | 2.39% |
| 65,536 | 335,544,320 | 65,536 | 0.625 GiB | 0.312 GiB | 0.156 GiB | 167,772,160 | 3.07% | 3.16% |

So even the 64k cut removes only about 3.1% of per-token decode matmul MACs — lm_head is not the bottleneck of a 112-sublayer looped decode; the win is memory (weights + logits buffer), not step time. Any speed claim must be re-measured, and fallback token inflation (§3) eats part of it.

### BPE merge-tree safety

Merges listed: 269,443 unique pairs; unique merge results in vocab: 129,816 (87,408 results have >1 distinct split, max 57 splits — multiple recorded ways to build the same token string); the 256 single-byte tokens are the merge-tree leaves. A kept merge result is formable iff ANY of its splits has both constituents kept (each individual merge entry is kept only when its result and both constituents survive). Counts per candidate (kept tokens that are merge results):

| K | kept merge-result tokens | ≥1 split fully kept (formable) | kept tokens with no fully-kept split | extra ancestors, any-split union (upper bound) | union closure size |
|---|---|---|---|---|---|
| 16,384 | 15,128 | 13,727 (90.7%) | 1,401 | 8,791 | 25,175 |
| 32,768 | 31,512 | 31,123 (98.8%) | 389 | 8,347 | 41,115 |
| 49,152 | 47,896 | 47,609 (99.4%) | 287 | 6,861 | 56,013 |
| 65,536 | 64,280 | 64,006 (99.6%) | 274 | 4,276 | 69,812 |

Consequence: frequency-selected kept sets are NOT merge-closed. Shipping one requires the remap in the spec (§4): rebuild merges as (a,b)→r only when all three survive, remap ids, and let unseen text fall back to smaller kept pieces (down to the 256 mandatory bytes). Keeping full ancestor closure instead would blow every budget above (closure column) — that trade-off is quantified, not assumed away.

## 5. F1c OOD generations (present but textless)

| file | rows | text-bearing rows | Σ n_cot_tokens | Σ n_total_tokens |
|---|---|---|---|---|
| results/eval_out/vllm_ood_f1c/he_plus.jsonl | 164 | 0 | 157,247 | 201,068 |
| results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl | 378 | 0 | 267,543 | 322,720 |

These files store only metrics (pass flags, token counts, latency) — no generated text. They therefore contribute **no token ids** to any coverage denominator above (F1c-generation coverage: n/a (textless)). Inventing ids from counts would be fabrication; the honest OOD text corpora are EvalPlus + custom_bench above. Their token totals are reported here for provenance only.

## 6. Caveats

- Coverage is token-ID coverage under the ORIGINAL tokenizer. A pruned BPE can still encode any string (256 byte tokens kept) — coverage <100% means different, usually longer tokenizations and distribution shift, not unencodable text. The fallback inflation column estimates the length cost; exact pruned-BPE re-encoding is a Step-2 build task (spec §4), not claimed here.
- Train pool is the LOCAL coding/reasoning corpora listed in §1 (1.9M tokens after dedup). It is not Dory's pretraining distribution: zero-train-frequency tokens may still carry general knowledge the fine-tuned model was verified to use (e.g. SciCode-style science text). Coverage on local OOD does not license pruning for unseen domains — hence the generation gate in the spec, not a coverage gate.
- VRAM columns are matrix-weight bytes at the stated precision (no KV cache, no logits workspace, no quantization scales/zeros overhead for INT8/INT4 beyond the 0.5 B/param packing). INT4 figures assume packed 4-bit storage of both pruned matrices.
- MACs exclude attention-score FLOPs (sequence-length dependent), norms/slerp, and embedding lookup (negligible per decode token); the lm_head share is therefore an upper bound on its compute share at long context.

