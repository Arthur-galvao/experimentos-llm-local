# F5 Vocab Pruning Spec — Dory 1.0 4B (2026-12-16, Step 1)

Status: **Step-1 audit spec** grounded in `docs/status/F5_VOCAB_AUDIT_2026-12-16.md` (companion audit, same run, exact counts there). This spec defines HOW a pruned vocab would be built and gated; it does not authorize shipping one. No weights were downloaded for this step.

## 1. Candidate sizes and the one-line result

| K | OOD combined occ coverage | OOD unique recall | params removed | BF16 saved | lm_head MACs saved |
|---|---|---|---|---|---|
| 16,384 | 95.621% | 80.194% | 587,202,560 | 1.094 GiB | 293,601,280 |
| 32,768 | 98.245% | 89.501% | 503,316,480 | 0.938 GiB | 251,658,240 |
| 49,152 | 99.312% | 94.238% | 419,430,400 | 0.781 GiB | 209,715,200 |
| 65,536 | 99.727% | 97.285% | 335,544,320 | 0.625 GiB | 167,772,160 |

At K=16,384 the kept set already contains every train-positive token id (train coverage 100.000%). Budgets above 16k add only zero-train-frequency ASCII/Python-safe pieces in BPE merge order — unseen-English/code insurance, priced honestly by the held-out OOD columns (never used in selection).

## 2. Selection algorithm (exact, reproducible)

```
mandatory = added_tokens (ids 0-999) UNION single-byte ByteLevel tokens (ids 1000-1255)   # 1,256 ids
eligible  = {i not in mandatory : decoded(i) is ASCII/Python-safe  OR  train_freq(i) > 0}
order     = eligible sorted by (-train_freq(i), token_id_i)     # train freq desc, id asc
kept(K)   = mandatory UNION order[:K - 1256]
```

- ASCII/Python-safe := decoded text non-empty, every char printable ASCII or `\t\n\r`.
- Train corpus := `short_cot_sft_339` (system/problem/cot/answer) + `problems_v2` (problem) + `f3_structural_noempty_260` (system/problem/cot/answer), exact-string-deduped globally (1,359 unique texts, 1,901,849 tokens).
- OOD corpora (EvalPlus prompt+canonical, EvalPlus prompt-only, custom quick prompts) are measurement-only. F1c generation files are textless (audit §5) and contribute no ids.
- Kept-set composition at 32k (primary arm): 1,256 mandatory + 31,066 ASCII/Python-safe + 446 non-ASCII train-positive. (Other K in audit §3.)

## 3. Why the 256 single-byte tokens are mandatory, not optional

`tokenizer.json` has `byte_fallback = False`: there are no `<0xNN>` fallback tokens. Arbitrary bytes are represented by the 256 ByteLevel single-char tokens (ids 1000–1255). Dropping any of them makes some byte sequences unencodable and corrupts every multi-byte character split through that byte. They stay regardless of frequency — cost is fixed at 256 rows per matrix.

## 4. Rebuild procedure for a pruned tokenizer + weights (Step 2, not done here)

1. **Kept order = ascending original id** within kept(K), for both matrices, so row i of new embeddings/lm_head/logit_scale corresponds to the i-th kept original id. New ids are contiguous 0..K−1 in that order; save the old→new map as an artifact.
2. **tokenizer.json rebuild:** vocab = {token_string: new_id for kept}; merges = original merge list filtered to (a,b) where a, b, and a+b are ALL kept (preserve original merge order — ranks are semantics); added_tokens = original 1,000 added tokens with remapped ids (all are mandatory-kept). Pre-tokenizer/normalizer/decoder unchanged. `ignore_merges` and ByteLevel settings unchanged.
3. **Merge-tree safety (quantified in audit §4):** frequency-selected sets are not merge-closed (at 32k only 98.8% of kept merge-results have ≥1 split with both constituents kept — 87,408 result tokens have multiple recorded splits (max 57), so formability is per-split, not per-token — see audit table). Filtering merges per step 2 is the correct remedy: unkept results simply never form, and text decomposes to kept pieces down to single bytes. Do NOT keep a merge whose result is kept but a constituent is pruned — the BPE trainer invariant (vocab = leaves + merge results) would break and tokenizers would error or silently mis-encode. Full ancestor closure is rejected: it exceeds every budget.
4. **Weight surgery (untied, tie_word_embeddings=False in lib/dory.py):** select rows [old ids in kept order] from `backbone.embeddings.weight`, `lm_head.weight`, AND `lm_head.logit_scale` identically. Set `config.vocab_size = K` in the saved config. No other tensor changes shape.
5. **Validate the rebuild before any training:** (a) round-trip decode∘encode = identity on train+OOD texts with the pruned tokenizer; (b) pruned token counts vs original (exact inflation, replacing the Step-1 decomposition estimate); (c) added-token behaviour for `<think>`/`</think>`/tool tokens unchanged.
6. **Short fine-tune** on the F1 train mix with the pruned tokenizer (embeddings/lm_head rows are pretrained; the distribution shift is tokenization, not initialization) — then the §5 gate. A zero-shot pruned model is NOT a valid arm: its input segmentation differs from everything it was trained on.

## 5. Gate criteria for Step 2 (all must hold; draft for human checkpoint)

Coverage numbers in the audit are diagnostics, not the gate. The gate is generation:

1. **Accuracy (OOD):** HE+/MBPP+ pass@1 (vLLM, cap 16,000, official Dory sampling) within 1 pp of the unpruned F1c/Base reference on the same protocol — a coverage win bought with accuracy is a FAIL (project Pareto rule).
2. **Token inflation:** mean generated tokens on the gate within +5% of the unpruned model; the Step-1 fallback estimate must be replaced by exact pruned-re-encode counts (§4.5).
3. **No truncation/format gaming:** truncation and empty-think rates ≤ unpruned rates; `<think>` block parse rate ≥99%.
4. **Actual savings measured:** VRAM and tok/s re-measured on target hardware (T4/2060S class), not taken from the analytic tables; expected analytic ceiling is only ~4.6% of decode MACs at 32k.
5. **Domain alarm:** SciCode spot-check (project gate) must not drop >2 pp vs reference — local-corpus pruning is exactly the kind of cut that can silently hurt science text.

If any criterion fails: keep the full vocab; the audit + this spec remain the record. Do not re-tune K against the gate benchmarks after seeing results (that would convert the held-out check into selection data).

## 6. Recommendation

- **Primary arm: K=32,768.** It contains all train-positive ids + mandatory set, plus ~16k zero-frequency ASCII pieces in merge order as unseen-text insurance, and removes 503,316,480 params (0.938 GiB BF16; 0.469 GiB INT8; 0.234 GiB INT4).
- **Aggressive arm: K=16,384** (train-lossless by construction; OOD cost is the audit's held-out column). **64k** only if Step-2 evidence shows unseen-ASCII recall is the binding constraint — its marginal insurance is the most expensive per point.
- Expected value framing: this phase buys ~0.3–1.0 GiB-class memory (see audit) for a single-digit-% decode-MAC reduction. It is a deployment-fit knob, not an accuracy or speed breakthrough; schedule it after F2/F3/F4 unless VRAM becomes binding.

