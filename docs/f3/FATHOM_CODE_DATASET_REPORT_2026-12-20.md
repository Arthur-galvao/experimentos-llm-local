# Fathom-Code F3 dataset report (2026-12-20)

Merged and verified with `scripts/merge_validate_fathom_code.py` (CPU-only, 0 CU). Every number below is measured with Dory's real `tokenizer.json` (`encode_batch(..., add_special_tokens=False)`); nothing is estimated.

## Provenance

- Source of truth: `C:\Users\Arthur\Documents\coder-comprimido\data\f1a\short_cot_sft_339.jsonl` (338 rows).
- Distilled shards: `C:\Users\Arthur\Documents\coder-comprimido\data\f3\fathom_code_shards` (338 rows).
- Dory tokenizer: `C:\Users\Arthur\.cache\huggingface\hub\models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16\snapshots\ee517dd388a9b348890ae1e00dacc5eb4d0c750d\tokenizer.json`.
- Merged dataset: `C:\Users\Arthur\Documents\coder-comprimido\data\f3\fathom_code_sft_338.jsonl`.

## Integrity verification (all strict checks passed)

| check | result |
|---|---|
| source rows | 338 |
| shard rows | 338 |
| merged rows | 338 |
| unique task_ids | 338 |
| missing rows | 0 |
| duplicate rows | 0 |
| `answer` bit-identical rows | 338 / 338 |
| empty CoTs | 0 |
| rows with fenced code in `cot` | 0 |
| `n_cot_tokens` recounted rows | 338 |
| stale `n_cot_tokens` fields corrected | 1 |
| F1b SFT schema compatible rows | 338 / 338 |

Shard row counts: `shard_0.jsonl`=85, `shard_1.jsonl`=85, `shard_2.jsonl`=85, `shard_3.jsonl`=83.

## Token statistics (Dory exact, before vs after)

| stat | before (F1a source) | after (Fathom-Code) |
|---|---|---|
| total | 1,037,365 | 48,060 |
| mean | 3,069.13 | 142.19 |
| median | 2,677.00 | 142.00 |
| p90 | 6,422.90 | 197.30 |
| max | 11,895 | 272 |
| rows <= 1024 tokens | 82 | 338 |
| <= 1024 sliding-window fit % | 24.26% | 100.00% |

## Reductions

| subset | rows | before | after | reduction |
|---|---|---|---|---|
| all rows | 338 | 1,037,365 | 48,060 | **95.37%** |
| originally non-empty | 260 | 1,037,365 | 38,535 | **96.29%** |

- Sliding-window fit (`cot <= 1024` tokens): **24.26% -> 100.00%**.
- Reduction is computed on exact token totals; the non-empty subset is matched row-by-row on the rows whose source `cot` was non-empty.

## Notes

- `answer` is never rewritten; only `cot` (and its exact `n_cot_tokens`) comes from the shards.
- A shard row's stored `n_cot_tokens` is overwritten with the exact recount; stale values are listed in the JSON stats under `verification.n_cot_tokens_field_mismatch_examples`.
- The 78 originally-empty F1a CoTs are expected to become non-empty distilled traces; the strict check rejects any empty CoT in the merged output.

