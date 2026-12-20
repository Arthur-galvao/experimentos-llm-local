# Move 1 (CoT-BPE / Macro-Tokenization) - compression ceiling

CPU-only (0 CU), Dory's exact tokenizer from the local HF cache.
BPE trained **only** on train CoTs; OOD is applied out-of-sample.

## Provenance

- Tokenizer: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (`C:\Users\Arthur\.cache\huggingface\hub\models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16\snapshots\ee517dd388a9b348890ae1e00dacc5eb4d0c750d\tokenizer.json`), vocab 131,072.
- Train CoTs: `C:\Users\Arthur\Documents\coder-comprimido\data\f1a\short_cot_sft_339.jsonl` - 260 non-empty traces, 1,037,365 Dory tokens.
- OOD `he_plus`: unavailable: JSONL has no CoT text field - 0 traces.
- OOD `mbpp_plus`: unavailable: JSONL has no CoT text field - 0 traces.
- OOD `heldout_pool`: ok (fallback: one CoT per held-out problem) - 162 traces.
- Merge budget: K_max = 982 (Dory's unused `<SPECIAL_n>` slots).
- Sliding window: 1024 tokens.

## Compression (1 - compressed/original)

| K | Train (in-sample) | HE+ OOD | MBPP+ OOD | Held-out pool | Combined OOD |
|---:|---:|---:|---:|---:|---:|
| 16 | 4.37% | n/a | n/a | 2.67% | 2.67% |
| 32 | 6.36% | n/a | n/a | 3.93% | 3.93% |
| 64 | 9.21% | n/a | n/a | 5.51% | 5.51% |
| 128 | 12.70% | n/a | n/a | 7.71% | 7.71% |
| 256 | 16.49% | n/a | n/a | 9.90% | 9.90% |
| 512 | 20.29% | n/a | n/a | 12.09% | 12.09% |
| 982 | 23.86% | n/a | n/a | 14.50% | 14.50% |

## Sliding-window fit (fraction of OOD CoTs <= 1024 tokens)

| K | Before | After |
|---:|---:|---:|
| 0 | 0.00% | - |
| 16 | - | 0.00% |
| 32 | - | 0.00% |
| 64 | - | 0.00% |
| 128 | - | 0.00% |
| 256 | - | 0.00% |
| 512 | - | 0.00% |
| 982 | - | 0.00% |

## Verdict

**NO: max OOD compression 14.50% at K=982, below 33%**

## Top 30 discovered macros

| # | rank | base tokens | freq | decoded text |
|---:|---:|---:|---:|---|
| 1 | 0 | 2 | 5619 | ` 1` |
| 2 | 2 | 2 | 3840 | ` backt` |
| 3 | 3 | 3 | 3797 | ` backticks` |
| 4 | 4 | 2 | 3767 | `=1` |
| 5 | 1 | 2 | 3273 | `00` |
| 6 | 5 | 2 | 3111 | `-1` |
| 7 | 6 | 2 | 3048 | ` 2` |
| 8 | 7 | 2 | 2855 | `. Need` |
| 9 | 8 | 2 | 2523 | `+1` |
| 10 | 9 | 2 | 2412 | `.\n\nNeed` |
| 11 | 10 | 2 | 2130 | `=2` |
| 12 | 11 | 2 | 1921 | `. Good` |
| 13 | 12 | 2 | 1788 | `\n   ` |
| 14 | 13 | 2 | 1761 | `. We` |
| 15 | 14 | 2 | 1741 | ` code block` |
| 16 | 15 | 2 | 1739 | ` code within` |
| 17 | 16 | 2 | 1443 | ` should be` |
| 18 | 17 | 2 | 1427 | ` delimiters` |
| 19 | 18 | 2 | 1417 | `.stdin` |
| 20 | 19 | 2 | 1391 | `. If` |
| 21 | 20 | 2 | 1378 | ` up to` |
| 22 | 21 | 2 | 1366 | `,1` |
| 23 | 22 | 2 | 1359 | `. For` |
| 24 | 23 | 2 | 1327 | `. The` |
| 25 | 24 | 2 | 1238 | `? Need` |
| 26 | 25 | 4 | 1214 | ` with backticks` |
| 27 | 26 | 2 | 1181 | ` final answer` |
| 28 | 27 | 3 | 1181 | ` sys.stdin` |
| 29 | 28 | 2 | 1179 | `.read().` |
| 30 | 29 | 2 | 1175 | `: (` |

Wall time: 13.3s (BPE training 2.8s).
