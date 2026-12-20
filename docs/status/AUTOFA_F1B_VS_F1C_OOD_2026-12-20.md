# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17

**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in
`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,
Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.
Harness detectors take precedence over model masks in the primary taxonomy.
Detector coverage on Failure Cards is multi-label over failed rollouts.

Inputs:
- `results/eval_out/night1_ablations/f1b_ood_he_plus.jsonl` (label `f1b_he_plus`, n=164)
- `results/eval_out/vllm_ood_f1c/he_plus.jsonl` (label `f1c_he_plus`, n=164)
- `results/eval_out/night1_ablations/f1b_ood_mbpp_plus.jsonl` (label `f1b_mbpp_plus`, n=378)
- `results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl` (label `f1c_mbpp_plus`, n=378)

## 0. Headline across inputs

| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |
|---|---:|---:|---:|---:|---:|---|---:|
| f1b_he_plus | 164 | 0.8659 (142/164) | 22 | 0 (0.0%) | 22 (100.0%) | 54/72 vs 88/92 | 0.0001 |
| f1c_he_plus | 164 | 0.8598 (141/164) | 23 | 0 (0.0%) | 23 (100.0%) | 61/78 vs 80/86 | 0.0072 |
| f1b_mbpp_plus | 378 | 0.7249 (274/378) | 104 | 0 (0.0%) | 104 (100.0%) | 91/153 vs 183/225 | 4.13e-06 |
| f1c_mbpp_plus | 378 | 0.7222 (273/378) | 105 | 0 (0.0%) | 105 (100.0%) | 110/184 vs 163/194 | 1.71e-07 |

## f1b_he_plus — `results/eval_out/night1_ablations/f1b_ood_he_plus.jsonl`

- Rollouts: **164** | passed: **142** | failed: **22** | pass@1: **0.8659 (142/164)**

### f1b_he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 22 | 100.0% |
| **Total** | **22** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 18 | 81.8% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 4 | 18.2% |

### f1b_he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 142 | 1,074.8 | 828 | 1,304.3 | 977 |
| failed | 22 | 597.3 | 0 | 967.8 | 341.5 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[54, 18], [88, 4]], nothink pass-rate 0.7500 (54/72) vs think pass-rate 0.9565 (88/92), **p = 0.0001**.

### f1b_he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 81.8% (18/22 failed rollouts; primary bucket: 18)
- **Pass-rate split:** present 0.7500 (54/72) vs absent 0.9565 (88/92) — Fisher p = 0.0001
- **Example task_ids (failed):** `HumanEval/1`, `HumanEval/32`, `HumanEval/54`, `HumanEval/75`, `HumanEval/76`
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/22 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8659 (142/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 18.2% (4/22 failed rollouts; primary bucket: 4)
- **Pass-rate split:** present 0.0000 (0/4) vs absent 0.8875 (142/160) — Fisher p = 0.0003
- **Example task_ids (failed):** `HumanEval/0`, `HumanEval/39`, `HumanEval/91`, `HumanEval/134`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1c_he_plus — `results/eval_out/vllm_ood_f1c/he_plus.jsonl`

- Rollouts: **164** | passed: **141** | failed: **23** | pass@1: **0.8598 (141/164)**

### f1c_he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 23 | 100.0% |
| **Total** | **23** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 17 | 73.9% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 6 | 26.1% |

### f1c_he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 141 | 948.8 | 671 | 1,155.2 | 845 |
| failed | 23 | 1,020.4 | 0 | 1,660.0 | 333 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[61, 17], [80, 6]], nothink pass-rate 0.7821 (61/78) vs think pass-rate 0.9302 (80/86), **p = 0.0072**.

### f1c_he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 73.9% (17/23 failed rollouts; primary bucket: 17)
- **Pass-rate split:** present 0.7821 (61/78) vs absent 0.9302 (80/86) — Fisher p = 0.0072
- **Example task_ids (failed):** `HumanEval/32`, `HumanEval/54`, `HumanEval/75`, `HumanEval/76`, `HumanEval/83`
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/23 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8598 (141/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 26.1% (6/23 failed rollouts; primary bucket: 6)
- **Pass-rate split:** present 0.0000 (0/6) vs absent 0.8924 (141/158) — Fisher p = 4.10e-06
- **Example task_ids (failed):** `HumanEval/22`, `HumanEval/39`, `HumanEval/99`, `HumanEval/132`, `HumanEval/134`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1b_mbpp_plus — `results/eval_out/night1_ablations/f1b_ood_mbpp_plus.jsonl`

- Rollouts: **378** | passed: **274** | failed: **104** | pass@1: **0.7249 (274/378)**

### f1b_mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 104 | 100.0% |
| **Total** | **104** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 62 | 59.6% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 42 | 40.4% |

### f1b_mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 274 | 887.8 | 700.5 | 987.0 | 759.5 |
| failed | 104 | 1,078.0 | 0 | 1,294.4 | 381 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[91, 62], [183, 42]], nothink pass-rate 0.5948 (91/153) vs think pass-rate 0.8133 (183/225), **p = 4.13e-06**.

### f1b_mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 59.6% (62/104 failed rollouts; primary bucket: 62)
- **Pass-rate split:** present 0.5948 (91/153) vs absent 0.8133 (183/225) — Fisher p = 4.13e-06
- **Example task_ids (failed):** `Mbpp/4`, `Mbpp/20`, `Mbpp/59`, `Mbpp/74`, `Mbpp/77`
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/104 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7249 (274/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 40.4% (42/104 failed rollouts; primary bucket: 42)
- **Pass-rate split:** present 0.0000 (0/42) vs absent 0.8155 (274/336) — Fisher p = 1.94e-27
- **Example task_ids (failed):** `Mbpp/7`, `Mbpp/84`, `Mbpp/92`, `Mbpp/102`, `Mbpp/113`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1c_mbpp_plus — `results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl`

- Rollouts: **378** | passed: **273** | failed: **105** | pass@1: **0.7222 (273/378)**

### f1c_mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 105 | 100.0% |
| **Total** | **105** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 74 | 70.5% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 31 | 29.5% |

### f1c_mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 273 | 703.9 | 593 | 803.9 | 620 |
| failed | 105 | 718.0 | 0 | 983.3 | 318 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[110, 74], [163, 31]], nothink pass-rate 0.5978 (110/184) vs think pass-rate 0.8402 (163/194), **p = 1.71e-07**.

### f1c_mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 70.5% (74/105 failed rollouts; primary bucket: 74)
- **Pass-rate split:** present 0.5978 (110/184) vs absent 0.8402 (163/194) — Fisher p = 1.71e-07
- **Example task_ids (failed):** `Mbpp/4`, `Mbpp/20`, `Mbpp/74`, `Mbpp/77`, `Mbpp/80`
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/105 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7222 (273/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 29.5% (31/105 failed rollouts; primary bucket: 31)
- **Pass-rate split:** present 0.0000 (0/31) vs absent 0.7867 (273/347) — Fisher p = 1.45e-19
- **Example task_ids (failed):** `Mbpp/84`, `Mbpp/92`, `Mbpp/102`, `Mbpp/113`, `Mbpp/119`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

---

## F1b (pure SFT) vs F1c (SFT+GRPO): exact deltas (F1c - F1b)

| Metric | F1b HE+ | F1c HE+ | Δ HE+ | F1b MBPP+ | F1c MBPP+ | Δ MBPP+ |
|---|---|---|---|---|---|---|
| pass@1 | 142/164 (0.8659) | 141/164 (0.8598) | -1 (-0.61 pp) | 274/378 (0.7249) | 273/378 (0.7222) | -1 (-0.26 pp) |
| harness_bug count | 0 | 0 | 0 | 0 | 0 | 0 |
| premature_nothink: rollouts with empty CoT | 72/164 (43.9%) | 78/164 (47.6%) | +6 (+3.7 pp) | 153/378 (40.5%) | 184/378 (48.7%) | +31 (+8.2 pp) |
| premature_nothink: primary failures | 18 | 17 | -1 | 62 | 74 | +12 |
| pass@1 given empty-CoT | 54/72 (0.7500) | 61/78 (0.7821) | +3.2 pp | 91/153 (0.5948) | 110/184 (0.5978) | +0.3 pp |
| pass@1 given thinking | 88/92 (0.9565) | 80/86 (0.9302) | -2.6 pp | 183/225 (0.8133) | 163/194 (0.8402) | +2.7 pp |
| logic_or_runtime_fail | 4 | 6 | +2 | 42 | 31 | -11 |
| mean CoT tokens (passed) | 1074.8 | 948.8 | -126.1 | 887.8 | 703.9 | -183.9 |

**Causal reading:** GRPO (F1c) does not fix premature_nothink; it makes it *more frequent* (empty-CoT share +3.7 pp on HE+, +8.2 pp on MBPP+), while pass@1 is flat/slightly lower (-1 task on each suite). The gain is elsewhere: residual logic/runtime failures drop 42 -> 31 on MBPP+ (and mean CoT tokens shrink ~15-20%), i.e. GRPO sharpens the answers it does reason about but shortens/skips reasoning more often. Fisher p for the nothink-vs-think pass gap stays significant in all 4 runs (HE+: 1.4e-4 -> 7.2e-3; MBPP+: 4.1e-6 -> 1.7e-7). Harness bugs are 0 everywhere, so all failures are model-side.
