# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17

**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in
`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,
Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.
Harness detectors take precedence over model masks in the primary taxonomy.
Detector coverage on Failure Cards is multi-label over failed rollouts.

Inputs:
- `results/eval_out/night1_ablations/f3_struct_ood_he_plus.jsonl` (label `f3_struct_he_plus`, n=164)
- `results/eval_out/night1_ablations/f3_struct_ood_mbpp_plus.jsonl` (label `f3_struct_mbpp_plus`, n=378)
- `results/eval_out/night1_ablations/f1c_guard16_he_plus.jsonl` (label `f1c_guard16_he_plus`, n=164)
- `results/eval_out/night1_ablations/f1c_guard16_mbpp_plus.jsonl` (label `f1c_guard16_mbpp_plus`, n=378)
- `results/eval_out/night1_ablations/f1b_f3prompt_he_plus.jsonl` (label `f1b_f3prompt_he_plus`, n=164)

## 0. Headline across inputs

| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |
|---|---:|---:|---:|---:|---:|---|---:|
| f3_struct_he_plus | 164 | 0.8476 (139/164) | 25 | 0 (0.0%) | 25 (100.0%) | 0/0 vs 139/164 | 1.0000 |
| f3_struct_mbpp_plus | 378 | 0.7011 (265/378) | 113 | 0 (0.0%) | 113 (100.0%) | 0/0 vs 265/378 | 1.0000 |
| f1c_guard16_he_plus | 164 | 0.9146 (150/164) | 14 | 0 (0.0%) | 14 (100.0%) | 0/0 vs 150/164 | 1.0000 |
| f1c_guard16_mbpp_plus | 378 | 0.7857 (297/378) | 81 | 0 (0.0%) | 81 (100.0%) | 0/0 vs 297/378 | 1.0000 |
| f1b_f3prompt_he_plus | 164 | 0.8841 (145/164) | 19 | 0 (0.0%) | 19 (100.0%) | 0/0 vs 145/164 | 1.0000 |

## f3_struct_he_plus — `results/eval_out/night1_ablations/f3_struct_ood_he_plus.jsonl`

- Rollouts: **164** | passed: **139** | failed: **25** | pass@1: **0.8476 (139/164)**

### f3_struct_he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 25 | 100.0% |
| **Total** | **25** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 25 | 100.0% |

### f3_struct_he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 139 | 927.7 | 738 | 1,083.1 | 869 |
| failed | 25 | 1,495.6 | 1,096 | 1,663.6 | 1,279 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [139, 25]], nothink pass-rate n/a vs think pass-rate 0.8476 (139/164), **p = 1.0000**.

### f3_struct_he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/25 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8476 (139/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (25/25 failed rollouts; primary bucket: 25)
- **Pass-rate split:** present 0.0000 (0/25) vs absent 1.0000 (139/139) — Fisher p = 4.54e-30
- **Example task_ids (failed):** `HumanEval/0`, `HumanEval/8`, `HumanEval/22`, `HumanEval/32`, `HumanEval/39`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f3_struct_mbpp_plus — `results/eval_out/night1_ablations/f3_struct_ood_mbpp_plus.jsonl`

- Rollouts: **378** | passed: **265** | failed: **113** | pass@1: **0.7011 (265/378)**

### f3_struct_mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 113 | 100.0% |
| **Total** | **113** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 113 | 100.0% |

### f3_struct_mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 265 | 670.1 | 502 | 720.3 | 551 |
| failed | 113 | 1,305.4 | 1,003 | 1,435.8 | 1,083 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [265, 113]], nothink pass-rate n/a vs think pass-rate 0.7011 (265/378), **p = 1.0000**.

### f3_struct_mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/113 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7011 (265/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (113/113 failed rollouts; primary bucket: 113)
- **Pass-rate split:** present 0.0000 (0/113) vs absent 1.0000 (265/265) — Fisher p = 1.64e-99
- **Example task_ids (failed):** `Mbpp/6`, `Mbpp/7`, `Mbpp/9`, `Mbpp/19`, `Mbpp/20`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1c_guard16_he_plus — `results/eval_out/night1_ablations/f1c_guard16_he_plus.jsonl`

- Rollouts: **164** | passed: **150** | failed: **14** | pass@1: **0.9146 (150/164)**

### f1c_guard16_he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 14 | 100.0% |
| **Total** | **14** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 14 | 100.0% |

### f1c_guard16_he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 150 | 1,904.4 | 1,633 | 2,078.2 | 1,791 |
| failed | 14 | 3,539.4 | 3,119.5 | 3,737.6 | 3,257.5 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [150, 14]], nothink pass-rate n/a vs think pass-rate 0.9146 (150/164), **p = 1.0000**.

### f1c_guard16_he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/14 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.9146 (150/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (14/14 failed rollouts; primary bucket: 14)
- **Pass-rate split:** present 0.0000 (0/14) vs absent 1.0000 (150/150) — Fisher p = 1.52e-20
- **Example task_ids (failed):** `HumanEval/22`, `HumanEval/25`, `HumanEval/32`, `HumanEval/39`, `HumanEval/76`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1c_guard16_mbpp_plus — `results/eval_out/night1_ablations/f1c_guard16_mbpp_plus.jsonl`

- Rollouts: **378** | passed: **297** | failed: **81** | pass@1: **0.7857 (297/378)**

### f1c_guard16_mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 81 | 100.0% |
| **Total** | **81** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 81 | 100.0% |

### f1c_guard16_mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 297 | 1,413.4 | 1,142 | 1,476.3 | 1,210 |
| failed | 81 | 2,738.5 | 1,810 | 2,833.9 | 1,943 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [297, 81]], nothink pass-rate n/a vs think pass-rate 0.7857 (297/378), **p = 1.0000**.

### f1c_guard16_mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/81 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7857 (297/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (81/81 failed rollouts; primary bucket: 81)
- **Pass-rate split:** present 0.0000 (0/81) vs absent 1.0000 (297/297) — Fisher p = 1.01e-84
- **Example task_ids (failed):** `Mbpp/7`, `Mbpp/20`, `Mbpp/74`, `Mbpp/84`, `Mbpp/92`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## f1b_f3prompt_he_plus — `results/eval_out/night1_ablations/f1b_f3prompt_he_plus.jsonl`

- Rollouts: **164** | passed: **145** | failed: **19** | pass@1: **0.8841 (145/164)**

### f1b_f3prompt_he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 19 | 100.0% |
| **Total** | **19** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 19 | 100.0% |

### f1b_f3prompt_he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 145 | 1,363.7 | 1,187 | 1,520.6 | 1,355 |
| failed | 19 | 1,990.7 | 1,527 | 2,185.6 | 1,736 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [145, 19]], nothink pass-rate n/a vs think pass-rate 0.8841 (145/164), **p = 1.0000**.

### f1b_f3prompt_he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/19 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8841 (145/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (19/19 failed rollouts; primary bucket: 19)
- **Pass-rate split:** present 0.0000 (0/19) vs absent 1.0000 (145/145) — Fisher p = 2.98e-25
- **Example task_ids (failed):** `HumanEval/32`, `HumanEval/36`, `HumanEval/39`, `HumanEval/67`, `HumanEval/70`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.
