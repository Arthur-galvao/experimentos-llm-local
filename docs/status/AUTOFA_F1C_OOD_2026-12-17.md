# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17

**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in
`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,
Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.
Harness detectors take precedence over model masks in the primary taxonomy.
Detector coverage on Failure Cards is multi-label over failed rollouts.

Inputs:
- `results/eval_out/vllm_ood_f1c/he_plus.jsonl` (label `he_plus`, n=164)
- `results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl` (label `mbpp_plus`, n=378)

## 0. Headline across inputs

| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |
|---|---:|---:|---:|---:|---:|---|---:|
| he_plus | 164 | 0.8598 (141/164) | 23 | 0 (0.0%) | 23 (100.0%) | 61/78 vs 80/86 | 0.0072 |
| mbpp_plus | 378 | 0.7222 (273/378) | 105 | 0 (0.0%) | 105 (100.0%) | 110/184 vs 163/194 | 1.71e-07 |

## he_plus — `results/eval_out/vllm_ood_f1c/he_plus.jsonl`

- Rollouts: **164** | passed: **141** | failed: **23** | pass@1: **0.8598 (141/164)**

### he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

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

### he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 141 | 948.8 | 671 | 1,155.2 | 845 |
| failed | 23 | 1,020.4 | 0 | 1,660.0 | 333 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[61, 17], [80, 6]], nothink pass-rate 0.7821 (61/78) vs think pass-rate 0.9302 (80/86), **p = 0.0072**.

### he_plus.3 Failure Cards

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

## mbpp_plus — `results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl`

- Rollouts: **378** | passed: **273** | failed: **105** | pass@1: **0.7222 (273/378)**

### mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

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

### mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 273 | 703.9 | 593 | 803.9 | 620 |
| failed | 105 | 718.0 | 0 | 983.3 | 318 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[110, 74], [163, 31]], nothink pass-rate 0.5978 (110/184) vs think pass-rate 0.8402 (163/194), **p = 1.71e-07**.

### mbpp_plus.3 Failure Cards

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
