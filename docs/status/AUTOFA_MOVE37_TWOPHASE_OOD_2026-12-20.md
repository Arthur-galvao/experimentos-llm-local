# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17

**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in
`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,
Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.
Harness detectors take precedence over model masks in the primary taxonomy.
Detector coverage on Failure Cards is multi-label over failed rollouts.

Inputs:
- `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_he_plus.jsonl` (label `he_plus`, n=164)
- `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_mbpp_plus.jsonl` (label `mbpp_plus`, n=378)

## 0. Headline across inputs

| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |
|---|---:|---:|---:|---:|---:|---|---:|
| he_plus | 164 | 0.8902 (146/164) | 18 | 5 (27.8%) | 13 (72.2%) | 0/0 vs 146/164 | 1.0000 |
| mbpp_plus | 378 | 0.7646 (289/378) | 89 | 22 (24.7%) | 67 (75.3%) | 0/0 vs 289/378 | 1.0000 |

## he_plus — `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_he_plus.jsonl`

- Rollouts: **164** | passed: **146** | failed: **18** | pass@1: **0.8902 (146/164)**

### he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 5 | 27.8% |
| `model_fault` | 13 | 72.2% |
| **Total** | **18** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 5 | 27.8% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 13 | 72.2% |

### he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 146 | 2,006.5 | 1,758.5 | 2,177.2 | 1,872.5 |
| failed | 18 | 3,012.3 | 3,380.5 | 3,216.9 | 3,622.5 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [146, 18]], nothink pass-rate n/a vs think pass-rate 0.8902 (146/164), **p = 1.0000**.

### he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 27.8% (5/18 failed rollouts; primary bucket: 5)
- **Pass-rate split:** present 0.6875 (11/16) vs absent 0.9122 (135/148) — Fisher p = 0.0183
- **Example task_ids (failed):** `HumanEval/32`, `HumanEval/124`, `HumanEval/141`, `HumanEval/154`, `HumanEval/160`
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/18 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.8902 (146/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 72.2% (13/18 failed rollouts; primary bucket: 13)
- **Pass-rate split:** present 0.0000 (0/13) vs absent 0.9669 (146/151) — Fisher p = 1.40e-15
- **Example task_ids (failed):** `HumanEval/20`, `HumanEval/27`, `HumanEval/39`, `HumanEval/47`, `HumanEval/53`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## mbpp_plus — `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_mbpp_plus.jsonl`

- Rollouts: **378** | passed: **289** | failed: **89** | pass@1: **0.7646 (289/378)**

### mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 22 | 24.7% |
| `model_fault` | 67 | 75.3% |
| **Total** | **89** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 22 | 24.7% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 67 | 75.3% |

### mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 289 | 1,370.7 | 1,120 | 1,429.0 | 1,167 |
| failed | 89 | 2,491.2 | 2,140 | 2,598.1 | 2,243 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [289, 89]], nothink pass-rate n/a vs think pass-rate 0.7646 (289/378), **p = 1.0000**.

### mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 24.7% (22/89 failed rollouts; primary bucket: 22)
- **Pass-rate split:** present 0.2414 (7/29) vs absent 0.8080 (282/349) — Fisher p = 6.41e-10
- **Example task_ids (failed):** `Mbpp/71`, `Mbpp/84`, `Mbpp/109`, `Mbpp/119`, `Mbpp/125`
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/89 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7646 (289/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 75.3% (67/89 failed rollouts; primary bucket: 67)
- **Pass-rate split:** present 0.0000 (0/67) vs absent 0.9293 (289/311) — Fisher p = 1.51e-55
- **Example task_ids (failed):** `Mbpp/7`, `Mbpp/16`, `Mbpp/59`, `Mbpp/74`, `Mbpp/80`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.
