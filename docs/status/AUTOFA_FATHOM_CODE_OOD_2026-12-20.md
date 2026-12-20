# AutoFA — Automated Failure Analysis (F1c / Dory) — 2026-12-17

**Method (0-CU, 0-API-cost, deterministic):** bottom-up per-rollout detectors in
`scripts/dory_autofa.py` (Python stdlib only) feed a top-down failure taxonomy,
Pass-vs-Fail efficiency breakdown, exact two-sided Fisher tests, and Failure Cards.
Harness detectors take precedence over model masks in the primary taxonomy.
Detector coverage on Failure Cards is multi-label over failed rollouts.

Inputs:
- `results/eval_out/wave3_fathom_move37/fathom_code_ood_he_plus.jsonl` (label `he_plus`, n=164)
- `results/eval_out/wave3_fathom_move37/fathom_code_ood_mbpp_plus.jsonl` (label `mbpp_plus`, n=378)

## 0. Headline across inputs

| Input | n | pass@1 | failures | harness_bug | model_fault | nothink pass vs think pass | Fisher p |
|---|---:|---:|---:|---:|---:|---|---:|
| he_plus | 164 | 0.7073 (116/164) | 48 | 0 (0.0%) | 48 (100.0%) | 0/0 vs 116/164 | 1.0000 |
| mbpp_plus | 378 | 0.5661 (214/378) | 164 | 0 (0.0%) | 164 (100.0%) | 0/0 vs 214/378 | 1.0000 |

## he_plus — `results/eval_out/wave3_fathom_move37/fathom_code_ood_he_plus.jsonl`

- Rollouts: **164** | passed: **116** | failed: **48** | pass@1: **0.7073 (116/164)**

### he_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 48 | 100.0% |
| **Total** | **48** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 48 | 100.0% |

### he_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 116 | 111.1 | 108 | 319.9 | 305.5 |
| failed | 48 | 147.0 | 132 | 431.9 | 363 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [116, 48]], nothink pass-rate n/a vs think pass-rate 0.7073 (116/164), **p = 1.0000**.

### he_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/48 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.7073 (116/164) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (48/48 failed rollouts; primary bucket: 48)
- **Pass-rate split:** present 0.0000 (0/48) vs absent 1.0000 (116/116) — Fisher p = 1.28e-42
- **Example task_ids (failed):** `HumanEval/5`, `HumanEval/10`, `HumanEval/32`, `HumanEval/36`, `HumanEval/38`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.

## mbpp_plus — `results/eval_out/wave3_fathom_move37/fathom_code_ood_mbpp_plus.jsonl`

- Rollouts: **378** | passed: **214** | failed: **164** | pass@1: **0.5661 (214/378)**

### mbpp_plus.1 Top-down failure taxonomy (primary, mutually exclusive)

| Category | Failures | % of failures |
|---|---:|---:|
| `harness_bug` | 0 | 0.0% |
| `model_fault` | 164 | 100.0% |
| **Total** | **164** | **100.0%** |

| Detector | Category | Failures | % of failures |
|---|---|---:|---:|
| `special_token_leak` | `harness_bug` | 0 | 0.0% |
| `empty_code_extraction` | `harness_bug` | 0 | 0.0% |
| `truncation` | `harness_bug` | 0 | 0.0% |
| `premature_nothink` | `model_fault` | 0 | 0.0% |
| `ultra_short_cot` | `model_fault` | 0 | 0.0% |
| `repetition_4gram_loop` | `model_fault` | 0 | 0.0% |
| `syntax_error` | `model_fault` | 0 | 0.0% |
| `logic_or_runtime_fail` | `model_fault` | 164 | 100.0% |

### mbpp_plus.2 Efficiency analysis (Pass vs Fail)

| Group | n | CoT mean | CoT median | Total mean | Total median |
|---|---:|---:|---:|---:|---:|
| passed | 214 | 100.3 | 92.5 | 206.9 | 185.5 |
| failed | 164 | 135.3 | 117 | 324.2 | 249.5 |

Exact two-sided Fisher test — `premature_nothink` vs `passed`: table [[nothink&pass, nothink&fail], [think&pass, think&fail]] = [[0, 0], [214, 164]], nothink pass-rate n/a vs think pass-rate 0.5661 (214/378), **p = 1.0000**.

### mbpp_plus.3 Failure Cards

#### `special_token_leak` (harness_bug)

- **Mechanism:** Chat/special tokens leak into the extracted code/answer
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Strip special tokens in the extraction/preflight step and re-grade; verify skip_special_tokens / stop tokens.

#### `empty_code_extraction` (harness_bug)

- **Mechanism:** Non-empty raw output but extracted answer/code is empty
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Fix code-fence / answer post-processing in the harness; assert non-empty extraction before grading.

#### `truncation` (harness_bug)

- **Mechanism:** Generation hit the token budget (truncated=True or finish_reason=length)
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Raise max_new_tokens or add length control; ensure the answer fits the budget.

#### `premature_nothink` (model_fault)

- **Mechanism:** Model skipped CoT entirely (n_cot_tokens == 0) before answering
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Enforce a minimum think budget (mask </think> logit early) or train length-aware thinking.

#### `ultra_short_cot` (model_fault)

- **Mechanism:** Model emitted only a tiny CoT (0 < n_cot_tokens < 16)
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Penalize very short CoT / require minimum reasoning tokens during training or decoding.

#### `repetition_4gram_loop` (model_fault)

- **Mechanism:** High 4-gram duplication ratio (> 0.35) indicates a degenerate loop
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Add repetition penalty or truncate degenerate loops; inspect decoding temperature/presence penalty.

#### `syntax_error` (model_fault)

- **Mechanism:** Extracted code fails Python parsing or grading reported SyntaxError/IndentationError
- **Coverage of failures:** 0.0% (0/164 failed rollouts; primary bucket: 0)
- **Pass-rate split:** present n/a vs absent 0.5661 (214/378) — Fisher p = 1.0000
- **Example task_ids (failed):** none
- **Recommended intervention:** Self-repair pass / syntax-filtered SFT on parsed code; validate parseability during decoding.

#### `logic_or_runtime_fail` (model_fault)

- **Mechanism:** Failed tests without any other detected failure signature (residual logic/runtime bug)
- **Coverage of failures:** 100.0% (164/164 failed rollouts; primary bucket: 164)
- **Pass-rate split:** present 0.0000 (0/164) vs absent 1.0000 (214/214) — Fisher p = 1.08e-111
- **Example task_ids (failed):** `Mbpp/4`, `Mbpp/7`, `Mbpp/9`, `Mbpp/11`, `Mbpp/16`
- **Recommended intervention:** Targeted correctness SFT/GRPO with executable test feedback on remaining failing tasks.
