# MEGAZORD ledger — F1b/F1c/Move 37/F2 (2026-12-15)

Ledger factual baseado apenas nos arquivos em disco listados em Fontes.
Percentuais derivados são calculados das médias publicadas nos JSONs de eval.
Nenhum número deste arquivo deve ser citado fora do protocolo declarado.

**Saldo CU (2026-12-16, sessão `dory-vllm-l4` gastou 7.38 CU, 0 sessões ativas): 161.65 CU**
Supersede 169.26 CU (2026-12-15, após gates L4).

## Fontes (grounding)

| Arquivo | O que sustenta |
|---|---|
| `data/f1a/stats_339.json` | seleção F1a: 339 solved, 338 exemplos |
| `checkpoints/f1b_lora_r16_a100_8k/train_metrics.json` | treino F1b LoRA r=16 |
| `results/eval_out/f1b_a100_8k_q18_4k.json` | eval F1b merged |
| `results/eval_out/base_l2_q18_4k.json` | eval Base L2 pareada |
| `results/eval_out/f1c_s10_q18_4k.json` | eval F1c Dr. GRPO s10 merged |
| `results/eval_out/paired_stats.json` + `docs/status/PAIRED_STATS.md` | stats pareadas F1b/F1c vs Base |
| `results/eval_out/move37_f1b_n6_2k.json` | Move 37 `l1_think_l2_code` sobre F1b (n=6) |
| `results/eval_out/f2_adaptive_f1b_n6_2k.json` | F2 Adaptive Loops probe direto (n=6) |
| `docs/status/E1_E4_ZERO_CU_2026-12-14.md` | contexto F0/F1a, caveats de protocolo |
| `checkpoints/f1c_lora_r16_s10/grpo_metrics.json` | F1c Dr. GRPO s10 em L4 (seção 4.1) |
| `checkpoints/floodgates_dory_k8/floodgates_bench.json` | Floodgates K=8 (seção 4.3) |
| `lib/dory.py`, `lib/gen.py` | otimização lossless HF decode (seção 4.6) |
| `results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json` + `f1c_perturb_n12.json` | OOD vLLM F1c + perturb (§4.7) |
| `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md` + `CONTAMINATION_AUDIT_2026-12-16.md` | autópsia nothink prematuro + contaminação (§4.7) |
| `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md` + `data/f3/stats_f3_noempty.json` | F3 fundação 0-CU: tokenizer real Dory, poda estrutural (§4.8) |
| `docs/f3/f3_dsl_v1.gbnf`, `lib/f3_dsl.py`, `tests/test_f3_dsl.py` | gramática GBNF F3, parser/reverse-parser, 17/17 testes (§4.8) |

## 1. Dataset F1a e treino F1b SFT LoRA

### 1.1 Dataset de seleção (`stats_339.json`)

| Métrica | Valor |
|---|---:|
| Problemas disponíveis / `n_solved_union` / `n_examples` | 500 / 339 / 338 |
| Exemplos por stage | efficient 252; nothink 78; full 3; antitrunc_12k 5 |
| Empty-CoT / thinking examples | 78 (23.08%) / 260 |
| CoT (thinking): mean / median / p90 / max | 3,990.0 / 3,599.5 / 6,678 / 11,895 |
| Total (thinking): mean / median / p90 / max | 4,229.4 / 3,809.5 / 6,954 / 12,111 |
| Exemplos total > 4,096 / > 8,192 tokens | 124 / 4 |
| `reduction_vs_correct_samples` | 0.2248 |

Seleção: `seer_shortest_correct`, `empty_cot_frac_policy=0.2`,
`n_solved_expected=339`; 1 solved sem amostra utilizável (`taco/1279`) descartado.

### 1.2 Treino F1b (`train_metrics.json`)

| Item | Valor |
|---|---|
| Modelo base / hardware | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` / A100-SXM4-40GB (39.49 GB) |
| `max_seq_len` / epochs / lr / seed | 8,192 / 2 / 0.0002 / 42 |
| LoRA | r=16, alpha=32, dropout=0.05; targets `down_proj,g_proj,gate_proj,k_proj,o_proj,q_proj,up_proj,v_proj` |
| Trainable / total | 32,440,320 / 4,007,669,760 (`0.008095`) |
| Batch | micro=1, grad_accum=8, gradient_checkpointing=true |
| Dataset / skipped >8,192 / efetivos | 338 linhas / 18 / 320 |
| Tokens dataset (total / assistant) | 1,167,854 / 972,739 (médias 3,649.5 / 3,039.8) |
| Optimizer steps / loss primeiro→último | 80 / 0.678026 → 0.374578 |
| Peak VRAM / tokens vistos / elapsed / throughput | 23.888 GB / 2,335,708 / 3,277.58 s / 712.6 tok/s |
| Custo computacional | 9.10 CU¹ |

¹ Valor do brief original; `train_metrics.json` não registra CU.

## 2. Paired gate: F1b merged vs Base L2

Protocolo idêntico: `suite=custom_quick`, `custom_protocol=custom_v4`, n=18,
`max_new_tokens=4096`, `T=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0.0`,
`seed=42`, `n_loops=2`, `kv_cache_mode=per_loop`, backend `hf`, batch=6.
`official_f0_max_new_tokens=81920` está nos JSONs, mas **não** é o cap deste gate.
Execução: load_s 31.3 vs 3.9; wall_s 1,715.5 vs 2,054.5; tokens/s 30.3 vs 30.9 (F1b vs Base).

### 2.1 Overall (n=18) e por tier (n=6)

| Métrica | F1b | Base L2 | Δ |
|---|---:|---:|---:|
| pass@1 | 0.3889 | 0.3889 | 0.0 pp |
| CoT mean / median | 2,862.17 / 4,096.0 | 3,509.28 / 4,096.0 | −18.4% (derivado) |
| Total mean / median | 2,884.78 / 4,096.0 | 3,531.56 / 4,096.0 | −18.3% (derivado) |
| Truncation / Empty-CoT | 61.11% (11/18) / 11.11% (2/18) | 61.11% / 0.0% | 0.0 pp / +11.11 pp |

| Tier | pass@1 F1b/Base | CoT mean F1b/Base (Δ%) | Total mean F1b/Base (Δ%) | Trunc. | Empty-CoT F1b/Base |
|---|---|---|---|---|---|
| easy | 1.0000/1.0000 | 690.0/2,419.17 (−71.5%) | 750.83/2,479.17 (−69.7%) | 0%/0% | 33.33% (2/6)/0% |
| medium | 0.1667/0.1667 | 3,800.5/4,012.67 (−5.3%) | 3,807.5/4,019.5 (−5.3%) | 83.33%/83.33% | 0%/0% |
| hard | 0/0 | 4,096/4,096 (0%) | 4,096/4,096 (0%) | 100%/100% | 0%/0% |

> **Caveat obrigatório — NÃO publicável como resultado final.** 11/18 truncaram
> no cap 4,096 nos dois modelos; 0.3889 vs 0.3889 é censurado por orçamento.
> Final exige suíte 126, `max_new_tokens=81920` e LCB/HE+/MBPP+ via `eval_gate`, pareado.
> Referência F0 (`custom_v3`, 126, cap 81,920): Base L2 pass@1=0.9127, CoT mean=10,460;
> L1 0.8492/12,304 — níveis **não** comparáveis ao gate de 4,096.

## 3. Guardrails e próximos marcos

- Não citar 0.3889, −71.5% ou 33.3% sem o caveat da seção 2 (n=18, cap 4,096, 11/18 truncados).
- Não comparar níveis absolutos entre protocolos (`custom_v1`–`v4`, q18 vs 126) nem caps (4,096 vs 81,920).
- Truncado = falha; mediana 4,096 nos dois modelos indica censura, não convergência.
- Pareamento obrigatório: mesmos problemas, `T=1.0/top_p=0.95/seed=42`, `n_loops=2`.
- Próximos: gate final 126/81,920 + públicos; F1c (gate feito, seção 4.2);
  backend vLLM/lab. Sandbox OOD do Move 37 (§4.4) ainda pendente.
  (Floodgates L1→L2 não é próximo marco: **REJECTED** na §4.3.)

## 4. Runs empíricos 2026-12-15

Saldo CU: **161.65 CU** (2026-12-16; `dory-vllm-l4` gastou 7.38 CU, 0 sessões ativas).

### 4.1 F1c Dr. GRPO Length-RL s10 — treino (`grpo_metrics.json`, L4)

Config: base Dory 4B, `dry_run=false`, L2 loops=2 (`per_loop`), init LoRA `f1b-adapter`,
`steps_target=10`, `group_size=4`, `max_new_tokens=2048`, `lr=5e-06`, `kl_beta=0.04`,
`len_alpha=0.3`, `l_ref=1024`, `free_tokens=512`, `lam=0.2`, vantagem Dr. GRPO
`r_i − mean(r)` (sem std), `seed=42`; dataset 40/40 usable; L4, VRAM total 22.03 GB.

| Campo (`summary`) | Valor |
|---|---:|
| `optimizer_steps` / `rollouts_generated` | 10 / 48 (40 treinados; 2 grupos zero-variance ×4 pulados) |
| `skipped_groups_zero_variance` / `skipped_rollouts_too_long` | 2 / 0 |
| `elapsed_s` / `peak_vram_gb` | 6,196.32 / 13.848 |
| `first_pass_rate → last_pass_rate` | 0.5 → 0.75 |
| `first_mean_passing_tokens → last` | 320.5 → 558.0 |

KL/step treinado: min 0.000374 (step 7), max 0.000858 (step 8). Tasks distintas por
step — pass_rate/tokens primeiro→último **não** é melhora pareada. Dry-run
(`results/f1c_dryrun_metrics.json`): 2/2 steps, 8 rollouts, elapsed 757.37 s,
peak VRAM 10.343 GB, pass_rate 0.5→0.75, passing tokens 1084.0→240.3.
Decisão treino: **DONE (smoke 10-step em L4)**; veredito de gate na seção 4.2.

### 4.2 F1c paired gate vs Base L2 — APPROVED / KEEP

Protocolo (`f1c_s10_q18_4k.json`): `custom_quick/custom_v4`, n=18, cap 4096, L2,
`T=1.0`, `top_p=0.95`, `seed=42`; load_s=36.7, wall_s=1,480.1, tokens/s=32.1.
Stats pareadas (`paired_stats.json`/`PAIRED_STATS.md`, bootstrap 10,000, seed 42):

| Scope | pass@1 F1c vs Base | CoT mean F1c vs Base (Δ) | Total mean (Δ) | Empty-CoT | Wall speedup |
|---|---|---|---|---|---|
| overall n=18 | 0.3889 (7/18) = Base/F1b | 2,615.8 vs 3,509.3 (**−25.5%**; 95% CI [−1,439.0, −370.9]; sign p=0.016) | 2,642.8 vs 3,531.6 (−25.2%) | 0→33.3% | 1.39× |
| easy n=6 (6/6) | 1.0 = Base | 0.0 vs 2,419.2 (**−100.0%**; sign p=0.031) | 74.2 vs 2,479.2 (**−97.0%**) | 0→**100.0% (6/6 nothink espontâneo)** | **23.27×** |
| medium n=6 (1/6) | 0.1667 = Base | 3,751.3 vs 4,012.7 (−6.5%) | 3,758.3 vs 4,019.5 (−6.5%) | 0% | 1.03× |
| hard n=6 (0/6) | 0.0 = Base | 4,096 vs 4,096 (100% truncado @4096) | idem | 0% | 1.04× |

Pass: 18/18 concordantes com Base e F1b (7 both-pass, 0 discordantes, McNemar p=1.000).
Mesmo caveat de censura da seção 2 vale para pass@1 (11/18 truncados); o ganho
publicável aqui é compressão/latência no easy sem perda de pass@1 pareada.
Decisão: **APPROVED / KEEP** (gate pareado n=18/4K; gate final 126/81,920 pendente).

### 4.3 Floodgates K=8 — REJECTED

`floodgates_bench.json` (`draft_k=8`, n=4, `max_new_tokens=256`, `max_seq_len=1024`):
acceptance 0.1387 (13.87%), accepted/verify 1.0978, speedup decode 0.527×,
token_match 0.3291. Por prompt: speedup 0.484–0.557×, acceptance 11.59%–15.43%,
baseline ≈5.90–5.98 tok/s vs Floodgates 2.86–3.31 tok/s. Decisão: **REJECTED** —
custo draft/verify não repayado; teoria ~90.5% (a≈0.9) não se realizou.
(Nota: brief antigo citava 150 steps; `config.steps`=200 no JSON — vale o JSON.)

### 4.4 Move 37 `l1_think_l2_code` sobre F1b — KEEP*

JSON `move37_f1b_n6_2k.json` (n=6 prompts built-in, cap 2048, greedy T=0.0, seed 42,
`last_loop`): L2 vs `l1_think_l2_code` — effective_layers/tok **116.94 → 81.64 (−30.2%)**,
`l1_exit_rate` 83.2% (0.832), decode 5.85 → 8.31 tok/s (**1.42×**),
wall 194.16 s → 149.05 s (**1.30×**). Gate geodésico ingênuo segue refutado:
`mean_cos_in_l1` 0.036–0.038 (quase ortogonal). Decisão: **KEEP\***
(speedup verificado em JSON; pass@1 OOD em sandbox ainda pendente).

### 4.5 F2 Adaptive Loops (probe direto) — REFUTED

JSON `f2_adaptive_f1b_n6_2k.json` (`probe=direct`, `conf_thresh=0.85`, n=6, cap 2048,
greedy): `adaptive_l1_l2` vs L2 — `direct_top1_agreement_with_final` **0.0%**,
`mean_probe_top1_prob` 0.330 (adaptive; 0.328 na linha L2), `l1_exit_rate` **0.0%**,
effective_layers/tok inalterado 116.94, decode 6.02 vs 6.02 tok/s (**1.00×**; valores
não arredondados 6.024 vs 6.025), wall 188.33 s vs 188.37 s.
Causa: `h_loop1` precede o bloco de saída de 16 layers; `lm_head(h_loop1)` zero-shot
está desalinhado com a distribuição final. Decisão: **REFUTED** (negativo limpo).

### 4.6 Lossless HF decode optimization (`lib/dory.py` + `lib/gen.py`)

Sliding-window KV cap 1024 (`sliding_window=1024` em `lib/dory.py`, aplicado via
`max_window`/máscara) + SDPA `enable_gqa=True` (detecção em `_detect_sdpa_enable_gqa`)
+ `logits_to_keep=1` (`lib/dory.py` forward; uso em `lib/gen.py`). Paridade CPU
reportada no brief: ≤1.49e-8 fp32 (0.000e+00 para `logits_to_keep=1`).
Presença no código verificada em disco; paridade numérica sem JSON-fonte listado.

### 4.7 OOD vLLM Gate (F1c `s10` merged, L2, oficial `T=1.0, top_p=0.95`)

Fontes: `vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json`, `f1c_perturb_n12.json`,
`OOD_AUTOPSY_F1C_2026-12-16.md`. Base = F0 Base L2 gate rows (`results.jsonl` linhas 9–10).

| Bench | Base L2 pass@1 (CoT/Total) | F1c pass@1 (Δ) | CoT mean (Δ) | Total mean (Δ, speedup) | empty_cot | tok/s |
|---|---|---|---|---|---|---|
| HE+ (n=164) | 0.9024 (5315.6/5465.6) | 0.8598 (**−4.27 pp**) | 958.8 (**−81.96%**) | 1226.0 (**−77.57%**, **4.46×**) | 47.56% | 141.2 |
| MBPP+ (n=378) | 0.7857 (4150.0/4216.0) | 0.7222 (**−6.35 pp**) | 707.8 (**−82.95%**) | 853.8 (**−79.75%**, **4.94×**) | 48.68% | 178.4 |

Autópsia premature-`nothink` (`empty_cot ≡ n_cot_tokens==0`, trunc=0 nos dois):

- HE+: thinking (n=86) **93.02%** vs nothink (n=78) 78.21%; **73.9%** das falhas (17/23)
  em empty-CoT; Fisher p=0.0072.
- MBPP+: thinking (n=194) **84.02%** vs nothink (n=184) 59.78%; **70.5%** das falhas
  (74/105) em empty-CoT; Fisher p=1.7e-7.
- **Verdict: CONDITIONAL / OVER-COMPRESSED** — compressão 4.5–4.9× e subgrupo thinking
  acima da Base, mas `len_alpha=0.3` disparou `nothink` prematuro; exige ablação OOD
  F1b / F1c-v2 `len_alpha=0.1` ou guarda inference-time `</think>`.
- **Anti-Benchmaxxing:** contaminação `0` exatos / `0` 13-grams / `0/17` entry points
  (`CONTAMINATION_AUDIT_2026-12-16.md`) + MaxxBench Perturb (n=12, cap 8192):
  `0.3333 → 0.3333` (Δ0.0, `total_mean_ratio=0.9989`; caveat: truncation-dominated/low-power).
- **P4 HE+/MBPP+ contamination CLEAN (2026-12-16, 0-CU; `CONTAMINATION_AUDIT_OOD_2026-12-16.md`):**
  HE+ (164, 82.000 pares) 0 exatos / 0 13g / max cont. 8g 0.0405 / 0 pares >0.2; MBPP+ (378, 189.000 pares)
  0 exatos / 0 13g / max 0.1667 (só sequências numéricas) / 0 pares >0.2; 20 hits `entry_point` genéricos → 0 leaks reais.
- **PENDING:** `custom_quick` (126 uncensored) e Move 37 OOD (n=9) — Colab reclaimou
  `dory-vllm-l4` antes da conclusão.

### 4.8 F3 fundação 0-CU — tokenizer audit + poda estrutural + GBNF/parser (2026-12-16)

Fontes: `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`, `data/f3/stats_f3_noempty.json`,
`docs/f3/f3_dsl_v1.gbnf`, `lib/f3_dsl.py`, `tests/test_f3_dsl.py` (17/17 PASS verificado).
Sem alegação de geração treinada — só medição 0-CU sobre os 338 traces F1a.

- **Tokenizer real Dory 131K:** 338 traces, 1.037.365 tokens de think; carga lexical
  de frases verbosas 2,42% (greedy não-sobreposto). Substituições lexicais sozinhas:
  **−1,66%** combinado (1.037.365 → 1.020.129; deleção 1,29% + reposição 1,64%);
  14 regras intuitivas rejeitadas pelo BPE por não serem estritamente mais baratas.
  Média non-empty CoT na auditoria: 3.989,9 (3.990,0 no F1a = arredondamento 0,1).
- **Poda estrutural-telegráfica** (`scripts/build_f3_structural_sft.py`):
  **−49,56%** em tokens Dory exatos (1.037.365 → 523.266); 747 blocos fenced removidos
  do `<think>`; respostas bit-idênticas 338/338 (260/260 na variante no-empty
  `data/f3/f3_structural_noempty_260.jsonl`: 260 linhas, 0 empty-CoT).
- **DSL:** gramática GBNF `docs/f3/f3_dsl_v1.gbnf`; parser + reverse-parser
  determinísticos `lib/f3_dsl.py`; `tests/test_f3_dsl.py` 17/17 PASS.

## Discrepâncias encontradas (brief vs disco)

- **CU**: 169.26 CU (brief 2026-12-15; anterior 175.89 CU) superseded em 2026-12-16
  por **161.65 CU** após `dory-vllm-l4` (7.38 CU gastos, 0 sessões ativas; brief, sem JSON-fonte).
- **Move 37 (substitui empírico antigo)**: faixa anterior 8.16–8.73 tok/s (1.40–1.50×)
  e 1.75× wall em p3 não consta no JSON novo; valem 8.31 tok/s (1.42×) e 1.30× wall (n=6).
- **F2 probe**: brief cita `mean_probe_top1_prob=0.328` — é a linha L2 (0.328067);
  linha adaptive = 0.329572. Decode do brief “6.03→6.02” arredonda 6.0254→6.0243 (1.00×).
- **Lossless parity** (≤1.49e-8): sem arquivo-fonte nos JSONs listados; só código confere.
- Demais números do brief (F1c gate, paired stats, Move 37 JSON) conferem exatos em disco.

### 4.9 Bateria OOD L4 — F1b OOD, F3 prompt/LoRA e Think-Guard 16 (2026-12-20)

> Pedida como “§4.8”, que já estava ocupado pela fundação F3 de 2026-12-16; entra como §4.9.

Fontes: `results/eval_out/night1_ablations/{f1b_ood,f1b_f3prompt,f1c_guard16,f3_struct_ood}_{he_plus,mbpp_plus}_summary.json` e `f3_train_metrics.json`. Mesmo gate OOD oficial da §4.7 (vLLM, HE+ n=164, MBPP+ n=378, cap 16.000, T=1.0/top_p=0.95/seed=42, L2). Base = F0 Base L2 gate (`results.jsonl` linhas 9–10). McNemar pareado N/A contra a Base.

| Braço | HE+ pass@1 | HE+ total tok (×) | HE+ empty | MBPP+ pass@1 | MBPP+ total tok (×) | MBPP+ empty |
|---|---:|---:|---:|---:|---:|---:|
| Base L2 (F0 gate) | 0.9024 | 5,465.6 (1.00×) | 0.0% | 0.7857 | 4,216.0 (1.00×) | 0.0% |
| F1b SFT puro | 0.8659 | 1,259.2 (4.34×) | 43.9% | 0.7249 | 1,071.6 (3.93×) | 40.5% |
| F1c SFT+GRPO (§4.7) | 0.8598 | 1,226.0 (4.46×) | 47.6% | 0.7222 | 853.8 (4.94×) | 48.7% |
| **F1c + Think-Guard 16** | **0.9146** | 2,219.9 (2.46×) | **0.0%** | **0.7857** | 1,767.2 (2.39×) | **0.0%** |
| F1b + F3 prompt telegráfico | 0.8841 | 1,597.6 (3.42×) | 0.0% | — | — | — |
| F3-Structural-Clean LoRA r16 | 0.8476 | 1,171.6 (4.67×) | 0.0% | 0.7011 | 934.2 (4.51×) | 0.0% |

- **Think-Guard 16 = APPROVED / STRICT PARETO DOMINANCE** nos dois benches: HE+ +1.22 pp vs Base com −59.4% tokens; MBPP+ 0.00 pp (empate exato) com −58.1% tokens; 0% empty/trunc; `2-stage-logit_bias`, `min_think_tokens=16`, zero retreinamento. vs F1c: +5.48 pp / +6.35 pp ao custo de 1.81× / 2.07× tokens.
- **Discriminante do `nothink` resolvido:** F1b (pré-GRPO) empty 43.9%/40.5% ≈ F1c 47.6%/48.7% ⇒ causa principal é o estágio `nothink` do SFT (78 exemplos, 23.08% da F1a), não `len_alpha=0.3`.
- **F3 prompt zero-shot:** HE+ 0.8841 a 3.42×, 0% empty/trunc, sem treino.
- **F3-Structural-Clean LoRA = NEGATIVE RESULT:** treino em `f3_structural_clean_260.jsonl` (260 linhas, 44 puladas, 216 efetivas, 54 steps, loss 1.294333→1.017121, L4 peak 15.695 GB, 4,232.92 s / 258.3 tok/s); OOD 0.8476/0.7011 com 4.67×/4.51× e 0% empty, mas −1.83 pp HE+ e −2.38 pp MBPP+ vs F1b, e −3.66 pp HE+ vs o prompt F3. Zerar empty-CoT por poda heurística degrada acurácia; NÃO promovido.
- Truncamento 0% em todas as linhas novas (Base MBPP+ segue 1.32%, 5/378).
