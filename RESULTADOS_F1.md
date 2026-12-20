# F1: CoT curta — auto-destilação, SFT (F1b) e GRPO (F1c) (resultado)

Concluído em 2026-12-16 (F1a/F1b/F1c executados; ver Sponsors/ledger abaixo); bateria OOD L4 complementar em 2026-12-20 (§4.1). Os números de referência continuam sendo os do Dory L2 em [RESULTADOS_F0.md](RESULTADOS_F0.md); os da Qwen3.5-4B do F0 seguem inválidos como controle (ver aviso no F0). Fontes factuais: `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (com §4.7–§4.9), `docs/status/PAIRED_STATS.md`, `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md`, `docs/status/CONTAMINATION_AUDIT_2026-12-16.md`, `results/eval_out/night1_ablations/` e `docs/status/STATUS_2026-12-20.md`. Nenhum número deste arquivo deve ser citado fora do protocolo declarado.

> **Aviso sobre protocolos — dois gates diferentes, não confundir.**
> 1. **Dev gates censurados (§2–§3):** `custom_quick/custom_v4`, **n = 18**, `max_new_tokens = 4096`, backend HF, L2 (`per_loop`). Em 11/18 (61,11%) os dois modelos truncam no cap; `pass@1` igual é **censurado por orçamento**, não prova de paridade final. Serve para leitura pareada de tokens/latência e por tier, com McNemar/bootstrap pareados.
> 2. **Gate OOD oficial (§4):** HE+ (n = 164) e MBPP+ (n = 378) via **vLLM**, `max_new_tokens = 16000`, `T = 1.0`, `top_p = 0.95`, `seed = 42`, L2 — a mesma família de amostragem do `eval_gate` do F0. É o gate público; truncamento: F1c 0% nos dois benches, Base HE+ 0% e Base MBPP+ 1,32% (5/378).
>
> Níveis absolutos entre cap 4.096 e 16.000/81.920, ou entre `custom_v1`–`v4` e q18 vs 126, **não são comparáveis**. Pareamento obrigatório: mesmos problemas, `T = 1.0/top_p = 0.95/seed = 42`, `n_loops = 2` (dev gates).

**Configuração fixa:** Dory L2, vLLM ou HF conforme o gate, `T = 1.0`, `top_p = 0.95`, `seed = 42`. **Truncado = erro** (só a resposta pós-`</think>` é avaliada, desde a correção do F0). F1c foi avaliado *merged* (LoRA mesclado) em L2 nos gates.

## 1. F1a — Dataset de auto-destilação (`stats_339.json`)

Seleção `seer_shortest_correct`, `empty_cot_frac_policy = 0.2`, pool de 500 problemas TACO (`problems_v2`).

| Métrica | Valor |
|---|---:|
| Problemas disponíveis / `n_solved_union` / `n_examples` | 500 / 339 / 338 |
| Exemplos por stage | efficient 252; nothink 78; full 3; antitrunc_12k 5 |
| Empty-CoT / thinking examples | 78 (23,08%) / 260 |
| CoT (thinking): mean / median / p90 / max | 3.990,0 / 3.599,5 / 6.678 / 11.895 |
| Total (thinking): mean / median / p90 / max | 4.229,4 / 3.809,5 / 6.954 / 12.111 |
| Exemplos total > 4.096 / > 8.192 tokens | 124 / 4 |
| `reduction_vs_correct_samples` | 0,2248 |

1 problema resolvido sem amostra utilizável (`taco/1279`) foi descartado. O pool de treino é um único conjunto de 500 prompts TACO (stdin/stdout): as 338 linhas do SFT e as 40 do GRPO são subconjuntos dele, não 878 tarefas distintas (ver §6).

## 2. F1b — SFT LoRA (r = 16) e dev gate censurado

**Treino** (`checkpoints/f1b_lora_r16_a100_8k/train_metrics.json`): Dory 4B BF16 em A100-SXM4-40GB (39,49 GB); `max_seq_len = 8192`, 2 epochs, `lr = 0.0002`, `seed = 42`; LoRA r = 16, alpha = 32, dropout = 0.05 (targets `down_proj, g_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj`); 32.440.320 treináveis / 4.007.669.760 (`0,008095`); micro-batch 1 × grad_accum 8; dataset 338 linhas, 18 puladas > 8.192 → 320 efetivas; 80 optimizer steps, loss 0,678026 → 0,374578; peak VRAM 23,888 GB; 2.335.708 tokens vistos em 3.277,58 s (712,6 tok/s); custo computacional 9,10 CU¹.

¹ Valor do brief original; `train_metrics.json` não registra CU.

**Dev gate pareado** (`custom_v4`, n = 18, cap 4.096, HF, L2 `per_loop`; `f1b_a100_8k_q18_4k.json` vs `base_l2_q18_4k.json`): load_s 31,3 vs 3,9; wall_s 1.715,5 vs 2.054,5; 30,3 vs 30,9 tok/s (F1b vs Base).

| Métrica | F1b (merged) | Base L2 | Δ |
|---|---:|---:|---:|
| pass@1 | 0,3889 (7/18) | 0,3889 (7/18) | 0,0 pp |
| CoT mean / median | 2.862,17 / 4.096 | 3.509,28 / 4.096 | −18,4% (derivado) |
| Total mean / median | 2.884,78 / 4.096 | 3.531,56 / 4.096 | −18,3% (derivado) |
| Truncation / Empty-CoT | 61,11% (11/18) / 11,11% | 61,11% / 0% | 0,0 pp / +11,11 pp |

Por tier (n = 6): easy 1,0 = 1,0 com CoT −71,5% (690,0 vs 2.419,17) e empty-CoT 33,33% (2/6); medium 0,1667 = 0,1667 com CoT −5,3%; hard 0/0, 100% truncado nos dois.

Stats pareadas (`docs/status/PAIRED_STATS.md`, bootstrap 10.000, seed 42): pass@1 empatado (7/0/0/11, McNemar p = 1,000); CoT overall −647,1 [IC95 −1.098,9; −254,7], razão 0,816 [0,658; 0,933], sign p = 0,016; easy −1.729,2 [−2.340,2; −1.203,8], sign p = 0,031; speedup de wall 1,20×.

> **Caveat obrigatório — NÃO publicável como resultado final.** 11/18 truncaram no cap 4.096 nos dois modelos; 0,3889 vs 0,3889 é censurado por orçamento. Final exige suíte 126, `max_new_tokens = 81920` e LCB/HE+/MBPP+ via `eval_gate`, pareado. Referência F0 (`custom_v3`, 126, cap 81.920): Base L2 pass@1 = 0,9127, CoT mean = 10.460; L1 0,8492/12.304 — níveis **não** comparáveis ao gate de 4.096.

## 3. F1c — Dr. GRPO (s10) e dev gate censurado

**Treino** (`checkpoints/f1c_lora_r16_s10/grpo_metrics.json`, L4): init LoRA `f1b-adapter`, `steps_target = 10`, `group_size = 4`, `max_new_tokens = 2048`, `lr = 5e-06`, `kl_beta = 0.04`, `len_alpha = 0.3`, `l_ref = 1024`, `free_tokens = 512`, `lam = 0.2`, vantagem Dr. GRPO `r_i − mean(r)` (sem std), `seed = 42`; dataset 40/40 usable; 10 optimizer steps, 48 rollouts (40 treinados; 2 grupos zero-variance ×4 pulados); elapsed 6.196,32 s; peak VRAM 13,848 GB; `first_pass_rate → last_pass_rate` 0,5 → 0,75 e passing tokens 320,5 → 558,0 — **não** é melhora pareada (tasks distintas por step). KL/step treinado: min 0,000374 (step 7), max 0,000858 (step 8). Veredito do treino: **DONE (smoke 10-step em L4)**; veredito de gate em §3–§4.

**Dev gate pareado** (`f1c_s10_q18_4k.json`, mesmo protocolo censurado do §2): load_s = 36,7, wall_s = 1.480,1, 32,1 tok/s.

| Scope | pass@1 F1c vs Base | CoT mean F1c vs Base (Δ) | Total mean (Δ) | Empty-CoT | Wall speedup |
|---|---|---|---|---|---|
| overall n = 18 | 0,3889 (7/18) = Base/F1b | 2.615,8 vs 3.509,3 (−25,5%; IC95 [−1.439,0; −370,9]; sign p = 0,016) | 2.642,8 vs 3.531,6 (−25,2%) | 0→33,3% | 1,39× |
| easy n = 6 (6/6) | 1,0 = Base | 0,0 vs 2.419,2 (**−100%**; sign p = 0,031) | 74,2 vs 2.479,2 (**−97,0%**) | 0→**100% (6/6 nothink espontâneo)** | **23,27×** |
| medium n = 6 (1/6) | 0,1667 = Base | 3.751,3 vs 4.012,7 (−6,5%) | 3.758,3 vs 4.019,5 (−6,5%) | 0% | 1,03× |
| hard n = 6 (0/6) | 0,0 = Base | 4.096 vs 4.096 (100% truncado @4.096) | idem | 0% | 1,04× |

Pass: 18/18 concordantes com Base e F1b (7 both-pass, 0 discordantes, McNemar p = 1,000). O mesmo caveat de censura do §2 vale para `pass@1`; o ganho publicável neste gate é compressão/latência no easy sem perda de `pass@1` pareada. Decisão no dev gate: **APPROVED / KEEP** — mas o veredito OOD (§4) é **CONDITIONAL / OVER-COMPRESSED** e prevalece para a fase.

## 4. Gate OOD oficial — F1c s10 merged (vLLM) vs F0 Base L2

Fontes: `results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json`, `f1c_perturb_n12.json`, `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md`. Base = linhas 9–10 do `eval_gate` do F0 (`results.jsonl`). Protocolo: HE+ (n = 164) e MBPP+ (n = 378), cap 16.000, `T = 1.0/top_p = 0.95/seed = 42`, L2. `empty_cot ≡ n_cot_tokens == 0`; trunc F1c = 0% nos dois benches (Base HE+ 0%, MBPP+ 1,32% = 5/378). McNemar pareado: **N/A** — não existe JSONL por problema da Base para HE+/MBPP+; Δpass@1 abaixo é não-pareado.

| Bench | Base L2 pass@1 (CoT/Total) | F1c pass@1 (Δ) | CoT mean (Δ) | Total mean (Δ, speedup) | empty_cot | tok/s |
|---|---|---|---|---|---|---|
| HE+ (n = 164) | 0,9024 (5.315,6 / 5.465,6) | 0,8598 (**−4,27 pp**, −7 problemas) | 958,8 (**−81,96%**) | 1.226,0 (**−77,57%**, **4,46×**) | 47,56% | 141,2 |
| MBPP+ (n = 378) | 0,7857 (4.150,0 / 4.216,0) | 0,7222 (**−6,35 pp**, −24 problemas) | 707,8 (**−82,95%**) | 853,8 (**−79,75%**, **4,94×**) | 48,68% | 178,4 |

**Autópsia do `nothink` prematuro** (recomputada dos JSONL brutos):

- HE+: thinking (n = 86) **93,02%** vs nothink (n = 78) 78,21%; **73,9%** das falhas (17/23) em empty-CoT; Fisher p = 0,0072.
- MBPP+: thinking (n = 194) **84,02%** vs nothink (n = 184) 59,78%; **70,5%** das falhas (74/105) em empty-CoT; Fisher p = 1,7e-7.
- Sem truncamento em nenhum grupo: são respostas diretas erradas, não cortes de orçamento. Falhas são bimodais (mediana de CoT = 0, com cauda longa até ~9,5–10,4k quando pensa e erra mesmo assim).

> **Verdict: CONDITIONAL / OVER-COMPRESSED.** Compressão de **4,46×–4,94×** em tokens totais e subgrupo thinking **acima** da Base L2 (HE+ 93,02% vs 90,24%; MBPP+ 84,02% vs 78,57% — subgrupo auto-selecionado, não alegação causal), mas ~48% dos problemas OOD caem em `nothink` prematuro, que explica **70,5–73,9% das falhas** e a queda overall de **−4,27 pp / −6,35 pp**. Suspeito: a pressão de comprimento do GRPO (`len_alpha = 0.3`) recompensando o modo `nothink` herdado do F1b sem porta de dificuldade. Exige ablação OOD do F1b (pré-GRPO) e/ou F1c-v2 com `len_alpha = 0.1` ou guarda inference-time para `</think>` (§5).

## 4.1 Bateria OOD L4 de 2026-12-20 — F1b OOD, guarda de 16 tokens e Pareto

Fonte: `results/eval_out/night1_ablations/{f1b_ood,f1c_guard16}_*_summary.json` (mesmo gate do §4: vLLM, cap 16.000, `T = 1.0/top_p = 0.95/seed = 42`, L2; Base = F0 gate, McNemar pareado N/A).

| Braço | HE+ pass@1 | HE+ total tok (×) | HE+ empty | MBPP+ pass@1 | MBPP+ total tok (×) | MBPP+ empty |
|---|---:|---:|---:|---:|---:|---:|
| Base L2 (F0 gate) | 90,24% | 5.465,6 (1,00×) | 0,0% | 78,57% | 4.216,0 (1,00×) | 0,0% |
| F1b SFT puro (pré-GRPO) | 86,59% | 1.259,2 (4,34×) | **43,9%** | 72,49% | 1.071,6 (3,93×) | **40,5%** |
| F1c SFT+GRPO (§4) | 85,98% | 1.226,0 (4,46×) | 47,6% | 72,22% | 853,8 (4,94×) | 48,7% |
| **F1c + Think-Guard 16** | **91,46%** | 2.219,9 (2,46×) | **0,0%** | **78,57%** | 1.767,2 (2,39×) | **0,0%** |

Truncamento: 0,0% em todas as linhas exceto Base MBPP+ (1,32%, 5/378). F1b thinking subgrupo: HE+ 95,65% (n = 92) e MBPP+ 81,33% (n = 225); F1c no §4: 93,02% / 84,02%.

**Aberração discriminante resolvida (era o §5.3):** o F1b pré-GRPO já tem `empty_cot` de **43,9% / 40,5%**, praticamente o do F1c (47,6% / 48,7%). Logo o `nothink` prematuro vem majoritariamente do **estágio `nothink` do SFT** (78 exemplos, 23,08% da mistura da F1a), não do `len_alpha` do GRPO. O caminho é retreinar a mistura (ou treinar um modo de pensar), não só mexer no `len_alpha`.

**Think-Guard 16** (`2-stage-logit_bias`, inference-time, **zero retreinamento**): força no mínimo 16 tokens de raciocínio antes de permitir `</think>` (`min_think_tokens = 16` no JSON; `n_thinking = 164/378`). Resultado:

- HE+: **91,46%**, **+1,22 pp** vs Base, com **2,46×** menos tokens (−59,4%) e 0% empty/trunc.
- MBPP+: **78,57%**, **0,00 pp** (empate exato com a Base), com **2,39×** menos tokens (−58,1%) e 0% empty/trunc.
- vs F1c: **+5,48 pp** (HE+) / **+6,35 pp** (MBPP+), ao custo de 1,81× / 2,07× mais tokens.

> **Verdict: APPROVED / STRICT PARETO DOMINANCE nos dois benchmarks OOD.** Acerto ≥ Base (estritamente maior em HE+, igual em MBPP+) com ~58–59% menos tokens totais, sem truncamento nem empty-CoT. É um ganho limpo de curva acerto × tokens, obtido por guarda de inferência — não por treino. Caveat: não pareado por problema contra a Base (McNemar N/A); a guarda precisa ser re-medida no gate final pareado.

## 5. O que fica, o que foi refutado, o que avançou

### 5.1 Resultados negativos / refutados (honestos)

- **F2 — probe direto refutado.** `f2_adaptive_f1b_n6_2k.json` (`probe = direct`, `conf_thresh = 0.85`, n = 6, cap 2.048, greedy): `direct_top1_agreement_with_final` **0,0%**, `l1_exit_rate` **0,0%**, effective_layers/tok inalterado (116,94), decode 6,02 vs 6,02 tok/s (**1,00×**). Causa: `h_loop1` precede o bloco de saída de 16 layers; `lm_head(h_loop1)` zero-shot está desalinhado com a distribuição final. **REFUTED** (negativo limpo) — loops adaptativos por probe direto não avançam assim.
- **Move 37 — gate geodésico ingênuo refutado.** `mean_cos_in_l1` 0,036–0,038 (quase ortogonal): a hipótese de que o estado após o loop 1 já está geometricamente “perto” do final não se sustenta.
- **Floodgates K = 8 — rejeitado.** `floodgates_bench.json` (`draft_k = 8`, n = 4, cap 256): acceptance 0,1387 (13,87%), accepted/verify 1,0978, speedup de decode **0,53×** (0,527×), `token_match` 0,3291; por prompt 0,484–0,557×. O custo draft/verify não se paga; a teoria ~90,5% (a ≈ 0,9) não se realizou. **REJECTED.** (O JSON registra `config.steps = 200`, não 150 como dizia um brief antigo.)
- **F1c OOD condicional (§4):** compressão real, mas over-compressed via `nothink` — não é ganho limpo de curva acerto × tokens.
- **F1b OOD (§4.1):** o SFT puro já reproduz ~40–44% de empty-CoT; a hipótese de que o GRPO criava o `nothink` prematuro **não se sustenta** como causa principal.

### 5.2 Resultados promissores

- **Think-Guard 16 sobre F1c — APPROVED / PARETO DOMINANCE (§4.1).** HE+ 91,46% (+1,22 pp vs Base) a 2,46× menos tokens; MBPP+ 78,57% (empate exato) a 2,39× menos tokens; 0% empty/trunc nos dois. Guarda inference-time (`2-stage-logit_bias`, mínimo 16 tokens de think), zero retreinamento.
- **Move 37 `l1_think_l2_code` sobre F1b — KEEP\*.** `move37_f1b_n6_2k.json` (n = 6 built-in, cap 2.048, greedy, `last_loop`): effective_layers/tok **116,94 → 81,64 (−30,2%)**, `l1_exit_rate` 0,832 (83,2%), decode 5,85 → 8,31 tok/s (**1,42×**), wall 194,16 s → 149,05 s (**1,30×**). Speedup verificado no JSON; o gate OOD n = 9 rodou depois (`move37_f1b_ood9_summary.json`): 0/9 passes nos dois modos, 55,6% truncado no L2 (cap 2.048), decode 5,32 → 7,77 tok/s (**1,46×**), layers 149,13 → 101,91 (**−31,6%**) — **ganho de velocidade, `pass@1` não demonstrável** (cap censurado, 0 passes).
- **Lossless HF decode.** Sliding-window KV cap 1024 (`sliding_window = 1024` em `lib/dory.py`, via `max_window`/máscara) + SDPA `enable_gqa = True` (detecção em `_detect_sdpa_enable_gqa`) + `logits_to_keep = 1` (forward em `lib/dory.py`; uso em `lib/gen.py`). Paridade CPU reportada no brief: ≤1,49e-8 fp32 (0,0 para `logits_to_keep = 1`). Presença no código verificada em disco; o número de paridade não tem JSON-fonte listado — citar como otimização sem perda declarada, não como medição arquivada.

### 5.3 Próximo teste discriminante (pré-registrado; executado em 2026-12-20)

~~Rodar o F1b merged (pré-GRPO)...~~ **Executado em 2026-12-20 (§4.1):** F1b empty 43,9% / 40,5% ≈ F1c 47,6% / 48,7% ⇒ a causa principal é o estágio `nothink` do SFT, não o `len_alpha`. Caminho revisado: (a) retreinar a mistura SFT sem (ou com menos) `nothink` e/ou treinar um modo de pensar; (b) manter a **Think-Guard 16** como ganho Pareto imediato e re-medir no gate pareado; (c) opcional F1c-v2 com `len_alpha = 0.1` + penalidade empty-and-wrong só como controle secundário. Barra de sucesso da mistura: `empty_cot ≤ 10%`, ambos os benches ≥ Base e ≥50% de redução de tokens. Barra da guarda: manter ≥ Base com guarda no gate pareado por problema.

**Pendentes:** `custom_quick` 126 não-censurado e Move 37 OOD pareado com cap suficiente (o n = 9 rodou a 2.048, sem passes).

## 6. Contaminação e anti-benchmaxxing

Auditoria 0-CU local (`docs/status/CONTAMINATION_AUDIT_2026-12-16.md`): treino (338 SFT + 40 sweetspot + 500 pool; 500 prompts únicos normalizados) vs suíte custom OOD (quick 126 / full 504).

- **Suíte custom: nenhuma contaminação encontrada.** 0 matches exatos normalizados; 0 pares acima de 0,2 em Jaccard/containment a 8- e 13-grams (13-gram: 0 shingles compartilhados; max Jaccard 0,0019); o único 8-gram compartilhado é a frase genérica *“one can be obtained from the other by”* entre problemas não relacionados.
- **Assinaturas:** 0 de 17 `entry_point`s OOD aparecem em qualquer prompt de treino; namespaces disjuntos (`taco/*` vs `easy|medium|hard/*`).
- **HE+/MBPP+: não avaliável localmente** — sem prompts em disco e sem `evalplus` instalado; tratar como **desconhecido**, não limpo, até rodar contra os conjuntos EvalPlus reais.
- **Anti-benchmaxxing (dev gates):** sem passes degenerados nos campos registrados (`passed & error_type` = 0; `passed & truncated` = 0); as 11 falhas são `EmptyCode` truncado a 4.096. Cheating por código é **não verificável** nesses arquivos (`answer_text` não salvo) — veredito cobre só o registrado.
- **MaxxBench Perturb** (`f1c_perturb_n12.json`, n = 12, cap 8.192): pass@1 0,3333 → 0,3333 (Δ = 0,0 pp), `total_mean_ratio = 0,9989` — nenhuma evidência de overfit à cosmética do prompt. Caveats: n = 12 sem poder; 58–67% truncam a 8.192 (dominado por truncamento); linhas por problema perturbadas não foram coletadas. É “sem evidência de benchmaxxing”, não prova de robustez.

## 7. Leituras que orientam a F2/F3

- **O eixo de tokens já mordeu:** CoT −82–83% no OOD oficial e dev gates com −18% (F1b) a −25,5% (F1c) de CoT mean sob censura — mas o gargalo saiu do orçamento e foi para o **modo** (`nothink` vs thinking). Comprimir sem porta de dificuldade troca truncamento por erro direto.
- **Loops adaptativos não vêm de probe zero-shot:** o probe direto em `h_loop1` tem 0% de concordância; o que funcionou em velocidade foi a política rígida `l1_think_l2_code` do Move 37 (ainda sem `pass@1` OOD). F2 precisa de cabeça de parada treinada/calibrada, não de `lm_head` improvisado no meio do bloco.
- **Speculação draft/verify nesta pilha não se paga** (Floodgates 0,53×): não insistir em K grande sem acceptance muito maior.
- **A F1 não fecha a fase sozinha:** falta o gate final não-censurado (126/81.920 + públicos pareados, com Base por problema para McNemar) e a ablação F1b-vs-F1c do §5.3 antes de declarar a curva acerto × tokens superior à do F0 em HE+/MBPP+.

## 8. Onde cada número mora

| O quê | Fonte |
|---|---|
| Dataset F1a (339 solved / 338 exemplos) | `data/f1a/stats_339.json` |
| Treino F1b LoRA r = 16 | `checkpoints/f1b_lora_r16_a100_8k/train_metrics.json` |
| Dev gates censurados (F1b, Base, F1c) | `results/eval_out/{f1b_a100_8k_q18_4k, base_l2_q18_4k, f1c_s10_q18_4k}.json` + `docs/status/PAIRED_STATS.md` |
| Treino F1c Dr. GRPO s10 | `checkpoints/f1c_lora_r16_s10/grpo_metrics.json` |
| Floodgates K = 8 (rejected) | `checkpoints/floodgates_dory_k8/floodgates_bench.json` |
| Move 37 / F2 probe | `results/eval_out/move37_f1b_n6_2k.json`, `f2_adaptive_f1b_n6_2k.json` |
| Lossless HF decode | `lib/dory.py` (sliding-window KV, GQA, `logits_to_keep`), `lib/gen.py` |
| OOD vLLM F1c + perturb + autópsia | `results/eval_out/vllm_ood_f1c/`, `f1c_perturb_n12.json`, `docs/status/OOD_AUTOPSY_F1C_2026-12-16.md` |
| Contaminação / anti-benchmaxxing | `docs/status/CONTAMINATION_AUDIT_2026-12-16.md` |
| Bateria OOD L4 2026-12-20 (F1b OOD, Guard 16, F3 prompt/LoRA) | `results/eval_out/night1_ablations/*_summary.json`; [RESULTADOS_F3.md](RESULTADOS_F3.md) |
| F3 fundação 0-CU (auditoria tokenizer, poda estrutural, GBNF/parser, testes) | `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`; `data/f3/stats_f3_noempty.json` |
| Ledger completo (fontes e discrepâncias) | `docs/status/MEGAZORD_LEDGER_2026-12-15.md` |

**Saldo CU (2026-12-16): 161,65 CU, 0 sessões ativas** (`dory-vllm-l4` gastou 7,38 CU e foi reclamada pelo Colab antes de concluir `custom_quick` 126 e Move 37 OOD n = 9). Supersede 169,26 CU (2026-12-15).

**F3 fundação 0-CU concluída (2026-12-16, sem alegação de geração treinada):** auditoria com tokenizer real Dory 131K (`docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`; 338 traces, 1.037.365 tokens de think): trocas lexicais sozinhas salvam só **−1,66%** combinado (14 regras intuitivas rejeitadas pelo BPE, não aplicadas). Poda estrutural-telegráfica (`scripts/build_f3_structural_sft.py`): **−49,56%** em tokens Dory exatos (1.037.365 → 523.266), 747 rascunhos fenced removidos do `<think>`, respostas bit-idênticas 338/338 (260/260 no `data/f3/f3_structural_noempty_260.jsonl`, 260 linhas, 0 empty-CoT). Gramática GBNF `docs/f3/f3_dsl_v1.gbnf`, parser/reverse-parser `lib/f3_dsl.py`, testes `tests/test_f3_dsl.py` **17/17 PASS**. Média non-empty CoT na auditoria: 3.989,9 (3.990,0 no F1a = arredondamento de 0,1 token).

**Próximo passo (2026-12-20):** a Think-Guard 16 é o achado Pareto-dominante da bateria (§4.1) e deve ir para o gate pareado por problema. O F1b OOD mostrou que o `nothink` prematuro nasce no SFT (§5.3), então a próxima alavanca é a mistura de treino, não o `len_alpha`. A F3 segue em [RESULTADOS_F3.md](RESULTADOS_F3.md) (prompt telegráfico promissor; LoRA estrutural negativo).
