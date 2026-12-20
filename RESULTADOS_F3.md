# F3: Linguagem otimizada (DSL) — fundação 0-CU, prompt telegráfico e LoRA estrutural (resultado)

Concluído em 2026-12-20 (bateria OOD L4 `night1_ablations`). Os números de referência continuam sendo os do Dory L2 em [RESULTADOS_F0.md](RESULTADOS_F0.md); o resultado consolidado da F1 (SFT/GRPO/guarda) está em [RESULTADOS_F1.md](RESULTADOS_F1.md) §4.1. Fontes factuais: `results/eval_out/night1_ablations/*_summary.json`, `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (§4.9), `docs/status/STATUS_2026-12-20.md`, `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md` e `docs/f3/F3_DSL_SPEC_v1.md`. Nenhum número deste arquivo deve ser citado fora do protocolo declarado.

> **Aviso sobre protocolos.**
> 1. **Gate OOD oficial (este arquivo):** HE+ (n = 164) e MBPP+ (n = 378) via **vLLM**, `max_new_tokens = 16000`, `T = 1.0`, `top_p = 0.95`, `seed = 42`, L2, backend vLLM. Mesma família de amostragem do `eval_gate` do F0.
> 2. **Dev gates censurados** (`custom_v4`, n = 18, cap 4.096, HF, 61,11% truncado) **não** são comparáveis a este gate. Níveis absolutos entre caps ou entre `custom_v1`–`v4` e q18 vs 126 não são comparáveis.
> 3. `empty_cot ≡ n_cot_tokens == 0` (com `</think>` presente e sem truncamento); truncado = erro.

**Configuração fixa:** Dory L2, vLLM, `T = 1.0`, `top_p = 0.95`, `top_k = 0`, `presence_penalty = 0.0`, `seed = 42`, cap 16.000. Base = F0 Base L2 gate (`results.jsonl`, linhas 9–10). **McNemar pareado N/A** contra a Base: não existe JSONL por problema da Base em HE+/MBPP+; os Δ abaixo são não-pareados.

## 1. Fundação F3 0-CU (2026-12-16, recapitulada)

Sem alegação de geração treinada; só medição sobre os 338 traces da F1a, com o tokenizer real Dory 131K.

| Etapa | Resultado | Fonte |
|---|---|---|
| Auditoria lexical | trocas de frase sozinhas: **−1,66%** (1.037.365 → 1.020.129 tokens); 14 regras intuitivas rejeitadas pelo BPE | `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md` |
| Poda estrutural-telegráfica | **−49,56%** em tokens Dory exatos (1.037.365 → 523.266); 747 blocos fenced removidos do `</think>`; respostas bit-idênticas 338/338 | `scripts/build_f3_structural_sft.py`, `data/f3/stats_f3*.json` |
| Variante no-empty | `f3_structural_noempty_260.jsonl`: 260 linhas, 0 empty-CoT | `data/f3/` |
| Gramática + parser | GBNF `docs/f3/f3_dsl_v1.gbnf`; parser/reverse-parser `lib/f3_dsl.py`; `tests/test_f3_dsl.py` **17/17 PASS** | repo |

A leitura: o ganho grande da F3 é **estrutural** (remover rascunhos de código e filler), não lexical. Trocar sinônimos está quase esgotado (<2,5% de teto medido).

## 2. Bateria OOD L4 (2026-12-20) — contexto de todos os braços

Fonte: `results/eval_out/night1_ablations/*_summary.json`. Cada braço é um modelo diferente; a comparação é contra a Base gate do F0 (não pareada) ou entre braços (também não pareada, problemas iguais mas sem JSONL por problema da Base).

| Braço | HE+ pass@1 | HE+ total tok | HE+ × | HE+ empty | MBPP+ pass@1 | MBPP+ total tok | MBPP+ × | MBPP+ empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base L2 (F0 gate) | **90,24%** | 5.465,6 | 1,00× | 0,0% | **78,57%** | 4.216,0 | 1,00× | 0,0% |
| F1b SFT puro | 86,59% | 1.259,2 | 4,34× | 43,9% | 72,49% | 1.071,6 | 3,93× | 40,5% |
| F1c SFT+GRPO | 85,98% | 1.226,0 | 4,46× | 47,6% | 72,22% | 853,8 | 4,94× | 48,7% |
| F1c + Think-Guard 16 | **91,46%** | 2.219,9 | 2,46× | 0,0% | **78,57%** | 1.767,2 | 2,39× | 0,0% |
| **F1b + F3 prompt telegráfico (zero-shot)** | **88,41%** | 1.597,6 | **3,42×** | 0,0% | — | — | — | — |
| **F3-Structural-Clean LoRA (r = 16)** | **84,76%** | 1.171,6 | **4,67×** | 0,0% | **70,11%** | 934,2 | **4,51×** | 0,0% |

Guard 16 e a leitura de Pareto estão em [RESULTADOS_F1.md](RESULTADOS_F1.md) §4.1; aqui ficam os dois braços específicos da F3.

## 3. F3 prompt telegráfico zero-shot (F1b + system prompt)

Prompt: raciocinar só em `</think>`, forma telegráfica simbólica (`SPEC: / INV: / ALGO: / EDGE:`), sem filler em inglês, `->`/`=>`, depois só código Python limpo.

| Métrica (HE+, n = 164) | Valor |
|---|---:|
| pass@1 | **88,41%** (145/164) |
| CoT mean / Total mean | 1.436,3 / **1.597,6** |
| Speedup em tokens totais vs Base | **3,42×** (−70,8%) |
| Δ vs Base | **−1,83 pp** |
| Empty-CoT / truncamento | **0,0% / 0,0%** |
| tok/s | 310,4 |

**Leitura:** o prompt zera o `nothink` prematuro (0% empty) sem treino, e com 88,41% fica **1,83 pp abaixo** da Base usando 3,42× menos tokens. Contra o F1b sem prompt (86,59% a 1.259,2 tok), o prompt **ganha +1,82 pp** gastando +26,9% tokens. Só HE+ foi rodado; MBPP+ não tem medição deste braço.

## 4. F3-Structural-Clean LoRA (r = 16) — resultado negativo honesto

Treino: `f1b_sft_lora_colab` sobre `data/f3/f3_structural_clean_260.jsonl`; LoRA r = 16, alpha 32, dropout 0,05, `max_seq_len = 4.096`, 2 epochs, `lr = 0.0002`, seed 42; 260 linhas → 44 puladas por comprimento → **216 exemplos efetivos** (546.663 tokens, 412.042 assistant); 54 optimizer steps, loss 1,294333 → 1,017121; L4, peak VRAM 15,695 GB; 1.093.326 tokens em 4.232,92 s (258,3 tok/s). O corpus foi podado com a DSL heurística (poda estrutural de fenced drafts), e o resultado tem **0% de empty-CoT nos dois benches**.

| Métrica | HE+ (n = 164) | MBPP+ (n = 378) |
|---|---:|---:|
| pass@1 | **84,76%** | **70,11%** |
| CoT mean / Total mean | 1.014,3 / **1.171,6** | 860,0 / **934,2** |
| Speedup em tokens totais vs Base | **4,67×** (−78,6%) | **4,51×** (−77,8%) |
| Empty-CoT / truncamento | 0,0% / 0,0% | 0,0% / 0,0% |
| tok/s | 291,5 | 386,5 |

**Δ de acurácia (o ponto do resultado):**

| Comparação | HE+ | MBPP+ |
|---|---:|---:|
| vs F1b SFT puro | **−1,83 pp** | **−2,38 pp** |
| vs F1c SFT+GRPO | −1,22 pp | −2,11 pp |
| vs F1b + F3 prompt zero-shot | **−3,66 pp** | (não medido) |

**Veredito: NEGATIVE RESULT (honesto).** Zerar o empty-CoT por poda heurística da linguagem **degrada** a acurácia: o LoRA é mais barato em tokens (4,51×–4,67×) mas perde acurácia contra o F1b, contra o F1c e contra o próprio prompt zero-shot da F3. O 0% de empty-CoT não é ganho se o acerto cai. A hipótese "estrutura limpa compensa" não se sustentou neste treino.

## 5. O que fica, o que foi refutado, o que avançou

### 5.1 Refutado / negativo

- **F3-Structural-Clean LoRA (§4):** 0% empty-CoT ao custo de −1,83 pp (HE+) / −2,38 pp (MBPP+) vs F1b e −3,66 pp (HE+) vs o prompt F3. **NÃO promovido.**
- **DSL lexical como alavanca principal (§1):** teto medido de −1,66%; 14 regras intuitivas rejeitadas pelo BPE. O ganho é estrutural, não sinonímico.

### 5.2 Promissor

- **F3 prompt telegráfico zero-shot (§3):** 88,41% HE+ com 0% empty e 3,42× menos tokens, sem nenhum treino. É a forma mais barata de supressor de `nothink` já medida (todas as 164 linhas pensam), e a ponte natural para a guarda de 16 tokens do §4.1 do RESULTADOS_F1.
- **Corpus estrutural −49,56%:** base pronta para um treino futuro com objetivo explícito de preservar acurácia (o LoRA atual não preservou).

### 5.3 Próximo teste discriminante

Comparar, no mesmo gate OOD, `F1c + Guard 16` **com** e **sem** o prompt telegráfico F3, e treinar o corpus estrutural com a guarda ativa (o modelo aprende a pensar mais, não a calar). Barra pré-registrada: não cair abaixo da Base em nenhum dos dois benches com ≥50% de redução de tokens e `empty_cot = 0`.

## 6. Onde cada número mora

| O quê | Fonte |
|---|---|
| F3 prompt zero-shot HE+ | `results/eval_out/night1_ablations/f1b_f3prompt_he_plus_summary.json` |
| F3-Structural LoRA OOD HE+/MBPP+ | `results/eval_out/night1_ablations/f3_struct_ood_{he_plus,mbpp_plus}_summary.json` |
| Treino F3-Structural LoRA | `results/eval_out/night1_ablations/f3_train_metrics.json` |
| Guard 16 / F1b OOD / F1c OOD | `results/eval_out/night1_ablations/{f1c_guard16,f1b_ood}_*_summary.json`, `vllm_ood_f1c/` |
| Base L2 gate | `results/results.jsonl` (linhas 9–10), [RESULTADOS_F0.md](RESULTADOS_F0.md) |
| Auditoria do tokenizer + poda estrutural | `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`, `data/f3/stats_f3*.json` |
| Spec da DSL / gramática / parser | `docs/f3/F3_DSL_SPEC_v1.md`, `docs/f3/f3_dsl_v1.gbnf`, `lib/f3_dsl.py` |
| Ledger completo | `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (§4.9) |

**Próximo passo:** a F3 não fecha a fase sozinha. Falta o gate pareado por problema e um treino estrutural com guarda que não derrube acurácia; a guarda de 16 tokens (§4.1 do RESULTADOS_F1) é hoje o achado Pareto-dominante da bateria.
