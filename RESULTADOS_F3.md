# F3: Linguagem otimizada (DSL) — fundação 0-CU, prompt telegráfico e LoRA estrutural (resultado)

Concluído em 2026-12-20 (bateria OOD L4 `night1_ablations`). Os números de referência continuam sendo os do Dory L2 em [RESULTADOS_F0.md](RESULTADOS_F0.md); o resultado consolidado da F1 (SFT/GRPO/guarda) está em [RESULTADOS_F1.md](RESULTADOS_F1.md) §4.1. Fontes factuais: `results/eval_out/night1_ablations/*_summary.json`, `results/eval_out/wave3_fathom_move37/*`, `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (§4.9), `docs/status/STATUS_2026-12-20.md`, `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`, `docs/f3/FATHOM_CODE_DATASET_REPORT_2026-12-20.md` e `docs/f3/F3_DSL_SPEC_v1.md`. Nenhum número deste arquivo deve ser citado fora do protocolo declarado.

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

Fonte: `results/eval_out/night1_ablations/*_summary.json`, `results/eval_out/wave3_fathom_move37/*_summary.json` (Fathom-Code) e `results/eval_out/wave6_pareto_move37_f1d/*_summary.json` (Move 37 two-phase). Cada braço é um modelo diferente; a comparação é contra a Base gate do F0 (não pareada) ou entre braços (também não pareada, problemas iguais mas sem JSONL por problema da Base). O braço Move 37 two-phase é o **8º braço oficial** do gate OOD (542 problemas: 164 HE+ + 378 MBPP+).

**Convenção de camadas (canônica, vale para os 4 documentos).** A Dory tem 16 sublayers de entrada + 40·L recorrentes + 16 de saída, isto é **S(L) = 32 + 40·L** sublayers por posição → **72 / 112 / 192** para L = 1/2/4, equivalentes a **36 / 56 / 96** blocos de transformer a 2 sublayers por bloco. Toda cifra de "camadas efetivas" neste repositório (incluindo as médias medidas com prefill) se reporta a essa fórmula; a média medida inclui overhead de prefill e por isso não é o valor cru de S(L).

| Braço | HE+ pass@1 | HE+ total tok | HE+ × | HE+ empty | MBPP+ pass@1 | MBPP+ total tok | MBPP+ × | MBPP+ empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base L2 (F0 gate) | **90,24%** | 5.465,6 | 1,00× | N/A | **78,57%** | 4.216,0 | 1,00× | N/A |
| F1b SFT puro | 86,59% | 1.259,2 | 4,34× | 43,9% | 72,49% | 1.071,6 | 3,93× | 40,5% |
| F1c SFT+GRPO | 85,98% | 1.226,0 | 4,46× | 47,6% | 72,22% | 853,8 | 4,94× | 48,7% |
| F1c + Think-Guard 16 | **91,46%** | 2.219,9 | 2,46× | 0,0% | **78,57%** | 1.767,2 | 2,39× | 0,0% |
| **F1b + F3 prompt telegráfico (zero-shot)** | **88,41%** | 1.597,6 | **3,42×** | 0,0% | — | — | — | — |
| **F3-Structural-Clean LoRA (r = 16)** | **84,76%** | 1.171,6 | **4,67×** | 0,0% | **70,11%** | 934,2 | **4,51×** | 0,0% |
| **Fathom-Code LoRA (r = 16)** | **70,73%** | **352,7** | **15,50×** | **0,0%** | **56,61%** | **257,8** | **16,35×** | **0,0%** |
| **Move 37 Two-Phase (F1c + Guard16 + L1→L2)** | **89,02%** | 2.291,3 | **2,39×** (3,56× compute) | **0,0%** | **76,46%** | 1.704,3 | **2,47×** (3,76× compute) | **0,0%** |

Guard 16 e a leitura de Pareto estão em [RESULTADOS_F1.md](RESULTADOS_F1.md) §4.1; aqui ficam os braços específicos da F3 (estrutural e Fathom-Code) e o gate esférico do Move 37. A linha Fathom-Code vem de `results/eval_out/wave3_fathom_move37/` (mesmo protocolo vLLM L2: `T = 1.0`, `top_p = 0.95`, `top_k = 0`, `seed = 42`, cap 16.000).

**Move 37 Two-Phase vLLM (`F1c + Guard16 + L1→L2`, 8º braço oficial).** CoT gerado com `L = 1` (fase think) e código com `L = 2` (fase code), guarda de 16 tokens no `</think>`, mesmo protocolo vLLM (`T = 1.0`, `top_p = 0.95`, `top_k = 0`, `seed = 42`, cap 16.000):
- **HE+ (n = 164):** **89,02%** (146/164; −1,22 pp vs Base L2 90,24%), `total_mean = 2.291,3`, `cot_mean = 2.116,9`, `effective_sublayers_per_token = 75,04` (vs 112,0 a L2) → **3,56× menos computação que a Base L2**, `empty_cot = 0,0%`, `think_trunc = 9,76%` (16/164 no cap de 4.096; subconjunto fechado limpo 135/148 = 91,22%, truncado 11/16 = 68,75%), 270,3 tok/s.
- **MBPP+ (n = 378):** **76,46%** (289/378; −2,12 pp vs Base L2 78,57%), `total_mean = 1.704,3`, `cot_mean = 1.634,5`, `effective_sublayers_per_token = 73,64` → **3,76× menos computação que a Base L2**, `empty_cot = 0,0%`, `think_trunc = 7,67%` (29/378; fechado limpo 282/349 = 80,80%, truncado 7/29 = 24,14%), 390,7 tok/s.
- **Leitura:** o roteamento por fase recupera quase toda a acurácia da Base L2 gastando ~2,4× menos tokens (3,6–3,8× menos computação efetiva) com 0% de empty-CoT; o preço é −1,22/−2,12 pp e truncamento de ~8–10% da fase think. O Δ vs Base continua **não pareado** (sem JSONL por problema da Base).
- **Transparência do cap da fase 1 (auditoria):** a fase think rodou com `max_think_tokens = 4.096`, **não** com 16.000 (`max_new_tokens` só limita a fase 2), produzindo 9,76% (16/164) de truncamento em HE+ e 7,67% (29/378) em MBPP+. Esses truncamentos explicam essencialmente toda a queda: no subconjunto fechado-limpo (não truncado) o pass@1 é **91,22%** em HE+ e **80,80%** em MBPP+, contra 89,02% / 76,46% no total. Próximos passos de **alta prioridade**: re-rodar com cap de think em 16K e gerar o JSONL pareado por problema da Base L2 para McNemar.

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

## 5. Fathom-Code LoRA (r = 16) — compressão semântica extrema: negativo em acurácia, extremo de Pareto

Braço da Wave 3 (2026-12-20): SFT LoRA sobre o corpus cognitivo destilado `data/f3/fathom_code_sft_338.jsonl` (338 linhas, 0 puladas, 0 longas, 0 CoT descartada; 343.697 tokens, 135.739 assistant). O relatório do corpus está em `docs/f3/FATHOM_CODE_DATASET_REPORT_2026-12-20.md`: 338 linhas, 0 CoT vazio, 1.037.365 → 48.060 tokens Dory exatos (**−95,37%**; mediana 2.677 → 142; p90 197,3; máximo 272; 100% dentro da janela deslizante de 1.024).

Treino (`results/eval_out/wave3_fathom_move37/fathom_code_train_metrics.json`): `f1b_sft_lora_colab`, LoRA r = 16, alpha 32, dropout 0,05, 8 módulos-alvo, **32.440.320 parâmetros treináveis (0,81% de 4.007.669.760)**; 2 epochs, lr 0,0002, `max_seq_len = 4.096`, grad accum 8, micro-batch 1, seed 42; L4, peak VRAM 12,277 GB. **85 optimizer steps, loss 1,558657 → 0,448654, 0 micro-batches NaN**, 687.394 tokens em 1.912,87 s (359,4 tok/s). Convergência limpa.

Gate OOD oficial via vLLM (L2, `T = 1.0`, `top_p = 0.95`, `top_k = 0`, `presence_penalty = 0.0`, seed 42, cap 16.000):

| Métrica | HE+ (n = 164) | MBPP+ (n = 378) |
|---|---:|---:|
| pass@1 | **70,73%** (116/164) | **56,61%** (214/378) |
| Δ vs Base L2 | **−19,51 pp** | **−21,96 pp** |
| CoT mean / Total mean | 121,65 / **352,68** | 115,49 / **257,81** |
| Δ CoT vs Base | −97,71% | −97,22% |
| Speedup em tokens totais vs Base | **15,50×** (−93,55%) | **16,35×** (−93,89%) |
| Empty-CoT / truncamento | **0,0% / 0,0%** | **0,0% / 0,0%** |
| wall / tok/s | 141,47 s / 408,9 | 131,67 s / 740,1 |

**Leitura científica (negativa, honesta):** mesmo com **0% de empty-CoT** e convergência limpa, espremer um modelo 4B looped até ~115–122 tokens de CoT via SFT atravessa o **piso de computação serial** — o modelo deixa de simular/verificar o código passo a passo. É o extremo de Pareto da compressão de CoT num 4B: ~15,5×–16,35× menos tokens, mas −19,51 pp / −21,96 pp. Isso é consistente com (e ajuda a explicar por que) `F1c + Think-Guard 16` (**2,39×–2,46×**, **+1,22 pp** HE+ / **0,00 pp** MBPP+) ficar perto do joelho real de Pareto para compressão de CoT de eixo único num modelo 4B: a guarda recompra acurácia com tokens, enquanto a compressão semântica extrema paga em acurácia. Caveat: treino único, seed única, Δ não pareado (Base sem JSONL por problema) e subgrupo thinking auto-selecionado.

## 6. Move 37 spherical hyper-token gate (Exp B) — INCONCLUSIVO, e nota de execução (Exp C)

**Exp B (`move37_spherical_gate`, Colab L4):** 64 prompts, 109 spans, L = 2, `per_loop`, posições renumeradas, NLL em 32 tokens. Condições: C0 baseline full-span, C1 last-token, C2 first-token, C4 chordal mean, C5 Karcher mean, C6 shuffled mean e C7 random unit (controles negativos). Veredito: **INCONCLUSIVE**.

- **C4 chordal mean:** top-1 **94,50%**, top-5 **99,08%**, KL mediana **0,0023**, dNLL(32) **+0,0034**.
- **7/8 critérios pré-registrados GO aprovados**, incluindo GO-1a/1b (top-1/top-5), GO-2a/2b (KL mediana/p95), GO-3 (dNLL), GO-4 (C4 vence C1 com IC bootstrap pareado por prompt **[−0,0047, −0,0004]**) e GO-6 (cobertura de tipos de bloco).
- **Falhou GO-5 (controle negativo):** C6 shuffled mean tem KL mediana **0,0024** (razão **0,952** vs limiar ≤ 0,50) e C7 random unit atinge top-1 **92,66%**, KL **0,0028** — os controles negativos chegam perto do teto.
- Wilcoxon C4 vs C1: W = 2494,0, **p = 0,128** (não significativo apesar do IC bootstrap).

**Leitura:** com substituição de span único, o prefixo é redundante o suficiente para que até vetores embaralhados/aleatórios preservem quase toda a distribuição seguinte (efeito de teto). O teste não distingue o gate esférico de um controle trivial. Próximos testes esféricos devem (a) comprimir frações multi-span (50–80% do CoT), (b) medir dNLL nos tokens de código pós-`</think>`, e/ou (c) usar warm-start esférico ponderado por atenção + micro-treino.

**Exp B v2 (`move37_spherical_gate_v2`, Colab L4):** 48 prompts, K = 16 hyper-tokens, NLL em 64 tokens de código pós-`</think>`, L = 2. **Veredito: NO_GO.** Controles anti-teto **aprovados**: ANTI-CEILING-1 (C6 cross-shuffled: dNLL **+0,3111**, top-1 **58,33%**) e ANTI-CEILING-2 (C8 drop-CoT: dNLL **+0,3586**, top-1 **16,67%**) — o CoT é de fato usado.

- **A fronteira melhora:** C4 salience (média ponderada por saliência direcional) atinge top-1 **83,33%** e KL mediana **0,6723**, contra **54,17%** / **1,4719** da média chordal uniforme (C4 chordal) e **58,33%** / **1,0318** do C1 block-last. C4 salience vence C1 no IC bootstrap 95% pareado por prompt **[−0,0179, −0,0000]** (média pareada −0,0088; V2-2 PASS).
- **Mas o NLL de código não se recupera:** dNLL(code) **+0,2915** vs **+0,3111** do C6 cross-shuffled → só **6,3%** do gap recuperado (razão **0,937** > 0,50; **V2-1 FAIL**). A distribuição de código fica no nível do controle negativo, apesar da fronteira melhor.
- **Leitura:** isto é NO_GO definitivo para a média esférica zero-train no regime extremo de ~150:1 (K = 16 hyper-tokens por span). Próximo diagnóstico: varredura de Pareto *bottom-up* da razão de compressão (**2:1 → 32:1**), medindo dNLL no código em cada ponto, em vez de atacar direto o extremo.

**Exp B v3 (`move37_spherical_pareto_v3`):** 32 prompts, tamanhos de bloco fixos `m ∈ {2, 4, 8, 16, 32}`, NLL em 64 tokens de código pós-`</think>`, L = 2. **ANTI-CEILING PASS** (C8 drop-CoT dNLL **+0,4055**; todos os C6 cross-shuffled ≥ **+0,2873**) — o CoT é usado em todas as razões. **Curva de Pareto completa:**
- **m = 2:** C4 salience dNLL **+0,0549** (**90,9%** do gap), vencendo estritamente C_keep_top1 **+0,0740** (87,7%) com IC 95% pareado **[−0,0294, −0,0083]** → **superposição esférica construtiva** (média vence poda).
- **m = 4:** joelho de Pareto (**60,0%** salience vs **62,1%** prune; **TIE**, IC **[−0,0024, +0,0171]**).
- **m = 8:** cai para **25–28%** de recuperação (TIE, IC **[−0,0095, +0,0269]**).
- **m = 16:** **inversão de fase** (**PRUNING_WINS**; C_keep_top1 **+0,2375** / 18,2% vs C4 salience **+0,2577** / 11,3%; IC **[+0,0005, +0,0425]**).
- **m = 32:** colapso (**3,7%** salience vs **5,5%** prune; TIE).

**Leitura:** a compressão esférica por média é **construtiva** na faixa rasa (m = 2, onde cada hyper-token agrega informação complementar), neutra no joelho (m = 4–8) e vira **destrutiva** a partir de m = 16, onde a poda top-1 passa a vencer a média. É a transição de fase construtivo → destrutivo da superposição, agora medida ponto a ponto em vez de atacada no extremo.

**Exp B v4 (`move37_adaptive_v4`, 24 prompts, 0 treino, L = 2):** três hipóteses, **T1/T2/T3 = NO-GO**.
- **T1 (NO-GO) — âncoras adaptativas + merge esférico vs hard drop vs fixo v3.** Os blocos fixos (`C_fixed_v3`) recuperam **90,0%** a `2:1` e **56,6%** a `4:1`; as 6 variantes adaptativas (surprise/angle/hybrid × A sphere-merge / B hard-drop) a `4:1` ficam em **41,3%–47,5%**, todas **perdendo** do fixo com IC 95% pareado inteiramente `> 0` (ex.: A|angle `[+0,0003, +0,0570]`, B|surprise `[+0,0247, +0,0735]`). O salto angular (`angle`, **88,5%** a `2:1`) vence a surprise crua (**74,3%**): tokens de baixa surprise frequentemente carregam conclusões/resultados previsíveis, e âncoras irregulares criam merges destrutivos de `15–50` tokens + descontinuidades de RoPE. O merge esférico (`A`) iguala ou vence o hard drop (`B`) com KL muito menor (ex. a `4:1`: KL 0,0049 vs 0,0047 em angle, mas 0,0166 vs 0,1075 em surprise).
- **T2 (NO-GO) — profundidade recorrente vs superposição.** A `4:1`, `L = 1/2/4` é plano: fixo **62,8% / 66,4% / 65,0%**; adaptativo **53,2% / 57,0% / 56,5%**. Não há lei `m = L` (`2:1 ↔ L=2`); loops extras a zero-treino não desfazem a superposição esférica.
- **T3 (NO-GO) — loops verticais substituindo filler descartado.** 48/48 spans de baixa surprise degradaram o NLL dos próximos 16 tokens quando descartados. Subir para `L=4` (IC `[-0,0647, -0,0057]`) e `L=6` (`[-0,0668, -0,0039]`) deu melhora real e estatisticamente significativa, mas só **1,3%** de recuperação (mediana L=4 **1,28%**, L=6 **1,21%**) — muito abaixo dos **50%** exigidos sem treino.

**Exp B v5 (`wave8_spherical_gate_v5`, gate esférico aprendido):** 64 prompts de treino / 24 de validação, `max_cot = 3.072`, 2 epochs, LoRA r = 8, NLL em 64 tokens de código, L = 2. `C0 = 0,0280`, `C8 = 0,3586`. Recuperação do gap por razão de compressão (uniform_trained): **91,5%** a 2:1, **73,8%** a 4:1, **58,6%** a 8:1, **51,9%** a 16:1, **49,0%** a 32:1; learned_gate_trained: **92,4% / 73,9% / 59,1% / 52,0% / 48,6%**. Veredito `GO` (≥90% até R=2), mas o IC 95% pareado learned−uniform a 2:1 é **[−0,0074, +0,0003]**, que inclui zero: o gate aprendido **não** supera significativamente a média uniforme treinada. Fonte: `results/eval_out/wave8_spherical_gate_v5/spherical_gate_v5.{md,json}`.

**Exp B v5b (`wave8_spherical_gate_v5b`):** 122 prompts de treino / 24 de validação, `max_cot = 4.096`, 3 epochs, LoRA r = 16, `--gate-max-rounds 5`. `C0 = 0,0112`, `C8 = 0,2633`. Curva de escala da média uniforme treinada (`val_epoch_log.jsonl`, R = 4: 82,2% → 86,2% → 88,2% nos epochs 0→2; R = 8: 72,1% → 75,7% → 78,4%): **95,9%** a 2:1, **88,2%** a 4:1, **78,4%** a 8:1, **68,7%** a 16:1 e **62,5%** a 32:1. No braço learned_gate_trained a 2:1 o IC pareado learned−uniform é **[+0,0057, +0,0205]** (aprendido significativamente *pior*). Fonte: `results/eval_out/wave8_spherical_gate_v5b/spherical_gate_v5.{md,json}` + `val_epoch_log.jsonl`.

**Leitura honesta de v5/v5b (caveats metodológicos da auditoria):**
1. v5 e v5b **não usaram os mesmos 24 prompts de validação** (`C0`/`C8` diferem: 0,0280/0,3586 vs 0,0112/0,2633); isso foi corrigido em v5c.
2. Em v5b o `learned_gate_trained` sofreu **dois bugs de implementação** (ST radial sumindo sob o `justnorm` da nGPT e `budget_loss` desanexado: `final_budget_loss = 0,3884` é detached). Portanto v5b estabelece apenas a **curva de escala da média uniforme treinada** (95,9% a 2:1, 88,2% a 4:1, 62,5% a 32:1), **não** um teste justo da seleção aprendida de gate.
3. A recuperação de NLL em 64 tokens de código in-domain do TACO é um **proxy representacional** — não é pass@1 OOD autorregressivo nem speedup de decode online. A sonda decisiva limpa v5c foi executada e está abaixo.

**Exp B v5c (`wave8_spherical_gate_v5c`, teste limpo decisivo do gate aprendido + controle anti-benchmaxxing):** `val = 40` fixos / `train = 106`, 256 tokens de código, `max_cot = 4.096`, 3 epochs, LoRA `r = 16`, `--gate-extra-rounds 1`, ST tangencial (keep-only simétrico), `budget_loss` diferenciável (`final_budget_loss = 0,0004`), warm-start do gate a partir da uniforme com **`w_head + LoRA` congelados** (elimina o confound do `2E` por epoch). `C0 = 0,0148`, `C8 = 0,3304`. **Veredito do gate aprendido: NO-GO limpo** — em **5/5 razões** o gate aprendido perdeu da `uniform_trained` com IC 95% pareado inteiramente `> 0`:

| R | uniform_trained | learned_gate_trained | IC 95% (learned − uniform) |
|---:|---:|---:|---|
| 2:1 | **95,0%** | 91,3% | `[+0,0072, +0,0167]` |
| 4:1 | **84,0%** | 77,7% | `[+0,0103, +0,0305]` |
| 8:1 | **69,1%** | 62,1% | `[+0,0114, +0,0343]` |
| 16:1 | **53,7%** | 49,2% | `[+0,0006, +0,0290]` |
| 32:1 | **42,0%** | 39,0% | `[+0,0003, +0,0196]` |

**Controle anti-benchmaxxing (`C8_trained_lora`):** `C0 = 0,0148`, `C8_base = 0,3304`, `C8_trained_lora = 0,2387` → **29,1%** do gap aparente vem de adaptação de estilo in-domain do TACO sem ler nenhum CoT. Mesmo descontando esses 29,1%, a `uniform_trained` ainda entrega ganho esférico genuíno sobre o zero-train: **+18,9 pp** a 4:1, **+22,7 pp** a 8:1 e **+19,6 pp** a 16:1. Figura: `docs/paper/figures/png/exp_b_v5c_learned_pareto.png`. Fonte: `results/eval_out/wave8_spherical_gate_v5c/spherical_gate_v5.{md,json}`.

**Exp B v6 (`wave9_spherical_pareto_v6`, Pareto de compressão seletiva com Dory congelada, zero LoRA, `5%..50%`):** Dory **100% congelada** (ZERO LoRA → **0% benchmaxx**), `position_ids` de RoPE **preservados**, treino com máscara de atenção 4D soft diferenciável (guarda `SDPBackend.MATH`) e avaliação com **colapso físico verdadeiro** nos mesmos `40` prompts fixos de validação (256 tokens de código), grade fina `5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%`. Três achados principais, todos significativos:

- **RoPE preservado (`uniform_preserved` vs `uniform_renumbered`):** significativo de `25%` a `50%`; em `50%`, **91,3% vs 89,0%** (**+2,3 pp**), IC `[-0,0115, -0,0029]`.
- **Gate aprendido congelado (`learned_gate_frozen`):** finalmente venceu a `uniform_preserved` de forma significativa em `25%` (**98,0% vs 96,9%**), `30%` (**97,2% vs 96,0%**) e `40%` (**95,2% vs 93,8%**, IC `[-0,0073, -0,0017]`).
- **Similaridade de cosseno zero-train (`salience_zero_train`, 0 treino, 0 parâmetro extra):** dominou a curva inteira, vencendo a `uniform_preserved` com **IC 95% < 0 em 7/7 pontos (`5%..40%`)** e batendo/empatando com a `learned_gate_frozen` em todos: **100,1%** (`5%`), **99,9%** (`10%`), **99,4%** (`15%`), **99,2%** (`20%`, 4× mais compressão que a uniforme ainda a ≥99%), **98,3%** (`25%`), **97,5%** (`30%`), **95,1%** (`40%`, joelho de Pareto), **91,3%** (`50%`, empate).

Caveat honesto: NLL teacher-forced em 256 tokens (TACO) com expansão de janela deslizante de 1.024 slots se aplica igualmente aos 4 braços; o `pass@1` funcional OOD e a varredura de limite em razões maiores (`v7`, `10%..93,75%`) são os próximos passos. Figura: `docs/paper/figures/png/exp_b_v6_frozen_pareto.png`. Fonte: `results/eval_out/wave9_spherical_pareto_v6/pareto_v6.{md,json}`.

**Exp B v7 (`eval_spherical_greedy_limit_v7.py`, zero-train, Dory congelada, `10%..93,75%` / até `16:1`):** 0% benchmaxx, `40` prompts de validação (0 de treino), 256 tokens de código, 11 frações (`10%, 20%, 30%, 40%, 50%, 60%, 70%, 75%, 80%, 87,5%, 93,75%`), `C0 = 0,0148`, `C8 = 0,3304`. Curva exata da `uniform_preserved` (RoPE `float32` por centro de massa, `pos = H + mean(indices)`): `10%`→**99,6%**, `20%`→**99,2%**, `30%`→**98,6%**, `40%`→**97,2%**, `50% (2:1)`→**90,8%**, `60% (2,5×)`→**90,7%**, `70% (3,33×)`→**77,1%**, `75% (4:1)`→**67,3%**, `80% (5:1)`→**57,5%**, `87,5% (8:1)`→**39,4%**, `93,75% (16:1)`→**18,5%**. Quatro achados:

- **Limite de Pareto (zero-train):** em Dory congelada o limite é **`60%` (`2,50×`) a `90,7%`** de recuperação do gap (e `40%` ainda a `97,2%`), com um penhasco entre `60%` e `70%` (**90,7% → 77,1%**). O veredito do script é `PARTIAL`.
- **RoPE por centro de massa em `float32`:** a `uniform_preserved` bate a `uniform_renumbered` de forma significativa (IC < 0) em **9/10 pontos (`20%..87,5%`)**, de graça: **+9,2 pp** em `70%` (**77,1% vs 67,9%**) e **+8,9 pp** em `75%` (**67,3% vs 58,4%**).
- **Por que o greedy sem teto perde acima de `30%`:** o `greedy_cosine_mass` forma super-clusters por bola de neve (**57,8% vs 77,1%** em `70%`), enquanto blocos balanceados limitam o tamanho do cluster.
- **Transição de fase merge vs drop:** o `greedy_cosine_mass` bate o `greedy_cosine_drop` de forma significativa em `20%–30%` (IC < 0), mas o `drop` bate o `merge` em `70%–80%` (IC > 0).

**F1d Wave 7 (diagnóstico de truncamento, 3 linhas):** `100 × 4 = 400` rollouts rodaram limpos; só **1/100** passou (`taco/2182`, **1.843** tokens de CoT / **1.995** totais) porque `max_new_tokens=2048` truncou os problemas TACO (mediana original de CoT **2.080**).
O safety gate (`< 20` linhas selecionadas) pulou o LoRA.

**Exp C (nota de execução):** `eval_move37_ood_gate.py` (HF PyTorch, single-stream) atingiu o teto de segurança de 90 min no problema 6/18 e o runtime foi removido de forma limpa; nenhum processo ficou rodando. O gate funcional OOD (pass@1) do Move 37 deve ser rodado via **vLLM**; o braço two-phase vLLM do §2 é a primeira medição funcional OOD do roteamento.

## 7. O que fica, o que foi refutado, o que avançou

### 7.1 Refutado / negativo

- **F3-Structural-Clean LoRA (§4):** 0% empty-CoT ao custo de −1,83 pp (HE+) / −2,38 pp (MBPP+) vs F1b e −3,66 pp (HE+) vs o prompt F3. **NÃO promovido.**
- **Fathom-Code LoRA (§5):** compressão semântica extrema (−95,37% no CoT do corpus) com 0% empty-CoT, mas **−19,51 pp** (HE+) / **−21,96 pp** (MBPP+) vs Base a 15,50× / 16,35× menos tokens. Extremo de Pareto, não joelho. **NÃO promovido.**
- **DSL lexical como alavanca principal (§1):** teto medido de −1,66%; 14 regras intuitivas rejeitadas pelo BPE. O ganho é estrutural, não sinonímico.

### 7.2 Promissor

- **F3 prompt telegráfico zero-shot (§3):** 88,41% HE+ com 0% empty e 3,42× menos tokens, sem nenhum treino. É a forma mais barata de supressor de `nothink` já medida (todas as 164 linhas pensam), e a ponte natural para a guarda de 16 tokens do §4.1 do RESULTADOS_F1.
- **Corpus estrutural −49,56%:** base pronta para um treino futuro com objetivo explícito de preservar acurácia (o LoRA atual não preservou).
- **Move 37 two-phase (§2):** 89,02% HE+ / 76,46% MBPP+ com 0% empty-CoT e ~2,4× menos tokens (3,56×/3,76× menos computação efetiva) — o roteamento L1→L2 mantém quase toda a acurácia da Base L2.
- **Superposição esférica construtiva a m = 2 (Exp B v3, §6):** a média salience recupera 90,9% do gap e vence a poda top-1 com IC pareado que exclui zero; a vantagem desaparece em m ≥ 16 (inversão de fase).
- **Seleção zero-train por similaridade de cosseno (Exp B v6, §6):** `salience_zero_train` (0 treino, 0 parâmetro extra) domina a curva de Pareto congelada e vence a uniforme com IC < 0 em 7/7 pontos de `5%..40%`, chegando a 99,2% de recuperação com 20% removido. É o ponto mais forte: compressão seletiva sem treinar nada.

### 7.3 Próximo teste discriminante

Comparar, no mesmo gate OOD, `F1c + Guard 16` **com** e **sem** o prompt telegráfico F3, e treinar o corpus estrutural com a guarda ativa (o modelo aprende a pensar mais, não a calar). Barra pré-registrada: não cair abaixo da Base em nenhum dos dois benches com ≥50% de redução de tokens e `empty_cot = 0`.

## 8. Onde cada número mora

| O quê | Fonte |
|---|---|
| F3 prompt zero-shot HE+ | `results/eval_out/night1_ablations/f1b_f3prompt_he_plus_summary.json` |
| F3-Structural LoRA OOD HE+/MBPP+ | `results/eval_out/night1_ablations/f3_struct_ood_{he_plus,mbpp_plus}_summary.json` |
| Treino F3-Structural LoRA | `results/eval_out/night1_ablations/f3_train_metrics.json` |
| Fathom-Code LoRA OOD HE+/MBPP+ | `results/eval_out/wave3_fathom_move37/fathom_code_ood_{he_plus,mbpp_plus}_summary.json` |
| Treino Fathom-Code LoRA | `results/eval_out/wave3_fathom_move37/fathom_code_train_metrics.json` |
| Corpus Fathom-Code | `docs/f3/FATHOM_CODE_DATASET_REPORT_2026-12-20.md` |
| Gate esférico Move 37 (Exp B v1) | `results/eval_out/wave3_fathom_move37/move37_spherical_gate.{md,json}` |
| Gate esférico Move 37 (Exp B v2, NO_GO) | `results/eval_out/wave5_hypotheses/move37_spherical_gate_v2.{md,json}` |
| Gate esférico Move 37 (Exp B v3, sweep de Pareto) | `results/eval_out/wave6_pareto_move37_f1d/move37_spherical_pareto_v3.{md,json}` |
| Move 37 adaptativo (Exp B v4, T1/T2/T3 NO-GO) | `results/eval_out/wave7_f1d_adaptive_v4/move37_adaptive_v4.{md,json}` |
| Gate esférico aprendido (Exp B v5) | `results/eval_out/wave8_spherical_gate_v5/spherical_gate_v5.{md,json}`, `loss_curve_v5.png` |
| Gate esférico aprendido, escala (Exp B v5b) | `results/eval_out/wave8_spherical_gate_v5b/spherical_gate_v5.{md,json}`, `val_epoch_log.jsonl`, `scaling_and_val_curve_v5b.png` |
| Gate esférico aprendido, teste limpo + anti-benchmaxxing (Exp B v5c) | `results/eval_out/wave8_spherical_gate_v5c/spherical_gate_v5.{md,json}` |
| Pareto de compressão seletiva, Dory congelada (Exp B v6) | `results/eval_out/wave9_spherical_pareto_v6/pareto_v6.{md,json}` |
| Varredura de limite zero-train `10%..93,75%` (Exp B v7) | `results/eval_out/wave9_spherical_limit_v7/limit_v7.{md,json}`, `docs/paper/figures/png/exp_b_v7_greedy_limit.png` |
| F1d Wave 7 RS stats (diagnóstico de truncamento) | `results/eval_out/wave7_f1d_adaptive_v4/f1d_rs_stats.json` |
| Move 37 two-phase vLLM OOD HE+/MBPP+ | `results/eval_out/wave6_pareto_move37_f1d/f1c_guard16_move37_twophase_{he_plus,mbpp_plus}{,_summary}.{json,jsonl}` |
| Status da Wave 3 | `results/eval_out/wave3_fathom_move37/master_status_wave3.json` |
| Guard 16 / F1b OOD / F1c OOD | `results/eval_out/night1_ablations/{f1c_guard16,f1b_ood}_*_summary.json`, `vllm_ood_f1c/` |
| Base L2 gate | `results/results.jsonl` (linhas 9–10), [RESULTADOS_F0.md](RESULTADOS_F0.md) |
| Auditoria do tokenizer + poda estrutural | `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`, `data/f3/stats_f3*.json` |
| Spec da DSL / gramática / parser | `docs/f3/F3_DSL_SPEC_v1.md`, `docs/f3/f3_dsl_v1.gbnf`, `lib/f3_dsl.py` |
| Ledger completo | `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (§4.9) |

**Próximo passo:** a F3 não fecha a fase sozinha. Falta o gate pareado por problema e um treino estrutural com guarda que não derrube acurácia; a guarda de 16 tokens (§4.1 do RESULTADOS_F1) é hoje o achado Pareto-dominante da bateria. O gate funcional OOD do Move 37 (pass@1) deve rodar via vLLM (Exp C, §6).
