# F2 v3 Spec — Adaptive Depth vs. Breadth Control on the Hypersphere (`(L, K)` Controller)

- **Data:** 2026-12-21
- **Status:** `DRAFT / IDEA SPEC` (aguardando resultados do Exp B v4 antes de implementar)
- **Origem:** Ideia proposta por Arthur Galvão — estender o controle adaptativo de compute do Dory (nGPT Looped Transformer) de 1D (**profundidade** `L`) para 2D (**profundidade `L` × lateralidade/largura `K`**), simulando pensamento arbóreo divergente-convergente (analogia AH/SD / TDAH com função executiva) diretamente na hiperesfera latente.

---

## 1. Motivação: Profundidade vs. Lateralidade (e o Argumento de Roofline)

Hoje o Dory varia compute apenas no eixo **vertical** (número de loops recorrentes `L` sobre um único vetor de estado $h_t$):
- **Profundidade (`L=2 → L=4`):** estritamente sequencial. Em inferência single-user (`batch=1`), cada loop adicional exige reler os pesos da VRAM em série → **dobra a latência de parede**.
- **Lateralidade (`K=2..4` ramos paralelos em `L=2`):** em decode `batch=1`, GPUs são fortemente *memory-bandwidth bound* (os Tensor Cores ficam subutilizados). Ler os pesos da VRAM **uma única vez** e aplicá-los a `K=2..4` vetores latentes em batch custa **praticamente a mesma latência de parede** que `K=1`.

Além do ganho de hardware, os dois eixos resolvem **modos de falha distintos** do raciocínio:
- **Profundidade (`L`):** refina uma trajetória já escolhida quando a conta serial é difícil (ex.: rastrear índices, invariantes, aritmética).
- **Lateralidade (`K`):** quebra cegueira de túnel em pontos de bifurcação estratégica (ex.: DP vs. greedy, recursão vs. pilha, checar edge case `n == 0` em paralelo) sem poluir o KV cache nem a janela deslizante de 1024 tokens com texto de enrolação (*Tree-of-Thoughts* em texto).

---

## 2. O Triângulo de Controle de Raciocínio no Dory

Esta spec completa a tríade de otimização geométrica do Dory:
1. **Memória (passado) — Exp B v4:** proteger tokens irredutíveis `1:1` e podar/fundir trechos de baixa surpresa (*bullshit*).
2. **Profundidade (vertical) — F2 v2 / Exp B v4 Teste 3:** subir `L` em passos de alta dificuldade serial em vez de emitir tokens de preenchimento.
3. **Lateralidade (horizontal) — F2 v3 (esta spec):** abrir `K` ramos latentes paralelos na hiperesfera em pontos de bifurcação, seguido de poda ou síntese esférica.

---

## 3. Sinais Geométricos de Roteamento 2D `(L, K)`

Sem regras manuais ou heurísticas lexicais, o próprio Dory expõe **dois sinais internos ortogonais** para distinguir *conta inacabada* de *bifurcação de estratégia*:

1. **Velocidade na esfera entre loops (Sinal de Profundidade):**
   $$v_{\text{sphere}}(t) = 1 - \cos\!\big(h_t^{(L=2)},\, h_t^{(L=1)}\big)$$
   - Alto $v_{\text{sphere}}$: o ponto fixo recorrente ainda não convergiu → o estado ainda está "mastigando" a mesma hipótese.

2. **Disputa angular no topo dos logits (Sinal de Lateralidade):**
   - Margem pequena entre candidatos do topo ($p_1 - p_2$ baixo / entropia top-$K$ alta) **combinada com** baixa similaridade cosseno entre os embeddings dos candidatos ($1 - \cos(e_{c_1}, e_{c_2})$ alto).
   - Filtrar por distância angular evita desperdiçar lateralidade em meros sinônimos/pontuação (`"the"` vs. `"a"`) e dispara apenas quando há **direções semanticamente distintas** competindo.

### Matriz de Decisão 2×2

| Velocidade na esfera ($v_{\text{sphere}}$) | Disputa angular top-$K$ | Modo `(L, K)` | Papel |
|---|---|---|---|
| Baixa | Baixa | `(L=1, K=1)` | Piloto automático (e candidato a poda/compressão) |
| **Alta** | Baixa | **`(L=4, K=1)`** | **Profundidade:** caminho definido, conta difícil |
| Baixa | **Alta** | **`(L=2, K=2..4)`** | **Lateralidade:** bifurcação de estratégia (pensamento arbóreo) |
| **Alta** | **Alta** | **`(L=4, K=2)`** | Emergência (reservado para ~1–2% dos tokens mais críticos) |

---

## 4. Mecânica da Ramificação e Convergência ("Função Executiva")

### 4.1 Semeadura dos `K` ramos (evitar colapso em "eco")
Clonar $h_t$ identicamente faz os ramos convergirem para o mesmo ponto. Duas opções limpas para garantir divergência inicial na esfera:
- **Opção A — Top-$K$ Seeding (preferida para teste zero-train):** cada ramo $k \in \{1..K\}$ recebe o embedding de um dos top-$K$ candidatos divergentes e executa 1–2 passos latentes em paralelo.
- **Opção B — Perturbação Ortogonal `SO(d)`:** aplicar pequenas rotações ortogonais (Cayley/Householder, mesma família do F6) preservando a norma na hiperesfera.

### 4.2 Convergência / Poda (evitar dispersão e poluição do KV cache)
Após 1–2 passos latentes paralelos em batch, apenas **1 slot** volta para a sequência principal (0 crescimento extra de KV cache):
- **Modo Poda (Winner-Take-All):** seleciona o ramo vencedor (menor entropia pós-passo, maior coerência ou score de um mini-head verificador) e descarta os demais (compute efêmero).
- **Modo Síntese (Superposição Esférica `2:1`):** quando os 2 melhores ramos são complementares, funde seus vetores no arco da hiperesfera (ponto médio re-escalado para norma $\rho$) — apoiado diretamente no achado do **Exp B v3**, onde a fusão `2:1` preservou **90,9%** da informação de código sem nenhum treino e venceu pruning puro.

---

## 5. Evolução do Controlador (Zero-Train → F2 v2/v3 Treinado)

- **Fase 0 (Zero-Train Diagnostic, PyTorch puro):**
  - Rodar nos mesmos 32 prompts OOD do Exp B v3/v4, nos pontos de alta entropia.
  - Duelo direto em igualdade de condições:
    - `Baseline (L=2, K=1)`
    - `Vertical (L=4, K=1)`
    - `Lateral-Prune (L=2, K=2 e K=4, winner-take-all)`
    - `Lateral-Merge (L=2, K=2, fusão esférica 2:1)`
  - Medir: **NLL pós-`</think>`** (64 tokens de código), **latência real (ms/step)** e **correlação** entre $(v_{\text{sphere}}, \text{disputa angular})$ e qual modo venceu em cada ponto.
  - **Critério GO:** (a) Lateral empatar ou superar Vertical em NLL nos pontos de alta disputa angular com menor latência de parede, **ou** (b) os dois sinais separarem estatisticamente onde `L=4` vence de onde `K>1` vence.
- **Fase 1 (Controlador Aprendido — extensão de `scripts/f2_train_post_output_decider.py`):**
  - Substituir o classificador binário (`L=1` vs. `L=2`) por um MLP leve (~100k params) sobre `[h_out, v_sphere, topk_margin, topk_angular_div]` com 4 classes (`fast`, `deep`, `wide`, `deep+wide`), treinado com rótulos oráculo Pareto (menor NLL / custo de latência).

---

## 6. Riscos e Armadilhas Honestas

1. **Alucinação confiante na poda zero-train:** escolher o ramo de menor entropia sem verificador pode favorecer um ramo *teimoso e errado* em vez de um ramo cuidadoso. Validar explicitamente se a entropia correlaciona com menor NLL do código final.
2. **Dispersão sem freio ("TDAH sem função executiva"):** abrir árvore em excesso degrada qualidade e adiciona overhead. Restringir a ramificação a pontos esparsos (~5% dos tokens ou fronteiras de cláusula/entropia acima de threshold).
3. **Integração no vLLM:** variar `K` token a token dentro de um engine de batch contínuo exige gerenciar KV temporário descartável; portanto, **provar primeiro em PyTorch puro** e só portar para vLLM (em granularidade esparsa/por passo) após GO empírico.

---

## 7. Dependências / Gatilho de Execução

- **Não executar ainda:** aguardar consolidação do **Exp B v4** (Testes 1, 2 e 3) na thread principal.
- Se o Exp B v4 confirmar o papel de `L=4` como substituto de filler (Teste 3) e/ou ganho de superposição adaptativa (Teste 1), abrir a **Fase 0** desta spec como próximo experimento barato (~0,3 CU em L4).
