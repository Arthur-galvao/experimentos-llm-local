# Dory2.0 — Base Offline de Compressão Pós-Decode de Estados `<think>`

**Status:** base/desenho experimental e testes unitários offline. **Nenhuma bateria experimental foi executada neste branch**; os comandos abaixo ficam prontos para o usuário rodar depois. Módulos: `lib/dory2_compress.py`, `scripts/dory2_compress.py`, `tests/test_dory2_compress.py`.

## 1. Alcance exato: proxy offline ≠ Exp B v7

O Exp B v7 mediu **NLL teacher-forced em Dory 1.0 nGPT**, com estados reais do modelo e geometria na hiperesfera unitária. Este módulo **não reproduz esse resultado** e não deve ser citado como replicação do Exp B v7.

Aqui o alvo conceitual é Dory2.0-4B, híbrido Gated DeltaProduct + GQA, com geometria **euclidiana/RMSNorm** (sem projeção nGPT). A métrica implementada é apenas um proxy CPU determinístico de reconstrução por cosine-attention sobre vetores sintéticos ou embeddings hash de texto. Portanto:

- não há pesos, teacher-forcing, GPU, inferência ou logits do Dory2.0;
- não há `pass@1`, benchmark OOD ou afirmação de qualidade real;
- `recovery` é uma medida de preservação de reconstrução no proxy, não recuperação de NLL real;
- os resultados futuros da CLI são pilotos de engenharia/geométria e precisam ser validados depois com estados reais exportados.

A fórmula pareada preserva apenas a convenção algébrica do Exp B v7:

```text
recovery = (loss_drop - loss_arm) / (loss_drop - loss_full)
B(f) = min(L, max(1, L - round(f * L)))
```

`C0_full=1` e `C8_drop_cot=0` por construção pareada.

### Referência histórica local do Exp B v7

Conforme `docs/status/STATUS_2026-12-20.md:L91-L93` e `scripts/eval_spherical_greedy_limit_v7.py`, no Exp B v7 (**Dory 1.0 nGPT, NLL teacher-forced**) o joelho zero-train de `uniform_preserved` foi **90,8% a 2:1 (50%)** e **90,7% a 2,5:1 (60%)**, caindo para **67,3% a 4:1 (75%)**. Esses números são recuperação do gap de NLL em Dory 1.0; **não** são resultados nem expectativa calibrada para este proxy offline euclidiano/RMSNorm em Dory 2.0. A razão `2.5:1` (ou `2.5`, `f=0.60`) é suportada na CLI para comparação experimental futura, mas os defaults continuam `1:1,2:1,4:1`.

## 2. Operadores e geometria

- `greedy_cosine_mass`: funde iterativamente o par adjacente mais cosseno-redundante; cosseno só ordena redundância, enquanto a fusão é uma média euclidiana ponderada por massa reescalonada ao RMS dos vetores originais.
- `greedy_cosine_drop`: mesma ordem gulosa, mas descarta o vizinho e preserva o sobrevivente mais pesado verbatim.
- `uniform_preserved`: baseline obrigatório; blocos contíguos aproximadamente iguais com média euclidiana/RMS e centro fracionário do span.
- `random_drop`: `B` posições sorteadas com seed determinística.
- `truncate_tail`: preserva o prefixo e descarta a cauda.
- `C0_full` e `C8_drop_cot`: controles intacto e sem CoT.

As posições são centros fracionários estritamente crescentes dentro do span do CoT, compatíveis com `position_ids` float/RoPE ao serem deslocadas pelo comprimento do prompt. Não há `justnorm`, `slerp` ou hiperesfera unitária.

## 3. Desenho dos controles de robustez

A CLI agora forma uma grade pareada por:

- `--seeds 7,19,42`: seeds exatas (em modo `--input`, aceita apenas 1 seed — múltiplas `--seeds` são rejeitadas e o relatório registra somente a seed efetivamente usada);
- `--ratios`: aceita razões `N:D` (`D > 0`, `N >= D`, ex.: `1:1`, `2:1`, `2.5:1`, `4:1`), frações diretas em `[0, 1)` ou razão escalar `> 1` (ex.: `2.5`). O escalar `1`/`1.0` é **rejeitado explicitamente** por ambiguidade entre `1:1` (`f=0.0`) e remoção total (`C8_drop_cot`); use `1:1` ou `0`.
- `--lengths 32,64,128`: comprimentos sintéticos;
- `--redundancy low,high`: baixa redundância (spans curtos/ruído menos correlacionado) vs alta redundância (spans longos/ruído temporalmente correlacionado);
- `--n-samples N`: réplicas por combinação seed/comprimento/regime no modo sintético (padrão `1`) ou limite máximo de linhas em `--input` (padrão: ler todas as linhas válidas);
- `--permute-order`: permuta deterministicamente as linhas antes da avaliação e reindexa a sequência permutada. Isso testa dependência de continuidade temporal/adjacência sem violar monotonicidade posicional.

Pareamento: para cada `(regime, comprimento, seed, réplica, permutação)` a matriz `X` é construída uma única vez e **todos os braços recebem exatamente os mesmos vetores**. As comparações entre métodos, incluindo o delta contra `uniform_preserved`, são pareadas nessa unidade.

A agregação é reportada por `(regime, comprimento, permuted, arm, fraction)` em `cells` e também agregada independentemente de `L` por `(regime, permuted, arm, fraction)` em `aggregate_cells` (útil em `--input` com traces reais de comprimentos variados). Valores não finitos (ex.: spans degenerados de 1 token `L=1` onde `gap <= EPS`) são serializados como `null` em JSON estrito RFC 8259 (`allow_nan=False`). Cada célula reporta:

- média de `recovery`;
- IC aproximado de 95% (`recovery_ci95_lo/hi`, aproximação normal sobre réplicas pareadas) e faixa `recovery_min/max`;
- delta pareado contra o baseline `uniform_preserved` (`uniform_delta`, IC e faixa);
- `realized_ratio = L / B_eff` (razão realmente obtida, que pode diferir da nominal por arredondamento de `B(f)`);
- cobertura, posto efetivo, bytes KV, overhead CPU e invariantes posicionais.

## 4. Custos e interpretação

Cada registro separa:

1. **Contexto/KV:** bytes de KV de full-attention antes/depois em `last_loop` e `per_loop`, usando `DORY2_4B.full_attn_kv_bytes`; o estado Gated DeltaProduct é constante no comprimento (`gdp_state_bytes_delta=0`).
2. **Decode:** os `L` tokens do `<think>` já foram gerados; compressão pós-decode tem `decode_think_tokens_saved=0` e só pode reduzir KV/prefill/atenção posterior.
3. **Overhead:** tempo CPU da transformação de compressão em ms.
4. **Qualidade proxy:** `recovery` e delta pareado contra uniforme, sem interpretação como `pass@1`.

## 5. Comandos prontos para o usuário

Validação puramente estrutural da grade, sem rodar bateria:

```bash
python -m scripts.dory2_compress --dry-run \
  --seeds 7,19,42 \
  --lengths 32,64,128 \
  --redundancy low,high \
  --permute-order \
  --ratios 1:1,2:1,4:1
```

Bateria sintética pareada completa (executar somente quando desejado):

```bash
python -m scripts.dory2_compress \
  --seeds 7,19,42 \
  --lengths 32,64,128 \
  --redundancy low,high \
  --n-samples 4 \
  --permute-order \
  --ratios 1:1,2:1,2.5:1,4:1 \
  --dim 64 \
  --output results/dory2_compress_grid.json \
  --summary
```

Comparação sem permutação, mantendo os demais fatores pareados:

```bash
python -m scripts.dory2_compress \
  --seeds 7,19,42 \
  --lengths 32,64,128 \
  --redundancy low,high \
  --n-samples 4 \
  --ratios 1:1,2:1,4:1 \
  --output results/dory2_compress_ordered.json \
  --summary
```

JSONL local leve (`completion` contendo `<think>...</think>` ou campo `think`/`cot`/`reasoning`, incluindo o formato `dory2_eval`). Por padrão, registros com `think`/`reasoning` vazio são pulados e contabilizados explicitamente em `skipped_empty` (falhando com erro se zero amostras válidas restarem); passe `--strict-empty` para falhar imediatamente na primeira linha vazia:

```bash
python -m scripts.dory2_compress \
  --input traces.jsonl \
  --n-samples 100 \
  --ratios 1:1,2:1,4:1 \
  --output results/dory2_compress_input.json \
  --summary
```

Matriz real de estados 2D exportada em `.npy` (carregada com `np.load(..., allow_pickle=False)`, validação estrita de shape 2D, dtype numérico real e valores finitos):

```bash
python -m scripts.dory2_compress \
  --input cot_states.npy \
  --ratios 1:1,2:1,2.5:1,4:1 \
  --output results/dory2_compress_states.json \
  --summary
```

## 6. O que medir depois no Dory 2.0 real

Este módulo não escolhe compressor. A validação real precisa medir, sobre estados reais exportados do Dory2.0:

1. **NLL teacher-forced** do código/resposta após substituir a memória do CoT comprimida, comparando `C0_full`, `C8_drop_cot`, compressores e controles nas mesmas posições/amostras;
2. **`pass@1` OOD pareado** em HumanEval+/MBPP+/custom_v4, com emparelhamento por problema/seed e intervalos pareados;
3. contabilidade separada de **tokens de decode**, **bytes/largura de KV**, **compute/FLOPs**, **overhead de compressão** e **wall-clock**, sem misturar economia de contexto posterior com economia de decode do próprio `<think>`;
4. robustez por comprimento, redundância, permutação e distribuição de tarefas, porque o ranking sintético pode inverter nos estados reais.

## 7. Limites

- O proxy sintético é circular: os vetores AR(1)/por segmentos são gerados com redundância temporal conhecida e a reconstrução usa os próprios vetores originais como queries; `C8_drop_cot` ainda usa a média oracular dos vetores originais como baseline. Isso mede preservação geométrica controlada, não inferência.
- O JSONL textual vira embeddings hash determinísticos; não são hidden states reais do Dory2.0.
- O ranking sintético entre compressores **não serve para escolher compressor**; ele só valida instrumentação, controles e falsificabilidade mínima antes da medição real.
- O proxy pode favorecer métodos diferentes de um modelo real porque queries de reconstrução derivam dos próprios vetores sintéticos.
- `uniform_compress` usa fallback representativo (vetor de maior norma do bloco) quando a média cancela, preservando o RMS alvo; isso evita vetor zero, mas não representa fielmente direções antagônicas.
- IC normal é descritivo para pilotos pequenos; use bootstrap pareado antes de conclusões fortes.
- Resultados fortes/fracos em `low`, `high` ou permutação não implicam transferência para ativações reais.
- Compressão pós-decode não economiza decode do próprio raciocínio; economia de decode exige intervenção durante a geração, fora deste escopo.
