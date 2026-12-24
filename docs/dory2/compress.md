# Dory2.0 — Piloto CPU de Compressão Pós-Decode de Estados `<think>`

**Status:** piloto offline em CPU (0 GPU / 0 pesos / 0 rede), com proxy determinístico de reconstrução. Módulos: `lib/dory2_compress.py`, `scripts/dory2_compress.py`, `tests/test_dory2_compress.py`.

## 1. Desenho experimental

A pergunta é se um `<think>` já decodificado pode ser comprimido como memória de estados antes das etapas subsequentes, reduzindo contexto/KV sem reexecutar treinamento. Diferente da Dory 1.0/nGPT, **Dory2.0-4B é euclidiano com RMSNorm** (híbrido Gated DeltaProduct + GQA), sem restrição à hiperesfera unitária. Portanto:

- cosseno só ordena redundância entre vizinhos;
- fusões são médias euclidianas ponderadas por massa e reescalonadas ao RMS médio dos vetores fundidos;
- posições preservadas são centros fracionários de spans, estritamente crescentes e compatíveis com RoPE (`position_ids` float);
- não há `justnorm`, `slerp` nem projeção forçada em `S^{d-1}`.

Orçamento histórico do Exp B v7:

```text
B(f) = min(L, max(1, L - round(f * L)))
```

Razões obrigatórias: `1:1` (`f=0`), `2:1` (`f=0.5`) e `4:1` (`f=0.75`).

## 2. Braços e controles

Braços de compressão:

- `greedy_cosine_mass`: fusão iterativa do par adjacente mais cosseno-redundante, média ponderada por massa com preservação de RMS;
- `greedy_cosine_drop`: mesma ordem gulosa, mas o vizinho redundante é descartado e o sobrevivente mais pesado permanece verbatim;
- `uniform_preserved`: blocos contíguos aproximadamente iguais, média euclidiana com RMS e posição central preservada.

Controles obrigatórios:

- `C0_full`: CoT intacto;
- `C8_drop_cot`: CoT removido;
- `random_drop`: preserva `B` posições sorteadas com seed fixa;
- `truncate_tail`: preserva o prefixo e descarta a cauda.

`span_coverage` mede quantas posições originais entram em algum span representado; `verbatim_position_coverage` mede quantas posições sobrevivem sem fusão. Assim, fusão (`mass`/`uniform`) pode ter cobertura de span 100% sem implicar preservação verbatim.

## 3. Proxy offline de qualidade

O proxy é um MSE de reconstrução por atenção cosseno determinística: cada estado original consulta a memória comprimida, com penalidade por distância fracionária de posição. É equivalente a um NLL gaussiano por constante aditiva/escala positiva, mas **não é `pass@1`, não usa Dory real e não mede OOD**.

A recuperação relativa segue Exp B v7:

```text
recovery = (loss_drop - loss_arm) / (loss_drop - loss_full)
```

Logo `C0_full=1` e `C8_drop_cot=0` por construção pareada. Valores negativos indicam braço pior que remover o CoT no proxy; valores próximos de 1 indicam preservação quase completa no proxy.

## 4. Cobertura e custo total

Cada célula reporta:

- `L`, `B` alvo, `B` efetivo e razão efetiva `L/B`;
- cobertura de spans e de posições verbatim;
- `effective_rank` antes/depois e RMS médio antes/depois;
- monotonicidade e intervalo das posições fracionárias;
- bytes de KV de atenção cheia antes/depois em `last_loop` e `per_loop`, usando `DORY2_4B.full_attn_kv_bytes`;
- delta zero de estado GDP, pois Gated DeltaProduct tem estado constante no comprimento da sequência;
- overhead de compressão em ms de CPU;
- tokens de decode do próprio `<think>`.

Distinção essencial: compressão **pós-decode** não reduz os `L` tokens já gerados dentro de `<think>`. Ela só reduz KV/prefill/atenção de etapas posteriores que consumam essa memória. Portanto `decode_think_tokens_saved=0` por construção neste piloto.

## 5. Uso

Demo sintética determinística (zero rede, zero pesos):

```bash
python -m scripts.dory2_compress --summary
```

JSON completo e amostras locais leves:

```bash
python -m scripts.dory2_compress \
  --ratios 1:1,2:1,4:1 \
  --input traces.jsonl \
  --output compress_report.json \
  --summary
```

O JSONL pode conter `completion` no formato `<think>...</think>resposta` ou campos `think`/`cot`. Como não há hidden states reais exportados nesse formato, o texto é convertido em estados sintéticos por embeddings hash determinísticos — úteis para testar pipeline e custos, não para inferir qualidade do modelo real.

## 6. Limites explícitos

- Nenhum peso é baixado; nenhuma afirmação sobre `pass@1`, benchmark ou OOD é feita.
- O proxy depende da estrutura temporal/geométrica sintética e pode não transferir para ativações reais do Dory2.0.
- O custo de KV reportado isola slots de atenção cheia associados ao CoT; prompt e resposta final não estão incluídos.
- Compressão pós-decode não economiza decode do próprio raciocínio; economia de decode exigiria intervenção durante geração, fora do escopo.
- Resultados `uniform_preserved` fortes em dados sintéticos suaves não implicam superioridade em estados reais.
