# Tokenização PT-BR/EN — protótipo offline de adaptação vocabular

Frente isolada, independente de Dory, para investigar tokenização voltada a PT-BR **sem executar modelo, GPU, servidor, benchmark, download de modelo/dataset ou acesso a PCs**. O protótipo em `lib/tokenizacao_ptbr.py` mede compressão e integridade; ele **não** prova melhor compreensão semântica. Compreensão de instruções precisa do piloto pareado de respostas descrito na seção 7.

## 1. Recomendação baseada na evidência primária

**Recomendação conservadora para pós-treino de um modelo já existente:** não trocar o vocabulário inteiro. Use uma extensão **append-only** de tokens PT-BR somente se ela passar, nesta ordem, por:

1. descoberta em corpus PT-BR de treino/discovery, sem holdout;
2. seleção em validation pela economia marginal real de tokens PT-BR;
3. restrição de não piorar EN em validation (`token_delta_en <= 0` por padrão);
4. roundtrip UTF-8 por documento e probes de acentos/Unicode/código sem regressão, com a sequência exata de IDs especiais preservada em todos os documentos avaliados, incluindo BOS/EOS/PAD declarados no `config.json` mesmo se o tokenizer os marcar como comuns;
5. compatibilidade estrutural de embeddings/saída quando `config.json` local for informado;
6. confirmação única em holdout PT-BR e EN separados;
7. validação em pós-treino, incluindo piloto pareado de compreensão com respostas reais de controle e variante, antes de qualquer afirmação semântica ou adoção.

Se qualquer gate falhar, o default é **manter a base inalterada**. Mesmo quando passa, o resultado é apenas **candidato para validação em pós-treino**: economia isolada de tokens não autoriza adoção. O controle sintético byte-BPE serve à experimentação offline, mas não autoriza recomendação de candidato para tokenizer real; isso vale tanto para a referência treinada implicitamente quanto para um `ByteBPETokenizerAdapter` passado explicitamente.

**Por que append-only para preservar EN:** o trabalho Cabrita treinou um tokenizer PT, manteve todos os tokens do tokenizer original, anexou tokens PT ausentes até 52k e expandiu embedding/head no final sem alterar o mapeamento antigo. Isso é diretamente alinhado ao objetivo PT-BR + preservação de EN. Em contraste, uma troca completa para tokenizer monolingue PT-BR pode comprimir melhor PT, mas quebra a correspondência token→embedding e exige adaptação muito mais invasiva.

**Se o modelo for treinado do zero principalmente para PT-BR:** a evidência de Tucano/TeenyTinyLlama favorece tokenizer SentencePiece específico de PT-BR com vocabulário pequeno (~32k) como bom equilíbrio entre compressão e custo de embedding. Essa não é a recomendação default para pós-treino de modelos existentes porque o requisito aqui inclui preservar capacidade/tokenização em EN.

## 2. Fontes primárias verificadas e tradeoffs

| Fonte primária | Evidência útil | Tradeoff/limite para esta frente |
|---|---|---|
| [Cabrita: closing the gap for foreign languages](https://arxiv.org/abs/2308.11878) | Tokenizer PT de 40k treinado com SentencePiece; fusão manteve tokens originais e anexou PT até 52k; embedding e head foram redimensionados no final. | Preprint; adaptação exige pré-treino contínuo. Não prova que todo modelo preserve EN automaticamente. |
| [Tucano: Advancing Neural Text Generation for Portuguese](https://arxiv.org/abs/2411.07854) | GigaVerbo (~200B tokens PT); comparação de compressão em tokenizers PT/multilingues; adota tokenizer TeenyTinyLlama/Tucano de 32k por compressão eficiente e vocabulário enxuto. | Modelo treinado do zero; vocabulário PT-específico não é drop-in para modelo EN existente. Os autores observam que o efeito exato da compressão na capacidade geral não é trivial. |
| [TeenyTinyLlama](https://arxiv.org/abs/2401.16640) | Tokenizer SentencePiece treinado em 2M amostras PT-BR com 32k tokens; tabela reporta 9.937 tokens para a amostra vs 14.813 com tokenizer Llama2/Sabiá. | Redução de contagem é compressão, não prova isolada de compreensão; treinamento foi do zero e compatível com ecossistema Llama. |
| [BERTimbau](https://dl.acm.org/doi/10.1007/978-3-030-61377-8_28) / [repo](https://github.com/neuralmind-ai/portuguese-bert) | Mostra valor de vocabulário/modelo específicos para PT-BR em encoder. | WordPiece/encoder; não responde como adaptar causal LLMs já treinados sem quebrar embeddings. |
| [How Good is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/) | Tokenizer monolingue dedicado pode melhorar downstream em modelos multilingues; fertilidade é métrica relevante. | Troca de tokenizer requer inicialização/adaptação de embeddings; resultados dependem de língua, dados e tarefa. |
| [WECHSEL](https://aclanthology.org/2022.naacl-main.293/) | Inicialização semântica de embeddings para transferir modelos a novos idiomas ao trocar tokenizer. | Depende de embeddings estáticos multilingues/alinhamento; mais complexo que extensão append-only. |
| [FOCUS](https://aclanthology.org/2023.emnlp-main.829/) | Inicializa tokens novos como combinações de tokens sobrepostos no vocabulário de origem. | Método de inicialização, não garantia de qualidade final; ainda exige treino/validação. |
| [Sennrich et al., BPE subword units](https://aclanthology.org/P16-1162/) | Base BPE: palavras raras viram unidades sublexicais, vocabulário aberto. | BPE aprende o que vê; corpora EN-centricos fragmentam morfologia PT-BR. |
| [SentencePiece](https://aclanthology.org/D18-2012/) | Tokenizer/detokenizer independente de idioma, treinado diretamente de texto bruto. | Normalização/configuração influencia roundtrip; “independente de idioma” não significa equitativo entre idiomas. |
| [brWaC](https://aclanthology.org/L18-1686/) | Corpus Web PT-BR de 2,7B tokens, multi-domínio e deduplicado. | Licença/qualidade/distribuição devem ser verificadas antes de uso; não é corpus de instruções. |
| [HF tokenizers — pipeline](https://huggingface.co/docs/tokenizers/guides/pipeline) | Added tokens são extraídos literalmente antes de normalização/pré-tokenização e podem casar dentro de palavras por default. | Um added token não é equivalente a um merge BPE treinado; para comportamento integrado ao modelo de tokenização, pode ser necessário treinar/fusionar vocabulário. |
| [HF `add_tokens`](https://huggingface.co/docs/transformers/main_classes/tokenizer) | Tokens novos são adicionados no final; `len(tokenizer)` deve ser usado ao redimensionar o modelo. | `add_tokens` não adapta pesos; tokenizer e checkpoint passam a ser incompatíveis com versões antigas. |
| [HF `resize_token_embeddings`](https://huggingface.co/docs/transformers/main_classes/model) | Ao aumentar vocabulario, novas linhas são adicionadas no final; `mean_resizing` pode inicializar pela distribuição dos embeddings antigos. | Inicialização não é aprendizado; head/embedding untied precisam decisão separada; padding de hardware não é token linguístico. |

## 3. O que foi implementado

Arquivos novos e isolados:

- `lib/tokenizacao_ptbr.py` — protocolo, adaptadores, seleção de extensão, métricas e plano de embeddings;
- `lib/tokenizacao_ptbr_instructions.py` — scoring verificável do piloto de instruções, separado do núcleo de tokenização;
- `scripts/tokenizacao_ptbr.py` — CLI offline;
- `tests/test_tokenizacao_ptbr.py` — testes CPU com doubles/fixtures;
- `tests/fixtures/tokenizacao_ptbr_instruction_tasks.jsonl` — tarefas pequenas PT-BR/EN com checks verificáveis;
- `tests/fixtures/tokenizacao_ptbr_instruction_responses_synthetic.jsonl` — respostas sintéticas somente para smoke do scorer;
- este guia.

Nada disso altera arquivos Dory existentes, README geral ou `docs/dory2/README.md`.

### Protocolo de adapter

O contrato mínimo é:

```python
encode(text: str) -> list[int]
decode(ids: Sequence[int]) -> str
vocab_size: int
next_token_id: int
special_tokens: Mapping[str, int]
unk_token_id: int | None
```

Implementações offline:

1. `ByteTokenizerAdapter` — controle/double UTF-8 de bytes, roundtrip exato;
2. `ByteBPETokenizerAdapter` — byte-BPE pequeno treinável em stdlib, apenas referência controlada;
3. `HFTokenizerAdapter` — tokenizador Hugging Face local já existente; para `tokenizer.json` real exige o pacote local `tokenizers` e usa a pipeline completa, sem reimplementação stdlib de normalizadores/pré-tokenizers/decoders;
4. `ExtendedTokenizerAdapter` — wrapper append-only que preserva IDs antigos, adiciona extensões após `base.next_token_id`, rejeita extensão já atômica na base e evita overlap de borda com especiais.

A varredura de extensão é determinística **leftmost-longest** somente para tokens novos; dentro dos demais trechos o backend original decide normalização, pré-tokenização e especiais. Ela aproxima added tokens, mas não é promessa universal de igualdade com todo backend: flags `single_word/lstrip/rstrip` e decoders específicos podem mudar o resultado. Antes de treinar, valide o tokenizer serializado de produção.

## 4. Metodologia de comparação bilíngue

### Splits e controle

- leitura estrita como UTF-8;
- deduplicação exata antes do split;
- split determinístico independente por idioma: discovery 70%, validation 15%, holdout 15%;
- texto exatamente igual presente nos dois corpora é movido para discovery, nunca validation/holdout, para evitar vazamento cruzado;
- candidatos são gerados **somente** no discovery PT-BR;
- a escolha entre alternativas usa **somente** validation;
- holdout é usado uma vez como gate confirmatório e relatório PT-BR/EN separado;
- baseline inalterado é sempre o controle.

### Candidatos e budgets

Há duas estratégias comparadas:

- `frequency`: ordena por frequência no discovery, mas mede a economia real ao inserir cada candidato;
- `marginal`: reavalia greedy, a cada passo, a economia marginal real de tokens PT-BR em validation dentro de um pool contido.

`--max-selection-chars` limita somente a busca greedy, para conter custo. O gate de cada budget/finalista e a escolha do campeão usam a validation completa de PT-BR e EN antes do holdout, de modo que regressões tardias fora do recorte greedy não passem. Ambas rejeitam candidato cuja inserção faça a regressão **cumulativa** de EN exceder a tolerância (`0` por padrão) ou cujo ganho marginal PT-BR seja menor que o mínimo. A tolerância não é renovada a cada token: ela vale contra o baseline inalterado. Budgets são pequenos e explícitos (default `32,64,128`) porque cada token adicionado aumenta embedding/head e exige treino.

### Métricas

Para cada idioma e braço:

- `fertility_tokens_per_word` — tokens por palavra separada por whitespace;
- `tokens_per_byte` e `bytes_per_token` — compressão em bytes UTF-8;
- `characters_per_token`;
- `roundtrip_exact_ratio` — `decode(encode(x)) == x` por documento;
- `character_roundtrip_coverage` — roundtrip individual de caracteres Unicode distintos;
- `unk_token_rate`, quando o adapter expõe `unk_token_id`;
- regressões de EN: `token_delta = tokens_variante - tokens_base`.

Essas métricas são objetivas para compressão/integridade. Elas **não** medem compreensão, factualidade ou instrução.

## 5. Comandos

### Corpus UTF-8 do usuário

Cada arquivo pode ser lido como linhas não vazias (`--split-mode lines`, default) ou documento inteiro (`--split-mode documents`). Repita os argumentos para múltiplos arquivos.

```bash
python -m scripts.tokenizacao_ptbr \
  --ptbr-corpus /caminho/ptbr.txt \
  --en-corpus /caminho/en.txt \
  --budgets 32,64,128 \
  --output resultados/tokenizacao_ptbr.json
```

Sem `--tokenizer-json`, o protótipo treina um byte-BPE de referência somente no discovery combinado, com orçamento de caracteres dividido entre PT-BR e EN. Ele é um controle sintético offline, não um tokenizer de produção, e o relatório bloqueia recomendação de candidato nesse modo; passar um byte-BPE stdlib explícito tem o mesmo bloqueio.

### Tokenizer Hugging Face local

```bash
python -m scripts.tokenizacao_ptbr \
  --ptbr-corpus /caminho/ptbr.txt \
  --en-corpus /caminho/en.txt \
  --tokenizer-json /caminho/local/tokenizer.json \
  --budgets 32,64,128 \
  --output resultados/tokenizacao_ptbr_hf.json
```

Para `--tokenizer-json`, instale previamente o pacote local `tokenizers` no ambiente. Não há fallback parcial: normalização e pré-tokenização precisam ser as do tokenizer real.

Parâmetros importantes:

```bash
--candidate-min-frequency 3
--max-candidates 192
--marginal-pool-size 48
--max-token-bytes 32
--max-discovery-chars 250000
--max-selection-chars 25000
--en-regression-tolerance 0
--min-candidate-gain 1
--min-ptbr-improvement 0.01
--model-config-json /caminho/local/config.json
```

Interpretação dos campos principais do JSON:

- `validation.entries[]`: comparação dos budgets/estratégias na validation completa, incluindo igualdade documento a documento da sequência de IDs especiais entre controle e variante;
- `validation.winner`: campeão escolhido sem ver holdout;
- `selection.greedy_validation_characters`: recorte usado apenas na busca greedy, contrastado com `validation_characters` completo;
- `holdout.baseline_metrics`: controle inalterado em PT-BR e EN;
- `holdout.entries[]`: braços pré-selecionados comparados em holdout;
- `holdout.champion_gate_pass`: gate confirmatório;
- `recommendation.action`: `candidate_for_post_training_validation` ou `keep_base_conservative`; `extension_adoption_authorized` permanece `false` e adoção depende de validação real em pós-treino;
- `recommendation.blocked_reasons`: motivos estruturais/metodológicos do bloqueio, incluindo controle sintético, probes regredidos ou incompatibilidade de embeddings;
- `embedding_extension_plan`: decomposição base, requisitos de linhas novas e compatibilidade estrutural opcional com `config.json` (`vocab_size`, `tie_word_embeddings`, padding e colisão dos IDs adicionados com BOS/EOS/PAD, inclusive listas), sem carregar ou modificar pesos.

## 6. Adaptação de vocabulário no pós-treino preservando inglês

Somente para `recommendation.action == "candidate_for_post_training_validation"`, e ainda assim como candidato experimental:

1. **Preserve IDs antigos:** IDs `0..base.next_token_id-1` não podem ser remapeados. Tokens novos começam em `base.next_token_id`.
2. **Preserve especiais:** `<|im_start|>`, `<|im_end|>`, EOS/BOS/PAD/UNK e tokens de ferramenta devem continuar atômicos e com os mesmos IDs.
3. **Tokenizer e checkpoint andam juntos:** um tokenizer estendido com checkpoint antigo é incompatível; checkpoint estendido com tokenizer antigo também.
4. **Input embedding:** adicione uma linha por token novo. Inicialização mínima auditável: média das linhas da decomposição base do token; alternativa HF: `mean_resizing=True`.
5. **Output embedding/lm_head:**
   - se embeddings forem tied, a mesma linha expandida vale para entrada/saída;
   - se forem untied, expanda também `lm_head`; caso contrário o modelo nunca poderá emitir o token novo corretamente.
6. **Inicialização avançada:** WECHSEL/FOCUS são referências para inicialização semanticamente informada; não foram implementadas aqui porque exigem recursos/modelos adicionais e sairiam do escopo offline.
7. **Treino:** tokens novos precisam aparecer em dados de pós-treino PT-BR. Congelar embeddings preserva mais EN, mas aprende menos os tokens novos; destravar só linhas novas é menos invasivo; destravar tudo pode causar deriva bilíngue e precisa gate EN.
8. **Validação obrigatória:** depois do treino real, repetir tokenização holdout PT-BR/EN e o piloto de instruções com respostas reais. Só reportar melhor compreensão se o critério de respostas melhorar sem regressões relevantes.

Limite de added tokens: não existe um limite universal único, mas cada adição custa linhas em embedding/head, memória, treino e risco de fragmentação/overlap. Por isso os budgets são contidos. Além disso, em HF, added tokens são literais extraídos antes da pipeline; se a intenção for integrar merges ao BPE em vez de matching literal, a alternativa correta é treinar/fusionar o vocabulário e validar serialização, não apenas chamar `add_tokens`.

## 7. Piloto pareado de compreensão de instruções — sem modelos

O scorer offline compara respostas já gravadas em arquivo para dois braços:

- `control`: tokenizer/modelo base inalterado;
- `variant`: tokenizer estendido/pós-treino candidato.

Tarefas fixture independentes estão em `tests/fixtures/tokenizacao_ptbr_instruction_tasks.jsonl`. Elas não são traduções literais umas das outras; `pair_id` apenas agrupa dimensões comparáveis (formato, lista, restrição), evitando vazamento lexical direto entre idiomas. As respostas em `tokenizacao_ptbr_instruction_responses_synthetic.jsonl` são **sintéticas** e existem apenas para testar o scorer; não são evidência de modelo.

Rodar smoke do scorer:

```bash
python -m scripts.tokenizacao_ptbr \
  --instruction-tasks tests/fixtures/tokenizacao_ptbr_instruction_tasks.jsonl \
  --instruction-responses tests/fixtures/tokenizacao_ptbr_instruction_responses_synthetic.jsonl \
  --instruction-output /tmp/tokenizacao_ptbr_instrucoes.json
```

Formato de tarefa JSONL:

```json
{"task_id":"pt-format-001","language":"pt-BR","pair_id":"format-json","instruction":"...","checks":[{"type":"json_keys","required":["resumo","status"],"exact":true}]}
```

Formato de resposta JSONL:

```json
{"task_id":"pt-format-001","arm":"control","response":"...","synthetic":false}
{"task_id":"pt-format-001","arm":"variant","response":"...","synthetic":false}
```

Tipos de checks implementados: `contains_all`, `contains_any`, `not_contains`, `regex`, `line_count`, `starts_with`, `ends_with`, `char_count`, `json_keys`. Uma tarefa passa somente se todos os checks passarem. `json_keys` usa JSON estrito: `NaN`, `Infinity` e `-Infinity` são inválidos. O validador rejeita `response` não-string, resposta para `task_id` inexistente e qualquer `pair_id` sem exatamente uma tarefa PT-BR e uma EN. O relatório separa acurácia por língua e por classe de resposta (`synthetic`, `real`, `unlabeled`), lista regressões/melhoras individuais contra o controle e inclui SHA-256/tamanho da resposta de cada braço para auditoria contra o arquivo de entrada.

Para uso real em pós-treino:

1. use as mesmas tarefas independentes PT-BR/EN para control e variant;
2. grave respostas reais em arquivo, uma linha por braço;
3. pontue com o comando acima;
4. trate amostras pequenas como piloto; aumente o número de exemplos antes de decisão forte;
5. não converta economia de tokens em alegação semântica sem esse tipo de evidência.

## 8. Limitações explícitas

- Nenhum corpus externo do usuário foi medido neste PR; o código aceita o corpus UTF-8 local do usuário. Resultados numéricos de compressão só devem ser citados depois de rodar esse corpus.
- Nenhum modelo foi executado; não há resultado real de compreensão, acurácia downstream ou latência.
- As respostas sintéticas do fixture validam o scorer, não um tokenizer/modelo.
- O greedy marginal não garante ótimo global; budgets e pool são contidos para manter o protótipo pequeno.
- Candidatos são lexicais/morfológicos aproximados por Unicode words e substrings; não há análise linguística completa de PT-BR.
- Added tokens literais podem quebrar merges longos existentes ao redor das bordas; por isso a seleção mede economia marginal real no wrapper em vez de usar apenas frequência.
- `HFTokenizerAdapter.from_file` exige `tokenizers` instalado localmente; sem a pipeline real o arquivo `tokenizer.json` não é interpretado por aproximação parcial.
- Corpora EN/EN-holdout precisam ser representativos do uso real; um EN apenas de programação ou apenas prosa pode esconder regressões.
- Roundtrip exato é necessário para integridade, mas não suficiente para qualidade semântica.
- Não há promessa de troca universal de vocabulário entre modelos distintos: cada arquitetura/checkpoint exige validação de IDs, embeddings, head, tokenizer_config e chat template.
