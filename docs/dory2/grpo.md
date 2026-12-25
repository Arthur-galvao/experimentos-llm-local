# F1c-v2: Dr. GRPO Offline sobre Rollouts TACO do Dory2.0

Desenho experimental e implementação básica (CPU/PyTorch) de **Dr. GRPO offline** consumindo rollouts verificados de `scripts.dory2_rollout`.

## Desenho Experimental

- **Hipótese**: otimizar a política com vantagem centrada por grupo sem normalização por desvio-padrão (Dr. GRPO) e penalidade de comprimento/custo limitada (`len_alpha=0.1`) reduz tokens gerados por acerto em código/raciocínio sem degradar `pass@1`, evitando o viés de dificuldade e o viés de comprimento do GRPO padrão.
- **Controle vs Tratamento**:
  - **Controle (`len_alpha=0.0`)**: recompensa pura de acerto (`1.0` se passou no sandbox e não vazio, `0.0` caso contrário), sem qualquer penalidade de comprimento, loops ou truncamento.
  - **Tratamento (`len_alpha>0`)**: a penalidade é aplicada **somente a acertos**. Falhas (inclusive vazias, longas ou truncadas) têm recompensa fixa `0.0`. Para um acerto, a penalidade bruta é `len_alpha * max(0, completion_tokens - free_tokens) / l_ref * (1 + loop_cost_scale * (loops - 1)) + truncated_penalty` (o termo de truncamento só entra se `truncated=True`), e a recompensa final é `max(R_min, 1.0 - penalidade_bruta)`, com `R_min=0.001`.
- **Garantia `acerto > falha`**: como a recompensa de acerto tem piso positivo `R_min`, qualquer acerto — mesmo com 11k ou 100k tokens, `loops=4`, truncamento e `len_alpha` alto — permanece estritamente acima da recompensa de falha (`0.0`). Assim, uma solução correta longa nunca vale menos que uma falha curta; a penalidade apenas ordena acertos entre si até o piso.
- **Vantagem por grupo isolado (Dr. GRPO)**: para cada identidade isolada com `G >= 2` seeds distintas, `A_i = r_i - mean(r_1..r_G)` (sem dividir por `std`; `--normalize-std` existe apenas como ablação). A identidade não é apenas `task_id`: inclui tarefa (`benchmark`, `task_id`, hashes de testes/protocolo quando presentes), `prompt_sha256`, política/modelo/base/revisão, tokenizer, quantização, versão da política, adapter/revisão/hash e configuração de geração (`loops`, `kv_mode`, `max_tokens`, `temperature`, `top_p`, `thinking`, `per_request_loops`). Campo ausente nunca se mistura com campo presente — nem mesmo presente como `null` — e `old_logprobs` separa os modos ausente, presente-`null` e presente com valores. Se todos os rollouts do grupo errarem, todas as recompensas são `0.0` e todas as vantagens são exatamente `0.0`; o grupo é contabilizado como `zero_variance_groups` e pode ser descartado com `--drop-zero-variance`.
- **Validação de integridade**: duplicatas são rejeitadas somente na mesma identidade isolada `(group_key, seed)`; a mesma seed pode existir em políticas/prompts isolados sem colisão. `completion_tokens` é obrigatório, inteiro e `>= 0` e representa custo real, inclusive tokens de parada/espaços sem resposta final. Falhas sem resposta final — vazias, whitespace-only ou reasoning-only — preservam esse custo, recebem recompensa `0.0`, entram na média/vantagem do grupo, mas ficam com `has_trainable_completion=false` e fora de cache/loss; `passed=true` sem resposta final ou `empty=true` com resposta final não vazia são contradições e abortam o lote. `completion_tokens=0` continua incompatível com texto de completion presente. Metadados de geração/proveniência com tipo inválido e `old_logprobs` com NaN/inf ou logprob positivo abortam o lote.
- **Objetivo mascarado**: perda PPO/GRPO com clipping (`clip_eps=0.2`) aplicada estritamente sobre tokens de `completion_mask` (prompt e padding zerados), opcionalmente normalizada por `B * max_completion_len` e com termo KL contra `ref_logprobs`. No update real, labels de scaffolding injetado pelo chat template (`<think>`; o bloco vazio `<think></think>` quando `thinking=false`) também são mascarados porque não foram amostrados pela política; o `</think>` amostrado em modo thinking e os terminadores/EOS permanecem supervisionados.
- **Métricas de avaliação**: comparar controle vs tratamento via `python -m scripts.dory2_report` (pareado por `(benchmark, task_id, seed)`): `pass@1` (McNemar + bootstrap IC), `completion_tokens_per_pass`, `seconds_per_pass`, `truncated_rate`, `empty_rate` e fronteira de Pareto.

## Formato canônico de completion

O batch aceita `completion` já serializada somente se ela fizer parse exato no template canônico do Dory2.0 e corresponder a `reasoning`/`content`; na ausência dela, reconstrói com a mesma função compartilhada usada por rollout/data. Tags residuais/desbalanceadas e tokens especiais vazados (ex.: `<|im_start|>`, `<|im_end|>`) abortam o registro com erro de validação em vez de entrar no treino.

## Discordância binária vs variação de recompensa

Seguindo o achado do Community Memo 2607.00152, o contraste binário mais direto de GRPO vem de grupos **mistos** (`0% < p < 100%` de acertos): pelo menos uma seed acerta e pelo menos uma erra. Isso é diferente de **variação de recompensa**: um grupo 100% correto não tem discordância binária, mas ainda pode ter vantagens não nulas quando `len_alpha > 0` faz um acerto curto valer mais que um acerto longo. Esse grupo unânime não ensina "acertar vs errar", mas ensina concisão condicionada ao acerto.

`build_grpo_dataset` reporta, sobre os grupos elegíveis (após `arm` e `min_group_size`), contagem e fração de:

- `pass_outcome_all_wrong_*`: `p=0%`, todos errados;
- `pass_outcome_mixed_binary_*`: `0% < p < 100%`, discordância binária mista;
- `pass_outcome_all_correct_*`: `p=100%`, todos certos;
- `pass_outcome_all_correct_with_reward_variation_*`: grupos 100% certos que ainda preservam sinal de comprimento/custo nas recompensas.

O resumo também reporta o **custo hipotético de cobertura** do filtro (`binary_disagreement_filter_would_drop_*` e `would_keep_*`) mesmo quando ele está desligado; quando ativo, `binary_disagreement_filtered_*` separa os descartes 0% e 100% corretos. Comparação mínima coberta nos testes: 0% / 50% / 100% de acerto — por padrão os três grupos entram; com o filtro opt-in, apenas o grupo misto de 50% permanece, descartando 2/3 dos grupos e 2/3 dos rollouts nesse exemplo.

`--require-binary-disagreement` (`require_binary_disagreement=True`) é **opt-in e desligado por padrão**. Ele não deve ser confundido com `--drop-zero-variance`: o primeiro filtra pela unanimidade/mistura de acertos binários; o segundo filtra pela ausência de variação nas vantagens. Em particular, `drop_zero_variance` pode manter um grupo 100% correto com comprimentos diferentes quando `len_alpha > 0`, enquanto `require_binary_disagreement` o rejeita. Ativar o filtro sem cuidado pode reduzir cobertura e rejeitar justamente acertos curtos unânimes que fornecem o sinal de concisão desejado.
## Regra sobre `old_logprobs` e política geradora (sem inventar logprobs)

O servidor OpenAI-compatível usado em `scripts.dory2_rollout` normalmente não grava `old_logprobs` por token no JSONL. Este módulo **nunca inventa** `old_logprobs`:
1. Se o JSONL contiver `old_logprobs` gravados pelo amostrador, eles são preservados no lote (`recorded_old_logprobs_count`) e validados como lista finita de logprobabilidades não positivas.
2. Caso contrário, o caminho real de update computa os logprobs da política inicial local somente depois de comprovar que os metadados da política geradora do batch coincidem com o checkpoint/adapter/tokenizer/precisão configurados e que `checkpoint_fingerprint` do cache corresponde ao conteúdo real de `--model-path`. Isso é uma verificação de consistência offline por proveniência, **não** prova de amostragem on-policy.
3. `suffix-update` rejeita batch que misture políticas, rollouts com e sem `old_logprobs`, quantização diferente de `none`, versão/adapter/tokenizer/base incompatíveis, truncamento, fingerprint ausente/divergente ou tokens divergentes do cache. O manifesto é indexado por `cache_key` e cada entrada `.pt`/`.npz` é carregada e validada sob demanda por rollout/microbatch, em vez de carregar todo o cache em RAM. O resultado explicita `on_policy_claimed=false`.

Para coletar proveniência útil, `scripts.dory2_rollout` aceita flags aditivas `--base-model-id`, `--base-model-revision`, `--policy-version`, `--adapter-id`, `--adapter-revision`, `--adapter-sha256`, `--quantization`, `--tokenizer-id`, `--tokenizer-revision` e `--prompt-template-version`. Elas não são presumidas: arquivos antigos sem os campos continuam legíveis, mas retomada recusa mistura ausente/presente e o update real exige os campos explicitamente.

## Uso via CLI

```bash
# 1. Coletar rollouts multi-seed (G >= 2) com scripts.dory2_rollout
#    (--samples-per-task 4 gera 4 seeds por task_id)

# 2. Montar lote offline — tratamento (len_alpha=0.1), com entrada auxiliar para cache por rollout
python -m scripts.dory2_grpo build-batch \
  --len-alpha 0.1 --l-ref 1024 \
  -o results/grpo_f1cv2_alpha01.jsonl \
  --cache-input-output results/grpo_f1cv2_alpha01.cache_input.jsonl \
  results/dory2_rollout_shard*.jsonl

# 3. Gerar cache de sufixo na máquina real usando o JSONL auxiliar.
#    O task_id desse arquivo é cache_key único por tarefa/prompt/política/seed.
#    Exemplo de preparação da Fase A existente (não executa geração online):
python -m scripts.dory2_suffix \
  --data results/grpo_f1cv2_alpha01.cache_input.jsonl \
  --cache-dir results/grpo_suffix_cache \
  --mode phase_a --split all --execute --model-path /caminho/local/dory2

# 4. Update offline real opt-in no sufixo LoRA (uma política por execução).
#    Exige proveniência explícita no batch, quantization='none', fingerprint do
#    checkpoint local igual ao do cache, tokens bit-a-bit iguais aos tokens
#    re-tokenizados e rollout não truncado.
python -m scripts.dory2_grpo suffix-update \
  --batch results/grpo_f1cv2_alpha01.jsonl \
  --cache-dir results/grpo_suffix_cache \
  --adapter-output results/grpo_suffix_lora.pt \
  --model-path /caminho/local/dory2 \
  --tokenizer-id <id-real> --tokenizer-revision <rev-real> \
  --policy-version <versao-da-politica> \
  --adapter-id base --adapter-revision none \
  --quantization none --num-loops 2 --dtype bfloat16 --backend-gdp fla --device cuda

# 5. Montar lote offline — controle (len_alpha=0.0)
python -m scripts.dory2_grpo build-batch \
  --len-alpha 0.0 --l-ref 1024 \
  -o results/grpo_f1cv2_ctrl.jsonl \
  results/dory2_rollout_shard*.jsonl

# 6. Smoke test CPU do objetivo PyTorch mascarado (clipping + gradiente)
python -m scripts.dory2_grpo smoke-cpu --steps 2 --len-alpha 0.1 --kl-beta 0.01
```

## Testes CPU

```bash
python3 -m pytest -q tests/test_dory2_grpo.py tests/test_dory2_grpo_suffix.py tests/test_dory2_rollout.py
```

## Compatibilidade com o contrato suffix-only revisado

A interface `suffix_logprobs_interface(state, attention_mask, cond, suffix_module, labels, chunk_size=...)` permanece o único ponto de contato com o sufixo. O update GRPO rejeita rollout `truncated=true` antes de codificar: acrescentar `<|im_end|>`/EOS a uma geração cortada não prova os tokens da política geradora. Também rejeita truncamento por `max_seq_len` antes do terminador; quando o contrato revisado de SFT informa `final_terminator_index`, uma cauda cortada somente depois desse terminador final é aceita porque todos os tokens da resposta e o fechamento supervisionado permanecem no cache. Rollouts semanticamente vazios/sem resposta final — inclusive com custo positivo de parada, espaços ou scaffold canônico — continuam influenciando a média e as vantagens do grupo no batch, mas são omitidos do JSONL de cache e do forward/loss. Isso também os mantém compatíveis com a validação revisada de SFT, que rejeita completion sem resposta final; treinar trajetórias reasoning-only exigiria um contrato de cache RL separado e não é reivindicado aqui.

## Limites atuais

- O caminho real é deliberadamente mínimo: uma ou mais passadas offline sobre um batch já coletado, uma única política por execução, sem framework RL externo e sem geração online. Não há prova de on-policy; o resultado sempre reporta `on_policy_claimed=false`.
- O operador precisa informar proveniência verdadeira na coleta/CLI. Metadados errados ou inventados invalidam a garantia, porque o código só pode verificar consistência interna — não medir o servidor remoto.
- O cache precisa ser gerado a partir do JSONL auxiliar cujo `task_id` é `cache_key`; caches SFT antigos com um único exemplo por `task_id` não representam grupos multi-seed e são rejeitados por ausência de entradas ou divergência de tokens.
- `old_logprobs` gravados são aceitos somente se a contagem bater exatamente com os tokens amostrados supervisionados após mascarar scaffolding template-forced. Sem eles, os logprobs iniciais são computados localmente após as verificações de proveniência/precisão; quantização não é aceita.
