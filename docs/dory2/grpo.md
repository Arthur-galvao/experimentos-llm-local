# F1c-v2: Dr. GRPO Offline sobre Rollouts TACO do Dory2.0

Desenho experimental e implementação básica (CPU/PyTorch) de **Dr. GRPO offline** consumindo rollouts verificados de `scripts.dory2_rollout`.

## Desenho Experimental

- **Hipótese**: otimizar a política com vantagem centrada por grupo sem normalização por desvio-padrão (Dr. GRPO) e penalidade de comprimento/custo limitada (`len_alpha=0.1`) reduz tokens gerados por acerto em código/raciocínio sem degradar `pass@1`, evitando o viés de dificuldade e o viés de comprimento do GRPO padrão.
- **Controle vs Tratamento**:
  - **Controle (`len_alpha=0.0`)**: recompensa pura de acerto (`1.0` se passou no sandbox e não vazio, `0.0` caso contrário), sem qualquer penalidade de comprimento, loops ou truncamento.
  - **Tratamento (`len_alpha>0`)**: a penalidade é aplicada **somente a acertos**. Falhas (inclusive vazias, longas ou truncadas) têm recompensa fixa `0.0`. Para um acerto, a penalidade bruta é `len_alpha * max(0, completion_tokens - free_tokens) / l_ref * (1 + loop_cost_scale * (loops - 1)) + truncated_penalty` (o termo de truncamento só entra se `truncated=True`), e a recompensa final é `max(R_min, 1.0 - penalidade_bruta)`, com `R_min=0.001`.
- **Garantia `acerto > falha`**: como a recompensa de acerto tem piso positivo `R_min`, qualquer acerto — mesmo com 11k ou 100k tokens, `loops=4`, truncamento e `len_alpha` alto — permanece estritamente acima da recompensa de falha (`0.0`). Assim, uma solução correta longa nunca vale menos que uma falha curta; a penalidade apenas ordena acertos entre si até o piso.
- **Vantagem por grupo (Dr. GRPO)**: para cada `task_id` com `G >= 2` seeds distintas, `A_i = r_i - mean(r_1..r_G)` (sem dividir por `std`; `--normalize-std` existe apenas como ablação). Se todos os rollouts do grupo errarem, todas as recompensas são `0.0` e todas as vantagens são exatamente `0.0`; o grupo é contabilizado como `zero_variance_groups` e pode ser descartado com `--drop-zero-variance`.
- **Objetivo mascarado**: perda PPO/GRPO com clipping (`clip_eps=0.2`) aplicada estritamente sobre tokens de `completion_mask` (prompt e padding zerados), opcionalmente normalizada por `B * max_completion_len` e com termo KL contra `ref_logprobs`.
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
## Regra sobre `old_logprobs` (sem inventar logprobs)

O servidor OpenAI-compatível usado em `scripts.dory2_rollout` normalmente não grava `old_logprobs` por token no JSONL. Este módulo **nunca inventa** `old_logprobs`:
1. Se o JSONL contiver `old_logprobs` gravados pelo amostrador, eles são preservados no lote (`recorded_old_logprobs_count`).
2. Caso contrário (`old_logprobs: null`), antes das épocas internas de atualização, o loop de treino deve computar `old_logprobs` reais sob a política inicial congelada `pi_old` via `lib.dory2_grpo.compute_old_logprobs(model, input_ids, target_ids, completion_mask)` (equivalente a 1 passada de política de comportamento congelada em RL offline / on-policy iterativo).

## Uso via CLI

```bash
# 1. Coletar rollouts multi-seed (G >= 2) com scripts.dory2_rollout
#    (--samples-per-task 4 gera 4 seeds por task_id)

# 2. Montar lote offline — tratamento (len_alpha=0.1)
python -m scripts.dory2_grpo build-batch \
  --len-alpha 0.1 --l-ref 1024 \
  -o results/grpo_f1cv2_alpha01.jsonl \
  results/dory2_rollout_shard*.jsonl

# 3. Montar lote offline — controle (len_alpha=0.0)
python -m scripts.dory2_grpo build-batch \
  --len-alpha 0.0 --l-ref 1024 \
  -o results/grpo_f1cv2_ctrl.jsonl \
  results/dory2_rollout_shard*.jsonl

# 4. Smoke test CPU do objetivo PyTorch mascarado (clipping + gradiente)
python -m scripts.dory2_grpo smoke-cpu --steps 2 --len-alpha 0.1 --kl-beta 0.01
```

## Testes CPU

```bash
python3 -m pytest -q tests/test_dory2_grpo.py
```

## Limites atuais

- Implementação básica focada no pipeline de dados, recompensas, vantagens e objetivo PyTorch mascarado; não inclui loop completo de fine-tuning LoRA/QLoRA sobre o checkpoint de 4B nem tokenização específica do Dory2.0 (que depende do loader/tokenizer próprio em `lib/dory2_train.py` com GPU).
- Sem `old_logprobs` gravados durante a coleta no servidor, o treino offline usa `pi_old` computado pelo checkpoint inicial antes do update, assumindo que os rollouts vieram desse mesmo checkpoint (off-policy severo exige gravar logprobs reais na coleta).
