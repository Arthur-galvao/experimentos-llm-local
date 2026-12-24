# Dory2.0 — Preparação de Dataset SFT (`data`)

Pipeline CPU-only para montar datasets SFT de **autodestilação por profundidade** a partir de rollouts já coletados do `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (referência oficial `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`). Esta frente **não gera rollouts** nem baixa pesos.

## Por que autodestilação por profundidade no Dory2.0

No Dory2.0 (arquitetura híbrida Gated DeltaProduct + atenção com bloco recorrente compartilhado de `1` a `4` loops), mais loops aumentam a taxa de acerto e encurtam o raciocínio gerado (em média -34%, -42% e -44% tokens de saída em `K=2, 3, 4` vs. `K=1`, segundo o README oficial). Selecionar, por tarefa, a solução **verificada e mais econômica** entre loops permite treinar SFT com traços curtos e corretos para reduzir custo em GPUs locais (8 GB VRAM).

## Contratos de entrada e saída

### Entrada (`--rollouts`)
JSONL padrão de resultado estendido com texto do rollout:
```json
{
  "task_id": "taco/001",
  "benchmark": "taco_train",
  "arm": "dory2_k4",
  "seed": 0,
  "passed": true,
  "prompt_tokens": 120,
  "completion_tokens": 150,
  "reasoning_tokens": 90,
  "elapsed_s": 1.4,
  "truncated": false,
  "empty": false,
  "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
  "loops": 4,
  "kv_mode": "last_loop",
  "prompt": "...",
  "content": "resposta final sem tags",
  "reasoning": "raciocínio sem tags (ou vazio/null em nothink)"
}
```
Opcionalmente, `--tasks` aceita JSONL `{task_id, prompt, ...}` para hidratar `prompt` ausente.

### Saída (`--out-dir`)
- `train.jsonl` e `val.jsonl`: JSONL de treino padrão `{task_id, prompt, completion}`.
  - Formato de `completion` fiel ao `chat_template.jinja` oficial do Dory2.0:
    - Com raciocínio: `"<think>\n" + reasoning + "</think>" + content`
    - Sem raciocínio (`nothink`): `"<think></think>" + content`
- `manifest.json`: configuração usada, hashes SHA-256 de entradas e saídas, contagens de rejeição por motivo e estatísticas de economia de tokens entre loops.

## Uso via CLI

```bash
python -m scripts.dory2_data \
  --rollouts results/rollouts_k1.jsonl results/rollouts_k2.jsonl results/rollouts_k4.jsonl \
  --train-sources taco_train math_train \
  --holdout data/eval_holdout.jsonl data/holdout_ids.txt \
  --selection-policy min_tokens \
  --exclude-nothink \
  --val-ratio 0.1 \
  --split-seed 42 \
  --out-dir data/dory2_sft
```

### Principais opções
- `--train-sources` / `--exclude-benchmarks`: filtra origens pelo campo `benchmark`.
- `--selection-policy`: `min_tokens` (padrão; menor `completion_tokens` entre loops) ou `min_compute` (menor `completion_tokens * (28 + 24 * loops)`).
- `--min-loops` / `--max-loops`: restringe o intervalo de profundidade (ex.: `--min-loops 2` para destilar apenas de professores mais profundos).
- `--exclude-nothink`: descarta rollouts com `reasoning` vazio ou `null`.
- `--holdout`: aceita JSONL (`task_id` e/ou `prompt`) ou TXT (um `task_id` por linha). Bloqueia vazamento por `task_id`, prompt normalizado exato e sobreposição de n-gramas (`--ngram-size`, `--overlap-threshold`).

## Regras de qualidade e reprodutibilidade
- **Rejeição estrita**: descarta `passed != true`, `truncated == true`, `empty == true`, `content` vazio, JSON inválido, tags `<think>`/`</think>` residuais/desbalanceadas em `reasoning` ou `content`, tokens especiais vazados (ex.: `<|im_start|>`, `<|im_end|>`) e campo `completion` fornecido que não faça parse canônico ou diverja de `reasoning`/`content`.
- **Deduplicação**: escolhe uma única solução por `task_id` e depois deduplica por `prompt` normalizado (mantendo a mais econômica).
- **Split estável**: atribui `train`/`val` por hash SHA-256 de `(split_seed, prompt_hash)`, garantindo zero vazamento entre splits e estabilidade ao adicionar novas tarefas.

## Testes CPU

```bash
pytest tests/test_dory2_data.py
```

## Limitações
- Não gera nem verifica rollouts em sandbox; depende de `passed`, `truncated` e contagens de tokens já preenchidos pela frente de avaliação/rollout.
- Anti-vazamento por n-gramas usa sobreposição lexical de palavras (`[a-z0-9]+`); paráfrases semânticas sem termos em comum exigem inclusão do `task_id` no holdout.
- Não faz tokenização com o tokenizador HF nem baixa pesos/arquivos do modelo.
