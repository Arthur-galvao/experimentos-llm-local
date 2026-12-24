# Dory2.0 — Coleta de Rollouts sobre TACO Local (`dory2_rollout`)

Módulo para coletar rollouts de treino verificados em sandbox sobre problemas TACO locais, pronto para distribuição por shards nos PCs da lan house (ex.: 32 GB RAM / 8 GB VRAM, RTX 4060 ou 5060 Ti).

## Arquitetura e Referência Oficial

- Modelo alvo: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (arquitetura `Dory2ForCausalLM`, híbrida Gated DeltaProduct + atenção com recorrência elástica de `1..4` loops; **não** usa `AutoModel` padrão do HF nem nGPT legado).
- Referência verificada: README e `config.json` no commit `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` (`loop_conditioning_max_loops: 4`, amostragem recomendada `temperature=1.0`, `top_p=0.95`, KV cache recorrente `per_loop` ou `last_loop`).
- Em GPUs de 8 GB VRAM, prefira `--kv-mode last_loop` (mantém a memória do KV cache no tamanho de 1 loop) e `--loops 2` como ponto de partida recomendado pela NVIDIA.
- A geração usa **import tardio** de `lib.dory2_client.generate(...)` (implementado por outra frente), falando com o servidor local OpenAI-compatível (`llama-server --alias dory` na porta `8080` ou `vllm serve`).

## Uso da CLI

```bash
python -m scripts.dory2_rollout \
  --taco-path data/f1a/problems_v3.jsonl \
  --output results/dory2_rollout_shard0.jsonl \
  --sft-output results/dory2_sft_shard0.jsonl \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --loops 2 \
  --kv-mode last_loop \
  --arm dory2_L2_last \
  --seed 42 \
  --max-tokens 4096 \
  --shard-index 0 \
  --num-shards 4
```

### Flags principais

- `--taco-path`: JSONL/JSON local do TACO (`f1a/problems_v3.jsonl`, TACO bruto ou Tarefas JSONL `{task_id, prompt, tests}`).
- `--output`: JSONL de resultado padrão (um por rollout/tarefa) + `prompt`, `content`, `reasoning` e `completion`.
- `--sft-output`: opcional; exporta Treino JSONL `{task_id, prompt, completion}` contendo apenas rollouts aprovados no sandbox, não truncados e não vazios (mantendo o mais curto por `task_id`). Use `--export-sft-only` para reexportar sem gerar novos rollouts.
- `--shard-index` / `--num-shards`: divide deterministicamente as tarefas filtradas (`i % num_shards == shard_index`), permitindo rodar um shard por PC da lan house.
- `--seed` / `--samples-per-task`: controla a semente base (com múltiplos rollouts por tarefa, usa `seed + k`).
- **Resume automático**: chaves `(task_id, seed)` já presentes em `--output` são puladas; linhas truncadas de crash anterior são ignoradas com segurança. Use `--no-resume` para recomeçar do zero.
- **Anti-vazamento**: reutiliza `lib.f1a._overlap_checker` (13-gram, limiar padrão `0.3`) e `lib.f1a.MULTI_ANSWER_RE`. Aceita `--leakage-ref <arquivo.jsonl>` (repetível), `--exclude-ids <arquivo>`, `--check-builtin-benchmarks` (custom_bench + SciCode em cache) e `--check-hub-benchmarks` (`lib.f1a._bench_texts()`).

## Schemas de Saída

- **Resultado JSONL (`--output`)**: `task_id`, `benchmark`, `arm`, `seed`, `passed`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens` (`null` se desconhecido), `elapsed_s`, `truncated`, `empty`, `model`, `loops`, `kv_mode`, além de `prompt`, `content`, `reasoning`, `completion`, `error_type`, `sandbox_elapsed_s`, `shard_index`, `num_shards`, `thinking`, `temperature`, `top_p`.
- **Treino JSONL (`--sft-output`)**: `{task_id, prompt, completion}` com `completion` no formato bruto `<think>...</think>\n<content>`.

## Testes (CPU)

```bash
python -m pytest tests/test_dory2_rollout.py -v
```

## Limitações

- Requer um arquivo TACO local (não baixa pesos nem datasets automaticamente).
- Depende da frente `lib.dory2_client` em runtime para chamar o servidor `llama.cpp`/vLLM; nos testes unitários usa-se cliente fake.
- Os parâmetros `--loops` e `--kv-mode` são registrados nos metadados do resultado; no `llama.cpp`, esses parâmetros são fixados no startup do `llama-server` via `--override-kv`.
