# Dory2.0 — Coleta de Rollouts sobre TACO Local (`dory2_rollout`)

Módulo para coletar rollouts de treino verificados em sandbox sobre problemas TACO locais, pronto para distribuição por shards nos PCs da lan house (ex.: 32 GB RAM / 8 GB VRAM, RTX 4060 ou 5060 Ti).

## Arquitetura e Referência Oficial

- Modelo alvo: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (arquitetura `Dory2ForCausalLM`, híbrida Gated DeltaProduct + atenção com recorrência elástica de `1..4` loops; **não** usa `AutoModel` padrão do HF nem nGPT legado).
- Referência verificada: README e `config.json` no commit `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` (`loop_conditioning_max_loops: 4`, amostragem recomendada `temperature=1.0`, `top_p=0.95`, KV cache recorrente `per_loop` ou `last_loop`).
- Em GPUs de 8 GB VRAM, prefira `--kv-mode last_loop` (mantém a memória do KV cache no tamanho de 1 loop) e `--loops 2` como ponto de partida recomendado pela NVIDIA.
- A geração usa **import tardio** de `lib.dory2_client.generate(...)` (implementado por outra frente), falando com o servidor local OpenAI-compatível (`llama-server --alias dory` na porta `8080` ou `vllm serve`).
- Para o contrato de transição em RL/RFT desacoplado na LAN (`rollouts → política geradora → old_logprobs → update`, não-equivalência GGUF/NVFP4 ↔ BF16 e versionamento de política), veja [`8gb.md`](8gb.md) §7 e [`8gb-training.md`](8gb-training.md) §7.3.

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
- `--sft-output`: opcional; exporta Treino JSONL `{task_id, prompt, completion}` contendo apenas rollouts aprovados no sandbox, não truncados, não vazios e com `completion` válida no template canônico. A exportação deduplica por `task_id` e por prompt normalizado, respeita `--exclude-ids`, `--leakage-ref`/flags de benchmark e holdout configurado, inclusive com `--export-sft-only`. Use `--sft-holdout` (repetível) para informar JSONL/TXT de holdout na exportação.
- `--shard-index` / `--num-shards`: divide deterministicamente as tarefas filtradas (`i % num_shards == shard_index`), permitindo rodar um shard por PC da lan house.
- `--seed` / `--samples-per-task`: controla a semente base (com múltiplos rollouts por tarefa, usa `seed + k`).
- **Resume com validação de integridade**: chaves `(task_id, seed)` já concluídas em `--output` são puladas somente após validar compatibilidade de `model`, `arm`, `seed`, `loops`, `kv_mode`, `max_tokens`, `temperature`, `top_p`, `thinking`, `benchmark`, `shard_index`, `num_shards`, `prompt` e `tests_sha256`. Linhas corrompidas no meio do arquivo, linhas completas inválidas e duplicatas são recusadas (`RolloutIntegrityError`). Apenas um último registro interrompido sem `\n` final é truncado com segurança (`fsync`) e regerado. Cada registro gravado usa `flush()` + `os.fsync()`.
- **Falhas de infraestrutura do sandbox**: exceções ou `error_type` de infraestrutura (`NoTests`, `InfraError`, `SandboxInfraError`, `SandboxError`, `RunnerError`) levantam `SandboxInfraError` sem gravar falso negativo `passed=False`.
- **Anti-vazamento**: reutiliza `lib.f1a._overlap_checker` (13-gram, limiar padrão `0.3`) e `lib.f1a.MULTI_ANSWER_RE`. Aceita `--leakage-ref <arquivo.jsonl>` (repetível), `--exclude-ids <arquivo>`, `--check-builtin-benchmarks` (custom_bench + SciCode em cache) e `--check-hub-benchmarks` (`lib.f1a._bench_texts()`).

## Schemas de Saída

- **Resultado JSONL (`--output`)**: `task_id`, `benchmark`, `arm`, `seed`, `passed`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens` (`null` se desconhecido), `elapsed_s`, `truncated`, `empty`, `model`, `loops`, `kv_mode`, `max_tokens`, `tests_sha256`, além de `prompt`, `content`, `reasoning`, `completion`, `error_type`, `sandbox_elapsed_s`, `shard_index`, `num_shards`, `thinking`, `temperature`, `top_p`.
- **Treino JSONL (`--sft-output`)**: `{task_id, prompt, completion}` com `completion` no formato canônico do `chat_template.jinja` do Dory2.0: com raciocínio `"<think>\n" + reasoning + "</think>" + content`; sem raciocínio `"<think></think>" + content`. Tags `<think>`/`</think>` residuais ou desbalanceadas e tokens especiais vazados (ex.: `<|im_start|>`, `<|im_end|>`) invalidam o exemplo.

## Testes (CPU)

```bash
python -m pytest tests/test_dory2_rollout.py -v
```

## Limitações

- Requer um arquivo TACO local (não baixa pesos nem datasets automaticamente).
- Depende da frente `lib.dory2_client` em runtime para chamar o servidor `llama.cpp`/vLLM; nos testes unitários usa-se cliente fake.
- Os parâmetros `--loops` e `--kv-mode` são registrados nos metadados do resultado; no `llama.cpp`, esses parâmetros são fixados no startup do `llama-server` via `--override-kv`.
