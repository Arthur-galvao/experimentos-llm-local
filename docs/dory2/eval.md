# Guia de Avaliação — Dory2.0 (`dory2_eval`)

Runner CLI (`python -m scripts.dory2_eval`) e biblioteca (`lib/dory2_eval.py`) para avaliar o **NVIDIA-Nemotron-Labs-Dory2.0-4B** (arquitetura `Dory2ForCausalLM`, híbrida GDP + atenção com 1–4 loops recorrentes) em **HumanEval+**, **MBPP+** e **custom_v4** do repositório.

## Requisitos

- Python >= 3.10.
- Servidor OpenAI-compatível do Dory2.0 ativo (ex.: `llama-server` da branch Dory2.0 com `--alias dory` em `http://127.0.0.1:8080/v1`, ou `vllm serve` da branch Dory2.0 em `http://127.0.0.1:8000/v1`).
- Módulo cliente `lib/dory2_client.py` (fornecendo `generate(...)`) para execução via CLI; em testes Python pode-se injetar `generate_fn`.
- Para `humaneval+` e `mbpp+`: recomenda-se `pip install evalplus` (usa o protocolo diferencial oficial `base_input` + `plus_input` em `lib/sandbox.py`). O benchmark `custom_v4` não exige dependências externas.

## Uso Básico

```bash
python -m scripts.dory2_eval \
  --benchmark custom_v4 \
  --arm k2_last_loop \
  --seed 42 \
  --loops 2 \
  --kv-mode last_loop \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --max-tokens 4096 \
  --output results/dory2_custom_v4_k2.jsonl
```

Para desativar o modo de raciocínio (`<think>`), adicione `--no-thinking`. Os padrões oficiais de amostragem do Dory2.0 (`--temperature 1.0 --top-p 0.95`) já vêm configurados. Em GPUs de 8 GB VRAM (ex.: RTX 4060 / 5060 Ti), prefira `--kv-mode last_loop` no servidor e no registro do experimento para manter o KV cache recorrente no custo de 1 loop.

## Sharding Determinístico (LAN House / Múltiplos PCs)

Divida um benchmark entre N máquinas usando `--num-shards N` e `--shard-index 0..N-1` (seleção determinística por `idx % num_shards == shard_index`, balanceando famílias e níveis no `custom_v4`):

```bash
# PC 0 de 4
python -m scripts.dory2_eval --benchmark humaneval+ --arm k2 --loops 2 --kv-mode last_loop \
  --shard-index 0 --num-shards 4 --output results/he_shard0.jsonl

# PC 1 de 4
python -m scripts.dory2_eval --benchmark humaneval+ --arm k2 --loops 2 --kv-mode last_loop \
  --shard-index 1 --num-shards 4 --output results/he_shard1.jsonl
```

Para testes rápidos (smoke), combine com `--limit K` (aplicado após o sharding).

## Retomada Íntegra e Isolamento de Falhas de Infraestrutura

- **Retomada automática:** reexecutar o mesmo comando com o mesmo `--output` pula `task_id`s já concluídos.
- **Proteção contra queda de energia:** cada linha é gravada com `flush + fsync`. Se apenas a última linha ficar truncada, ela é descartada e a tarefa interrompida é refeita.
- **Proteção contra mistura de experimentos:** se o JSONL existente tiver `benchmark`, `arm`, `seed`, `model`, `loops`, `kv_mode`, `thinking` ou `max_tokens` diferentes, o runner aborta com erro de integridade.
- **Falhas de infra não viram erro do modelo:** erros de rede/servidor (após `--max-retries`), resposta malformada do cliente ou erro de processo no sandbox abortam com código de saída `2` **sem gravar** `passed=false`. Corrija o servidor e rode o mesmo comando para retomar.

## Contrato de Saída (JSONL)

Cada linha representa uma tarefa concluída:

```json
{
  "task_id": "easy/digit_sum/0",
  "benchmark": "custom_v4",
  "arm": "k2_last_loop",
  "seed": 42,
  "passed": true,
  "prompt_tokens": 180,
  "completion_tokens": 320,
  "reasoning_tokens": 210,
  "elapsed_s": 4.12,
  "truncated": false,
  "empty": false,
  "model": "dory",
  "loops": 2,
  "kv_mode": "last_loop"
}
```
