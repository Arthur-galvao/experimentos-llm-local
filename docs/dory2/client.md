# Cliente HTTP Dory2.0 (`dory2_client`)

Cliente OpenAI-compatible implementado apenas com biblioteca padrão Python (`urllib.request`, `concurrent.futures`, `json`) para servidores locais **llama.cpp** e **vLLM** servindo `NVIDIA-Nemotron-Labs-Dory2.0-4B` (arquitetura `Dory2ForCausalLM`, híbrida Gated DeltaProduct + atenção com 14 camadas de entrada, 24 recorrentes em 1..4 loops e 14 de saída).

## Endpoints esperados

- **llama.cpp** (`llama-server --alias dory --jinja --reasoning on`): `http://127.0.0.1:8080/v1`, `model="dory"`.
- **vLLM** (`vllm serve ... --reasoning-parser nemotron_v3`): `http://127.0.0.1:8000/v1`, `model="dory"` (com `--served-model-name dory`) ou o identificador listado em `GET /v1/models`.

Os parâmetros de amostragem padrão seguem o guia oficial do Dory2.0: `temperature=1.0`, `top_p=0.95`. O raciocínio fica ativo por padrão (`thinking=True`) e é controlado por `chat_template_kwargs: {"enable_thinking": bool}`.

## API Python (`lib.dory2_client`)

```python
from lib.dory2_client import generate

res = generate(
    "What is 17 * 23?",
    base_url="http://127.0.0.1:8080/v1",
    model="dory",
    max_tokens=512,
    seed=42,
    thinking=True,
    temperature=1.0,
    top_p=0.95,
)
```

Retorno (`dict`):

| Campo | Tipo | Descrição |
|---|---|---|
| `content` | `str` | Resposta final do assistente (sem `<think>...</think>`) |
| `reasoning` | `str` | Trecho de raciocínio separado (`reasoning_content`/`reasoning` ou `<think>...</think>`) |
| `prompt_tokens` | `int` | Tokens de entrada reportados pelo servidor |
| `completion_tokens` | `int` | Tokens gerados reportados pelo servidor |
| `reasoning_tokens` | `int \| None` | Tokens de raciocínio se informados em `usage`; `None` se desconhecido |
| `elapsed_s` | `float` | Latência wall-clock da requisição em segundos |
| `truncated` | `bool` | `True` quando `finish_reason == "length"` |
| `empty` | `bool` | `True` quando `content.strip() == ""` |

Parâmetros opcionais úteis: `num_loops` (1..4, envia `vllm_xargs.num_loops`, apenas vLLM), `system_prompt`, `timeout`, `api_key`, `retries`.

## CLI (`python -m scripts.dory2_client`)

Listar modelos disponíveis:

```bash
python -m scripts.dory2_client models --base-url http://127.0.0.1:8080/v1
```

Gerar uma resposta única:

```bash
python -m scripts.dory2_client generate \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --prompt "Compute 17 * 23." \
  --max-tokens 512
```

Benchmark de throughput e latência com varredura de concorrência (útil para calibrar GPUs de 8 GB VRAM como RTX 4060 / 5060 Ti):

```bash
python -m scripts.dory2_client benchmark \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --concurrency 1,2,4 \
  --requests 8 \
  --warmup 1 \
  --max-tokens 256 \
  --json-out bench_dory2.json
```

Também aceita `--prompts-jsonl tarefas.jsonl` no formato compartilhado `{task_id, prompt, ...}` e `--no-thinking` para desativar o bloco de raciocínio.

## Testes (CPU, sem pesos/GPU)

```bash
python3 -m pytest tests/test_dory2_client.py -v
```

## Limitações

- Apenas requisições não-streaming (`POST /v1/chat/completions`); sem SSE/TTFT.
- `num_loops` por requisição (`vllm_xargs`) é suportado somente em vLLM; no llama.cpp os loops são fixados na subida do servidor (`--override-kv "dory2.num_loops=int:2,..."`).
- `reasoning_tokens` retorna `None` quando o backend não envia `usage.completion_tokens_details.reasoning_tokens` (caso comum em builds do llama.cpp).
- Não executa avaliação de benchmarks/tarefas (escopo separado).
