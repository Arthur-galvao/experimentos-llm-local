# Dory2.0-4B — Piloto Think-Guard 16 e Prompt F3 Telegráfico (`dory2_guard`)

Implementa o piloto de **Think-Guard 16** (bloqueio de `</think>` nos primeiros `N` tokens) e **prompt de sistema F3 telegráfico** (`SPEC:/INV:/ALGO:/EDGE:`) diretamente sobre os endpoints nativos do `llama-server` (`llama.cpp`), integrado a `lib.dory2_eval.run_eval` via `generate_fn` e com saída JSONL compatível com `lib.dory2_report`.

## Protocolo nativo `llama.cpp` e controle K=2 justo

Todos os braços usam o **mesmo pipeline** (`/apply-template` → `/tokenize` → `/completion` com `return_tokens: true`, mesmos parâmetros de amostragem, `seed`, `max_tokens` e servidor fixado em `K=2`), evitando viés de endpoint entre controle e intervenção:

| Braço (`--arm`) | `min_think_tokens` | `system_prompt_mode` | Fases `/completion` |
|---|---|---|---|
| `control_k2` | `0` | `none` | 1 fase (sem `logit_bias`) |
| `guard16_k2` | `16` | `none` | Fase 1 (`logit_bias: [[close_id, false]]`) + Fase 2 (IDs brutos) |
| `f3_k2` | `0` | `f3_telegraphic` | 1 fase (prompt F3) |
| `guard16_f3_k2` | `16` | `f3_telegraphic` | Fase 1 + Fase 2 + prompt F3 |

### Como funcionam as 2 fases

1. `/apply-template` aplica o chat template oficial (com prompt F3 apenas quando `system_prompt_mode=f3_telegraphic`).
2. `/tokenize` converte o prompt renderizado em IDs brutos (`prefix_ids`) com `parse_special: true` explícito, para que `<|im_start|>`, `<|im_end|>`, `<think>` e `</think>` virem seus IDs especiais em vez de texto literal; também resolve o ID único de `</think>` (`close_id`, em cache por servidor).
3. **Fase 1**: `/completion` recebe `prompt=prefix_ids`, `n_predict=min(min_think_tokens, max_tokens)`, `logit_bias=[[close_id, false]]` e `return_tokens=true`.
4. Se a Fase 1 encerrar por EOS (`stopped_eos`) ou esgotar `max_tokens`, a Fase 2 é pulada (registrando `eos_in_phase1` ou `truncated=true`).
5. **Fase 2**: `/completion` continua exatamente de `prefix_ids + phase1_tokens` (IDs brutos, sem re-tokenizar texto), sem `logit_bias` e com `n_predict = max_tokens - len(phase1_tokens)`.
6. Custos por fase (`phase1_tokens`, `phase1_elapsed_s`, `phase2_tokens`, `phase2_elapsed_s`, `eos_in_phase1`) são gravados no sidecar opcional `--phase-log`.

## Uso da CLI

```bash
# Controle justo K=2 (mesmo caminho nativo, sem guard e sem F3)
python -m scripts.dory2_guard \
  --benchmark custom_v4 --arm control_k2 --loops 2 \
  --base-url http://127.0.0.1:8080 --max-tokens 4096 \
  --output results/guard_control_k2.jsonl

# Intervenção Think-Guard 16 + prompt F3 telegráfico com log de fases
python -m scripts.dory2_guard \
  --benchmark custom_v4 --arm guard16_f3_k2 --loops 2 \
  --base-url http://127.0.0.1:8080 --max-tokens 4096 \
  --output results/guard16_f3_k2.jsonl \
  --phase-log results/guard16_f3_k2_phases.jsonl

# Relatório pareado usando o mesmo módulo de report da matriz
python -m scripts.dory2_report \
  --inputs results/guard_control_k2.jsonl results/guard16_f3_k2.jsonl \
  --baseline control_k2 --candidate guard16_f3_k2
```

### BOS e template no fork pinado

No fork `llama.cpp` pinado em `lib/dory2_serve.py` (`shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521`), `/completion` não insere BOS quando `prompt` já é uma lista de IDs; por isso a tokenização explícita do prefixo usa `add_special: true`, reproduzindo o caminho nativo de chat. Esse parâmetro só adiciona BOS se a metadata GGUF `tokenizer.ggml.add_bos_token` for verdadeira. No GGUF oficial pinado do Dory2.0 ela é `false`, o BOS é `<s>` (ID 1; não `<|begin_of_text|>`) e o chat template não emite `bos_token`; portanto o prefixo não recebe BOS duplicado. Se um template renderizar BOS explicitamente, `parse_special: true` o preserva como token especial e `add_special` continua subordinado à metadata do modelo.

## Limites e premissas

- **Validação atual apenas em CPU com doubles**: não foram baixados pesos nem executado contra um `llama-server` real em GPU nesta VM.
- **`</think>` deve mapear para 1 token**: se `/tokenize` retornar != 1 token para `</think>`, o código falha com `GuardError` (pode ser sobrescrito com `--think-close-id`).
- **Compatibilidade com `llama-server`**: requer servidor `llama.cpp` com `/apply-template`, `/tokenize` e `/completion` suportando `prompt` como `list[int]`, `return_tokens: true` e `logit_bias: [[id, false]]`.
- **Loops fixos no servidor**: no `llama.cpp`, `K=2` é fixado na subida do servidor (`--override-kv "dory2.num_loops=int:2,..."`); `--loops` registra o valor para integridade de retomada e relatório.
