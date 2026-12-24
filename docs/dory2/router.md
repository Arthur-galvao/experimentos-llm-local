# Dory2.0 — Roteador Offline em Cascata de Profundidade (F2)

Módulo de simulação offline de cascata de profundidade por tarefa (`K1 -> K2`, `K1 -> K4` ou `K1 -> K2 -> K4`) para o **NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16** (`config.json` SHA `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`).

## Base arquitetural (Dory2.0)

Conforme o `config.json` oficial (`Dory2ForCausalLM`, híbrido Gated DeltaProduct + atenção, sem nGPT legado e sem assumir `AutoModel` genérico):

- `n_input_layers = 14`, `n_recurrent_layers = 24`, `n_output_layers = 14`, `K ∈ {1, 2, 3, 4}`.
- Camadas efetivas por token: `28 + 24 * K` (`K1 = 52`, `K2 = 76`, `K3 = 100`, `K4 = 124`).
- Modos de KV suportados: `per_loop` e `last_loop` (este mantém a pegada de KV de atenção equivalente a `K=1`, útil em GPUs de 8 GB VRAM como RTX 4060 / 5060 Ti).

## Contrato de entrada (JSONL)

Cada linha deve seguir o contrato padrão de resultados mais o texto bruto `content: str` (incluindo `<think>...</think>` quando presente):

```json
{
  "task_id": "HumanEval/0",
  "benchmark": "humaneval_plus",
  "arm": "dory2_k1_last_loop",
  "seed": 0,
  "passed": true,
  "prompt_tokens": 120,
  "completion_tokens": 85,
  "reasoning_tokens": 40,
  "elapsed_s": 1.12,
  "truncated": false,
  "empty": false,
  "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
  "loops": 1,
  "kv_mode": "last_loop",
  "content": "<think>...</think>\n```python\ndef has_close_elements(...):\n    ...\n```"
}
```

Os registros são pareados por `(benchmark, seed, task_id)` entre todos os estágios da cascata.

## Sinais observáveis e garantia contra vazamento

Antes de qualquer decisão, `to_observable()` projeta cada registro em `ObservableResponse`, descartando estruturalmente `passed`, `arm`, `seed` e quaisquer campos extras/ocultos. A decisão (`should_escalate`) usa apenas sinais observáveis no momento da inferência:

- Resposta vazia (`empty` ou texto útil vazio após remover `<think>...</think>`).
- Truncamento (`truncated=True`, `<think>` sem fechamento `</think>` ou cerca ```` ``` ```` não fechada).
- Presença de bloco de código cercado (`require_code_block`).
- Validade sintática Python via `ast.parse` sem executar código (`require_valid_python`, ignorando rascunhos dentro de `<think>...</think>`).
- Presença de `def`/`class` na AST (`require_python_def`).
- Limiares opcionais de custo/tamanho/latência (`max_completion_tokens`, `max_reasoning_ratio`, `max_elapsed_s`).

Presets disponíveis: `syntax_guard` (padrão), `strict_code`, `format_only`, `always_accept`, `always_escalate`.

## Contabilização de custo

Para cada `(benchmark, seed, task_id)` escalado, o relatório soma:

- Todas as chamadas executadas, **incluindo chamadas descartadas** de estágios anteriores (`total_calls`, `total_discarded_calls`, `mean_discarded_completion_tokens`, `discarded_completion_token_share`).
- Tokens ponderados por camadas efetivas (`layer_weighted_completion_tokens`, em tokens equivalentes a `K=1`).
- Tempo total (`mean_elapsed_s` = tempo de modelo acumulado + `mean_routing_elapsed_s` do roteador).
- `pass@1` agregado e por `seed`, `cost_per_solved_task_s`, `cost_per_solved_task_lw_tokens` e economia relativa frente ao estágio mais profundo.

## Uso via CLI

Com arquivos separados por estágio:

```bash
python -m scripts.dory2_router \
  --stage results/dory2_k1.jsonl \
  --stage results/dory2_k2.jsonl \
  --policy syntax_guard \
  --strict-pairing \
  --audit-leakage \
  --output-json results/cascade_k1_k2_report.json \
  --output-decisions results/cascade_k1_k2_decisions.jsonl
```

Com um único JSONL combinado (ex. cascata em 3 estágios `K1 -> K2 -> K4`):

```bash
python -m scripts.dory2_router \
  --input results/dory2_all_loops.jsonl \
  --stages 1,2,4 \
  --policy strict_code \
  --audit-leakage
```

## Testes (CPU)

```bash
pytest tests/test_dory2_router.py
```

Inclui testes unitários, contabilidade exata de chamadas descartadas e roteamento, CLI ponta a ponta e auditoria de vazamento (invariância sob inversão de `passed`, remoção de campos ocultos, independência de ordem/lote e checagem estática da AST).

## Limitações

- Simulação **offline**: exige resultados pareados já coletados por `seed` e `task_id` (em vLLM ou `llama.cpp` com suporte a Dory2.0).
- A validação sintática via `ast.parse` não executa testes nem detecta erros semânticos em código sintaticamente válido.
- `layer_weighted_completion_tokens` é uma aproximação linear de custo por camada efetiva; use `mean_elapsed_s` medido no hardware alvo (RTX 4060 / 5060 Ti) para decisão final de latência.
