# Move 37 Dory 2.0 — Roteamento em Duas Fases (`L1 think -> L2 código`)

Desenho e implementação básica do experimento **Move 37** adaptado ao **NVIDIA Nemotron-Labs Dory 2.0 4B** (`Dory2ForCausalLM`, híbrido GDP + atenção; sem nGPT legado), operando sobre **dois endpoints `llama.cpp` separados** sem reutilização de KV cache entre loops.

## Hipótese

No Dory 2.0 (`14` camadas de entrada + `24*K` recorrentes + `14` de saída; `K=1` = `52` camadas/token, `K=2` = `76` camadas/token, razão `1.462x`):
- Decodificar o raciocínio (`<think>...</think>`) em `K=1` reduz o custo memory-bound por token de CoT em `31.6%` frente a `K=2`.
- Re-prefillar `prompt + <think>CoT</think>` em `K=2` (compute-bound, sem reuso de KV) e gerar apenas o código final em `K=2` deve preservar `pass@1` próximo ao controle `L2` enquanto melhora latência de parede quando `T_think >> T_code` e o prefill em `K=2` é suficientemente rápido.

## Controle e identificação de braços

Para comparação pareada íntegra no mesmo `(benchmark, task_id, seed)` (compatível com `lib.dory2_eval` e `lib.dory2_report`), os braços recebem nomes canônicos distintos automaticamente quando `arm="default"`:
- **Tratamento (Move 37):** `move37_l{think_loops}_to_l{code_loops}_{kv_mode}` (padrão `move37_l1_to_l2_per_loop`).
- **Controle (fase única):** `control_l{loops}_{kv_mode}` (padrão `control_l2_per_loop` e opcionalmente `control_l1_per_loop`).

## Arquitetura de execução e orçamento

1. **Fase 1 (`think_base_url`, `dory2.num_loops=int:1`):** gera CoT com `thinking=True`, `stop=["</think>"]` e teto `p1_budget = min(max_tokens, think_max_tokens ou max_tokens - min_code_tokens)`.
2. **Guarda de truncamento:** se a Fase 1 truncar (`finish_reason == "length"`) sem fechar `</think>` ou esgotar `max_tokens`, a Fase 2 é **pulada** (`p2_skipped=True`, `truncated=True`, `empty=True`) para não gastar prefill em vão.
3. **Fase 2 (`code_base_url`, `dory2.num_loops=int:2`):** envia `messages` com o prefixo `assistant: "<think>\n{reasoning}\n</think>\n"`, `enable_thinking=False`, `continue_final_message=True`, orçamento restante `max_tokens - p1_completion_tokens`, sem compartilhar KV cache com a Fase 1.

## Métricas registradas

- **Result JSONL (`--out`, via `lib.dory2_eval.run_eval`):** `passed`, `prompt_tokens` (`p1 + p2`, inclui re-prefill), `completion_tokens` (`p1 + p2 <= max_tokens`), `reasoning_tokens` (`p1`), `elapsed_s`, `truncated`, `empty`, `arm`, `loops`, `kv_mode`.
- **Phase Trace JSONL (`--phase-log`):** `p1_prompt_tokens`, `p1_completion_tokens`, `p1_elapsed_s`, `p2_skipped`, `p2_prompt_tokens` (`extra_prefill_tokens`), `p2_completion_tokens`, `p2_elapsed_s`, `phase1_l1_eq`, `phase2_prefill_l1_eq`, `phase2_decode_l1_eq`, `total_l1_eq` e `prefill_share`.
- **Comparação pareada (`compare`):** `pass_rate_delta`, `speedup_wall`, `extra_prefill_tokens`, `l1_eq_ratio_vs_control` e `phase2_skipped_count`.

## CLI (`python -m scripts.dory2_phase`)

```bash
# 1) Subir dois llama-server (ex.: dois PCs da lan house ou portas 8081/8082)
#    8081: --override-kv "dory2.num_loops=int:1,dory2.recurrent_kv_cache_mode=str:last_loop"
#    8082: --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop"

# 2) Rodar Move 37 (L1 think -> L2 código)
python -m scripts.dory2_phase run \
  --benchmark humaneval+ --kv-mode last_loop --max-tokens 4096 --seed 42 \
  --think-url http://127.0.0.1:8081/v1 --code-url http://127.0.0.1:8082/v1 \
  --out results/move37_l1_l2.jsonl --phase-log results/move37_l1_l2_trace.jsonl

# 3) Rodar controle L2 pareado
python -m scripts.dory2_phase control \
  --benchmark humaneval+ --kv-mode last_loop --loops 2 --max-tokens 4096 --seed 42 \
  --base-url http://127.0.0.1:8082/v1 --out results/control_l2.jsonl

# 4) Comparar pareado
python -m scripts.dory2_phase compare \
  --phase results/move37_l1_l2.jsonl \
  --control results/control_l2.jsonl \
  --phase-log results/move37_l1_l2_trace.jsonl
```

## Limites conhecidos

- **Sem reuso de KV entre loops:** a Fase 2 re-prefilla `prompt + CoT` do zero no endpoint `L=2`; para CoTs muito longas, o custo de prefill (`76/52 = 1.462x` por token) pode superar a economia do decode em `L=1`.
- **Dois servidores simultâneos:** em GPUs de 8 GB VRAM (RTX 4060 / 5060 Ti), não tente rodar `8081` e `8082` na mesma GPU; distribua os endpoints em dois PCs da lan house ou rode os shards sequencialmente trocando o servidor.
- **Template de continuação de assistente:** requer `llama-server` com `--jinja --reasoning on` suportando continuação da última mensagem de `assistant` (`continue_final_message`).
- **Equivalência aproximada:** como o re-prefill recalcula KV da CoT em `K=2`, a distribuição pós-`</think>` difere levemente de um Move 37 por token com KV compartilhado.
