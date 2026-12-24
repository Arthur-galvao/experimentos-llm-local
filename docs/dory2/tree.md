# Dory 2.0-4B — Piloto de Lateralização em Árvore sem Think-Guard (`dory2_tree`)

Piloto enxuto de **lateralização textual simulando pensamento arbóreo** sem Think-Guard (`logit_bias` / bloqueio de `</think>`), integrado a `lib.dory2_eval.run_eval` e compatível com os relatórios pareados de `lib.dory2_report`.

## 1. Motivação e referências

- **Tree of Thoughts** (Yao et al., 2023, `arXiv:2305.10601`, catalogado no Community Memo): decisões esquerda-para-direita em uma única trajetória linear dificultam explorar alternativas iniciais; decompor em hipóteses + autoavaliação permite olhar adiante, mas aumenta custo total de inferência se não houver orçamento rígido.
- **Thought-Level Beam Search / Gambit** (Yang et al., 2026, `arXiv:2608.08020`, Community Memo): formaliza inferência como alocação de compute sob restrição de orçamento, podando ramos fracos cedo em vez de expandir todas as trajetórias em paralelo.
- **Chain of Draft** (`arXiv:2502.18600`) e **When More Is Less** (`arXiv:2502.07266`, `docs/status/achados.md`): cadeias longas demais degradam acurácia em U invertido; rascunhos curtos evitam gasto excessivo de decode.

## 2. Arquitetura textual (implementada)

O piloto usa apenas o endpoint padrão OpenAI-compatible (`lib.dory2_client.generate`), **sem Think-Guard**, em 4 chamadas sequenciais sob um **orçamento total compartilhado** (`max_tokens` idêntico ao controle linear):

1. **Ramo A (`seed + 101`, cap `hyp_budget`)**: propõe hipótese algorítmica curta (estratégia direta/estrutura padrão, complexidade e caso de borda, sem código).
2. **Ramo B (`seed + 202`, cap `min(hyp_budget, saldo)`)**: recebe o resumo curto de A e propõe uma estratégia **explicitamente diversa** (outro paradigma ou estrutura de dados, sem código).
3. **Seleção / poda observável (`seed + 303`, cap `min(select_budget, saldo)`)**: recebe **apenas** o enunciado original + Hipótese A + Hipótese B e devolve `CHOICE: A` ou `CHOICE: B` com justificativa de 1 linha (`parse_selection` registra `selection_fallback` quando cai no padrão `A`).
4. **Solução final (`seed`, cap `saldo restante`)**: recebe **apenas** o enunciado original + a hipótese vencedora. Se o saldo zerar antes da etapa 4, a solução é pulada (`solve_skipped=true`, `truncated=true`, `empty=true`).

### Garantia anti-vazamento
`make_tree_generate_fn` segue exatamente o contrato `lib.dory2_eval.GenerateFn` e recebe apenas `(prompt, system_prompt)`. **Nenhum** teste privado (`test_code`, `io_examples`), `canonical_solution`, `grader` ou resultado de sandbox entra nas etapas de ramificação ou seleção; o sandbox só executa após a resposta final ser retornada ao `run_eval`.

## 3. Distinção obrigatória: contexto vs decode vs prefill/custo total vs qualidade

| Dimensão | O que muda na árvore (`dory2_tree`) | Como é medido |
|---|---|---|
| **Compressão de contexto** | O ramo descartado não entra na etapa 4 de código; o estágio de solução vê apenas o plano vencedor curto. | `discarded_completion_tokens` e comprimento do plano passado ao estágio 4 (`--tree-log`). |
| **Custo de decode** | Soma real de tokens gerados nas 4 chamadas (`A + B + seleção + solução`), incluindo o ramo descartado, sob o mesmo `max_tokens` do controle linear. | `completion_tokens` no JSONL padrão + breakdown por estágio no `--tree-log`. |
| **Custo de prefill e compute total** | As 4 chamadas re-enviam o enunciado (overhead real de prefill quando não há prefix-cache); `l1_eq_tokens` pondera `(prompt + completion) * layer_multiplier(K)`. | `prompt_tokens`, `extra_prefill_tokens` e `l1_eq_tokens` em `compare_tree_vs_linear`. |
| **Qualidade** | `pass@1` real no sandbox isolado (`lib.sandbox`), comparado de forma pareada em `(benchmark, task_id, seed)`. | `pass_rate_delta` (`compare`) e McNemar/bootstrap (`scripts.dory2_report`). |

## 4. Hipótese / desenho futuro: lateralização latente com estados GDP (não suportado ainda)

No Dory 2.0 (`Dory2ForCausalLM`, híbrido Gated DeltaProduct + atenção), uma alternativa futura à lateralização textual seria ramificar **estados recorrentes GDP + KV** em memória após o prefill único do enunciado, evoluir 2 ramos latentes curtos com custo de prefill amortizado e descartar o estado recorrente rejeitado antes da decodificação do código.

**Aviso explícito:** isto é **apenas hipótese e desenho arquitetural**. O runtime atual (`llama.cpp` fork `shan18/llama.cpp` e API OpenAI `/v1/chat/completions`) **não expõe** snapshot/fork/merge de estado recorrente GDP por requisição; nenhuma funcionalidade de ramo latente GDP está implementada ou suportada neste módulo.

## 5. Protocolo de execução na LAN (8 GB VRAM por nó)

### Perfis de hardware alvo

| Nó | GPU | VRAM útil | RAM | Offload sugerido (`llama.cpp` BF16 GGUF) | Contexto / KV |
|---|---|---|---|---|---|
| **PC01** | RTX 5060 Ti | 8 GB | 24 GB | `--ngl 24..28` (`--cuda-arch 120`, ou testar `NVFP4` no vLLM) | `--ctx-size 4096`, `K=2`, `per_loop` (`last_loop` se `K>=3`) |
| **PC03 / PC04** | RTX 4060 | 8 GB | 32 GB | `--ngl 24..28` (`--cuda-arch 89`) | `--ctx-size 4096`, `K=2`, `per_loop` (`last_loop` se `K>=3`) |

> Em todos os nós (8 GB VRAM), nunca usar `-ngl 999` com o GGUF BF16 (~8 GB). Na RTX 5060 Ti com 24 GB RAM, evitar rodar processos pesados em paralelo para preservar folga de RAM do sistema durante o offload parcial em CPU.

### Passos e CLI exata (controle linear vs árvore sob orçamento compartilhado)

1. **Subir servidor local** (mesmo servidor, `K=2`, `kv_mode=per_loop`, `temperature=1.0`, `top_p=0.95`, `seed=42` para ambos os braços):
   ```bash
   python -m scripts.dory2_serve --action serve --backend llama \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --loops 2 --kv-mode per_loop --gpu-layers 24 --ctx-size 4096 --port 8080
   ```
2. **Braço controle linear** (mesmo `--max-tokens`, mesma `seed`, mesmo shard):
   ```bash
   python -m scripts.dory2_tree linear \
     --benchmark custom_v4 --base-url http://127.0.0.1:8080/v1 --model dory \
     --loops 2 --kv-mode per_loop --seed 42 --max-tokens 1024 \
     --temperature 1.0 --top-p 0.95 \
     --shard-index 0 --num-shards 3 \
     --out results/tree_lan/linear_k2_s0.jsonl
   ```
3. **Braço árvore sem Think-Guard** (mesmo `--max-tokens 1024`, `--hyp-budget 96`, `--select-budget 64`, `--min-solve-budget 128`, gravando `--tree-log`):
   ```bash
   python -m scripts.dory2_tree run \
     --benchmark custom_v4 --base-url http://127.0.0.1:8080/v1 --model dory \
     --loops 2 --kv-mode per_loop --seed 42 --max-tokens 1024 \
     --temperature 1.0 --top-p 0.95 \
     --hyp-budget 96 --select-budget 64 --min-solve-budget 128 \
     --shard-index 0 --num-shards 3 \
     --tree-log results/tree_lan/tree_k2_s0_log.jsonl \
     --out results/tree_lan/tree_k2_s0.jsonl
   ```
   *(Nos demais PCs da LAN — PC01, PC03, PC04 — variar apenas `--shard-index 0|1|2` mantendo `--num-shards 3` e consolidar os JSONLs por braço antes da comparação.)*
4. **Comparação pareada e relatório estatístico**:
   ```bash
   python -m scripts.dory2_tree compare \
     --tree results/tree_lan/tree_k2.jsonl \
     --linear results/tree_lan/linear_k2.jsonl \
     --tree-log results/tree_lan/tree_k2_log.jsonl

   python -m scripts.dory2_report \
     --baseline linear_k2_per_loop --candidate tree_2x1_k2_per_loop \
     results/tree_lan/linear_k2.jsonl results/tree_lan/tree_k2.jsonl
   ```

## 6. Limites atuais

- **Revisão estática apenas (sem execução)**: nesta entrega não foram executados `pytest`, demos, builds de servidor, downloads de pesos ou rodadas em GPU/LAN.
- **Nenhuma conclusão de ganho**: qualquer afirmação de ganho em `pass@1`, latência ou Pareto depende da coleta pareada real na LAN.
- **Overhead de prefill**: sem prefix-cache efetivo no servidor, 4 chamadas aumentam `prompt_tokens` e `l1_eq_tokens` mesmo quando `completion_tokens` permanece sob o mesmo teto `max_tokens`.
- **Gargalo da seleção cega**: sem testes privados na decisão, a etapa de seleção depende exclusivamente da capacidade do modelo de julgar a qualidade das duas hipóteses pelo enunciado.
