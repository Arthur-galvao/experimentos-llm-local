# LiveCodeBench v6 para Dory 2.0 (`dory2_lcb`)

Suporte aos splits `quick` e `full` do **LiveCodeBench v6** (`livecodebench/code_generation_lite`, tag `release_v6`) reutilizando `lib/evals.py` e `lib/sandbox.py`, sem alterar arquivos existentes.

## Referência oficial Dory 2.0

De acordo com o card oficial de `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (`config.json` / `README.md`, revisão `d6a003a079`):

- **Arquitetura:** `Dory2ForCausalLM` (`model_type: "dory2"`), modelo híbrido recorrente Gated DeltaProduct (GDP) + atenção (14 camadas de entrada, 24 recorrentes executadas `K=1..4` vezes, 14 de saída). Não usa `AutoModel` padrão do HF nem nGPT legado (`lib/dory.py`).
- **Servidores suportados:** vLLM (PR `vllm-project/vllm#69214`, branch `dory2-rebase-20261103`) ou llama.cpp (PR `ggml-org/llama.cpp#32766`, branch `nemotron-academia` com GGUF), ambos via API compatível com OpenAI.
- **Amostragem recomendada:** `temperature=1.0`, `top_p=0.95`, raciocínio (`<think>...</think>`) ligado por padrão.
- **Referência NVIDIA no LiveCodeBench v6:** `K=1`: 57.8 | `K=2`: 72.8 | `K=3`: 76.0 | `K=4`: 77.4.

## Splits e protocolo (`lcb_official_all_tests_v2`)

O identificador oficial precisa ser completo e canônico: `lcb_official_all_tests_v<N>` com `N` inteiro decimal sem zeros à esquerda e `N >= 2`. `v1`, `vX`, `v02`, versão ausente ou sufixos não são aceitos no fluxo oficial.

| Split | Benchmark | Seleção de tarefas | Cache local |
| :--- | :--- | :--- | :--- |
| `quick` | `lcb_v6_quick` | 200 problemas mais recentes ordenados por `(contest_date, question_id)` decrescente | `data/lcb_quick.json` (schema v2) |
| `full` | `lcb_v6_full` | Todos os problemas de `release_v6` (`test.jsonl` a `test6.jsonl`) | Cache do Hugging Face Hub |

Detalhes de correção:
- **Todos os testes:** concatena testes públicos e privados (decodificando `base64 -> zlib -> pickle -> JSON`), sem truncar o número de casos. Payload corrompido, malformado ou sem testes válidos falha fechado com `LCBIntegrityError` no pipeline oficial; não vira avaliação oficial com lista vazia nem com selo de protocolo completo. A exportação CLI exige testes por padrão (`--no-require-tests` é apenas inspeção forense) e valida todas as tarefas antes de substituir um arquivo existente.
- **Dois modos de execução:** `stdin/stdout` (`fn_name=None`) e funcional/LeetCode (`fn_name` extraído de `metadata.func_name`).
- **Pickle restrito:** a decodificação nunca resolve classes/globals de pickle; somente estruturas simples de dados são aceitas. Pickles com `GLOBAL`/`REDUCE` são rejeitados antes de executar código.
- **Sandbox isolada (`lib.sandbox.check_solution`):** timeout de `6.0 s` por teste, `RLIMIT_AS` de `4096 MB`, ambiente limpo sem variáveis de segredo e proteção anti-forja.
- **Tratamento de `<think>...</think>`:** somente o texto após o último `</think>` é avaliado; CoT truncada (com `<think>` sem `</think>`) conta como resposta vazia e falha (`EmptyCode`).
- **Correção fail-closed de predições:** `score_predictions_jsonl` exige exatamente uma predição por tarefa exportada. Predição ausente, duplicada, estranha ao conjunto de tarefas, malformada ou marcada como falha de infraestrutura aborta sem gravar resultado. `elapsed_s` precisa ser tempo de geração medido fora da sandbox; o tempo de execução dos testes é exportado separadamente como `eval_elapsed_s` e nunca é usado como substituto. Metadados de protocolo, caps (`max_tokens`/`max_new_tokens`, inclusive aninhados e sem contradições), runtime e flags `synthetic`/`pilot_only`/`dry_run`/`demo` são preservados, mas `task_id`, `benchmark`, `protocol_id` e `passed` são sempre reemitidos pela tarefa/sandbox e não podem ser sobrescritos pela predição.

## Uso no runner central (`lib.dory2_lcb`)

```python
from lib.dory2_lcb import iter_tasks, score, score_detailed

for task in iter_tasks("quick"):  # ou iter_tasks("full")
    # task contém: task_id, prompt, system_prompt, benchmark, split, fn_name, io_examples, ...
    raw_content = "<think>...</think>\n```python\nprint(int(input()) + 1)\n```"
    passed: bool = score(task, raw_content)
    details = score_detailed(task, raw_content)
```

## Uso via CLI (`python -m scripts.dory2_lcb`)

```bash
# Inspecionar protocolo e referência Dory 2.0 (offline)
python -m scripts.dory2_lcb info

# Exportar tarefas em Tasks JSONL ({task_id, prompt, ...})
python -m scripts.dory2_lcb export --split quick --out results/lcb_quick_tasks.jsonl

# Corrigir predições e gerar Result JSONL no schema comum do coordenador
python -m scripts.dory2_lcb score \
  --tasks results/lcb_quick_tasks.jsonl \
  --predictions results/lcb_preds.jsonl \
  --out results/lcb_results.jsonl \
  --arm dory2_k2_lastloop --seed 42 --loops 2 --kv-mode last_loop
```

Para testes offline sem baixar do Hugging Face Hub, passe `--source-jsonl caminho/local.jsonl` no comando `export`.

## Dicas para PCs de 32 GB RAM / 8 GB VRAM

- Cada subprocesso da sandbox limita memória a `4096 MB` (`--max-memory-mb` ajustável). Ao paralelizar correção no host de 32 GB RAM, mantenha até 4 workers simultâneos para sobrar RAM ao sistema e ao backend de inferência.
- Em GPUs de 8 GB VRAM (ex. RTX 4060 / 5060 Ti), prefira `recurrent_kv_cache_mode="last_loop"` no servidor (vLLM/llama.cpp) para manter o KV cache no tamanho de 1 loop mesmo com `K=2..4`.

## Limitações

- O download inicial de `release_v6` requer `huggingface_hub` instalado e acesso ao dataset `livecodebench/code_generation_lite` (ou um arquivo local via `--source-jsonl`).
- Este módulo realiza apenas seleção de tarefas e avaliação em CPU na sandbox; inferência e provisão de GPU ficam a cargo do runner central e do servidor vLLM/llama.cpp.
- O cache quick é revalidado por schema, quantidade canônica e presença de testes decodificáveis; cache inválido/incompleto é descartado e recriado a partir da fonte restrita.
- `RLIMIT_AS` atua apenas em sistemas POSIX (Linux); em Windows vale o timeout de processo.
