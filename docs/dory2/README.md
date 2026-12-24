# Dory 2.0 — Roteiro Operacional da Lan House

Roteiro operacional para **2 pesquisadores** executarem e validarem o pipeline **NVIDIA-Nemotron-Labs-Dory2.0-4B** (`Dory2ForCausalLM`, híbrido Gated DeltaProduct + atenção, 52 camadas: 14 entrada + 24 recorrentes em `K=1..4` + 14 saída) nas três frentes: **compressão** (Fathom e pós-decode 2:1 / 2,5:1 / 4:1), **otimização** (KV e PCs de 8 GB VRAM) e **hipóteses** (fluxo linear vs lateralização/árvore).

> **Operação estritamente manual e local:** sem SSH, sem controle remoto de PCs e sem varredura de rede LAN. Cada pesquisador opera localmente no PC designado e reúne os JSONLs no controlador local (`PC-06`).

---

## 1. Inventário Real Anonimizado e Limites de Hardware

Aliases por índice (`PC-01..PC-06`) substituem nomes repetidos; nenhum hostname ou IP real entra no repositório. O CSV aceito por `dory2_fleet` está em [`lab/dory2_inventory_lan.csv`](../../lab/dory2_inventory_lan.csv).

| Alias | GPU | Compute Cap. (`--cuda-arch`) | VRAM (presumida) | RAM | Estado | Papel |
|---|---|---:|---:|---:|---|---|
| `PC-01` | RTX 5060 Ti (Blackwell) | `12.0` (`120`) | 8 GB | 24 GB | `online` | Worker ativo (inferência/eval/rollout) |
| `PC-02` | RTX 5060 Ti (Blackwell) | `12.0` (`120`) | 8 GB | 24 GB | `offline` | Indisponível / em espera (0 shards) |
| `PC-03` | RTX 4060 (Ada) | `8.9` (`89`) | 8 GB | 32 GB | `online` | Worker ativo (inferência/eval/rollout; preferido p/ offload RAM) |
| `PC-04` | RTX 4060 (Ada) | `8.9` (`89`) | 8 GB | 32 GB | `online` | Worker ativo (inferência/eval/rollout; preferido p/ offload RAM) |
| `PC-06` | Notebook GTX 1050 | `6.1` | 4 GB | 8 GB | `maintenance` | **Apenas controlador local** (CSV, planos, recolhimento JSONL, `dory2_report`, `dory2_gate`); **fora de workloads** |

- **`PC-05` fica completamente fora** do inventário operacional e de qualquer experimento.
- **VRAM de 8 GB (todos os workers):** o GGUF BF16 ocupa ~7,68 GiB; `-ngl 999` estoura 8 GB VRAM. Use `llama.cpp` CUDA com offload parcial conservador (`--gpu-layers 24`, podendo calibrar via `python -m scripts.dory2_fit`), `--context 4096`, `--max-tokens 2048` e `--kv-mode last_loop` em `K>=2`. Em `vLLM`, BF16 (~7,67 GiB só de pesos) tende a OOM em 8 GB; `NVFP4` (~3,26 GiB) via Marlin SM75+ é caminho de pesquisa a validar no Gate G0. Veja o conjunto dedicado de 8 GB: [8gb.md](8gb.md), [8gb-training.md](8gb-training.md), [budget.md](budget.md), [fit.md](fit.md) e [suffix.md](suffix.md).
- **RAM (24 GB vs 32 GB):** `PC-01` tem **24 GB RAM** (menos folga para offload em RAM); priorize `PC-03`/`PC-04` (**32 GB RAM**) para qualquer carga pesada em RAM.
- **Windows / WSL2:** no Windows, prefira **WSL2 com driver NVIDIA CUDA atualizado** (mesmo fluxo Bash/CMake dos guias) mantendo repositórios e GGUF no filesystem Linux do WSL (`/home/...`, nunca `/mnt/c/...` para evitar gargalo de I/O). Em Windows nativo, adapte apenas os caminhos de `--gguf`/`--output` e o binário `--server`.
- **Treino SFT LoRA (8 GB VRAM):** Dory 2.0 **não** usa `AutoModel` do HF nem nGPT legado, e **QLoRA 4-bit BitsAndBytes não é suportado** (`scripts.dory2_train` rejeita `--quantization 4bit`). Em 1 GPU de 8 GB (24 GB ou 32 GB RAM), o caminho P0 atual é **suffix-only LoRA** em duas fases (`python -m scripts.dory2_suffix`, [suffix.md](suffix.md)); para adaptar camadas recorrentes (`layers[14:37]`), QLoRA NF4 (P1) e offload FSDP2 em CPU (sem flag `--cpu-offload` na base `06ed6c7`) são extensões pendentes de patch — ver [8gb.md](8gb.md) e [8gb-training.md](8gb-training.md). Nunca treinar sem validar antes o pipeline de dados.

---

## 2. Roteiro do Zero para 2 Pesquisadores

### Fase 1 — Um PC primeiro (validação ponta a ponta no `PC-03`)

Antes de distribuir pela frota, valide o fluxo completo em **1 único PC** (ex.: `PC-03`, RTX 4060, 32 GB RAM):

1. **Setup manual do `llama.cpp` CUDA** ([serve.md](serve.md)):
   ```bash
   # Print-only por padrão; revise antes de executar manualmente no PC
   # RTX 4060 (PC-03/PC-04): --cuda-arch 89 | RTX 5060 Ti (PC-01): --cuda-arch 120
   python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89
   ```
2. **Checar servidor local e latência/throughput** ([client.md](client.md)):
   ```bash
   python -m scripts.dory2_client models --base-url http://127.0.0.1:8080/v1
   python -m scripts.dory2_client benchmark --base-url http://127.0.0.1:8080/v1 --model dory --concurrency 1,2 --requests 8 --max-tokens 256
   ```
3. **Preparar TACO-verified com deduplicação de holdouts** (`scripts.dory2_prepare`, rodar 1 vez no `PC-06` ou `PC-03` e copiar a pasta `data/dory2_taco` para todos os workers):
   ```bash
   python -m scripts.dory2_prepare --out-dir data/dory2_taco --limit 128 --include-lcb
   ```
4. **Rodar matriz local (1 shard) em `custom_v4` (piloto rápido, `n=18`)**:
   ```bash
   python -m scripts.dory2_matrix \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k2 k1 k2-last --benchmark custom_v4 \
     --gpu-layers 24 --context 4096 --max-tokens 2048 \
     --output results/dory2_pc03_smoke --run
   ```
5. **Conferir relatório pareado** ([report.md](report.md)):
   ```bash
   python -m scripts.dory2_report --baseline k1 --candidate k2 \
     results/dory2_pc03_smoke/k1-*.jsonl results/dory2_pc03_smoke/k2-*.jsonl
   ```

### Fase 2 — Vários PCs (divisão entre 2 pesquisadores)

Com o fluxo validado no `PC-03`, escale para os **3 workers ativos** (`PC-01`, `PC-03`, `PC-04`):

- **Pesquisador A:** opera o controlador local (`PC-06`) + `PC-01` (RTX 5060 Ti, `--cuda-arch 120`, 24 GB RAM).
- **Pesquisador B:** opera `PC-03` e `PC-04` (RTX 4060, `--cuda-arch 89`, 32 GB RAM).
- **Regra de pareamento (invariante obrigatório):** cada PC executa **todos os braços comparados no mesmo shard**. Nunca rode um braço no `PC-01` e o baseline no `PC-03`, pois mistura hardware com intervenção.

1. **Diagnóstico local (opcional em cada worker) e plano de shards no `PC-06`** ([fleet.md](fleet.md)):
   ```bash
   # Em cada worker, localmente (sem rede/SSH), para atualizar vram_free_gb real:
   python -m scripts.dory2_fleet --diagnose-local --host-alias PC-01 --diagnose-csv pc01_row.csv

   # No PC-06 (controlador local), gerar plano determinístico para os 3 workers ativos:
   python -m scripts.dory2_fleet \
     --inventory lab/dory2_inventory_lan.csv \
     --shards 3 --weight-mode auto --output lab/plan_3workers.json
   ```
   *(Se `PC-02` voltar a `online`, atualize seu status no CSV e gere novo plano com `--shards 4`.)*
2. **Execução manual em cada worker** (passando `--plan` e `--host` correspondentes):
   ```bash
   # Exemplo no PC-01 (repetir com --host PC-03 no PC-03 e --host PC-04 no PC-04)
   python -m scripts.dory2_matrix \
     --plan lab/plan_3workers.json --host PC-01 \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k2 k2-last --benchmark custom_v4_full \
     --gpu-layers 24 --context 4096 --max-tokens 2048 \
     --output results/dory2_campanha --run
   ```
3. **Recolhimento manual de JSONLs e confirmação de cobertura (no `PC-06`)**:
   - Copie os arquivos `<arm>-0000-of-0003.jsonl` .. `<arm>-0002-of-0003.jsonl` (e `run.json`) de cada worker para `results/collected/<experimento>/` no `PC-06` via pendrive ou pasta compartilhada.
   - **Checklist de cobertura antes de reportar:**
     1. Todos os `num_shards` arquivos (`0000-of-N` até `(N-1)-of-N`) presentes para **cada braço**.
     2. Número total de `task_id` únicos igual ao tamanho da suíte (`custom_v4`: 18; `custom_v4_full`: 126; `humaneval+`: 164; `mbpp+`: 378), com **0 duplicatas** e **0 lacunas**.
     3. Mesmos `seed`, `temperature` (`1.0`), `top_p` (`0.95`), `max_tokens` e `eval_protocol` entre baseline e candidato (o `dory2_report` e o `dory2_gate` rejeitam mistura de protocolos ou `max_tokens` divergentes).
     4. Conferir **custo por solução** além do `pass@1`: `total_completion_tokens / tarefas_resolvidas` e `total_elapsed_s / tarefas_resolvidas` (em modos 2-fases como `fathom_plan_k2`, incluir também `prompt_tokens` extras do re-prefill).

---

## 3. Como Escolher Entre as Frentes

### 3.1 Compressão — Fathom direto vs Fathom com plano (`dory2_fathom`, [fathom.md](fathom.md))

- **`fathom_k2` (1 fase, direto):** começa aqui. Instrui `<think>` conciso em pseudocódigo sem Think-Guard e sem custo de re-prefill.
- **`fathom_plan_k2` (2 fases, fluxo estritamente linear `plano -> código`):** testa separação entre plano (`--plan-max-tokens P`) e geração final. Adiciona re-prefill na Fase 2 (`--phase-log` registra o custo por fase).
- **Regra de contexto e orçamento (corrigida em `devin/d2-fathom` `0bcc2cf8`):** todos os 3 braços (`baseline_k2`, `fathom_k2`, `fathom_plan_k2`) usam o **mesmo `--max-tokens N`** (mantendo pareamento estrito no `dory2_report`); no `fathom_plan_k2`, o runner divide internamente `N` em `P` (plano) + `N - P` (código). Com `--ctx-size 4096` nos PCs de 8 GB, use **`N=2048` e `P=256`** (fase final `1792`, deixando margem para prompt + template + handoff; `N=4096` estouraria o contexto). Smoke: `N=256, P=96`.

### 3.2 Compressão latente offline — 2:1, 2,5:1 e 4:1 (`dory2_compress`, [compress.md](compress.md))

- **Referência histórica (auditoria Exp B v7 em Dory 1.0):** o joelho zero-train é **2:1 (50% → 90,8%)** e **2,5:1 (60% → 90,7%)**; em **4:1 (75%)** a recuperação cai para **67,3%** (penhasco entre 60% e 70%).
- **No Dory 2.0 (euclidiano com RMSNorm, sem hiperesfera nGPT):** `python -m scripts.dory2_compress --ratios 1:1,2:1,2.5:1,4:1 --summary` (aceita razões ou frações `0,0.5,0.6,0.75`) mede apenas **proxy offline em CPU** de reconstrução pós-decode e economia de KV de atenção cheia. Não economiza tokens de decode já gerados no `<think>`. Use **2:1 e 2,5:1** como faixa conservadora de referência e **4:1** como teste de estresse.

### 3.3 Otimização — Modos e quantização de KV (`scripts.dory2_matrix`)

- **`per_loop` vs `last_loop`:** `k2` (`per_loop`) é a referência padrão; `k2-last` e `k4-last` (`last_loop`) mantêm o KV de atenção no tamanho de 1 loop (recomendado em 8 GB VRAM para `K>=3` ou contextos maiores).
- **KV `f16` vs `q8_0`:** compare sempre em **pastas separadas** (`run.json` bloqueia mistura de protocolos):
  ```bash
  python -m scripts.dory2_matrix --gguf /caminho/dory2.gguf --arms k4-last --benchmark custom_v4 --output results/kv_f16 --run
  python -m scripts.dory2_matrix --gguf /caminho/dory2.gguf --arms k4-last --benchmark custom_v4 --cache-type-k q8_0 --cache-type-v q8_0 --output results/kv_q8 --run
  python -m scripts.dory2_report --baseline k4-last --candidate k4-last-kv-q8_0 results/kv_f16/k4-last-*.jsonl results/kv_q8/k4-last-kv-q8_0-*.jsonl
  ```
  *(Nota: `--cache-type-k/v q8_0` usa quantização genérica de KV do `llama-server`; inspirado por ResidualQuant, mas **não implementa ResidualQuant**.)*

### 3.4 Hipóteses — Fluxo linear vs árvore ramificada (lateralização)

- **Fluxo linear (`fathom_plan_k2`):** 1 plano → 1 solução final; menor overhead de prefill/decode, já implementado.
- **Árvore ramificada / lateralização de pensamento (`dory2_tree`, [tree.md](tree.md)):** piloto offline/servidor sem Think-Guard (`python -m scripts.dory2_tree`) comparando fluxo linear vs ramos paralelos em problemas difíceis (custo maior em tokens totais; só justifica se o custo por solução cair).

---

## 4. Proxy vs OOD, Critérios de Promoção e Quando Parar

- **O que é PROXY (não promove sozinho):**
  - `scripts.dory2_compress` (MSE/atenção cosseno determinística sobre estados sintéticos/hash).
  - NLL teacher-forced de código (como no Exp B v5–v7).
  - `custom_v4` quick (`n=18`), rodadas com `--limit`, cap abaixo do protocolo da suíte (`4096 < 81920` ou `< 16000`), e `--dry-run` / `--demo` em CPU.
  - Todo resultado proxy/piloto sai como `PILOT_ONLY` (código `3` no `dory2_gate`).
- **Critérios para PROMOÇÃO (`python -m scripts.dory2_gate`, [gate.md](gate.md)):**
  - Mesmos `(benchmark, task_id, seed)` e mesmo protocolo oficial (`custom_v4_full` `n=126` cap `81920`; `humaneval+` `n=164` e `mbpp+` `n=378` cap `16000` sob `evalplus_base_plus_v1`), com cap observado nos JSONLs brutos.
  - Qualidade: `pass@1(candidato) >= pass@1(baseline) - acc_tol` (padrão `0.0`), sem regressão significativa em McNemar (`delta < 0` e `p < 0.05`) e IC pareado dentro de `--max-ci-drop` (`0.05`).
  - Economia: redução `>= 50%` em `completion_tokens` (`--min-token-savings`, ajustável conforme a frente) **e** melhora real no custo por solução.
  - Higiene: `truncated_rate <= 0.05` (e `<= baseline + 0.02`) e `empty_rate <= 0.05`.
- **Quando PARAR (NO-GO):**
  - Queda de `pass@1` com IC pareado ou McNemar negativo significativo (ex.: compressão cruzando o piso serial, como Fathom-Code LoRA em Dory 1.0).
  - Truncamento `> 5%` ou `empty-CoT > 5%` atribuíveis ao cap/contexto de 8 GB: ajuste o cap ou pare antes de gastar GPU em suíte completa.
  - Saturação de Pareto (várias iterações sem mover a curva acerto × tokens à esquerda) ou overhead de re-prefill/latência anulando a economia de decode no custo por solução.

---

## 5. Índice de Guias e CLIs Existentes

| Categoria | Guia | CLI | Papel |
|---|---|---|---|
| Base | [serve.md](serve.md) | `python -m scripts.dory2_serve` | Pins oficiais, build CUDA (`89`/`120`) e subida `llama.cpp`/`vLLM` |
| Base | [client.md](client.md) | `python -m scripts.dory2_client` | Cliente HTTP OpenAI-compatible stdlib + benchmark p50/p95/tok/s |
| Base | [fleet.md](fleet.md) | `python -m scripts.dory2_fleet` | Inventário CSV, diagnóstico local `nvidia-smi` e plano de shards |
| Base | [eval.md](eval.md) | `python -m scripts.dory2_eval` | Avaliação sandboxed (`custom_v4`, `custom_v4_full`, `humaneval+`, `mbpp+`) |
| Base | [lcb.md](lcb.md) | `python -m scripts.dory2_lcb` | Avaliação LiveCodeBench v6 / quick |
| Base | [rollout.md](rollout.md) | `python -m scripts.dory2_rollout` | Rollouts verificados em TACO (`scripts.dory2_prepare` gera o input) |
| Base | [data.md](data.md) | `python -m scripts.dory2_data` | Filtragem, deduplicação e montagem do JSONL de treino (`<think>`) |
| Base | [train.md](train.md) | `python -m scripts.dory2_train` | SFT LoRA full-model via NeMo AutoModel (sem offload CPU nem QLoRA 4-bit na base `06ed6c7`) |
| Base | [report.md](report.md) | `python -m scripts.dory2_report` | Bootstrap pareado, McNemar e curva acerto × tokens |
| Base | [router.md](router.md) | `python -m scripts.dory2_router` | Roteamento de loops / orçamento por tarefa |
| Frente | [fathom.md](fathom.md) | `python -m scripts.dory2_fathom` | Fathom direto (`fathom_k2`) vs plano linear (`fathom_plan_k2`) |
| Frente | [compress.md](compress.md) | `python -m scripts.dory2_compress` | Proxy CPU de compressão pós-decode (`1:1`, `2:1`, `2.5:1`, `4:1`) |
| Frente | [tree.md](tree.md) | `python -m scripts.dory2_tree` | Lateralização em árvore sem Think-Guard (fluxo linear vs ramos) |
| 8 GB | [8gb.md](8gb.md) | *(pesquisa / blueprint)* | Pesquisa quantitativa 8 GB VRAM (`5060 Ti 24 GB` / `4060 32 GB`) |
| 8 GB | [8gb-training.md](8gb-training.md) | *(pesquisa treino / RL)* | Análise profunda de treino completo (`0:52`), QLoRA/FSDP2, RL desacoplado e LAN 1 Gbps |
| 8 GB | [budget.md](budget.md) | `python -m scripts.dory2_budget` | Calculadora analítica offline de VRAM/RAM (`-ngl` `0..53`, KV/GDP, LoRA) |
| 8 GB | [fit.md](fit.md) | `python -m scripts.dory2_fit` | Planejador/verificador print-only de escada `-ngl` no `llama.cpp` CUDA |
| 8 GB | [suffix.md](suffix.md) | `python -m scripts.dory2_suffix` | SFT LoRA 2-fases apenas no sufixo (`layers[38:52]`) com cache SSD v2 |
| Piloto | [guard.md](guard.md) | `python -m scripts.dory2_guard` | Think-Guard em tempo de inferência (evitar `empty-CoT`) |
| Piloto | [mix.md](mix.md) | `python -m scripts.dory2_mix` | Mistura SFT sem `nothink` prematuro |
| Piloto | [phase.md](phase.md) | `python -m scripts.dory2_phase` | Roteamento assimétrico por fase (think vs código) |
| Piloto | [grpo.md](grpo.md) | `python -m scripts.dory2_grpo` | GRPO com penalidade de comprimento |
| Piloto | [halt.md](halt.md) | `python -m scripts.dory2_halt` | Decider / parada adaptativa de loops |
| Piloto | [f3.md](f3.md) | `python -m scripts.dory2_f3` | CoT telegráfica / DSL densa |
| Piloto | [latent.md](latent.md) | `python -m scripts.dory2_latent` | Pensamento latente / compressão vetorial contínua |
| Piloto | [vocab.md](vocab.md) | `python -m scripts.dory2_vocab` | Poda/auditoria de vocabulário |
| Piloto | [gate.md](gate.md) | `python -m scripts.dory2_gate` | Gate final de promoção pareado + AutoFA |

---

## 6. Histórico Dory 1.0 e Controles Externos

Referência histórica (`VISAO_GERAL.md`, `docs/status/STATUS_2026-12-20.md`; não reutilizar pesos nGPT nem comparar números absolutos entre gerações):

- **Positivos:** `F1c + Think-Guard 16` (HE+ 91,46% a 2,46× menos tokens; MBPP+ 78,57% a 2,39×; 0% empty/trunc); `F3` prompt telegráfico zero-shot (HE+ 88,41% a 3,42×); `Move 37 Two-Phase` vLLM (HE+ 89,02% a 3,56× compute, limitado por cap 4.096 na fase 1).
- **Refutados / NO-GO (não repetir):** F1b/F1c com `nothink` no SFT (40–49% `empty-CoT`); Fathom-Code LoRA (70,73% / 56,61%, cruzou piso serial); F3-Structural-Clean LoRA (84,76% / 70,11%); F2 probe direto `lm_head(h_loop1)` (0,0% top-1); Exp B v5c gate aprendido (perdeu da uniforme em 5/5 razões); Floodgates `K=8` (0,53×); F1d Wave 7 truncado em `max_new_tokens=2048`.
- **Controles externos (registrados como desenho):**
  - **Qwen3.5-4B — adiado:** controle sem loop (4B); rodada F0 inválida e re-execução adiada por decisão do usuário; controle ativo permanece **Dory L2**.
  - **Nanbeige4.2-3B — desenho (fim do projeto):** comparação pontual apenas no final (ou citação vendor-reported se custo inviável).
  - **SciCode — desenho (alarme científico):** reservado para marcos/gate final (`scicode_gap` no `dory2_gate`, tolerância de queda máxima de **2 pp**).
