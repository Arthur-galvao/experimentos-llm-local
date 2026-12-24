# Dory 2.0 — Índice Operacional (Lan House)

Índice operacional do pipeline **NVIDIA-Nemotron-Labs-Dory2.0-4B** (`Dory2ForCausalLM`, híbrido Gated DeltaProduct + atenção, 52 camadas: 14 entrada + 24 recorrentes em `K=1..4` + 14 saída) para execução local em PCs de lan house (**32 GB RAM + 8 GB VRAM**, RTX 4060 / 5060 Ti).

---

## 1. Limites de hardware (8 GB VRAM + 32 GB RAM)

- **Inferência (`llama.cpp` CUDA, padrão em 8 GB VRAM):** o GGUF BF16 ocupa ~8 GB; `-ngl 999` estoura 8 GB VRAM. Usar offload parcial (`--ngl 24..28`), contexto moderado (`--ctx-size 4096`) e `--kv-mode last_loop` em `K>=3` para manter o KV cache no tamanho de 1 loop.
- **Inferência (`vLLM` Dory2):** pesos BF16 (~7,67 GiB) tendem a OOM em 8 GB VRAM; em Blackwell (RTX 5060 Ti) testar variante `NVFP4` (~3,5 GB). `num_loops` por requisição (`vllm_xargs`) é exclusivo do vLLM.
- **Treino SFT LoRA (NeMo AutoModel):** Dory 2.0 não usa `AutoModel` do HF nem nGPT legado. **QLoRA 4-bit BitsAndBytes não é suportado** (desativa o loader customizado do Dory2 e falha). Em 8 GB VRAM + 32 GB RAM, usar `--cpu-offload` (FSDP2 `CPUOffloadPolicy`) ou multi-GPU FSDP2; em GPU de 16 GB VRAM (ex.: 5060 Ti 16 GB), roda direto em 1 GPU.
- **Protocolo:** nunca misturar gates dev censurados (cap baixo) com gates OOD oficiais, nem comparar execuções com `temperature`/`top_p`/`seed` diferentes (padrão oficial Dory 2.0: `temperature=1.0`, `top_p=0.95`, `seed=42`).

---

## 2. Ordem de execução a partir do zero (Lan House)

1. **Setup do backend e inventário da frota** ([serve.md](serve.md), [fleet.md](fleet.md))
   ```bash
   # Gera comandos oficiais de build CUDA (--cuda-arch 89 para RTX 4060; 120 para RTX 5060 Ti)
   python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89
   # Planejamento de shards por host/GPU da lan house
   python -m scripts.dory2_fleet --help
   ```
2. **Calibração HTTP do servidor local** ([client.md](client.md))
   ```bash
   python -m scripts.dory2_client models --base-url http://127.0.0.1:8080/v1
   python -m scripts.dory2_client benchmark --base-url http://127.0.0.1:8080/v1 --model dory --concurrency 1,2 --requests 8 --max-tokens 256
   ```
3. **Preparo TACO-verified com deduplicação contra holdouts** (`scripts.dory2_prepare`)
   ```bash
   # Gera taco.jsonl deduplicado + holdout.jsonl (HE+, MBPP+, custom_v4_full e opcionalmente LCB v6)
   python -m scripts.dory2_prepare --out-dir data/dory2_taco --limit 128 --include-lcb
   ```
4. **Matriz de avaliação e rollouts** (`scripts.dory2_matrix`, [eval.md](eval.md), [lcb.md](lcb.md), [rollout.md](rollout.md), [router.md](router.md))
   ```bash
   # Imprimir comandos primeiro; adicionar --run para subir o servidor e rodar os shards
   python -m scripts.dory2_matrix \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k2 k1 k2-last --benchmark custom_v4 --gpu-layers 24 --context 4096 \
     --max-tokens 2048 --output results/dory2_matrix --run

   # Rollouts sobre TACO preparado
   python -m scripts.dory2_matrix \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k2 --benchmark taco --taco-path data/dory2_taco/taco.jsonl \
     --output results/dory2_taco_rollouts --run

   # Comparar KV f16 vs q8_0 (pastas separadas: run.json impede misturar protocolos)
   python -m scripts.dory2_matrix \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k4-last --benchmark custom_v4 --output results/dory2_kv_f16 --run
   python -m scripts.dory2_matrix \
     --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
     --arms k4-last --benchmark custom_v4 --cache-type-k q8_0 --cache-type-v q8_0 \
     --output results/dory2_kv_q8 --run
   python -m scripts.dory2_report \
     --baseline k4-last --candidate k4-last-kv-q8_0 \
     results/dory2_kv_f16/k4-last-*.jsonl results/dory2_kv_q8/k4-last-kv-q8_0-*.jsonl
   ```

   O teste `f16` vs `q8_0` usa apenas a quantização genérica de KV do `llama-server`; ele é inspirado por [ResidualQuant](https://github.com/Arthur-galvao/community-memo/blob/d3068d78f46ee5e5c521cfc5083757fbc91029ad/Papers/arquiteturas/2610.10381-residualquant-kv-cache-quantization-for-looped-transformers.md#L19-L26), mas **não implementa ResidualQuant**.

5. **Relatório estatístico pareado e fronteira de Pareto** ([report.md](report.md))
   ```bash
   python -m scripts.dory2_report \
     --baseline k1 --candidate k2 \
     results/dory2_matrix/k1-*.jsonl results/dory2_matrix/k2-*.jsonl
   ```
6. **Curadoria do JSONL de treino e dry-run SFT LoRA (CPU, sem baixar pesos)** ([data.md](data.md), [train.md](train.md))
   ```bash
   python -m scripts.dory2_data --help
   python -m scripts.dory2_train \
     --data dados/treino.jsonl --output-dir outputs/dory2_dry \
     --max-steps 4 --val-every 2 --save-every 2 --dry-run
   ```

---

## 3. Módulos base do pipeline Dory 2.0

| Módulo | Guia | CLI | Papel |
|---|---|---|---|
| `serve` | [serve.md](serve.md) | `python -m scripts.dory2_serve` | Pins oficiais, build e comando de subida llama.cpp / vLLM |
| `client` | [client.md](client.md) | `python -m scripts.dory2_client` | Cliente HTTP OpenAI-compatible stdlib + benchmark p50/p95/tok/s |
| `fleet` | [fleet.md](fleet.md) | `python -m scripts.dory2_fleet` | Inventário de PCs/GPUs da lan house e alocação de shards |
| `eval` | [eval.md](eval.md) | `python -m scripts.dory2_eval` | Avaliação sandboxed (HE+, MBPP+, `custom_v4`) em JSONL padrão |
| `lcb` | [lcb.md](lcb.md) | `python -m scripts.dory2_lcb` | Avaliação LiveCodeBench v6 / quick |
| `rollout` | [rollout.md](rollout.md) | `python -m scripts.dory2_rollout` | Coleta de rollouts verificados em TACO |
| `data` | [data.md](data.md) | `python -m scripts.dory2_data` | Filtragem, deduplicação e montagem do JSONL de treino (`<think>`) |
| `train` | [train.md](train.md) | `python -m scripts.dory2_train` | SFT LoRA via NeMo AutoModel (`--dry-run`, `--cpu-offload`) |
| `report` | [report.md](report.md) | `python -m scripts.dory2_report` | Bootstrap pareado, McNemar e curva acerto × tokens (Pareto) |
| `router` | [router.md](router.md) | `python -m scripts.dory2_router` | Roteamento de loops / orçamento por tarefa |

---

## 4. Pilotos Dory 2.0 em paralelo

Pilotos desenhados sobre a base acima; cada frente entrega guia e CLI próprios:

| Piloto | Guia | CLI | Foco |
|---|---|---|---|
| `guard` | [guard.md](guard.md) | `python -m scripts.dory2_guard` | Think-Guard em tempo de inferência (evitar `empty-CoT` sem retreino) |
| `mix` | [mix.md](mix.md) | `python -m scripts.dory2_mix` | Mistura de dados SFT sem `nothink` prematuro |
| `phase` | [phase.md](phase.md) | `python -m scripts.dory2_phase` | Roteamento assimétrico por fase (think vs código, estilo Move 37) |
| `grpo` | [grpo.md](grpo.md) | `python -m scripts.dory2_grpo` | RL / GRPO com penalidade de comprimento e controle de `len_alpha` |
| `halt` | [halt.md](halt.md) | `python -m scripts.dory2_halt` | Parada adaptativa / decider de loops por token ou pós-output |
| `f3` | [f3.md](f3.md) | `python -m scripts.dory2_f3` | CoT telegráfica / DSL densa (prompt zero-shot vs ajuste) |
| `latent` | [latent.md](latent.md) | `python -m scripts.dory2_latent` | Pensamento latente / compressão vetorial contínua (eixo F4) |
| `vocab` | [vocab.md](vocab.md) | `python -m scripts.dory2_vocab` | Poda/auditoria de vocabulário guiada por uso (eixo F5) |
| `gate` | [gate.md](gate.md) | `python -m scripts.dory2_gate` | Gate de promoção pareado por problema e anti-regressão |

---

## 5. Catálogo sucinto dos experimentos Dory 1.0 (`VISAO_GERAL.md` e `STATUS_2026-12-20`)

Resumo do histórico experimental da geração 1.0 que orienta os pilotos do Dory 2.0 (não reutilizar pesos nGPT nem confundir números entre gerações):

| Experimento / Fase | Hipótese | Controles | Critérios (gates) | Estado e limites |
|---|---|---|---|---|
| **F0 (Baselines)** | Reproduzir Dory L1/L2/L4 com amostragem oficial (`T=1.0, top_p=0.95, seed=42`). | Dory L2 como controle ativo; equivalência HF × vLLM (F0b). | Paridade numérica; baseline registrado em `RESULTADOS_F0.md`. | Concluído. Sem JSONL por problema da Base L2 em HE+/MBPP+ (impede McNemar direto vs Base). |
| **F1a/F1b/F1c (CoT curta + SFT + Dr. GRPO)** | Auto-destilação TACO (menor trace correto) + LoRA + GRPO encurta CoT mantendo `pass@1`. | Base L2; ablação F1b (pré-GRPO) vs F1c (pós-GRPO). | Curva acerto × tokens à esquerda da Base sem queda > incerteza (~5 pp no `custom_full`). | F1b/F1c reduzem tokens ~4×, mas causam 40–49% `empty-CoT` e perda de acurácia; causa isolada no estágio `nothink` do SFT, não no GRPO. |
| **Think-Guard 16** | Impor mínimo de 16 tokens de `<think>` via `2-stage-logit_bias` elimina `empty-CoT` sem retreino. | Base L2 e F1c puro em HE+ (164) e MBPP+ (378), cap 16k. | Dominância de Pareto (≥ Base com menos tokens, 0% empty/trunc). | **Aprovado OOD:** HE+ 91,46% (+1,22 pp, 2,46× menos tokens), MBPP+ 78,57% (empate, 2,39×), 0% empty/trunc. Falta gate pareado vs Base em `custom_full`. |
| **F1d (On-policy RS, Wave 7)** | Rejection sampling on-policy reduz `empty-CoT` sem perder acerto. | F1c / safety gate (`>=20` tarefas válidas). | Passar safety gate antes de treinar LoRA. | Bloqueado por cap: `max_new_tokens=2048` truncou TACO (mediana CoT 2.080); apenas 1/100 passou e treino foi pulado. |
| **F2 (Loops adaptativos)** | Saída antecipada por loop economiza computação em tokens fáceis. | L2 fixo; probe direto `lm_head(h_loop1)` vs decider pós-output. | Menos loops médios no mesmo acerto. | **Probe direto refutado** (0,0% concordância top-1). Decider pós-output validado em testes CPU (39/39), pendente de gate OOD. |
| **Move 37 Two-Phase (vLLM)** | Rodar L1 no `<think>` e L2 no código reduz computação efetiva. | Base L2 e `F1c + Guard 16`. | `pass@1` próximo à Base com ganho líquido de computação. | HE+ 89,02% (3,56× menos compute) / MBPP+ 76,46% (3,76×), 0% empty. Limite: fase 1 usou cap 4.096 (8–10% truncamento); re-rodar em 16k. |
| **Move 37 Esférico (Exp B v1–v7)** | Fundir tokens de CoT na hiperesfera reduz KV/sequência preservando NLL de código. | C0 (intacto), C6 (cross-shuffled), C8 (drop-CoT), uniforme preservado vs renumerado. | Controles anti-teto + recuperação ≥90% do gap de NLL com IC 95% pareado. | **Gate aprendido = NO-GO limpo** (v5c: perdeu da uniforme em 5/5 razões; 29,1% era estilo TACO). Com Dory congelada (v6–v7), `salience_zero_train` + RoPE preservado chega a 60% (2,5×) a 90,7%. Limite: proxy NLL teacher-forced, sem `pass@1` OOD. |
| **F3 (Prompt telegráfico / DSL)** | Linguagem mais densa reduz tokens por passo de raciocínio. | F1b sem prompt, Base L2. | Curva à esquerda da F1. | Prompt telegráfico zero-shot: HE+ 88,41% a 3,42× (0% empty). **Negativos:** F3-Structural-Clean LoRA (84,76% / 70,11%) e Fathom-Code LoRA (70,73% / 56,61%, 15–16× menos tokens — cruza piso serial). |
| **F4 (Coconut), F5 (Vocab), F6 (SO(d))** | Pensamentos contínuos (F4), poda 32K/49K (F5) e evolução esférica (F6). | Melhor modelo da fase anterior; paridade antes/depois da poda. | Só promover se F1–F3 saturarem (F4) ou sem queda de acerto (F5). | Apenas protótipos e testes CPU 0-CU concluídos (F4: 50 PASS; F5: 34/34; F6: 22/22); sem validação OOD em GPU. |
| **Floodgates K=8** | Drafting especulativo K=8 acelera decodificação. | Decode padrão. | Acceptance e speedup > 1,0×. | **Rejeitado:** acceptance 13,87%, speedup 0,53×. |

---

## 6. Controles externos (registrados como desenho)

- **Qwen3.5-4B (`Qwen/Qwen3.5-4B`) — adiado:** controle sem loop do mesmo porte (4B) para isolar quanto do ganho vem da recorrência em loops vs do método de compressão. A rodada do F0 usou protocolo inválido (amostragem do Dory e cap 16k) e a re-execução válida (com `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5` e orçamento a definir) segue **adiada** por decisão do usuário; o controle ativo permanece o **Dory L2**.
- **Nanbeige4.2-3B (`Nanbeige/Nanbeige4.2-3B`) — desenho (comparação final):** modelo externo em loop (~4B, Apache-2.0, CoT longa). Fora do loop de desenvolvimento; previsto apenas para comparação pontual no fim do projeto (ex.: `eval_quick`) ou citação explícita dos números vendor-reported caso o custo de inferência seja inviável.
- **SciCode — desenho (alarme de conhecimento):** benchmark científico reservado para marcos maiores e gate final (`eval_gate`), não como gate de cada iteração. Critério: queda máxima tolerada de **2 pp** em relação à referência para detectar perda de conhecimento científico após compressão de CoT.
