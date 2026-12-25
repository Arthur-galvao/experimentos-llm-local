# Dory 2.0-4B em 8 GB VRAM (presumida) — Pesquisa Profunda, Orçamento Quantitativo e Blueprint de Implementação

Documento de referência técnica para tornar viáveis **inferência, validação, geração de rollouts, SFT/pós-treino e RL (Dr. GRPO)** com **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** nos PCs da lan house:

- **RTX 5060 Ti (`sm_120`)**: **8 GB VRAM presumida** + **24 GB RAM** (perfil conservador de RAM);
- **RTX 4060 (`sm_89`)**: **8 GB VRAM presumida** + **32 GB RAM**.

> **Regra de evidência:** nenhum experimento real em GPU foi executado nesta pesquisa. Todos os números abaixo são derivados diretamente de `config.json`, índices `safetensors`, tamanhos de arquivos oficiais e inspeção do código-fonte upstream nos commits fixados. Toda estimativa de pico de VRAM/RAM deve ser verificada localmente nos **Gates de viabilidade (Seção 7)** antes de escalar na frota.

---

## 1. Fontes Primárias e Pins Verificados

| Artefato / Runtime | Repositório / Origem | Commit / Revisão fixada | Papel |
| --- | --- | --- | --- |
| **Checkpoint BF16** | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) | `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` | Base oficial (`8,232,405,632 B` = **7,67 GiB**), treino/referência |
| **Checkpoint NVFP4** | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/tree/f022d0a377748caa0442ee6b008d2b7f1113a7d2) | `f022d0a377748caa0442ee6b008d2b7f1113a7d2` | Inferência vLLM (`3,499,500,992 B` = **3,26 GiB**; pesos NVFP4/MXFP8/BF16, ativações BF16) |
| **Checkpoint GGUF** | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) | `a08b6fd522cfca5b2a5d63cb075073da944125c9` | Inferência `llama.cpp` (`8,243,634,912 B` = **7,68 GiB**, BF16) |
| **vLLM Dory2** | [`fladhak/vllm`](https://github.com/fladhak/vllm/tree/ff70447f1857821d232112f52091037130156fb5) (`dory2-rebase-20261103`) | `ff70447f1857821d232112f52091037130156fb5` (wheel `0b5a44fe08c86883a71223ec2920865ca5c1a227`) | `vllm/model_executor/models/dory2.py`, Marlin NVFP4/MXFP8, `last_loop`, `loop_draft` |
| **llama.cpp Dory2** | [`shan18/llama.cpp`](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) (`nemotron-academia`, PR #32766) | `c7a2009584dce855eb7dece379010e89f1ceb521` | `src/models/dory2.cpp`, offload parcial GPU/CPU |
| **NeMo AutoModel** | [`NVIDIA-NeMo/Automodel`](https://github.com/NVIDIA-NeMo/Automodel/tree/5ce6040c0b56a48999b97042c4f4cc0f5de63b41) ([PR #5448](https://github.com/NVIDIA-NeMo/Automodel/pull/5448)) | `5ce6040c0b56a48999b97042c4f4cc0f5de63b41` | `nemo_automodel/components/models/dory2/{model,layers,parallelization}.py`, `model_init.py` |

**Restrição fundamental de compatibilidade:** `Dory2ForCausalLM` (`model_type="dory2"`) **não** existe em `huggingface/transformers` padrão nem possui `auto_map`. Não é nGPT/Dory1.0 (sem projeção hiperesférica). Não presumir suporte automático em TRL, Unsloth, Axolotl, PEFT-HF ou `AutoModelForCausalLM`.

---

## 2. Anatomia do Dory 2.0-4B e Orçamento de Memória por Bloco

De `config.json` (`d6a003a079`) e `model.safetensors.index.json` (`8,232,405,632 B` = `4,116.2M` parâmetros):

- Dimensões: `hidden_size=3072`, `intermediate_size=12288`, `vocab_size=131072`, `tie_word_embeddings=false`.
- Atenção GQA (`full_attention`, sem RoPE): `num_attention_heads=24`, `num_key_value_heads=8`, `head_dim=128`.
- Gated DeltaProduct (`linear_attention`/GDP): `linear_num_value_heads=96`, `linear_value_head_dim=32` (`inner=3072`), `linear_num_key_heads=8`, `linear_key_head_dim=64`, `linear_num_householder=3`, `linear_conv_kernel_dim=4`.
- MLP (`mlp`): ReLU² com `up_proj`/`down_proj` (sem `gate_proj`).
- Recorrência: `52` camadas físicas divididas em **14 entrada (`0..13`) + 24 recorrentes (`14..37`, executadas `K=1..4` vezes) + 14 saída (`38..51`)**, mais `loop_conditioner` (`256`), `loop_seam` (`rank=256`) e `state_update`.

### 2.1 Pesos BF16 por bloco (verificados a partir de `config.json` + índice oficial)

| Bloco | Camadas (`full_attn` / `GDP` / `mlp`) | Parâmetros (aprox.) | BF16 (GiB) | Relevância para 8 GB |
| --- | --- | ---: | ---: | --- |
| `embed_tokens` | — | 402,7M | **0,75** | Não amarrado; pode ficar em CPU no treino de sufixo |
| **Entrada (`0..13`)** | 14 (2 / 6 / 6) | 874,7M | **1,63** | Congelável fora do grafo em treino de sufixo |
| **Recorrente (`14..37`)** | 24 (3 / 11 / 10) | 1.511,3M | **2,81** | Executado `K` vezes; fonte principal de ativações em `K>1` (~**2,85 GiB** somando `loop_conditioning` das camadas `14..37`, ver [`8gb-training.md`](8gb-training.md)) |
| **Saída (`38..51`)** | 14 (1 / 6 / 7) | 925,0M | **1,72** | **Bloco de sufixo** sem skip-connection vinda de `0..37` |
| `lm_head` | — | 402,7M | **0,75** | Cabe junto com `38..51` em **2,47 GiB BF16** |
| **Total BF16** | **52 (6 / 23 / 23)** | **4.116,2M** | **7,67** | Excede 8 GB após contexto CUDA (~0,5–0,8 GiB) |

### 2.2 Memória dinâmica de inferência: KV cache vs. estados GDP

Verificado em `fladhak/vllm@ff70447f` (`vllm/model_executor/models/dory2.py:1372-1398`) e `shan18/llama.cpp@c7a20095` (`src/models/dory2.cpp:50-77`):

- **Estados GDP + Conv1d são constantes em relação ao comprimento de contexto `T`**, mas **permanecem por loop** mesmo em `last_loop` (`src/models/dory2.cpp:75`: *"Only attention KV is shared across loops; GDP and convolution states remain per-loop."*):
  - Por camada GDP virtual por sequência: `ssm_state` FP32 `64 * 3072 * 4 B = 786.432 B` + `conv_state` (`3 * 11264` elementos): em **vLLM** (`BF16`, `67.584 B`) = **0,814 MiB/camada/seq**; em **`llama.cpp`** (`GGML_TYPE_F32` em `src/llama-model.cpp:3528-3529`, `135.168 B`) = **0,879 MiB/camada/seq**.
  - Camadas GDP virtuais = `6 + 11*K + 6`:
    - `K=1` (23 camadas): **18,7 MiB/seq** (vLLM) / **20,2 MiB/seq** (`llama.cpp`)
    - `K=2` (34 camadas): **27,7 MiB/seq** (vLLM) / **29,9 MiB/seq** (`llama.cpp`)
    - `K=4` (56 camadas): **45,6 MiB/seq** (vLLM) / **49,2 MiB/seq** (`llama.cpp`)
- **KV cache de `full_attention` é o único termo que cresce linearmente com `T`** (`8 KV heads * 128 head_dim * 2 (K,V) * 2 B = 4096 B/slot/tok` em FP16/BF16, `2048 B/slot/tok` em FP8 e `2176 B/slot/tok` em `Q8_0` ggml `34/32 B/elem`):

| Modo KV | `K` | Slots `full_attn` (`in+rec+out`) | KV `T=4K` (FP16 / FP8) | KV `T=32K` (FP16 / FP8) | KV `T=128K` (FP16 / FP8) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`last_loop`** | 1, 2 ou 4 | **6** (`2 + 3 + 1`) | **0,09** / 0,05 GiB | **0,75** / 0,38 GiB | **3,00** / 1,50 GiB |
| `per_loop` | 2 | 9 (`2 + 6 + 1`) | 0,14 / 0,07 GiB | 1,12 / 0,56 GiB | 4,50 / 2,25 GiB |
| `per_loop` | 4 | 15 (`2 + 12 + 1`) | 0,23 / 0,12 GiB | 1,88 / 0,94 GiB | 7,50 / 3,75 GiB |

**Conclusão arquitetural:** por ter apenas **6 camadas `full_attention`** em `last_loop`, o Dory 2.0 tem KV cache extremamente barato em 8 GB — **0,75 GiB para 32K tokens em FP16** (e **0,38 GiB em FP8**). O gargalo em 8 GB **não é KV cache**; é o **peso BF16 de 7,67 GiB**.

---

## 3. Inferência em 8 GB VRAM (presumida) — vLLM NVFP4 exige SM80+ na prática

### 3.1 Descoberta verificada no código de `fladhak/vllm@ff70447f`

Embora o model card do `Dory2.0-4B-NVFP4` liste apenas **Blackwell e Hopper** como microarquiteturas oficialmente testadas, a inspeção direta do código-fonte de inferência revela:

- `vllm/model_executor/models/dory2.py:84-138` carrega pesos quantizados por matriz usando `Dory2NvFp4Method` (**`MarlinNvFp4LinearKernel`**, GEMM weight-only **W4A16**) e `Dory2MxFp8Method` (**`MarlinMxfp8LinearKernel`**, GEMM weight-only **W8A16**).
- `vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py:34-35` e `marlin_utils_fp8.py:30-31` têm um piso de compile/capability **SM75+** para os kernels Marlin isolados.
- Esse piso **não** torna Turing um caminho operacional do checkpoint Dory2 NVFP4: as ativações do checkpoint são BF16 e o caminho efetivo exige **SM80+**. Portanto RTX 2060 SUPER (`sm_75`) fica fora do vLLM NVFP4; no laboratório o caminho é GGUF/`llama.cpp` CUDA com offload parcial.

**Implicação prática:** o checkpoint oficial **`Dory2.0-4B-NVFP4` (`3,26 GiB`)** tem caminho de execução via Marlin W4A16/W8A16 no código para as GPUs SM80+ da lan house — **RTX 4060 (`sm_89`)** e **RTX 5060 Ti (`sm_120`)** — mantendo **100% dos pesos em VRAM** com **~3,5 GiB livres** para KV cache, estados GDP e concorrência (sujeito a validação de fumaça no **Gate G0** em `sm_89`, pois não foi testado pela NVIDIA no model card).

### 3.2 Alternativas priorizadas de inferência em 8 GB VRAM

| Prioridade | Caminho | Classificação | VRAM est. (`T=4K..32K`, `last_loop`) | RAM host | Prós / Riscos |
| --- | --- | --- | --- | --- | --- |
| **1** | **vLLM + `Dory2.0-4B-NVFP4` (`3,26 GiB`)** + `last_loop` + `loop_draft` | `[Disponível agora]` (5060 Ti) / `[Disponível agora — validar G0]` (4060 `sm_89`) | **~4,3–5,5 GiB** (100% GPU, sobra VRAM p/ batch/32K) | ~4–6 GiB | Melhor throughput, `loop_draft` nativo, zero tráfego PCIe por token. Requer Linux/WSL2 + wheel/build vLLM Dory2. |
| **2** | **`llama.cpp` + GGUF BF16 (`7,68 GiB`) com offload parcial (`-ngl 24..28`)** | `[Disponível agora]` | **~5,5–6,8 GiB** | ~6–8 GiB | Sem dependência de vLLM; roda em Linux/Windows. Gargalo severo de RAM/PCIe nas ~24–28 camadas em CPU (~121 MiB/camada). |
| **3** | **`llama.cpp` + GGUF quantizado local (ex.: Q4_K_M / Q6_K via `llama-quantize`)** | `[Depende de patch]` (ou teste rigoroso) | **~3,2–4,5 GiB** (100% GPU) | ~3–5 GiB | **Alerta verificado:** `shan18/llama.cpp@c7a20095` não adiciona regras de proteção específicas para `LLM_ARCH_DORY2` em `src/llama-quant.cpp`. Quantizar `loop_conditioner`, `loop_seam`, `state_update`, `ssm_a`/`ssm_b` sem proteção pode degradar `K>1`. Exige manter tensores sensíveis em F16/BF16 e validar acurácia contra BF16. |
| **4** | **vLLM + BF16 (`7,67 GiB`) em 1 GPU 8 GB** | Inviável | >8,5 GiB (OOM) | — | Não usar em 8 GB. |

**Modos de eficiência em inferência (ambos `[Disponível agora]` no vLLM Dory2):**
- **`recurrent_kv_cache_mode="last_loop"`**: obrigatório em 8 GB para `K >= 2`; reduz KV de 15 para 6 slots em `K=4` (economia de 60% de KV) com mínima perda reportada no README oficial.
- **`K=2` como default operacional** (README oficial: melhor ponto custo/qualidade); reservar `K=4` para problemas difíceis ou roteamento de fase.
- **Self-speculative `loop_draft`** (`dory2.py:1361-1370`): usa `K_draft < K_target` (ex.: `draft=1`, `target=2` ou `4`) **sem modelo draft extra em VRAM** (mesmos `3,26 GiB` de pesos NVFP4), acelerando geração em `K=2/4`; **ressalva:** `add_draft_cache_set` (`dory2.py:1361-1362`) aloca um conjunto adicional de cache KV/GDP em VRAM.

---

## 4. Comparativo de Hardware: RTX 4060 (8 GB / 32 GB RAM) vs. RTX 5060 Ti (8 GB / 24 GB RAM) e 1 PC vs. 2–4 PCs

### 4.1 RTX 4060 (`sm_89`, 32 GB RAM) vs. RTX 5060 Ti (`sm_120`, 24 GB RAM) — ambas com 8 GB VRAM presumida

| Dimensão | RTX 4060 (Ada `sm_89`) | RTX 5060 Ti (Blackwell `sm_120`) | Impacto no Dory 2.0-4B |
| --- | --- | --- | --- |
| **VRAM (presumida)** | 8 GiB GDDR6 | 8 GiB GDDR7 | Mesmo teto rígido (~7,3–7,5 GiB úteis após driver/CUDA) |
| **RAM do host** | **32 GB** (~20–21 GiB livres após carga BF16 CPU + SO) | **24 GB** (~12–13 GiB livres após carga BF16 CPU + SO) | **5060 Ti é o gargalo de RAM:** cache de Fase A deve ir para SSD sob demanda; FSDP2 `CPUOffloadPolicy` (~14–18 GiB) fica apertado em 24 GB (preferir 4060 32 GB se usado) |
| **Largura de banda VRAM** | **272 GB/s** | **448 GB/s** (+65%) | Decode token-a-token é memory-bandwidth-bound: 5060 Ti ~1,5–1,65x mais rápida em NVFP4 100% GPU |
| **Interface PCIe** | PCIe 4.0 x8 (~12–14 GB/s efetivos) | PCIe 5.0 x8 (~24–28 GB/s efetivos em placa-mãe Gen5; ~12–14 GB/s em Gen4) | Determina custo de offload CPU↔GPU; em placa Gen4 ambas ficam em ~12–14 GB/s |
| **NVFP4 (`3,26 GiB`)** | Marlin W4A16/W8A16 em SM80+ (`sm_89`; não testado pela NVIDIA — validar G0) | Suporte oficial Blackwell + Marlin | Turing `sm_75` fica fora por ativações BF16; 5060 Ti é referência primária para vLLM NVFP4 |
| **Flash/GDP kernels (`fla`)** | Triton `sm_89` maduro | Triton `sm_120` (requer PyTorch/CUDA 12.8+) | Em treino, verificar compatibilidade CUDA/Triton da 5060 Ti antes de instalar |

### 4.2 1 PC isolado vs. 2–4 PCs na LAN (24 GB ou 32 GB RAM/PC, Ethernet 1 Gbps = 125 MB/s)

| Cenário | Uso ideal | Tráfego PCIe | Tráfego LAN | Recomendação |
| --- | --- | --- | --- | --- |
| **1 PC isolado (8 GB VRAM; 24 GB na 5060 Ti / 32 GB na 4060)** | Inferência NVFP4, **Treino Sufixo-LoRA (`scripts.dory2_suffix`)**, QLoRA NF4 (após patch), smoke/eval | Zero em NVFP4 e Sufixo-LoRA (Fase B); ~15 GB/passo em FSDP2 CPU offload | 0 | **Padrão para treino/pós-treino** em lan house (evita gargalo de 1 Gbps); usar cache em SSD no perfil `rtx5060ti-24gb` |
| **2–4 PCs isolados (sharding estático via `scripts.dory2_fleet`)** | **Eval, benchmark, coleta de rollouts GRPO** (`scripts.dory2_rollout`) e extração de `state` da Fase A | Zero em NVFP4 | Só JSONL/`.npz` ao fim do shard (~MBs) | **Melhor escalabilidade linear (~2–4x)** sem sincronização por passo; `[Disponível agora]` |
| **2–4 PCs em FSDP2 síncrono na LAN (1 Gbps)** | Apenas se houver >=2,5–10 Gbps ou `grad_accum` muito alto | Médio | **All-gather/reduce-scatter de pesos/grads**: `~7,67 GiB` em 1 Gbps leva **>65 s/passo** mesmo só para sincronizar pesos | **Não recomendado em 1 Gbps** para full/FSDP2 síncrono; se usar multi-PC para treino, preferir **DDP de adaptadores LoRA (~30–60 MiB/sync -> <0,5 s em 1 Gbps)** com `grad_accum >= 16` |

---

## 5. Estratégia Concreta de Implementação para UMA GPU de 8 GB (24 GB RAM na 5060 Ti / 32 GB RAM na 4060)

Esta seção consolida o desenho para rodar em **1 único PC com 8 GB VRAM presumida** (respeitando o limite mais apertado de **24 GB RAM** na RTX 5060 Ti e aproveitando a folga de **32 GB RAM** na RTX 4060).

### 5.1 Opção A — **Treino de Apenas Sufixo LoRA com Prefixo Congelado Fora do Grafo** (Implementada no Lote 3 em `lib/dory2_suffix.py` / `scripts/dory2_suffix.py`, 100% BF16, zero quantização)

**Verificação matemática no código upstream** (`NVIDIA-NeMo/Automodel@5ce6040c`, `nemo_automodel/components/models/dory2/model.py:191-208`):

```python
h = self._run_segment(layers[:n_in], inputs_embeds, stream, None, 0, all_hidden)       # 0..13
input_h, state = h, h
for loop in range(num_loops):
    loop_input = state + input_h                                                        # skip só dentro dos loops
    x = loop_input if loop == 0 else self.loop_seam.entry(loop_input, input_h, conds[loop])
    x = self._run_segment(layers[n_in : n_in + n_rec], x, stream, conds[loop], ...)    # 14..37
    new_state = self.state_update(state, x, loop_input)
    state = self.loop_seam.exit(state, new_state, conds[loop], loop)
h = self._run_segment(layers[n_in + n_rec :], state, stream, conds[num_loops], 0, all_hidden)  # 38..51
return self.norm_f(h), ...
```

**Fato verificado:** **não existe nenhuma skip-connection de `input_h` nem das camadas `0..37` para o bloco de saída `38..51`**. As únicas entradas do bloco de saída são:
1. `state` (`[T, 3072]` em BF16 — apenas **6,0 MiB** por amostra de `T=1024` tokens, ou `12,0 MiB` para `T=2048`),
2. `conds[num_loops]` (`[256]`, constante para um `num_loops` fixo),
3. `stream` (`attention_mask` / `cu_seqlens`).

**Pipeline de 2 Fases (cabe em 8 GB VRAM e em 24 GB RAM com cache em SSD; `[Disponível agora]` no repo via `scripts.dory2_suffix` — validação em GPU real pendente):**

1. **Fase A — Extração offline do prefixo (`torch.no_grad()`):**
   - O checkpoint é carregado em CPU (~7,67 GiB RAM); apenas `embed_tokens` + `layers[0:38]` + `loop_conditioner` + `loop_seam` + `state_update` = **5,19 GiB BF16** vão para GPU (ou com `--prefix-streaming`, alternando `0:14` e `14:38` para reduzir pico em `T` maior).
   - Para cada exemplo do dataset (`SFT` ou rollouts `Dr. GRPO`), roda `num_loops=K` (ex.: `K=2`) sem gradiente e grava `(state_bf16, labels, completion_mask)` como `.pt` no **SSD** (com manifesto SHA-256) — obrigatório na **5060 Ti (24 GB RAM)** para não manter o cache inteiro na RAM.
   - Transição obrigatória: devolver prefixo à CPU, rodar `gc.collect()` e `torch.cuda.empty_cache()` antes da Fase B.

2. **Fase B — Treino LoRA do sufixo (`layers[38:52]` + `norm_f` + `lm_head`):**
   - Carregar apenas `layers[38:52]` (`1,72 GiB`) + `norm_f` + `lm_head` (`0,75 GiB`) = **2,47 GiB BF16**, lendo `.pt` do SSD sob demanda por microbatch.
   - Anexar LoRA (`r=16, alpha=32`) nos módulos lineares de `layers[38:52]` (~8–12M parâmetros treináveis -> **~160 MiB** de estados AdamW FP32 + gradientes).
   - Usar **`compute_logits=False`** (já existe em `model.py:514,535`) + **cross-entropy em chunks FP32** (implementada por `torch.autograd.Function` em `lib/dory2_suffix.py`), eliminando o pico de `512 MiB–1,0 GiB` do tensor `[B, T, 131072]` em FP32.
   - Com `checkpoint_group_size=1` nas 14 camadas de saída e `micro_batch_size=1`, o pico estimado em VRAM fica em **~3,8–4,8 GiB** (`T=1024–2048`), com **zero tráfego PCIe de pesos por passo** e RSS compatível com **24 GB RAM** (`rtx5060ti-24gb`) e **32 GB RAM** (`rtx4060-32gb`).

3. **Sinergia direta com Dr. GRPO Offline (`lib/dory2_grpo.py` — desenho pendente para Gate G3):**
   - Como `state` depende apenas do prefixo congelado, **o mesmo `state` em cache (`dory2.suffix-cache.v2`) só pode ser reutilizado entre `pi_ref`, `pi_old` e múltiplas épocas internas de `pi_theta` quando todas essas políticas compartilham exatamente o mesmo prefixo congelado (`0:38`) e o mesmo `cache_identity_sha256`**. Qualquer adaptação no prefixo (`0:38`) invalida o cache e proíbe compartilhamento entre políticas com prefixos diferentes.
   - Para exportar/servir o modelo treinado, é necessário fundir os adaptadores LoRA nos pesos BF16 originais de `layers[38:52]` (ou implementar recarga de LoRA no backend de serving, hoje ausente no fork vLLM e não verificada no fork `llama.cpp`; ver [`8gb-training.md`](8gb-training.md) §7.3).

**Limitação explícita da Opção A:** não modifica representações internas do bloco recorrente (`layers[14:37]`), `loop_seam` nem `state_update`. É excelente para formatação `<think>...</think>`, calibração de saída, destilação de resposta e RL/GRPO de política/concisão; se o objetivo científico exigir alterar a dinâmica recorrente entre loops, evoluir para a Opção B.

### 5.2 Opção B — **QLoRA NF4 Manual no Modelo Completo (`layers[0:52]`)** (`[Depende de patch]` ~60–90 LOC)

Quando for necessário adaptar também `layers[14:37]` (bloco recorrente) em **1 GPU de 8 GB**:
- Por que não usar `BitsAndBytesConfig` do NeMo: `model_init.py` redireciona modelos customizados com `quantization_config` para o HF loader (que desconhece `dory2`) e `_streaming_bnb_supported()` retorna `False` para `HFCheckpointingMixin`.
- Patch mínimo: instanciar `Dory2ForCausalLM` em `meta`/CPU com `backend.linear="torch"`, substituir lineares não-embedding/não-`lm_head` (e mantendo `a_proj`, `b_proj`, `loop_conditioner`, `loop_seam`, `state_update` em BF16) por `bitsandbytes.nn.Linear4bit(..., quant_type="nf4", compute_dtype=torch.bfloat16)` carregando shard por shard da RAM do host (24 GB ou 32 GB) para a GPU.
- Orçamento estimado: `~1,50 GiB` (`embed_tokens` + `lm_head` BF16) + `~1,70 GiB` (lineares NF4 + aux BF16) = **~3,20 GiB** de pesos em VRAM + `checkpoint_group_size=1` + chunked CE (`compute_logits=False`) + `K=1..2` + `AdamW8bit` -> **~5,2–6,8 GiB** de pico estimado.

### 5.3 Opção C — **LoRA BF16 + FSDP2 `CPUOffloadPolicy(pin_memory=True)`** (`[Depende de patch]` — single-rank no Automodel e wiring em `lib/dory2_train.py`)

- Não requer quantização, mas o parallelizer upstream do NeMo AutoModel desativa `fully_shard` em `world_size=1` (`fsdp2_sharding_enabled` retorna `False`; ver [`8gb-training.md`](8gb-training.md) §3.2). Portanto, em 1 PC exige patch para forçar `fully_shard` single-rank (ou offload manual) com `meta` init + `CPUOffloadPolicy(pin_memory=True)` **antes** da carga dos pesos e **sem `fsdp_root_layers: 14-37`** (exigido apenas quando `dp > 1` com `loop_schedule`, ver `parallelization.py`).
- **Gargalo:** transfere ~15,3–23,0 GiB H2D pelo PCIe por microbatch e exige **~9–12 GiB de RAM host pinada** em BF16 (~14–18 GiB com margem operacional/runtime — **apertado em 24 GB** na 5060 Ti e bloqueado no teto padrão de 50% do WSL2 sem `.wslconfig`; preferir **4060 32 GB RAM** se adotado). Útil como fallback sem quantização para validar gradientes no bloco recorrente, mas muito mais lento que Opção A (sufixo) e Opção B (NF4).

### 5.4 Pontos de extensão no repositório

- `lib/dory2_suffix.py`, `scripts/dory2_suffix.py`, `docs/dory2/suffix.md` *(já presentes no Lote 3)*:
  - Implementam a Opção A em duas fases (`phase_a` / `phase_b` / `all`), perfis `rtx5060ti-24gb` e `rtx4060-32gb`, cache `.pt` com SHA-256 em SSD, CE em chunks FP32 e `suffix_logprobs_interface`, preservando intacto o bloqueio de VRAM de `lib/dory2_train.py`.
- `lib/dory2_budget.py`, `scripts/dory2_budget.py`, `docs/dory2/budget.md` *(já presentes no Lote 3)*:
  - Calculadora analítica offline de orçamento VRAM/RAM para `rtx5060ti-24gb` (8 GB VRAM presumida / 24 GB RAM) e `rtx4060-32gb` (8 GB VRAM presumida / 32 GB RAM), cobrindo inferência GGUF (`per_loop`/`last_loop`, `f16`/`q8_0`/`q4_0`, `--ngl`) e hipóteses de treino SFT LoRA sem baixar pesos nem executar GPU.
- `lib/dory2_fit.py`, `scripts/dory2_fit.py`, `docs/dory2/fit.md` *(já presentes no Lote 3)*:
  - Planejador e verificador de escada `-ngl` para **llama.cpp CUDA + GGUF BF16 local** em 8 GB VRAM presumida (`8gb_rtx5060ti` 24 GB RAM, `8gb_rtx4060` 32 GB RAM, `8gb_rtx2060s` orçamento conservador de 8 GB RAM/offload parcial, `8gb_balanced`, `8gb_safe`, `cpu_only`), padrão print-only com fallback estrito apenas em evidência de OOM CUDA/GGML.
- `lib/dory2_train.py` & `scripts/dory2_train.py`:
  - Futura extensão para Opção B (`qlora_nf4`) e Opção C (`fsdp_offload`), mantendo a recusa de BF16 residente em 8 GB.
- `lib/dory2_grpo.py` & `scripts/dory2_grpo.py`:
  - Conectar `compute_old_logprobs` e o loop de update masked-PPO/Dr. GRPO à `suffix_logprobs_interface` de `lib/dory2_suffix.py` para fechar RL offline em 1 GPU de 8 GB.
- `lib/dory2_serve.py`:
  - Expor preset `vllm-nvfp4-8gb` com `recurrent_kv_cache_mode=last_loop`, `max_model_len=8192` (ou `32768`), `gpu_memory_utilization=0.85` e flag opcional `loop_draft`.

---

## 6. Matriz Consolidada de Alternativas e Classificação

| Frente / Técnica | Classificação | VRAM (1 GPU 8 GB) | RAM host (24 GB / 32 GB) | Prioridade |
| --- | --- | --- | --- | --- |
| vLLM + `NVFP4` (`3,26 GiB`) + `last_loop` + `loop_draft` | `[Disponível agora]` (validar G0 em 4060 `sm_89`) | ~4,3–5,5 GiB | ~5 GiB (cabe em 24 GB e 32 GB) | **P0** |
| `llama.cpp` + GGUF BF16 (`-ngl 24..28`, `last_loop`) | `[Disponível agora]` | ~5,5–6,8 GiB | ~7 GiB (cabe em 24 GB e 32 GB) | **P1** (fallback) |
| Sharding estático multi-PC (`scripts.dory2_fleet` + `dory2_rollout`) | `[Disponível agora]` | Por PC | Por PC | **P0** (escala LAN) |
| **Sufixo-Only LoRA (`scripts.dory2_suffix`, `layers[38:52]`) + cache SSD + chunked CE** | `[Disponível agora]` (no repo; validar G2 em GPU real) | **~3,8–4,8 GiB** | **~11–13 GiB** (streaming SSD; cabe em 24 GB e 32 GB) | **P0** (SFT + base GRPO) |
| **QLoRA NF4 manual (`Linear4bit`) + `checkpoint_group_size=1`** | `[Depende de patch]` (~80 LOC) | ~5,2–6,8 GiB | ~10–12 GiB (cabe em 24 GB e 32 GB) | **P1** (se precisar adaptar `14..37`) |
| FSDP2 `CPUOffloadPolicy(pin_memory=True)` (`dp=1`, sem `fsdp_root_layers`) | `[Depende de patch]` (wiring em `dory2_train.py`) | ~3,5–5,0 GiB | ~14–18 GiB (**apertado em 24 GB**; preferir 4060 32 GB) | **P2** (lento via PCIe) |
| GGUF quantizado local (`llama-quantize` com skip-list Dory2) | `[Depende de patch]` | ~3,2–4,5 GiB | ~4 GiB | **P2** |
| FSDP2 multi-PC na LAN 1 Gbps | `[Pesquisa]` (não recomendado em 1 Gbps) | ~3,5–5,0 GiB/PC | ~8 GiB/PC | Baixa |
| Offload seletivo de `embed_tokens` + `lm_head` para CPU com `layers[14:52]` em NF4 | `[Pesquisa]` | ~3,0–4,2 GiB | ~10 GiB | Futura |

---

## 7. Rota Incremental, Gates Medíveis e Contrato `produz → feedback → melhora`

**Comandos reais disponíveis na `main`** (execução real fica a cargo da equipe local nas máquinas da lan house; nenhum destes comandos executa G3/GRPO completo automaticamente):

```bash
# Triagem analítica offline de VRAM/RAM (ver docs/dory2/budget.md)
python -m scripts.dory2_budget list-presets
python -m scripts.dory2_budget preset infer-rtx5060ti-24gb-k2-f16
python -m scripts.dory2_budget preset infer-rtx4060-32gb-k2-f16

# Planejamento/verificação de escada -ngl no llama.cpp (ver docs/dory2/fit.md; print-only por padrão)
python -m scripts.dory2_fit --profile 8gb_rtx5060ti --model-path /lan/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
python -m scripts.dory2_fit --profile 8gb_rtx4060 --model-path /lan/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf

# Treino Sufixo-Only LoRA em 1 GPU 8 GB (ver docs/dory2/suffix.md)
# Perfis: rtx5060ti-24gb (padrão conservador, 24 GB RAM) e rtx4060-32gb (32 GB RAM)
python -m scripts.dory2_suffix --data dados/treino.jsonl --hardware-profile rtx5060ti-24gb
python -m scripts.dory2_suffix \
  --mode all --execute --data /lan/data/train.jsonl --model-path /lan/models/Dory2-BF16 \
  --hardware-profile rtx5060ti-24gb --output-dir outputs/dory2_suffix --prefix-streaming

# Setup de inferência (arch 89 = RTX 4060; arch 120 = RTX 5060 Ti)
python -m scripts.dory2_serve --action setup --backend vllm --cuda-arch 89
python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89

# Matriz de inferência (fallback llama.cpp BF16 parcial)
python -m scripts.dory2_matrix \
  --gguf /caminho/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  --arms k2 k1 k2-last --benchmark custom_v4 --gpu-layers 24 --context 4096 \
  --max-tokens 2048 --output results/dory2_matrix --run
```

> **Escopo real vs. G3 pendente:** os comandos acima cobrem triagem (`dory2_budget`), fit `llama.cpp` (`dory2_fit`), coleta/verificação de rollouts (`dory2_rollout`), montagem de lotes GRPO (`dory2_grpo build-batch`) e SFT suffix-only (`dory2_suffix`). O **Gate G3 (loop completo Dr. GRPO offline sobre o modelo 4B + publicação/recarga de política em serving)** permanece como **desenho pendente** (`[Depende de patch]`), não como comando executável hoje.

### Contrato de transição (`rollouts → política geradora → old_logprobs → update`)

Para fechar o ciclo `produz → feedback → melhora` sem viés silencioso (detalhamento completo em [`8gb-training.md`](8gb-training.md) §7.3):

1. **Identidade dos rollouts e não-equivalência GGUF/NVFP4 ↔ BF16:** cada linha de rollout deve registrar `policy_version`, hash do checkpoint/adapter gerador, `loops`, `kv_mode`, `seed` e backend (`llama.cpp` GGUF vs. `vLLM` NVFP4/BF16). **Não assumir equivalência numérica entre GGUF/NVFP4 de serving e BF16 de treino**: diferenças de quantização, packing e kernels alteram logits e logprobs por token.
2. **Política geradora (`pi_behavior`) e `old_logprobs`:** `old_logprobs` devem vir do próprio backend gerador da versão `v` ou de uma passada explícita sobre o checkpoint exato `v` no mesmo formato (nunca inventados nem atribuídos a outra versão sem `weight_version_lag` explícito). Iniciar com `KL=0`; só ativar `KL>0` depois de medir o custo adicional de `ref_logprobs`.
3. **Cache de prefixo e `update`:** o cache `dory2.suffix-cache.v2` só pode ser compartilhado entre `pi_ref`, `pi_old` e múltiplas épocas de `pi_theta` quando o **prefixo congelado (`0:38`) é bit-a-bit idêntico** (mesmo `cache_identity_sha256`). Políticas com prefixos diferentes exigem caches independentes.
4. **Limites de escala na LAN:** não assumir escalabilidade linear em `N` PCs — o sharding de rollouts/evals escala a coleta por máquina, mas o treino sincronizado (FSDP2 em LAN 1 Gbps) sofre gargalo severo de rede e a transição `A_v -> A_{v+1}` exige drenar a fila, publicar artifact imutável (ou merge de pesos) e recarregar servidores antes de abrir nova rodada.

### Gates de aprovação

| Gate | Escopo | Critério medível de aprovação | Medição local obrigatória |
| --- | --- | --- | --- |
| **G0 — Inferência NVFP4 8 GB** | 1x RTX 4060 (`sm_89`, 32 GB RAM) e 1x RTX 5060 Ti (`sm_120`, 24 GB RAM) | Carrega `NVFP4` (`3,26 GiB`) 100% GPU sem OOM em `T=4096` e `T=16384`, `K=2`, `last_loop`; saída coerente `<think>...</think>` | `nvidia-smi` pico `< 7,2 GiB`, `tok/s` decode, `TTFT`, taxa de truncamento/vazio |
| **G1 — Rollouts desacoplados na LAN** | 2–4 PCs via `dory2_fleet` + `dory2_rollout` | Coleta `G=4` seeds/tarefa em JSONL válido sem OOM em 100 tarefas | Throughput agregado (`rollouts/min`), 0 falhas de schema em `dory2_grpo build-batch` |
| **G2 — Sufixo-Only LoRA (SFT) em 1x 8 GB** | `scripts.dory2_suffix` (`rtx5060ti-24gb` e `rtx4060-32gb`) | Fase A extrai `state` em `< 7,2 GiB` VRAM; Fase B roda 50 passos (`T=1024`, `K=2`, `r=16`, chunked CE) com `max_memory_allocated() < 6,0 GiB`, RSS `< 20 GiB` (5060 Ti) e loss decrescente | `metrics.jsonl` (`torch.cuda.max_memory_allocated()`, RSS máximo), `s/step`, paridade numérica `loss(chunked) == loss(full)` (`atol=1e-4`), tamanho do cache em SSD |
| **G3 — Dr. GRPO Offline sobre Sufixo em 1x 8 GB** *(desenho pendente — `[Depende de patch]`)* | `suffix_logprobs_interface` + `lib/dory2_grpo.py` + recarga/merge de política | 1 iteração completa (`rollout -> build-batch -> state cache -> old_logprobs -> update -> merge -> eval`) cabe em `< 6,5 GiB` VRAM e `< 20 GiB` RAM, respeitando o contrato de transição acima | `pass@1` e `completion_tokens_per_pass` pareados via `scripts.dory2_report` (`len_alpha=0.1` vs `0.0`) |
| **G4 — Full-Model QLoRA NF4 (condicional)** | Patch Opção B (somente se G2/G3 saturarem por falta de adaptação em `14..37`) | 20 passos com `K=2`, `T=1024`, `checkpoint_group_size=1` em `< 7,2 GiB` VRAM sem NaN em GDP | Comparar ganho real em `val_loss`/`pass@1` vs. Opção A (Sufixo-LoRA) para justificar a complexidade |

---

> **Complemento de treino, pós-treino e RL:** veja o roteiro da frota em [`docs/dory2/README.md`](README.md) e a análise aprofundada de modelo completo (`layers[0:52]`), FSDP2 `CPUOffloadPolicy`, QLoRA NF4, NeMo RL e tráfego LAN 1 Gbps em [`docs/dory2/8gb-training.md`](8gb-training.md).
