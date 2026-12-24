# Dory2.0-4B — Calculadora offline de orçamento de memória (`dory2_budget`)

Ferramenta **analítica e offline** para estimar VRAM/RAM nos PCs da lan house com **8 GiB de VRAM presumida**:

- **RTX 5060 Ti**: 8 GiB VRAM (presumida) + **24 GiB RAM** (`rtx5060ti-24gb`)
- **RTX 4060**: 8 GiB VRAM (presumida) + **32 GiB RAM** (`rtx4060-32gb`)

Integra-se ao fluxo do Lote 3 com a pesquisa (`docs/dory2/8gb.md`), o fit de escada `-ngl` do `llama.cpp` (`docs/dory2/fit.md`) e o treino suffix-only LoRA (`docs/dory2/suffix.md`).

A calculadora **não baixa pesos, não executa modelo, não mede GPU e não controla PCs**. Toda saída é uma
estimativa analítica/limite inferior com margens explícitas de overhead e folga de sistema operacional.

## Fontes fixadas

- Checkpoint/config: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`
- Índice de pesos: `model.safetensors.index.json`, `total_size = 8.232.405.632 bytes` (**7,67 GiB**)
- Implementação de referência: `NVIDIA-NeMo/Automodel@5ce6040c0b56a48999b97042c4f4cc0f5de63b41`

Constantes conferidas: 52 camadas (`14` entrada + `24` recorrentes + `14` saída), `hidden_size=3072`,
`intermediate_size=12288`, `vocab_size=131072`, 6 camadas `full_attention`, 23 `linear_attention` (GDP) e
23 `mlp`. A decomposição analítica de pesos BF16 fecha exatamente com os 8.232.405.632 bytes do índice.

## Uso

```bash
# presets por máquina/fase
python -m scripts.dory2_budget list-presets
python -m scripts.dory2_budget preset infer-rtx4060-32gb-k2-f16
python -m scripts.dory2_budget preset train-rtx5060ti-24gb-block-offload-hypothesis

# JSON reproduzível
python -m scripts.dory2_budget --json preset infer-rtx4060-32gb-k4last-q8

# inferência customizada: K=4, ctx 4096, KV q8_0, 24 camadas na GPU
python -m scripts.dory2_budget inference \
  --machine rtx4060-32gb --loops 4 --ctx 4096 --kv-mode last_loop \
  --cache-type q8_0 --ngl 24

# hipótese de treino com offload por bloco e quantização NÃO suportada
python -m scripts.dory2_budget training \
  --machine rtx5060ti-24gb --loops 2 --max-seq-len 1024 --micro-batch-size 1 \
  --checkpoint-group-size 4 --base-precision hypothetical_int4 \
  --base-offload-ratio 0.9 --optimizer-offload-ratio 0.9
```

## Inferência GGUF com offload parcial

Componentes separados:

1. camadas decoder na GPU vs. RAM host, usando a decomposição BF16 exata por tipo de camada;
2. KV cache das 6 camadas `full_attention`:
   `slots * ctx * sequências * 2 * 8 kv_heads * 128 head_dim * bytes_do_cache`;
3. estado recorrente GDP FP32 das camadas `linear_attention`:
   `slots * sequências * 96 value_heads * 64 key_dim * 32 value_dim * 4`;
4. histórico causal da convolução GDP em FP32 (`GGML_TYPE_F32` em `shan18/llama.cpp@c7a20095`, `src/llama-model.cpp:3528-3529`);
5. buffer de computação, overhead CUDA/ggml e folga de SO/GPU;
6. overhead de processo host, folga de RAM e metadados/alinhamento GGUF.

`per_loop` multiplica os slots recorrentes de atenção completa por `K`; `last_loop` compartilha apenas o KV de atenção completa entre loops, mantendo os estados GDP e histórico de convolução por loop (`src/models/dory2.cpp:75`). No offload parcial `-ngl` (`0..53`), a calculadora segue `i_gpu_start = max(53 - n_gpu_layers, 0)` (`src/llama-model.cpp:1926-1952`): `lm_head` (`dev_output`) consome a unidade `+1` (GPU por padrão quando `n_gpu_layers >= 1`) e `tok_embd` (`dev_input`) fica em CPU por padrão. Os tipos `q8_0` e `q4_0` usam o packing ggml por bloco (`34/32` e `18/32` bytes por elemento), sem allocator extra.

O placement de `embedding`, `lm_head` e módulos de loop no `llama.cpp` é uma **hipótese configurável**, não um
fato medido. A RAM host não duplica automaticamente o arquivo mmapado; page cache e comportamento do driver ficam
nos gaps desconhecidos.

## Treino / pós-treino SFT LoRA

Componentes separados:

- pesos base na precisão escolhida, com fração explícita de offload host;
- adapters LoRA, gradientes e estados Adam FP32 (`m`/`v`);
- ativações por `num_loops`, `max_seq_len`, `micro_batch_size` e `checkpoint_group_size`;
- logits FP32: `micro_batch_size * max_seq_len * 131072 * 4` bytes;
- fragmentação/temporários CUDA, overhead runtime e folgas de SO/GPU/RAM.

`bf16` é o caminho real documentado. `hypothetical_int8` e `hypothetical_int4` são apenas hipóteses de compressão:
o guard existente continua rejeitando quantização 4-bit e **não foi alterado**. Offload por bloco exigiria FSDP2 +
`DeviceMesh` + meta-init antes da carga dos pesos e permanece não implementado.

## Interpretação obrigatória

Os únicos vereditos possíveis são:

- `infeasible_lower_bound`: mesmo o limite inferior mais margens configuradas já excede VRAM ou RAM;
- `unverified_hypothesis_requires_gpu_measurement`: a hipótese cabe no papel, mas precisa de medição real.

A calculadora **nunca marca treino como `viable`**. Mesmo quando uma hipótese de offload/quantização cabe no
papel, faltam medir kernels CUDA `fla`, alocador PyTorch/CUDA, temporários de backward, estado FSDP2 e placement
real de tensores. Para decisões operacionais, trate a saída como triagem quantitativa antes de qualquer medição
supervisionada em GPU.
