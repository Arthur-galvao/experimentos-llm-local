# Dory2.0-4B — Setup e Serve Local (`dory2_serve`)

Módulo `lib/dory2_serve.py` e CLI `python -m scripts.dory2_serve` para gerar (modo somente imprimir, padrão) ou executar (`--execute`) os comandos oficiais de compilação/instalação e servidor local OpenAI-compatível do **NVIDIA-Nemotron-Labs-Dory2.0-4B** sem cliente HTTP e sem baixar pesos automaticamente.

## Pins oficiais verificados

Consulte todos os pins em JSON com `python -m scripts.dory2_serve --action pins`.

| Componente | Fonte oficial | Pin verificado |
|---|---|---|
| Modelo BF16 | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` |
| Modelo GGUF BF16 | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`) | `a08b6fd522cfca5b2a5d63cb075073da944125c9` |
| Modelo NVFP4 | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | `f022d0a377748caa0442ee6b008d2b7f1113a7d2` |
| `llama.cpp` CUDA/Vulkan | `https://github.com/shan18/llama.cpp.git` (`nemotron-academia`, PR `#32766`, ainda draft) | `c7a2009584dce855eb7dece379010e89f1ceb521` (`HF_UI_VERSION=b12110`) |
| `vLLM` Dory2 | `https://github.com/fladhak/vllm.git` (`dory2-rebase-20261103`, PR `#69214`) | `ff70447f1857821d232112f52091037130156fb5` (wheel `0b5a44fe08c86883a71223ec2920865ca5c1a227`) |

## Perfil 8 GB VRAM + 32 GB RAM (RTX 4060 / 5060 Ti)

- **Arquitetura**: `Dory2ForCausalLM` (`model_type="dory2"`), 52 camadas (14 entrada + 24 recorrentes + 14 saída), `K=1..4`, contexto validado até 256K.
- **llama.cpp CUDA (recomendado para 8 GB VRAM NVIDIA)**: o GGUF BF16 tem ~8 GB, portanto `-ngl 999` estoura 8 GB de VRAM. O padrão do CLI usa offload parcial configurável (`--ngl 28`) e contexto reduzido (`--ctx-size 4096`), mantendo o restante nos 32 GB de RAM. Para `K=3` ou `K=4`, prefira `--kv-mode last_loop` para manter o KV cache no tamanho de 1 loop.
- **llama.cpp Vulkan (explícito/experimental)**: `--llama-gpu-backend vulkan` configura `-DGGML_CUDA=OFF -DGGML_VULKAN=ON`, usa `build-vulkan` por padrão e seleciona dispositivo em fit por `GGML_VK_VISIBLE_DEVICES`, sem `CUDA_VISIBLE_DEVICES` nem sonda NVIDIA no caminho AMD. Como o suporte Dory2 do fork vem de PR draft (`#32766`), não há promessa de suporte Vulkan nativo validado; trate como caminho a validar em hardware real.
- **vLLM Dory2**: suporta `K=1..4`, `per_loop`/`last_loop` e self-speculative decoding (`--loop-draft`). Em GPUs de 8 GB, o checkpoint BF16 (~8 GB só de pesos) tende a dar OOM no vLLM; em Blackwell (ex.: RTX 5060 Ti) é possível testar `--model-variant nvfp4` (~3,5 GB).

## Exemplos de uso

### 1. Setup (somente imprimir ou `--execute`)

```bash
# llama.cpp CUDA (ex.: RTX 4060 -> --cuda-arch 89; RTX 5060 Ti -> --cuda-arch 120)
python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89

# llama.cpp Vulkan experimental (ex.: AMD RX 7600); build padrão: build-vulkan
python -m scripts.dory2_serve --action setup --backend llama --llama-gpu-backend vulkan

# vLLM oficial Dory2 (reutilizando kernels CUDA precompilados)
python -m scripts.dory2_serve --action setup --backend vllm
```

### 2. Serve local (alias padrão `dory`)

```bash
# llama.cpp CUDA com offload parcial para 8 GB VRAM, K=2, last_loop
python -m scripts.dory2_serve \
  --backend llama --loops 2 --kv-mode last_loop --port 8080 \
  --ngl 28 --ctx-size 4096

# llama.cpp Vulkan experimental com offload parcial (build-vulkan por padrão)
python -m scripts.dory2_serve \
  --backend llama --llama-gpu-backend vulkan --loops 2 --kv-mode last_loop \
  --port 8080 --ngl 20 --ctx-size 4096

# vLLM oficial Dory2 com K=4, per_loop e loop_draft (draft_loops=1)
python -m scripts.dory2_serve \
  --backend vllm --loops 4 --kv-mode per_loop --loop-draft --port 8000 \
  --model-variant nvfp4 --ctx-size 8192
```

Adicione `--execute` para rodar o comando gerado localmente ou `--json` para integração automatizada.

## Restrições validadas

- `loops` restrito a `1, 2, 3, 4`; `kv_mode` restrito a `per_loop` ou `last_loop`.
- `loop_draft` é rejeitado no backend `llama` e, no `vllm`, exige `1 <= draft_loops < loops` (logo `loops >= 2`) e `1 <= num_speculative_tokens <= 16`.
- `ctx_size` em `256..262144`, `port` em `1..65535`, `n_gpu_layers` em `0..999`, `ubatch_size <= batch_size`.
- `--llama-gpu-backend` restrito a `cuda` (padrão preservado) ou `vulkan`; `--cuda-arch` só é válido com CUDA.
- Não inclui cliente HTTP e não executa nem valida inferência em GPU nesta VM (testes são 100% CPU).
