# Dory2 fit: inferência local em 8 GB VRAM

`dory2_fit` planeja e, opcionalmente, verifica a menor configuração de offload
`-ngl` que executa Dory2.0-4B localmente em uma GPU de 8 GB. O caminho suportado
é **llama.cpp CUDA + GGUF BF16 local**, sem depender de vLLM/NVFP4. Vulkan é um
caminho explícito/experimental via `--llama-gpu-backend vulkan`, pendente de
validação no fork draft de Dory2.

O modo padrão é **print-only**: ele somente imprime o plano e os comandos. Nada
é executado sem a opção explícita `--execute`.

## Pins e arquivo de modelo

- GGUF: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`
  - revisão `a08b6fd522cfca5b2a5d63cb075073da944125c9`
  - arquivo `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`
- Configuração BF16: revisão `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`
- llama.cpp: `shan18/llama.cpp`, branch `nemotron-academia`,
  commit `c7a2009584dce855eb7dece379010e89f1ceb521`

## Conta de memória usada no planejamento

Os números vêm da pesquisa em `docs/dory2/8gb.md`:

- 52 camadas físicas: 14 de entrada + 24 recorrentes + 14 de saída.
- GGUF BF16: 8.243.634.912 B, aproximadamente **7,68 GiB**.
- Em `kv_mode=last_loop`, há apenas **6 slots de atenção completa**.
- KV FP16 em contexto 4096: aproximadamente **0,09 GiB** (96 MiB).
- Estados GDP+Conv não crescem com o contexto, mas permanecem por loop:
  no `llama.cpp` (`conv_state` em `GGML_TYPE_F32`), ocupam aproximadamente
  **0,879 MiB por camada GDP virtual por sequência**.
- Em K=2 há 34 camadas GDP virtuais: aproximadamente **29,9 MiB/seq**.
- O gargalo de 8 GB não é o KV cache; é o peso BF16 de cerca de 7,67 GiB.

A estimativa exibida pelo plano é conservadora e serve para triagem. Ela não
substitui a medição real de `--execute`.

## Perfis

Use `python -m scripts.dory2_budget` (`docs/dory2/budget.md`) para triagem analítica offline antes de rodar `--execute` na bancada (veja também `docs/dory2/8gb.md` e `docs/dory2/suffix.md`).

| Perfil | Alvo (8 GB VRAM presumida) | Escada padrão de `-ngl` |
|---|---|---|
| `8gb_balanced` | GPU 8 GB com pelo menos 24 GB RAM | `28,24,20,16,12,8,0` |
| `8gb_safe` | maior margem de VRAM | `20,16,12,8,0` |
| `8gb_rtx4060` | RTX 4060 `sm_89`, 8 GB VRAM (presumida), **32 GB RAM** (`rtx4060-32gb`) | `28,24,20,16,12,8,0` |
| `8gb_rtx2060s` | RTX 2060 SUPER `sm_75` (Turing), 8 GB VRAM, orçamento conservador de **8 GB RAM**; somente GGUF/CUDA com offload parcial, sem fallback CPU-only | `20,16,12,8` |
| `8gb_rtx5060ti` | RTX 5060 Ti `sm_120`, 8 GB VRAM (presumida), **24 GB RAM** (`rtx5060ti-24gb`) | `32,28,24,20,16,12,8,0` |
| `cpu_only` | validação de contrato sem usar VRAM | `0` |

A escada pode ser substituída por `--ngl-ladder`, por exemplo:

```bash
python3 -m scripts.dory2_fit --ngl-ladder 28,20,12,0
```

Os valores precisam ser inteiros de 0 a 53 (`52` camadas físicas + `1` unidade
para `lm_head`, convenção `llama.cpp`) e estritamente decrescentes. Somente
`-ngl` muda entre tentativas. Permanecem fixos `model_path`, `loops`, `kv_mode`,
`ctx_size`, `parallel=1`, `max_tokens`, `seed` e `alias`.

## Política estrita de fallback

A redução de `-ngl` acontece **somente** quando a falha tem evidência explícita
de OOM CUDA/GGML/VRAM, por exemplo:

- `out of memory`
- `cudaMalloc failed`
- `failed to allocate`
- falha de alocação em `GGML_CUDA`

Os seguintes casos são `contract_error` e abortam imediatamente, sem fallback:

- GGUF inexistente;
- binário `llama-server` inexistente;
- porta ocupada;
- flag inválida ou saída de processo sem evidência de OOM;
- alias `dory` ausente em `/v1/models`;
- resposta inválida/vazia ou erro HTTP de contrato;
- timeout sem evidência textual de OOM.

## Uso

Print-only, formato humano:

```bash
python3 -m scripts.dory2_fit \
  --profile 8gb_rtx4060 \
  --model-path ./NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

Print-only em JSON e com manifesto:

```bash
python3 -m scripts.dory2_fit \
  --profile 8gb_rtx5060ti \
  --json \
  --manifest fit-manifest.json
```

RTX 2060 SUPER em laboratório (`sm_75`), somente GGUF/llama.cpp CUDA com offload parcial:

```bash
python3 -m scripts.dory2_fit \
  --profile 8gb_rtx2060s \
  --model-path ./NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

Caminho Vulkan explícito/experimental (ex.: AMD RX 7600), print-only:

```bash
python3 -m scripts.dory2_fit \
  --profile 8gb_safe \
  --llama-gpu-backend vulkan \
  --model-path ./NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

Execução local explícita:

```bash
python3 -m scripts.dory2_fit \
  --profile 8gb_rtx4060 \
  --model-path ./NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  --execute \
  --startup-timeout 180 \
  --request-timeout 120 \
  --attempt-timeout 300 \
  --manifest fit-result.json
```

`--server` substitui somente o executável gerado pelo builder, na mesma convenção
de `scripts/dory2_matrix.py`:

```bash
python3 -m scripts.dory2_fit --server /caminho/llama-server --execute
```

Em `--execute`, cada candidato é isolado em um processo filho criado pela
tentativa. A ferramenta testa a disponibilidade da porta por probe, define `CUDA_VISIBLE_DEVICES` no caminho CUDA ou `GGML_VK_VISIBLE_DEVICES` no caminho Vulkan (sem variável CUDA nem sonda NVIDIA padrão em Vulkan),
ajusta `LD_LIBRARY_PATH`, aguarda o alias `dory` em `/v1/models`, faz uma única
requisição válida e então encerra somente esse filho com `terminate -> wait ->
kill` se necessário. Processos externos não são inspecionados nem encerrados.

## Manifesto

O JSON contém:

- `schema_version`, `git_sha`, `pins`, `profile`, `hardware_budget`;
- `plan`, com todos os comandos e estimativas estáticas;
- `attempts`, com `ngl`, status, classe de erro, readiness, probe e picos;
- `selected`, com a configuração vencedora e comando pronto;
- `limitations`.

## Limitações

- vLLM NVFP4 **não** é caminho suportado em Turing `sm_75` (ex.: RTX 2060 SUPER):
  o checkpoint Dory2 usa ativações BF16 e o caminho operacional exige SM80+; no
  laboratório use GGUF/llama.cpp CUDA com offload parcial.
- O binário llama.cpp precisa já existir e ter sido compilado com o backend
  selecionado e suporte à arquitetura alvo; `dory2_fit` não compila o backend.
- Vulkan permanece explícito/experimental porque o suporte Dory2 do fork ainda é
  draft/pendente; não há promessa de suporte Vulkan nativo validado.
- Pico de GPU em CUDA depende de `nvidia-smi`; sem ele, `gpu_peak_mib` fica
  `null` e a limitação é registrada. Em Vulkan a sonda NVIDIA padrão é desligada
  de propósito, então `gpu_peak_mib` também fica `null` salvo sampler customizado.
- Pico de RAM usa `/proc/<pid>/status` (`VmHWM`, com fallback para `VmRSS`);
  fora de Linux/proc, `ram_peak_mib` fica `null`.
- A sondagem usa uma requisição curta. Ela confirma contrato e cabimento básico,
  mas não mede throughput nem garante cabimento em contextos maiores.
- `cpu_only` valida contrato e fallback operacional, mas não é uma meta de
  desempenho para um GGUF BF16 de 7,68 GiB.
