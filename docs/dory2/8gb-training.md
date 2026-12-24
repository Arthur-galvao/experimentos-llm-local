# Dory2.0-4B — Treino, pós-treino e RL em PCs de 8 GB VRAM

Revisão estática profunda, sem execução de testes, sem download de pesos e sem controle de PCs. Os números de memória/tráfego são **estimativas analíticas conservadoras**, não medições. Complementa [`docs/dory2/8gb.md`](8gb.md) (inferência, arquitetura e blueprint P0) e os módulos do Lote 3 já integrados na `main` (`06ed6c7`): [`budget.md`](budget.md), [`fit.md`](fit.md) e [`suffix.md`](suffix.md) (SFT **suffix-only LoRA** em 2 fases para 1 GPU 8 GB).

## 1. Alvo e pins

| Item | Valor verificado |
|---|---|
| Hardware A (`PC-03`, `PC-04`) | RTX 4060, 8 GB VRAM presumida, **32 GB RAM**, `sm_89` — **workers iniciais ativos; preferidos para cargas pesadas de RAM** |
| Hardware B (`PC-01`) | RTX 5060 Ti, 8 GB VRAM presumida, **24 GB RAM**, `sm_120` — **worker inicial ativo** |
| Demais aliases da frota | `PC-02` (RTX 5060 Ti, 24 GB RAM) em espera (`offline`, 0 shards); `PC-06` apenas controlador local (fora de workloads); **`PC-05` excluído** do inventário e de qualquer experimento (ver [`README.md`](README.md)) |
| Checkpoint BF16 | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) @ `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be` |
| Checkpoint NVFP4 serving | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/tree/f022d0a377748caa0442ee6b008d2b7f1113a7d2) @ `f022d0a377748caa0442ee6b008d2b7f1113a7d2` |
| GGUF BF16 | [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) @ `a08b6fd522cfca5b2a5d63cb075073da944125c9`; arquivo único 8.243.634.912 B = **7,68 GiB** |
| Tamanho BF16 safetensors | 8.232.405.632 B = **7,67 GiB**, conforme [`model.safetensors.index.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/raw/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/model.safetensors.index.json) |
| Config | vocab 131.072, hidden 3.072, intermediate 12.288, 52 camadas = 14 entrada + 24 recorrentes + 14 saída, `K=1..4`, embeddings desacoplados ([`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/raw/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/config.json)) |
| NeMo Automodel | `main` pinado em `5ce6040c0b56a48999b97042c4f4cc0f5de63b41` |
| PR upstream Dory2 | [NVIDIA-NeMo/Automodel#5448](https://github.com/NVIDIA-NeMo/Automodel/pull/5448), merge commit `460a256ed6ff4a03834621d2a88ccd42ae55c985` |
| NeMo RL | `main` pinado em `1a007c23139f15ce98f6e39ab6fabf5a783031ca` |
| PyTorch usado como referência FSDP2 | `main` pinado em `9361c9a2557d638bff598c23c0268984af38cca4` |

A contagem de camadas do checkpoint é 6 `full_attention`, 23 `linear_attention` (GDP) e 23 `mlp`, conforme `layer_types` do `config.json` HF. O `config.json` do HF confirma as dimensões e os blocos. O índice safetensors confirma o total de bytes sem necessidade de baixar pesos.

Distribuição de pesos derivada das dimensões públicas e validada pela identidade `total_size/2 = 4.116.202.816` parâmetros BF16:

| região | parâmetros BF16 | bytes/GiB |
|---|---:|---:|
| embeddings + `lm_head` | 805.306.368 | 1.610.612.736 B = **1,50 GiB** |
| estado global fora das 52 camadas (`loop_conditioner`, `loop_seam`, `state_update`, normas) | 12.804.608 | **0,024 GiB** |
| bloco recorrente físico `layers.14-37` (11 GDP + 3 atenção + 10 MLP + `loop_conditioning`) | 1.528.476.736 | 3.056.953.472 B = **2,85 GiB** *(~2,81 GiB de mixers/normas + ~0,04 GiB de `loop_conditioning`)* |
| root FSDP mínimo sem camadas root-owned | 818.110.976 | **1,52 GiB** |
| root FSDP com `fsdp_root_layers=14-37` | 2.346.587.712 | 4.693.175.424 B = **4,37 GiB** |

Esse detalhe importa: deixar o bloco recorrente no root reduz reagregações e tráfego, mas consome ~4,37 GiB de VRAM antes de ativações/CE/CUDA; retirá-lo do root reduz resident set, porém pode reagregar até ~2,85 GiB por passagem recorrente. Em LoRA, as tabelas `embed_tokens`/`lm_head` estão congeladas; o parallelizer só separa tabelas desacopladas quando algum parâmetro delas é treinável ([`distributed/parallelizer.py` L275-L300](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/parallelizer.py#L275-L300)), portanto no caso LoRA elas permanecem no root.

## 2. O que já existe no repo local (base `origin/main` `06ed6c7`)

> **Caminho P0 operacional em 1 GPU 8 GB (`main` `06ed6c7`):** a base atual já integra a calculadora analítica (`scripts.dory2_budget`, [`budget.md`](budget.md)), o planejador/verificador de escada `-ngl` (`scripts.dory2_fit`, [`fit.md`](fit.md)) e o pipeline **SFT suffix-only LoRA em 2 fases** (`scripts.dory2_suffix`, `lib/dory2_suffix.py`, [`suffix.md`](suffix.md)). O caminho suffix-only congela o prefixo (`0:38`) com cache SSD v2 (`dory2.suffix-cache.v2`), treina LoRA em `layers[38:52]` (**pesos LoRA em FP32, compute BF16**, CE em chunks FP32) e oferece perfis `rtx5060ti-24gb` (24 GB RAM) e `rtx4060-32gb` (32 GB RAM); os Gates **G2** (medição local SFT) e **G3** (Dr. GRPO offline sobre sufixo) seguem pendentes.
>
> As lacunas abaixo referem-se à base `06ed6c7` no caminho de **modelo completo (`layers[0:52]`)** em `lib/dory2_train.py` e no loop GRPO full-model em `lib/dory2_grpo.py`.

### 2.1 SFT LoRA full-model local (`dory2_train`)

Arquivos: [`lib/dory2_train.py`](../../lib/dory2_train.py), [`scripts/dory2_train.py`](../../scripts/dory2_train.py), [`train.md`](train.md).

Na base `06ed6c7`, o pipeline full-model local já possui:

- pins do modelo, HF revision e Automodel (`DORY2_MODEL_ID`, `DORY2_HF_REVISION`, `NEMO_AUTOMODEL_REVISION`);
- presets LoRA e validação explícita de que `--quantization` só aceita `none`;
- estimador analítico de VRAM (`estimate_lora_trainable_params` / estimador de memória) e template YAML de referência;
- loader real via `NeMoAutoModelForCausalLM.from_pretrained` e loop SFT com `labels`, `num_loops`, microbatch e acúmulo;
- CLI com `--num-loops`, `--use-loop-schedule`, `--max-seq-len`, `--lora-r`, `--micro-batch-size`, `--grad-accum`, `--checkpoint-group-size`, `--checkpoint-free-layers`, `--backend-linear`, `--backend-gdp`, `--vram-gb`, `--export-nemo-yaml` e `--dry-run`.

Lacunas estáticas importantes na base `06ed6c7`:

1. **Não existe flag de offload de CPU no CLI nem no template** (`scripts/dory2_train.py` não aceita `--cpu-offload`). A integração FSDP2/offload ainda é um patch pendente.
2. O loop full-model passa `labels` ao modelo e consome `output.loss`; portanto **não usa** `ChunkedCrossEntropy` nem `FusedLinearCrossEntropy` (diferente de `lib/dory2_suffix.py`, que já implementa `torch_chunked_cross_entropy` para o sufixo).
3. O template YAML exportado usa `MaskedCrossEntropy`, que materializa logits completos.
4. O matcher upstream atual torna `target_modules` e `exclude_modules` mutuamente exclusivos. Na base `06ed6c7`, o preset local envia ambos (`target_modules` explícitos + `exclude_modules=("lm_head","embed_tokens")`), o que tende a falhar com o `ModuleMatcher` do Automodel atual. Como os alvos explícitos já não incluem head/embedding, a correção é deixar `exclude_modules` vazio.
5. `up_proj`/`down_proj` simples também casam com `loop_conditioning.up_proj/down_proj` pelo matching de sufixo. Para restringir ao mixer, usar alvos como `mixer.up_proj` e `mixer.down_proj`.
6. Na base `06ed6c7`, `estimate_lora_trainable_params` usa 22 GDP/24 MLP, mas o `layer_types` do checkpoint tem 23 GDP/23 MLP (como já adotado em `lib/dory2_budget.py`). O erro é pequeno (+2.048 parâmetros por rank no conjunto core), mas deve ser corrigido antes de usar o estimador de `dory2_train` como contrato de memória.

### 2.2 Rollout, RFT e GRPO local

Arquivos: [`lib/dory2_rollout.py`](../../lib/dory2_rollout.py), [`lib/dory2_grpo.py`](../../lib/dory2_grpo.py), [`scripts/dory2_rollout.py`](../../scripts/dory2_rollout.py), [`scripts/dory2_grpo.py`](../../scripts/dory2_grpo.py), [`rollout.md`](rollout.md), [`grpo.md`](grpo.md).

Já implementado na base `06ed6c7`:

- `VALID_LOOPS=(1,2,3,4)`, `VALID_KV_MODES=("per_loop","last_loop")` e endpoint OpenAI-compatível em `lib/dory2_rollout.py`;
- verificação sandbox (`verify_rollout`), exportação SFT/RFT somente de rollouts aprovados/não truncados/canonicalizados, sharding determinístico `i % num_shards == shard_index` e resume com validação de integridade em `run_rollouts`;
- reward GRPO com penalidade de comprimento/custo, vantagens de grupo sem divisão por desvio por padrão, construção de batch com `old_logprobs` opcionais (nunca inventados), `compute_old_logprobs`, `dr_grpo_loss` (ratio/clipping/KL opcional) e `dr_grpo_step` em `lib/dory2_grpo.py`;
- interface dedicada de logprobs no sufixo (`suffix_logprobs_interface` em `lib/dory2_suffix.py`), projetada para computar logprobs em chunks sobre `layers[38:52]` a partir do cache de prefixo congelado (base pendente para o Gate G3).

Limitação crítica de escala no caminho **full-model** (`lib/dory2_grpo.py`, separado de `suffix_logprobs_interface`): `sequence_logprobs` e `dr_grpo_step` materializam `logits [B,T,V]` e `log_softmax` completos. Para `V=131.072` e BF16, cada um dos dois tensores custa 0,25 MiB/token; `B=1,T=1024` já implica ~**0,50 GiB** antes de gradientes/workspace, e `T=2048` ~**1,0 GiB**, escalando linearmente com o tamanho do grupo `B`. `compute_old_logprobs` e uma referência KL adicionam passadas de forward mesmo que seus tensores sejam liberados. Sem uma variante chunked/fused de logprob por token (ou integração completa com `suffix_logprobs_interface` para o caminho suffix-only), ainda não há loop completo GRPO (Gate G3) integrado ao modelo 4B.

## 3. Fatos confirmados no Automodel upstream

Base: `https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/`.

Restrições de ambiente do pin: Python `>=3.11` e torch `>=2.10.0` ([`pyproject.toml` L40](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/pyproject.toml#L40), [L84](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/pyproject.toml#L84)); `bitsandbytes` aparece no extra `cuda_source` ([L133-L135](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/pyproject.toml#L133-L135)); cut-cross-entropy é pinado em `apple/ml-cross-entropy@87a86aba72cfd2f0d8abecaf81c13c4528ea07d8` e Liger em `linkedin/Liger-Kernel@1f1a4b8d6a6c3c1ddb3573a46480c41cef25bde6` ([L416-L418](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/pyproject.toml#L416-L418)).

### 3.1 Recorrência, checkpointing e truncamento

1. **Nomes de parâmetros 1:1 com o checkpoint HF**: `dory2/model.py` diz explicitamente que o modelo carrega sem state-dict adapter ([L15-L42](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L15-L42)).
2. **Todos os loops são retropropagados**; não há truncamento de gradiente na recorrência Dory2 ([L19-L34](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L19-L34)).
3. O loop recorrente executa entrada, `num_loops` blocos recorrentes e saída ([L191-L208](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L191-L208)).
4. `checkpoint_group_size` agrupa camadas consecutivas de cada segmento; as últimas `checkpoint_free_layers` nunca são checkpointed e os demais grupos usam `torch.utils.checkpoint` ([L221-L258](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L221-L258)).
5. O modelo rejeita usar `checkpoint_group_size` junto com activation checkpointing por camada do trainer ([L172-L180](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L172-L180)); o parallelizer repete a mesma rejeição ([parallelization.py L235-L236](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L235-L236)).
6. `fsdp_root_layers` mantém camadas no root FSDP, que as agrega uma vez por passo e as mantém unsharded por forward/recompute/backward; com `loop_schedule` e `dp>1`, o bloco recorrente deve estar no root porque ranks podem sortear contagens diferentes ([parallelization.py L21-L25](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L21-L25), [L89-L106](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L89-L106)). A imposição só ocorre quando `dp>1` ([L233-L234](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L233-L234)). Em `dp=1` não é exigência; além disso, conforme a seção seguinte, o fluxo upstream nem aplica FSDP em world_size=1 sem patch.
7. **`truncation_depth` existe só no Dory1**. Dory1 documenta e implementa truncamento ([dory/model.py L33-L36](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory/model.py#L33-L36), [L1291-L1299](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory/model.py#L1291-L1299)); `truncation` não aparece em `dory2/model.py` e o construtor Dory2 só lista `loop_schedule`, checkpointing e `fsdp_root_layers` ([dory2/model.py L321-L330](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L321-L330)).

Consequência: `K` aumenta compute e ativações aproximadamente linearmente no bloco recorrente. Não há hoje uma opção upstream Dory2 de backprop só nos últimos loops; isso seria um patch de pesquisa, não uma configuração existente. Em `dp>1` **sem** `loop_schedule` (ou seja, `K` fixo por todas as execuções), o bloco recorrente não é obrigado a ficar root-owned; isso reduziria o piso de VRAM para o root mínimo (~1,52 GiB em LoRA), mas transformaria até ~2,85 GiB de pesos recorrentes em all-gathers repetidos por loop/passagem.

### 3.2 FSDP2 `CPUOffloadPolicy(pin_memory=True)`

Caminho exato e limitação decisiva:

0. **Em mundo de 1 rank, o Automodel não aplica `fully_shard`**. `_parallelize_fsdp2` desvia para `_apply_unsharded` quando `fsdp2_sharding_enabled` é falso ([`model_parallelizer.py` L102-L107](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/model_parallelizer.py#L102-L107)); a função retorna falso se `world_size==1` ou `device_mesh.size()==1` ([`fsdp2.py` L30-L46](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/fsdp2.py#L30-L46)). O caminho unsharded não recebe nem aplica `offload_policy` ([`model_parallelizer.py` L127-L203](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/model_parallelizer.py#L127-L203)). Logo **CPU offload upstream não liga automaticamente em 1 PC**; exige patch para forçar `fully_shard` single-rank ou um offload manual/meta-init customizado. As contas `dp=1` abaixo são, portanto, hipotéticas após esse patch.
1. YAML `distributed.offload_policy` vira `CPUOffloadPolicy(**op_raw)` em [`recipes/_dist_utils.py` L162-L179](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/recipes/_dist_utils.py#L162-L179).
2. `Dory2ModelParallelizer._apply` recebe e repassa `offload_policy` sem alteração ([`parallelization.py` L173-L266](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L173-L266)).
3. Cada camada não-root é sharded com `offload_policy=offload_policy` em [`parallelization.py` L316-L326](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L316-L326).
4. O modelo raiz também recebe `fully_shard(..., reshard_after_forward=False, offload_policy=offload_policy)` no parallelizer compartilhado ([`distributed/parallelizer.py` L521-L533](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/parallelizer.py#L521-L533)). Portanto o root é mantido gathered durante forward/backward, mas isso não elimina a cópia shardada host quando CPU offload está ativo.
5. PyTorch FSDP2 define que CPU offload cobre **parâmetros, gradientes e estados do otimizador**; shards são copiados H2D antes do all-gather, gradientes D2H no backward e o passo do otimizador roda em CPU ([PyTorch `_fsdp_api.py` L318-L342](https://github.com/pytorch/pytorch/blob/9361c9a2557d638bff598c23c0268984af38cca4/torch/distributed/fsdp/_fully_shard/_fsdp_api.py#L318-L342)). A implementação move shards para CPU e usa `pin_memory()` quando configurado ([`_fsdp_param.py` L255-L264](https://github.com/pytorch/pytorch/blob/9361c9a2557d638bff598c23c0268984af38cca4/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L255-L264), [L386-L393](https://github.com/pytorch/pytorch/blob/9361c9a2557d638bff598c23c0268984af38cca4/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L386-L393)).

Custo host estimado para LoRA BF16 em `dp=1` **somente se o patch single-rank forçar FSDP/offload**:

| Componente host | BF16 LoRA, `dp=1` |
|---|---:|
| pesos base pinados | **7,67 GiB** |
| LoRA r16 + gradiente + Adam FP32, planejamento | ~0,38 GiB |
| margem para dataset/runtime CUDA host | 1–3 GiB |
| total prático | **~9–12 GiB** |

Cabe em 24 GB e 32 GB, mas `pin_memory=True` remove essa memória do pool paginável. Não copiar o exemplo upstream que usa `dtype: float32`: isso dobraria os pesos pinados para ~15,33 GiB antes de gradientes/otimizador e deixaria o PC de 24 GB apertado ou inviável.

Tráfego PCIe estimado por microbatch com BF16 offload:

| cenário | H2D por microbatch |
|---|---:|
| forward + backward, sem recompute extra de pesos | ~**15,3 GiB** |
| forward + recompute checkpointed + backward, limite superior analítico | ~**23,0 GiB** |
| incremento se bloco recorrente não ficar root-owned e for reagregado por loop | ~+2,85 GiB por passagem recorrente agregada, ordem de grandeza |

Os 2–3× derivam de 7,67 GiB de pesos por agregação completa. O valor real depende de `reshard_after_forward`, do modo como o recompute dentro de `torch.utils.checkpoint` interage com os hooks FSDP e do root unit. A documentação upstream explicitamente fala em forward, recompute e backward, portanto 3× é o limite seguro de planejamento. Com root-owned recurrent block, o tráfego de pesos não deve escalar linearmente com `K`; sem root, pode escalar.

### 3.3 LoRA/PEFT e alvos compatíveis

`apply_lora_to_linear_modules` congela o modelo inteiro, casa módulos por nome e monkeypatcha `nn.Linear`/`transformer_engine.pytorch.Linear` selecionados ([lora.py L725-L844](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/_peft/lora.py#L725-L844)). O matcher casa nomes simples por segmentos finais e wildcards pelo nome completo ([module_matcher.py L76-L85](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/_peft/module_matcher.py#L76-L85)), mas rejeita `target_modules` junto com `exclude_modules` ([L143-L146](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/_peft/module_matcher.py#L143-L146)).

Camadas Dory2 relevantes ([`layers.py` L92-L116](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/layers.py#L92-L116), [L243-L328](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/layers.py#L243-L328)):

| módulo | tipo | recomendação |
|---|---|---|
| attention `q/k/v/o_proj` | `_make_linear` | bons alvos (`mixer.q_proj` etc.) |
| MLP `up/down_proj` | `_make_linear` | bons alvos, mas nomear `mixer.up/down_proj` |
| GDP `z/v/k/q/out_proj` | `_make_linear` | bons alvos |
| GDP `a_proj`, `b_proj` | `nn.Linear` pequenos, gates/controle | não incluir por padrão; risco numérico/estabilidade e pouco ganho |
| GDP `conv1d` | `nn.Conv1d` | não é alvo LoRA linear |
| `embed_tokens`, `lm_head` | embedding/head grandes | excluir por omissão; não usar `match_all_linear` |
| loop conditioning/seam/state update | lineares pequenos zero-init/controle | excluir por não usar nomes genéricos `up/down_proj` nem wildcard amplo |

`backend.linear="torch"` cria `nn.Linear`; qualquer valor diferente chama `initialize_linear_module` ([layers.py L742-L757](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/layers.py#L742-L757)). Para QLoRA/BnB e TP, usar `torch`: TP rejeita `linear!="torch"` ou `te_fp8/te_nvfp4` ([parallelization.py L169-L171](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/parallelization.py#L169-L171)).

Contagem LoRA para alvos core `attn q/k/v/o + GDP z/v/k/q/out + MLP up/down`, sem `a/b`:

| rank | parâmetros treináveis | adapter BF16 | planejamento weights+grad+Adam FP32 (~16 B/param) |
|---:|---:|---:|---:|
| 8 | 12.664.832 | 24,2 MiB | 0,189 GiB |
| 16 | 25.329.664 | 48,3 MiB | 0,377 GiB |
| 32 | 50.659.328 | 96,6 MiB | 0,755 GiB |

Se `up_proj/down_proj` genéricos também atingirem os adapters de loop conditioning, r16 sobe para ~29,38M parâmetros (~56,1 MiB de adapter). Isso pode até ser desejável cientificamente, mas deve ser decisão explícita, não colisão acidental de nomes.

### 3.4 Cross-entropy chunked/fused

Dory2 materializa logits e faz `.float()` antes da CE em [`model.py` L605-L616](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L605-L616). Para `B=1`:

| `T` | logits BF16 | cópia FP32 da CE | mínimo transitório BF16+FP32 |
|---:|---:|---:|---:|
| 512 | 0,125 GiB | 0,250 GiB | 0,375 GiB |
| 1024 | 0,250 GiB | 0,500 GiB | 0,750 GiB |
| 2048 | 0,500 GiB | 1,000 GiB | 1,500 GiB |

Esse mínimo exclui gradiente de logits, workspace softmax, fragmentação e o fato de `out.logits` permanecer referenciado. Logo CE densa é um dos maiores riscos de OOM depois dos pesos.

`ChunkedCrossEntropy` projeta a cabeça em chunks, não retém logits completos nem gradiente completo e mantém apenas um chunk de vocabulário vivo por vez ([chunked_ce.py L173-L180](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/loss/chunked_ce.py#L173-L180)); backward recomputa chunk a chunk ([L149-L170](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/loss/chunked_ce.py#L149-L170)). O default `chunk_len=512` ainda cria um chunk grande; para 8 GB preferir 64–128 quando configurável.

Compatibilidade Dory2: `train_ft.py` remove `labels` antes do forward ([train_ft.py L1346](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/recipes/llm/train_ft.py#L1346)) e, para `LinearCrossEntropy`, chama `logits_to_keep=1` + `output_hidden_states=True` ([L1436-L1445](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/recipes/llm/train_ft.py#L1436-L1445)), depois passa `hidden_states` e `lm_weight` para `calculate_loss` ([L1535-L1544](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/recipes/llm/train_ft.py#L1535-L1544)). Assim o erro de Dory2 `labels` + `logits_to_keep` não se aplica nesse caminho. `Dory2ForCausalLM` usa `LMHead` bias-free ([model.py L393](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L393)), forma aceita pelo validador quando não há transformações externas ([chunked_ce.py L211-L245](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/loss/chunked_ce.py#L211-L245)).

`FusedLinearCrossEntropy` upstream usa **cut-cross-entropy**, não Liger. `impl="cce"` nunca materializa logits e memória fica aproximadamente plana em sequência, mas é mais lenta; `torch_compile` cresce como `tokens×vocab` ([linear_ce.py L148-L152](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/loss/linear_ce.py#L148-L152)). O kernel `cce` exige hidden/weight BF16 ou FP16 ([L208-L219](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/loss/linear_ce.py#L208-L219)). Liger existe como patch genérico de modelo em Automodel, mas não há hook Dory2 específico; portanto Liger fused-linear-CE é pesquisa, enquanto chunked/CCE são o caminho upstream real.

### 3.5 BitsAndBytes/NF4, TE FP8 e NVFP4

**Por que QLoRA falha hoje:**

1. O streaming BnB evita materializar o BF16 completo, com pico aproximado de pesos quantizados acumulados + um tensor BF16 ([model_init.py L795-L801](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/_transformers/model_init.py#L795-L801)).
2. Mas `_streaming_bnb_supported` rejeita classes que herdam `HFCheckpointingMixin` porque implementações custom podem fundir/renomear chaves ([L946-L979](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/_transformers/model_init.py#L946-L979)). `Dory2ForCausalLM` herda `HFCheckpointingMixin` ([model.py L314](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L314)).
3. Quando há implementação custom e `quantization_config`, o inicializador cai no loader HF porque construtores custom não fazem load+quantize atomicamente ([model_init.py L1319-L1331](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/_transformers/model_init.py#L1319-L1331)). Dory2 não existe no `AutoModelForCausalLM` upstream do HF, então a rota falha.
4. A ironia é que Dory2 declara nomes 1:1 com o checkpoint e não precisa de adapter ([model.py L41](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/dory2/model.py#L41)). O bloqueio é conservador, não estrutural.

Patch mínimo NF4 proposto, sem implementar aqui:

1. Em `_streaming_bnb_supported`, permitir explicitamente `Dory2ForCausalLM` após verificar `model_type=="dory2"` e/ou ausência de `state_dict_adapter` efetivo.
2. Em `_init_model_bnb_streaming`, instanciar a classe custom resolvida (`Dory2ForCausalLM`) sob meta-device, em vez de chamar o parent HF `AutoModelForCausalLM.from_config` (o método renomeia `NeMoAutoModelForCausalLM` e delega ao `from_config` do HF em [`auto_model.py` L377-L384](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/_transformers/auto_model.py#L377-L384)).
3. Rodar `replace_with_bnb_linear` somente nos lineares densos elegíveis e streamar shard a shard como já faz `_stream_load_bnb_weights` ([L1031-L1044](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/_transformers/model_init.py#L1031-L1044)).
4. Skip list recomendada: `embed_tokens`, `lm_head`, `loop_conditioner`, `loop_seam`, `state_update`, `loop_conditioning`, `mixer.a_proj`, `mixer.b_proj`, `mixer.conv1d`. `conv1d` já não é `nn.Linear`, mas mantê-lo explícito documenta a intenção. Quantizar attention `q/k/v/o`, GDP `z/v/k/q/out` e MLP `up/down`. Em `transformers==5.22.2`, padrões de skip casam início com fronteira de módulo ou sufixo ([`quantizers_utils.py` L26-L37](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/quantizers/quantizers_utils.py#L26-L37)) e a substituição itera `named_modules` ([`bitsandbytes.py` L162-L236](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/integrations/bitsandbytes.py#L162-L236)), portanto esses sufixos são suficientes.
5. Aplicar LoRA depois da quantização. O LoRA upstream preserva `orig_linear.forward` quando encontra `bitsandbytes.functional.QuantState` ([lora.py L641-L650](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/_peft/lora.py#L641-L650)).
6. Usar `backend.linear="torch"`, `lora_dtype=bf16` e targets `mixer.*` explícitos.

Footprint NF4 estimado com a skip list acima e block size típico de 64: exatamente 3.117.416.448 parâmetros densos elegíveis viram ~**1,45 GiB** de pesos empacotados; embeddings+head BF16 custam **1,50 GiB**; demais controles/loops/normas/conv/a-b não quantizados somam 193.480.000 parâmetros BF16 ≈**0,36 GiB**; escalas/metadados custam ~**0,05 GiB** com double-quant ou ~**0,18 GiB** sem double-quant. Total persistente estimado: **~3,36–3,49 GiB**. O checkpoint oficial NVFP4/misto é menor (3,26 GiB) porque usa formatos mistos por matriz, incluindo `lm_head` MXFP8, mas esse artefacto é de serving.

**NVFP4 oficial é inferência, não treino.** O [`config.json` NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/raw/f022d0a377748caa0442ee6b008d2b7f1113a7d2/config.json) declara `per_tensor_quantization.recipe="searched-3p5gb"`, ativações BF16 e `execution="requires_per_matrix_serving_qualification"`; o [`quantization_allocation.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/raw/f022d0a377748caa0442ee6b008d2b7f1113a7d2/quantization_allocation.json) mistura NVFP4, MXFP8 e BF16 por matriz. O [`model.safetensors.index.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/raw/f022d0a377748caa0442ee6b008d2b7f1113a7d2/model.safetensors.index.json) declara 3.499.500.992 B = **3,26 GiB**. Não há evidência de backward/treino nesse artefacto.

**TE FP8/NVFP4:**

- `te_fp8` é autocast/compute recipe e não comprime pesos persistentes; exige pelo menos um backend TE ([common/utils.py L1064-L1070](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/common/utils.py#L1064-L1070)). TorchAO FP8 rejeita abaixo de SM89 sem emulação ([fp8.py L309-L315](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/quantization/fp8.py#L309-L315)). Assim `sm_89`/`sm_120` passam a checagem, mas FP8 não resolve o problema dominante de VRAM de pesos.
- `te_nvfp4` declara Blackwell-only e mantém pesos no dtype do modelo salvo `resident_weights`; treino de pesos residentes exige `FusedAdam(master_weights=True)` ([common/utils.py L448-L476](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/models/common/utils.py#L448-L476)). RTX 5060 Ti `sm_120` é Blackwell; RTX 4060 `sm_89` não é. Mesmo na 5060 Ti, isso não é QLoRA denso pronto para Dory2.

### 3.6 Otimizador e microbatch

O exemplo upstream Dory2 é **full-parameter SFT** com `dtype: float32`, FSDP2, `local_batch_size=1`, `torch.optim.Adam`, betas `(0.9,0.95)` e packed sequence 2048; ele observa que 4096 estoura até 80 GiB sem CP ([dory2_0_4b_squad.yaml L15-L27](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/examples/llm_finetune/dory2/dory2_0_4b_squad.yaml#L15-L27), [L44-L55](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/examples/llm_finetune/dory2/dory2_0_4b_squad.yaml#L44-L55), [L78-L82](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/examples/llm_finetune/dory2/dory2_0_4b_squad.yaml#L78-L82), [L97-L102](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/examples/llm_finetune/dory2/dory2_0_4b_squad.yaml#L97-L102)). Isso não é um exemplo 8 GB.

O sistema de otimizadores possui configs tipados Adam/AdamW/FusedAdam/FlashAdamW e escape hatch para qualquer factory por dotted path ([optimizer.py L978-L1038](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/optim/optimizer.py#L978-L1038)). Portanto `bitsandbytes.optim.AdamW8bit` ou Adafactor são configuráveis em princípio, mas não há validação Dory2 nem integração comprovada com CPU offload/DTensor. MeZO não aparece no upstream.

| otimizador para LoRA r16 | estado/observação | memória incremental aproximada |
|---|---|---:|
| Adam/AdamW FP32 | padrão seguro | m+v FP32 ≈0,189 GiB; total com pesos/grads ~0,28–0,38 GiB |
| 8-bit AdamW BnB | depende de validação | economiza ~0,141 GiB vs FP32 m+v |
| Adafactor | depende de validação/convergência | segundo momento fatorado muito menor; sem beta1, sem primeiro momento completo |
| MeZO | pesquisa | sem backward/estado Adam, mas muitas forwards e não cobre ratio GRPO de forma natural |

Ativações checkpointed estimadas pela fórmula local (`checkpoint_group_size=2`, BF16 hidden, `B=1`, limite inferior analítico sem workspace GDP/atenção/fragmentação):

| `T` | `K=1` | `K=2` | `K=3` | `K=4` |
|---:|---:|---:|---:|---:|
| 512 | 0,123 GiB | 0,158 GiB | 0,193 GiB | 0,228 GiB |
| 1024 | 0,246 GiB | 0,316 GiB | 0,387 GiB | 0,457 GiB |
| 2048 | 0,492 GiB | 0,633 GiB | 0,773 GiB | 0,914 GiB |

A parte executada é `14+24K+14` camadas; por isso o crescimento é quase linear em `K`. `grad_accum` não reduz pico de ativação por microbatch, apenas batch efetivo e frequência de update. `local_batch_size=1` é obrigatório no alvo.

## 4. Vias de treino em 8 GB — classificação obrigatória

| Via | Classe | VRAM estimada | RAM host | PCIe/rede | Veredito |
|---|---|---:|---:|---|---|
| **SFT Suffix-Only LoRA (`scripts.dory2_suffix`, `layers[38:52]`)** | **[Disponível agora — P0]** | ~3,8–4,8 GiB Fase B (`T=1024–2048`, LoRA FP32, compute BF16, CE chunked) | perfis `rtx5060ti-24gb` / `rtx4060-32gb` (atenção ao teto padrão de 50% no WSL2) | zero PCIe de pesos por passo (cache SSD v2) | **Caminho P0 operacional em 1 GPU 8 GB**; não adapta `layers[14:37]`; Gates G2 (medição SFT) e G3 (GRPO sufixo) pendentes. |
| SFT LoRA BF16 full-model single-GPU sem offload | **[Depende de patch]** | >8,9 GiB antes de margem | baixa | baixo | Não cabe: 7,67 GiB só de pesos + CUDA/ativ/LoRA. |
| SFT LoRA BF16 + FSDP2 CPU offload, 1 PC (`layers[0:52]`) | **[Depende de patch]** | ~5,5–7,0 GiB com bloco recorrente root-owned; menos sem root, mas com mais PCIe | ~9–12 GiB, BF16 pinado (~14–18 GiB operacional; preferir `PC-03`/`PC-04` 32 GB) | 15–23 GiB H2D/microbatch | Não basta configurar YAML: upstream ignora FSDP/offload em world_size=1. Exige patch single-rank ou offload manual; depois integrar meta-init/CLI/template e chunked CE. |
| SFT QLoRA NF4 + LoRA, 1 PC (`layers[0:52]`) | **[Depende de patch — P1]** | ~4,9–6,1 GiB com CE chunked | ~3–6 GiB | baixo após load | **P1 condicional** somente quando for necessário adaptar o bloco recorrente `layers[14:37]`; exige patch BnB streaming custom para Dory2. |
| SFT LoRA BF16 FSDP2 em 2–4 PCs LAN 1 Gbps | **[Depende de patch]** | piso ainda ~4,37 GiB de root gathered/rank se recorrente for root + ativações/transientes; não zera com N | ~7,67/N GiB pinado por host + overhead | 60–150 s/microbatch só all-gathers, estimativa | Funciona em princípio porque world_size>1 ativa FSDP, mas LAN 1 Gbps é gargalo severo; preferir Ethernet rápida ou RL desacoplado. |
| Chunked CE / CCE | **[Depende de patch]** | economiza 0,75–1,5+ GiB em logits densos | — | pode aumentar recompute | Upstream compatível em princípio; falta integrar no loop/template local. |
| Liger fused linear CE Dory2 | **[Pesquisa]** | potencialmente ótimo | — | — | Sem hook específico Dory2; usar CCE/chunked primeiro. |
| Full fine-tuning | **[Pesquisa]** | muito >8 GiB | >46–69 GiB agregados antes de ativações; dividido por N em FSDP | enorme | Impraticável nos PCs alvo por rede/otimizador, mesmo quando a RAM agregada couber. |
| TE FP8 | **[Pesquisa]** | não reduz pesos persistentes | — | — | Pode acelerar compute em sm89/sm120, não resolve 8 GB. TP incompatível. |
| TE NVFP4 treino | **[Pesquisa]** | resident weight não pronto para denso Dory2 | — | — | Blackwell-only; 4060 fora; 5060 Ti incerta; checkpoint oficial é serving. |

Estimativa QLoRA r16 representativa (`T=1024,K=2`, checkpoint group 2, CE chunked com chunk pequeno): 3,36–3,49 GiB base NF4 + 0,38 LoRA/otimizador + 0,32 ativações + ~0,1 CE transient + ~0,65 CUDA = **~4,8–4,9 GiB lower bound**, antes de workspace/fragmentação. É a única rota single-PC com folga estrutural plausível.

## 5. Full fine-tuning — por que descartar no alvo

Para ~4,116B parâmetros:

| estado | BF16 params + FP32 grad + Adam FP32 m/v | com master FP32 adicional |
|---|---:|---:|
| pesos | 7,67 GiB | 7,67 GiB |
| gradientes | 15,33 GiB | 15,33 GiB |
| Adam m+v | 30,67 GiB | 30,67 GiB |
| master FP32 | — | 15,33 GiB |
| total antes de ativações | **53,67 GiB** | **69,00 GiB** |

Mesmo gradiente BF16 reduziria o total agregado para ~46 GiB. Em 4 ranks isso seria ~11,5 GiB/host antes de ativações/dados/OS (ou ~17,2 GiB/host com master FP32), teoricamente cabendo em parte da frota; contudo os all-gathers/reduce-scatters em LAN 1 Gbps tornam o passo ordens de magnitude mais lento que o treino desacoplado, e CPU optimizer em todos os ranks adiciona grande custo. Full FT só pertence a GPUs/hosts maiores, rede muito mais rápida ou sharding/otimizador muito mais agressivo; não é caminho operacional 8 GB.

## 6. Geração em 8 GB e relação com treino

Os forks de serving ainda são PRs abertos, não upstream main:

- vLLM PR [#69214](https://github.com/vllm-project/vllm/pull/69214) está `open`; fork usado localmente [`fladhak/vllm@ff70447f1857821d232112f52091037130156fb5`](https://github.com/fladhak/vllm/tree/ff70447f1857821d232112f52091037130156fb5).
- llama.cpp PR [#32766](https://github.com/ggml-org/llama.cpp/pull/32766) está `open`; fork usado localmente [`shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521`](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521).
- [`vllm-project/vllm@283fe116fa30a362596aaa8f10bdf6fbd93c5a5f`](https://github.com/vllm-project/vllm/tree/283fe116fa30a362596aaa8f10bdf6fbd93c5a5f) e [`ggml-org/llama.cpp@1d113fe07aaf9ab8cd2348b386df10c6df711374`](https://github.com/ggml-org/llama.cpp/tree/1d113fe07aaf9ab8cd2348b386df10c6df711374) não têm ocorrência `dory2` na busca de código consultada.

Caminhos:

| serving | classe | memória/tráfego | avaliação |
|---|---|---|---|
| llama.cpp GGUF BF16 offload parcial | **[Disponível agora]** no repo, após build externo do fork | GGUF 8.243.634.912 B = 7,68 GiB total; escada `-ngl` `0..53` (`+1` para `lm_head`) planejável via [`scripts.dory2_budget`](budget.md) (`--ngl`) e [`scripts.dory2_fit`](fit.md) (`--ngl-ladder`); no repo: `scripts.dory2_serve` usa `--n-gpu-layers`/`--ngl` e `scripts.dory2_matrix` usa `--gpu-layers` (padrão `24`) | rota prática em `PC-01`/`PC-03`/`PC-04`; usar `last_loop` em `K>=2`; CPU compute limita throughput |
| vLLM BF16 | não viável | 7,67 GiB pesos + KV/runtime | OOM estrutural em 8 GB |
| vLLM NVFP4 na 5060 Ti (`PC-01`, `sm_120`) | **[Pesquisa — condicional a G0]** | checkpoint `searched-3p5gb` 3,26 GiB + KV/runtime | suporte do fork `fladhak/vllm@ff70447f` não implica validação automática de todas as matrizes mistas NVFP4/MXFP8/BF16 do Dory2; exige Gate G0 |
| vLLM NVFP4 na 4060 (`PC-03`/`PC-04`, `sm_89`) | **[Pesquisa — condicional a G0]** | mesmo peso (3,26 GiB) | `sm_89` não tem NVFP4 Blackwell nativo; rota via **Marlin SM75+** é condicional ao Gate G0 e depende de compatibilidade real do fork com as matrizes Dory2 |

## 7. NeMo RL e RL colocalizado vs desacoplado

### 7.1 Suporte upstream

NeMo RL tem backends de treino Automodel/Megatron e backends de geração vLLM/TensorRT-LLM/SGLang/Megatron ([backends.md L3-L23](https://github.com/NVIDIA-NeMo/RL/blob/1a007c23139f15ce98f6e39ab6fabf5a783031ca/docs/about/backends.md#L3-L23)). Também implementa transições controller→policy→refit e separação de logprobs/backward no design single-controller ([automodel-single-controller-full-batch.md L83-L103](https://github.com/NVIDIA-NeMo/RL/blob/1a007c23139f15ce98f6e39ab6fabf5a783031ca/docs/design-docs/automodel-single-controller-full-batch.md#L83-L103)).

Entretanto, no pin `1a007c23139f15ce98f6e39ab6fabf5a783031ca`, buscas `dory2`, `Dory`, `Dory2ForCausalLM`, `num_loops` e `LoopSchedule` retornaram zero ocorrências. Não há suporte explícito Dory2: nem passagem de `num_loops`, nem loop schedule, nem integração com o fork vLLM Dory2, nem tratamento do template/tokenizer recorrente.

### 7.2 Colocalizado

NeMo RL suporta refit colocalizado por CUDA IPC quando policy e rollout dividem GPU e NCCL/reload/sparse/NIXL quando separados ([refit.md L7-L18](https://github.com/NVIDIA-NeMo/RL/blob/1a007c23139f15ce98f6e39ab6fabf5a783031ca/docs/guides/refit.md#L7-L18)). Isso é excelente em GPUs grandes, mas ruim no alvo:

- rollout e trainer competem pela mesma VRAM de 8 GB;
- mesmo com sleep/wake, pesos + optimizer + ativações + KV não coexistem;
- vLLM BF16 já não cabe; NVFP4 é incerto;
- NeMo RL não conhece Dory2 nem o fork de serving.

Classificação: **[Pesquisa]**, não recomendado.

### 7.3 RL desacoplado em estágios — arquitetura recomendada

Classificação: **[Depende de patch]**, mas é a arquitetura correta para 1–4 PCs de 8 GB.

Pipeline por iteração/versão de política `v`:

1. **Publicar política `v`**: base imutável + adapter LoRA versionado `A_v` (hash SHA256, revision, config de loops, tokenizer/chat template e commit do trainer).
2. **Geração**: PCs de rollout carregam base+`A_v` no servidor llama.cpp/vLLM e produzem amostras. Cada linha precisa registrar `policy_version`, hash do adapter, `seed`, `loops`, `kv_mode`, temperatura/top-p, prompt canônico, completion e idealmente `old_logprobs` por token.
3. **Verificação/scoring**: `dory2_rollout.verify_rollout` executa testes em sandbox; recompensa e vantagem de grupo são calculadas por `dory2_grpo` sem misturar tarefas.
4. **Congelar `pi_old=v`**: se o sampler não gravou logprobs reais, computar uma passada `compute_old_logprobs` sob o checkpoint exato `v`; nunca assumir amostras de versões diferentes como on-policy. `KL=0` é o ponto inicial mais simples; KL>0 exige reference logprobs adicionais e mais memória/passadas.
5. **Atualização**: treino SFT/RFT/GRPO offline produz `A_{v+1}`; otimizer commit ocorre separado da geração.
6. **Transição**: parar ou drenar a fila de geração, publicar artifact imutável `A_{v+1}`, recarregar/reiniciar servidores, verificar hash/config e só então abrir nova rodada. Amostras geradas durante a transição devem ser descartadas ou marcadas como `v` com lag explícito.
7. **Off-policy controlado**: se permitir lag, usar ratio `exp(new-old)` já presente no Dr. GRPO e registrar `weight_version_lag`; sem logprobs gravados, lag severo é inválido porque a recomputação sob outra política não representa a política de comportamento.
8. **Não-equivalência GGUF/NVFP4 ↔ BF16, escala e cache de prefixo**: nunca assumir equivalência numérica entre logits/logprobs de serving (`llama.cpp` GGUF ou `vLLM` NVFP4) e BF16 de treino; não assumir escalabilidade linear ao adicionar PCs na LAN; e, no caminho suffix-only (`dory2_suffix`), o cache `dory2.suffix-cache.v2` **nunca** pode ser compartilhado entre políticas que tenham prefixos (`0:38`) diferentes.

Essa transição espelha o design upstream de separar rollout, logprobs, backward, commit e refit, mas implementado por artifacts em LAN em vez de workers CUDA/NCCL.

**Lacuna crítica de serving com adapters:** não há evidência estática suficiente de que a pilha local consiga recarregar `A_v` como LoRA em produção. O `Dory2ForCausalLM` do fork vLLM herda `nn.Module, HasInnerState, IsHybrid, SupportsLoopDraft, ValidatesRequestParams`, sem `SupportsLoRA`, apesar de declarar `packed_modules_mapping` ([`dory2.py` L1264-L1267](https://github.com/fladhak/vllm/blob/ff70447f1857821d232112f52091037130156fb5/vllm/model_executor/models/dory2.py#L1264-L1267)); os módulos locais de serve/rollout também não expõem argumento de adapter. Suporte genérico de LoRA no fork llama.cpp para o tensor map Dory2 permanece **não verificado** e está fora do escopo fechado. Portanto a transição acima depende de um destes patches/fallbacks: (a) implementar/verificar carregamento de adapters nos servidores; ou (b) fundir adapter à base e reexportar artifact completo, muito mais pesado e ainda não validado.

## 8. Tráfego de LAN 1 Gbps

1 Gbps teórico = 125 MB/s decimal; desempenho real costuma ser menor. Valores são limites teóricos otimistas.

### 8.1 FSDP2 sincronizado

Para BF16, uma agregação completa do modelo movimenta 7,67 GiB. Em `dp=N`, ingresso por rank por agregação ≈`7,67*(N-1)/N` GiB, ignorando overlap e protocolo.

| topologia | pesos ingresso/rank forward+backward | pesos forward+recompute+backward | tempo teórico a 1 Gbps, sem gradientes |
|---|---:|---:|---:|
| 1 PC `dp=1` | 0 rede; 15,3 GiB PCIe | 0 rede; até 23,0 GiB PCIe | PCIe domina, overlap parcial |
| 2 PCs `dp=2` | ~7,67 GiB | ~11,5 GiB | ~66–99 s/microbatch |
| 4 PCs `dp=4` | ~11,5 GiB | ~17,3 GiB | ~99–148 s/microbatch |

Esses números são **somente all-gathers de pesos**, em ordem de grandeza antes de otimizações root/prefetch. Gradientes são separados: com FP32 reduce, um reduce-scatter completo equivale a 15,33 GiB agregados; o ingresso teórico por rank é ~7,67 GiB em `dp=2` e ~11,5 GiB em `dp=4` por sincronização. O loop upstream usa `set_requires_gradient_sync(is_optim_step)` quando `defer_fsdp_grad_sync=True` ([`utils.py` L253-L282](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/components/distributed/utils.py#L253-L282)), chamado com `idx == num_batches-1` em [`train_ft.py` L1424-L1433](https://github.com/NVIDIA-NeMo/Automodel/blob/5ce6040c0b56a48999b97042c4f4cc0f5de63b41/nemo_automodel/recipes/llm/train_ft.py#L1424-L1433); portanto, com `grad_accum=8`, o custo de gradiente é amortizado a ~0,96/1,44 GiB por microbatch em `dp=2/4`, mas o custo de pesos permanece por microbatch. Mesmo assim, 1 Gbps torna FSDP sincronizado muito lento. Mais PCs reduzem memória host por rank, mas aumentam a fração agregada `(N-1)/N` e não resolvem o gargalo.

### 8.2 RL desacoplado por artifacts

| artifact | tamanho | tempo teórico por cópia a 1 Gbps | 3 cópias unicast |
|---|---:|---:|---:|
| LoRA r16 BF16 | 48,3 MiB | ~0,41 s | ~1,2 s |
| LoRA r32 BF16 | 96,6 MiB | ~0,82 s | ~2,5 s |
| BF16 full weights | 7,67 GiB | ~66 s | ~198 s |
| NVFP4/misto serving | 3,26 GiB | ~28 s | ~84 s |
| rollouts JSONL de uma rodada típica | dezenas a poucas centenas de MB | <1–3 s agregados | depende de coleta |

O ponto central: **não sincronizar pesos cheios a cada update**. Manter a base fixa em cada PC e circular apenas adapters r8/r16/r32 + JSONL. Isso reduz a rede de minutos por microbatch para segundos por iteração.

## 9. Plano recomendado por horizonte

### Curto prazo (P0) — máximo aproveitamento com a base `06ed6c7`

1. **[Disponível agora]** Triagem de orçamento (`scripts.dory2_budget`), calibração de escada `-ngl` (`scripts.dory2_fit`), coleta/verificação/scoring distribuídos (`scripts.dory2_rollout` em `PC-01`/`PC-03`/`PC-04`) e exportação RFT/SFT.
2. **[Disponível agora — P0, G2 pendente]** Validar SFT **suffix-only LoRA** (`scripts.dory2_suffix`, `layers[38:52]`, LoRA FP32 + compute BF16, perfis `rtx5060ti-24gb` e `rtx4060-32gb`, CE chunked e cache SSD v2) antes de abrir qualquer patch full-model.
3. **[Depende de patch — full-model `dory2_train`]** Corrigir alvos LoRA para `mixer.*`, remover `exclude_modules` quando targets explícitos são usados, alinhar contagem `23 GDP / 23 MLP` e integrar `ChunkedCrossEntropy`/`FusedLinearCrossEntropy` ao SFT full-model/template.

### Médio prazo (P1 condicional) — adaptação do bloco recorrente `layers[14:37]` em 1 PC

Somente se G2/G3 saturarem por necessidade de adaptar `layers[14:37]`, implementar o patch **QLoRA NF4 streaming custom para Dory2** (configuração estática inicial proposta, não executada):

- política de memória: QLoRA NF4 + LoRA r8 ou r16 (`layers[0:52]`);
- `backend.linear=torch`, `backend.gdp=fla`, `backend.attn=sdpa`;
- `local_batch_size=1`, `grad_accum=8`;
- `seq_len=1024`, `K=2`, `checkpoint_group_size=2`;
- CE chunked com `chunk_len=64–128` ou CCE;
- optimizer AdamW FP32 inicial; avaliar 8-bit só depois de estabilidade numérica;
- salvar adapter versionado com hash, config e dataset manifest.

Fallback sem quantização (preferir `PC-03`/`PC-04` com 32 GB RAM): BF16 + FSDP2 CPU offload `pin_memory=True`, dtype BF16, mesma sequência curta — mas isso exige primeiro patch para ativar `fully_shard`/offload em world_size=1 (ou offload manual). Mesmo depois do patch, aceitar 15–23 GiB/microbatch de PCIe e throughput baixo.

### RL/pós-treino (Gate G3 pendente)

- começar por **RFT/rejection sampling offline**: rollout→sandbox→SFT (`dory2_suffix`) somente aprovados;
- depois **Dr. GRPO offline** com `KL=0`, grupos `G>=2`, `old_logprobs` gravados ou computados sob `pi_old`;
- no caminho suffix-only, fechar a integração de `suffix_logprobs_interface` com `lib/dory2_grpo.py` (sempre restringindo o cache `dory2.suffix-cache.v2` a políticas com o mesmo prefixo congelado `0:38`); no caminho full-model, aplicar patch de logprob por token chunked/fused para `sequence_logprobs`, evitando `[B,T,V]`;
- só considerar KL>0 depois, porque exige reference logprobs e passadas adicionais;
- nunca misturar amostras de versões diferentes sem `policy_version`/lag explícito.

## 10. Riscos principais

1. **QLoRA/BnB x FSDP2/DTensor**: mesmo após carregar NF4, sharding/offload de `Params4bit` pode ser incompatível. A rota recomendada é manter NF4 residente em uma GPU, não combinar imediatamente com FSDP CPU offload.
2. **GDP recorrente x kernels quantizados**: `fla` espera BF16 CUDA; BnB dequantiza por linear, mas a interação numérica e backward precisa validação futura.
3. **Memória oculta**: workspace FLA/SDPA, CUDA context, fragmentation, pinned host memory e temporários CE não estão no lower bound.
4. **Loop schedule**: em `dp>1` exige root recorrente; em `dp=1` é opcional. Root recorrente reduz tráfego, mas aumenta resident set porque root também retém embeddings/head e módulos não shardados.
5. **Serving não merged**: vLLM/llama.cpp Dory2 são forks/PRs abertos; qualquer pipeline de produção depende de manter esses pins.
6. **GRPO atual não escala**: objetivo matemático existe, mas a implementação materializa logits/log-softmax completos.
7. **LAN 1 Gbps**: adequada para artifacts/rollouts, inadequada para FSDP sincronizado frequente.
8. **NVFP4**: útil para serving Blackwell, mas não confundir checkpoint serving misto com treino QLoRA NF4.

## 11. Lacunas explícitas do fechamento estático

1. Nenhum teste, script de validação, build, download de pesos, dry-run, acesso LAN ou execução em GPU/PC foi realizado para esta consolidação; todos os números operacionais são limites/estimativas analíticas.
2. A compatibilidade numérica real de NF4+BnB com GDP/`fla`, backward recorrente e LoRA ainda precisa de implementação seguida de validação futura fora deste escopo.
3. O suporte de serving a adapters permanece aberto: vLLM não declara `SupportsLoRA` no fork inspecionado e o caminho llama.cpp Dory2 não foi confirmado estaticamente.
4. Ausência de ocorrências `dory2` em NeMo RL evidencia falta de suporte explícito, mas não prova impossibilidade estrutural de adaptação.
5. Pico real de VRAM, RAM pinned, fragmentação, throughput PCIe/rede e comportamento de kernels não foram medidos; por isso as classificações são de viabilidade estática, não benchmark.
6. Não foi avaliada qualquer alteração de código de treino/serving; este documento delimita patches e riscos, mas não os implementa.

## 12. Conclusão operacional

A hierarquia recomendada na base `06ed6c7` é:

1. **P0 — Suffix-Only LoRA em 2 fases (`scripts.dory2_suffix`, `layers[38:52]`)** — caminho operacional atual em 1 PC de 8 GB (`rtx5060ti-24gb` / `rtx4060-32gb`, pesos LoRA FP32, compute BF16, CE chunked e cache SSD v2); Gates **G2** (medição SFT) e **G3** (Dr. GRPO sobre sufixo) seguem pendentes.
2. **P1 (condicional) — QLoRA NF4 + LoRA + CE chunked em 1 PC (`layers[0:52]`)** — somente quando for necessário adaptar o bloco recorrente `layers[14:37]`; depende de patch BnB streaming custom para Dory2.
3. **BF16 + FSDP2 CPU offload** — fallback sem quantização (preferir `PC-03`/`PC-04` 32 GB RAM), mas em 1 PC depende de patch adicional porque o parallelizer upstream pula `fully_shard` em `world_size=1`; lento e sensível a `pin_memory`.
4. **RFT/GRPO desacoplado por artifacts/adapters** — arquitetura correta para `PC-01`/`PC-03`/`PC-04` em LAN (`PC-02` em espera, `PC-06` controlador, `PC-05` fora); depende de patch de versionamento/reload e logprobs chunked (ou fechamento de G3 via `suffix_logprobs_interface`).
5. **FSDP2 multi-PC em LAN 1 Gbps** — somente se throughput muito baixo for aceito ou a rede for atualizada.
6. **NeMo RL colocalizado, full FT, MeZO e NVFP4 training** — pesquisa, não caminho operacional atual.
