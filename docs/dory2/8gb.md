# Dory2.0-4B — Matriz operacional para PCs de 8 GB VRAM

Documento-síntese para a frota alvo: **RTX 4060 8 GB + 32 GB RAM (`sm_89`)** e **RTX 5060 Ti 8 GB + 24 GB RAM (`sm_120`)**. A análise completa, com URLs, linhas e SHAs, está em [8gb-training.md](8gb-training.md).

## Decisão rápida

| Prioridade | Via | Classe | Decisão |
|---:|---|---|---|
| 1 | QLoRA NF4 + LoRA r8/r16 + CE chunked em 1 PC | **[Depende de patch]** | Melhor caminho de treino real: ~3,36–3,49 GiB de base NF4 e folga estrutural em 8 GB. |
| 2 | BF16 + FSDP2 `CPUOffloadPolicy(pin_memory=True)` em 1 PC | **[Depende de patch]** | Fallback plausível, mas upstream **não aplica** `fully_shard`/offload em `world_size=1`; exige patch single-rank ou offload manual, além de integração local. |
| 3 | RFT/GRPO desacoplado por artifacts LoRA | **[Depende de patch]** | Arquitetura correta para 2–4 PCs, mas serving com adapters é lacuna explícita: vLLM fork não declara `SupportsLoRA`; suporte llama.cpp não verificado. |
| 4 | Coleta/verificação de rollouts com llama.cpp offload parcial | **[Disponível agora]** | Já há sharding, resume, sandbox e exportação SFT; depende apenas do fork de serving já pinado. |
| 5 | FSDP2 sincronizado em LAN 1 Gbps | **[Depende de patch]** | Tecnicamente possível, mas 60–150 s/microbatch de all-gather estimado por rank; evitar como rota principal. |
| 6 | NeMo RL colocalizado, full FT, MeZO, NVFP4 training | **[Pesquisa]** | Sem evidência de suporte Dory2 pronto e/ou memória incompatível com o alvo. |

## Diferenças por PC

| PC | Implicação operacional |
|---|---|
| RTX 4060, 32 GB RAM, `sm_89` | Melhor margem de RAM para uma eventual rota FSDP2 CPU offload BF16, mas sem NVFP4 Blackwell. Priorizar QLoRA NF4 + llama.cpp GGUF/offload parcial. |
| RTX 5060 Ti, 24 GB RAM, `sm_120` | Blackwell torna serving NVFP4 uma pesquisa promissora, mas RAM menor torna `dtype=float32` e pin memory agressivo arriscados. Priorizar QLoRA NF4; se usar BF16 offload, manter `dtype=bf16` e poucos processos host. |

## Limites que não devem ser violados

- BF16 do checkpoint: **7,67 GiB** só de pesos; single-GPU BF16 sem sharding/offload não cabe em 8 GB.
- Não copiar o exemplo upstream `dtype: float32` para estes PCs: dobra pesos para ~15,33 GiB antes de otimizador/ativações.
- `checkpoint_group_size` é incompatível com activation checkpointing por camada do trainer; usar apenas um dos mecanismos.
- Dory2 não possui `truncation_depth`; todos os loops entram no backward.
- `backend.linear=torch` é obrigatório para TP e é a escolha segura para QLoRA/BnB.
- vLLM BF16 não cabe; vLLM NVFP4 é promissor apenas como pesquisa na RTX 5060 Ti Blackwell.

## Transição geração → atualização de política

1. Publicar base imutável + adapter `A_v` com SHA256, `policy_version`, commit, config LoRA, `loops`, `kv_mode` e manifest de dados.
2. Gerar rollouts exclusivamente sob `A_v`, registrando seed, sampling, prompt/completion canonicalizados e idealmente `old_logprobs`.
3. Verificar em sandbox, construir grupos e recompensas; congelar `pi_old=A_v`.
4. Treinar offline SFT/RFT/GRPO até commit do optimizer, produzindo `A_{v+1}`.
5. Drenar ou invalidar fila antiga, distribuir o artifact novo, recarregar/reiniciar servidores e conferir hash antes de reabrir geração.
6. Se houver lag, registrar `weight_version_lag`; sem logprobs da política de comportamento, amostras de versões mistas não são on-policy.

## Receita estática inicial proposta

Não executada nesta revisão:

```text
QLoRA NF4 + LoRA r16 (ou r8 se faltar margem)
backend.linear=torch, backend.gdp=fla, backend.attn=sdpa
micro_batch=1, grad_accum=8
seq_len=1024, K=2, checkpoint_group_size=2
CE chunked chunk_len=64..128 ou CCE
AdamW FP32 primeiro; 8-bit AdamW só depois de validação numérica
```

Fallback: BF16 + CPU offload em vez de NF4, mas somente após patch single-rank/offload manual; aceitar throughput baixo.

## Correções locais prioritárias antes de treino real

1. Usar targets explícitos `mixer.q_proj`, `mixer.k_proj`, `mixer.v_proj`, `mixer.o_proj`, `mixer.z_proj`, `mixer.out_proj`, `mixer.up_proj`, `mixer.down_proj`; não depender de sufixos genéricos `up_proj/down_proj`, que também casam com loop conditioning.
2. Não passar `target_modules` e `exclude_modules` juntos ao matcher upstream atual; targets explícitos já excluem `lm_head`/`embed_tokens` por omissão.
3. Integrar `ChunkedCrossEntropy` ou `FusedLinearCrossEntropy`; o loop local atual usa CE densa.
4. Implementar patch streaming BnB/NF4 custom para `Dory2ForCausalLM`, aproveitando que os nomes do checkpoint são 1:1.
5. Criar logprob por token chunked para GRPO; a implementação local atual materializa `[B,T,131072]`.

## Leitura operacional por papel

| Papel | Documento |
|---|---|
| setup/serving | [serve.md](serve.md) |
| rollout TACO/shards | [rollout.md](rollout.md) |
| SFT LoRA existente | [train.md](train.md) |
| Dr. GRPO offline existente | [grpo.md](grpo.md) |
| pesquisa treino/RL 8 GB | [8gb-training.md](8gb-training.md) |
