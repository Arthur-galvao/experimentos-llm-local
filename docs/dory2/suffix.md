# Dory2 suffix-only SFT LoRA

Frente de treino em duas fases para o `Dory2.0-4B-BF16`, criada para máquinas LAN com **8 GB de VRAM**. Ela não altera o treino BF16 completo de `lib/dory2_train.py`; o bloqueio `check_vram_fits_initialization` continua preservado e reportado no preflight.

## Contrato arquitetural verificado

O Dory2 possui 52 camadas físicas:

- entrada: `layers[0:14]`;
- recorrência: `layers[14:38]`;
- saída/sufixo: `layers[38:52]`.

Não há skip-connection de `layers[0:38]` ou de `input_h` para o bloco de saída. O sufixo recebe exatamente o `state` final dos loops, `stream` derivado de `attention_mask`/`document_ids`, e `conds[num_loops]`. O Dory2 não usa `position_ids`/RoPE, mas a ordem causal e o alinhamento de padding por `attention_mask` são obrigatórios.

A loss preserva o contrato upstream:

```text
hidden[..., :-1, :] contra labels[..., 1:]
ignore_index=-100
```

Labels de prompt e padding permanecem ignorados; apenas tokens assistant são supervisionados. A supervisão precisa chegar ao terminador final e reutiliza o mesmo filtro estrutural do SFT: completions brutas `<think>` sem `</think>`, `</think>` sem resposta final, vazias ou só com terminador são rejeitadas antes de receber `<|im_end|>`/EOS, com `skipped_invalid_completion` e `invalid_completion_reasons`; respostas sem `<think>`, `<think></think>` com resposta e tags literais em código permanecem aceitas. Se `max_seq_len` cortar o completion antes de `<|im_end|>`/EOS, a amostra é descartada em vez de treinar um `<think>` aberto sem `</think>`, resposta ou terminador; um `<|im_end|>` citado dentro do raciocínio não conta como fechamento. Se o corte ocorrer somente depois do terminador final, a parte supervisionada já está completa e `kept_truncated` registra a retenção. Os contadores `skipped_truncated_incomplete`, `skipped_zero_supervised`, `skipped_missing_terminator` e `discarded_total` aparecem no resumo; um dataset/split totalmente descartado falha explicitamente.

## Backend GDP/FLA

O upstream fixado `NVIDIA-NeMo/Automodel@5ce6040c0b56a48999b97042c4f4cc0f5de63b41` define `BackendConfig.gated_delta_product="torch"` por omissão. Esse backend é o loop token-a-token FP32 de referência e não é adequado ao treino em 8 GB. O backend `"fla"` é o kernel chunked Triton do `flash-linear-attention` para CUDA/BF16; o upstream exige `fla-core >= 0.5.2` e falha com `ImportError` quando a dependência está ausente ou antiga.

Esta frente, portanto, usa por padrão:

```bash
--backend-gdp fla
```

A escolha é explícita em `BackendConfig(gated_delta_product=...)`; não existe fallback silencioso para torch. A inicialização real falha cedo se CUDA ou `fla-core >= 0.5.2` não estiver disponível. `--backend-gdp torch` existe somente como referência numérica explicitamente escolhida e pode estourar memória/tempo em sequências reais.

## Pipeline em duas fases

### Fase A — prefixo congelado

1. O checkpoint é carregado somente em CPU; o modelo completo nunca é movido para CUDA.
2. Apenas `embed_tokens`, `layers[0:38]`, `loop_conditioner`, `loop_seam` e `state_update` são movidos para GPU.
3. O forward é executado sob `torch.no_grad()` até `state` e `cond_out = conds[num_loops]`.
4. Cada exemplo é salvo em SSD como `.pt` contíguo/independente; a publicação usa arquivo temporário seguido de rename atômico.
5. O manifesto JSON também é publicado atomicamente e registra shape + SHA-256 de `state`, `cond`, `labels`, `attention_mask` e `input_ids` de cada entrada.
6. Ao terminar, o prefixo retorna explicitamente para CPU, seguido de `gc.collect()` e `torch.cuda.empty_cache()` quando CUDA existe.

Com `--prefix-streaming`, a Fase A alterna os segmentos `0:14` e `14:38` para reduzir pico, mas aumenta transferências CPU↔GPU. Essa flag **não** faz parte da identidade do cache: ela muda apenas a estratégia de execução, não o resultado matemático esperado.

### Transição obrigatória

A Fase B nunca começa antes da descarga da Fase A. Essa ordem é implementada por `run_two_phase_pipeline` e registrada no resumo.

### Fase B — sufixo LoRA

1. Em `phase_b` isolada, o checkpoint `safetensors` é lido seletivamente: somente `layers[38:52]`, `norm_f` e `lm_head` são materializados a partir dos shards. O prefixo instanciado é descartado antes dessa carga.
2. Somente `layers[38:52]`, `norm_f` e `lm_head` são movidos para CUDA (~2,47 GiB BF16 de pesos base).
3. LoRA é aplicada apenas a projeções lineares dentro de `mixer.*` em `layers[38:52]`. `loop_conditioning.up_proj/down_proj`, `lm_head`, `norm_f` e todos os pesos base permanecem congelados.
4. Os parâmetros `lora_A`/`lora_B` são FP32 para evitar estagnação de AdamW por ULP de BF16; o delta é convertido de volta ao dtype da ativação no forward.
5. `checkpoint_group_size` controla checkpointing por grupo no sufixo.
6. A cross-entropy é calculada em chunks FP32 por uma `torch.autograd.Function`, sem manter backward de logits `[B,T,V]` completo. Forward e backward liberam explicitamente cada bloco antes de materializar o próximo; o backward recomputa logits por chunk e usa workspaces `[chunk, hidden]` reutilizados por fatia do vocabulário.
7. Entradas de cache são carregadas do SSD sob demanda por microbatch, evitando manter todo o cache na RAM.

## Alvos de hardware

| Perfil | VRAM presumida | RAM | Uso |
|---|---:|---:|---|
| `rtx5060ti-24gb` | 8 GB | 24 GB | padrão conservador |
| `rtx4060-32gb` | 8 GB | 32 GB | perfil alternativo LAN |

Exemplos:

```bash
python -m scripts.dory2_suffix --data train.jsonl --hardware-profile rtx5060ti-24gb
python -m scripts.dory2_suffix --data train.jsonl --hardware-profile rtx4060-32gb
```

Sem `--execute`, a CLI é sempre dry-run: valida dados/configuração, calcula identidade/preflight e não baixa pesos, não acessa LAN e não executa treino.

O preflight estima Fase A, Fase B, pesos, LoRA/otimizador, entradas de checkpoint, recomputação, chunk de CE e cache. O breakdown `ce_chunk_memory_breakdown_gib` contabiliza explicitamente duas matrizes FP32 `[chunk, vocab]` (`logits` + softmax/log-softmax), a conversão FP32 da fatia do `lm_head`, workspaces `[chunk, hidden]`, os hidden supervisionados retidos para recomputação e as cópias de gradiente em dtype de ativação. Como os lifetimes foram corrigidos, não há uma terceira matriz `probs` do chunk anterior viva durante o softmax seguinte; em `chunk=3328`, cada matriz `[chunk, vocab]` FP32 tem 1,625 GiB e o par logits+probs tem 3,25 GiB antes dos workspaces menores. As estimativas de ativação são um orçamento estático conservador de planejamento, não uma prova de ausência de OOM: kernels CUDA/Triton, fragmentação e workspaces do driver só aparecem na medição real. A execução real registra RSS máximo do processo e `torch.cuda.max_memory_allocated()` por fase em `metrics.jsonl`.

## Execução real na LAN

Pré-requisitos locais, fora desta implementação offline:

- checkout completo do checkpoint BF16 em formato `safetensors`, por exemplo `/lan/models/Dory2-BF16`;
- `torch` CUDA compatível com as duas GPUs;
- `fla-core >= 0.5.2` quando `--backend-gdp fla` (padrão);
- `transformers`, `safetensors` e NeMo AutoModel no pin configurado;
- tokenizer/config/checkpoint presentes no mesmo diretório local.

Pipeline completo:

```bash
python -m scripts.dory2_suffix \
  --mode all --execute \
  --data /lan/data/train.jsonl \
  --model-path /lan/models/Dory2-BF16 \
  --hardware-profile rtx5060ti-24gb \
  --output-dir outputs/dory2_suffix \
  --prefix-streaming
```

Somente gerar cache:

```bash
python -m scripts.dory2_suffix \
  --mode phase_a --execute \
  --data /lan/data/train.jsonl \
  --model-path /lan/models/Dory2-BF16 \
  --hardware-profile rtx5060ti-24gb \
  --cache-dir outputs/dory2_suffix/prefix_cache \
  --prefix-streaming
```

Treinar reutilizando cache validado:

```bash
python -m scripts.dory2_suffix \
  --mode phase_b --execute \
  --data /lan/data/train.jsonl \
  --model-path /lan/models/Dory2-BF16 \
  --hardware-profile rtx4060-32gb \
  --cache-dir outputs/dory2_suffix/prefix_cache \
  --output-dir outputs/dory2_suffix/run01
```

`--allow-download` existe apenas como escape explícito. O caminho recomendado é `--model-path` local/LAN.

## Cache estrito v2

O schema atual é `dory2.suffix-cache.v2`; caches publicados pela revisão anterior `v1` são rejeitados e precisam ser regenerados. Isso é intencional, porque o formato anterior não validava todos os tensores nem garantia storage enxuto/contíguo.

A identidade cobre:

- `model_id`, `revision` e pin do AutoModel;
- fingerprint de conteúdo do checkpoint local (`config.json`, índice e SHA-256 completo de cada shard), sem depender do caminho de montagem LAN;
- `backend_gdp`, `num_loops`, `max_seq_len` e `dtype`;
- `system_prompt`, `normalize_missing_think` e `split`;
- quantidade e hash rígido dos exemplos/token ids/máscaras/labels.

`model_path` bruto e `prefix_streaming` não invalidam o cache. Assim, Fase A e Fase B podem rodar em máquinas/montagens diferentes, desde que o conteúdo real do checkpoint seja idêntico. O custo dessa confiança é uma leitura completa dos shards para hash antes da execução.

Cada entrada `.pt` valida shape e SHA-256 de `state`, `cond`, `labels`, `attention_mask` e `input_ids`. O batching também rejeita `cond` divergente dentro de um microbatch. Cache vazio é rejeitado antes do treino.

## Adapter e checkpoint retomável

`suffix_lora_adapter.pt` contém somente tensores LoRA FP32 e metadados:

- faixa física `[38, 52]`;
- `num_loops`;
- `model_id` e `revision`;
- `r`, `alpha`, `dropout`, módulos alvo e dtype LoRA;
- nomes exatos dos tensores.

`checkpoint_latest.pt` contém adapter + metadados + estado do AdamW + estado RNG CPU/CUDA + cursor (`step`, época/grupo seguintes e hiperparâmetros que afetam exatidão). Ambos são gravados atomicamente. `--save-every-steps N` publica checkpoints intermediários retomáveis; `0` grava somente o checkpoint final.

Retomada exata:

```bash
python -m scripts.dory2_suffix \
  --mode phase_b --execute \
  --data /lan/data/train.jsonl \
  --model-path /lan/models/Dory2-BF16 \
  --cache-dir outputs/dory2_suffix/prefix_cache \
  --output-dir outputs/dory2_suffix/run01 \
  --resume-adapter outputs/dory2_suffix/run01/checkpoint_latest.pt
```

Apesar do nome histórico da flag, a retomada exige `checkpoint_latest.pt`; o adapter final isolado não restaura otimizador, LR nem cursor e é rejeitado para esse uso. A restauração exige cobertura exata das chaves LoRA treináveis, dtype FP32 e metadados compatíveis. Mudanças de seed, microbatch, acúmulo, épocas/`max_steps`, LR, warmup, weight decay, clipping, dropout, checkpointing ou tamanho do chunk de CE invalidam a retomada exata.

A ordem de exemplos usa `build_epoch_order(seed, epoch)` sem wrap-around circular. Restos de microbatch/época não são descartados silenciosamente.

## Interface futura para Dr. GRPO

`lib/dory2_suffix.py` expõe `suffix_logprobs_interface(state_batch, attention_mask, cond, suffix_module, labels, chunk_size=...)`.

Contrato previsto:

1. reutilizar o mesmo cache de `state` da Fase A;
2. executar apenas o sufixo para uma política LoRA;
3. retornar logprobs supervisionados com o mesmo shift causal da SFT;
4. usar o mesmo ponto de integração para `pi_ref`, `pi_old` e `pi_theta`, sem reexecutar o prefixo.

A implementação usa autograd customizado por chunk e recomputa logits no backward em vez de reter todos os chunks `[N,vocab]`. Isso reduz retenção de memória da cabeça de linguagem, mas não checkpointa todo o sufixo nem valida ainda um loop GRPO completo, amostragem, vantagens ou KL.

## Limitações atuais e ambiente Windows/WSL2

- **CLI vs. treino real (`--execute`):** o modo dry-run/planejamento (`python -m scripts.dory2_suffix` sem `--execute`) é multiplataforma (funciona em Windows nativo; sem `/proc/self/status` nem `resource`, `MemoryProbe` reporta `ram_measured: false` sem fabricar medidas). Já o **treino real (`--execute`)** requer **Linux ou WSL2 com CUDA + Triton + `fla-core >= 0.5.2`** (não suporta execução de treino FLA no Windows nativo).
- **Limite de RAM padrão no WSL2 (50% da RAM do Windows):** por padrão, o WSL2 expõe apenas ~50% da RAM física do host (~12 GiB em PCs de 24 GB como RTX 5060 Ti e ~16 GiB em PCs de 32 GB como RTX 4060). Como `phase_a`/`all` exigem ~15,8 GiB de RAM efetiva (incluindo pico de carregamento de shard `safetensors`), o preflight em `--execute` respeita a RAM efetivamente visível em `/proc/meminfo` e bloqueará execuções subdimensionadas. Ajuste `%UserProfile%\.wslconfig` antes de rodar `--execute` no WSL2 (ex.: `memory=18GB`–`20GB` em PCs de 24 GB RAM; `memory=24GB`–`28GB` em PCs de 32 GB RAM).
- O caminho Torch real é implementação estática revisada contra o upstream, mas não foi validado nesta sessão com GPU, pesos reais ou dependências CUDA.
- A compatibilidade confirmada estaticamente é a interface upstream (`gated_delta_product="fla"`, `fla-core >= 0.5.2`, CUDA/BF16). Suporte operacional específico de Triton/FLA às arquiteturas RTX 4060 e RTX 5060 Ti só pode ser comprovado no primeiro run real.
- Os doubles offline NumPy cobrem o contrato matemático de separação prefixo/sufixo, shift causal, padding, CE chunked e gradientes LoRA em modelo minúsculo; quando `torch` está instalado, os testes CPU também comparam diretamente loss e gradientes da CE chunked e de `suffix_logprobs_interface` contra `torch.nn.functional.cross_entropy`/`log_softmax` com máscara e múltiplos tamanhos de chunk. Eles não substituem validação no hardware final.
- A construção upstream ainda instancia temporariamente a arquitetura completa em CPU antes do descarte do prefixo. A Fase B isolada evita carregar os pesos do prefixo dos shards, mas o RSS de pico inicial pode refletir essa instanciação.
- Em modo `all`, o carregamento completo em CPU continua necessário para a Fase A; o prefixo só é liberado depois do cache e da transição.
- O cache em SSD pode ser grande: aproximadamente `hidden_size * bytes_por_valor * max_seq_len` por exemplo no pior caso, fora labels/máscaras e overhead de arquivos.
- Estimativas estáticas não incluem fragmentação do alocador CUDA, workspaces específicos de Triton/cuDNN nem overhead do driver; o primeiro run real deve ser tratado como calibração medida.
