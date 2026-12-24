# Dory2 suffix-only SFT LoRA

Frente de treino em duas fases para o `Dory2.0-4B-BF16`, criada para máquinas LAN com **8 GB de VRAM**. Ela não altera o treino BF16 completo de `lib/dory2_train.py`; o bloqueio `check_vram_fits_initialization` continua preservado e é reportado no preflight.

## Contrato arquitetural verificado

O Dory2 possui 52 camadas físicas:

- entrada: `layers[0:14]`;
- recorrência: `layers[14:38]`;
- saída/sufixo: `layers[38:52]`.

Não há skip-connection de `layers[0:38]` ou de `input_h` para o bloco de saída. O sufixo recebe exatamente o `state` final dos loops, `stream` derivado de `attention_mask`/`document_ids`, e `conds[num_loops]` (a linha `[256]` do condicionador para `num_loops=2`). O Dory2 não usa `position_ids`/RoPE, mas a ordem causal e o alinhamento de padding por `attention_mask` são obrigatórios.

A loss preserva o contrato upstream:

```text
hidden[..., :-1, :] contra labels[..., 1:]
ignore_index=-100
```

Labels de prompt e padding permanecem ignorados; apenas tokens assistant são supervisionados.

## Pipeline em duas fases

### Fase A — prefixo congelado

1. O checkpoint é carregado somente em CPU; o modelo completo nunca é movido para CUDA.
2. Apenas `embed_tokens`, `layers[0:38]`, `loop_conditioner`, `loop_seam` e `state_update` são movidos para GPU.
3. O forward é executado sob `torch.no_grad()` até `state` e `cond_out = conds[num_loops]`.
4. Cada exemplo é salvo em SSD como `.pt`; o manifesto JSON inclui identidade e SHA-256 por entrada.
5. Ao terminar, o prefixo retorna explicitamente para CPU, seguido de `gc.collect()` e `torch.cuda.empty_cache()` quando CUDA existe.

Com `--prefix-streaming`, a Fase A alterna os segmentos `0:14` e `14:38` para reduzir pico, mas aumenta transferências CPU↔GPU.

### Transição obrigatória

A Fase B nunca começa antes da descarga da Fase A. Essa ordem é implementada por `run_two_phase_pipeline` e registrada no resumo.

### Fase B — sufixo LoRA

1. Somente `layers[38:52]`, `norm_f` e `lm_head` são movidos para CUDA (~2,47 GiB BF16 de pesos base).
2. LoRA é aplicada apenas a lineares dentro de `layers[38:52]`.
3. `lm_head`, `norm_f` e todos os pesos base permanecem congelados.
4. `checkpoint_group_size` controla checkpointing por grupo no sufixo.
5. A cross-entropy é calculada em chunks FP32 por uma `torch.autograd.Function`, sem manter backward de logits `[B,T,V]` completo.
6. Entradas de cache são carregadas do SSD sob demanda por microbatch, evitando manter todo o cache na RAM.

## Alvos de hardware

| Perfil | VRAM presumida | RAM | Uso |
|---|---:|---:|---|
| `rtx5060ti-24gb` | 8 GB | 24 GB | padrão conservador (ver `docs/dory2/8gb.md`) |
| `rtx4060-32gb` | 8 GB | 32 GB | perfil alternativo LAN |

Exemplos:

```bash
python -m scripts.dory2_suffix --data train.jsonl --hardware-profile rtx5060ti-24gb
python -m scripts.dory2_suffix --data train.jsonl --hardware-profile rtx4060-32gb
```

Sem `--execute`, a CLI é sempre dry-run: valida dados/configuração, calcula identidade/preflight e não baixa pesos, não acessa LAN e não executa treino.

O preflight estima Fase A, Fase B, modelo residente em CPU e cache. Ele também mede, durante execução real, RSS máximo do processo e `torch.cuda.max_memory_allocated()` por fase, gravando amostras em `metrics.jsonl`.

## Execução real na LAN

Pré-requisitos locais, fora desta implementação offline:

- checkout completo do checkpoint BF16 em caminho acessível, por exemplo `/lan/models/Dory2-BF16`;
- `torch` CUDA compatível com as duas GPUs;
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

Continuar de adapter existente:

```bash
python -m scripts.dory2_suffix \
  --mode phase_b --execute \
  --data /lan/data/train.jsonl \
  --model-path /lan/models/Dory2-BF16 \
  --resume-adapter outputs/dory2_suffix/run01/suffix_lora_adapter.pt
```

`--allow-download` existe apenas como escape explícito. O caminho recomendado é `--model-path` local/LAN.

## Cache estrito

O manifesto cobre:

- `model_id`, `model_path`, `revision` e pin do AutoModel;
- `num_loops`, `max_seq_len`, `dtype` e `prefix_streaming`;
- `system_prompt`, `normalize_missing_think` e `split`;
- quantidade e hash rígido dos exemplos/token ids/máscaras/labels;
- shape e SHA-256 do `state` de cada arquivo.

Qualquer mudança incompatível ou corrupção de arquivo rejeita o reuso. Isso é intencional: misturar `state` de outro modelo, tokenizer, prompt ou número de loops produziria treinamento silenciosamente errado.

## Adapter LoRA

`suffix_lora_adapter.pt` contém somente tensores LoRA e metadados:

- faixa física `[38, 52]`;
- `num_loops`;
- `model_id` e `revision`;
- `r`, `alpha` e módulos alvo;
- nomes dos tensores.

A restauração valida metadados e exige igualdade exata dos tensores após o `copy_`. Não é um checkpoint completo nem inclui `lm_head`/`norm_f`.

## Interface futura para Dr. GRPO

`lib/dory2_suffix.py` expõe `suffix_logprobs_interface(state_batch, attention_mask, cond, suffix_module, labels, chunk_size=...)`.

Contrato previsto:

1. reutilizar o mesmo cache de `state` da Fase A;
2. executar apenas o sufixo para uma política LoRA;
3. retornar logprobs supervisionados com o mesmo shift causal da SFT;
4. usar o mesmo ponto de integração para `pi_ref`, `pi_old` e `pi_theta`, sem reexecutar o prefixo.

Essa interface é deliberadamente separada do loop SFT e ainda não implementa GRPO completo, amostragem, vantagens ou KL.

## Limitações atuais

- O caminho Torch real é implementação estática revisada contra o upstream, mas não foi validado nesta sessão com GPU, pesos reais ou dependências CUDA.
- Os doubles offline NumPy provam o contrato matemático de separação prefixo/sufixo, shift causal, padding, CE chunked e gradientes LoRA em modelo minúsculo, não substituem validação no hardware final.
- O carregamento inicial ainda instancia o modelo completo em CPU; por isso o orçamento exige RAM suficiente, embora nunca haja pico de modelo inteiro na GPU.
- O cache em SSD pode ser grande: aproximadamente `hidden_size * bytes_por_valor * max_seq_len` por exemplo no pior caso.
