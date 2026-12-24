# Dory2.0-4B — Guia de Fine-Tuning SFT LoRA (`dory2_train`)

Pipeline de SFT com LoRA para **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** (revisão `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`) usando a implementação oficial no **NVIDIA NeMo AutoModel** (`NVIDIA-NeMo/Automodel` @ `5ce6040c0b56a48999b97042c4f4cc0f5de63b41`).

## 1. Contratos verificados no código upstream

- **Arquitetura:** `Dory2ForCausalLM` (`model_type="dory2"`), 52 camadas (14 entrada + 24 recorrentes em `K=1..4` loops + 14 saída) com GDP (`linear_attention`), atenção GQA sem RoPE (`full_attention`) e MLP squared-ReLU (`up_proj`/`down_proj`, sem `gate_proj`). Não é nGPT legado e não existe em `transformers` `AutoModelForCausalLM` nem possui `modeling_dory2.py`.
- **`forward` e `num_loops`:** `Dory2ForCausalLM.forward(..., labels=..., num_loops=...)` aceita `num_loops` por passo e retorna `CausalLMOutputWithPast(loss=..., logits=...)` com cross-entropy deslocada (`ignore_index=-100`). Nosso loop extrai `output.loss` e tem fallback para calcular cross-entropy deslocada caso um wrapper retorne apenas `logits`.
- **Congelamento da base e LoRA:** `apply_lora_to_linear_modules` congela os pesos da base (`requires_grad=False`) e anexa `LinearLoRA` (`lora_A`, `lora_B`). O código verifica explicitamente que nenhum peso da base está treinável e salva **apenas** tensores `lora_*` nos checkpoints (nunca a base).
- **Revisão fixada:** `revision` é passado explicitamente tanto para `AutoTokenizer.from_pretrained` quanto para `NeMoAutoModelForCausalLM.from_pretrained`.
- **4-bit não suportado:** confirmado em `nemo_automodel/_transformers/model_init.py` — passar `BitsAndBytesConfig` desativa o loader customizado de `Dory2ForCausalLM` e cai no HF `AutoModel`, que falha. `--quantization 4bit` é rejeitado explicitamente.

## 2. Limites reais de 8 GB VRAM (RTX 4060 32 GB RAM / RTX 5060 Ti 24 GB RAM)

> Para o caminho operacional atual em 1 GPU de 8 GB (SFT **suffix-only LoRA** em 2 fases), veja [`suffix.md`](suffix.md). Para a análise aprofundada de treino completo (`layers[0:52]`: QLoRA NF4, FSDP2 CPU offload single-rank/multi-PC e RL desacoplado), veja [`8gb-training.md`](8gb-training.md).

- Os pesos BF16 em `model.safetensors.index.json` somam **7.67 GiB** (8,232,405,632 bytes) sozinhos.
- No carregamento single-GPU (`NeMoAutoModelForCausalLM.from_pretrained`), o modelo inteiro é materializado em `cuda:0` na inicialização — **não cabe em 1 GPU de 8 GB VRAM** (~7.3–7.5 GiB utilizáveis). Por isso `load_real_dory2_model_and_tokenizer` executa preflight de VRAM e recusa iniciar antes do OOM.
- **Experimento pendente (não implementado nem prometido):** offload por bloco/CPU em 8 GB VRAM exigiria inicializar `torch.distributed` + `DeviceMesh` + `meta` init + FSDP2 `CPUOffloadPolicy` *antes* da carga dos pesos. Esse caminho não está implementado aqui.
- **Caminho viável para treino real:** GPU com **>= 16 GB VRAM** (ex.: RTX 5060 Ti **16 GB**, L4 24 GB, A100) ou FSDP2 multi-GPU. Mesmo em 16 GB, o consumo real depende de `max_seq_len`, `num_loops` e `checkpoint_group_size` e ainda não foi medido em GPU neste ambiente.

## 3. Formato de entrada (`--data`) e máscara assistant-only

JSONL padrão, um objeto por linha:

```json
{"task_id": "ex-001", "prompt": "Resolva 17 * 23.", "completion": "<think>\n17*20=340, 17*3=51.</think>391"}
```

- `completion` é texto bruto do assistente, preferencialmente no formato canônico `<think>...</think>resposta`; um `<think>` inicial é estrutural e tags posteriores na resposta podem ser texto literal de código.
- Todos os tokens de sistema, usuário e `<|im_start|>assistant\n` recebem `label = -100`.
- Somente sequências assistant supervisionadas **até o terminador final** entram no treino: o exemplo precisa caber em `--max-seq-len` até `<|im_end|>`/EOS. Antes de acrescentar terminador, completions brutas já truncadas são rejeitadas: `<think>` inicial sem `</think>`, `</think>` sem resposta final, completion vazia ou composta só por terminador. `encode_sft_example` falha nesses casos e o dataset registra `skipped_invalid_completion` com `invalid_completion_reasons`. Respostas sem `<think>`, `<think></think>` seguido de resposta e menções literais de tags em código fora da abertura estrutural continuam válidas. Um `<|im_end|>` citado dentro do raciocínio não fecha a resposta; apenas a ocorrência final do completion formatado conta. Exemplos cortados por `max_seq_len` no meio de `<think>`, sem resposta ou sem terminador são descartados, nunca parcialmente supervisionados. Se o corte ocorrer apenas depois do terminador final (por exemplo na quebra de linha final), a sequência supervisionada já está completa e o exemplo pode ser mantido, com `kept_truncated` registrado; o resumo também reporta `skipped_truncated_incomplete`, `skipped_zero_supervised`, `skipped_missing_terminator` e `discarded_total`. Se todo o split de treino for descartado, a execução falha explicitamente com esse breakdown.
- Micro-batches (`--micro-batch-size`) aplicam right-padding (`pad_token_id`, `attention_mask=0`, `labels=-100`).
- Grupos parciais no final da época são executados com escala `1 / len(grupo)` (sem descarte).
- `--resume` restaura `(step, epoch, next_group_idx)` e continua no próximo dado não visto da permutação determinística da época, respeitando `--max-steps`.

## 4. Comandos

### Dry-run em CPU (usa o mesmo loop unificado de treino, sem GPU e sem pesos)

```bash
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_dry \
  --micro-batch-size 2 --grad-accum 2 \
  --max-steps 4 --val-every 2 --save-every 2 \
  --dry-run

# Retomar sem repetir os primeiros exemplos:
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_dry \
  --micro-batch-size 2 --grad-accum 2 \
  --max-steps 6 --resume auto --dry-run
```

### Treino real em GPU >= 16 GB VRAM (não executado nesta VM CPU)

```bash
pip install -r requirements-dory2-train.txt  # requer Linux + CUDA + Python >= 3.11

python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_lora_l2 \
  --num-loops 2 --max-seq-len 1024 \
  --micro-batch-size 1 --grad-accum 8 \
  --lora-r 16 --lora-alpha 32 --lora-preset attn_gdp_mlp \
  --checkpoint-group-size 2 --vram-gb 16 --resume auto
```

`configs/dory2_train.yaml` e o arquivo exportado por `--export-nemo-yaml` são **templates de referência** (não executáveis diretamente no CLI `automodel` sem adicionar `dataset`/`dataloader`).

## 5. O que foi testado em CPU vs. o que permanece pendente de GPU

- **Testado em CPU (`pytest tests/test_dory2_train.py`):** schema JSONL, `<think>...</think>`, máscara assistant-only, descarte de `<think>`/completion truncado antes do terminador sem supervisão parcial, preservação do caso truncado apenas depois do terminador e falha explícita quando todo o treino é descartado, `collate_microbatch` com padding, execução do último grupo parcial, continuidade de cursor em `--resume` e limite `--max-steps`, extração de `loss` e fallback por `logits`, repasse de `num_loops` e `revision`, verificação de base congelada e salvamento exclusivo de `lora_*`, rejeição de `--quantization 4bit` e preflight de VRAM na inicialização (< 8.67 GiB recusado).
- **Não testado (exige GPU CUDA >= 16 GB + Python >= 3.11 + `nemo-automodel`):** download/carga real dos pesos BF16, kernels `fla` e convergência/pico real de VRAM em hardware.
