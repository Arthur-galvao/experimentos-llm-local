# Dory2.0-4B — Guia de Fine-Tuning SFT LoRA (`dory2_train`)

Este guia cobre o pipeline de SFT com LoRA para **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** (revisão `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`) usando a implementação oficial no **NVIDIA NeMo AutoModel** (`NVIDIA-NeMo/Automodel` @ `5ce6040c0b56a48999b97042c4f4cc0f5de63b41`).

## 1. Por que NeMo AutoModel (e não HF `AutoModel` nem nGPT)

- O Dory2.0-4B é um **modelo híbrido recorrente em loop** (`model_type="dory2"`, `Dory2ForCausalLM`), com **52 camadas** (14 entrada + 24 recorrentes executadas `K=1..4` vezes + 14 saída) misturando **Gated Delta Product (GDP)** (`linear_attention`), atenção GQA sem RoPE (`full_attention`) e **MLP squared-ReLU** (`up_proj`/`down_proj`, sem `gate_proj`).
- Ele **não** é nGPT legado (Dory 1.0) e **não** existe no `AutoModelForCausalLM` do `transformers`, nem possui `modeling_dory2.py` (remote code) no repositório Hugging Face.
- O caminho oficial suportado para treino/fine-tuning é `nemo_automodel.NeMoAutoModelForCausalLM` + `nemo_automodel.components._peft.lora.apply_lora_to_linear_modules`.

## 2. Limites reais de 8 GB VRAM (RTX 4060 / 5060 Ti 8GB + 32 GB RAM)

| Componente | Consumo real | Observação |
| --- | --- | --- |
| Pesos base BF16 (`model.safetensors.index.json`) | **7.67 GiB** (8.23 GB) | Excede a VRAM utilizável (~7.3–7.5 GiB) de uma GPU de 8 GB sozinho |
| LoRA (`r=16`, `attn_gdp_mlp`) + Adam (FP32) | ~0.25–0.45 GiB | Pequeno comparado aos pesos base |
| Ativações + logits (`seq=1024..2048`, `L=2`, `checkpoint_group_size=2`) | ~1.5–4.0 GiB | Escala com `max_seq_len` e `num_loops` |
| **4-bit BitsAndBytes QLoRA** | **Não suportado** | Verificado em `nemo_automodel/_transformers/model_init.py`: passar `BitsAndBytesConfig` desativa o loader customizado do Dory2 e cai no HF `AutoModel`, que falha. O script rejeita `--quantization 4bit` explicitamente. |

### O que funciona na prática na lan house

1. **GPU de 16 GB VRAM (ex.: RTX 5060 Ti 16 GB)**: roda SFT LoRA BF16 diretamente em 1 GPU com `--num-loops 2 --max-seq-len 1024 --checkpoint-group-size 2 --grad-accum 8`.
2. **GPU de 8 GB VRAM + 32 GB RAM (RTX 4060 / 5060 Ti 8 GB)**:
   - Use **`--cpu-offload`** (PyTorch FSDP2 `CPUOffloadPolicy`): mantém os pesos base na RAM do host (32 GB comportam ~16–24 GiB com LoRA) e traz blocos sob demanda para a GPU. É lento por gargalo de PCIe, mas viável sem inventar 4-bit.
   - Ou **FSDP2 multi-GPU** (2+ GPUs de 8 GB, ~3.84 GiB de pesos/GPU).

## 3. Formato de entrada (`--data`) e máscara assistant-only

JSONL padrão, um objeto por linha:

```json
{"task_id": "ex-001", "prompt": "Resolva 17 * 23.", "completion": "<think>\n17*20=340, 17*3=51, soma=391.\n</think>\n391"}
```

- O `completion` entra como **texto bruto do assistente incluindo `<think>...</think>`** (sem reabrir `<think>`).
- O formatador segue o `chat_template.jinja` oficial (`<|im_start|>system`, `<|im_start|>user`, `<|im_start|>assistant`, `<|im_end|>`).
- **Máscara assistant-only**: todos os tokens de sistema, usuário e cabeçalho `<|im_start|>assistant\n` recebem `label = -100`; a cross-entropy só incide sobre o `completion` + `<|im_end|>`.

## 4. Comandos

### Dry-run em CPU (sem GPU, sem baixar pesos)

```bash
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_dry \
  --max-steps 4 \
  --val-every 2 \
  --save-every 2 \
  --dry-run
```

Retomar do último checkpoint no dry-run ou treino real:

```bash
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_dry \
  --max-steps 6 \
  --resume auto \
  --dry-run
```

### Treino real em GPU (Linux + Python >= 3.11 + CUDA)

```bash
pip install -r requirements-dory2-train.txt

# Em GPU 16 GB (ex.: RTX 5060 Ti 16GB):
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_lora_l2 \
  --num-loops 2 --max-seq-len 1024 \
  --lora-r 16 --lora-alpha 32 --lora-preset attn_gdp_mlp \
  --checkpoint-group-size 2 --grad-accum 8 \
  --vram-gb 16 --resume auto

# Em GPU 8 GB + 32 GB RAM (com offload para RAM):
python -m scripts.dory2_train \
  --data dados/treino.jsonl \
  --output-dir outputs/dory2_lora_offload \
  --num-loops 1 --max-seq-len 512 \
  --lora-r 8 --checkpoint-group-size 1 --cpu-offload \
  --vram-gb 8 --resume auto
```

Também é possível rodar diretamente o recipe YAML exportado (`configs/dory2_train.yaml` ou `<output-dir>/nemo_automodel_recipe.yaml`) com o CLI `automodel` do NeMo AutoModel.

## 5. O que é testável em CPU vs. o que exige GPU

- **Testável em CPU (`pytest tests/test_dory2_train.py` e `--dry-run`)**: validação do schema JSONL, preservação de `<think>...</think>`, máscara assistant-only (`-100`), truncamento, split determinístico treino/val, rejeição de `--quantization 4bit`, estimador de VRAM, geração do YAML NeMo AutoModel, schedule cosseno, loop de dry-run (com `torch` se instalado ou fallback Python puro), validação e save/resume de checkpoints.
- **Exige GPU CUDA + `nemo-automodel` (Python >= 3.11)**: carregamento real dos pesos BF16 (7.67 GiB), kernels CUDA `fla` (GDP) e backward real nos 52 blocos recorrentes do `Dory2ForCausalLM`.
