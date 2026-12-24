# F5 — Poda Vocabular Offline para Dory 2.0 (`dory2_vocab`)

Piloto offline em CPU para desenhar, auditar e validar planos determinísticos de poda vocabular (**32k** e **49k**) do **NVIDIA-Nemotron-Labs-Dory2.0-4B** (`Dory2ForCausalLM`, `vocab_size=131072`, `hidden_size=3072`, `tie_word_embeddings=false`, commit `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`), reutilizando `scripts/f5_prune_dory_checkpoint.py` e `scripts/f5_vocab_pruning_audit.py` sem modificar nem sobrescrever pesos.

## 1. Desenho experimental

- **Hipótese:** podar o vocabulário do Dory 2.0 de `131.072` para `K ∈ {32.768, 49.152}` — preservando todos os tokens especiais/controle (`0..999`, incluindo `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, etc.), os 256 tokens single-byte e os tokens mais frequentes do corpus SFT — economiza **0,94–1,125 GiB em BF16** (ou **0,23–0,28 GiB em 4-bit/NVFP4**) sem quebrar a estrutura BPE nem divergir dos logits restritos do modelo original.
- **Controle (baseline):** modelo Dory 2.0 com vocabulário completo (`V = 131.072`), avaliado sob o mesmo protocolo de amostragem, `loops` e `kv_mode`.
- **Braços candidatos:** `K = 32.768` (primário, maior economia) e `K = 49.152` (conservador, maior recall OOD).
- **Métricas (piloto CPU):**
  1. `special_tokens_preserved`: 100% dos tokens especiais obrigatórios mantidos e remapeados.
  2. `val_coverage`: cobertura de ocorrências e recall de IDs únicos no split de validação SFT (nunca usado na seleção).
  3. `dangling_merges`: obrigatoriamente `0` após filtragem da árvore de merges BPE.
  4. `vram_savings`: parâmetros removidos (`2 * (V - K) * 3072`), economia teórica em GiB (`bf16`, `int8`, `int4`) e MACs economizados no `lm_head`.
  5. `restricted_logit_parity`: `max_abs_diff <= 1e-5`, `argmax_exact_match == True` e `embed_row_exact_match == True` entre `lm_head` completo restrito a `keep_ids` e `lm_head[keep_ids]`.
- **Gate futuro em GPU (Step 2, herdado de `docs/f5/F5_VOCAB_PRUNING_SPEC.md`):** queda de `pass@1` OOD `<= 1 pp`, inflação média de tokens `<= +5%`, parse de `<think>` `>= 99%`, e medição real de VRAM/`tok/s` na lan house (RTX 4060 / 5060 Ti).

## 2. Economia teórica de VRAM (Dory 2.0, untied `embed_tokens` + `lm_head`)

| Alvo `K` | Linhas removidas | Parâmetros removidos | BF16 | INT8 | INT4 / NVFP4 |
|---|---:|---:|---:|---:|---:|
| `32.768` | `98.304` | `603.979.776` | `1,125 GiB` | `0,5625 GiB` | `0,2812 GiB` |
| `49.152` | `81.920` | `503.316.480` | `0,9375 GiB` | `0,4688 GiB` | `0,2344 GiB` |

## 3. CLI

Piloto autossuficiente com fixture BPE (100% CPU, offline):

```bash
python -m scripts.dory2_vocab --demo-fixture --output /tmp/dory2_vocab_demo.json
```

Piloto com corpus SFT JSONL (`{task_id, prompt, completion}`) e `tokenizer.json` local do Dory 2.0:

```bash
python -m scripts.dory2_vocab \
  --sft-jsonl data/sft_train.jsonl \
  --tokenizer-json /caminho/local/tokenizer.json \
  --targets 32768,49152 \
  --output results/dory2_vocab_plan.json \
  --pruned-tokenizer-dir results/pruned_tokenizers
```

Também aceita JSONL pré-tokenizado com campo `token_ids` (sem precisar instalar `tokenizers`).

## 4. Limites

- **Somente leitura / sem cirurgia de pesos:** este piloto não baixa nem modifica arquivos `.safetensors`; a cirurgia real + breve fine-tune de adaptação de tokenização fica para a etapa em GPU.
- **Fallback BPE stdlib:** sem o pacote `tokenizers`, `encode_text_stdlib` é uma aproximação BPE para fixtures e smokes; para contagens exatas de produção, use `tokenizers` com o `tokenizer.json` oficial ou passe `token_ids` gerados pelo tokenizer real.
- **Economia teórica vs. real:** em formatos 4-bit/NVFP4 o ganho absoluto é modesto (~0,23–0,28 GiB), e a inflação de tokens pode compensar parte do ganho de latência; valide sempre no gate OOD antes de adotar.
