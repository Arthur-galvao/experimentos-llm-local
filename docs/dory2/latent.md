# Dory2.0 — Protótipos CPU de Feedback Latente (F4 Coconut) e Alinhamento/Evolução Ortogonal (F6)

**Status:** protótipo CPU (0 GPU / 0 pesos baixados), **condicional após F1–F3 saturarem**.
Módulos: `lib/dory2_latent.py`, `scripts/dory2_latent.py`, `tests/test_dory2_latent.py`.
Specs base reaproveitadas e adaptadas: `docs/f4/F4_SPHERICAL_COCONUT_SPEC.md` e `docs/f6_evolution/SPHERICAL_EVOLUTION_PLATONIC_SPEC.md`.

## 1. Adaptação explícita para a geometria Dory2.0 (sem nGPT)

Diferente da Dory 1.0 (nGPT na hiperesfera unitária `S^{2559}` via `justnorm`/`slerp_alpha`), o **NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16** (`config.json` SHA `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`) é um decoder híbrido **euclidiano com RMSNorm** (Gated DeltaProduct + GQA + MLP ReLU²):

- `hidden_size = 3072`, `intermediate_size = 12288`, `vocab_size = 131072` (`tie_word_embeddings = false`).
- `n_input_layers = 14`, `n_recurrent_layers = 24`, `n_output_layers = 14` (`52` camadas; efetivas por token `28 + 24 * K`, `K ∈ {1..4}`).
- `loop_conditioning_hidden_size = 256`, `loop_adapter_rank = 256`, `loop_input_mixing = true`, `rms_norm_eps = 1e-5`.
- Slots de atenção cheia (`full_attention`): 2 entrada + 3 recorrentes + 1 saída (`kv_mode="last_loop"` mantém KV de atenção plano em `K`; `per_loop` multiplica os 3 slots recorrentes por `K`). Estados GDP são constantes no comprimento da sequência.

Consequências geométricas implementadas:
- **F4:** usa projeção euclidiana de baixo posto `W_lat = I + B @ A` seguida de `rms_match` (norma L2 `~sqrt(3072) * target_rms`), **não** `justnorm` unitário.
- **F6:** centraliza e aplica `rms_norm` antes de Procrustes (`O(d)` ou `SO(d)`), reportando `rms_ratio_mean` para detectar deriva de escala ausente em nGPT; rotações Cayley de baixo posto operam em `O(N·d·r + r³)` via Woodbury (executáveis em `d=3072` na CPU).

## 2. Hipóteses, Controles e Gate Condicional

- **Gate condicional:** F4 e F6 só entram em GPU se **F1–F3 saturarem** (curva Pareto de F4 estritamente à esquerda de F3 em igual `pass@1`; ganho de F6 acima do controle nulo/aleatório).
- **F4 (Coconut):**
  - *Hipótese:* `K` passos de feedback latente (`z_{t+1} = rms_match(W_lat(h_t))`) preservam direção/posto efetivo e substituem blocos de `<think>` com custo `(K+2)·(28+24L)` subcamadas.
  - *Controles obrigatórios:* `random_control` (ruído gaussiano com mesmo RMS) e `zero_control` (`z=0`) sobre os mesmos estados iniciais.
  - *Métricas:* `final_vs_init_cosine`, `step_cosine_mean`, `rms_drift_ratio`, `final_effective_rank`, `extra_sublayers_per_episode`, `extra_full_attn_kv_bytes`.
- **F6 (Alinhamento Ortogonal & Evolução):**
  - *Hipótese:* pares de estados (`h_in/h_out`, loops `K1/K2`, ou checkpoints) exibem alinhamento ortogonal (`Procrustes` / `CKA` linear) significativamente acima de pareamento permutado, e mutações `SO(d)` via Cayley melhoram alinhamento preservando RMS.
  - *Protocolo obrigatório:* split determinístico treino/teste (`train_frac=0.5` por padrão, partições não vazias). `Q` de Procrustes e a cadeia Cayley `SO(d)` são ajustados somente no treino; médias de centralização vêm apenas do treino; métricas `test_*`/`oos_*` são a avaliação fora da amostra.
  - *Controle obrigatório:* controle nulo com linhas de `Y` permutadas independentemente dentro de treino e teste (`permuted_control`), repetindo o mesmo protocolo treino→teste e orçamento de busca.
  - *Métricas:* `train_mean_cos_before/after`, `test_mean_cos_before/after`, `train/test_rel_error_before/after`, `train/test_linear_cka`, `orthogonality_err`, `det_q`, `train/test_rms_ratio_mean`, `test_gain_cos_over_control`, `test_gain_cka_over_control`; na evolução, `train/test_init_cosine`, `train/test_best_cosine` e `test_gain_over_permuted`.

## 3. Uso via CLI

Demo sintética completa (F4 + controles + F6 Procrustes + evolução Cayley):

```bash
python -m scripts.dory2_latent --mode demo --dim 64 --samples 32 --enforce-so --train-frac 0.5
```

Com estados reais exportados (`.npz` com chaves `states`, `states_a`/`states_b` ou `h_in`/`h_out`; ou `.jsonl` com `state` ou `state_a`/`state_b`):

```bash
python -m scripts.dory2_latent --mode f4 --states states.npz --k-latent 4 --loops 2 --kv-mode last_loop
python -m scripts.dory2_latent --mode f6 --states pairs.npz --enforce-so --evolve --output-json report.json
```

## 4. Testes (CPU)

```bash
pytest tests/test_dory2_latent.py
```

## 5. Limitações

- O passo recorrente da demo F4 (`make_demo_recurrent_step`) é um proxy leve de CPU (sem pesos do Dory2.0); a validação real exige extração de hidden states (`h_in`, `h_out`) via NeMo AutoModel ou fork vLLM em GPU.
- Procrustes SVD denso custa `O(d³)` (`d=3072` é viável offline em CPU, mas lento para loops internos); use `cayley_low_rank_rotate` (`O(N·d·r + r³)`) para iteração em `d=3072`.
- Nenhuma afirmação de ganho de `pass@1` é feita aqui: este módulo fornece apenas a base matemática, controles falsificáveis e contrato de estados exportados.
