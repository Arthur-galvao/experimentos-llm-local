# Dory2.0 — Piloto SFT Pareado: `baseline` vs `no_nothink` (`dory2_mix`)

Constrói, a partir das **mesmas linhas brutas de rollout TACO**, duas misturas de treino SFT usando o pipeline oficial `lib.dory2_data`:

- **`baseline`**: `exclude_nothink=False` (permite `<think></think>` quando o trace sem raciocínio é o mais econômico).
- **`no_nothink`**: `exclude_nothink=True` (exige `<think>` não vazio em 100% dos exemplos).

Ambas as misturas são **pareadas nos mesmos `task_id` e no mesmo split `train`/`val`** (`stable_split` por `prompt_hash`), preservando os rollouts brutos sem alteração e mantendo integralmente o anti-vazamento (holdout por `task_id`, hash exato de prompt e sobreposição 13-gram).

## CLI

```bash
python -m scripts.dory2_mix \
  --rollouts results/taco_rollouts_shard*.jsonl \
  --out-dir results/dory2_mix_pilot \
  --holdout data/holdout_eval.jsonl \
  --selection-policy min_tokens \
  --val-ratio 0.1 \
  --split-seed 42
```

Saídas geradas em `--out-dir`:
- `baseline/train.jsonl`, `baseline/val.jsonl`
- `no_nothink/train.jsonl`, `no_nothink/val.jsonl`
- `paired_report.json` (hashes SHA-256 das entradas brutas, `train_ids_sha256`/`val_ids_sha256`, perda de cobertura, taxas de blank-think e contagem de exemplos que realmente diferem entre os braços).

## Como alimentar o treino (`scripts.dory2_train`)

Use exatamente os mesmos hiperparâmetros, semente e orçamento de passos nos dois braços, trocando apenas `--data` e `--output-dir`:

```bash
# Braço 1: baseline (com nothink permitido)
python -m scripts.dory2_train \
  --data results/dory2_mix_pilot/baseline/train.jsonl \
  --output-dir outputs/pilot_baseline \
  --num-loops 2 --max-seq-len 1024 --seed 42

# Braço 2: no_nothink (exigindo <think> não vazio)
python -m scripts.dory2_train \
  --data results/dory2_mix_pilot/no_nothink/train.jsonl \
  --output-dir outputs/pilot_no_nothink \
  --num-loops 2 --max-seq-len 1024 --seed 42
```

## Controles e interpretação (não confundir seleção com efeito)

1. **Por que parear IDs e split**: sem pareamento, `no_nothink` perde tarefas que só passaram em modo `nothink` (`dropped_from_baseline_count` / `coverage_loss_vs_baseline_pct`), mudando a distribuição de dificuldade e o tamanho do dataset. Comparar datasets não pareados mistura **viés de seleção** (quais problemas ficaram) com o **efeito do tratamento** (treinar com `<think>` não vazio).
2. **Contraste efetivo**: verifique `paired.differing_completion_count` e `paired.baseline_blank_think_rate` em `paired_report.json`. Se quase nenhuma tarefa pareada tiver `nothink` no `baseline`, os dois braços são quase idênticos e a diferença medida será ruído.
3. **Efeito de comprimento**: `no_nothink` tende a ter `completion` mais longo (`no_nothink_mean_completion_chars` vs `baseline_mean_completion_chars`). Ao avaliar os checkpoints, relate acurácia (`pass@1`), tokens de saída e taxa de blank-think na avaliação OOD com o mesmo protocolo de inferência (`loops`, `kv_mode`, `seed`).

## Limites

- Se `coverage_loss_vs_baseline_pct` for alto, o conjunto pareado representa apenas o subconjunto que possui solução verificada com `<think>` não vazio; resultados não se extrapolam automaticamente para tarefas resolvidas apenas em `nothink`.
- `dory2_mix` não roda treino nem inferência e não baixa pesos; valida apenas dados e pareamento em CPU.

## Testes (CPU)

```bash
python -m pytest tests/test_dory2_mix.py -v
```
