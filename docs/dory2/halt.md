# Dory2.0 — Cabeça de Parada Treinável Pós-Output (F2)

Experimento offline em CPU para treinar e avaliar uma cabeça de parada por token sobre estados pós-bloco de saída (`h_out` e/ou sinais de confiança) no **Dory2.0-4B** (`14 + 24*K + 14 = 28 + 24*K` camadas efetivas, `K ∈ {1, 2, 3, 4}`).

## Hipótese

Tokens fáceis já convergem em profundidade rasa (`k_low`, ex.: `K=1`), de modo que `argmax(logits_low) == argmax(logits_high)`. Uma cabeça logística regularizada (`HaltHead`), treinada com rótulo `y = 1` para concordância entre `k_low` e `k_high` e calibrada por limiar em validação, consegue separar tokens que podem parar cedo de tokens que exigem loops extras, reduzindo o número esperado de camadas por token com perda controlada de concordância.

## Controle e Prevenção de Vazamento

- **Split por tarefa (`split_by_task`):** todos os tokens de um mesmo `task_id` ficam exclusivamente em `train`, `val` ou `test` (interseção vazia entre splits).
- **Normalização sem vazamento:** média e desvio-padrão das features são ajustados apenas em `train`; o limiar (`threshold`) é selecionado apenas em `val` e medido uma vez em `test`.
- **Baseline de controle:** preditor constante pela taxa positiva de `train` (`control_prior_brier`, `control_prior_log_loss`), além de comparar `loop_delta` vs. `probe_wasted`.

## Métricas e Custo de Camadas (`28 + 24*K`)

- Discriminação e calibração: `AUROC`, `Brier`, `LogLoss` e `ECE` (10 bins).
- Varredura de limiar: `exit_rate`, `exit_precision`, `answer_agreement` (`(1 - r) + r * prec`) e `accuracy_drop`. Em `gain`, esse campo legado representa preservação do alvo `y_gain`/ausência de ganho perdido, não concordância literal de `argmax`.
- Quando `correct_low`/`correct_high` existem no split avaliado, `evaluate_head` também reporta acerto real por token:
  - `accuracy_low` e `accuracy_high`: acerto usando sempre `k_low` ou sempre `k_high`.
  - `halt_accuracy`: acerto da política da cabeça (`correct_low` nos tokens parados; `correct_high` nos escalados).
  - `accuracy_delta_vs_low = halt_accuracy - accuracy_low` e `accuracy_delta_vs_high = halt_accuracy - accuracy_high`.
  - `gain_capture_rate`: fração dos casos `correct_low=0, correct_high=1` que foram escalados (não parados no nível raso).
- Proxy de camadas Dory2.0 (`K1=52`, `K2=76`, `K3=100`, `K4=124`):
  - `loop_delta`: escalar de `k_low` para `k_high` soma `24 * (k_high - k_low)` camadas.
  - `probe_wasted`: considera o bloco de saída descartado (`+14` camadas) ao escalar após sondar `h_out`.

## Supervisão opt-in por ganho de acerto (TaH2 2609.35748)

O padrão `--supervision argmax` preserva o contrato original: `label=1` representa concordância `argmax(logits_low) == argmax(logits_high)`. A opção `--supervision gain` é um piloto offline inspirado na supervisão por ganho de acerto (TaH2): os traces carregam `correct_low` e `correct_high`, ambos estritamente binários (`0`/`1`), e o alvo de parada é derivado sem usar gabarito como feature:

```text
y_gain = 0  se correct_low == 0 e correct_high == 1  (escalar gera ganho real)
y_gain = 1  caso contrário                              (parar não perde esse ganho)
```

Em `gain`, `label` pode estar presente para comparação com `argmax`, mas não é exigido nem usado como alvo. `correct_low`, `correct_high`, `label`, `passed`, `ground_truth`, `target_token` e demais campos oráculo ficam fora de `features`; a normalização usa somente `train`, a calibração do limiar usa somente `val`, e `test` permanece como holdout independente. O checkpoint serializa `supervision`; checkpoints antigos sem esse campo são carregados como `argmax`. Em `eval`, a supervisão é inferida do checkpoint.

## Formato de Entrada (`traces.jsonl`)

Cada linha representa um token com features extraídas pós-output. No contrato original (`argmax`), também há rótulo binário de concordância:

```json
{"task_id": "HumanEval/0", "token_idx": 12, "features": [0.41, -0.12, ...], "label": 1}
```

Contrato validado no carregamento: `task_id` não vazio, `label` estritamente binário (`0`/`1`, sem coerção de valores como `0.9`) no modo `argmax`, e `features` como vetor numérico não vazio, finito e de dimensão consistente. No modo `gain`, `correct_low` e `correct_high` são obrigatórios e estritamente binários; `label` é opcional. Esses campos de correção são usados apenas para derivar o alvo de supervisão e calcular métricas de acerto — nunca entram em `features`, `mean`/`std` ou calibração com `test`. Campos auxiliares/oráculo (`passed`, `ground_truth`, `target_token`, etc.) são preservados no registro, mas ignorados por treino, normalização, seleção de limiar e avaliação. Em `fit`, o split `test` deve ser não vazio; sem `test`, a CLI falha antes de treinar/calibrar/salvar checkpoint em vez de reportar métricas no próprio `val` usado para escolher o limiar.

Exemplo com ambos os alvos disponíveis para comparação offline:

```json
{"task_id": "HumanEval/0", "token_idx": 12, "features": [0.41, -0.12], "label": 1, "correct_low": 0, "correct_high": 1}
```

## Uso via CLI

Demo sintético em CPU (sem pesos nem GPU):

```bash
python -m scripts.dory2_halt --mode demo
```

Dry-run sintético do piloto TaH2/gain (doubles em CPU, sem pesos nem coleta real):

```bash
python -m scripts.dory2_halt --mode demo --supervision gain
```

Treino e avaliação offline em traces reais coletados pelo usuário:

```bash
python -m scripts.dory2_halt --mode fit --input results/traces_k1_k2.jsonl --checkpoint results/halt_k1_k2.json --k-low 1 --k-high 2 --output-json results/halt_fit.json
python -m scripts.dory2_halt --mode fit --supervision gain --input results/traces_correctness_k1_k2.jsonl --checkpoint results/halt_gain_k1_k2.json --k-low 1 --k-high 2 --output-json results/halt_gain_fit.json
python -m scripts.dory2_halt --mode eval --input results/traces_test.jsonl --checkpoint results/halt_k1_k2.json --output-json results/halt_eval.json
```

## Limites

- **Não confundir com economia real de inferência:** `layer_savings_vs_high` é uma proxy estrutural de contagem de camadas por token. Economia real de latência em GPUs da LAN (RTX 4060 / 5060 Ti, 8 GB VRAM) depende de overhead de kernel/batching, gerenciamento de KV (`per_loop`/`last_loop`) e suporte nativo no runtime (vLLM/`llama.cpp`).
- Concordância token-a-token (`argmax`) sob *teacher forcing* não garante automaticamente `pass@1` idêntico em geração autorregressiva livre (erros compostos).
- Este módulo não coleta estados internos nem baixa pesos do Dory2.0; exige traces pré-coletados para `fit`/`eval` real. Experimentos reais, serving e comparação de latência ficam a cargo do usuário.
- `correct_low`/`correct_high` permitem comparar acerto real por token com o proxy estrutural de camadas, mas não convertem essa proxy em economia de GPU. `gain_capture_rate` mede cobertura de oportunidades de ganho, não throughput, latência ou `pass@1` em geração livre.
