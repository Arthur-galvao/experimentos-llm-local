# Gate Final de Promoção — Dory2.0 (`dory2_gate`)

Módulo de decisão final (`lib/dory2_gate.py` e `python -m scripts.dory2_gate`) sobre relatórios pareados de `scripts.dory2_report` e/ou arquivos JSONL pareados de avaliação.

## Desenho Experimental

- **Hipótese:** um braço candidato (ex.: `last_loop`, roteamento de loops ou compressão/fine-tune) reduz em **>= 50%** os tokens totais de geração (`completion_tokens`) sem degradação de `pass@1` em relação ao baseline sob o mesmo protocolo pareado.
- **Controle (baseline):** braço Dory2.0 de referência avaliado no mesmo conjunto de `(benchmark, task_id, seed)` e mesmo protocolo (`eval_protocol`).
- **Métricas e critérios por benchmark obrigatório:**
  - **Qualidade:** `pass@1(candidato) >= pass@1(baseline) - acc_tol` (padrão `acc_tol = 0.0`).
  - **Economia de geração:** `1 - sum(completion_tokens_cand) / sum(completion_tokens_base) >= 0.50` (`--min-token-savings`).
  - **Incerteza:** intervalo de confiança pareado (bootstrap de `dory2_report`) sem queda além de `--max-ci-drop` (padrão `0.05`) e sem regressão significativa no teste exato de McNemar (`delta < 0` e `p < 0.05`). Com `--strict-ci`, exige o IC inteiro acima dos limiares. Limitação: o bootstrap trata seeds como unidades independentes; correlação entre seeds pode tornar o IC otimista.
  - **Truncamento e vazios:** `truncated_rate <= 0.05` (e `<= baseline + 0.02`) e `empty_rate <= 0.05`.
  - **Cobertura, cap e protocolo por suíte:**
    - `custom_v4_full`: `n = 504` IDs canônicos de `lib.custom_bench`, `cap = 81920` tokens. Esta é a suíte de gate.
    - `custom_v4` quick: `n = 126` IDs canônicos; é sempre piloto (`PILOT_ONLY`) e nunca promove, mesmo com cap alto.
    - `humaneval+`: `n = 164`, `cap = 16000` tokens, com protocolo oficial EvalPlus (`evalplus_base_plus_v1`).
    - `mbpp+`: `n = 378`, `cap = 16000` tokens, com protocolo oficial EvalPlus (`evalplus_base_plus_v1`).
    - `lcb_v6_quick`: `n = 200`, `cap = 16000` tokens; é sempre piloto, mesmo com cobertura completa e protocolo oficial.
    - `lcb_v6_full`: `n = 1055`, `cap = 16000` tokens; só pode participar do gate com cobertura completa e protocolo oficial demonstrável (`lcb_official_all_tests_v<N>` completo, com `N` numérico canônico `>= 2` (v1, vX, v02, sufixos ou versão ausente são inválidos)). Caso contrário é piloto e nunca promove.
  - O cap precisa estar observado nos JSONLs brutos dos **dois braços** (`max_tokens` ou `max_new_tokens`, inclusive aninhados). Repetições concordantes são normalizadas; contradições ou valores malformados invalidam a entrada. O cap efetivo é o menor cap observado entre baseline e candidato, então `baseline=2048` contra `candidate=81920` não pode promover. Cap ausente, incompleto ou inferior ao esperado falha o cheque `cap` e bloqueia promoção. `--cap BENCH=CAP` é apenas conservador: pode reduzir o cap efetivo, mas nunca eleva um cap observado menor nem supre um cap ausente.
  - Benchmarks fora do registro explícito do gate não promovem; mesmo que suas métricas passem, são classificados como piloto. Aliases controlados existem apenas para nomes canônicos registrados.
  - Para `humaneval+` e `mbpp+`, o gate usa `by_benchmark[b]["protocol"]` do relatório e rejeita protocolos `fallback`, `base-only`, `hf_dataset` ou `unknown`; somente o protocolo diferencial oficial EvalPlus é aceito. Nomes sem `+` (`humaneval`, `mbpp`, `humaneval_plus`, `mbpp_plus` etc.) não são aliases válidos das suítes plus.
- **Piloto separado (`PILOT_ONLY`):** qualquer rodada marcada com `--pilot`, benchmark não registrado, `lcb_v6_quick`, `lcb_v6_full` sem protocolo oficial completo, a suíte quick `custom_v4` (`n = 126`), ou uma rodada de gate com cobertura/cap limitado é classificada como `PILOT_ONLY` (código de saída `3`) e **nunca** é promovida como resultado de gate final. Cap completamente ausente é evidência insuficiente e resulta em `REJECT`, não em promoção.
- **Integridade da evidência (fail-closed):** quando JSONLs brutos são fornecidos, o gate recalcula o relatório completo e rejeita qualquer divergência de `evidence_sha256` ou estrutura/métricas — inclusive adulteração com o mesmo número de linhas. Linhas faltantes, excedentes ou de braços externos/incompletos fora do pareamento baseline-candidate bloqueiam a decisão (código `2` na API/CLI). Um relatório sem os JSONLs brutos também não pode promover (`REJECT`), pois a evidência não está ligada ao resultado.
- **Marcadores não promovíveis:** qualquer linha de qualquer braço com `synthetic=true`, `pilot_only=true`, `dry_run=true`/`dry-run=true` ou marcador de demo truthy é contada no hash canônico da evidência e força `REJECT`. Isso inclui o braço baseline; baseline sintético não valida comparação oficial.
- **Cobertura por seed e identidade canônica:** cobertura agregada não basta. Para `custom_v4`/`custom_v4_full`, cada seed precisa cobrir o conjunto completo de IDs canônicos derivados de `lib.custom_bench`; seeds complementares parciais ou IDs falsos com a mesma contagem não promovem.
- **Auditoria de falhas (AutoFA):** classifica falhas em `harness_bug` (`special_token_leak`, `empty_code_extraction`, `truncation`) vs `model_fault` (`premature_nothink`, `ultra_short_cot`, `repetition_4gram_loop`, `syntax_error`, `logic_or_runtime_fail`) quando os JSONLs brutos são fornecidos; com apenas `--report`, resume truncamentos e vazios do relatório.
- **Lacuna SciCode:** registra explicitamente `scicode_gap` (65 problemas / 288 subproblemas, tolerância catalogada `-2 pp`). Quando ausente, aparece como `MISSING_GAP` (e bloqueia promoção com `--require-scicode`).

## Uso via CLI

```bash
# Direto sobre JSONLs pareados (executa pareamento + AutoFA + gate)
python -m scripts.dory2_gate \
  --baseline k2_base \
  --candidate k2_cand \
  --summary \
  -o results/gate_final.json \
  results/custom_v4_full.jsonl results/he_plus.jsonl results/mbpp_plus.jsonl

# Sobre relatório já gerado por scripts.dory2_report (anexando JSONLs brutos para cap observado e AutoFA)
python -m scripts.dory2_gate \
  --report results/report_k2.json \
  --summary \
  results/custom_v4_full.jsonl results/he_plus.jsonl results/mbpp_plus.jsonl
```

Códigos de saída: `0` = `PROMOTE`, `1` = `REJECT`, `3` = `PILOT_ONLY`, `2` = erro de validação/entrada.

## Limites

- Se o gate receber apenas `--report` (sem JSONLs brutos), a decisão falha fechada como `REJECT`: cap, hash de evidência, marcadores e AutoFA não podem ser verificados contra as linhas imutáveis. Entrada incompleta nunca promove.
- O runner `dory2_eval` atual cobre `custom_v4`/`custom_v4_full`, `humaneval+` e `mbpp+`; `scicode` permanece como lacuna catalogada até existir runner Dory2 dedicado.
- Testes executados em CPU sobre dados sintéticos; não substitui a execução real em GPU do gate completo.
