# Guia rápido: `dory2_report` (Estatística Pareada e Pareto)

Módulo de agregação e comparação estatística estritamente pareada para resultados JSONL de avaliações do **Dory2.0-4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, loops elásticos `1..4` e modos de KV como `last_loop`), em Python >=3.10 usando apenas biblioteca padrão.

## Arquivos

- Biblioteca: `lib/dory2_report.py`
- CLI: `scripts/dory2_report.py` (`python -m scripts.dory2_report`)
- Testes CPU: `tests/test_dory2_report.py`

## Esquema de entrada (Resultado JSONL)

Um registro JSON por linha e por tarefa:

```json
{
  "task_id": "humaneval/0",
  "benchmark": "humaneval",
  "arm": "dory2_k2_lastkv",
  "seed": 0,
  "passed": true,
  "prompt_tokens": 128,
  "completion_tokens": 240,
  "reasoning_tokens": 140,
  "elapsed_s": 1.85,
  "truncated": false,
  "empty": false,
  "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
  "loops": 2,
  "kv_mode": "last_loop",
  "protocol": "evalplus_v1"
}
```

- `reasoning_tokens` aceita `int >= 0` ou `null` (desconhecido).
- Campos opcionais de protocolo (`protocol`, `eval_protocol`, `protocol_version`, `dataset_version`, `harness`) são usados para impedir mistura de protocolos. Os caps `max_tokens`/`max_new_tokens` são normalizados recursivamente em qualquer nível do JSON; aliases repetidos só são aceitos quando todos os valores são iguais, enquanto valor malformado ou contraditório invalida a linha. Eles entram na configuração de geração e no hash de evidência, mas não definem a identidade do protocolo: uma assimetria baseline/candidate deve chegar ao gate para comparação explícita.
- Metadados de topo opcionais (`host`, `gguf_sha256`, `ctx_size`, `gpu_layers`, `cache_type_k`, `cache_type_v`, `shard_index`, `num_shards`) e marcadores de evidência (`synthetic`, `pilot_only`, `dry_run`/`dry-run`, `demo`) entram no hash canônico da linha/relatório.

## Uso via CLI

```bash
# Exporta JSON para stdout
python -m scripts.dory2_report --baseline k1 --candidate k2 results/k1.jsonl results/k2.jsonl

# Exporta JSON para arquivo e imprime resumo legível em stderr
python -m scripts.dory2_report \
  --baseline k1 \
  --candidate k2 \
  --n-boot 2000 \
  --ci-level 0.95 \
  --boot-seed 0 \
  --summary \
  -o results/report_k1_vs_k2.json \
  results/all_arms.jsonl
```

Opções úteis:
- `--strict-single-protocol`: falha se benchmarks diferentes usarem protocolos diferentes (por padrão, protocolos distintos *entre* benchmarks geram aviso e são mantidos separados em `by_benchmark`, enquanto mistura *dentro* do mesmo benchmark ou par é sempre rejeitada).

## Regras de validação

1. **Pareamento estrito**: chave `(benchmark, task_id, seed)`. Pares faltantes em `--baseline` ou `--candidate` são rejeitados (`MissingPairError`, código de saída `2`).
2. **Sem duplicatas**: chaves `(arm, benchmark, task_id, seed)` duplicadas no mesmo arquivo ou entre arquivos são rejeitadas (`DuplicateKeyError`).
3. **Sem mistura de protocolos**: baseline e candidate precisam ter o mesmo protocolo em cada par e dentro de cada benchmark (`ProtocolMismatchError`).
4. **Controles de runtime pareados**: quando presentes, `host` (alias anonimizado), `gguf_sha256`, `ctx_size`, `gpu_layers`, `shard_index` e `num_shards` precisam existir nos dois lados do par e ter o mesmo valor; presença assimétrica ou divergência é rejeitada. Assim shards invertidos não contaminam latência. `cache_type_k`/`cache_type_v` precisam ser constantes dentro de cada `(arm, host)`, permitindo diferenças legítimas entre máquinas distintas.
5. **Resumo de evidência por seed**: `by_benchmark[*].seed_coverage` expõe contagens e hashes dos `task_id` por seed. Seeds complementares que só completam a suíte na união ficam `consistent_task_set_across_seeds=false` e não devem ser tratados como evidência oficial completa.
6. **Hash de evidência**: `evidence_sha256` cobre todas as linhas de entrada em JSON canônico, incluindo flags `synthetic`, `pilot_only`, `dry_run`/`dry-run`, `demo` e telemetria de runtime; alterar uma linha sem mudar o total de registros muda o hash.
7. **Zeros e desconhecidos**: divisões por zero (ex.: `0` acertos em `completion_tokens_per_pass` e `seconds_per_pass`, ou `0` tokens/segundos no baseline em razões) e campos ausentes/`null` (`reasoning_tokens: null`) retornam `null` no JSON (nunca `NaN`/`Infinity`).

## Métricas exportadas no JSON

Para `overall` e para cada benchmark em `by_benchmark`:
- **Por braço**: `pass_at_1` (com IC Wilson 95%), `truncated_rate`, `empty_rate`, médias/medianas de `completion_tokens`, `total_tokens`, `reasoning_tokens` (com contagem de conhecidos/desconhecidos) e `elapsed_s`, além de `completion_tokens_per_pass`, `total_tokens_per_pass`, `reasoning_tokens_per_pass`, `seconds_per_pass`, `passes_per_1k_completion_tokens` e `passes_per_second`.
- **Pareadas (`candidate - baseline`)**: teste exato bicaudal de **McNemar** (`both_passed`, `baseline_only`, `candidate_only`, `both_failed`, `p_value_exact`, `chi2_cc`) e **bootstrap pareado** com IC para deltas de `pass@1`, `trunc`, `empty`, tokens, latência, razões de tokens/tempo e deltas de tokens/segundos por acerto. Limitação: o bootstrap trata cada par `(benchmark, task_id, seed)` — inclusive seeds distintas — como unidades independentes; se seeds forem correlacionadas por modelo, host ou desenho experimental, os intervalos podem ser otimistas e devem ser interpretados como aproximação pareada, não como modelo hierárquico de seeds.
- **Pareto**: fronteiras (`pass_vs_completion_tokens`, `pass_vs_elapsed_s`, `pass_vs_tokens_and_elapsed_s`) sobre todos os braços elegíveis com o mesmo conjunto exato de chaves e protocolo, e relação `candidate_vs_baseline` (`candidate_dominates`, `baseline_dominates`, `tradeoff`, `equal`).

## Testes

```bash
python3 -m pytest -q tests/test_dory2_report.py
```
