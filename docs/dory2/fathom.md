# Dory2.0-4B — Piloto Fathom Code (`dory2_fathom`)

Implementa um piloto de **Fathom Code sem Think-Guard**: em vez de usar `logit_bias` para impedir `</think>` precoce, o modelo é instruído a representar o raciocínio como **código/pseudocódigo conciso** (`# SPEC`, `# INV`, `# PLAN`, `# EDGE`), integrado a `lib.dory2_eval.run_eval` por `generate_fn` e com JSONL compatível com `lib.dory2_report`.

A implementação fica em `lib/dory2_fathom.py` e `scripts/dory2_fathom.py`; testes CPU em `tests/test_dory2_fathom.py`. Este guia também é o **protocolo operacional para executar o experimento real na LAN** (PCs com 8 GB VRAM + 32 GB RAM). Nenhum resultado real de GPU/LAN está incluído aqui.

## Motivação e relação com Dory 1.0

O pedido original foi explorar o “Fathom Code” como uma forma de economia **sem o Think-Guard**, usando um fluxo linear de planejamento em pseudocódigo e compressão de CoT — inclusive inspiração na compressão agressiva do experimento B v7.

O histórico Dory 1.0 impõe cautela:

- `F1c + Think-Guard 16` já é o resultado positivo verificado: HE+ **91,46%** (+1,22 pp vs Base) a **2,46×** menos tokens e MBPP+ **78,57%** (empate) a **2,39×** menos tokens, com 0% empty-CoT/truncamento.
- O **Fathom-Code LoRA** foi um resultado negativo honesto: **70,73% HE+** e **56,61% MBPP+**, apesar de **15,50×/16,35×** menos tokens e 0% empty/trunc. A compressão para ~115–122 tokens mediana de CoT cruzou o piso de computação serial necessário para resolver as tarefas.
- Portanto, este piloto **não assume** que “mais compressão” é ganho. Ele mede separadamente compressão, custo total e `pass@1`; a pergunta é se prompting/pseudocódigo conciso, sem retreino e sem guarda, fica à esquerda da baseline sem repetir a perda de ~20 pp do LoRA.

## Braços

Todos os braços usam a mesma amostragem oficial Dory2 (`temperature=1.0`, `top_p=0.95`, `seed=42`), o mesmo servidor/modelo/quantização/offload e **nenhum `logit_bias`/Think-Guard**.

| Braço | Fases | Intervenção |
|---|---:|---|
| `baseline_k2` | 1 | Baseline padrão; nenhum prompt Fathom adicional. |
| `fathom_k2` | 1 | Prompt de sistema Fathom: raciocinar dentro de `<think>...</think>` em pseudocódigo conciso e emitir Python final depois. |
| `fathom_plan_k2` | 2 | Fase 1 gera somente plano Fathom (`plan_max_tokens`); Fase 2 recebe **o prompt original completo + o plano** e gera o Python final. |

A variante de 2 fases é estritamente um fluxo linear `plano -> código`: o plano é produzido separadamente e depois usado como contexto. Não há lateralização nem pensamento arbóreo neste piloto; essas ideias pertencem a um piloto separado. O fluxo pode reduzir tokens de decode, mas adiciona re-prefill; por isso o custo precisa ser contabilizado por inteiro.

## O que está sendo comprimido — e o que não está

Não misturar estas quatro quantidades:

1. **Compressão de contexto/prefill:** tamanho do prompt ou do contexto reutilizado. No `fathom_plan_k2`, a Fase 2 causa re-prefill do prompt original e do plano; isso é custo, não economia.
2. **Compressão de decode/CoT:** quantidade de tokens gerados como raciocínio/plano. O Fathom Code ataca principalmente esta dimensão.
3. **Custo total:** soma de prefill + decode + fases extras + tempo. Em `fathom_plan_k2`, `prompt_tokens` soma as duas fases, `completion_tokens` soma plano e código final, `reasoning_tokens` contabiliza o plano e qualquer reasoning reportado na fase final, e `elapsed_s` soma as fases.
4. **Qualidade funcional:** `pass@1` medido somente pela resposta Python final em sandbox OOD. Reduzir tokens com queda grande de `pass@1` não é vitória de Pareto.

O sidecar `--phase-log` registra, por geração em modo 2-fases: `phase1_prompt_tokens`, `phase1_completion_tokens`, `phase2_prompt_tokens`, `phase2_completion_tokens`, `extra_prompt_tokens`, `extra_completion_tokens`, tempos por fase, truncamento por fase, `plan_chars`, razão textual de compressão e preservação de âncoras de requisito.

## Segurança e preservação do requisito

O plano Fathom é **somente texto**. A implementação:

- nunca chama `eval`, `exec`, `subprocess` ou equivalente sobre o plano;
- faz apenas validação estática/textual: não-vazio, vazamento de tags `<think>`, tamanho/compressão, presença de âncoras como nomes de função extraídos do prompt e tokens textualmente perigosos;
- envia à Fase 2 o **prompt original completo** antes do plano, para evitar perda do requisito;
- permite que somente o conteúdo final retornado por `run_eval` siga para `lib.sandbox` via `evaluate_candidate`.

Mesmo um plano contendo texto como `subprocess...` não é executado. Ele é copiado como contexto não confiável para a fase final; o sandbox nunca recebe o plano isoladamente como candidato.

## Protocolo operacional LAN (8 GB VRAM + 32 GB RAM por PC)

### 1. Invariantes obrigatórios do experimento

Para que a comparação seja pareada e interpretável, **não varie** estes fatores entre braços:

- mesmo benchmark e mesma lista/ordem de `task_id`s;
- mesma seed (`42`), temperatura (`1.0`), top-p (`0.95`);
- mesmo `loops=2` e mesmo `kv-mode` (`last_loop` recomendado; `per_loop` é aceitável se idêntico em todos);
- mesmo servidor, commit do runtime, checkpoint/quantização, contexto, offload (`--ngl`), batching e concorrência;
- mesmo teto total de tokens de saída por tarefa por braço;
- cada PC executa **todos os braços no mesmo shard**. Não coloque um braço inteiro em um PC e outro braço em outro PC: isso confunde hardware com intervenção.

`--loops` e `--kv-mode` no CLI de avaliação também entram na integridade de retomada e no JSONL; no `llama.cpp`, os valores efetivos são fixados na subida do servidor via `--override-kv`.

### 2. Setup do backend — dry-run primeiro

O `dory2_serve` é print-only por padrão. Ele não baixa pesos nem compila nada sem `--execute`.

```bash
# RTX 4060: cuda-arch 89. Para RTX 5060 Ti Blackwell, use --cuda-arch 120.
python -m scripts.dory2_serve --action setup --backend llama --cuda-arch 89
```

Saída esperada do dry-run: comandos para clonar `shan18/llama.cpp` (`nemotron-academia`), fixar `c7a2009584dce855eb7dece379010e89f1ceb521`, configurar CMake CUDA e compilar `llama-server`/`llama-quantize`. Somente depois de revisar a saída, o operador pode repetir com `--execute` na máquina da LAN.

Os pins oficiais e variantes de modelo estão em:

```bash
python -m scripts.dory2_serve --action pins
```

Prepare o GGUF conforme `docs/dory2/serve.md` antes de subir o servidor. Em PCs de 8 GB VRAM, não use `-ngl 999`; o ponto de partida operacional é offload parcial `--ngl 28`, contexto `--ctx-size 4096` e `last_loop`.

### 3. Serve — dry-run exato e subida real controlada

Dry-run offline (não exige GPU nem arquivo de modelo):

```bash
python -m scripts.dory2_serve \
  --backend llama \
  --loops 2 \
  --kv-mode last_loop \
  --ngl 28 \
  --ctx-size 4096 \
  --port 8080 \
  --model-path /caminho/para/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

Na data da escrita deste guia, o dry-run acima produz um comando `llama-server` com estes flags essenciais: `--alias dory`, `--host 127.0.0.1`, `--port 8080`, `-ngl 28`, `--ctx-size 4096`, `--parallel 1`, `--no-context-shift`, `--jinja`, `--reasoning on`, `--temp 1`, `--top-p 0.95`, `--top-k 0`, `--min-p 0`, `--repeat-penalty 1` e `--override-kv dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop`.

Depois de revisar o comando e posicionar o GGUF correto, subir na máquina real adicionando `--execute`:

```bash
python -m scripts.dory2_serve \
  --backend llama \
  --loops 2 \
  --kv-mode last_loop \
  --ngl 28 \
  --ctx-size 4096 \
  --port 8080 \
  --model-path /caminho/para/modelo.gguf \
  --execute
```

Checar antes de qualquer avaliação:

```bash
python -m scripts.dory2_client models --base-url http://127.0.0.1:8080/v1
python -m scripts.dory2_client benchmark \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --concurrency 1 \
  --requests 4 \
  --max-tokens 64
```

Se usar Q4_K_M ou outra quantização, ela precisa ser **a mesma em todos os braços e shards**. Uma comparação BF16 vs Q4_K_M seria um experimento separado.

### 4. Igualar o orçamento de saída entre 1 fase e 2 fases

Seja `N` o teto total compartilhado de tokens de saída por tarefa por braço. **Todos os três braços recebem o mesmo `--max-tokens N` no `EvalConfig`**; no braço de 2 fases, `dory2_fathom` divide internamente esse orçamento em `P` para o plano e `N-P` para a fase final. Isso também preserva o pareamento estrito de protocolo do `dory2_report`, que rejeita `max_tokens` divergentes:

| Braço | CLI | Teto teórico de decode |
|---|---|---:|
| `baseline_k2` | `--max-tokens N` | `N` |
| `fathom_k2` | `--max-tokens N` | `N` |
| `fathom_plan_k2` | `--max-tokens N --plan-max-tokens P` | `P + (N - P) = N` |

Exemplos:

| Uso | `N` | `P` | Fase final |
|---|---:|---:|---:|
| Gate LAN com `ctx=4096` | 2048 | 256 | 1792 |
| Smoke LAN | 256 | 96 | 160 |

Esse controle iguala o teto de **decode** e mantém `max_tokens` idêntico nos registros JSONL. Ele **não** elimina o custo adicional de prefill da Fase 2: `prompt_tokens` do `fathom_plan_k2` inclui o prompt da Fase 1 e o re-prefill da Fase 2. Por isso o gate precisa olhar tanto `completion_tokens` quanto `prompt_tokens`/tempo total.

Antes de rodar, valide o contexto por fase com o tokenizer/template real: `prompt_renderizado_p1 + P <= ctx_size` e `prompt_renderizado_p2 (prompt original + plano + wrapper) + (N - P) <= ctx_size`. Com `ctx_size=4096`, `N=2048` deixa margem; `N=4096` não deixaria espaço para prompts não triviais nem para o handoff da Fase 2.

### 5. Sharding determinístico e controle pareado na LAN

#### 5.1 Diagnóstico e plano da frota

Em cada PC:

```bash
python -m scripts.dory2_fleet \
  --diagnose-local \
  --host-alias PC-01 \
  --output diag_PC-01.json \
  --diagnose-csv row_PC-01.csv
```

Parta do inventário anonimizado `lab/dory2_inventory_lan.csv` (3 workers online: `PC-01`, `PC-03`, `PC-04`; `PC-02` offline, `PC-06` em `maintenance` e `PC-05` fora) e gere o plano para 3 shards:

```bash
python -m scripts.dory2_fleet \
  --inventory lab/dory2_inventory_lan.csv \
  --output shard_plan.json \
  --shards 3
```

Use `shard_index`/`num_shards` do plano apenas como particionamento determinístico. A partição por `idx % num_shards == shard_index` é a mesma para todos os braços, preservando os mesmos `task_id`s em cada comparação pareada.

#### 5.2 Comandos exatos — gate LAN com teto total `N=2048`

Exemplo para `PC-01` (`shard_index=0` de `num_shards=3`) e `custom_v4`, dimensionado para `--ctx-size 4096` com margem para prompt/template/handoff. Repita exatamente o mesmo trio nos outros dois workers online do inventário (`PC-03` com `--shard-index 1`, `PC-04` com `--shard-index 2`, trocando apenas `--shard-index` e `ARM_OUT=results/fathom_lan/shard{0,1,2}`). Para outro benchmark (`humaneval+`, `mbpp+`, `custom_v4_full`), troque `--benchmark` igualmente nos três braços.

```bash
ARM_OUT=results/fathom_lan/shard0
mkdir -p "$ARM_OUT"

python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm baseline_k2 \
  --output "$ARM_OUT/baseline_k2.jsonl" \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --loops 2 \
  --kv-mode last_loop \
  --temperature 1.0 \
  --top-p 0.95 \
  --seed 42 \
  --max-tokens 2048 \
  --shard-index 0 \
  --num-shards 3

python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm fathom_k2 \
  --output "$ARM_OUT/fathom_k2.jsonl" \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --loops 2 \
  --kv-mode last_loop \
  --temperature 1.0 \
  --top-p 0.95 \
  --seed 42 \
  --max-tokens 2048 \
  --shard-index 0 \
  --num-shards 3

python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm fathom_plan_k2 \
  --output "$ARM_OUT/fathom_plan_k2.jsonl" \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --loops 2 \
  --kv-mode last_loop \
  --temperature 1.0 \
  --top-p 0.95 \
  --seed 42 \
  --max-tokens 2048 \
  --plan-max-tokens 256 \
  --phase-log "$ARM_OUT/fathom_plan_k2_phases.jsonl" \
  --shard-index 0 \
  --num-shards 3
```

Para smoke LAN com teto total `N=256`, use os mesmos comandos trocando somente os orçamentos e, se desejado, adicionando `--limit`:

- `baseline_k2`: `--max-tokens 256`
- `fathom_k2`: `--max-tokens 256`
- `fathom_plan_k2`: `--max-tokens 256 --plan-max-tokens 96` (a fase final recebe internamente `160`)

`--limit K` é aplicado depois do sharding; smoke serve para validar pipeline, não para concluir ganho.

#### 5.3 Retomada e falhas de infraestrutura

- Reexecutar o mesmo comando com o mesmo `--output` retoma o shard e pula `task_id`s concluídos somente se todos os metadados forem compatíveis.
- Cada linha usa `flush + fsync`; se apenas a última linha estiver truncada após queda de energia, o runner a descarta e refaz aquela tarefa.
- Erros de rede, servidor indisponível, resposta malformada ou falha de sandbox são `InfraError`/falha de infraestrutura: o runner aborta **sem gravar `passed=false`**. Corrija o servidor e rode o mesmo comando novamente.
- Não edite JSONL manualmente e não misture arquivos de configurações diferentes no mesmo caminho de saída.

### 6. Coleta pareada e análise

Depois de copiar/reunir os JSONLs de **todos os 3 shards** (`PC-01` -> `shard0`, `PC-03` -> `shard1`, `PC-04` -> `shard2`) em um diretório comum, sem alterar seu conteúdo, rode comparações separadas por candidato. Exemplo de layout completo (3 shards × 3 braços):

```text
results/fathom_lan/all/
  baseline_k2_shard0.jsonl
  baseline_k2_shard1.jsonl
  baseline_k2_shard2.jsonl
  fathom_k2_shard0.jsonl
  fathom_k2_shard1.jsonl
  fathom_k2_shard2.jsonl
  fathom_plan_k2_shard0.jsonl
  fathom_plan_k2_shard1.jsonl
  fathom_plan_k2_shard2.jsonl
```

Como todos os braços usam o mesmo `--max-tokens N` no `EvalConfig`, os registros têm protocolo compatível e o pareamento estrito não rejeita a comparação quando a divisão interna é `N = P + fase2`.

Relatório baseline vs Fathom 1-fase:

```bash
python -m scripts.dory2_report \
  --baseline baseline_k2 \
  --candidate fathom_k2 \
  --n-boot 2000 \
  --ci-level 0.95 \
  --boot-seed 0 \
  --summary \
  -o results/fathom_lan/report_baseline_vs_fathom_k2.json \
  results/fathom_lan/all/baseline_k2_shard*.jsonl \
  results/fathom_lan/all/fathom_k2_shard*.jsonl
```

Relatório baseline vs Fathom 2-fases:

```bash
python -m scripts.dory2_report \
  --baseline baseline_k2 \
  --candidate fathom_plan_k2 \
  --n-boot 2000 \
  --ci-level 0.95 \
  --boot-seed 0 \
  --summary \
  -o results/fathom_lan/report_baseline_vs_fathom_plan_k2.json \
  results/fathom_lan/all/baseline_k2_shard*.jsonl \
  results/fathom_lan/all/fathom_plan_k2_shard*.jsonl
```

Também é útil comparar `fathom_k2` vs `fathom_plan_k2` para separar o efeito do prompt em 1 fase do custo/benefício da fase extra:

```bash
python -m scripts.dory2_report \
  --baseline fathom_k2 \
  --candidate fathom_plan_k2 \
  --n-boot 2000 \
  --summary \
  -o results/fathom_lan/report_fathom_k2_vs_plan.json \
  results/fathom_lan/all/fathom_k2_shard*.jsonl \
  results/fathom_lan/all/fathom_plan_k2_shard*.jsonl
```

Agregação rápida dos sidecars de fase (não substitui o relatório pareado):

```bash
python - <<'PY'
import glob, json
rows = [json.loads(line) for path in glob.glob('results/fathom_lan/all/fathom_plan_k2*_phases*.jsonl') for line in open(path, encoding='utf-8') if line.strip()]
keys = [
    'phase1_prompt_tokens', 'phase1_completion_tokens',
    'phase2_prompt_tokens', 'phase2_completion_tokens',
    'extra_prompt_tokens', 'extra_completion_tokens',
    'total_prompt_tokens', 'total_completion_tokens', 'plan_chars',
]
out = {k: sum(int(r.get(k, 0)) for r in rows) for k in keys}
out['rows'] = len(rows)
out['phase1_truncated'] = sum(bool(r.get('phase1_truncated')) for r in rows)
out['phase2_truncated'] = sum(bool(r.get('phase2_truncated')) for r in rows)
out['anchors_preserved'] = sum(bool(r.get('requirement_anchors_preserved')) for r in rows)
print(json.dumps(out, indent=2, ensure_ascii=False))
PY
```

#### Leitura obrigatória das métricas

- **`completion_tokens`**: decode total, incluindo plano no braço de 2 fases. É a métrica principal de compressão de decode sob teto compartilhado.
- **`prompt_tokens`**: prefill total. No braço de 2 fases inclui re-prefill; nunca esconder esse valor ao declarar economia.
- **`reasoning_tokens`**: plano/raciocínio agregado quando disponível; não confundir com resposta final.
- **`elapsed_s`**: latência real agregada das chamadas; pode contradizer uma aparente economia de tokens por causa de re-prefill e overhead.
- **`pass@1` + McNemar/bootstrap**: qualidade funcional pareada. Uma redução de tokens com queda material de `pass@1` é tradeoff, não dominância.
- **`truncated`/`empty`**: segurança do protocolo. Caps baixos demais podem inflar truncamento e inválidas a comparação.

Nenhuma conclusão de ganho deve ser emitida antes desses relatórios na LAN. Em particular, uma redução de `completion_tokens` no `fathom_plan_k2` pode ser anulada no custo total por `extra_prompt_tokens`/latência.

## Relação com a literatura

A hipótese é prima próxima das linhas catalogadas no `community-memo`:

- **Chain of Draft**: escrever rascunhos mínimos em vez de CoT verbose.
- **Sketch-of-Thought**: esboços cognitivos concisos em vez de traços completos.
- **C3oT**: comprimir CoT preservando eficácia, usando uma representação mais curta.
- **TokenSkip**: aprender/decidir quais tokens de raciocínio podem ser omitidos.
- **Compressed CoT**: representações compactas de raciocínio intermediário.

A diferença operacional aqui é que o piloto é **zero-shot/inference-time**, sem treino, sem novos pesos e sem guarda de logits. Ele usa o protocolo Dory 2.0 existente (`run_eval`, JSONL e `dory2_report`) em vez de criar uma métrica paralela.

## Validação local CPU desta implementação

Demo CPU-only, offline, com doubles:

```bash
python -m scripts.dory2_fathom --demo
```

O modo demo não chama servidor externo e não baixa pesos. Ele usa `generate_fn` sintético determinístico e duas tarefas pequenas executadas de verdade pelo sandbox. Ao final imprime um JSON comparando `baseline_k2`, `fathom_k2` e `fathom_plan_k2`.

**Importante:** os números do demo validam integração, sandbox e contabilização; **não são evidência** de ganho do modelo real.

Testes CPU:

```bash
pytest -v tests/test_dory2_fathom.py
```

## Limites atuais

- A implementação foi validada apenas em CPU com doubles determinísticos; nenhum peso grande foi baixado e nenhum servidor GPU/LAN real foi consultado nesta VM.
- O protocolo acima é operacional, mas ainda não produziu dados experimentais reais nesta branch.
- A compressão medida em caracteres no sidecar é diagnóstico textual; a métrica decisiva deve ser tokens reais do servidor e `pass@1` OOD.
- `fathom_plan_k2` pode facilmente sair mais caro no total por causa do re-prefill da Fase 2, mesmo se o plano for curto.
- Não há conclusão de ganho real sem dados em GPU/OOD; o resultado negativo do Fathom-Code LoRA em Dory 1.0 é o aviso central contra compressão agressiva demais.
