# Dory2.0-4B — Piloto Fathom Code (`dory2_fathom`)

Implementa um piloto de **Fathom Code sem Think-Guard**: em vez de usar `logit_bias` para impedir `</think>` precoce, o modelo é instruído a representar o raciocínio como **código/pseudocódigo conciso** (`# SPEC`, `# INV`, `# PLAN`, `# EDGE`), integrado a `lib.dory2_eval.run_eval` por `generate_fn` e com JSONL compatível com `lib.dory2_report`.

A implementação fica em `lib/dory2_fathom.py` e `scripts/dory2_fathom.py`; testes CPU em `tests/test_dory2_fathom.py`.

## Motivação e relação com Dory 1.0

O pedido original foi explorar o “Fathom Code” como uma forma de economia **sem o Think-Guard**, usando lateralização do pensamento, simulação de pensamento arbóreo e compressão de CoT — inclusive inspiração na compressão agressiva do experimento B v7.

O histórico Dory 1.0 impõe cautela:

- `F1c + Think-Guard 16` já é o resultado positivo verificado: HE+ **91,46%** (+1,22 pp vs Base) a **2,46×** menos tokens e MBPP+ **78,57%** (empate) a **2,39×** menos tokens, com 0% empty-CoT/truncamento.
- O **Fathom-Code LoRA** foi um resultado negativo honesto: **70,73% HE+** e **56,61% MBPP+**, apesar de **15,50×/16,35×** menos tokens e 0% empty/trunc. A compressão para ~115–122 tokens mediana de CoT cruzou o piso de computação serial necessário para resolver as tarefas.
- Portanto, este piloto **não assume** que “mais compressão” é ganho. Ele mede separadamente compressão, custo total e `pass@1`; a pergunta é se prompting/pseudocódigo conciso, sem retreino e sem guarda, fica à esquerda da baseline sem repetir a perda de ~20 pp do LoRA.

## Braços

Todos os braços seguem a amostragem oficial Dory2 quando usados contra servidor real: `temperature=1.0`, `top_p=0.95`, `seed=42` (ou valores explicitamente passados pela CLI), **sem `logit_bias` e sem Think-Guard**.

| Braço | Fases | Intervenção |
|---|---:|---|
| `baseline_k2` | 1 | Baseline padrão; nenhum prompt Fathom adicional. |
| `fathom_k2` | 1 | Prompt de sistema Fathom: raciocinar dentro de `<think>...</think>` em pseudocódigo conciso e emitir Python final depois. |
| `fathom_plan_k2` | 2 | Fase 1 gera somente plano Fathom (`plan_max_tokens`); Fase 2 recebe **o prompt original completo + o plano** e gera o Python final. |

A variante de 2 fases simula uma “lateralização” do pensamento: o plano é produzido separadamente e depois usado como contexto. Isso pode reduzir tokens de decode do plano, mas adiciona re-prefill; por isso o custo precisa ser contabilizado por inteiro.

## O que está sendo comprimido — e o que não está

Não misturar estas quatro quantidades:

1. **Compressão de contexto/prefill:** tamanho do prompt ou do contexto reutilizado. No `fathom_plan_k2`, a Fase 2 causa re-prefill do prompt original e do plano; isso é custo, não economia.
2. **Compressão de decode/CoT:** quantidade de tokens gerados como raciocínio/plano. O Fathom Code ataca principalmente esta dimensão.
3. **Custo total:** soma de prefill + decode + fases extras + tempo. Em `fathom_plan_k2`, `prompt_tokens` soma as duas fases, `completion_tokens` soma plano e código final, `reasoning_tokens` contabiliza o plano e qualquer reasoning reportado na fase final, e `elapsed_s` soma as fases.
4. **Qualidade funcional:** `pass@1` medido somente pela resposta Python final em sandbox OOD. Reduzir tokens com queda grande de `pass@1` não é vitória de Pareto.

O sidecar `--phase-log` registra, por tarefa gerada em modo 2-fases: `phase1_prompt_tokens`, `phase1_completion_tokens`, `phase2_prompt_tokens`, `phase2_completion_tokens`, `extra_prompt_tokens`, `extra_completion_tokens`, tempos por fase, truncamento por fase, `plan_chars`, razão textual de compressão e preservação de âncoras de requisito.

## Segurança e preservação do requisito

O plano Fathom é **somente texto**. A implementação:

- nunca chama `eval`, `exec`, `subprocess` ou equivalente sobre o plano;
- faz apenas validação estática/textual: não-vazio, vazamento de tags `<think>`, tamanho/compressão, presença de âncoras como nomes de função extraídos do prompt e tokens textualmente perigosos;
- envia à Fase 2 o **prompt original completo** antes do plano, para evitar perda do requisito;
- permite que somente o conteúdo final retornado por `run_eval` siga para `lib.sandbox` via `evaluate_candidate`.

Mesmo um plano contendo texto como `subprocess...` não é executado. Ele é copiado como contexto não confiável para a fase final; o sandbox nunca recebe o plano isoladamente como candidato.

## Relação com a literatura

A hipótese é prima próxima das linhas catalogadas no `community-memo`:

- **Chain of Draft**: escrever rascunhos mínimos em vez de CoT verbose.
- **Sketch-of-Thought**: esboços cognitivos concisos em vez de traços completos.
- **C3oT**: comprimir CoT preservando eficácia, usando uma representação mais curta.
- **TokenSkip**: aprender/decidir quais tokens de raciocínio podem ser omitidos.
- **Compressed CoT**: representações compactas de raciocínio intermediário.

A diferença operacional aqui é que o piloto é **zero-shot/inference-time**, sem treino, sem novos pesos e sem guarda de logits. Ele usa o protocolo Dory 2.0 existente (`run_eval`, JSONL e `dory2_report`) em vez de criar uma métrica paralela.

## Uso da CLI

### Demo CPU-only, offline, com doubles

```bash
python -m scripts.dory2_fathom --demo
```

O modo demo não chama servidor externo e não baixa pesos. Ele usa `generate_fn` sintético determinístico e duas tarefas pequenas executadas de verdade pelo sandbox. Ao final imprime um JSON comparando `baseline_k2`, `fathom_k2` e `fathom_plan_k2`.

**Importante:** os números do demo validam integração, sandbox e contabilização; **não são evidência** de ganho do modelo real.

Se `--output DIR` for passado junto com `--demo`, um subdiretório temporário `fathom_demo_*` é criado dentro de `DIR`; sem `--output`, usa diretório temporário do sistema.

### Servidor OpenAI-compatible real

```bash
# Baseline justa K=2, sem prompt Fathom e sem guarda
python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm baseline_k2 \
  --loops 2 --kv-mode per_loop \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --max-tokens 4096 \
  --temperature 1.0 --top-p 0.95 --seed 42 \
  --output results/fathom_baseline_k2.jsonl

# Fathom Code em uma fase
python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm fathom_k2 \
  --loops 2 --kv-mode per_loop \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --max-tokens 4096 \
  --output results/fathom_k2.jsonl

# Fathom Code em duas fases, com contabilização explícita de fase extra
python -m scripts.dory2_fathom \
  --benchmark custom_v4 \
  --arm fathom_plan_k2 \
  --loops 2 --kv-mode per_loop \
  --base-url http://127.0.0.1:8080/v1 \
  --model dory \
  --max-tokens 4096 \
  --plan-max-tokens 256 \
  --output results/fathom_plan_k2.jsonl \
  --phase-log results/fathom_plan_k2_phases.jsonl
```

Sharding e retomada seguem `lib.dory2_eval`:

```bash
python -m scripts.dory2_fathom \
  --benchmark custom_v4 --arm fathom_plan_k2 \
  --num-shards 4 --shard-index 0 --limit 32 \
  --tasks-file data/tasks.jsonl \
  --output results/fathom_shard0.jsonl
```

Relatório pareado:

```bash
python -m scripts.dory2_report \
  --inputs results/fathom_baseline_k2.jsonl results/fathom_plan_k2.jsonl \
  --baseline baseline_k2 --candidate fathom_plan_k2
```

## Interpretação mínima de um gate futuro

Uma futura rodada em GPU/OOD só deve ser interpretada com:

- comparação pareada contra `baseline_k2` nas mesmas tarefas, seed e protocolo;
- `pass@1` em HumanEval+/MBPP+/custom OOD no sandbox;
- tokens de completion separados de tokens totais;
- custo total com re-prefill da Fase 2 incluído;
- taxas de truncamento, empty e preservação de requisitos;
- nenhuma reivindicação de ganho real baseada apenas em tokens de decode ou no demo CPU.

## Limites atuais

- Validação feita apenas em CPU com doubles determinísticos; nenhum peso grande foi baixado e nenhum servidor GPU real foi consultado.
- O demo prova execução do sandbox, soma de custos e formato JSONL, não qualidade do Dory2 real.
- A compressão medida em caracteres no sidecar é diagnóstico textual; a métrica decisiva deve ser tokens reais do servidor e `pass@1` OOD.
- `fathom_plan_k2` pode facilmente sair mais caro no total por causa do re-prefill da Fase 2, mesmo se o plano for curto.
- Não há conclusão de ganho real sem dados em GPU/OOD; o resultado negativo do Fathom-Code LoRA em Dory 1.0 é o aviso central contra compressão agressiva demais.
