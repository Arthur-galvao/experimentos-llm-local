# F0: Setup e baselines (resultado)

Concluído em 2026-11-12. Os números de referência das fases seguintes são os do Dory desta página (a linha da Qwen é inválida, ver aviso abaixo). A fonte de verdade é `MyDrive/coder-comprimido/results/results.jsonl` (registro legado do F0; rodadas novas vão para `results/runs/<run_id>.jsonl`). As saídas por item ficam em `eval_cache/` e os gráficos em `results/plots/`, todos no Drive.

**Configuração fixa do Dory** (L1, L2 e L4): vLLM (PR #60149), `max_new_tokens=16000`, `temperature=1.0`, `top_p=0.95`, `seed=42`. A linha da Qwen não segue essa configuração (ver aviso). **Truncado** = atingiu 16k tokens sem fechar `</think>`; truncado conta como **erro** (ver "Correções").

> **Aviso sobre a Qwen (descoberto depois): a linha da Qwen3.5-4B é inválida como controle.** Ela rodou com a amostragem do Dory, sem o `top_k=20` e o `presence_penalty=1.5` que a página da Qwen recomenda, e com 16k tokens, quando ela recomenda de 32k a 81k. Os números dela abaixo subestimam o modelo e não valem como controle. Os do Dory estão na configuração oficial. A amostragem oficial agora sai de `OFFICIAL_SAMPLING`. Ela entra no protocolo e no cache da Qwen (sufixo `_k20_pp1.5`), então a próxima rodada pública da Qwen refaz tudo sozinha, sem reaproveitar as gerações antigas.
>
> **Status do controle:** o controle ativo, que também é a base da F1, é o **Dory L2**. A rodada pública válida da Qwen está **adiada** por decisão do usuário (2026-11-23). Quando for refeita, falta decidir o orçamento público dela para a demonstração final: 16k como o do Dory, ou os 32k a 81k que ela recomenda. Os dados válidos da Qwen que existem hoje são os do benchmark custom `custom_v3`, com a caveat do sandbox de antes de 14/11 ([BENCH_CUSTOM.md](BENCH_CUSTOM.md)).

## 1. Equivalência vLLM × reimplementação HF (`lib/dory.py`)

5 prompts × 32 tokens gulosos por loop; limite de 2% de divergência no top-1.

| Loops | Posições | Divergências | Taxa | |Δ logprob| médio |
|---|---|---|---|---|
| 1 | 160 | 1 | 0,6% | 0,004 |
| 2 | 160 | 0 | 0% | — |
| 4 | 160 | 0 | 0% | — |

Aprovado. A única divergência do L1 é `"I"` × `" I"` no último passo, um empate quase exato (Δ 0,09). Os arquivos estão em `results/equivalence_vllm_hf_L{1,2,4}.json`.

## 2. eval_quick (HumanEval+ completo + 200 problemas mais recentes do LCB v6)

| Modelo | HE+ pass@1 | LCB quick pass@1 | LCB truncado | CoT média LCB | Latência LCB |
|---|---|---|---|---|---|
| Dory L1 | 0,945 | 0,455 | 46% | 11,4k | 6,6 s |
| **Dory L2** | 0,915 | **0,535** | 39,5% | 10,9k | 9,7 s |
| Dory L4 | 0,915 | 0,510 | 42% | 11,0k | 17,9 s |
| Qwen3.5-4B (protocolo inválido, ver aviso) | 0,854 | 0,230 | 73,5% | 13,9k | 4,7 s |

Teste pareado de McNemar no LCB quick:
- **L2 > L1** é significativo (p = 0,002).
- **L4 ≈ L2** (p = 0,68), com cerca de 2× a latência.
- **No HumanEval+** as diferenças entre loops são ruído (benchmark saturado, ~1–5 problemas).

**Decisão: a base da F1 é o Dory com 2 loops (L2), que é também o controle ativo.**

## 3. eval_gate do Dory L2 (referência do critério de corte)

| Benchmark | n | pass@1 | Truncado | CoT média | Latência |
|---|---|---|---|---|---|
| HumanEval+ | 164 | 0,902 | 0% | 5,3k | 5,1 s |
| MBPP+ | 378 | 0,786 | 1,3% | 4,2k | 3,7 s |
| LCB v6 completo | 1055 | 0,685 | 23,6% | 9,2k | 8,1 s |
| SciCode (teste, sem background) | 288 passos / 65 problemas | **0,144** subproblema (oficial) · 1/65 = 1,5% problema principal | 51% | 13,8k | 20,4 s |
| LCB Pro | — | não rodou | — | — | — |

- **SciCode:** o critério do gate público (SciCode não pode cair mais de 2 pp, ver [VISAO_GERAL.md](VISAO_GERAL.md) §7) usa a **taxa oficial de subproblema, 0,144**. A taxa por passo do harness dá 0,146, e a diferença está só no denominador do protocolo oficial. O `test_data.h5` é baixado sozinho: primeiro tenta o Drive oficial; se falhar, usa a cópia do HF, que só é aceita se as soluções gold do split de validação passarem em pelo menos 90% dos passos.
- **LCB Pro:** `eval_lcb_pro` não encontrou dataset com casos de teste no Hub. A espec permite pular; fica fora dos números deste F0 até existir uma fonte com testes (o `eval_gate` pula o LCB Pro quando não há fonte offline).
- **HE+ quick 0,915 × gate 0,902:** a diferença é de 2 problemas (1,3 pp; SE ≈ 2 pp com n = 164), ruído de amostragem entre execuções (temperatura 1,0).
- **Desvio da espec:** o `eval_gate` foi rodado só no L2, não no L1/L4. Com o L2 escolhido como base pelo `eval_quick`, o gate do L1/L4 não muda nenhuma decisão e custaria compute units. Se o artigo precisar, basta rodar `f0_run_baseline.py --target L1 --scope gate` (idem L4).

**Em aberto: gap do SciCode.** Medimos **0,144** de subproblema no L2; o card do fabricante reporta **34,94** para o mesmo número de loops (2). O gap é de ~20 pp, cerca de 10 erros-padrão (SE ≈ 2 pp com 288 passos), então não é ruído de amostragem. Ainda não investigado. Candidatos, sem confirmação:
1. **Orçamento:** 51% das respostas do SciCode truncaram em 16k (§4). Se o fabricante usou orçamento maior, isso pode explicar parte do gap. Teste: rodar com orçamento maior, como o custom (81.920).
2. **Modo do prompt:** o padrão do harness é o template sem background anotado (`lib/scicode_eval.py`). Não sabemos qual modo o card usou.
3. **Dados de teste:** `test_data.h5` veio do espelho do HF, não do Drive oficial. Diferenças nos alvos numéricos reprovariam passos corretos. Teste: comparar com o arquivo oficial.
4. **Métrica:** não verificado se o 34,94 usa a mesma taxa de subproblema (0,144 é a oficial; o principal, 1/65, dá 1,5%).

Ponto separado, que não explica o gap: `run_scicode_script` (`lib/scicode_eval.py:405`, `passed=(not timed_out) and code == 0`) passa só com código de saída 0, sem o marcador de "testes concluídos" que a correção de 14/11 pôs em `check_solution` (`lib/sandbox.py:1384-1397`). Uma solução que saia com 0 antes dos testes conta como acerto. Isso só inflaria o nosso número, que já está abaixo do fabricante, mas precisa ser corrigido antes de qualquer número de SciCode entrar no artigo.

## 4. Leituras que orientam a F1

- **O orçamento de 16k é o gargalo.** De 24% a 51% das respostas difíceis truncam: LCB completo 24%, LCB quick 40%, SciCode 51%. Boa parte do pass@1 mede "quem termina dentro do orçamento". Comprimir a CoT deve converter truncado em acerto, e é esse o efeito que a F1 precisa mostrar na curva acerto × tokens.
- **Na rodada inválida da Qwen3.5-4B (ver aviso), o LCB quick trunca 73,5%.** A diferença para o Dory não pode ser atribuída só ao modelo: o protocolo foi outro.
- **LCB quick (0,535) < LCB completo (0,685):** os 200 problemas mais recentes são os mais difíceis.
- **Contaminação:** em 2026-11-11 não havia no Hub nenhum LCB oficial posterior ao v6 (jun/2025) nem LCB Pro posterior a out/2025. Os dois modelos são de 2026, então não existe split do LCB garantidamente limpo. Um conjunto novo (ex.: AtCoder recente) fica para a F5 ou para o artigo.

## 5. Correções feitas durante o F0

- **Resposta truncada contava como acerto** (commit `91b55a4`). Sem `</think>`, `lib/evals.py` e `lib/rewards.py` corrigiam o código rascunho da CoT. Agora só a resposta pós-`</think>` é avaliada, e truncado vale erro/0 na recompensa, para o GRPO não premiar truncamento. Os runs já feitos foram recorrigidos por `scripts/f0_rescore_truncated.py` (removido do repo depois de aplicado), idempotente e sem regerar; os registros recorrigidos levam `config.rescored_truncated_as_fail=true`. O LCB quick caiu 2–3 pontos no Dory e 6,5 no Qwen; os números acima já estão corrigidos.
- **SciCode `test_data.h5` sem passo manual** (commit `2e79ac7`). O gdown do Drive oficial batia na cota; o fallback para a cópia do HF foi descrito acima.
- **Sandbox: solução que encerra com código 0 antes dos testes** (corrigido em 14/11, commit `53d374e`, em `check_solution`, `lib/sandbox.py:1016-1023`). O F0 foi concluído em 12/11, então **as linhas do F0 foram pontuadas com a regra antiga**. Os caminhos que passam por `check_solution` (LCB v6, via `_run_problems_loop`) podem ter acertos falsos. Não houve reavaliação. Ela é viável sem regerar se o `eval_cache` guardar as respostas (a confirmar). O EvalPlus usa outro grader (`check_evalplus_solution`), e isso não foi verificado. O SciCode tem critério próprio, ver §3. Como o bug só infla o acerto, ele pode subir o LCB do F0, mas não pode derrubá-lo.
- **Harness:** EvalPlus oficial (base + plus), prompt oficial do LCB, sandbox sem tracing, um subprocesso por motor vLLM, retomada por `eval_cache` (`has_completed_run` pula runs completos sem duplicar linhas).

## 6. Como setar loops

- **vLLM:** `build_dory_hf_overrides(n_loops=k)` em `lib/gen.py` monta o `hf_overrides={"n_recurrent_loops": k, "recurrent_kv_cache_mode": "per_loop"}`. Um motor por valor de `k`.
- **HF (`lib/dory.py`):** `model(..., n_loops=k)` no `forward`; sem o argumento, vale `config.n_recurrent_loops`.
- **Logit lens por loop:** `logit_lens_per_loop` em `lib/dory.py`.
- **Notebook:** `notebooks/F0_setup_baseline.ipynb`, célula 4 (`SCOPE = "custom_quick"` ou `"custom_full"`, lista `TARGETS`). Por script, ver §7.

## 7. Opções da CLI (`scripts/f0_run_baseline.py`)

```bash
python scripts/f0_run_baseline.py --target {L1,L2,L4,qwen,plot,all} --scope {custom_quick,custom_full,quick,gate,both}
```

O alvo também pode ser posicional (`python scripts/f0_run_baseline.py L2`). `--scope` padrão: `custom_quick`.

| Opção | Efeito |
|---|---|
| `--target L1` / `L2` / `L4` | Baseline do Dory com 1, 2 ou 4 loops, num motor vLLM. |
| `--target qwen` | Baseline do Qwen3.5-4B. Não tem `gate`. |
| `--target plot` | Tabela e gráficos Pareto a partir do registro. Ignora `--scope`. |
| `--target all` | Roda L1, L2, L4 e qwen, cada um em subprocesso com o mesmo `--scope`, e depois `plot`. |
| `--scope custom_quick` (padrão) | Benchmark custom, 126 problemas. |
| `--scope custom_full` | Benchmark custom, 504 problemas. |
| `--scope quick` | Público: HumanEval+ e LCB v6 quick (200). |
| `--scope gate` | Público: HumanEval+, MBPP+, LCB v6 completo e SciCode. LCB Pro só com fonte offline. |
| `--scope both` | Público: `quick` + `gate`. Não inclui o custom. |

`all` é valor de `--target`, não de `--scope`. `both` é público, não custom.
