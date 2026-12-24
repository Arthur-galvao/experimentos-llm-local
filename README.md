# experimentos-llm-local — modelo coder com raciocínio comprimido

O projeto usa o **NVIDIA Nemotron-Labs Dory 2.0 4B** para medir quanto raciocínio um modelo de programação consegue poupar mantendo o acerto. A referência inicial é o próprio Dory 2.0 com dois loops. Medimos também tempo e tokens por problema resolvido, incluindo o custo das tentativas que falham.

**[Comece pelo guia Dory 2.0](docs/dory2/README.md)** para preparar as RTX 4060/5060 Ti, distribuir avaliações e coletar exemplos para fine-tuning. As máquinas rodam trabalhos independentes. Cada uma usa sua própria VRAM.

O Dory 2.0 combina Gated DeltaProduct e atenção, com condicionamento por orçamento de loops. A implementação nGPT, os adaptadores, os caches, o patch vLLM #60149 e as medições de Dory 1.0 abaixo pertencem à primeira geração. Os novos experimentos têm de reproduzir os baselines antes de comparar ganhos. [Arquitetura da NVIDIA](https://research.nvidia.com/labs/nemotron/dory2.0/)

## Dory 1.0 — reprodução histórica

Os comandos, notebooks e resultados a seguir documentam o trabalho anterior. [Visão original](VISAO_GERAL.md)

## Onde fica cada coisa

| Lugar | Responsabilidade | Não guarda |
|---|---|---|
| **Este repositório** | Fonte da verdade do código (`lib/`, `scripts/`, `tests/`), notebooks sem saída e docs que podem ser públicos | Dados, pesos, resultados, conversas ou qualquer coisa privada (o repo é público) |
| **Drive central** (`coder-comprimido`, conta do projeto, acesso restrito) | Único lugar dos artefatos: `wheels/`, `checkpoints/`, `data/`, `eval_cache/`, `results/`, `docs/` privado e `_arquivo/`. Tem o próprio `README.md` | Código editável |
| **Colab** (A100 / T4) | Só compute. Clona este repo na Célula 0 e grava tudo no Drive | Estado |
| **Lab da faculdade** (15 × RTX 2060 SUPER + PC chefe) | Geração em paralelo (F1a, rollouts) com o Dory INT8; o PC chefe roda fila, dashboard e sincroniza com o Drive | Gates (só A100 em BF16) |

Cada resultado registra o `git_sha` do commit que o gerou, que é o elo entre o Drive e este repo.

## Status das fases do Dory 1.0

| Fase | Estado | Onde ver mais |
|---|---|---|
| F0 (setup e baselines) | Concluída em 2026-11-12. Equivalência vLLM × HF aprovada. Controle e base ativa: **Dory L2**. A rodada da Qwen3.5-4B usou protocolo inválido; a válida está adiada. | [RESULTADOS_F0.md](RESULTADOS_F0.md) |
| Benchmark custom (`custom_v4`) | v1–v3 medidos; v4 implementado. Dev gates da F1 n = 18 cap 4.096 são censurados — não comparar níveis absolutos com 126/81.920. | [BENCH_CUSTOM.md](BENCH_CUSTOM.md) |
| F1 (CoT curta) | F1a/F1b/F1c executados (2026-12-16); bateria OOD L4 2026-12-20: **Think-Guard 16 sobre F1c = PARETO DOMINANCE** — HE+ 91,46% (+1,22 pp vs Base) a 2,46× menos tokens, MBPP+ 78,57% (empate) a 2,39× menos, 0% empty/trunc, zero retreinamento. F1b OOD confirma que o `nothink` vem do SFT (43,9%/40,5%), não do GRPO. | [RESULTADOS_F1.md](RESULTADOS_F1.md) (§4.1), [VISAO_GERAL.md](VISAO_GERAL.md) |
| F2 (loops adaptativos) | Probe direto **refutado** (0% de concordância); decider pós-output v2 com 39/39 testes. Move 37 `l1_think_l2_code`: 1,42× decode, `pass@1` OOD não demonstrável (0/9 a 2.048). | [RESULTADOS_F1.md](RESULTADOS_F1.md) (§5) |
| F3 (DSL / linguagem) | Fundação 0-CU (poda estrutural −49,56%) + bateria 2026-12-20: prompt telegráfico zero-shot 88,41% HE+ a 3,42× com 0% empty; **LoRA estrutural = resultado negativo** (84,76%/70,11%, perde acurácia). | [RESULTADOS_F3.md](RESULTADOS_F3.md) |
| Status corrente | Supersede `STATUS_2026-12-16.md`. Saldo Colab: última cifra oficial **161,65 CU** (conferir vs 157,79 local), 0 sessões ativas. Contaminação custom e HE+/MBPP+ limpas nas auditorias locais. | `docs/status/STATUS_2026-12-20.md` |
| F1a, T4 e Lab | Saídas operacionais (geração, validação na T4, kit e painel do lab) e atualizações de status ficam no **Drive central** (pasta `docs/status/`, fora do repo). Vale o arquivo de data mais nova. | Drive central, `docs/status/` |

## Estrutura do repo

```
lib/                  código compartilhado (modelo HF do Dory, geração vLLM, avaliação, recompensas, registro)
  f1a.py              F1a: autodestilação em cascata sobre o TACO
  scicode_eval.py     SciCode com o protocolo oficial
  scicode_shim/       cópias vendorizadas de scicode.parse e scicode.compare (com LICENSE)
  scicode_data/       código oficial dos passos 13.6, 62.1 e 76.3, e templates de prompt
scripts/              pontos de entrada por fase (f0_*, f1a_*, t4_validate.py, patch_vllm_dory.py, colab_install.sh)
  t4_validate.py      validação do Dory na T4 (sm_75), antes de usar o lab
  patch_vllm_dory.py  patch idempotente de GPTQ/SupportsQuant no vLLM da PR #60149
notebooks/            notebooks finos do Colab: chamam lib/ e scripts/, sem lógica própria
  T4_validacao.ipynb  validação ponta a ponta na T4
tests/                testes; tests/fixtures/vllm_dory_pr60149.py é o dory.py da PR #60149 do vLLM
lab/                  kit do lab (RTX 2060 SUPER, Ubuntu, sem sudo): diagnóstico, instalação, benchmark e tuning
lab/chefe/            orquestração a partir do PC chefe (Windows): dashboard, status e provisionamento
docs/arquivo/         documentos obsoletos mantidos por histórico (ESPEC_ANTIGRAVITY.md)
VISAO_GERAL.md        objetivo, métricas, eixos de compressão, roadmap
RESULTADOS_F0.md      baselines de referência (F0)
BENCH_CUSTOM.md       benchmark custom usado entre fases
```

## Como rodar no Colab

1. Abra o notebook da fase (`notebooks/*.ipynb`) no Colab, com a conta que enxerga o Drive central em `MyDrive/coder-comprimido` (dono da pasta, ou atalho com esse nome).
2. A Célula 0 monta o Drive, clona/atualiza este repo e define `CODER_DRIVE_ROOT`.
3. A Célula 1 instala o vLLM da PR #60149 a partir de `wheels/` no Drive (`scripts/colab_install.sh`).

Se o Drive estiver em outro caminho, defina antes de tudo:

```python
os.environ["CODER_DRIVE_ROOT"] = "/content/drive/MyDrive/<pasta ou atalho>"
```

`lib/io.py`, `scripts/colab_install.sh`, `scripts/t4_validate.py` e todos os notebooks leem essa variável.

## Registro de resultados

- Cada rodada grava em `results/runs/<run_id>.jsonl` (`lib/registry.py`), para Colab e lab poderem gravar ao mesmo tempo no Drive, que não tem lock.
- `results/results.jsonl` é o registro legado do F0: continua sendo lido, não recebe mais linhas.
- `load_results` junta os dois em ordem cronológica.

## Testes

```bash
python -m pytest tests/ lab/test_bench_summary.py   # test_critical.py precisa de torch
python -m pytest tests/test_registry_runs.py        # só biblioteca padrão
```

Estado em 2026-11-23 (Windows): **166 passed, 0 failed, 3 skips** (os 3 skips são testes exclusivos de POSIX).

## Roadmap histórico do Dory 1.0

Detalhes e gates por fase em [VISAO_GERAL.md](VISAO_GERAL.md) (§8, "Status e próximos passos"). Resumo em 2026-12-20 ([RESULTADOS_F1.md](RESULTADOS_F1.md) §4.1, [RESULTADOS_F3.md](RESULTADOS_F3.md), `docs/status/STATUS_2026-12-20.md`):

- **Concluído:** F0 (Dory L2 como controle ativo); F0b (equivalência vLLM × HF); benchmark custom v1–v3 medido e v4 implementado; validação T4 (FP16/INT8) e tuning no lab; Job 1 (`quality`) 32/32; F1a (339 solved/338 exemplos), F1b (SFT LoRA r = 16) e F1c (Dr. GRPO s10); gates dev censurados (n = 18, cap 4.096) e gate OOD oficial vLLM (HE+ 164, MBPP+ 378, cap 16.000); bateria OOD L4 de 2026-12-20 (F1b OOD, F3 prompt/LoRA, Think-Guard 16). Saldo Colab: última cifra oficial **161,65 CU**, 0 sessões ativas.
- **Imediato:** levar a **Think-Guard 16** (Pareto nos dois benches: HE+ 91,46%/+1,22 pp a 2,46×, MBPP+ 78,57/= a 2,39×, 0% empty) ao gate pareado; retreinar a mistura SFT sem `nothink` (causa confirmada no F1b, não no GRPO); F3 com prompt telegráfico como supressor padrão (LoRA estrutural negativo).
- **Depois:** fechar pendentes (`custom_quick` 126 não-censurado, Move 37 OOD com cap suficiente) → F2 refeita com cabeça de parada treinada (probe direto refutado: 0%) → F3 completa → F4 (condicional) → F5 → gate final. Controle Qwen3.5-4B com protocolo válido segue adiado.

## Regras

- Números em FP16/INT8 (T4, lab) não entram nos gates. Gates rodam na A100 em BF16, com a configuração fixa de `VISAO_GERAL.md`.
- Nada de segredos (tokens, senhas, links de compartilhamento) neste repo.
