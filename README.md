# experimentos-llm-local — modelo coder com raciocínio comprimido

Projeto de pesquisa: a partir do NVIDIA Nemotron-Labs Dory 1.0 4B (transformer em loop), construir um modelo coder que resolva tarefas de programação gastando o mínimo de tokens de raciocínio, medindo acerto × tokens contra o baseline reproduzido. Visão completa em [VISAO_GERAL.md](VISAO_GERAL.md).

## Onde fica cada coisa

| Lugar | Responsabilidade | Não guarda |
|---|---|---|
| **Este repositório** | Fonte da verdade do código (`lib/`, `scripts/`, `tests/`), notebooks sem saída e docs que podem ser públicos | Dados, pesos, resultados, conversas ou qualquer coisa privada (o repo é público) |
| **Drive central** (`coder-comprimido`, conta do projeto, acesso restrito) | Único lugar dos artefatos: `wheels/`, `checkpoints/`, `data/`, `eval_cache/`, `results/`, `docs/` privado e `_arquivo/`. Tem o próprio `README.md` | Código editável |
| **Colab** (A100 / T4) | Só compute. Clona este repo na Célula 0 e grava tudo no Drive | Estado |
| **Lab da faculdade** (15 × RTX 2060 SUPER + PC chefe) | Geração em paralelo (F1a, rollouts) com o Dory INT8; o PC chefe roda fila, dashboard e sincroniza com o Drive | Gates (só A100 em BF16) |

Cada resultado registra o `git_sha` do commit que o gerou, que é o elo entre o Drive e este repo.

## Status das fases

| Fase | Estado | Onde ver mais |
|---|---|---|
| F0 (setup e baselines) | Concluída em 2026-11-12. Equivalência vLLM × HF aprovada. Controle e base ativa: **Dory L2**. A rodada da Qwen3.5-4B usou protocolo inválido; a válida está adiada. | [RESULTADOS_F0.md](RESULTADOS_F0.md) |
| Benchmark custom (`custom_v4`) | v1–v3 medidos; v4 implementado. Os baselines da v4 rodam na primeira sessão de GPU da F1. | [BENCH_CUSTOM.md](BENCH_CUSTOM.md) |
| F1 (CoT curta, F1a incluída) | Próxima fase do roadmap, com base Dory L2. | [VISAO_GERAL.md](VISAO_GERAL.md) |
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

## Roadmap e Próximos Passos

Detalhes e gates por fase em [VISAO_GERAL.md](VISAO_GERAL.md) (§8, "Status e próximos passos"). Resumo em 2026-11-23:

- **Concluído:** F0 (Dory L2 como controle ativo); F0b (equivalência vLLM × HF); benchmark custom v1–v3 medido e v4 implementado; validação T4 (FP16/INT8) e tuning no lab; auditoria técnica com correções de segurança, estatística e testes; 14 dos 15 PCs do lab provisionados (o 9.14 está com falha de driver NVIDIA).
- **Imediato:** fechar o Job 1 (`quality`, Lab INT8 GPTQ × A100 BF16) e sincronizar os 14 PCs do lab antes dos jobs de produção.
- **Depois:** F1a (geração no lab) → F1b (SFT LoRA, Colab A100) → F1c (GRPO) → controle Qwen3.5-4B com protocolo válido → F2 → F3 → F4 (condicional) → F5 → gate final.

## Regras

- Números em FP16/INT8 (T4, lab) não entram nos gates. Gates rodam na A100 em BF16, com a configuração fixa de `VISAO_GERAL.md`.
- Nada de segredos (tokens, senhas, links de compartilhamento) neste repo.
