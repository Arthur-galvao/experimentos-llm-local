# AVISO: TRABALHO INACABADO — integração Dory 2.0 (PRs #6–#11)

Esta branch reúne localmente os PRs #6–#11 sobre a `main`. **Não é release, não foi aprovada pelo conselho cego final e não deve ir para a `main` como está.** O trabalho parou por limite de créditos.

## Estado
- Só houve testes offline de código. Não houve execução real de modelo, download de pesos, uso de GPU, PCs ou LAN.
- Testes offline nesta branch, Python 3.10 sem `h5py`: 1175 passaram, 30 falharam e 15 foram pulados. As 30 falhas estão em testes legados que estes PRs não alteram. 25 também falham na `main` neste ambiente; as outras 5 (`move37`) só falham quando a suíte completa roda, e não comparei esse caso com a `main`. Quatro arquivos `spherical` exigem Python 3.11+ e não foram coletados.
- A simulação matriz→eval→report→gate com 4 pares termina em `PILOT_ONLY`, como esperado.
- Última rodada do conselho cego, antes dos commits WIP: Neon técnico 8,5/10 aprovou; Neon crítico 6,5/10 e Astra 6,5/10 bloquearam.

## Commits WIP desta rodada (incompletos, sem testes de regressão novos)
- PR #8, tokenização: compara a sequência de IDs especiais documento a documento e trata `ByteBPETokenizerAdapter` explícito como controle sintético.
- PR #10, gate/LCB: aceita apenas `lcb_official_all_tests_v<N>` com N ≥ 2 (`lib/lcb_protocol.py`).

## Bloqueios ainda abertos
1. Caps assimétricos (por exemplo, baseline com `max_tokens=65536` e candidato com 16000) ainda podem chegar a `PROMOTE` em certos caminhos do report/gate.
2. `dory2_lcb.strip_thinking` usa `rsplit("</think>")` e pode cortar código válido. Deve usar a mesma semântica Markdown-aware de `lib/thinking.py`.
3. As APIs Python `build_fit_plan` e `ServeConfig` podem escolher `build-cuda` com `llama_gpu_backend="vulkan"`. A CLI escolhe corretamente.
4. A matriz não propaga `llama_gpu_backend` nem `--gpu` para a avaliação, e esses campos não entram no pareamento.
5. Faltam testes de regressão para os dois commits WIP acima, incluindo o caso `casaFIM` → `[257, 256]`.
6. Não existe digest independente dos 1.055 IDs do LCB full.

Opcionais: validação JSON estrita contra `NaN`; mascarar o newline após o terminador no GRPO; validar `layer_ranges`.

## Próximo passo
Corrigir de 1 a 5, rodar a suíte offline, gerar um snapshot cego e repetir o conselho (2 Neon + 1 Astra) antes de qualquer merge.
