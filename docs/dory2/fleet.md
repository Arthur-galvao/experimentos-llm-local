# Dory 2.0 — Frota e Planejamento de Shards (`dory2_fleet`)

Módulo local e determinístico para catalogar os PCs da lan house em CSV, validar elegibilidade (host online, VRAM livre e RAM) e gerar um plano JSON de shards independentes para o **NVIDIA-Nemotron-Labs-Dory2.0-4B**.

- **Código:** `lib/dory2_fleet.py`, `scripts/dory2_fleet.py`
- **Exemplo fictício:** `lab/dory2_inventory.example.csv`
- **Testes CPU:** `tests/test_dory2_fleet.py`
- **Sem rede / sem SSH:** não há execução remota, nem download de pesos.

## Referência do modelo (fontes oficiais)

Baseado no README e `config.json` de `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (commit `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`):

- Arquitetura: `Dory2ForCausalLM` (`model_type: "dory2"`), modelo híbrido *looped* Gated DeltaProduct (GDP) + atenção (52 camadas: 14 entrada + 24 recorrentes compartilhadas + 14 saída; `k = 1..4` loops; *last-loop KV caching*). Não é o nGPT legado nem se assume `AutoModel` padrão do HF.
- Formatos oficiais citados no model card:
  - **BF16** (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`): ~8 GB só em pesos — inviável em GPUs de 8 GB VRAM após overhead de KV/ativações; exige >10 GB de VRAM livre (ex.: RTX 5060 Ti 16 GB).
  - **NVFP4** (`NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`): ~3,5 GB para vLLM (focado em Blackwell, ex.: RTX 5060 Ti `sm_120`).
  - **GGUF** (`NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`): exportação para `llama.cpp` (variantes quantizadas são necessárias para RTX 4060 8 GB `sm_89`).
- O campo `recommended_format` no plano é apenas uma sugestão conservadora — sem garantia de execução até validação local em GPU real.

## 1. Diagnóstico local offline em cada PC

Em cada máquina da lan house (sem internet e sem SSH), exporte o diagnóstico local via `nvidia-smi`:

```bash
python -m scripts.dory2_fleet \
  --diagnose-local \
  --host-alias lan-pc-01 \
  --output diag_lan-pc-01.json \
  --diagnose-csv row_lan-pc-01.csv
```

Junte as linhas CSV dos PCs em um único arquivo de inventário (ex.: `inventario_lan.csv`), usando `--host-alias` para evitar expor hostnames reais.

No Windows, a RAM total é lida por `GlobalMemoryStatusEx` (com fallback POSIX/Linux quando aplicável). Se a RAM não puder ser medida, o diagnóstico JSON registra `ram_detection_error` e a exportação CSV omite as linhas em vez de gravar `ram_gb=0`, que seria rejeitado pela própria validação.

## 2. Validar inventário e gerar plano determinístico de shards

```bash
python -m scripts.dory2_fleet \
  --inventory lab/dory2_inventory.example.csv \
  --output shard_plan.json \
  --shards 8
```

Opções úteis:

- `--weight-mode {auto,empirical,capacity,equal}` (padrão: `auto`): usa `empirical_weight` (ex.: `tok/s` medido em smoke local) quando preenchido; caso contrário, usa peso de capacidade (família de GPU + VRAM livre + RAM).
- `--min-vram-free-gb 5.5` e `--min-ram-gb 16.0`: limiares de elegibilidade.
- `--tasks-jsonl tarefas.jsonl`: opcional; registra `task_count` por shard para arquivos `{task_id, prompt, ...}` usando particionamento determinístico *round-robin*.
- `--validate-only`: valida o CSV e retorna código `0` (válido) ou `1` (erros ou zero hosts elegíveis).

## 3. Formato do JSON de saída

A chave principal `assignments` contém `N` entradas ordenadas por `shard_index` (`0 .. N-1`), independentemente da ordem das linhas no CSV:

```json
{
  "schema_version": "dory2_fleet.v1",
  "num_shards": 8,
  "assignments": [
    {
      "host": "lan-pc-01",
      "gpu_index": 0,
      "shard_index": 0,
      "num_shards": 8,
      "host_shard_rank": 0,
      "host_shard_count": 3,
      "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
      "vram_free_gb": 15.1,
      "effective_weight": 48.0,
      "weight_source": "empirical",
      "recommended_format": "bf16_or_nvfp4"
    }
  ]
}
```

Hosts `offline`/`busy`/`maintenance` ou abaixo dos limiares de VRAM livre/RAM são listados em `excluded` com os motivos explícitos.

## 4. Limitações conhecidas

- Planejamento estático: não monitora variação de VRAM ou queda de PCs durante a execução (re-execute o diagnóstico/planejamento se o estado da lan house mudar).
- Sem orquestração remota: cada PC recebe seu `shard_index` manualmente (pendrive, pasta compartilhada ou script local).
- Priors de capacidade são estimativas iniciais; para balanceamento fino, preencha `empirical_weight` com `tok/s` medido em cada máquina.
