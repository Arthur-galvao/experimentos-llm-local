#!/usr/bin/env bash
# =============================================================================
# run_ood_merged_lab.sh — zero-CU OOD eval of MERGED Dory checkpoints (F1b/F1c)
#                         on the college lab PCs (Ubuntu, RTX 2060 SUPER 8 GB)
# =============================================================================
#
# GUIDE (read this first — 2 minutes)
# -----------------------------------
# What this does, in order:
#   1. Preflight: repo + venv from lab_setup.sh, NVIDIA VRAM, vLLM Dory patch
#      (scripts/patch_vllm_dory.py, PR #60149 wheel), merged checkpoint sanity.
#   2. OPTIONAL --quantize-int8: RTN GPTQ W8A16 (group 128, zero_offset 1) of
#      the BF16 merged dir -> "<merged-dir>-int8-gptq-rtn-g128" (same recipe as
#      checkpoints/dory_int8_gptq_rtn_g128, produced by t4_validate.py quantize).
#   3. Full OOD eval: scripts/merge_lora_and_eval_ood.py --mode eval
#      (official lib/evals.py benches, official sampling T=1.0/top_p=0.95),
#      in the validated `last_loop` KV-cache mode (see "last_loop" below),
#      writing summary.json (Pareto: pass1/cot/total/trunc/empty_cot/tok/s)
#      + one <bench>.jsonl per benchmark under --out-dir.
#
# Prerequisites (once per lab PC, no sudo):
#   bash lab/lab_setup.sh <origem>     # pendrive or gdrive:coder-comprimido
#                                      # installs wheels py313-vllm-pr60149,
#                                      # ~/dory-lab/repo, ~/dory-lab/.venv,
#                                      # and applies patch_vllm_dory.py
#
# Usage:
#   bash lab/run_ood_merged_lab.sh --merged-dir <MERGED_BF16_DIR> \
#       [--out-dir <DIR>] [--benches he_plus,mbpp_plus,custom_quick,lcb_quick] \
#       [--backend vllm] [--kv-mode last_loop] [--quantize-int8] \
#       [--quantized-dir <DIR>] [--extra-flags "<flags>"] [--dry-run]
#
# Examples:
#   # Lab PC (2060S 8 GB) — INT8 path, smoke first, then full:
#   bash lab/run_ood_merged_lab.sh --merged-dir ~/dory-lab/drive/checkpoints/f1b_merged \
#       --quantize-int8 --extra-flags "--smoke --smoke-n 2"     # sanity, ~minutes
#   bash lab/run_ood_merged_lab.sh --merged-dir ~/dory-lab/drive/checkpoints/f1b_merged \
#       --quantize-int8 --out-dir ~/dory-lab/drive/results/ood_merged/f1b \
#       --benches he_plus,mbpp_plus,custom_quick,lcb_quick
#   # Big GPU (>=16 GB, e.g. Colab L4/A100 with the PR60149 wheel) — BF16 direct:
#   bash lab/run_ood_merged_lab.sh --merged-dir /content/f1b_merged --backend vllm
#
# *** THE 8 GB CONSTRAINT — READ BEFORE RUNNING ON THE 2060S ***
# A BF16 merged Dory 4B checkpoint is ~8 GB of weights alone. On an 8 GB
# RTX 2060 SUPER, vLLM cannot fit BF16 weights + KV cache + activations:
# it will OOM (or fail even earlier reserving the KV cache). This script
# therefore BLOCKS a BF16 eval on a <16 GB GPU unless you pass
# --allow-bf16-on-small-gpu (do not, unless you enjoy OOM logs). Two honest
# ways to run:
#   (a) LAB 2060S 8 GB: quantize first, exactly like the validated lab INT8:
#         bash lab/run_ood_merged_lab.sh --merged-dir <BF16> --quantize-int8 ...
#       (or pre-quantized on A100/Colab and copied in on the pendrive).
#   (b) BIG GPU >=16 GB (Colab L4 24 GB / A100): run BF16 directly, no
#       --quantize-int8, with the vLLM PR60149 wheel installed.
#
# last_loop: scripts/merge_lora_and_eval_ood.py has NO --kv-mode flag and
# lib/evals.py calls lib/gen.generate() without recurrent_kv_cache_mode
# (default "per_loop"). The lab-validated fast mode is `last_loop`
# (STATUS_2026-11-30: +10-28% tok/s, zero-OOM to 24576 ctx on the 2060S via
# lab/tune_vllm.py --kv-mode last_loop). So --kv-mode last_loop (default)
# runs the eval through a small launcher generated under --out-dir/
# .launcher/ that monkeypatches lib.evals.generate to pass
# recurrent_kv_cache_mode="last_loop" — the repo itself is NOT modified.
# --kv-mode per_loop runs the merge script verbatim. Note: last_loop only
# takes effect on the vLLM path (lib/gen.py hf_overrides); with --backend hf
# the merged config.json (written per_loop by --mode merge) is what you get.
#
# Known limits (verified against lib/gen.py / t4_validate.py, not hidden):
#   * gpu_memory_utilization is hardcoded 0.90 in lib/gen.py's vLLM engine
#     (LAB_VRAM_GIB only drives t4_validate.py's INT8 smoke). 0.90 x 8 GB
#     ~= 7.2 GiB — use a TTY (Ctrl+Alt+F3) if the desktop eats VRAM.
#   * lib/gen.py forces dtype="bfloat16" for vLLM, while the validated INT8
#     lab path (t4_validate.py) uses float16. Hence: smoke-test the INT8
#     merged dir (--smoke) before committing to a full 2060S run.
#   * t4_validate.py `quantize` only quantizes the HF base repo, so this
#     script embeds a merged-dir quantizer reusing its quantize_rtn_int8().
#
# Env overrides: DORY_LAB_HOME (default ~/dory-lab), DORY_REPO_DIR,
# DORY_VENV_PY, LAB_VRAM_GIB (default: free VRAM - 0.35 GiB, like lab_bench.sh).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DORY_LAB_HOME="${DORY_LAB_HOME:-$HOME/dory-lab}"

MERGED_DIR=""
OUT_DIR=""
BENCHES="he_plus,mbpp_plus,custom_quick,lcb_quick"
BACKEND="vllm"
KV_MODE="last_loop"
EXTRA_FLAGS=""
QUANTIZE_INT8=0
QUANTIZED_DIR=""
ALLOW_BF16_SMALL=0
DRY_RUN=0
SMOKE_HINT=0

usage() {
  cat <<'EOF'
Uso:
  bash lab/run_ood_merged_lab.sh --merged-dir <DIR> [opções]

Obrigatório:
  --merged-dir DIR        Checkpoint BF16 mesclado (F1b/F1c), ou já quantizado INT8.
Opções:
  --out-dir DIR           Saída do eval (summary.json + <bench>.jsonl).
                          Padrão: $DORY_LAB_HOME/drive/results/ood_merged/<nome>_ood
                          (ou <repo>/results/ood_eval-<nome> sem lab_setup).
  --benches LISTA         he_plus,mbpp_plus,custom_quick,lcb_quick (padrão: as 4)
  --backend vllm|hf|auto  Backend do merge script (padrão: vllm)
  --kv-mode last_loop|per_loop
                          last_loop = modo validado no lab (padrão); per_loop = verbatim.
  --quantize-int8         Gera INT8 GPTQ RTN g128 do --merged-dir antes do eval.
  --quantized-dir DIR     Saída da quantização (padrão: <merged-dir>-int8-gptq-rtn-g128)
  --allow-bf16-on-small-gpu
                          Libera BF16 em GPU <16 GB (vai dar OOM na 2060S; não use lá).
  --extra-flags "FLAGS"   Flags extras ao merge script, ex.: "--smoke --smoke-n 5",
                          "--force", "--max-new-tokens 16000 --run-id f1b_ood"
  --dry-run               Só imprime pré-checagens + comandos exatos; não gera nada.
  -h, --help              Esta ajuda.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --merged-dir)    MERGED_DIR="${2:-}"; shift 2 ;;
    --out-dir)       OUT_DIR="${2:-}"; shift 2 ;;
    --benches)       BENCHES="${2:-}"; shift 2 ;;
    --backend)       BACKEND="${2:-}"; shift 2 ;;
    --kv-mode)       KV_MODE="${2:-}"; shift 2 ;;
    --quantized-dir) QUANTIZED_DIR="${2:-}"; shift 2 ;;
    --extra-flags)   EXTRA_FLAGS="${2:-}"; shift 2 ;;
    --quantize-int8) QUANTIZE_INT8=1; shift ;;
    --allow-bf16-on-small-gpu) ALLOW_BF16_SMALL=1; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "ERRO: argumento desconhecido: $1" >&2; usage >&2; exit 1 ;;
  esac
done

[ -n "$MERGED_DIR" ] || { echo "ERRO: --merged-dir é obrigatório." >&2; usage >&2; exit 1; }
case "$BACKEND" in vllm|hf|auto) ;; *) echo "ERRO: --backend deve ser vllm|hf|auto (veio: $BACKEND)" >&2; exit 1 ;; esac
case "$KV_MODE" in last_loop|per_loop) ;; *) echo "ERRO: --kv-mode deve ser last_loop|per_loop (veio: $KV_MODE)" >&2; exit 1 ;; esac
[ -n "$BENCHES" ] || { echo "ERRO: --benches vazio." >&2; exit 1; }

# --- Resolve repo + venv (lab_setup layout first, plain clone/Colab second) ---
REPO_DIR="${DORY_REPO_DIR:-}"
if [ -z "$REPO_DIR" ]; then
  if [ -f "$SCRIPT_DIR/../scripts/merge_lora_and_eval_ood.py" ]; then
    REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"              # running inside a clone
  else
    REPO_DIR="$DORY_LAB_HOME/repo"                        # lab_setup.sh layout
  fi
fi
MERGE_PY="$REPO_DIR/scripts/merge_lora_and_eval_ood.py"
T4_PY="$REPO_DIR/scripts/t4_validate.py"
PATCH_PY="$REPO_DIR/scripts/patch_vllm_dory.py"

VENV_PY="${DORY_VENV_PY:-}"
if [ -z "$VENV_PY" ]; then
  if [ -x "$DORY_LAB_HOME/.venv/bin/python" ]; then
    VENV_PY="$DORY_LAB_HOME/.venv/bin/python"             # lab_setup.sh venv
  else
    VENV_PY="$(command -v python3 || true)"               # Colab / plain clone
  fi
fi

# Default out-dir (persistable on the lab drive/pendrive when available).
MERGED_BASENAME="$(basename "${MERGED_DIR%/}")"
if [ -z "$OUT_DIR" ]; then
  if [ -d "$DORY_LAB_HOME/drive" ]; then
    OUT_DIR="$DORY_LAB_HOME/drive/results/ood_merged/${MERGED_BASENAME}_ood"
  else
    OUT_DIR="$REPO_DIR/results/ood_eval-${MERGED_BASENAME}"
  fi
fi
[ -n "$QUANTIZED_DIR" ] || QUANTIZED_DIR="${MERGED_DIR%/}-int8-gptq-rtn-g128"

# Env mirror of lab/lab_bench.sh (lines 82-87) + lab_setup.sh cache vars.
export CODER_DRIVE_ROOT="${CODER_DRIVE_ROOT:-$DORY_LAB_HOME/drive}"
export DORY_INT8_DIR="${DORY_INT8_DIR:-$DORY_LAB_HOME/drive/checkpoints/dory_int8_gptq_rtn_g128}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export HF_HOME="${HF_HOME:-$DORY_LAB_HOME/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$DORY_LAB_HOME/hf_cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$DORY_LAB_HOME/hf_cache/datasets}"
export DORY_OOD_KV_MODE="$KV_MODE"

echo "========================================================================"
echo "DORY OOD MERGED EVAL (lab runner)"
echo "  merged-dir    : $MERGED_DIR"
echo "  out-dir       : $OUT_DIR"
echo "  benches       : $BENCHES"
echo "  backend       : $BACKEND   kv-mode: $KV_MODE"
echo "  quantize-int8 : $QUANTIZE_INT8  -> $QUANTIZED_DIR"
echo "  repo          : $REPO_DIR"
echo "  python        : ${VENV_PY:-<não encontrado>}"
echo "========================================================================"

# --- Preflight: merged checkpoint ---
EVAL_DIR="$MERGED_DIR"
if [ "$QUANTIZE_INT8" -eq 1 ]; then
  EVAL_DIR="$QUANTIZED_DIR"
fi

if [ -d "$MERGED_DIR" ]; then
  [ -s "$MERGED_DIR/config.json" ] || { echo "ERRO: $MERGED_DIR/config.json ausente/vazio." >&2; exit 1; }
  if ! ls "$MERGED_DIR"/*.safetensors "$MERGED_DIR"/pytorch_model*.bin >/dev/null 2>&1; then
    echo "ERRO: nenhum peso (.safetensors/pytorch_model*.bin) em $MERGED_DIR." >&2; exit 1
  fi
  # Is the source already INT8 GPTQ? (config.json quantization_config)
  if grep -q '"quant_method"[[:space:]]*:[[:space:]]*"gptq"' "$MERGED_DIR/config.json" 2>/dev/null; then
    echo "[OK] --merged-dir já é INT8 GPTQ; --quantize-int8 desnecessário (ignorada a requantização se destino existir)."
    EVAL_DIR="$MERGED_DIR"; QUANTIZE_INT8=0
  fi
else
  echo "AVISO: --merged-dir '$MERGED_DIR' não existe neste host (ok em --dry-run; na execução real é erro)." >&2
  [ "$DRY_RUN" -eq 1 ] || exit 1
fi

# --- Preflight: GPU VRAM (the 8 GB honesty check) ---
GPU_TOTAL_MIB=0; GPU_FREE_MIB=0; GPU_NAME=""
if command -v nvidia-smi >/dev/null 2>&1; then
  read -r GPU_NAME GPU_TOTAL_MIB GPU_FREE_MIB < <(
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' | awk -F',' '{print $1","$2","$3}' | tr ',' ' '
  ) || true
fi
echo "GPU: ${GPU_NAME:-<indisponível>} total=${GPU_TOTAL_MIB} MiB free=${GPU_FREE_MIB} MiB"

if [ -z "${LAB_VRAM_GIB:-}" ] && [ "${GPU_FREE_MIB:-0}" -gt 0 ] 2>/dev/null; then
  # Same formula as lab/lab_bench.sh: free - 0.35 GiB (drives t4_validate only).
  LAB_VRAM_GIB="$(awk -v m="$GPU_FREE_MIB" 'BEGIN{printf "%.2f", m/1024.0 - 0.35}')"
  export LAB_VRAM_GIB
fi
echo "LAB_VRAM_GIB=${LAB_VRAM_GIB:-<unset>} (só afeta t4_validate; lib/gen usa gpu_mem_util=0.90 fixo)"

if [ "$QUANTIZE_INT8" -eq 0 ] && [ "$ALLOW_BF16_SMALL" -eq 0 ] && [ "$BACKEND" != "hf" ]; then
  if [ "${GPU_TOTAL_MIB:-0}" -gt 0 ] && [ "$GPU_TOTAL_MIB" -lt 16384 ]; then
    cat <<EOF
ERRO: checkpoint BF16 (~8 GB de pesos) não cabe com KV+ativações numa GPU de
${GPU_TOTAL_MIB} MiB (< 16 GB). Rodar assim na RTX 2060 SUPER (8 GB) = OOM certo.
O que fazer (escolha um):
  (a) LAB 2060S: quantize INT8 (receita dory_int8_gptq_rtn_g128) e rode esse dir:
        bash lab/run_ood_merged_lab.sh --merged-dir "$MERGED_DIR" --quantize-int8 ...todo o resto...
  (b) GPU >=16 GB (Colab L4/A100 + wheel PR60149): BF16 direto, sem --quantize-int8.
EOF
    [ "$DRY_RUN" -eq 1 ] || exit 2
    echo "[dry-run] seguindo só para mostrar os comandos."
  fi
fi

# --- Preflight: repo / venv / patch (skipped as hard errors under --dry-run) ---
for f in "$MERGE_PY" "$T4_PY" "$PATCH_PY"; do
  if [ ! -f "$f" ]; then
    echo "ERRO: $f não encontrado. Rode 'bash lab/lab_setup.sh <origem>' (ou clone o repo)." >&2
    [ "$DRY_RUN" -eq 1 ] || exit 1
  fi
done
if [ -z "$VENV_PY" ] || [ ! -x "$VENV_PY" ]; then
  echo "ERRO: python do venv não encontrado (DORY_VENV_PY nem \$DORY_LAB_HOME/.venv/bin/python)." >&2
  echo "O que fazer: 'bash lab/lab_setup.sh <origem>' instala ~/dory-lab/.venv." >&2
  [ "$DRY_RUN" -eq 1 ] || exit 1
  VENV_PY="python3"
fi

# Extra flags -> argv array (no eval; simple whitespace split, no quotes inside).
EXTRA_ARR=()
if [ -n "$EXTRA_FLAGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_FLAGS)
  case " $EXTRA_FLAGS " in *" --smoke "*) SMOKE_HINT=1 ;; esac
fi

EVAL_CMD=(
  "$VENV_PY" "$MERGE_PY" --mode eval
  --merged-dir "$EVAL_DIR"
  --backend "$BACKEND"
  --benchmarks "$BENCHES"
  --output-dir "$OUT_DIR"
)
[ "${#EXTRA_ARR[@]}" -gt 0 ] && EVAL_CMD+=("${EXTRA_ARR[@]}")

printf '[cmd]'; printf ' %q' "${EVAL_CMD[@]}"; echo

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] plano:"
  echo "  1) patch check: $VENV_PY $PATCH_PY --check"
  [ "$QUANTIZE_INT8" -eq 1 ] && echo "  2) quantize INT8: $MERGED_DIR -> $QUANTIZED_DIR (launcher em \$OUT_DIR/.launcher/)"
  echo "  3) eval (kv-mode=$KV_MODE): comando acima; saída em $OUT_DIR/summary.json"
  echo "[dry-run] nada foi executado."
  exit 0
fi

# --- Step 1: vLLM Dory patch (lab_setup.sh step 7 behaviour) ---
if ! "$VENV_PY" "$PATCH_PY" --check >/dev/null 2>&1; then
  echo "[patch] aplicando patch_vllm_dory.py (PR60149)..."
  "$VENV_PY" "$PATCH_PY"
  "$VENV_PY" "$PATCH_PY" --check
fi
echo "[OK] patch do Dory aplicado/verificado."

"$VENV_PY" -c "import vllm, torch; print('[OK] vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

mkdir -p "$OUT_DIR" "$OUT_DIR/.launcher"

# --- Step 2 (optional): quantize merged BF16 -> INT8 GPTQ RTN g128 ---
# t4_validate.quantize hardcodes the HF base repo as source, so this embedded
# quantizer reuses its quantize_rtn_int8/LINEAR_RE/GROUP_SIZE/ZERO_OFFSET on
# --merged-dir. Tensor-by-tensor on CPU: needs no VRAM (the point, on 2060S).
if [ "$QUANTIZE_INT8" -eq 1 ]; then
  if [ -s "$QUANTIZED_DIR/config.json" ] && grep -q '"quant_method"[[:space:]]*:[[:space:]]*"gptq"' "$QUANTIZED_DIR/config.json" 2>/dev/null; then
    echo "[quantize] $QUANTIZED_DIR já é INT8 GPTQ — reusando (apague p/ refazer)."
  else
    QUANT_PY="$OUT_DIR/.launcher/quantize_merged_int8.py"
    cat > "$QUANT_PY" <<'PY'
"""RTN GPTQ W8A16 (g128, zero_offset=1) of an arbitrary merged HF dir.

Mirrors scripts/t4_validate.py cmd_quantize (which only accepts the HF base
repo): linears matching LINEAR_RE -> qweight/qzeros/scales via the repo's own
quantize_rtn_int8(); everything else copied FP16; config dtype/torch_dtype
float16 + quantization_config gptq. CPU, tensor-by-tensor (no VRAM needed).
"""
import importlib.util, json, shutil, statistics, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
repo = Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("t4_validate", repo / "scripts" / "t4_validate.py")
t4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t4)
t4._configure_runtime()  # resolves LINEAR_RE without touching the GPU

import torch
from safetensors import safe_open
from safetensors.torch import save_file

files = sorted(src.glob("*.safetensors"))
if not files:
    sys.exit(f"[quantize] nenhum .safetensors em {src} (requer merge --mode merge com safe_serialization)")
tmp = out.with_name(out.name + ".tmp")
shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
shard, weight_map, state = {}, {}, {"bytes": 0, "n": 0, "total": 0}
def flush():
    if not shard: return
    state["n"] += 1
    name = f"model-{state['n']:05d}.safetensors"
    save_file(shard, str(tmp / name), metadata={"format": "pt"})
    weight_map.update({k: name for k in shard}); shard.clear(); state["bytes"] = 0
def add(name, t):
    t = t.contiguous().cpu(); nb = t.numel() * t.element_size()
    shard[name] = t; state["bytes"] += nb; state["total"] += nb
    if state["bytes"] >= 2 * 2**30: flush()

errs, n_q = [], 0
for f in files:
    with safe_open(str(f), framework="pt", device="cpu") as sf:
        for name in sf.keys():
            t = sf.get_tensor(name)
            m = t4.LINEAR_RE.search(name)
            quantizable = (m is not None and t.ndim == 2
                           and t.shape[1] % t4.GROUP_SIZE == 0
                           and t.shape[0] % (32 // t4.BITS) == 0)
            if not quantizable:
                add(name, t); continue
            tensors, deq = t4.quantize_rtn_int8(t, t4.GROUP_SIZE, t4.ZERO_OFFSET)
            errs.append(((deq - t.float()).norm() / t.float().norm()).item())
            prefix = name[: -len(".weight")]
            for suffix, v in tensors.items():
                add(f"{prefix}.{suffix}", v)
            n_q += 1
flush()
if n_q == 0: sys.exit("[quantize] nenhum linear casou com LINEAR_RE.")
(tmp / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": state["total"]}, "weight_map": weight_map}, indent=2))
for p in src.iterdir():
    if p.suffix != ".safetensors" and p.name not in ("model.safetensors.index.json", "config.json") and p.is_file():
        shutil.copy(p, tmp / p.name)
cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
cfg["dtype"] = "float16"; cfg["torch_dtype"] = "float16"
cfg["quantization_config"] = {"quant_method": "gptq", "bits": t4.BITS,
    "group_size": t4.GROUP_SIZE, "desc_act": False, "sym": True,
    "lm_head": False, "checkpoint_format": "gptq"}
(tmp / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
shutil.rmtree(out, ignore_errors=True); tmp.rename(out)
rep = {"out": str(out), "n_quantizados": n_q,
       "erro_relativo_medio": round(statistics.mean(errs), 5),
       "erro_relativo_max": round(max(errs), 5),
       "tamanho_gib": round(state["total"] / 2**30, 2)}
(out / "quantize.json").write_text(json.dumps(rep, indent=2) + "\n")
print("[quantize] " + json.dumps(rep))
PY
    echo "=== Quantizando INT8 GPTQ RTN g128: $MERGED_DIR -> $QUANTIZED_DIR (CPU) ==="
    "$VENV_PY" "$QUANT_PY" "$MERGED_DIR" "$QUANTIZED_DIR" "$REPO_DIR"
    cp "$QUANTIZED_DIR/quantize.json" "$OUT_DIR/quantize.json" 2>/dev/null || true
  fi
fi

# --- Step 3: eval -------------------------------------------------------------
# last_loop needs the generated launcher (see header): patch lib.evals.generate
# to inject recurrent_kv_cache_mode, then call the merge script's main() with
# exactly the same argv as the verbatim command. A real file (not stdin) so
# vLLM's spawn workers can reimport __main__ safely.
TS="$(date '+%Y-%m-%d_%H%M%S')"
LOG_FILE="$OUT_DIR/run_ood_${TS}.log"

run_eval() {
  if [ "$KV_MODE" = "last_loop" ] && [ "$BACKEND" != "hf" ]; then
    LAUNCHER="$OUT_DIR/.launcher/run_eval_last_loop.py"
    cat > "$LAUNCHER" <<'PY'
"""Generated by run_ood_merged_lab.sh: force recurrent_kv_cache_mode=last_loop.

merge_lora_and_eval_ood.py exposes no kv-mode flag and lib/evals.py omits the
argument (lib/gen.generate default per_loop). Patching lib.evals.generate
here is the minimal, repo-untouched way to run the lab-validated last_loop.
"""
import importlib.util, os, sys

repo = os.environ["DORY_REPO_DIR"]
sys.path.insert(0, repo)
import lib.evals as _ev  # noqa: E402

_orig_generate = _ev.generate
def _generate_last_loop(*args, **kwargs):
    kwargs.setdefault("recurrent_kv_cache_mode", os.environ.get("DORY_OOD_KV_MODE", "last_loop"))
    return _orig_generate(*args, **kwargs)
_ev.generate = _generate_last_loop

spec = importlib.util.spec_from_file_location(
    "merge_lora_and_eval_ood", os.path.join(repo, "scripts", "merge_lora_and_eval_ood.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.main(sys.argv[1:])
PY
    echo "[eval] kv-mode=last_loop via launcher: $LAUNCHER"
    DORY_REPO_DIR="$REPO_DIR" "$VENV_PY" "$LAUNCHER" \
      --mode eval --merged-dir "$EVAL_DIR" --backend "$BACKEND" \
      --benchmarks "$BENCHES" --output-dir "$OUT_DIR" \
      ${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"}
  else
    echo "[eval] kv-mode=$KV_MODE (backend=$BACKEND): comando verbatim do merge script"
    "${EVAL_CMD[@]}"
  fi
}

if [ "$QUANTIZE_INT8" -eq 0 ] && [ "$BACKEND" = "vllm" ] && [ "$SMOKE_HINT" -eq 0 ]; then
  echo "AVISO: BF16 direto sem smoke — se for a 1ª vez nesta GPU, rode antes com --extra-flags \"--smoke --smoke-n 2\"."
fi

echo "=== OOD eval: benches=$BENCHES backend=$BACKEND kv=$KV_MODE -> $OUT_DIR ==="
set +e
run_eval 2>&1 | tee "$LOG_FILE"
rc=${PIPESTATUS[0]}
set -e

echo "========================================================================"
if [ "$rc" -eq 0 ]; then
  echo "EVAL CONCLUÍDO. Resumo: $OUT_DIR/summary.json"
  echo "Por benchmark:             $OUT_DIR/<bench>.jsonl"
  echo "Log:                       $LOG_FILE"
else
  echo "EVAL FALHOU (exit $rc). Log: $LOG_FILE"
  echo "OOM na 2060S? Feche o desktop (TTY Ctrl+Alt+F3), confirme o INT8"
  echo "(--quantize-int8) e tente o smoke: --extra-flags \"--smoke --smoke-n 2\"."
fi
echo "========================================================================"
exit "$rc"
