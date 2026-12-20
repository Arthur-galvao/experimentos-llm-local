#!/usr/bin/env python3
"""F1b — SFT com LoRA do NVIDIA Dory 1.0 4B (BF16) em L2, pronto para Colab.

Loop de treino enxuto (sem TRL/Trainer): 1 exemplo por micro-passo, acumulação de gradiente,
gradient checkpointing e loss apenas nos tokens do assistant. Mantém o pico de VRAM baixo o
suficiente para o L2 com `--max-seq-len 8192` numa GPU de 40 GiB.

Uso:
    python scripts/f1b_sft_lora_colab.py --dataset data/short_cot_sft.jsonl \
        --output-dir /content/drive/MyDrive/coder-comprimido/f1b/lora_r16

    # valida VRAM/loss/save com 2 passos de otimizador em 4 exemplos (os 4 mais longos):
    python scripts/f1b_sft_lora_colab.py --dataset data/short_cot_sft.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# `expandable_segments` reduz a fragmentação com sequências longas; tem de ser definido antes do CUDA subir.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
# L2 = 2 passos no bloco recorrente. O atributo real do config é `n_recurrent_loops`
# (não existe `num_recurrent_steps`); `DoryForCausalLM.set_loops()` é o setter oficial.
L2_LOOPS = 2
KV_CACHE_MODE = "per_loop"
# Tags do template do Dory: iguais a lib/gen.py:18-19. Com `add_generation_prompt` o prompt
# já termina em <think>, então a completion NUNCA reabre o tag.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# `g_proj` é o gate de saída da atenção do Dory (não existe em Llama/Mistral): precisa entrar no LoRA.
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
MAX_GRAD_NORM = 1.0
DRY_RUN_SAMPLES = 4
DRY_RUN_STEPS = 2


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _gb(n_bytes: int) -> float:
    return float(n_bytes) / (1024.0**3)


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return _gb(torch.cuda.max_memory_allocated())


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("[f1b] precisa de GPU CUDA (Colab) — treino bf16 em CPU não é suportado")
    return torch.device("cuda", torch.cuda.current_device())


def _find_dory_root(model: Any) -> Any:
    """Acha o `DoryForCausalLM` real, atravessando `PeftModel`/wrappers (que fazem `__getattr__` forward)."""
    candidates: list[Any] = []
    stack: list[Any] = [model]
    seen: set[int] = set()
    while stack:
        module = stack.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        backbone = getattr(module, "backbone", None)
        if backbone is not None and hasattr(backbone, "layers") and hasattr(module, "lm_head"):
            candidates.append(module)
        for attr in ("base_model", "model", "backbone", "module"):
            sub = getattr(module, attr, None)
            if isinstance(sub, torch.nn.Module):
                stack.append(sub)
    # Prefere quem tem o config de verdade (`PeftModel.config` é um PeftConfig sem os campos do Dory).
    for cand in candidates:
        if hasattr(getattr(cand, "config", None), "n_recurrent_loops"):
            return cand
    return candidates[0] if candidates else None


def _set_l2(model: Any) -> Any:
    """Força L2 (`n_recurrent_loops=2`) no modelo, antes e depois do wrap do PEFT."""
    root = _find_dory_root(model)
    if root is None:
        raise RuntimeError("não achei o módulo raiz do Dory (esperava `backbone` + `lm_head`)")
    if hasattr(root, "set_loops"):
        root.set_loops(L2_LOOPS, kv_cache_mode=KV_CACHE_MODE)
    for owner in (root, getattr(root, "backbone", None)):
        cfg = getattr(owner, "config", None)
        if cfg is not None:
            setattr(cfg, "n_recurrent_loops", L2_LOOPS)
            setattr(cfg, "kv_cache_mode", KV_CACHE_MODE)
            setattr(cfg, "use_cache", False)
    got = int(getattr(root.config, "n_recurrent_loops", 0))
    if got != L2_LOOPS:
        raise RuntimeError(f"L2 não aplicado: n_recurrent_loops={got}")
    print(
        f"[f1b] L2 ativo: n_recurrent_loops={got} | kv_cache_mode="
        f"{getattr(root.config, 'kv_cache_mode', '?')} | use_cache=False"
    )
    return root


def _ensure_repo_on_path() -> None:
    """Põe a raiz do repo no `sys.path` (inclusive `/content/coder-comprimido`, no Colab)."""
    for cand in (Path("/content/coder-comprimido"), _repo_root()):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _preflight_imports() -> dict[str, Any]:
    """Importa `lib.dory` e `peft` ANTES de baixar/carregar os ~8 GB do Dory.

    Sem isso, ambiente quebrado só aparecia depois do download. E `lib.dory` não é opcional: o antigo
    fallback `AutoModelForCausalLM(..., trust_remote_code=True)` carregava sem `_check_loading_info`,
    então um checkpoint parcial passaria com pesos aleatórios em silêncio.
    """
    _ensure_repo_on_path()
    try:
        from lib.dory import load_dory  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"[f1b] `lib.dory` indisponível ({type(exc).__name__}: {exc}). Rode a partir da raiz do "
            "coder-comprimido (ou clone o repo em /content/coder-comprimido). O fallback via "
            "AutoModelForCausalLM(trust_remote_code=True) foi removido de propósito: sem lib.dory o "
            "`_check_loading_info` não roda e um checkpoint incompatível carrega pesos aleatórios calado."
        ) from exc
    try:
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"[f1b] `peft` indisponível ({type(exc).__name__}: {exc}); instale com `pip install peft`"
        ) from exc
    return {"load_dory": load_dory, "LoraConfig": LoraConfig, "get_peft_model": get_peft_model}


def _load_dory_model(device: torch.device, deps: dict[str, Any]) -> tuple[Any, Any, str]:
    """Carrega o Dory (bf16, L2) só pelo `lib.dory` — sem fallback `trust_remote_code`."""
    device_map = {"": 0} if device.type == "cuda" else None
    model, tok = deps["load_dory"](
        DORY_REPO,
        n_loops=L2_LOOPS,
        kv_cache_mode=KV_CACHE_MODE,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    return model, tok, "lib.dory"


def _config_summary(root: Any) -> dict[str, Any]:
    cfg = root.config
    return {
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "n_input_layers": int(getattr(cfg, "n_input_layers", 0)),
        "n_recurrent_layers": int(getattr(cfg, "n_recurrent_layers", 0)),
        "n_output_layers": int(getattr(cfg, "n_output_layers", 0)),
        "n_recurrent_loops": int(getattr(cfg, "n_recurrent_loops", 0)),
        "kv_cache_mode": str(getattr(cfg, "kv_cache_mode", "?")),
        "hidden_size": int(getattr(cfg, "hidden_size", 0)),
        "intermediate_size": int(getattr(cfg, "intermediate_size", 0)),
        "num_attention_heads": int(getattr(cfg, "num_attention_heads", 0)),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", 0)),
        "vocab_size": int(getattr(cfg, "vocab_size", 0)),
        "sliding_window": int(getattr(cfg, "sliding_window", 0)),
        "max_position_embeddings": int(getattr(cfg, "max_position_embeddings", 0)),
        "dtype": str(getattr(root, "dtype", "?")),
    }


def _detect_lora_targets(model: Any) -> tuple[list[str], list[str]]:
    """Nomes-folha dos `nn.Linear` presentes no modelo, casados com as projeções do Dory."""
    leaf_names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf_names.add(name.rsplit(".", 1)[-1])
    wanted = set(ATTN_TARGETS) | set(MLP_TARGETS)
    matched = sorted(leaf_names & wanted)
    if not matched:
        print("[f1b] ERRO: nenhuma projeção conhecida do Dory encontrada. Lineares disponíveis:")
        for leaf in sorted(leaf_names):
            print(f"  - {leaf}")
        raise SystemExit("[f1b] ajuste ATTN_TARGETS/MLP_TARGETS para os nomes acima")
    return matched, sorted(leaf_names)


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"[f1b] dataset não encontrado: {path}")
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data") or data.get("rows") or []
        return [r for r in data if isinstance(r, dict)]
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for ln_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"[f1b] JSON inválido em {path}:{ln_no}: {exc}") from exc
    return rows


def _task_id(row: dict) -> Any:
    """Identificador da linha para o log (`task_id`, `id`, ...) — só para rastrear descartes."""
    for key in ("task_id", "id", "task", "problem_id", "name"):
        val = row.get(key)
        if val not in (None, ""):
            return val
    return None


def _preflight_dataset(path: Path) -> tuple[list[dict], dict[str, Any]]:
    """Valida e filtra o dataset ANTES do modelo: erro de config não pode custar download nem CU."""
    if not path.exists():
        raise SystemExit(f"[f1b] dataset não encontrado: {path}")
    if not path.is_file():
        raise SystemExit(f"[f1b] --dataset não é um arquivo: {path}")
    if path.stat().st_size == 0:
        raise SystemExit(f"[f1b] dataset vazio: {path}")
    if not os.access(path, os.R_OK):
        raise SystemExit(f"[f1b] dataset sem permissão de leitura: {path}")
    rows = _load_rows(path)
    usable: list[dict] = []
    dropped: list[Any] = []
    for row in rows:
        try:
            _row_to_messages(row)
        except ValueError:
            dropped.append(_task_id(row))
            continue
        usable.append(row)
    if not usable:
        raise SystemExit(f"[f1b] nenhuma linha utilizável em {path} ({len(rows)} linhas lidas)")
    print(
        f"[f1b] preflight dataset OK: {len(usable)}/{len(rows)} linhas utilizáveis "
        f"({len(dropped)} sem schema válido: {dropped[:10]})"
    )
    return usable, {"n_rows": len(rows), "n_skipped": len(dropped), "pre_dropped_task_ids": dropped[:50]}


def _build_prompt(tok: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        return str(tok.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs))
    except TypeError:  # template sem o kwarg `enable_thinking`
        return str(tok.apply_chat_template(messages, **kwargs))


def _row_to_messages(row: dict) -> tuple[list[dict[str, str]], str | tuple[str, str]]:
    """-> (mensagens do prompt, completion | (cot, answer)). Aceita messages, prompt/completion e o schema do F1a."""
    msgs_in = row.get("messages")
    if isinstance(msgs_in, list) and msgs_in:
        msgs = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in msgs_in
            if isinstance(m, dict)
        ]
        if not msgs or msgs[-1]["role"] != "assistant":
            raise ValueError("`messages` precisa terminar com um turno do assistant")
        return msgs[:-1], msgs[-1]["content"]

    if row.get("prompt") is not None and row.get("completion") is not None:
        system = row.get("system")
        msgs = ([{"role": "system", "content": str(system)}] if system else []) + [
            {"role": "user", "content": str(row["prompt"])}
        ]
        return msgs, str(row["completion"])

    user = row.get("user") if row.get("user") is not None else row.get("problem")
    if user is not None and ("cot" in row or "answer" in row):
        system = row.get("system")
        msgs = ([{"role": "system", "content": str(system)}] if system else []) + [
            {"role": "user", "content": str(user)}
        ]
        return msgs, (str(row.get("cot") or "").strip(), str(row.get("answer") or "").strip())

    raise ValueError("linha sem `messages`, `prompt`/`completion` ou `user`(ou `problem`)+`cot`/`answer`")


def _completion_from_cot(prompt: str, cot: str, answer: str) -> tuple[str, bool]:
    """Monta o turno do assistant respeitando o que o chat template já pré-preencheu.

    Devolve `(completion, cot_descartada)`.
    """
    tail = prompt[-64:]
    if THINK_CLOSE in tail:  # template já fechou o <think> (enable_thinking=False): só a resposta
        return answer, bool(cot)
    if tail.rstrip().endswith(THINK_OPEN):
        return (f"{cot}\n{THINK_CLOSE}\n\n{answer}" if cot else f"{THINK_CLOSE}\n\n{answer}"), False
    if cot:  # template sem <think>: o turno inteiro é nosso
        return f"{THINK_OPEN}\n{cot}\n{THINK_CLOSE}\n\n{answer}", False
    return f"{THINK_OPEN}\n{THINK_CLOSE}\n\n{answer}", False


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _encode(tok: Any, prompt: str, completion: str, max_seq_len: int) -> tuple[dict | None, str]:
    """Tokeniza prompt+completion e mascara o prompt com -100 (loss só nos tokens do assistant).

    Devolve `(exemplo, motivo)` com `motivo` em `{"ok", "over_len", "no_assistant"}`. Exemplo maior que
    `--max-seq-len` é DESCARTADO, nunca truncado: cortar o fim comeria o EOS e o final da resposta.
    """
    eos = getattr(tok, "eos_token", None)
    if eos and not completion.endswith(eos):
        completion = completion + eos
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    # O BPE pode fundir tokens na fronteira: o prefixo real é o prefixo comum, não `len(prompt_ids)`.
    prefix = _common_prefix_len(prompt_ids, full_ids)
    if len(full_ids) > max_seq_len:
        return None, "over_len"
    labels = [-100] * prefix + full_ids[prefix:]
    n_assistant = sum(1 for lab in labels if lab != -100)
    if n_assistant == 0:
        return None, "no_assistant"
    return {"input_ids": full_ids, "labels": labels, "n_assistant": n_assistant}, "ok"


def _build_dataset(
    rows: list[dict],
    tok: Any,
    max_seq_len: int,
    enable_thinking: bool,
    preflight: dict[str, Any] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Tokeniza as linhas já validadas no preflight; exemplos longos demais são descartados, não cortados."""
    pre = preflight or {}
    examples: list[dict] = []
    stats: dict[str, Any] = {
        "n_rows": int(pre.get("n_rows", len(rows))),
        "n_skipped": int(pre.get("n_skipped", 0)),
        "n_too_long": 0,
        "n_dropped_cot": 0,
    }
    too_long: list[Any] = []
    warnings = 0
    for row in rows:
        try:
            messages, payload = _row_to_messages(row)
        except ValueError as exc:
            stats["n_skipped"] += 1
            if warnings < 3:
                print(f"[f1b] AVISO: linha ignorada ({exc})")
                warnings += 1
            continue
        prompt = _build_prompt(tok, messages, enable_thinking)
        if isinstance(payload, str):
            completion = payload
        else:
            completion, dropped = _completion_from_cot(prompt, payload[0], payload[1])
            stats["n_dropped_cot"] += int(dropped)
        if not completion.strip():
            stats["n_skipped"] += 1
            continue
        example, reason = _encode(tok, prompt, completion, max_seq_len)
        if example is None:
            stats["n_skipped"] += 1
            if reason == "over_len":
                too_long.append(_task_id(row))
            continue
        examples.append(example)

    stats["n_too_long"] = len(too_long)
    stats["too_long_task_ids"] = too_long[:50]
    if too_long:
        print(
            f"[f1b] AVISO: {len(too_long)} exemplo(s) acima de --max-seq-len={max_seq_len} descartado(s) "
            f"(sem truncar: preserva o EOS e o fim da resposta) | task_ids: {too_long[:10]}"
        )
    if not examples:
        raise SystemExit("[f1b] nenhum exemplo utilizável no dataset")
    total_tokens = sum(len(e["input_ids"]) for e in examples)
    assistant_tokens = sum(e["n_assistant"] for e in examples)
    stats.update(
        n_examples=len(examples),
        total_tokens=total_tokens,
        assistant_tokens=assistant_tokens,
        avg_tokens=round(total_tokens / len(examples), 1),
        avg_assistant_tokens=round(assistant_tokens / len(examples), 1),
    )
    return examples, stats


def _enable_gradient_checkpointing(model: Any, root: Any) -> None:
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    except Exception as exc:  # noqa: BLE001 - cai no caminho direto abaixo
        print(f"[f1b] gradient_checkpointing_enable falhou ({exc}); ligando direto no backbone")
    backbone = getattr(root, "backbone", None)
    if backbone is not None:
        # `DoryModel.forward` lê exatamente este atributo antes de chamar `torch.utils.checkpoint`.
        backbone.gradient_checkpointing = True
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:  # noqa: BLE001 - opcional (checkpointing não-reentrante já cobre)
            pass
    gc_on = getattr(backbone, "gradient_checkpointing", False)
    print(f"[f1b] gradient checkpointing: backbone.gradient_checkpointing={gc_on}")


def _make_optimizer(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    except (TypeError, RuntimeError):  # sem fused (CPU/versão antiga do torch)
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def _make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.03):
    warmup = max(1, int(total_steps * warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _forward_accepts_n_loops(model: Any, root: Any) -> bool:
    """O forward aceita `n_loops`? Lido da assinatura — sem forward extra (não gasta CUDA nem VRAM)."""
    try:
        root_params = inspect.signature(root.forward).parameters
    except (TypeError, ValueError):
        root_params = {}
    if "n_loops" not in root_params:
        print("[f1b] forward do Dory não expõe `n_loops`; o L2 fica só via config.n_recurrent_loops")
        return False
    if model is root:
        return True
    try:
        wrapper_params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        wrapper_params = {}
    passes_kwargs = "n_loops" in wrapper_params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in wrapper_params.values()
    )
    if not passes_kwargs:
        print("[f1b] wrapper (PEFT) não repassa `n_loops`; o L2 fica só via config.n_recurrent_loops")
    return passes_kwargs


def _train_micro_step(
    model: Any, example: dict, device: torch.device, grad_accum: int, pass_n_loops: bool
) -> tuple[float, int]:
    ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    kwargs: dict[str, Any] = {"use_cache": False}
    if pass_n_loops:
        kwargs["n_loops"] = L2_LOOPS
    # batch=1 e sem padding: a máscara causal do lib/dory.py já cobre tudo. Passar `attention_mask`
    # faria o lib/dory.py expandir e clonar um bias [q, kv] por camada (l. 422-435) — VRAM/tempo à toa.
    out = model(input_ids=ids, labels=labels, **kwargs)
    loss = out.loss
    if loss is None or not torch.isfinite(loss):
        return float("nan"), len(example["input_ids"])
    (loss / grad_accum).backward()
    return float(loss.detach()), len(example["input_ids"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F1b: SFT com LoRA do NVIDIA Dory 1.0 4B (BF16) em L2, pronto para Colab."
    )
    parser.add_argument("--dataset", required=True, help="JSONL do SFT (ex.: data/short_cot_sft.jsonl)")
    parser.add_argument("--output-dir", default=None, help="onde salvar o adapter LoRA + train_metrics.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="usa o template com <think> já fechado (a CoT do exemplo é descartada)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="2 passos de otimizador em 4 exemplos (os mais longos) para validar VRAM/loss/save",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_seq_len < 128:
        raise SystemExit("[f1b] --max-seq-len muito pequeno")

    epochs = 1 if args.dry_run else args.epochs
    grad_accum = 2 if args.dry_run else max(1, args.grad_accum)
    _seed_everything(args.seed)
    device = _resolve_device()
    torch.cuda.reset_peak_memory_stats()

    # 0. Preflight (imports + dataset) ANTES de baixar/carregar os ~8 GB do Dory: `--dataset` errado
    #    ou `lib.dory`/`peft` ausente têm de falhar aqui, com 0 CU gasta e 0 byte baixado.
    deps = _preflight_imports()
    rows, preflight = _preflight_dataset(Path(args.dataset).expanduser())
    LoraConfig, get_peft_model = deps["LoraConfig"], deps["get_peft_model"]

    repo_root = _repo_root()
    if args.output_dir:
        out_dir = Path(args.output_dir).expanduser()
    elif args.dry_run:
        out_dir = repo_root / "checkpoints" / "f1b_dry_run"
    else:
        out_dir = repo_root / "checkpoints" / f"f1b_lora_r{args.lora_r}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(
            f"[f1b] DRY-RUN: {DRY_RUN_STEPS} passos de otimizador em {DRY_RUN_SAMPLES} exemplos "
            f"(grad_accum={grad_accum}) — valida VRAM/loss/save antes de gastar CU"
        )

    # 1. Modelo + tokenizer (bf16, L2).
    model, tok, source = _load_dory_model(device, deps)
    root = _set_l2(model)
    config = _config_summary(root)
    print(
        f"[f1b] {DORY_REPO} via {source} | {config['num_hidden_layers']} camadas "
        f"({config['n_input_layers']} in + {config['n_recurrent_layers']} rec + {config['n_output_layers']} out) | "
        f"hidden={config['hidden_size']} | vocab={config['vocab_size']}"
    )

    # 2. LoRA nas projeções de atenção + MLP (`peft` já veio do preflight).
    targets, all_linears = _detect_lora_targets(root)
    print(f"[f1b] LoRA targets: {targets}")
    print(f"[f1b] lineares vistos ({len(all_linears)}): {all_linears}")
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    root = _set_l2(model)  # reafirma L2 no modelo já envelopado
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[f1b] treináveis: {n_trainable:,} / {n_total:,} "
        f"({100.0 * n_trainable / max(1, n_total):.2f}%) em {len(trainable)} tensores"
    )

    # 3. Gradient checkpointing + dataset (as linhas já foram validadas no preflight).
    _enable_gradient_checkpointing(model, root)
    examples, dstats = _build_dataset(
        rows, tok, args.max_seq_len, enable_thinking=not args.no_thinking, preflight=preflight
    )
    print(
        f"[f1b] dataset {args.dataset}: {dstats['n_examples']} exemplos | "
        f"média {dstats['avg_tokens']} tok ({dstats['avg_assistant_tokens']} no assistant) | "
        f"longos demais {dstats['n_too_long']} | ignorados {dstats['n_skipped']} | "
        f"CoT descartada {dstats['n_dropped_cot']}"
    )
    if args.dry_run:
        # Os mais longos = pior caso de VRAM; é isso que o dry-run precisa provar que cabe.
        examples = sorted(examples, key=lambda e: -len(e["input_ids"]))[:DRY_RUN_SAMPLES]
        print(f"[f1b] dry-run usando {len(examples)} exemplos, max {max(len(e['input_ids']) for e in examples)} tokens")

    # 4. Stream de índices (epoch, exemplo) e passos planejados.
    rng = random.Random(args.seed)
    stream: list[tuple[int, int]] = []
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        stream.extend((epoch, idx) for idx in order)
    planned = max(1, math.ceil(len(stream) / grad_accum))
    total_steps = min(planned, DRY_RUN_STEPS) if args.dry_run else planned

    optimizer = _make_optimizer(trainable, args.lr)
    scheduler = _make_scheduler(optimizer, total_steps)
    pass_n_loops = _forward_accepts_n_loops(model, root)
    torch.cuda.reset_peak_memory_stats()

    # 5. Loop de treino.
    steps_log: list[dict[str, Any]] = []
    total_tokens_seen = 0
    nan_micro = 0
    t_start = time.time()
    pos = 0
    step = 0
    while pos < len(stream) and step < total_steps:
        chunk = stream[pos : pos + grad_accum]
        pos += len(chunk)
        optimizer.zero_grad(set_to_none=True)
        step_t0 = time.time()
        chunk_loss = 0.0
        chunk_tokens = 0
        chunk_nan = 0
        for _epoch, idx in chunk:
            loss, n_tok = _train_micro_step(model, examples[idx], device, grad_accum, pass_n_loops)
            chunk_tokens += n_tok
            if math.isnan(loss):
                chunk_nan += 1
                nan_micro += 1
            else:
                chunk_loss += loss
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
        lr_now = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        step += 1
        total_tokens_seen += chunk_tokens
        torch.cuda.synchronize()
        step_s = time.time() - step_t0
        mean_loss = chunk_loss / max(1, len(chunk) - chunk_nan)
        peak = _peak_vram_gb()
        print(
            f"[f1b] step {step:>4d}/{total_steps} | loss {mean_loss:.4f} | lr {lr_now:.2e} | "
            f"grad {float(grad_norm):.3f} | pico {peak:.1f} GB | {step_s:.1f}s"
        )
        steps_log.append(
            {
                "step": step,
                "epoch": int(chunk[0][0]),
                "loss": round(mean_loss, 6),
                "lr": lr_now,
                "grad_norm": round(float(grad_norm), 6),
                "tokens": chunk_tokens,
                "peak_vram_gb": round(peak, 3),
                "elapsed_s": round(step_s, 3),
            }
        )

    torch.cuda.synchronize()
    elapsed = time.time() - t_start
    peak_vram = _peak_vram_gb()

    # 6. Salva adapter + métricas.
    model.save_pretrained(str(out_dir))
    try:
        tok.save_pretrained(str(out_dir))
    except Exception as exc:  # noqa: BLE001 - tokenizer já está no Hub; não é bloqueante
        print(f"[f1b] AVISO: tokenizer não salvo ({exc})")

    first_loss = steps_log[0]["loss"] if steps_log else None
    last_loss = steps_log[-1]["loss"] if steps_log else None
    metrics: dict[str, Any] = {
        "script": "f1b_sft_lora_colab",
        "dry_run": bool(args.dry_run),
        "model": {
            "repo": DORY_REPO,
            "load_source": source,
            "precision": "bfloat16",
            "l2": {"n_recurrent_loops": L2_LOOPS, "kv_cache_mode": KV_CACHE_MODE},
            "config": config,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": 2 * args.lora_r,
            "dropout": 0.05,
            "target_modules": targets,
            "trainable_params": n_trainable,
            "total_params": n_total,
            "trainable_frac": round(n_trainable / max(1, n_total), 6),
        },
        "training": {
            "epochs": epochs,
            "lr": args.lr,
            "max_seq_len": args.max_seq_len,
            "grad_accum": grad_accum,
            "micro_batch_size": 1,
            "seed": args.seed,
            "enable_thinking": not args.no_thinking,
            "gradient_checkpointing": True,
            "n_loops_passed_to_forward": pass_n_loops,
        },
        "dataset": {"path": str(args.dataset), **dstats},
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_total_gb": round(_gb(torch.cuda.get_device_properties(0).total_memory), 2),
        },
        "steps": steps_log,
        "summary": {
            "optimizer_steps": len(steps_log),
            "first_loss": first_loss,
            "last_loss": last_loss,
            "nan_micro_batches": nan_micro,
            "tokens_seen": total_tokens_seen,
            "elapsed_s": round(elapsed, 2),
            "peak_vram_gb": round(peak_vram, 3),
            "tokens_per_s": round(total_tokens_seen / elapsed, 1) if elapsed > 0 else None,
        },
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print(
        f"[f1b] pronto: {out_dir} | loss {first_loss} -> {last_loss} | {len(steps_log)} passos | "
        f"pico {peak_vram:.1f} GB | {elapsed:.1f}s | {metrics['summary']['tokens_per_s']} tok/s"
    )
    print(f"[f1b] carregar: PeftModel.from_pretrained(base_dory, '{out_dir}')")


if __name__ == "__main__":
    main()


