#!/usr/bin/env python3
"""F1c — Dr. GRPO (Length-RL) com LoRA do NVIDIA Dory 1.0 4B (BF16) em L2, pronto para Colab.

Continua o adapter F1b (`--init-lora`) ou começa um LoRA novo. Sem TRL/Trainer: rollout via
`lib.gen.generate`, reward via `lib.rewards.compute_reward` (sandbox), advantage Dr. GRPO
(`r_i - mean(r)`, SEM divisão pelo std — a normalização pelo std é a fonte clássica de length bias),
grupos de variância zero descartados (dynamic sampling) e logprobs por token do completion.

Recompensa (accuracy nunca colapsa): `r = passed * exp(-lam * max(0, n_total - free) / l_ref)`
de `lib.rewards`, mais um bônus de brevidade LASER/DLER `len_alpha * (1 - n_total/max_new)`
SOMENTE em rollouts que passam nos testes. Rollout errado vale sempre 0, por mais curto que seja.

Uso:
    python scripts/f1c_grpo_length_colab.py --init-lora /content/.../f1b/lora_r16 \
        --output-dir /content/drive/MyDrive/coder-comprimido/f1c/lora_r16

    # valida rollout/reward/loss/save com 2 passos em 2 problemas antes de gastar CU:
    python scripts/f1c_grpo_length_colab.py --init-lora /content/.../f1b/lora_r16 --dry-run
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

try:  # lazy: `--help`/preflight de argumentos funciona sem torch; o treino exige CUDA de qualquer forma
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

DORY_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
# L2 = 2 passos no bloco recorrente (`n_recurrent_loops=2`, via `set_loops`/`load_dory`).
L2_LOOPS = 2
KV_CACHE_MODE = "per_loop"
THINK_OPEN = "<think>"
# Alvos do LoRA novo (mesmos do F1b; `g_proj` é o gate de atenção do Dory e precisa entrar).
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
MAX_GRAD_NORM = 1.0
LOGPROB_CHUNK = 256  # posições da completion por fatia de lm_head: logits [chunk, 131072] em fp32
MAX_SEQ_LEN = 8192  # prompt+completion acima disso: rollout fora do treino (contado nas métricas)
MAX_GROUP_ATTEMPTS = 3  # dynamic sampling: até 3 grupos por passo de otimizador
MAX_CONSECUTIVE_FAILED_STEPS = 5  # aborta o loop (salvando adapter/métricas) em vez de queimar CU para sempre
EPS_VAR = 1e-8
DRY_RUN_STEPS = 2
DRY_RUN_PROBLEMS = 2
LCB_SYSTEM_MESSAGE = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)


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
        raise SystemExit("[f1c] precisa de GPU CUDA (Colab) — treino GRPO bf16 em CPU não é suportado")
    return torch.device("cuda", torch.cuda.current_device())


def _ensure_repo_on_path() -> None:
    """Põe a raiz do repo no `sys.path` (inclusive `/content/coder-comprimido`, no Colab)."""
    for cand in (Path("/content/coder-comprimido"), _repo_root()):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _preflight_imports() -> dict[str, Any]:
    """Importa `peft`, `lib.dory`, `lib.rewards`, `lib.gen` ANTES de baixar/carregar os ~8 GB do Dory.

    Ambiente quebrado ou repo ausente falha aqui, com 0 CU gasta e 0 byte baixado — sem fallback:
    carregar via `AutoModelForCausalLM(trust_remote_code=True)` pulava o `_check_loading_info` do
    `lib.dory` e um checkpoint parcial passaria com pesos aleatórios calado.
    """
    _ensure_repo_on_path()
    try:
        from lib.dory import DORY_HF_REPO, load_dory  # type: ignore[import-not-found]
        from lib.gen import format_chat_prompt, generate  # type: ignore[import-not-found]
        from lib.rewards import compute_reward  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"[f1c] `lib.dory`/`lib.rewards`/`lib.gen` indisponíveis ({type(exc).__name__}: {exc}). "
            "Rode a partir da raiz do coder-comprimido (ou clone em /content/coder-comprimido)."
        ) from exc
    try:
        from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"[f1c] `peft` indisponível ({type(exc).__name__}: {exc}); instale com `pip install peft`"
        ) from exc
    # Prompt LCB oficial do repo (mesma construção do F1a); fallback local idêntico se o import falhar.
    try:
        from lib.evals import _build_lcb_prompt  # type: ignore[import-not-found]

        build_user_prompt = _build_lcb_prompt
    except Exception:  # noqa: BLE001

        def build_user_prompt(problem: str, _starter: str = "") -> str:  # type: ignore[misc]
            return (
                f"### Question:\n{problem}\n\n"
                "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
                "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
                "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
                "output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
                "### Answer: (use the provided format with backticks)\n\n"
            )

    return {
        "DORY_HF_REPO": DORY_HF_REPO,
        "load_dory": load_dory,
        "compute_reward": compute_reward,
        "generate": generate,
        "format_chat_prompt": format_chat_prompt,
        "build_user_prompt": build_user_prompt,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "get_peft_model": get_peft_model,
    }


def _resolve_problems_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.exists():
        return p
    cand = _repo_root() / p
    return cand if cand.exists() else p


def _normalize_problem(row: dict) -> dict[str, Any] | None:
    """Normaliza uma linha em {task_id, problem, io_examples, test_code, entry_point, fn_name}.

    Aceita o schema F1a (`problem` + `tests[{input, output}]`) e variantes comuns
    (`prompt`/`question`, `io_examples`, `test_code`+`entry_point`/`fn_name`). Sem enunciado
    ou sem nenhum teste verificável a linha é inútil para RL — devolve `None` (descartada).
    """
    problem = row.get("problem") or row.get("prompt") or row.get("question") or row.get("problem_statement")
    if not isinstance(problem, str) or not problem.strip():
        user = row.get("user")
        problem = user.get("content") if isinstance(user, dict) else user
    if not isinstance(problem, str) or not problem.strip():
        return None
    tests = row.get("tests") or row.get("io_examples") or row.get("test_cases") or []
    io_examples = [
        {"input": str(t.get("input", "")), "output": str(t.get("output", ""))}
        for t in tests
        if isinstance(t, dict)
    ]
    test_code = row.get("test_code") or row.get("test") or row.get("assertion")
    if not io_examples and not test_code:
        return None
    task_id = row.get("task_id") or row.get("id") or row.get("problem_id") or "?"
    return {
        "task_id": str(task_id),
        "problem": problem,
        "io_examples": io_examples or None,
        "test_code": str(test_code) if test_code else None,
        "entry_point": row.get("entry_point"),
        "fn_name": row.get("fn_name") or row.get("func_name"),
    }


def _preflight_problems(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Valida o JSONL ANTES do modelo: dataset errado não pode custar download nem CU."""
    if not path.exists() or not path.is_file():
        raise SystemExit(f"[f1c] problems-jsonl não encontrado: {path}")
    if path.stat().st_size == 0:
        raise SystemExit(f"[f1c] problems-jsonl vazio: {path}")
    rows: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SystemExit(f"[f1c] problems-jsonl sem leitura ({path}): {exc}") from exc
    for ln_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"[f1c] JSON inválido em {path}:{ln_no}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    problems = [p for p in (_normalize_problem(r) for r in rows) if p is not None]
    if not problems:
        raise SystemExit(f"[f1c] nenhuma linha utilizável em {path} ({len(rows)} linhas lidas)")
    stats = {"n_rows": len(rows), "n_usable": len(problems), "n_dropped": len(rows) - len(problems)}
    print(f"[f1c] preflight problems OK: {problems and len(problems)}/{len(rows)} utilizáveis em {path}")
    return problems, stats


def _find_dory_root(model: Any) -> Any:
    """Acha o `DoryForCausalLM` real atravessando `PeftModel`/wrappers (como no F1b)."""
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
    for cand in candidates:
        if hasattr(getattr(cand, "config", None), "n_recurrent_loops"):
            return cand
    return candidates[0] if candidates else None


def _set_l2(model: Any) -> Any:
    """Força L2 (`n_recurrent_loops=2`, `attention_mask` continua `None` nos forwards) no Dory."""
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
    print(f"[f1c] L2 ativo: n_recurrent_loops={got} | kv_cache_mode={getattr(root.config, 'kv_cache_mode', '?')}")
    return root


def _detect_lora_targets(model: Any) -> list[str]:
    """Folhas `nn.Linear` presentes no modelo, casadas com as projeções do Dory (como no F1b)."""
    leaf_names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf_names.add(name.rsplit(".", 1)[-1])
    matched = sorted(leaf_names & (set(ATTN_TARGETS) | set(MLP_TARGETS)))
    if not matched:
        print("[f1c] ERRO: nenhuma projeção conhecida do Dory. Lineares disponíveis:")
        for leaf in sorted(leaf_names):
            print(f"  - {leaf}")
        raise SystemExit("[f1c] ajuste ATTN_TARGETS/MLP_TARGETS para os nomes acima")
    return matched


def _enable_gradient_checkpointing(model: Any, root: Any) -> None:
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    except Exception as exc:  # noqa: BLE001 - cai no caminho direto abaixo
        print(f"[f1c] gradient_checkpointing_enable falhou ({exc}); ligando direto no backbone")
    backbone = getattr(root, "backbone", None)
    if backbone is not None:
        backbone.gradient_checkpointing = True  # `DoryModel.forward` lê exatamente este atributo
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:  # noqa: BLE001 - opcional
            pass
    print(f"[f1c] gradient checkpointing: backbone.gradient_checkpointing={getattr(backbone, 'gradient_checkpointing', False)}")


def _make_optimizer(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    except (TypeError, RuntimeError):  # sem fused (CPU/versão antiga do torch)
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def _make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup: int = 3):
    warmup = max(1, min(warmup, total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _completion_ids(tok: Any, prompt: str, completion_text: str, prompt_ids: list[int]) -> list[int]:
    """IDs da completion re-tokenizando prompt+texto (prefixo comum absorve a fusão BPE da fronteira).

    O `lib.gen.generate` só devolve texto; `[prompt_ids, completion_ids]` é o mesmo truque do F1b.
    O EOS do tokenizer é anexado para o treino ensinar a parar (a geração já o remove do texto).
    """
    full_ids = tok(prompt + completion_text, add_special_tokens=False)["input_ids"]
    prefix = _common_prefix_len(prompt_ids, full_ids)
    comp_ids = [int(x) for x in full_ids[prefix:]]
    eos_id = getattr(tok, "eos_token_id", None)
    if eos_id is not None and (not comp_ids or comp_ids[-1] != int(eos_id)):
        comp_ids.append(int(eos_id))
    return comp_ids


def _token_logprobs(
    root: Any, input_ids: torch.Tensor, comp_start: int, *, chunk: int = LOGPROB_CHUNK
) -> torch.Tensor:
    """Logprob por token da completion (gradiente flui), em BF16/L2 com `attention_mask=None`, batch=1.

    Passa pelo backbone e aplica o `lm_head` em fatias das posições da completion: materializar os
    logits `[seq, 131072]` em fp32 custaria ~2,6 GB por rollout de 4096 tokens — desnecessário aqui.
    """
    hidden = root.backbone(input_ids=input_ids, use_cache=False, n_loops=L2_LOOPS)[0]
    # hidden[:, pos] prevê o token pos+1; completion = posições [comp_start, T)
    h = hidden[0, comp_start - 1 : -1, :]
    targets = input_ids[0, comp_start:]
    parts: list[torch.Tensor] = []

    def _chunk_logp(h_chunk: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        logits = root.lm_head(h_chunk).float()
        logp = torch.log_softmax(logits, dim=-1)
        return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    use_ckpt = torch.is_grad_enabled() and (
        h.requires_grad or any(p.requires_grad for p in root.lm_head.parameters())
    )
    for s in range(0, h.shape[0], chunk):
        h_chunk, tgt_chunk = h[s : s + chunk], targets[s : s + chunk]
        if use_ckpt:
            # Recomputa [chunk, 131072] no backward em vez de reter todos os chunks até ele.
            parts.append(
                torch.utils.checkpoint.checkpoint(_chunk_logp, h_chunk, tgt_chunk, use_reentrant=False)
            )
        else:
            parts.append(_chunk_logp(h_chunk, tgt_chunk))
    return torch.cat(parts) if parts else h.new_empty(0)


def _snapshot_adapter(model: Any) -> dict[str, torch.Tensor]:
    """Cópia em CPU dos parâmetros treináveis (só o LoRA): referência KL congelada, ~dezenas de MB."""
    return {n: p.detach().clone().cpu() for n, p in model.named_parameters() if p.requires_grad}


def _load_snapshot(model: Any, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in snap:
                p.copy_(snap[name].to(device=p.device, dtype=p.dtype))


def _ref_token_logprobs(
    model: Any, root: Any, ref_snap: dict[str, torch.Tensor], input_ids: torch.Tensor, comp_start: int
) -> torch.Tensor:
    """Logprobs da política de referência (snapshot inicial do adapter) sem um segundo modelo de 8 GB."""
    current = _snapshot_adapter(model)
    try:
        _load_snapshot(model, ref_snap)
        with torch.no_grad():
            return _token_logprobs(root, input_ids, comp_start).detach()
    finally:
        _load_snapshot(model, current)


def _reward_for_rollout(
    deps: dict[str, Any], tok: Any, out_text: str, problem: dict[str, Any], args: argparse.Namespace, max_new: int
) -> tuple[float, bool, int]:
    """Reward `lib.rewards.compute_reward` + bônus de brevidade (LASER/DLER) só se passar. Devolve (r, passed, n_total)."""
    bd = deps["compute_reward"](
        out_text,
        l_ref=args.l_ref,
        free_tokens=args.free_tokens,
        lam=args.lam,
        tokenizer=tok,
        io_examples=problem["io_examples"],
        test_code=problem["test_code"],
        entry_point=problem["entry_point"],
        fn_name=problem["fn_name"],
        prompt_ended_with_think=True,  # prompt do chat template já termina em <think>
        length_mode="total",  # CoT+resposta: fechar </think> cedo não escapa da penalidade
    )
    if not bd.passed_tests:  # errado/truncado vale 0: sem bônus, sem gradiente para "curto e errado"
        return 0.0, False, int(bd.n_total_tokens)
    len_bonus = float(args.len_alpha) * max(0.0, 1.0 - float(bd.n_total_tokens) / float(max_new))
    return float(bd.total_reward) + len_bonus, True, int(bd.n_total_tokens)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F1c: Dr. GRPO (Length-RL) com LoRA do Dory 1.0 4B (BF16) em L2, pronto para Colab."
    )
    parser.add_argument("--model", default=DORY_REPO, help="repo/caminho HF do modelo base")
    parser.add_argument(
        "--init-lora", default=None,
        help="adapter LoRA F1b para continuar (PeftModel.from_pretrained); omitido = LoRA novo r16",
    )
    parser.add_argument("--problems-jsonl", default="data/f1a/problems_v2.jsonl", help="JSONL de problemas com testes")
    parser.add_argument("--output-dir", default=None, help="onde salvar o adapter + grpo_metrics.json")
    parser.add_argument("--steps", type=int, default=60, help="passos de otimizador (grupos informativos)")
    parser.add_argument("--group-size", type=int, default=4, help="rollouts por problema (4 = economia L4/A100)")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="tokens gerados por rollout")
    parser.add_argument("--lr", type=float, default=5e-6, help="learning rate do GRPO")
    parser.add_argument("--kl-beta", type=float, default=0.04, help="peso da KL para o adapter inicial (0 = desligado)")
    parser.add_argument(
        "--len-alpha", type=float, default=0.3,
        help="bônus de brevidade em rollouts que PASSAM (0..len_alpha); quem erra continua valendo 0",
    )
    parser.add_argument("--l-ref", type=float, default=1024.0, help="l_ref da penalidade de comprimento do lib.rewards")
    parser.add_argument("--free-tokens", type=int, default=512, help="tokens totais grátis antes da penalidade exp()")
    parser.add_argument("--lam", type=float, default=0.2, help="lam da penalidade exp() do lib.rewards")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run", action="store_true", help="2 passos de otimizador em 2 problemas para validar VRAM/loss/save"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch is None:
        raise SystemExit("[f1c] `torch` indisponível; rode no Colab (GPU) com torch+peft instalados")
    if args.steps < 1 or args.group_size < 2:
        raise SystemExit("[f1c] --steps >= 1 e --group-size >= 2 (grupo de 1 não tem baseline)")
    if args.max_new_tokens < 16 or args.lr <= 0 or args.kl_beta < 0 or args.len_alpha < 0 or args.l_ref <= 0:
        raise SystemExit("[f1c] --max-new-tokens >= 16, --lr/--l-ref > 0, --kl-beta/--len-alpha >= 0")

    target_steps = DRY_RUN_STEPS if args.dry_run else args.steps
    _seed_everything(args.seed)
    device = _resolve_device()
    torch.cuda.reset_peak_memory_stats()

    # 0. Preflight completo ANTES do modelo: imports, dataset, adapter inicial e diretório de saída.
    deps = _preflight_imports()
    problems_path = _resolve_problems_path(args.problems_jsonl)
    problems, pstats = _preflight_problems(problems_path)
    init_lora = Path(args.init_lora).expanduser() if args.init_lora else None
    if init_lora is not None and not (init_lora / "adapter_config.json").is_file():
        raise SystemExit(f"[f1c] --init-lora sem adapter_config.json: {init_lora}")
    if args.dry_run and len(problems) < DRY_RUN_PROBLEMS:
        raise SystemExit("[f1c] --dry-run precisa de >= 2 problemas utilizáveis")

    if args.output_dir:
        out_dir = Path(args.output_dir).expanduser()
    elif args.dry_run:
        out_dir = _repo_root() / "checkpoints" / "f1c_grpo_dry_run"
    else:
        out_dir = _repo_root() / "checkpoints" / "f1c_grpo_lora_r16"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "grpo_metrics.json"
    if args.dry_run:
        print(f"[f1c] DRY-RUN: {DRY_RUN_STEPS} passos em {DRY_RUN_PROBLEMS} problemas, grupo={args.group_size}")

    # 1. Modelo base (bf16, L2) só pelo lib.dory — sem fallback trust_remote_code.
    device_map = {"": 0} if device.type == "cuda" else None
    model, tok = deps["load_dory"](
        args.model, n_loops=L2_LOOPS, kv_cache_mode=KV_CACHE_MODE, torch_dtype=torch.bfloat16, device_map=device_map
    )
    root = _set_l2(model)

    # 2. Adapter: continua o F1b (`is_trainable=True`) ou cria um LoRA novo com os alvos do F1b.
    lora_info: dict[str, Any] = {"init_lora": str(init_lora) if init_lora else None}
    if init_lora is not None:
        model = deps["PeftModel"].from_pretrained(model, str(init_lora), is_trainable=True)
        lora_info["source"] = "f1b-adapter"
    else:
        targets = _detect_lora_targets(root)
        model = deps["get_peft_model"](
            model,
            deps["LoraConfig"](r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                               task_type="CAUSAL_LM", target_modules=targets),
        )
        lora_info.update(source="fresh", r=16, alpha=32, target_modules=targets)
    root = _set_l2(model)  # reafirma L2 no modelo já envelopado
    _enable_gradient_checkpointing(model, root)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[f1c] LoRA treinável: {n_trainable:,} / {n_total:,} ({100.0 * n_trainable / max(1, n_total):.2f}%) | {lora_info}")
    ref_snap = _snapshot_adapter(model)  # referência KL = política inicial (F1b ou LoRA novo), congelada

    optimizer = _make_optimizer(trainable, args.lr)
    scheduler = _make_scheduler(optimizer, target_steps)
    try:
        if "n_loops" not in inspect.signature(root.forward).parameters:
            print("[f1c] AVISO: forward do Dory sem `n_loops`; L2 fica só via config.n_recurrent_loops")
    except (TypeError, ValueError):
        pass

    # 3. Ordem dos problemas: embaralha com a seed; dry-run usa os 2 primeiros, ciclados.
    rng = random.Random(args.seed)
    pool = problems[:DRY_RUN_PROBLEMS] if args.dry_run else list(problems)
    order = list(range(len(pool)))
    rng.shuffle(order)
    pointer = 0

    def next_problem() -> dict[str, Any]:
        nonlocal pointer
        problem = pool[order[pointer % len(order)]]
        pointer += 1
        return problem

    steps_log: list[dict[str, Any]] = []
    skipped_groups = 0
    skipped_rollouts_long = 0
    n_rollouts = 0
    consecutive_failed_steps = 0
    t_start = time.time()
    step = 0
    while step < target_steps:
        # Dynamic sampling: tenta grupos até achar um com variância de reward > 0; o resto é desperdício de CU.
        group: dict[str, Any] | None = None
        for _attempt in range(MAX_GROUP_ATTEMPTS):
            problem = next_problem()
            user_prompt = deps["build_user_prompt"](problem["problem"], "")
            prompt = deps["format_chat_prompt"](tok, user_prompt, system_prompt=LCB_SYSTEM_MESSAGE, enable_thinking=True)
            ended_think = prompt.rstrip().endswith(THINK_OPEN)
            if not ended_think:
                print(f"[f1c] AVISO: prompt sem <think> final p/ {problem['task_id']} (reward assume prompt_ended_with_think=True)")
            model.eval()  # rollout determinístico: desliga dropout do LoRA (0.05) na amostragem
            outputs = deps["generate"](
                model, [prompt], max_new_tokens=args.max_new_tokens, temperature=1.0, n_loops=L2_LOOPS,
                n_samples=args.group_size, tokenizer=tok, backend="hf", batch_size=args.group_size,
                top_p=0.95, seed=args.seed + step * 100 + _attempt,
            )
            model.train()
            rewards: list[float] = []
            passed_flags: list[bool] = []
            token_counts: list[int] = []
            for out in outputs:
                r_i, passed_i, n_tot_i = _reward_for_rollout(deps, tok, out.text, problem, args, args.max_new_tokens)
                rewards.append(r_i)
                passed_flags.append(passed_i)
                token_counts.append(n_tot_i)
            n_rollouts += len(outputs)
            # All-fail tem reward 0 uniforme. Grupo all-pass NÃO é pulado se os comprimentos diferem:
            # é exatamente aí que o sinal de brevidade mora. Variância zero (max-min) é o critério.
            if max(rewards) - min(rewards) < EPS_VAR:
                skipped_groups += 1
                print(
                    f"[f1c] grupo pulado (variância zero, pass={sum(passed_flags)}/{len(outputs)}): {problem['task_id']}"
                )
                continue
            group = {
                "problem": problem, "prompt": prompt, "outputs": outputs,
                "rewards": rewards, "passed": passed_flags, "token_counts": token_counts,
            }
            break
        if group is None:
            consecutive_failed_steps += 1
            print(f"[f1c] passo {step + 1}: nenhum grupo informativo em {MAX_GROUP_ATTEMPTS} tentativas; "
                  f"falhas consecutivas={consecutive_failed_steps}/{MAX_CONSECUTIVE_FAILED_STEPS}")
            if consecutive_failed_steps >= MAX_CONSECUTIVE_FAILED_STEPS:
                print(f"[f1c] ABORTANDO: {consecutive_failed_steps} passos consecutivos sem grupo treinável; "
                      "salvando adapter/métricas e encerrando (sem queimar CU em loop infinito)")
                break
            continue

        problem, prompt = group["problem"], group["prompt"]
        rewards = group["rewards"]
        mean_r = sum(rewards) / len(rewards)
        advantages = [r_i - mean_r for r_i in rewards]  # Dr. GRPO: baseline do grupo, SEM dividir pelo std
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]

        step_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        kls: list[float] = []
        for idx, out in enumerate(group["outputs"]):
            comp_ids = _completion_ids(tok, prompt, out.text, prompt_ids)
            if not comp_ids or len(prompt_ids) + len(comp_ids) > MAX_SEQ_LEN:
                skipped_rollouts_long += 1
                continue
            ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
            logp_new = _token_logprobs(root, ids, len(prompt_ids))  # completion only, attention_mask=None
            if logp_new.numel() == 0 or not torch.isfinite(logp_new).all():
                continue
            loss_i = -(advantages[idx] * logp_new.mean())
            if args.kl_beta > 0:
                logp_ref = _ref_token_logprobs(model, root, ref_snap, ids, len(prompt_ids)).detach()
                # Schulman k3 (diferenciável): logp_new NÃO detach — detach zerava o gradiente da KL.
                ratio = (logp_ref - logp_new).clamp(-20, 20)
                kl_i = (torch.exp(ratio) - ratio - 1.0).mean()
                kls.append(float(kl_i.detach().item()))
                loss_i = loss_i + float(args.kl_beta) * kl_i
            if not torch.isfinite(loss_i):
                continue
            (loss_i / len(rewards)).backward()  # batch=1 por rollout: pico de VRAM baixo, gradiente acumula
            losses.append(float(loss_i.detach()))
            del logp_new, ids

        if not losses:
            consecutive_failed_steps += 1
            print(f"[f1c] passo {step + 1} ({problem['task_id']}): nenhum rollout treinável; "
                  f"falhas consecutivas={consecutive_failed_steps}/{MAX_CONSECUTIVE_FAILED_STEPS}")
            if consecutive_failed_steps >= MAX_CONSECUTIVE_FAILED_STEPS:
                print(f"[f1c] ABORTANDO: {consecutive_failed_steps} passos consecutivos sem rollout treinável; "
                      "salvando adapter/métricas e encerrando (sem queimar CU em loop infinito)")
                break
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
        lr_now = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        step += 1
        consecutive_failed_steps = 0
        torch.cuda.synchronize()
        step_s = time.time() - step_t0
        passing_lens = [n for n, p_i in zip(group["token_counts"], group["passed"]) if p_i]
        entry = {
            "step": step, "task_id": problem["task_id"], "skipped": False,
            "pass_rate": round(sum(group["passed"]) / len(group["passed"]), 4),
            "mean_reward": round(mean_r, 6), "rewards": [round(r_i, 6) for r_i in rewards],
            "advantages": [round(a_i, 6) for a_i in advantages],
            "mean_total_tokens": round(sum(group["token_counts"]) / len(group["token_counts"]), 1),
            "mean_passing_tokens": round(sum(passing_lens) / len(passing_lens), 1) if passing_lens else None,
            "loss": round(sum(losses) / len(losses), 6), "kl_mean": round(sum(kls) / len(kls), 6) if kls else None,
            "lr": lr_now, "grad_norm": round(float(grad_norm), 6),
            "peak_vram_gb": round(_peak_vram_gb(), 3), "elapsed_s": round(step_s, 3),
            "n_rollouts_trained": len(losses),
        }
        steps_log.append(entry)
        print(
            f"[f1c] step {step:>3d}/{target_steps} | {problem['task_id']} | pass {entry['pass_rate']:.2f} | "
            f"r̄ {mean_r:.3f} | loss {entry['loss']:.4f} | KL {entry['kl_mean']} | "
            f"tok {entry['mean_total_tokens']:.0f} | pico {_peak_vram_gb():.1f} GB | {step_s:.1f}s"
        )
        # Métricas incrementais: sessão Colab que cai não perde o histórico do run.
        metrics_path.write_text(
            json.dumps(_metrics_payload(args, deps, lora_info, pstats, steps_log, skipped_groups,
                                        skipped_rollouts_long, n_rollouts, n_trainable, n_total, t_start),
                       indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    torch.cuda.synchronize()
    elapsed = time.time() - t_start
    model.save_pretrained(str(out_dir))
    try:
        tok.save_pretrained(str(out_dir))
    except Exception as exc:  # noqa: BLE001 - tokenizer já está no Hub; não é bloqueante
        print(f"[f1c] AVISO: tokenizer não salvo ({exc})")
    metrics = _metrics_payload(args, deps, lora_info, pstats, steps_log, skipped_groups,
                               skipped_rollouts_long, n_rollouts, n_trainable, n_total, t_start)
    metrics["summary"]["elapsed_s"] = round(elapsed, 2)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(
        f"[f1c] pronto: {out_dir} | {len(steps_log)} passos | {skipped_groups} grupos pulados | "
        f"pico {_peak_vram_gb():.1f} GB | {elapsed:.1f}s"
    )
    print(f"[f1c] carregar: PeftModel.from_pretrained(base_dory, '{out_dir}')")


def _metrics_payload(args, deps, lora_info, pstats, steps_log, skipped_groups,
                     skipped_rollouts_long, n_rollouts, n_trainable, n_total, t_start) -> dict[str, Any]:
    first = steps_log[0] if steps_log else {}
    last = steps_log[-1] if steps_log else {}
    return {
        "script": "f1c_grpo_length_colab",
        "dry_run": bool(args.dry_run),
        "model": args.model,
        "l2": {"n_recurrent_loops": L2_LOOPS, "kv_cache_mode": KV_CACHE_MODE, "attention_mask": None},
        "lora": {**lora_info, "trainable_params": n_trainable, "total_params": n_total},
        "grpo": {
            "steps_target": DRY_RUN_STEPS if args.dry_run else args.steps,
            "group_size": args.group_size, "max_new_tokens": args.max_new_tokens,
            "lr": args.lr, "kl_beta": args.kl_beta, "len_alpha": args.len_alpha,
            "l_ref": args.l_ref, "free_tokens": args.free_tokens, "lam": args.lam,
            "advantage": "r_i - mean(r) (Dr. GRPO, sem std)",
            "reward": "lib.rewards.compute_reward(total) + len_alpha*(1-n/max_new) somente se passar",
            "dynamic_sampling_max_attempts": MAX_GROUP_ATTEMPTS, "seed": args.seed,
        },
        "dataset": {"path": str(args.problems_jsonl), **pstats},
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_total_gb": round(_gb(torch.cuda.get_device_properties(0).total_memory), 2) if torch.cuda.is_available() else None,
        },
        "steps": steps_log,
        "summary": {
            "optimizer_steps": len(steps_log),
            "first_pass_rate": first.get("pass_rate"), "last_pass_rate": last.get("pass_rate"),
            "first_mean_passing_tokens": first.get("mean_passing_tokens"),
            "last_mean_passing_tokens": last.get("mean_passing_tokens"),
            "skipped_groups_zero_variance": skipped_groups,
            "skipped_rollouts_too_long": skipped_rollouts_long,
            "rollouts_generated": n_rollouts,
            "elapsed_s": round(time.time() - t_start, 2),
            "peak_vram_gb": round(_peak_vram_gb(), 3),
        },
    }


if __name__ == "__main__":
    main()
