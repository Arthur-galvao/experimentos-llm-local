"""Floodgates-style parallel mask-token self-speculative decoding for Dory 1.0 4B.

Idea (vs sequential L1 drafting in megazord_loop_infer_bench.py):
  sequential: K L1 forwards (36 layers each) draft K tokens -> caps ~1.04x because
              L1 is 36/56 = 64% of an L2 forward *per token*.
  floodgates: append K learnable mask embeddings after the committed prefix and draft
              all K tokens in ONE L1 forward (batched, memory-bound ~= 1 token),
              then verify in ONE L2 forward. Per cycle ~= 1xL1 + 1xL2 (+1 batched
              L1 cache-sync) for up to K+1 tokens.

Mask-token design:
  `mask_embeds[K, H]` is a learnable parameter (init: pad-token embedding + small
  noise), one vector per future offset o=0..K-1. At draft time positions
  commit..commit+K-1 get RoPE positions commit.. and mask_embeds[o]; the LM-head
  logits at mask position o predict token commit+o. Masks are fed via
  `inputs_embeds` to a *cloned* L1 cache, so draft KV never pollutes the real
  cache. Causal attention lets mask o attend to masks <o (positions only, no
  token identity leak; per-offset embeddings carry the offset).

LoRA design:
  Rank-16 manual LoRA (no peft dependency) on q/k/v/g/o/gate/up/down of all
  backbone layers, base frozen. Adapters have an `enabled` flag toggled per
  phase: ON only for L1 draft/train forwards, OFF for every L2 verify/baseline
  forward. L2 is therefore bit-identical to the base model and greedy
  verification stays lossless; if adapters were left on in verify, "baseline"
  would silently become a different model.

Modes:
  --mode train-drafter   train mask_embeds + LoRA on n_loops=1 forwards only,
                         CE of last-K logits vs next-K ground-truth tokens.
  --mode bench           greedy L2 baseline vs parallel-mask-draft -> L2-verify.
  --tiny-cpu-test        fp32 CPU: 2 train steps + bench parity on a tiny random
                         DoryConfig (no GPU, no download). Exit 0 == lossless.

Usage:
  python scripts/floodgates_dory_drafter.py --tiny-cpu-test
  python scripts/floodgates_dory_drafter.py --mode train-drafter \
      --dataset data/f1a/short_cot_sft_339.jsonl --steps 200 --draft-k 8 \
      --output-dir checkpoints/floodgates_dory
  python scripts/floodgates_dory_drafter.py --mode bench --n-problems 10 \
      --max-new-tokens 512 --draft-k 8 \
      --drafter-path checkpoints/floodgates_dory/drafter.pt \
      --output-json results/floodgates_bench.json

Theory (K=8, per-marker accept prob a, batched fwd ~= 1-token fwd time):
  E[tokens/cycle] = 1 + a + ... + a^K (bonus carried as p_next, megazord-style)
  cost/cycle ~= T_L1 + T_L2 + T_L1(sync) ~= 0.64 + 1 + 0.64 = 2.28 T_L2-units
  speedup ~= E[tokens] / 2.28 vs baseline T_L2/token. At a=0.5: E~=2.0 -> ~0.9x
  (no win); at a=0.8: E~=4.2 -> ~1.8x; at a=0.9 (~90.5% seq agreement claimed):
  E~=5.7 -> ~2.5x. The 3-5x headline additionally assumes sync overlap /
  larger K and ignores prefill; report `bench` numbers, not the headline.
  Without --drafter-path masks are untrained: acceptance ~= random, bench is a
  plumbing demo only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
for _root in (_HERE.parent.parent, Path.cwd(), Path("/content/coder-comprimido")):
    if (_root / "lib" / "dory.py").is_file():
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        break

from lib.dory import DORY_HF_REPO, DoryLoopCache, load_dory  # noqa: E402

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_DATASET = "data/f1a/short_cot_sft_339.jsonl"


# --------------------------------------------------------------------------- LoRA + masks
def _make_lora_linear():
    import torch
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
            super().__init__()
            self.base = base
            self.rank = int(rank)
            self.scaling = float(alpha if alpha is not None else 2 * rank) / max(1, rank)
            self.enabled = True
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
            nn.init.normal_(self.lora_A, std=0.02)

        def forward(self, x):  # [.., in]
            y = self.base(x)
            if self.enabled:
                y = y + self.scaling * (x.float() @ self.lora_A.float().T @ self.lora_B.float().T).to(y.dtype)
            return y

    return _LoRALinear


def apply_lora(model: Any, rank: int = 16) -> list[str]:
    """Wrap every targeted nn.Linear in-place; freeze base, unfreeze adapters."""
    import torch.nn as nn

    cls = _make_lora_linear()
    wrapped: list[str] = []

    def _rec(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and name in LORA_TARGETS:
                setattr(parent, name, cls(child, rank))
                wrapped.append(path)
            else:
                _rec(child, path)

    _rec(model, "")
    for p in model.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            p.requires_grad_(True)
    if not wrapped:
        raise RuntimeError(f"apply_lora: no {LORA_TARGETS} modules found")
    return wrapped


def set_lora_enabled(model: Any, enabled: bool) -> None:
    for m in model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "enabled"):
            m.enabled = bool(enabled)  # plain attr (not a param): ON=L1 draft/train, OFF=L2 verify


@dataclass
class MaskTokens:
    """K learnable embeddings, one per future offset (see module docstring)."""

    emb: Any  # torch.nn.Parameter [K, H]

    @classmethod
    def create(cls, model: Any, k: int, seed: int = 0):
        import torch

        emb_layer = model.get_input_embeddings()
        hidden = emb_layer.weight.shape[1]
        pad_id = int(getattr(model.config, "pad_token_id", 0) or 0)
        g = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            init = emb_layer.weight.detach()[pad_id].float().cpu().unsqueeze(0).repeat(k, 1)
            init = init + 0.02 * torch.randn(k, hidden, generator=g)
        import torch.nn as nn

        p = nn.Parameter(init.to(device=emb_layer.weight.device, dtype=emb_layer.weight.dtype))
        return cls(p)

    def tensor(self, k: int):
        return self.emb[:k]


def save_drafter(path: Path, model: Any, masks: MaskTokens, k: int, rank: int) -> None:
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}
    path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save({"mask_embeds": masks.emb.detach().cpu(), "lora": sd, "k": k, "rank": rank}, path)


def load_drafter(path: Path, model: Any, k: int) -> tuple[MaskTokens, int]:
    import torch
    import torch.nn as nn

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    rank = int(ckpt.get("rank", 16))
    # Wrap first (fresh zero-B adapters), then overwrite with trained weights.
    for p in model.parameters():
        p.requires_grad_(True)
    apply_lora(model, rank=rank)
    missing, _unexpected = model.load_state_dict(ckpt["lora"], strict=False)
    bad = [m for m in missing if "lora_" in m]
    if bad:
        raise RuntimeError(f"drafter checkpoint missing {len(bad)} LoRA tensors, e.g. {bad[:3]}")
    dev = model.get_input_embeddings().weight.device
    dtype = model.get_input_embeddings().weight.dtype
    masks = MaskTokens(nn.Parameter(ckpt["mask_embeds"].to(device=dev, dtype=dtype)))
    if masks.emb.shape[0] < k:
        raise RuntimeError(f"checkpoint has K={masks.emb.shape[0]} masks, bench needs K={k}")
    return masks, rank


# --------------------------------------------------------------------------- cache helpers
def _clone_cache(cache: DoryLoopCache) -> DoryLoopCache:
    """Shallow-copy a DoryLoopCache. Safe: update() cats into *new* tensors."""
    out = DoryLoopCache(mode=cache.mode)
    out._store = dict(cache._store)
    out.seen_tokens = cache.seen_tokens
    return out


def _truncate_cache(cache: DoryLoopCache, keep_len: int) -> None:
    if keep_len < 0:
        raise ValueError(f"keep_len must be >= 0, got {keep_len}")
    for key, (k, v) in list(cache._store.items()):
        if k.shape[2] > keep_len:
            cache._store[key] = (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
    cache.seen_tokens = keep_len


def _sync(device: Any) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _eos_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for src in (getattr(getattr(model, "generation_config", None), "eos_token_id", None),
                getattr(tokenizer, "eos_token_id", None)):
        if isinstance(src, int):
            ids.add(int(src))
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    return ids


# --------------------------------------------------------------------------- generation
def gen_baseline(model: Any, prompt_ids: Any, max_new_tokens: int, eos_ids: set[int], device: Any):
    """Greedy L2, LoRA OFF: the reference the floodgates path must match."""
    import torch

    set_lora_enabled(model, False)
    cache = DoryLoopCache(mode="per_loop")
    with torch.no_grad():
        _sync(device); t0 = time.perf_counter()
        out = model(input_ids=prompt_ids.unsqueeze(0), past_key_values=cache, use_cache=True, n_loops=2)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        _sync(device); t_prefill = time.perf_counter()
        generated: list[int] = []
        for _ in range(int(max_new_tokens)):
            nxt = int(torch.argmax(logits).item())
            if nxt in eos_ids:
                break
            generated.append(nxt)
            if len(generated) >= int(max_new_tokens):
                break
            out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=cache,
                        use_cache=True, n_loops=2)
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
        _sync(device); t_end = time.perf_counter()
    return generated, t_end - t0, t_end - t_prefill


def gen_floodgates(model: Any, masks: MaskTokens, prompt_ids: Any, max_new_tokens: int,
                   draft_k: int, eos_ids: set[int], device: Any, draft_fn: Any = None):
    """Parallel mask draft (1x L1) -> L2 verify (1x). Lossless greedy, EOS never appended.

    Invariant: cache_l1/cache_l2 hold exactly the committed prefix; `p_next` is
    the L2 distribution for the next position (carried bonus, no extra fwd).
    """
    import torch

    K = max(1, int(draft_k))
    prompt_len = int(prompt_ids.shape[0])
    cache_l1, cache_l2 = DoryLoopCache(mode="per_loop"), DoryLoopCache(mode="per_loop")
    stats = {"n_drafts": 0, "n_accepted": 0, "n_verify_steps": 0, "n_rejects": 0, "n_l1_fwd": 0, "n_l2_fwd": 0}
    mask_all = masks.tensor(K).to(device=device)

    with torch.no_grad():
        _sync(device); t0 = time.perf_counter()
        ids0 = prompt_ids.unsqueeze(0)
        set_lora_enabled(model, True)
        cache_l1 = model(input_ids=ids0, past_key_values=cache_l1, use_cache=True, n_loops=1).past_key_values
        stats["n_l1_fwd"] += 1
        set_lora_enabled(model, False)
        o2 = model(input_ids=ids0, past_key_values=cache_l2, use_cache=True, n_loops=2)
        cache_l2, p_next = o2.past_key_values, o2.logits[:, -1, :].float()
        stats["n_l2_fwd"] += 1
        _sync(device); t_prefill = time.perf_counter()

        generated: list[int] = []
        while len(generated) < int(max_new_tokens):
            k = min(K, int(max_new_tokens) - len(generated))
            start_len, start_commit = len(generated), prompt_len + len(generated)

            # --- draft: ONE L1 forward over K masks on a cloned cache ---
            if draft_fn is not None:  # test-only oracle: known-correct drafts (all-accept path)
                drafts = [int(x) for x in draft_fn(len(generated), k)]
            else:
                set_lora_enabled(model, True)
                draft_cache = _clone_cache(cache_l1)
                o = model(inputs_embeds=mask_all[:k].unsqueeze(0), past_key_values=draft_cache,
                          use_cache=True, n_loops=1)
                stats["n_l1_fwd"] += 1
                drafts = [int(x) for x in torch.argmax(o.logits[0].float(), dim=-1).tolist()]
            stats["n_drafts"] += k

            # --- verify: ONE L2 forward over the drafts (LoRA OFF) ---
            set_lora_enabled(model, False)
            o = model(input_ids=torch.tensor([drafts], dtype=torch.long, device=device),
                      past_key_values=cache_l2, use_cache=True, n_loops=2)
            cache_l2, vlogits = o.past_key_values, o.logits.float()
            stats["n_l2_fwd"] += 1
            stats["n_verify_steps"] += 1

            # --- greedy accept prefix / first-reject replacement ---
            p, accepted, replacement, rejected, stop = p_next, 0, -1, False, False
            for j, d in enumerate(drafts):
                tgt = int(torch.argmax(p).item())
                if tgt == d:
                    if d in eos_ids:
                        stop = True; break
                    generated.append(d); stats["n_accepted"] += 1; accepted += 1
                    p = vlogits[:, j, :]
                    if len(generated) >= int(max_new_tokens):
                        stop = True; break
                else:
                    replacement = tgt
                    if tgt in eos_ids:
                        stop = True; break
                    stats["n_rejects"] += 1
                    generated.append(tgt); rejected = True; break
            else:
                p_next = p  # all accepted: last vlogits row is next-cycle p_next

            if stop:
                break

            if rejected:
                _truncate_cache(cache_l2, start_commit + accepted)
                r = torch.tensor([[replacement]], dtype=torch.long, device=device)
                o2 = model(input_ids=r, past_key_values=cache_l2, use_cache=True, n_loops=2)
                cache_l2, p_next = o2.past_key_values, o2.logits[:, -1, :].float()
                stats["n_l2_fwd"] += 1
                sync_toks = drafts[:accepted] + [replacement]
            else:
                _truncate_cache(cache_l2, start_commit + accepted)
                sync_toks = drafts[:accepted]

            # --- sync real L1 cache with committed tokens: ONE batched L1 fwd ---
            if sync_toks:
                set_lora_enabled(model, True)
                cache_l1 = model(input_ids=torch.tensor([sync_toks], dtype=torch.long, device=device),
                                 past_key_values=cache_l1, use_cache=True, n_loops=1).past_key_values
                stats["n_l1_fwd"] += 1
                set_lora_enabled(model, False)

            if len(generated) == start_len:  # defensive no-progress guard
                break
        _sync(device); t_end = time.perf_counter()
    set_lora_enabled(model, False)
    return generated, t_end - t0, t_end - t_prefill, stats


# --------------------------------------------------------------------------- training
def _row_text(row: dict[str, Any]) -> str:
    if isinstance(row.get("text"), str):
        return row["text"]
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
    if isinstance(row.get("prompt"), str):
        return row["prompt"] + str(row.get("completion", row.get("answer", "")))
    for key in ("user", "problem", "question"):
        if isinstance(row.get(key), str):
            return row[key] + str(row.get("cot", "")) + str(row.get("answer", ""))
    return ""


def _load_sequences(path: Path, tokenizer: Any, max_seq_len: int) -> list[list[int]]:
    seqs: list[list[int]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            text = _row_text(json.loads(line))
            if not text.strip():
                continue
            ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
            if len(ids) >= 16:
                seqs.append(ids[:max_seq_len])
    return seqs


def _enable_gradient_checkpointing(model: Any) -> None:
    """Enable checkpointing on `model.backbone` when supported (no-op otherwise)."""
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return
    if hasattr(backbone, "gradient_checkpointing"):
        try:
            backbone.gradient_checkpointing = True
            return
        except Exception:  # noqa: BLE001, S110 - fall through to the HF API below
            pass
    enable = getattr(backbone, "gradient_checkpointing_enable", None)
    if callable(enable):
        try:
            enable()
        except Exception:  # noqa: BLE001, S110 - tiny CPU mocks need not support it
            pass


def _last_k_logits(model: Any, inp: Any, k: int) -> Any:
    """Logits for only the last `k` positions (never materialize `[seq, vocab]`)."""
    backbone = getattr(model, "backbone", None)
    lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None or not callable(backbone) or not callable(lm_head):
        return model(inputs_embeds=inp, use_cache=False, n_loops=1).logits[:, -k:, :]
    try:
        out = backbone(inputs_embeds=inp, use_cache=False, n_loops=1)
    except TypeError:
        out = backbone(inputs_embeds=inp, use_cache=False)
    hidden = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)
    return lm_head(hidden[:, -k:, :])


def train_one_cut(model: Any, masks: MaskTokens, ids: list[int], cut: int, k: int, device: Any) -> Any:
    """One L1 forward: prefix embeds + K masks; CE(last-K logits, next-K tokens)."""
    import torch
    import torch.nn.functional as F

    k = min(k, len(ids) - (cut + 1))
    if k < 1:
        raise ValueError("cut leaves no future tokens")
    set_lora_enabled(model, True)
    prefix = torch.tensor([ids[: cut + 1]], dtype=torch.long, device=device)
    with torch.no_grad():
        ctx = model.get_input_embeddings()(prefix)  # frozen embeddings
    inp = torch.cat([ctx, masks.tensor(k).unsqueeze(0).to(device=device)], dim=1)
    logits = _last_k_logits(model, inp, k)  # draft path: L1 only, last-K head only
    targets = torch.tensor([ids[cut + 1: cut + 1 + k]], dtype=torch.long, device=device)
    return F.cross_entropy(logits[0].float(), targets[0])


def train_drafter(args: argparse.Namespace) -> int:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model, tokenizer = load_dory(args.model, n_loops=1, kv_cache_mode="per_loop",
                                 torch_dtype=dtype, device_map="auto" if device.type == "cuda" else None)
    if device.type == "cpu":
        model.to(device)
    _enable_gradient_checkpointing(model)
    masks = MaskTokens.create(model, args.draft_k, seed=args.seed)
    wrapped = apply_lora(model, rank=args.lora_r)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[floodgates] LoRA r={args.lora_r} on {len(wrapped)} linears; trainable={sum(p.numel() for p in trainable)+masks.emb.numel():,} "
          f"(+masks {tuple(masks.emb.shape)}); device={device}")

    seqs = _load_sequences(Path(args.dataset), tokenizer, args.max_seq_len)
    if not seqs:
        raise SystemExit(f"no usable sequences in {args.dataset} (need >=16 tokens/row)")
    if args.self_gen_steps > 0:  # optional: replace targets with L2(greedy) trajectories
        prompts = seqs[: args.self_gen_steps]
        gen_seqs = []
        for s in prompts:
            ids, *_ = gen_baseline(model, torch.tensor(s[:128], dtype=torch.long, device=device),
                                   min(args.max_seq_len, 256), set(), device)
            if len(ids) >= 16:
                gen_seqs.append(s[:128] + ids)
        if gen_seqs:
            seqs = gen_seqs
            print(f"[floodgates] self-generated {len(seqs)} L2 trajectories")

    model.train()
    opt = torch.optim.AdamW(trainable + [masks.emb], lr=args.lr)
    rng = random.Random(args.seed)
    usable = [s for s in seqs if len(s) > args.draft_k + 2]
    for step in range(1, args.steps + 1):
        seq = rng.choice(usable)
        cut = rng.randrange(args.draft_k, len(seq) - args.draft_k)
        opt.zero_grad(set_to_none=True)
        loss = train_one_cut(model, masks, seq, cut, args.draft_k, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable + [masks.emb], 1.0)
        opt.step()
        if step == 1 or step % 25 == 0:
            print(f"[floodgates] step {step}/{args.steps} loss={float(loss.detach()):.4f} cut={cut} len={len(seq)}")
    model.eval(); set_lora_enabled(model, False)
    out = Path(args.output_dir) / "drafter.pt"
    save_drafter(out, model, masks, args.draft_k, args.lora_r)
    print(f"[floodgates] saved {out} (K={args.draft_k}, rank={args.lora_r})")
    return 0


# --------------------------------------------------------------------------- bench
def _match_stats(a: list[int], b: list[int]):
    n_match = sum(1 for x, y in zip(a, b) if x == y)
    denom = max(len(a), len(b))
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is None and len(a) != len(b):
        first = denom
    return n_match, (round(n_match / denom, 4) if denom else None), first


def run_bench(args: argparse.Namespace) -> int:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model, tokenizer = load_dory(args.model, n_loops=2, kv_cache_mode="per_loop", torch_dtype=dtype,
                                 device_map="auto" if device.type == "cuda" else None)
    if device.type == "cpu":
        model.to(device)
    model.eval()
    if args.drafter_path:
        masks, rank = load_drafter(Path(args.drafter_path), model, args.draft_k)
        print(f"[floodgates] loaded drafter {args.drafter_path} (rank={rank}, K={args.draft_k})")
    else:
        apply_lora(model, rank=args.lora_r)
        masks = MaskTokens.create(model, args.draft_k, seed=args.seed)
        print("[floodgates] WARNING: no --drafter-path; untrained masks (plumbing demo, low acceptance)")
    model.eval()
    eos = _eos_ids(model, tokenizer)

    prompts: list[Any] = []
    if args.prompt:
        prompts = [args.prompt]
    else:
        try:
            from lib.custom_bench import build_custom_suite

            prompts = [str(p["prompt"]) for p in build_custom_suite("quick")[: args.n_problems]]
        except Exception as exc:  # noqa: BLE001
            print(f"[floodgates] custom suite unavailable ({exc}); using literal prompts")
            prompts = ["Write a Python function fibonacci(n) returning the n-th Fibonacci number.",
                       "Write a Python function two_sum(nums, target) returning indices summing to target.",
                       "Implement a DisjointSet (union-find) class in Python."]
    results = []
    for i, prompt in enumerate(prompts[: max(1, args.n_problems)] if not args.prompt else prompts):
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)
        base, bw, bd = gen_baseline(model, enc, args.max_new_tokens, eos, device)
        fg, fw, fd, st = gen_floodgates(model, masks, enc, args.max_new_tokens, args.draft_k, eos, device)
        n_match, rate, first = _match_stats(fg, base)
        row = {"prompt_idx": i, "prompt_tokens": int(enc.shape[0]),
               "baseline_tokens": len(base), "baseline_wall_s": round(bw, 3),
               "baseline_decode_tok_s": round(len(base) / bd, 2) if bd > 0 else None,
               "floodgates_tokens": len(fg), "floodgates_wall_s": round(fw, 3),
               "floodgates_decode_tok_s": round(len(fg) / fd, 2) if fd > 0 else None,
               "acceptance_rate": round(st["n_accepted"] / st["n_drafts"], 4) if st["n_drafts"] else None,
               "accepted_per_verify": round(st["n_accepted"] / st["n_verify_steps"], 3) if st["n_verify_steps"] else None,
               "token_match_rate_vs_baseline": rate, "first_divergence": first, **st}
        row["speedup_decode_vs_baseline"] = (round((len(fg) / fd) / (len(base) / bd), 3)
                                            if fd > 0 and bd > 0 and len(base) else None)
        results.append(row)
        print(f"[bench {i}] base {row['baseline_decode_tok_s']} tok/s | floodgates "
              f"{row['floodgates_decode_tok_s']} tok/s speedup={row['speedup_decode_vs_baseline']}x "
              f"accept={row['acceptance_rate']} tok/verify={row['accepted_per_verify']} match={rate}")
    agg = {k: round(sum(r[k] for r in results if isinstance(r.get(k), (int, float))) / max(1, len(results)), 4)
           for k in ("acceptance_rate", "accepted_per_verify", "speedup_decode_vs_baseline", "token_match_rate_vs_baseline")}
    agg["problems"] = len(results)
    print(f"[bench] aggregate {agg}")
    if args.output_json:
        p = Path(args.output_json); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"config": vars(args), "aggregate": agg, "rows": results}, indent=2), encoding="utf-8")
        print(f"[bench] wrote {p}")
    return 0


# --------------------------------------------------------------------------- tiny CPU test
def tiny_cpu_test(args: argparse.Namespace) -> int:
    import torch
    from lib.dory import DoryConfig, DoryForCausalLM

    torch.manual_seed(0)
    cfg = DoryConfig(vocab_size=256, hidden_size=64, num_hidden_layers=6, intermediate_size=128,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                     n_input_layers=2, n_recurrent_layers=2, n_output_layers=2,
                     n_recurrent_loops=2, tie_word_embeddings=False)
    model = DoryForCausalLM(cfg).to(dtype=torch.float32)
    device = torch.device("cpu")
    k = max(1, args.draft_k)
    wrapped = apply_lora(model, rank=4)
    masks = MaskTokens.create(model, k, seed=0)
    print(f"[tiny] wrapped {len(wrapped)} linears; 2 train steps (fp32 CPU, K={k})")
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [masks.emb], lr=1e-3)
    rng = random.Random(0)
    seq = [rng.randrange(256) for _ in range(64)]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        loss = train_one_cut(model, masks, seq, cut=10 + step * 7, k=k, device=device)
        loss.backward(); opt.step()
        print(f"[tiny] train step {step + 1}: loss={float(loss.detach()):.4f}")
    model.eval()

    prompt = torch.tensor([5, 17, 33, 64, 91], dtype=torch.long)
    max_tok = min(max(1, args.max_new_tokens), 32)
    failures = []
    for label, eos in (("eos=off", set()), ("eos=config", {int(getattr(cfg, "eos_token_id", 2))})):
        base, *_ = gen_baseline(model, prompt, max_tok, eos, device)
        fg, fw, fd, st = gen_floodgates(model, masks, prompt, max_tok, k, eos, device)
        n_match, rate, first = _match_stats(fg, base)
        exact = fg == base
        print(f"[tiny] {label}: baseline={len(base)} floodgates={len(fg)} match={n_match}/{max(len(fg), len(base))} "
              f"rate={rate} first_div={first} accept={st['n_accepted']}/{st['n_drafts']} -> {'OK' if exact else 'MISMATCH'}")
        if not exact:
            failures.append(f"{label}: floodgates != baseline (first divergence {first})")

    # Oracle-draft pass: random masks accept ~nothing, so force known-correct
    # drafts to exercise the all-accepted / carried-p_next / L1-sync path.
    oracle_base, *_ = gen_baseline(model, prompt, max_tok, set(), device)
    fg, fw, fd, st = gen_floodgates(model, masks, prompt, max_tok, k, set(), device,
                                     draft_fn=lambda start, kk: oracle_base[start:start + kk])
    n_match, rate, first = _match_stats(fg, oracle_base)
    print(f"[tiny] oracle-draft: baseline={len(oracle_base)} floodgates={len(fg)} match={n_match}/{max(len(fg), len(oracle_base))} "
          f"rate={rate} first_div={first} accept={st['n_accepted']}/{st['n_drafts']} "
          f"l1_fwd={st['n_l1_fwd']} l2_fwd={st['n_l2_fwd']} -> {'OK' if fg == oracle_base else 'MISMATCH'}")
    if fg != oracle_base or st["n_accepted"] == 0:
        failures.append(f"oracle-draft: mismatch or all-accept path never taken (first divergence {first})")
    if failures:
        for f in failures:
            print(f"[tiny] FAIL: {f}")
        return 1
    print("[tiny] PASS: 2 train steps ran; floodgates == baseline token-for-token (lossless verify, no cache bugs)")
    return 0


# --------------------------------------------------------------------------- CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("train-drafter", "bench"), default="bench")
    p.add_argument("--tiny-cpu-test", action="store_true", help="fp32 CPU train+parity test (ignores --mode/--model)")
    p.add_argument("--model", default=DORY_HF_REPO)
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="train-drafter jsonl (messages/prompt-completion/text)")
    p.add_argument("--self-gen-steps", type=int, default=0, help="train-drafter: N L2 greedy trajectories as targets")
    p.add_argument("--drafter-path", default=None, help="bench: drafter.pt from train-drafter")
    p.add_argument("--output-dir", default="checkpoints/floodgates_dory")
    p.add_argument("--output-json", default=None)
    p.add_argument("--draft-k", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--n-problems", type=int, default=10)
    p.add_argument("--prompt", default=None, help="bench: single literal prompt instead of the suite")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tiny_cpu_test:
        return tiny_cpu_test(args)
    return train_drafter(args) if args.mode == "train-drafter" else run_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
