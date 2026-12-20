"""F4 Spherical Coconut prototype for Dory 1.0 4B nGPT (0-CU design, lazy torch).

Pure-Python cost calculator (no torch needed):

    python scripts/f4_spherical_coconut_proto.py --analyze-compute
    python scripts/f4_spherical_coconut_proto.py --analyze-compute --k-latent 8 \
        --think-f1c 1200 --think-f3 600 --code-tokens 350 --prompt-tokens 512

GPU smoke (later, needs torch + weights; not run by --analyze-compute):

    python scripts/f4_spherical_coconut_proto.py --smoke-model <path> \
        --prompt "def two_sum(nums, target):" --k-latent 4 --n-loops 1 \
        --feedback output

Spec: docs/f4/F4_SPHERICAL_COCONUT_SPEC.md. Architecture facts are read from
lib/dory.py (DoryConfig defaults, justnorm, DoryModel.forward, DoryLoopCache).
Nothing in this file trains, downloads, or spends compute by itself.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Dory 1.0 4B constants (lib/dory.py DoryConfig defaults, lines 160-179)
# --------------------------------------------------------------------------
HIDDEN = 2560
INTERMEDIATE = 7168
N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 256
VOCAB = 131_072
N_INPUT = 16
N_RECURRENT = 40
N_OUTPUT = 16
SLIDING_WINDOW = 1024

Q_SIZE = N_HEADS * HEAD_DIM            # 4096
KV_SIZE = N_KV_HEADS * HEAD_DIM        # 1024

# Sublayer shapes (lib/dory.py DoryAttention / DoryMLP): no biases by default.
P_ATTN = HIDDEN * (Q_SIZE + 3 * KV_SIZE + Q_SIZE)      # q,k,v,g,o = 28,835,840
P_MLP = 3 * HIDDEN * INTERMEDIATE                      # gate,up,down = 55,050,240
P_SUBLAYER_PAIR = P_ATTN + P_MLP                       # attn+mlp   = 83,886,080
P_LM_HEAD = VOCAB * HIDDEN                             # untied      = 335,544,320

# Attention sublayers per block, from the 8-sublayer repeating pattern
# (sliding,mlp,sliding,mlp,sliding,mlp,full,mlp) in _default_dory_layer_types:
#   input    layers  0..15 : sliding  6, full 2   (8 attn total)
#   recurrent layers 16..55: sliding 15, full 5   (20 attn total, per loop)
#   output   layers 56..71 : sliding  6, full 2   (8 attn total)
BLOCK_ATTN = {"input": (6, 2), "recurrent": (15, 5), "output": (6, 2)}


def sublayers_per_token(n_loops: int) -> int:
    """Executed sublayers (attn+mlp) per position: 16 + 40*L + 16 = 32+40L."""
    return N_INPUT + N_OUTPUT + N_RECURRENT * int(n_loops)


def attn_sublayers_per_token(n_loops: int) -> int:
    return 16 + 20 * int(n_loops)  # half are attn, half are mlp (alternating)


def kv_bytes(final_seq: int, n_loops: int, mode: str, dtype_bytes: int = 2) -> float:
    """Physical KV-cache bytes at final sequence length.

    Per (layer,loop) attention slot, one position costs
    2 (K+V) * n_kv_heads * head_dim * dtype_bytes = 4096 B (bf16).
    Sliding slots store at most SLIDING_WINDOW positions; full slots store all.
    mode="per_loop": recurrent slots multiplied by L (lib/dory.py default).
    mode="last_loop": recurrent slots shared across loops (1x).
    """
    if mode not in ("per_loop", "last_loop"):
        raise ValueError(f"kv mode must be per_loop|last_loop, got {mode!r}")
    mult = int(n_loops) if mode == "per_loop" else 1
    full_slots = BLOCK_ATTN["input"][1] + BLOCK_ATTN["output"][1] + BLOCK_ATTN["recurrent"][1] * mult
    sliding_slots = (
        BLOCK_ATTN["input"][0] + BLOCK_ATTN["output"][0] + BLOCK_ATTN["recurrent"][0] * mult
    )
    per_slot_token = 2 * N_KV_HEADS * HEAD_DIM * dtype_bytes
    return per_slot_token * (full_slots * final_seq + sliding_slots * min(final_seq, SLIDING_WINDOW))


def kv_bytes_segments(segments: list[Segment], mode: str, dtype_bytes: int = 2) -> float:
    """Segment-aware physical KV bytes (exact stored positions per slot).

    Input/output slots see every position. Recurrent slot for loop j (per_loop)
    sees only positions executed with loops > j — so mixed policies (Move37:
    think at L1, code at L2; Coconut L1: prompt/latent at L1, rest at L2) store
    fewer loop-1 positions than uniform-L2. last_loop: one recurrent slot set
    seeing every position executed at any L>=1.
    """
    if mode not in ("per_loop", "last_loop"):
        raise ValueError(f"kv mode must be per_loop|last_loop, got {mode!r}")
    per_slot_token = 2 * N_KV_HEADS * HEAD_DIM * dtype_bytes
    total_pos = sum(s.count for s in segments)
    max_loops = max((s.n_loops for s in segments), default=1)
    loop_js = range(max_loops) if mode == "per_loop" else range(1)
    out = 0.0
    # input + output slots (12 sliding + 4 full) see every position
    out += (BLOCK_ATTN["input"][0] + BLOCK_ATTN["output"][0]) * min(total_pos, SLIDING_WINDOW)
    out += (BLOCK_ATTN["input"][1] + BLOCK_ATTN["output"][1]) * total_pos
    for j in loop_js:
        cnt = sum(s.count for s in segments if s.n_loops > j)
        out += BLOCK_ATTN["recurrent"][0] * min(cnt, SLIDING_WINDOW)
        out += BLOCK_ATTN["recurrent"][1] * cnt
    return per_slot_token * out


# --------------------------------------------------------------------------
# Pure-Python compute / KV comparison (--analyze-compute, 0 torch)
# --------------------------------------------------------------------------
@dataclass
class Segment:
    """A run of positions executed at a fixed loop count."""

    count: int
    n_loops: int


@dataclass
class Config:
    name: str
    segments: list[Segment]          # prompt/think/code/latent positions, in order
    visible_generated: int           # positions that pay the lm_head (excl. prompt)
    latent_steps: int = 0
    note: str = ""

    @property
    def total_positions(self) -> int:
        return sum(s.count for s in self.segments)

    @property
    def max_loops(self) -> int:
        return max((s.n_loops for s in self.segments), default=1)

    def sublayer_evals(self) -> int:
        return sum(s.count * sublayers_per_token(s.n_loops) for s in self.segments)

    def matmul_gflop(self) -> float:
        """2 FLOPs per parameter touched. Attention/mlp pair count per position
        is (16 + 20L); lm_head paid once per visible generated position."""
        pair_touches = sum(
            s.count * (16 + 20 * s.n_loops) * P_SUBLAYER_PAIR for s in self.segments
        )
        return 2.0 * (pair_touches + self.visible_generated * P_LM_HEAD) / 1e9

    def attn_score_gflop(self) -> float:
        """QK^T + AV decode scores summed over positions (causal, exact count):
        per executed attn sublayer and query position attending T keys:
        4 * q_size * T FLOPs. Sliding layers attend min(pos, window)."""
        total = 0.0
        pos = 0
        for seg in self.segments:
            sl_full = BLOCK_ATTN["input"][1] + BLOCK_ATTN["output"][1] \
                + BLOCK_ATTN["recurrent"][1] * seg.n_loops
            sl_sliding = BLOCK_ATTN["input"][0] + BLOCK_ATTN["output"][0] \
                + BLOCK_ATTN["recurrent"][0] * seg.n_loops
            for _ in range(seg.count):
                pos += 1
                total += 4 * Q_SIZE * (sl_full * pos + sl_sliding * min(pos, SLIDING_WINDOW))
        return total / 1e9


def build_configs(args: argparse.Namespace) -> list[Config]:
    p, code = args.prompt_tokens, args.code_tokens
    t1, t3 = args.think_f1c, args.think_f3
    k, replaced = args.k_latent, args.latent_replaces_tokens
    remaining_think = max(t3 - replaced, 0)
    latent_seg = 2 + k  # <bot> position + K latent positions + <eot> position

    def coconut(name: str, latent_loops: int) -> Config:
        return Config(
            name=name,
            segments=[
                Segment(p, latent_loops),
                Segment(latent_seg, latent_loops),
                Segment(remaining_think + code, 2),  # remaining DSL + code at L2
            ],
            visible_generated=2 + remaining_think + code,  # bot/eot + visible think + code
            latent_steps=k,
            note=f"K={k} replaces {replaced} F3 think tok; rest at L2",
        )

    return [
        Config("F1c (L2 all)",
               [Segment(p + t1 + code, 2)], t1 + code,
               note="short English CoT, measured-style workload = args"),
        Config("F3-clean (L2 all)",
               [Segment(p + t3 + code, 2)], t3 + code,
               note="structural DSL, no empty-CoT (Stage 0 teacher)"),
        Config("Move37 L1-think->L2-code",
               [Segment(p + t1, 1), Segment(code, 2)], t1 + code,
               note="F1b policy; think think-tokens at L1"),
        Config("Vertical L4 (on F3)",
               [Segment(p + t3 + code, 4)], t3 + code,
               note="loops L2->L4 on F3-clean trace"),
        coconut("Spherical Coconut L1", 1),
        coconut("Spherical Coconut L2", 2),
    ]


def print_analysis(args: argparse.Namespace) -> int:
    configs = build_configs(args)
    print("Dory 1.0 4B nGPT - exact sublayer / matmul-FLOP / KV accounting (pure Python)")
    print(f"workload: prompt={args.prompt_tokens} think_f1c={args.think_f1c} "
          f"think_f3={args.think_f3} code={args.code_tokens} "
          f"K={args.k_latent} latent_replaces={args.latent_replaces_tokens} tok")
    print("assumptions: token counts are CLI workload assumptions (defaults illustrative, "
          "not trained-model claims);")
    print("  matmul GFLOP = 2 * params touched (attn 28,835,840 + mlp 55,050,240 per pair; "
          "lm_head 335,544,320/visible-gen tok);")
    print("  attn-score GFLOP = causal QK/AV summed over positions (sliding capped at 1024); "
          "norms/gates excluded.")
    print()
    hdr = f"{'config':<26} {'pos':>6} {'vis.gen':>8} {'lat':>4} {'sublayers':>11} " \
          f"{'matmul GF':>11} {'attn GF':>9} {'KV/loops MB':>12} {'KV/last MB':>12}"
    print(hdr)
    print("-" * len(hdr))
    rows = {}
    for cfg in configs:
        final = cfg.total_positions
        kv_per = kv_bytes_segments(cfg.segments, "per_loop", args.dtype_bytes) / 1e6
        kv_last = kv_bytes_segments(cfg.segments, "last_loop", args.dtype_bytes) / 1e6
        rows[cfg.name] = (cfg, kv_per, kv_last)
        print(f"{cfg.name:<26} {final:>6} {cfg.visible_generated:>8} {cfg.latent_steps:>4} "
              f"{cfg.sublayer_evals():>11,} {cfg.matmul_gflop():>11.1f} "
              f"{cfg.attn_score_gflop():>9.1f} {kv_per:>12.1f} {kv_last:>12.1f}  {cfg.note}")
    print()
    # Headline deltas, derived (not measured).
    f3 = rows["F3-clean (L2 all)"][0]
    v4 = rows["Vertical L4 (on F3)"][0]
    print("vertical (L2->L4, same visible trace): "
          f"+{sublayers_per_token(4) - sublayers_per_token(2)} sublayers/pos "
          f"({sublayers_per_token(2)}->{sublayers_per_token(4)}), "
          f"matmul {f3.matmul_gflop():.1f}->{v4.matmul_gflop():.1f} GFLOP "
          f"({v4.matmul_gflop() / max(f3.matmul_gflop(), 1e-9):.2f}x); logical KV positions unchanged, "
          "physical KV: per_loop grows with L, last_loop flat (see columns).")
    for name in ("Spherical Coconut L1", "Spherical Coconut L2"):
        c = rows[name][0]
        print(f"{name}: net sublayers vs F3-clean = {c.sublayer_evals() - f3.sublayer_evals():+,} "
              f"(({args.k_latent}+2-{args.latent_replaces_tokens}) latent-segment positions "
              f"at L={c.segments[0].n_loops}); break-even iff K+2 < replaced_tokens at equal L.")
    print("recurrent-feedback variant (feed h_rec, skip output block): saves 16 sublayers/latent "
          "step (L1 -22.2%, L2 -14.3% of that step) - geometry risk discussed in the spec.")
    print("sphere facts: justnorm(x)=x/||x|| (fp32, eps=1e-6, lib/dory.py:109) so ||h||=1 per token; "
          "cos(a,b)=a.b is the native similarity; embedding rows are NOT unit-norm.")
    return 0


# --------------------------------------------------------------------------
# Lazy-torch latent rollout hook (GPU smoke / future training; unused above)
# --------------------------------------------------------------------------
def _justnorm_torch(x, dim: int = -1, eps: float = 1e-6):
    xf = x.float()
    y = xf * xf.pow(2).sum(dim=dim, keepdim=True).add(eps).rsqrt()
    return y.to(x.dtype)


def make_spherical_projection(hidden_size: int, *, scale: float = 1.0,
                              init_noise: float = 0.01, device=None, dtype=None):
    """Near-identity W_lat on the unit sphere: y = justnorm(x @ W^T) * scale.

    W init = I + init_noise * N(0,1) so step-0 behaviour is ~identity feedback.
    scale=1.0 keeps the latent on the unit sphere; pass the median embedding-row
    norm (see embedding_median_scale) for norm-matched inputs_embeds.
    """
    import torch
    from torch import nn

    class SphericalLatentProjection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = torch.eye(hidden_size, device=device, dtype=dtype)
            w = w + init_noise * torch.randn(hidden_size, hidden_size, device=device, dtype=dtype)
            self.weight = nn.Parameter(w)
            self.register_buffer("scale", torch.tensor(float(scale), device=device))

        def forward(self, x):
            return _justnorm_torch(x @ self.weight.T) * self.scale

    return SphericalLatentProjection()


def embedding_median_scale(model) -> float:
    """Median ||embedding_row|| of the (untied) input embeddings, for scale-matched W_lat."""
    import torch

    emb = model.backbone.embeddings.weight if hasattr(model, "backbone") else model.embeddings.weight
    return float(torch.linalg.vector_norm(emb.float(), dim=1).median().item())


def forward_spherical_coconut(
    model,
    *,
    input_ids=None,
    inputs_embeds=None,
    bot_token_id: int | None = None,
    eot_token_id: int | None = None,
    n_latent: int = 8,
    n_loops: int = 1,
    feedback: str = "output",
    w_lat=None,
    past_key_values=None,
    attention_mask=None,
    use_eot_exit: bool = False,
    min_latent_before_exit: int = 1,
):
    """Latent rollout compatible with lib/dory.py DoryModel/DoryForCausalLM.

    Runs the prefix once (inputs_embeds or input_ids), optionally feeds one
    <bot> embedding step, then K single-position latent steps. Each latent step
    feeds justnorm(W_lat @ source) back as inputs_embeds through the SAME
    backbone with the SAME DoryLoopCache, so latent positions occupy real KV
    slots and position_ids advance via cache.seen_tokens (DoryModel.forward).

    feedback="output":    source = hidden after the output block (lm_head space).
    feedback="recurrent": source = last recurrent-loop state (collect_loop_states),
                          skipping the 16 output sublayers per latent step.

    Returns dict(last_hidden, latent_hidden_states, logits, past_key_values,
    n_latent_done). logits is lm_head(last_hidden) (None if no lm_head).
    Gradients flow through w_lat and the cache tensors (no detach); for training
    keep use_cache semantics as in DoryModel and do not wrap in no_grad.
    use_eot_exit=True additionally pays one lm_head per latent step and stops
    early when argmax == eot_token_id (default off: fixed-K schedule, because a
    learned exit is exactly the premature-nothink failure mode seen in F1c).
    """
    import torch

    if feedback not in ("output", "recurrent"):
        raise ValueError(f"feedback must be 'output'|'recurrent', got {feedback!r}")
    if n_latent < 0 or n_loops < 1:
        raise ValueError(f"n_latent>={0} and n_loops>=1 required, got {n_latent}/{n_loops}")
    backbone = getattr(model, "backbone", model)
    lm_head = getattr(model, "lm_head", None)
    collect = feedback == "recurrent"

    h, cache, loop_states = backbone(
        input_ids=input_ids, inputs_embeds=inputs_embeds,
        attention_mask=attention_mask, past_key_values=past_key_values,
        use_cache=True, n_loops=int(n_loops), collect_loop_states=collect,
    )

    def _step(embeds):
        return backbone(
            inputs_embeds=embeds, attention_mask=attention_mask,
            past_key_values=cache, use_cache=True, n_loops=int(n_loops),
            collect_loop_states=collect,
        )

    if bot_token_id is not None:
        bot_emb = backbone.embeddings(torch.tensor([[int(bot_token_id)]], device=h.device))
        h, cache, loop_states = _step(bot_emb)

    if w_lat is None:
        w_lat = make_spherical_projection(h.shape[-1], device=h.device, dtype=h.dtype)

    latent_hiddens = []
    done = 0
    for i in range(int(n_latent)):
        source = loop_states[-1] if (collect and loop_states) else h
        nxt = w_lat(_justnorm_torch(source[:, -1:, :]))
        h, cache, loop_states = _step(nxt)
        latent_hiddens.append(h[:, -1:, :])
        done = i + 1
        if use_eot_exit and eot_token_id is not None and lm_head is not None \
                and done >= int(min_latent_before_exit) \
                and int(torch.argmax(lm_head(h[:, -1:, :]), dim=-1).item()) == int(eot_token_id):
            break

    logits = lm_head(h[:, -1:, :]) if lm_head is not None else None
    return {
        "last_hidden": h,
        "latent_hidden_states": latent_hiddens,
        "logits": logits,
        "past_key_values": cache,
        "n_latent_done": done,
        "feedback": feedback,
    }


def _smoke(args: argparse.Namespace) -> int:
    """GPU smoke entry point. Lazy torch/transformers; prints sphere diagnostics."""
    import torch

    repo_root = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from transformers import AutoModelForCausalLM

    from lib.dory import load_dory_tokenizer, register_dory_auto

    register_dory_auto()
    tok = load_dory_tokenizer(args.smoke_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.smoke_model, trust_remote_code=True, dtype=torch.bfloat16,
    ).cuda().eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids.cuda()

    scale = embedding_median_scale(model) if args.scale_mode == "embedding_median" else 1.0
    w_lat = make_spherical_projection(
        model.config.hidden_size, scale=scale,
        device=ids.device, dtype=torch.bfloat16,
    )
    with torch.no_grad():
        out = forward_spherical_coconut(
            model, input_ids=ids, n_latent=args.k_latent, n_loops=args.n_loops,
            feedback=args.feedback, w_lat=w_lat,
            bot_token_id=args.bot_token_id, eot_token_id=args.eot_token_id,
        )
    h_last = out["last_hidden"][:, -1:, :]
    print(f"feedback={args.feedback} n_loops={args.n_loops} K_done={out['n_latent_done']}")
    print(f"||h_last||={torch.linalg.vector_norm(h_last.float()).item():.4f} "
          f"(unit expected after justnorm layers)")
    print(f"embedding row-norm median={embedding_median_scale(model):.4f} scale_used={scale:.4f}")
    if out["logits"] is not None:
        top = torch.topk(out["logits"][0, -1].float(), k=5)
        print("next-token top5:", [(tok.decode([int(i)]), round(float(v), 3))
                                    for v, i in zip(top.values, top.indices)])
    print("SMOKE_OK (diagnostics only; no quality claim)")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="F4 Spherical Coconut (Dory nGPT): cost calculator + latent-rollout hook. "
                    "Default with --analyze-compute needs 0 torch / 0 CU.")
    p.add_argument("--analyze-compute", action="store_true",
                   help="pure-Python sublayer/FLOP/KV table (CPU, no torch)")
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--think-f1c", type=int, default=1200, help="visible think tokens, F1c row")
    p.add_argument("--think-f3", type=int, default=600, help="visible think tokens, F3-clean row")
    p.add_argument("--code-tokens", type=int, default=350)
    p.add_argument("--k-latent", type=int, default=16, help="latent positions per Coconut episode")
    p.add_argument("--latent-replaces-tokens", type=int, default=240,
                   help="F3 think tokens removed by the latent segment (all Coconut rows)")
    p.add_argument("--dtype-bytes", type=int, default=2, help="KV bytes per element (2 = bf16)")
    p.add_argument("--smoke-model", default=None, help="HF path for GPU smoke (lazy torch)")
    p.add_argument("--prompt", default="def two_sum(nums, target):")
    p.add_argument("--n-loops", type=int, default=1)
    p.add_argument("--feedback", choices=["output", "recurrent"], default="output")
    p.add_argument("--scale-mode", choices=["unit", "embedding_median"], default="unit")
    p.add_argument("--bot-token-id", type=int, default=None)
    p.add_argument("--eot-token-id", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke_model:
        return _smoke(args)
    if args.analyze_compute:
        return print_analysis(args)
    print("Nothing to do: pass --analyze-compute (CPU) or --smoke-model <path> (GPU).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
