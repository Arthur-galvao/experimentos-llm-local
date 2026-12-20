"""Numerical-parity + decode-speed benchmark for the fast KV optimizations in ``lib/dory.py``.

Optimizations under test (all already shipped in ``lib/dory.py`` / ``lib/gen.py``):

1. Sliding-window KV truncation -- ``DoryAttention.forward`` passes
   ``max_window=self.sliding_window`` to ``DoryLoopCache.update`` so stored
   sliding-attention KV stays a ``<= sliding_window`` suffix (decode path) while
   ``seen_tokens`` / ``get_seq_length()`` still report the true logical length.
2. Native GQA SDPA -- ``enable_gqa=True`` when ``_HAS_SDPA_ENABLE_GQA`` (torch >= 2.5)
   instead of ``repeat_interleave``-materialising K/V per query group.
3. ``logits_to_keep=1`` on decode steps (``lib/gen.py::_dory_decode``) instead of
   materialising ``[B, T, V]`` logits for every position.

Two modes:

``--tiny-cpu-test``
    Tiny random fp32 ``DoryConfig`` (hidden=64, 1 input + 2 recurrent + 1 output
    layers, ``sliding_window=8``, ``n_recurrent_loops=2``, 4 Q-heads / 2 KV-heads).
    Teacher-forced (fixed token sequence, so any divergence is numerical, not a
    greedy cascade) comparison of baseline (optimizations monkeypatched OFF) vs
    optimized (defaults) in BOTH ``per_loop`` and ``last_loop`` cache modes:
    12-token left-padded prefill (B=2, > sliding_window) + 12 decode steps,
    an explicit ``seen_tokens`` rollback + re-decode, and
    ``logits_to_keep=0`` vs ``=1`` last-token exactness. Exit 1 on any failure.

``--gpu-bench``
    Loads the real checkpoint (bf16, CUDA) and runs a paired greedy decode
    (baseline vs optimized) at ``--batch-size 6 --prompt-len 128 --gen-tokens 256``:
    greedy token match rate, max |delta logit| at steps 0 and 64, wall-clock
    tok/s (decode-only and total) + speedup, peak CUDA memory, and stored-KV
    size. Optional ``--output-json`` report.

Baseline toggling is clean monkeypatching (``lib/dory.py`` is never edited):

- GQA off: ``lib.dory._HAS_SDPA_ENABLE_GQA = False`` (restores the
  ``repeat_interleave`` branch in ``DoryAttention.forward``).
- Sliding truncation off: wrap ``DoryLoopCache.update`` forcing
  ``max_window=None``. ``DoryAttention.sliding_window`` is deliberately left
  intact so ``_causal_mask`` still applies the exact sliding mask -- only the
  *stored* KV grows unbounded, which is exactly the pre-optimization behaviour.
- ``logits_to_keep`` off: this script's own decode loop passes ``0`` for the
  baseline run and ``1`` for the optimized run.

Usage::

    python scripts/bench_fast_kv_parity.py --tiny-cpu-test
    python scripts/bench_fast_kv_parity.py --gpu-bench --output-json results/fast_kv_parity.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# --------------------------------------------------------------------------- repo import
_HERE = Path(__file__).resolve()
_CANDIDATE_ROOTS = (
    _HERE.parent.parent,                       # <repo>/scripts/file.py
    Path.cwd(),
    Path("/content/coder-comprimido"),         # common Colab mount
    Path("/content/drive/MyDrive/coder-comprimido"),
)
for _root in _CANDIDATE_ROOTS:
    if (_root / "lib" / "dory.py").is_file():
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        break

import lib.dory as dory_module  # noqa: E402
from lib.dory import DORY_HF_REPO, DoryConfig, DoryForCausalLM, DoryLoopCache, load_dory  # noqa: E402

CAPTURE_STEPS = (0, 64)  # decode steps whose last-token logits are compared on GPU


# --------------------------------------------------------------------------- baseline toggles
@contextmanager
def baseline_mode() -> Iterator[None]:
    """Monkeypatch sliding-truncation + native GQA OFF (pre-optimization behaviour).

    Restores everything on exit, even on exceptions. ``logits_to_keep`` is not
    patched here -- the caller passes ``0`` (baseline) vs ``1`` (optimized).
    """
    orig_gqa = bool(dory_module._HAS_SDPA_ENABLE_GQA)
    orig_update = DoryLoopCache.update

    def update_no_truncation(
        self: DoryLoopCache,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        loop_idx: int = 0,
        is_last_loop: bool = True,
        past_seen_tokens: int = 0,
        max_window: int | None = None,
    ) -> tuple[Any, Any]:
        # Force max_window=None: full KV stored/returned; the sliding *mask*
        # (built from DoryAttention.sliding_window in _causal_mask) is unchanged.
        return orig_update(
            self,
            key_states,
            value_states,
            layer_idx=layer_idx,
            loop_idx=loop_idx,
            is_last_loop=is_last_loop,
            past_seen_tokens=past_seen_tokens,
            max_window=None,
        )

    dory_module._HAS_SDPA_ENABLE_GQA = False
    DoryLoopCache.update = update_no_truncation  # type: ignore[method-assign]
    try:
        yield
    finally:
        dory_module._HAS_SDPA_ENABLE_GQA = orig_gqa
        DoryLoopCache.update = orig_update  # type: ignore[method-assign]


def _max_abs_delta(a: Any, b: Any) -> float:
    import torch

    return float((a.float() - b.float()).abs().max().item())


def _sync(device: Any) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


# --------------------------------------------------------------------------- tiny CPU test
TINY_LAYER_TYPES = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]
TINY_PREFILL_LEN = 12       # > sliding_window (8), so truncation must engage
TINY_SLIDING_WINDOW = 8
TINY_DECODE_STEPS = 12
TINY_ROLLBACK_AFTER = 4     # decode steps consumed before rollback
TINY_ROLLBACK_TO = TINY_PREFILL_LEN + 1  # seen_tokens after prefill(12) + 1 decode


def _tiny_model(mode: str) -> Any:
    import torch
    from lib.dory import DoryConfig, DoryForCausalLM

    torch.manual_seed(0)
    cfg = DoryConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_input_layers=1,
        n_recurrent_layers=2,
        n_output_layers=1,
        n_recurrent_loops=2,
        sliding_window=TINY_SLIDING_WINDOW,
        layer_types=list(TINY_LAYER_TYPES),
        recurrent_kv_cache_mode=mode,  # type: ignore[arg-type]
        tie_word_embeddings=False,
    )
    model = DoryForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


def _run_teacher_forced(
    model: Any,
    *,
    prefill_ids: Any,
    prefill_mask: Any,
    decode_ids: Any,
    mode: str,
    logits_to_keep: int,
    rollback_to: int | None = None,
) -> tuple[dict[int, Any], dict[int, Any], Any, Any]:
    """Prefill + teacher-forced decode; returns (logits_by_pos, kept_by_pos, cache, mask).

    ``logits_by_pos[p]`` is the last-token logits after consuming the input token
    at logical position ``p`` (prefill positions ``0..T-1`` then decode positions).
    ``kept_by_pos`` is only populated when ``logits_to_keep > 0`` (raw ``out.logits``).
    If ``rollback_to`` is given, after ``TINY_ROLLBACK_AFTER`` decode steps the
    cache is rolled back via ``cache.seen_tokens = rollback_to`` (and the mask
    truncated to the same width) and the remaining decode tokens are re-fed;
    their logits overwrite ``logits_by_pos`` at their positions so the caller can
    compare rollback vs no-rollback directly.
    """
    import torch

    cache = DoryLoopCache(mode=mode)  # type: ignore[arg-type]
    mask = prefill_mask.clone()
    logits_by_pos: dict[int, Any] = {}
    kept_by_pos: dict[int, Any] = {}

    feed_ids = decode_ids
    if rollback_to is not None:
        # Re-feed the rolled-back slice: decode index of logical position
        # `rollback_to` is `rollback_to - prefill_len`; positions before it
        # (already consumed pre-rollback) are replayed after the rollback point.
        rb_idx = int(rollback_to) - int(prefill_ids.shape[1])
        feed_ids = torch.cat(
            [decode_ids[:, :TINY_ROLLBACK_AFTER], decode_ids[:, rb_idx:]], dim=1
        )

    with torch.no_grad():
        out = model(
            input_ids=prefill_ids,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=int(logits_to_keep),
        )
        cache = out.past_key_values
        base_pos = int(cache.seen_tokens) - int(prefill_ids.shape[1])
        if int(logits_to_keep) > 0:
            # Only the kept tail positions exist in out.logits.
            last_pos = base_pos + int(prefill_ids.shape[1]) - 1
            logits_by_pos[last_pos] = out.logits[:, -1, :].detach().clone()
        else:
            for j in range(int(prefill_ids.shape[1])):
                logits_by_pos[base_pos + j] = out.logits[:, j, :].detach().clone()
        if int(logits_to_keep) > 0:
            kept_by_pos[base_pos + int(prefill_ids.shape[1]) - 1] = out.logits.detach().clone()

        n_decode = int(feed_ids.shape[1])
        if rollback_to is not None:
            replay_start = int(rollback_to) - int(prefill_ids.shape[1])
            step_plan: list[tuple[bool, int]] = (
                [(False, s) for s in range(TINY_ROLLBACK_AFTER)]
                + [(True, replay_start)]
                + [(False, s) for s in range(replay_start + 1, n_decode)]
            )
        else:
            step_plan = [(False, s) for s in range(n_decode)]

        for do_rollback, step in step_plan:
            if do_rollback:
                cache.seen_tokens = int(rollback_to)
                mask = mask[:, : int(rollback_to)]
            tok = feed_ids[:, step : step + 1]
            mask = torch.cat([mask, torch.ones_like(tok)], dim=-1)
            out = model(
                input_ids=tok,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=int(logits_to_keep),
            )
            cache = out.past_key_values
            pos = int(cache.seen_tokens) - 1
            logits_by_pos[pos] = out.logits[:, -1, :].detach().clone()
            if int(logits_to_keep) > 0:
                kept_by_pos[pos] = out.logits.detach().clone()
    return logits_by_pos, kept_by_pos, cache, mask


def _phys_kv_stats(cache: DoryLoopCache) -> dict[str, Any]:
    """Physical stored-KV sizes per layer (vs the true logical ``seen_tokens``)."""
    sliding = {i for i, t in enumerate(TINY_LAYER_TYPES) if t == "sliding_attention"}
    per_layer: dict[int, int] = {}
    for (layer_idx, _loop), (k, _v) in cache._store.items():
        per_layer[layer_idx] = max(per_layer.get(layer_idx, 0), int(k.shape[2]))
    return {
        "seen_tokens": int(cache.seen_tokens),
        "phys_len_by_layer": per_layer,
        "sliding_max_phys_len": max((per_layer[i] for i in sliding if i in per_layer), default=0),
        "full_max_phys_len": max(
            (per_layer[i] for i in per_layer if i not in sliding), default=0
        ),
    }


def tiny_cpu_test(tol: float = 1e-4) -> int:
    """fp32 CPU parity: baseline (patched off) vs optimized (defaults), both cache modes."""
    import torch

    failures: list[str] = []
    worst = 0.0

    def check(label: str, a: Any, b: Any) -> float:
        nonlocal worst
        d = _max_abs_delta(a, b)
        worst = max(worst, d)
        ok = d < tol and bool(torch.isfinite(a.float()).all()) and bool(torch.isfinite(b.float()).all())
        print(f"[tiny] {label}: max|dlogit|={d:.3e} tol={tol:.0e} -> {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{label}: max|dlogit|={d:.3e} >= tol={tol:.0e}")
        return d

    # Fixed teacher-forced sequences, B=2, row 0 left-padded with 3 pads.
    g = torch.Generator().manual_seed(1234)
    seq = torch.randint(5, 250, (2, TINY_PREFILL_LEN + TINY_DECODE_STEPS), generator=g)
    prefill_ids = seq[:, :TINY_PREFILL_LEN].clone()
    prefill_ids[0, :3] = 0  # pad_token_id
    prefill_mask = torch.ones_like(prefill_ids)
    prefill_mask[0, :3] = 0
    decode_ids = seq[:, TINY_PREFILL_LEN:]

    for mode in ("per_loop", "last_loop"):
        print(
            f"[tiny] mode={mode} hidden=64 layers=1in+2rec+1out sliding_window={TINY_SLIDING_WINDOW} "
            f"prefill={TINY_PREFILL_LEN} decode={TINY_DECODE_STEPS} tol={tol:.0e}"
        )
        model = _tiny_model(mode)

        # Optimized reference (defaults: truncation + GQA on), logits_to_keep=0.
        opt_logits, _, opt_cache, _ = _run_teacher_forced(
            model, prefill_ids=prefill_ids, prefill_mask=prefill_mask,
            decode_ids=decode_ids, mode=mode, logits_to_keep=0,
        )
        stats = _phys_kv_stats(opt_cache)
        print(f"[tiny] {mode} optimized cache: {stats}")
        if stats["seen_tokens"] != TINY_PREFILL_LEN + TINY_DECODE_STEPS:
            failures.append(f"{mode}: seen_tokens={stats['seen_tokens']} != logical total")
        if stats["sliding_max_phys_len"] > TINY_SLIDING_WINDOW:
            failures.append(
                f"{mode}: sliding phys len {stats['sliding_max_phys_len']} > window {TINY_SLIDING_WINDOW}"
            )

        # Baseline (truncation + GQA monkeypatched off, logits_to_keep=0).
        with baseline_mode():
            base_logits, _, base_cache, _ = _run_teacher_forced(
                model, prefill_ids=prefill_ids, prefill_mask=prefill_mask,
                decode_ids=decode_ids, mode=mode, logits_to_keep=0,
            )
        print(f"[tiny] {mode} baseline cache: {_phys_kv_stats(base_cache)}")
        for pos in sorted(opt_logits):
            check(f"{mode} baseline-vs-opt pos={pos}", base_logits[pos], opt_logits[pos])

        # logits_to_keep=1 (optimized path) vs =0, last token exact + shape.
        keep_logits, kept, _, _ = _run_teacher_forced(
            model, prefill_ids=prefill_ids, prefill_mask=prefill_mask,
            decode_ids=decode_ids, mode=mode, logits_to_keep=1,
        )
        last_pos = TINY_PREFILL_LEN + TINY_DECODE_STEPS - 1
        if kept[last_pos].shape != (2, 1, opt_logits[last_pos].shape[-1]):
            failures.append(f"{mode}: logits_to_keep=1 shape {tuple(kept[last_pos].shape)} wrong")
        check(f"{mode} logits_to_keep=1-vs-0 last pos={last_pos}",
              kept[last_pos][:, -1, :], opt_logits[last_pos])
        check(f"{mode} logits_to_keep=1-run last pos={last_pos}",
              keep_logits[last_pos], opt_logits[last_pos])

        # seen_tokens rollback + re-decode (optimized), vs the same run without rollback.
        rb_logits, _, rb_cache, _ = _run_teacher_forced(
            model, prefill_ids=prefill_ids, prefill_mask=prefill_mask,
            decode_ids=decode_ids, mode=mode, logits_to_keep=0,
            rollback_to=TINY_ROLLBACK_TO,
        )
        if int(rb_cache.seen_tokens) != TINY_PREFILL_LEN + TINY_DECODE_STEPS:
            failures.append(f"{mode}: post-rollback seen_tokens={rb_cache.seen_tokens} wrong")
        for pos in range(TINY_ROLLBACK_TO, TINY_PREFILL_LEN + TINY_DECODE_STEPS):
            check(f"{mode} rollback-vs-norollback pos={pos}", rb_logits[pos], opt_logits[pos])

    if failures:
        print("[tiny] FAIL:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"[tiny] PASS: baseline==optimized, logits_to_keep exact, rollback exact "
          f"(worst max|dlogit|={worst:.3e} < {tol:.0e}, fp32 CPU)")
    return 0


# --------------------------------------------------------------------------- GPU bench
def _cache_kv_bytes(cache: Any) -> tuple[int, int]:
    """(total stored KV bytes, max physical seq len over slots) for a DoryLoopCache."""
    total, max_len = 0, 0
    for k, v in getattr(cache, "_store", {}).values():
        total += int(k.numel()) * int(k.element_size()) + int(v.numel()) * int(v.element_size())
        max_len = max(max_len, int(k.shape[2]))
    return total, max_len


def _greedy_decode(
    model: Any,
    prompt_ids: Any,
    prompt_mask: Any,
    *,
    gen_tokens: int,
    logits_to_keep: int,
    capture_steps: tuple[int, ...],
) -> dict[str, Any]:
    """Paired greedy decode (no EOS stop: both runs emit exactly ``gen_tokens``).

    Returns generated ids, captured last-token logits per step, timings
    (prefill / decode / total, CUDA-synced) and end-of-run KV-cache stats.
    """
    import torch

    device = prompt_ids.device
    cache = DoryLoopCache(mode=str(getattr(model.config, "kv_cache_mode", "per_loop")))
    bsz = int(prompt_ids.shape[0])
    captured: dict[int, Any] = {}
    generated: list[Any] = []
    cur_ids, cur_mask = prompt_ids, prompt_mask

    _sync(device)
    t_start = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=cur_ids, attention_mask=cur_mask, past_key_values=cache,
                    use_cache=True, logits_to_keep=int(logits_to_keep))
        cache = out.past_key_values
        _sync(device)
        t_prefill = time.perf_counter()
        nxt = torch.argmax(out.logits[:, -1, :].float(), dim=-1)
        if 0 in capture_steps:
            captured[0] = out.logits[:, -1, :].detach().float().cpu()
        for step in range(int(gen_tokens)):
            generated.append(nxt)
            if step in capture_steps and step != 0:
                captured[step] = out.logits[:, -1, :].detach().float().cpu()
            if step == int(gen_tokens) - 1:
                break
            cur_ids = nxt.unsqueeze(-1)
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=-1)
            _sync(device)
            t_step0 = time.perf_counter()
            out = model(input_ids=cur_ids, attention_mask=cur_mask, past_key_values=cache,
                        use_cache=True, logits_to_keep=int(logits_to_keep))
            cache = out.past_key_values
            _sync(device)
            if step == 0:
                t_first_decode = t_step0
            nxt = torch.argmax(out.logits[:, -1, :].float(), dim=-1)
        t_end = time.perf_counter()
    kv_bytes, kv_max_phys = _cache_kv_bytes(cache)
    gen = torch.stack(generated, dim=1) if generated else prompt_ids[:, :0]
    decode_s = max(t_end - t_prefill, 1e-9)
    total_s = max(t_end - t_start, 1e-9)
    n_tok = bsz * int(gen_tokens)
    return {
        "generated": gen.detach().cpu(),
        "captured_logits": captured,
        "prefill_s": float(t_prefill - t_start),
        "decode_s": float(decode_s),
        "total_s": float(total_s),
        "decode_tok_s": float(n_tok / decode_s),
        "total_tok_s": float(n_tok / total_s),
        "kv_bytes": int(kv_bytes),
        "kv_max_phys_len": int(kv_max_phys),
        "seen_tokens": int(cache.seen_tokens),
        "_first_decode_t": float(t_first_decode) if gen_tokens > 1 else float(t_prefill),
    }


def _timed_run(model: Any, prompt_ids: Any, prompt_mask: Any, *, gen_tokens: int,
               logits_to_keep: int, capture_steps: tuple[int, ...], label: str) -> dict[str, Any]:
    import torch

    device = prompt_ids.device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    res = _greedy_decode(model, prompt_ids, prompt_mask, gen_tokens=gen_tokens,
                         logits_to_keep=logits_to_keep, capture_steps=capture_steps)
    peak_mb = allocated_mb = None
    if torch.cuda.is_available():
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        allocated_mb = float(torch.cuda.memory_allocated(device) / (1024 * 1024))
    res.pop("_first_decode_t", None)
    res["label"] = label
    res["peak_vram_mb"] = peak_mb
    res["allocated_vram_mb"] = allocated_mb
    print(
        f"[gpu] {label}: decode_tok/s={res['decode_tok_s']:.2f} total_tok/s={res['total_tok_s']:.2f} "
        f"decode_s={res['decode_s']:.3f} total_s={res['total_s']:.3f} "
        f"peak_vram_mb={peak_mb if peak_mb is None else round(peak_mb, 1)} "
        f"kv_mb={res['kv_bytes'] / (1024 * 1024):.2f} kv_max_phys={res['kv_max_phys_len']} "
        f"seen={res['seen_tokens']}"
    )
    return res


def gpu_bench(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        print("[gpu] FAIL: CUDA not available (--gpu-bench requires a GPU; use --tiny-cpu-test on CPU).")
        return 2
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda")

    print(f"[gpu] loading {args.model} (bf16, device_map=auto) ...")
    model, tokenizer = load_dory(args.model, torch_dtype="bfloat16", device_map="auto")
    model.eval()
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    # Deterministic prompt: cycle a fixed text's tokens to prompt_len, rotated per row.
    text = ("def solve(n: int) -> int:\n    # compute the answer step by step\n"
            "    total = 0\n    for i in range(n):\n        total += i * i\n    return total\n\n") * 24
    try:
        base_ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        base_ids = [int(x) for x in tokenizer.encode(text)]
    if not base_ids:
        raise RuntimeError("tokenizer produced no prompt tokens")
    rows = []
    for r in range(int(args.batch_size)):
        off = r * 7
        rows.append([base_ids[(off + j) % len(base_ids)] for j in range(int(args.prompt_len))])
    prompt_ids = torch.tensor(rows, dtype=torch.long, device=device)
    prompt_mask = torch.ones_like(prompt_ids)

    capture_steps = tuple(s for s in CAPTURE_STEPS if s < int(args.gen_tokens))
    print(f"[gpu] batch={args.batch_size} prompt_len={args.prompt_len} gen_tokens={args.gen_tokens} "
          f"capture_steps={capture_steps} enable_gqa_hw={dory_module._HAS_SDPA_ENABLE_GQA} "
          f"sliding_window={getattr(model.config, 'sliding_window', None)}")

    # Warmup (untimed, both modes patched once) so first-run kernel setup is excluded.
    warm = min(8, int(args.gen_tokens))
    print(f"[gpu] warmup x2 ({warm} tokens each, untimed) ...")
    with baseline_mode():
        _greedy_decode(model, prompt_ids, prompt_mask, gen_tokens=warm,
                       logits_to_keep=0, capture_steps=())
    _greedy_decode(model, prompt_ids, prompt_mask, gen_tokens=warm,
                   logits_to_keep=1, capture_steps=())

    # Baseline: sliding truncation OFF + GQA OFF + logits_to_keep=0.
    with baseline_mode():
        base = _timed_run(model, prompt_ids, prompt_mask, gen_tokens=int(args.gen_tokens),
                          logits_to_keep=0, capture_steps=capture_steps, label="baseline")
    # Optimized: shipped defaults (truncation + GQA on), logits_to_keep=1 (gen.py decode).
    opt = _timed_run(model, prompt_ids, prompt_mask, gen_tokens=int(args.gen_tokens),
                     logits_to_keep=1, capture_steps=capture_steps, label="optimized")

    gen_b, gen_o = base["generated"], opt["generated"]
    n_match = int((gen_b == gen_o).sum().item())
    n_total = int(gen_b.numel())
    match_rate = (n_match / n_total) if n_total else None
    first_div = None
    if n_total:
        neq = (gen_b != gen_o).any(dim=0)
        if bool(neq.any()):
            first_div = int(torch.argmax(neq.int()).item())
    logit_deltas: dict[str, float] = {}
    for s in capture_steps:
        if s in base["captured_logits"] and s in opt["captured_logits"]:
            logit_deltas[f"step_{s}"] = _max_abs_delta(
                base["captured_logits"][s], opt["captured_logits"][s])

    speedup_decode = (opt["decode_tok_s"] / base["decode_tok_s"]) if base["decode_tok_s"] else None
    speedup_total = (opt["total_tok_s"] / base["total_tok_s"]) if base["total_tok_s"] else None
    print(f"[gpu] token match: {n_match}/{n_total} rate={match_rate} first_divergence={first_div}")
    for k, v in sorted(logit_deltas.items()):
        print(f"[gpu] max|dlogit| {k}: {v:.4e}")
    print(f"[gpu] speedup decode={speedup_decode and round(speedup_decode, 3)}x "
          f"total={speedup_total and round(speedup_total, 3)}x "
          f"(baseline decode_tok/s={base['decode_tok_s']:.2f} -> optimized {opt['decode_tok_s']:.2f})")
    print(f"[gpu] peak VRAM MB: baseline={base['peak_vram_mb']} optimized={opt['peak_vram_mb']}")

    def slim(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k not in ("generated", "captured_logits")}

    report: dict[str, Any] = {
        "model": str(args.model),
        "batch_size": int(args.batch_size),
        "prompt_len": int(args.prompt_len),
        "gen_tokens": int(args.gen_tokens),
        "seed": int(args.seed),
        "baseline": slim(base),
        "optimized": slim(opt),
        "token_match": n_match,
        "token_total": n_total,
        "token_match_rate": match_rate,
        "first_divergence_step": first_div,
        "max_abs_logit_delta": logit_deltas,
        "speedup_decode": speedup_decode,
        "speedup_total": speedup_total,
        "notes": "baseline = sliding-truncation off (DoryLoopCache.update max_window=None) "
                 "+ _HAS_SDPA_ENABLE_GQA=False + logits_to_keep=0; optimized = shipped defaults "
                 "+ logits_to_keep=1. Greedy, no EOS stop, both runs emit exactly gen_tokens.",
    }
    if args.output_json:
        out_path = Path(args.output_json)
        if str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[gpu] wrote {out_path}")
    return 0


# --------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiny-cpu-test", action="store_true",
                   help="fp32 CPU parity self-test on a tiny random model (no download)")
    p.add_argument("--gpu-bench", action="store_true",
                   help="paired greedy GPU benchmark on the real checkpoint")
    p.add_argument("--model", default=DORY_HF_REPO, help=f"HF repo/path (default {DORY_HF_REPO})")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--gen-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-4, help="tiny-test max|dlogit| tolerance (fp32)")
    p.add_argument("--output-json", default=None, help="optional path for the GPU JSON report")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tiny_cpu_test and args.gpu_bench:
        print("error: --tiny-cpu-test and --gpu-bench are mutually exclusive", file=sys.stderr)
        return 2
    if args.tiny_cpu_test:
        return tiny_cpu_test(tol=float(args.tol))
    if args.gpu_bench:
        return gpu_bench(args)
    print("error: pass --tiny-cpu-test or --gpu-bench (see --help)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
