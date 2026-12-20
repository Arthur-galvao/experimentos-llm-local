"""Zero-training looped-inference benchmark for NVIDIA Dory 1.0 4B (Megazord levers).

Compares three ways of using the SAME checkpoint -- no training, no LoRA, no extra weights:

  baseline  greedy L2 generation (n_recurrent_loops = 2), one forward per token.
  loopcd    contrastive decoding: logits = logits_L2 + alpha * (logits_L2 - logits_L1),
            i.e. two forwards per token with n_loops=1 and n_loops=2.
  selfspec  zero-training L1 -> L2 speculative decoding: draft K tokens with n_loops=1,
            verify all K in ONE n_loops=2 forward, greedy accept/reject (lossless).

L1/L2 switching is done with the per-call ``n_loops`` argument of DoryForCausalLM.forward;
the global config is never mutated. Each loop uses its own ``DoryLoopCache`` so the
per-loop KV histories stay consistent.

Usage (Colab / local)::

    python scripts/megazord_loop_infer_bench.py --mode all --n-problems 10 \
        --max-new-tokens 1024 --draft-k 5 --loopcd-alpha 0.5 --output-json results/megazord_bench.json

    # fp32 CPU parity self-test (tiny random model, no download, exit 0 == selfspec lossless):
    python scripts/megazord_loop_infer_bench.py --tiny-cpu-test

Only writes the ``--output-json`` file; model/problems/eval are read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

from lib.custom_bench import build_custom_suite  # noqa: E402
from lib.dory import DORY_HF_REPO, DoryLoopCache, load_dory  # noqa: E402
from lib.evals import LCB_SYSTEM_MESSAGE  # noqa: E402
from lib.gen import THINK_OPEN, format_chat_prompt, split_cot_and_answer  # noqa: E402
from lib.sandbox import check_solution  # noqa: E402

MODES = ("baseline", "loopcd", "selfspec")


# --------------------------------------------------------------------------- small helpers
@dataclass
class Sample:
    """Per-problem, per-mode measurement."""

    task_id: str
    tier: str
    family: str
    mode: str
    n_tokens: int = 0
    wall_s: float = 0.0
    decode_s: float = 0.0
    n_target_fwd: int = 0
    n_draft_fwd: int = 0
    n_drafts: int = 0
    n_accepted: int = 0
    n_verify_steps: int = 0
    n_rejects: int = 0
    passed: bool = False
    # bf16 batched verify vs 1-token forward can differ numerically, so a hard boolean is wrong.
    n_tokens_match: int | None = None
    token_match_rate: float | None = None
    first_divergence_idx: int | None = None
    token_ids: list[int] = field(default_factory=list, repr=False)

    def as_dict(self, with_tokens: bool = False) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "token_ids"}
        if with_tokens:
            d["token_ids"] = self.token_ids
        return d


def _argmax(logits: Any) -> int:
    """Greedy next token (all three modes are greedy so the comparison is exact/lossless)."""
    import torch

    return int(torch.argmax(logits).item())


def _tok(t: int, device: Any) -> Any:
    import torch

    return torch.tensor([[int(t)]], dtype=torch.long, device=device)


def _sync(device: Any) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _eos_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for src in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(int(src))
        elif isinstance(src, (list, tuple)):
            ids.update(int(x) for x in src)
    return ids


def _truncate_cache(cache: Any, keep_len: int) -> None:
    """Roll a DoryLoopCache back to ``keep_len`` committed positions (per-loop slots)."""
    if keep_len < 0:
        raise ValueError(f"keep_len must be >= 0, got {keep_len}")
    for key, (k, v) in list(cache._store.items()):
        if k.shape[2] > keep_len:
            cache._store[key] = (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
    cache.seen_tokens = keep_len


# --------------------------------------------------------------------------- mode 1: baseline
def gen_baseline(
    model: Any,
    prompt_ids: Any,
    max_new_tokens: int,
    eos_ids: set[int],
    device: Any,
) -> tuple[list[int], float, float, int, int]:
    """Greedy L2: one ``n_loops=2`` forward per generated token."""
    import torch

    cache = DoryLoopCache(mode="per_loop")
    with torch.no_grad():
        _sync(device)
        t0 = time.perf_counter()
        out = model(
            input_ids=prompt_ids.unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
            n_loops=2,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        _sync(device)
        t_prefill = time.perf_counter()

        generated: list[int] = []
        for _ in range(int(max_new_tokens)):
            nxt = _argmax(logits)
            if nxt in eos_ids:
                break
            generated.append(nxt)
            if len(generated) >= int(max_new_tokens):
                break
            out = model(
                input_ids=_tok(nxt, device),
                past_key_values=cache,
                use_cache=True,
                n_loops=2,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
        _sync(device)
        t_end = time.perf_counter()

    n_fwd = 1 + max(0, len(generated) - 1)
    return generated, t_end - t0, t_end - t_prefill, n_fwd, 0


# --------------------------------------------------------------------------- mode 2: loopcd
def gen_loopcd(
    model: Any,
    prompt_ids: Any,
    max_new_tokens: int,
    eos_ids: set[int],
    device: Any,
    alpha: float,
) -> tuple[list[int], float, float, int, int]:
    """Contrastive decoding: two caches, two forwards per step, combined logits."""
    import torch

    cache_l1 = DoryLoopCache(mode="per_loop")
    cache_l2 = DoryLoopCache(mode="per_loop")
    with torch.no_grad():
        _sync(device)
        t0 = time.perf_counter()
        ids0 = prompt_ids.unsqueeze(0)
        o1 = model(input_ids=ids0, past_key_values=cache_l1, use_cache=True, n_loops=1)
        o2 = model(input_ids=ids0, past_key_values=cache_l2, use_cache=True, n_loops=2)
        cache_l1, cache_l2 = o1.past_key_values, o2.past_key_values
        l1 = o1.logits[:, -1, :].float()
        l2 = o2.logits[:, -1, :].float()
        _sync(device)
        t_prefill = time.perf_counter()

        generated: list[int] = []
        for _ in range(int(max_new_tokens)):
            # logits = L2 + alpha * (L2 - L1)  == (1+alpha)*L2 - alpha*L1  (zero training)
            combined = l2 + float(alpha) * (l2 - l1)
            nxt = _argmax(combined)
            if nxt in eos_ids:
                break
            generated.append(nxt)
            if len(generated) >= int(max_new_tokens):
                break
            step = _tok(nxt, device)
            o1 = model(input_ids=step, past_key_values=cache_l1, use_cache=True, n_loops=1)
            o2 = model(input_ids=step, past_key_values=cache_l2, use_cache=True, n_loops=2)
            cache_l1, cache_l2 = o1.past_key_values, o2.past_key_values
            l1 = o1.logits[:, -1, :].float()
            l2 = o2.logits[:, -1, :].float()
        _sync(device)
        t_end = time.perf_counter()

    n_fwd = 2 * (1 + max(0, len(generated) - 1))
    return generated, t_end - t0, t_end - t_prefill, n_fwd, n_fwd // 2


# --------------------------------------------------------------------------- mode 3: selfspec
def gen_selfspec(
    model: Any,
    prompt_ids: Any,
    max_new_tokens: int,
    draft_k: int,
    eos_ids: set[int],
    device: Any,
) -> tuple[list[int], float, float, int, int, dict[str, int]]:
    """Zero-training speculative decoding: L1 drafts K, L2 verifies K in one pass.

    Invariant at the start of a cycle: both caches contain exactly the committed prefix,
    ``p_next`` / ``q_next`` are target/draft distributions for the next position.
    Greedy verification: accept draft d_j iff d_j == argmax(p_j). On the first rejection,
    emit the target argmax and re-seed both caches with a single forward on that token
    (exact: the following distribution is conditioned on what was actually emitted).
    If all K drafts are accepted, the L2 bonus logits already give p_next for the next
    cycle, so no extra target forward is needed. EOS is never appended (same as
    ``gen_baseline`` / ``gen_loopcd``), so the three modes stay token-for-token comparable.
    """
    import torch

    K = max(1, int(draft_k))
    prompt_len = int(prompt_ids.shape[0])
    cache_l1 = DoryLoopCache(mode="per_loop")
    cache_l2 = DoryLoopCache(mode="per_loop")
    n_target_fwd = 0
    n_draft_fwd = 0
    stats = {"n_drafts": 0, "n_accepted": 0, "n_verify_steps": 0, "n_rejects": 0}

    with torch.no_grad():
        _sync(device)
        t0 = time.perf_counter()
        ids0 = prompt_ids.unsqueeze(0)
        o1 = model(input_ids=ids0, past_key_values=cache_l1, use_cache=True, n_loops=1)
        cache_l1 = o1.past_key_values
        q_next = o1.logits[:, -1, :].float()
        o2 = model(input_ids=ids0, past_key_values=cache_l2, use_cache=True, n_loops=2)
        cache_l2 = o2.past_key_values
        p_next = o2.logits[:, -1, :].float()
        n_draft_fwd += 1
        n_target_fwd += 1
        _sync(device)
        t_prefill = time.perf_counter()

        generated: list[int] = []
        while len(generated) < int(max_new_tokens):
            k = min(K, int(max_new_tokens) - len(generated))
            start_len = len(generated)

            # --- draft: k L1 forwards, d_j = argmax(q_j); q_after[j] = q after d_j -----
            drafts: list[int] = []
            q_after: list[Any] = []
            q = q_next
            for _ in range(k):
                d = _argmax(q)
                drafts.append(d)
                stats["n_drafts"] += 1
                o = model(
                    input_ids=_tok(d, device),
                    past_key_values=cache_l1,
                    use_cache=True,
                    n_loops=1,
                )
                cache_l1 = o.past_key_values
                q = o.logits[:, -1, :].float()
                q_after.append(q)
                n_draft_fwd += 1
            q_next_all = q  # distribution after the last draft (used when all accepted)

            # --- verify: ONE L2 forward over all k drafts --------------------------------
            drafts_t = torch.tensor([drafts], dtype=torch.long, device=device)
            o = model(
                input_ids=drafts_t,
                past_key_values=cache_l2,
                use_cache=True,
                n_loops=2,
            )
            cache_l2 = o.past_key_values
            vlogits = o.logits.float()  # [1, k, V]; vlogits[:, j, :] predicts after d_j
            n_target_fwd += 1
            stats["n_verify_steps"] += 1

            # --- greedy accept / reject -------------------------------------------------
            p = p_next
            rejected = False
            replacement = -1
            stop = False
            for j, d in enumerate(drafts):
                if _argmax(p) == d:
                    if d in eos_ids:  # EOS is never appended (parity with gen_baseline)
                        stop = True
                        break
                    generated.append(d)
                    stats["n_accepted"] += 1
                    p = vlogits[:, j, :]
                    q_next = q_after[j]
                    if len(generated) >= int(max_new_tokens):
                        stop = True
                        break
                else:
                    replacement = _argmax(p)
                    if replacement in eos_ids:  # EOS is never appended (parity with gen_baseline)
                        stop = True
                        break
                    stats["n_rejects"] += 1
                    generated.append(replacement)
                    rejected = True
                    break

            commit_len = prompt_len + len(generated)
            if stop:
                # Generation finished; caches are no longer needed.
                break

            if rejected:
                # Drop uncommitted drafts from both caches, then re-seed with the token
                # actually emitted (this is what makes greedy verification lossless).
                _truncate_cache(cache_l1, commit_len - 1)
                _truncate_cache(cache_l2, commit_len - 1)
                r = _tok(replacement, device)
                o1 = model(input_ids=r, past_key_values=cache_l1, use_cache=True, n_loops=1)
                cache_l1 = o1.past_key_values
                q_next = o1.logits[:, -1, :].float()
                o2 = model(input_ids=r, past_key_values=cache_l2, use_cache=True, n_loops=2)
                cache_l2 = o2.past_key_values
                p_next = o2.logits[:, -1, :].float()
                n_draft_fwd += 1
                n_target_fwd += 1
            else:
                # All k drafts accepted. The last row of vlogits is the verified distribution
                # for the next position, so it must become p_next (otherwise the next cycle
                # verifies against a stale distribution and desynchronises from baseline).
                p_next = p
                q_next = q_next_all
                _truncate_cache(cache_l1, commit_len)
                _truncate_cache(cache_l2, commit_len)

            if len(generated) == start_len:  # defensive: no progress -> avoid infinite loop
                break

        _sync(device)
        t_end = time.perf_counter()

    return (
        generated,
        t_end - t0,
        t_end - t_prefill,
        n_target_fwd,
        n_draft_fwd,
        stats,
    )


# --------------------------------------------------------------------------- eval + aggregate
def _format_prompt(tokenizer: Any, raw: str, system_prompt: str | None = None) -> str:
    try:
        return format_chat_prompt(
            tokenizer, raw, system_prompt=system_prompt, enable_thinking=True
        )
    except TypeError:
        # Chat template without enable_thinking support: force the CoT opening tag.
        body = f"{system_prompt}\n\n{raw}" if system_prompt else raw
        return body.rstrip() + "\n" + THINK_OPEN + "\n"


def _encode_prompt(tokenizer: Any, prompt: str, device: Any) -> Any:
    """Tokenize the chat-templated prompt without duplicating BOS.

    The chat template already emits the BOS token, so tokenizing with the default
    ``add_special_tokens=True`` would prepend a second one (parity with
    ``f1b_sft_lora_colab.py`` and ``lib/gen.py``, which encode with
    ``add_special_tokens=False``). Only let the tokenizer add BOS when the rendered
    prompt genuinely does not start with it (template without BOS support).
    """
    bos = getattr(tokenizer, "bos_token", None)
    starts_with_bos = bool(bos) and prompt.lstrip().startswith(str(bos))
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=not starts_with_bos)
    return enc["input_ids"][0].to(device)


def _resolve_system_prompt(value: str | None, problem: dict[str, Any] | None = None) -> str | None:
    """Per-problem override, else ``--system-prompt`` ('lcb' -> LCB_SYSTEM_MESSAGE, 'none' -> None)."""
    if problem and problem.get("system_prompt"):
        return str(problem["system_prompt"])
    if value is None or str(value).strip().lower() in ("", "none", "off"):
        return None
    if str(value).strip().lower() == "lcb":
        return LCB_SYSTEM_MESSAGE
    return str(value)


def _evaluate(tokens: list[int], tokenizer: Any, problem: dict[str, Any]) -> bool:
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    _cot, answer = split_cot_and_answer(text, prompt_ended_with_think=False)
    if not answer.strip():
        return False
    sb = check_solution(
        answer,
        test_code=problem.get("test_code"),
        entry_point=problem.get("entry_point"),
        **problem.get("sandbox_kwargs", {}),
    )
    return bool(sb.passed)


def _aggregate(samples: list[Sample]) -> dict[str, Any]:
    n = max(1, len(samples))
    tokens = sum(int(s.n_tokens) for s in samples)
    wall = sum(s.wall_s for s in samples)
    decode = sum(s.decode_s for s in samples)
    drafted = sum(s.n_drafts for s in samples)
    accepted = sum(s.n_accepted for s in samples)
    verifies = sum(s.n_verify_steps for s in samples)
    out: dict[str, Any] = {
        "problems": len(samples),
        "tokens_generated": tokens,
        "wall_s": round(wall, 4),
        "decode_s": round(decode, 4),
        "latency_s_mean": round(wall / n, 4),
        "e2e_tok_per_s": round(tokens / wall, 2) if wall > 0 else None,
        "decode_tok_per_s": round(tokens / decode, 2) if decode > 0 else None,
        "pass1": round(sum(float(s.passed) for s in samples) / n, 4),
        "n_target_forward": sum(s.n_target_fwd for s in samples),
        "n_draft_forward": sum(s.n_draft_fwd for s in samples),
        "acceptance_rate": round(accepted / drafted, 4) if drafted else None,
        "accepted_tokens_per_verify_step": round(accepted / verifies, 4) if verifies else None,
        "n_drafts": drafted,
        "n_accepted": accepted,
        "n_verify_steps": verifies,
        "n_rejects": sum(s.n_rejects for s in samples),
    }
    rates = [s.token_match_rate for s in samples if s.token_match_rate is not None]
    if rates:
        out["mean_token_match_rate_vs_baseline"] = round(sum(rates) / len(rates), 4)
        out["exact_match_problems"] = sum(1 for r in rates if r >= 1.0)
        out["n_tokens_match_baseline"] = sum(
            int(s.n_tokens_match or 0) for s in samples if s.n_tokens_match is not None
        )
    return out


# --------------------------------------------------------------------------- tiny CPU self-test
def _match_stats(generated: list[int], baseline: list[int]) -> tuple[int, float | None, int | None]:
    """(exact token matches, match rate, first divergence index) vs the baseline sequence.

    A length mismatch is itself a divergence at ``min(len(...))`` so truncation/EOS drift can
    never hide behind an otherwise 100% prefix.
    """
    n_match = sum(1 for a, b in zip(generated, baseline) if a == b)
    denom = max(len(generated), len(baseline))
    rate = round(n_match / denom, 4) if denom else None
    first = next((i for i, (a, b) in enumerate(zip(generated, baseline)) if a != b), None)
    if first is None and len(generated) != len(baseline):
        first = min(len(generated), len(baseline))
    return n_match, rate, first


def tiny_cpu_test(
    max_new_tokens: int = 16,
    draft_k: int = 4,
    loopcd_alpha: float = 0.5,
) -> int:
    """fp32 CPU smoke test: tiny random ``DoryForCausalLM``, selfspec must equal baseline exactly.

    In fp32 a batched verify over k draft tokens is numerically identical to k single-token
    forwards, so ``gen_selfspec`` is expected to reproduce ``gen_baseline`` token-for-token.
    Runs with EOS disabled (full budget) and with the config EOS (early-stop path).
    """
    import torch
    from lib.dory import DoryConfig, DoryForCausalLM

    torch.manual_seed(0)
    cfg = DoryConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=6,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_input_layers=2,
        n_recurrent_layers=2,
        n_output_layers=2,
        n_recurrent_loops=2,
        tie_word_embeddings=False,
    )
    model = DoryForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    device = torch.device("cpu")
    config_eos = _eos_ids(model, None) or {int(getattr(cfg, "eos_token_id", 2))}
    prompt_ids = torch.tensor([5, 17, 33, 64, 91], dtype=torch.long)
    print(
        f"[tiny] DoryForCausalLM fp32 CPU hidden=64 layers=2+2+2 vocab=256"
        f" max_new_tokens={max_new_tokens} draft_k={draft_k} eos={sorted(config_eos)}"
    )

    failures: list[str] = []
    for label, eos_ids in (("eos=off", set()), ("eos=config", config_eos)):
        base, *_ = gen_baseline(model, prompt_ids, max_new_tokens, eos_ids, device)
        cd, *_ = gen_loopcd(model, prompt_ids, max_new_tokens, eos_ids, device, loopcd_alpha)
        spec, *_, stats = gen_selfspec(
            model, prompt_ids, max_new_tokens, draft_k, eos_ids, device
        )
        n_match, rate, first = _match_stats(spec, base)
        exact = spec == base
        print(
            f"[tiny] {label}: baseline={len(base)} loopcd={len(cd)} selfspec={len(spec)}"
            f" match={n_match}/{max(len(spec), len(base))} rate={rate} first_div={first}"
            f" accept={stats['n_accepted']}/{stats['n_drafts']} -> {'OK' if exact else 'MISMATCH'}"
        )
        if not exact:
            failures.append(f"{label}: selfspec != baseline (first divergence at index {first})")

    if failures:
        for f in failures:
            print(f"[tiny] FAIL: {f}")
        return 1
    print(f"[tiny] PASS: gen_selfspec == gen_baseline token-for-token (fp32 CPU, k={draft_k})")
    return 0


# --------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DORY_HF_REPO, help="HF repo/path of Dory 1.0 4B")
    p.add_argument("--n-problems", type=int, default=10, help="first N custom_quick problems")
    p.add_argument("--max-new-tokens", type=int, default=1024, help="generation budget per problem")
    p.add_argument("--draft-k", type=int, default=5, help="selfspec: draft tokens per verify step")
    p.add_argument("--loopcd-alpha", type=float, default=0.5, help="LoopCD contrastive weight")
    p.add_argument(
        "--system-prompt",
        default="lcb",
        help="system prompt: 'lcb' (default, lib/evals.py LCB_SYSTEM_MESSAGE), 'none', or literal text",
    )
    p.add_argument(
        "--tiny-cpu-test",
        action="store_true",
        help="fp32 CPU parity self-test on a tiny random model (ignores --model; caps tokens at 32)",
    )
    p.add_argument("--mode", choices=("all", *MODES), default="all")
    p.add_argument("--output-json", default=None, help="optional path for the full JSON report")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    if args.tiny_cpu_test:
        return tiny_cpu_test(
            max_new_tokens=min(max(1, int(args.max_new_tokens)), 32),
            draft_k=int(args.draft_k),
            loopcd_alpha=float(args.loopcd_alpha),
        )

    modes = list(MODES) if args.mode == "all" else [args.mode]
    # selfspec needs a measured baseline to report the real speedup.
    if "selfspec" in modes and "baseline" not in modes:
        modes.insert(0, "baseline")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[megazord] model={args.model} device={device} dtype={dtype} modes={modes}")

    try:
        model, tokenizer = load_dory(
            args.model,
            n_loops=2,
            kv_cache_mode="per_loop",
            torch_dtype=dtype,
            device_map="auto",
        )
    except Exception as exc:  # Colab without accelerate / device_map support
        print(f"[megazord] device_map='auto' failed ({exc}); retrying on {device}")
        model, tokenizer = load_dory(
            args.model,
            n_loops=2,
            kv_cache_mode="per_loop",
            torch_dtype=dtype,
            device_map=None,
        )
        model.to(device)
    model.eval()
    eos_ids = _eos_ids(model, tokenizer)

    problems = build_custom_suite("quick")[: max(0, int(args.n_problems))]
    if not problems:
        raise SystemExit("--n-problems must be >= 1")

    samples: dict[str, list[Sample]] = {m: [] for m in modes}
    for p_idx, problem in enumerate(problems):
        system_prompt = _resolve_system_prompt(args.system_prompt, problem)
        prompt = _format_prompt(tokenizer, str(problem["prompt"]), system_prompt)
        prompt_ids = _encode_prompt(tokenizer, prompt, device)
        print(f"[{p_idx + 1}/{len(problems)}] {problem['task_id']}  (prompt {prompt_ids.shape[0]} tok)")

        gens: dict[str, list[int]] = {}
        for mode in modes:
            if mode == "baseline":
                toks, wall, dec, nf, nd = gen_baseline(
                    model, prompt_ids, args.max_new_tokens, eos_ids, device
                )
                extra = {}
            elif mode == "loopcd":
                toks, wall, dec, nf, nd = gen_loopcd(
                    model, prompt_ids, args.max_new_tokens, eos_ids, device, args.loopcd_alpha
                )
                extra = {}
            else:
                toks, wall, dec, nf, nd, extra = gen_selfspec(
                    model, prompt_ids, args.max_new_tokens, args.draft_k, eos_ids, device
                )
            gens[mode] = toks
            samples[mode].append(
                Sample(
                    task_id=str(problem["task_id"]),
                    tier=str(problem.get("tier", "")),
                    family=str(problem.get("family", "")),
                    mode=mode,
                    n_tokens=len(toks),
                    wall_s=wall,
                    decode_s=dec,
                    n_target_fwd=nf,
                    n_draft_fwd=nd,
                    passed=_evaluate(toks, tokenizer, problem),
                    token_ids=toks,
                    **extra,
                )
            )

        if "baseline" in gens:
            for mode in ("loopcd", "selfspec"):
                if mode in gens and samples[mode]:
                    s = samples[mode][-1]
                    n_match, rate, first = _match_stats(s.token_ids, gens["baseline"])
                    s.n_tokens_match = n_match
                    s.token_match_rate = rate
                    s.first_divergence_idx = first
        del gens

    aggregate = {m: _aggregate(samples[m]) for m in modes}
    base_e2e = aggregate.get("baseline", {}).get("e2e_tok_per_s")
    base_dec = aggregate.get("baseline", {}).get("decode_tok_per_s")
    for mode in modes:
        if mode == "baseline" or not base_e2e:
            continue
        e2e = aggregate[mode].get("e2e_tok_per_s")
        dec = aggregate[mode].get("decode_tok_per_s")
        aggregate[mode]["speedup_e2e_vs_baseline"] = round(e2e / base_e2e, 3) if e2e else None
        aggregate[mode]["speedup_decode_vs_baseline"] = round(dec / base_dec, 3) if dec and base_dec else None

    report = {
        "config": {
            "model": args.model,
            "n_problems": len(problems),
            "max_new_tokens": args.max_new_tokens,
            "draft_k": args.draft_k,
            "loopcd_alpha": args.loopcd_alpha,
            "modes": modes,
            "device": str(device),
            "dtype": str(dtype),
            "decoding": "greedy (all modes, lossless selfspec verification)",
            "system_prompt": args.system_prompt,
            "prompt_encoding": "chat template + add_special_tokens=False (BOS comes from the template)",
            "kv_cache_mode": "per_loop",
        },
        "aggregate": aggregate,
        "problems": {m: [s.as_dict() for s in samples[m]] for m in modes},
    }

    print("\n=== Megazord looped-inference benchmark ===")
    for mode in modes:
        a = aggregate[mode]
        extra = ""
        if "speedup_e2e_vs_baseline" in a:
            extra = f"  e2e_speedup={a['speedup_e2e_vs_baseline']}x  decode_speedup={a['speedup_decode_vs_baseline']}x"
        if a.get("acceptance_rate") is not None:
            extra += (
                f"  accept={a['acceptance_rate']}  tok/verify={a['accepted_tokens_per_verify_step']}"
            )
        if "mean_token_match_rate_vs_baseline" in a:
            extra += (
                f"  match_vs_base={a['mean_token_match_rate_vs_baseline']}"
                f"  exact={a['exact_match_problems']}/{a['problems']}"
            )
        print(
            f"{mode:9s}  e2e_tok/s={a['e2e_tok_per_s']:>9}  decode_tok/s={a['decode_tok_per_s']:>9}"
            f"  wall={a['wall_s']:>8.2f}s  tokens={a['tokens_generated']:>6d}"
            f"  pass@1={a['pass1']:.3f}{extra}"
        )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[megazord] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
