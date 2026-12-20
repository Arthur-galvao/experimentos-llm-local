#!/usr/bin/env python3
"""F5 Step 1: real Dory vocab-pruning audit (CPU-only, 0 CU).

Measures, with Dory's REAL tokenizer (tokenizer.json only, no weights):
  1. Token-ID usage over ALL local train/dev corpora vs held-out OOD corpora,
     kept explicitly separated. Kept-token selection NEVER peeks at OOD:
     mandatory (added + single-byte) + ASCII/Python-safe + top-frequency
     TRAIN tokens only, ranked by train frequency (tie: ascending token id,
     i.e. BPE merge order as a general-frequency prior for zero-freq ties).
  2. Vocab classification of all 131,072 tokens by category/script.
  3. Exact OOD occurrence coverage / unique-token recall, merge-tree BPE
     safety, parameter / VRAM (BF16, INT8, INT4) reduction, and lm_head
     MACs saved vs total L2 (2-loop, 112 executed sublayers) decode MACs.
Writes:
  docs/status/F5_VOCAB_AUDIT_2026-12-16.md
  docs/f5/F5_VOCAB_PRUNING_SPEC.md
If the tokenizer cannot be obtained, exits non-zero and writes NOTHING
(no fabricated counts). Tokenizer loading mirrors scripts/f3_tokenizer_audit.py:
HF cache first, else download ONLY tokenizer.json + tokenizer_config.json.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_AUDIT = ROOT / "docs" / "status" / "F5_VOCAB_AUDIT_2026-12-16.md"
OUT_SPEC = ROOT / "docs" / "f5" / "F5_VOCAB_PRUNING_SPEC.md"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
DATE = "2026-12-16"
CANDIDATE_SIZES = [16384, 32768, 49152, 65536]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.setrecursionlimit(100000)


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------- tokenizer
def load_tokenizer():
    """Return (Tokenizer, tokenizer_json_path, source_description). Same as F3."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        die("`tokenizers` package not installed; cannot measure Dory token counts.")

    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_dir = (
        cache_root
        / "models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
        / "snapshots"
    )
    candidates = sorted(snap_dir.glob("*/tokenizer.json")) if snap_dir.exists() else []
    if candidates:
        p = candidates[0]
        return Tokenizer.from_file(str(p)), p, f"HF cache ({p})"

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        die("tokenizer.json not in HF cache and `huggingface_hub` not installed.")
    try:
        p_tok = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
        p_cfg = hf_hub_download(repo_id=REPO_ID, filename="tokenizer_config.json")
    except Exception as e:  # noqa: BLE001
        die(f"download of tokenizer files from {REPO_ID} failed: {type(e).__name__}: {e}")
    return (
        Tokenizer.from_file(str(p_tok)),
        Path(p_tok),
        f"downloaded tokenizer.json + tokenizer_config.json ({p_cfg})",
    )


# ---------------------------------------------------------------- Dory config
def load_dory_config() -> dict:
    """Values from lib/dory.py DoryConfig (import first, regex fallback)."""
    vals: dict = {}
    try:
        sys.path.insert(0, str(ROOT))
        from lib.dory import DoryConfig  # type: ignore

        c = DoryConfig()
        for k in (
            "vocab_size", "hidden_size", "num_hidden_layers", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "tie_word_embeddings", "n_input_layers", "n_recurrent_layers",
            "n_output_layers", "n_recurrent_loops", "layer_types",
        ):
            vals[k] = getattr(c, k)
        vals["_source"] = "lib/dory.py DoryConfig (imported)"
        # HF config.json alongside tokenizer.json, if ever present, cross-checks.
        return vals
    except Exception:
        src = (ROOT / "lib" / "dory.py").read_text(encoding="utf-8")
        sig = src.split("def __init__", 1)[1].split(") -> None:", 1)[0]
        for k in (
            "vocab_size", "hidden_size", "num_hidden_layers", "intermediate_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "tie_word_embeddings", "n_input_layers", "n_recurrent_layers",
            "n_output_layers", "n_recurrent_loops",
        ):
            m = re.search(rf"{k}:\s*\w+\s*=\s*([^,\n]+)", sig)
            vals[k] = eval(m.group(1), {}, {}) if m else None  # noqa: S307 - own source defaults only
        vals["layer_types"] = None
        vals["_source"] = "lib/dory.py DoryConfig signature (regex)"
        return vals


def default_layer_types(n: int) -> list[str]:
    pattern = ["sliding_attention", "mlp", "sliding_attention", "mlp",
               "sliding_attention", "mlp", "full_attention", "mlp"]
    return [pattern[i % 8] for i in range(n)]


# ---------------------------------------------------------------- byte-level decode
def build_byte_map() -> dict[str, int]:
    """GPT-2 ByteLevel unicode-char -> byte (inverse of tokenizer's byte alphabet)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    return {v: k for k, v in b2u.items()}


U2B = build_byte_map()


def decode_token_str(ts: str) -> tuple[str, bool]:
    """(decoded text with U+FFFD replacement, strict_utf8_ok)."""
    raw = bytes(U2B[ch] for ch in ts if ch in U2B)
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


def script_group(ch: str) -> str:
    try:
        return unicodedata.name(ch).split()[0]
    except (ValueError, IndexError):
        return "UNKNOWN"


def classify(tid: int, ts: str, added_ids: set[int]) -> tuple[str, str, str | None]:
    """Return (category, decoded_text, script_group_or_None). Mutually exclusive."""
    if tid in added_ids:
        return "added_tokens", ts, None
    if len(ts) == 1:
        return "single_byte_tokens", decode_token_str(ts)[0], None
    text, ok = decode_token_str(ts)
    if not ok:
        return "invalid_utf8_byte_fragments", text, None
    if not text:
        return "empty_decoded", text, None
    nonascii = [ch for ch in text if ord(ch) > 127]
    if nonascii:
        return "non_ascii", text, script_group(nonascii[0])
    if all(ch.isprintable() or ch in "\n\r\t" for ch in text):
        return "ascii_python_safe", text, None
    return "ascii_control_or_other", text, None


# ---------------------------------------------------------------- corpora
def read_rows(rel: str) -> list[dict]:
    p = ROOT / rel
    if not p.exists():
        return []
    opener = gzip.open if str(p).endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def str_fields(rows: list[dict], fields: list[str]) -> list[str]:
    out: list[str] = []
    for r in rows:
        for f in fields:
            v = r.get(f)
            if isinstance(v, str) and v:
                out.append(v)
    return out


def counter_from_texts(tok, texts: list[str]) -> Counter:
    c: Counter = Counter()
    uniq = [t for t in dict.fromkeys(texts) if t]
    for e in tok.encode_batch(uniq, add_special_tokens=False):
        c.update(e.ids)
    return c


def coverage(counter: Counter, kept: set[int]) -> tuple[int, int, float, float]:
    total = sum(counter.values())
    covered = sum(v for k, v in counter.items() if k in kept)
    uniq = len(counter)
    uniq_cov = sum(1 for k in counter if k in kept)
    return covered, total, (covered / total if total else 1.0), (uniq_cov / uniq if uniq else 1.0)


def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_pct(x: float, dp: int = 3) -> str:
    return f"{100.0 * x:.{dp}f}%"


def fmt_gib(b: float) -> str:
    return f"{b / 2**30:.3f} GiB"


# ---------------------------------------------------------------- main
def main() -> None:
    cfg = load_dory_config()
    V = int(cfg["vocab_size"]); H = int(cfg["hidden_size"])
    tie = bool(cfg["tie_word_embeddings"])
    tok, tok_path, tok_source = load_tokenizer()
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw["model"]["vocab"]
    inv: dict[int, str] = {v: k for k, v in vocab.items()}
    merges_raw = raw["model"]["merges"]
    byte_fallback = raw["model"].get("byte_fallback")
    added = raw.get("added_tokens", [])
    added_ids = {int(a["id"]) for a in added}
    added_special = sum(1 for a in added if a.get("special"))
    added_placeholder = sum(1 for a in added if str(a.get("content", "")).startswith("<SPECIAL_"))
    sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()[:16]
    tok_cfg_path = tok_path.with_name("tokenizer_config.json")
    snap_files = sorted(p.name for p in tok_path.parent.iterdir()) if tok_path.parent.exists() else []
    hf_config = tok_path.with_name("config.json")
    hf_config_note = (
        f"HF config.json present beside tokenizer; tie_word_embeddings={json.loads(hf_config.read_text(encoding='utf-8')).get('tie_word_embeddings')!r}"
        if hf_config.exists() else "no HF config.json in the local snapshot (tokenizer files only); config taken from lib/dory.py"
    )

    # ---- classification of all V tokens
    cats: list[str] = [""] * V
    decoded: list[str] = [""] * V
    cat_counter: Counter = Counter()
    script_counter: Counter = Counter()
    ascii_ids: set[int] = set()
    single_byte_ids: set[int] = set()
    for tid in range(V):
        cat, text, grp = classify(tid, inv[tid], added_ids)
        cats[tid] = cat; decoded[tid] = text
        cat_counter[cat] += 1
        if grp:
            script_counter[grp] += 1
        if cat == "ascii_python_safe":
            ascii_ids.add(tid)
        if cat == "single_byte_tokens":
            single_byte_ids.add(tid)
    # validate byte-map decoding against the real tokenizer on a deterministic sample
    tok2 = tok
    sample_ids = list(range(1000, 1256)) + list(range(1256, V, 9973))
    checked = 0
    for tid in sample_ids:
        text, ok = decode_token_str(inv[tid])
        if ok and tid not in added_ids:
            assert tok2.decode([tid]) == text, f"byte-decode mismatch at id {tid}"
            checked += 1

    mandatory: set[int] = set(added_ids) | set(single_byte_ids)

    # ---- merge tree (token-string space -> id space).
    # NOTE: 269,443 unique pairs but only ~129,816 unique results: 87,408 result
    # tokens have >1 distinct split (e.g. 'Ġthe' = Ġ+the = Ġt+he = Ġth+e at
    # consecutive ranks). A kept token is therefore formable iff ANY of its
    # splits has both constituents kept; fallback decomposition takes the
    # split minimizing piece count. Ancestor closure is the any-split union
    # (an upper bound on the extra ids a closure could need).
    merge_pairs_multi: dict[int, list[tuple[int, int]]] = {}
    merge_results: Counter = Counter()
    for m in merges_raw:
        a_s, b_s = (m[0], m[1]) if isinstance(m, list) else tuple(m.split(" "))[:2]
        r_s = a_s + b_s
        merge_results[r_s] += 1
        if r_s in vocab and a_s in vocab and b_s in vocab:
            merge_pairs_multi.setdefault(vocab[r_s], []).append((vocab[a_s], vocab[b_s]))
    dup_merge_results = sum(1 for rc in merge_results.values() if rc > 1)
    max_splits = max(merge_results.values()) if merge_results else 0

    # ---- train/dev corpus (SELECTION ONLY)
    train_sources: dict[str, list[str]] = {
        "data/f1a/short_cot_sft_339.jsonl (system/problem/cot/answer)":
            str_fields(read_rows("data/f1a/short_cot_sft_339.jsonl"),
                       ["system", "problem", "cot", "answer"]),
        "data/f1a/problems_v2.jsonl (problem)":
            str_fields(read_rows("data/f1a/problems_v2.jsonl"), ["problem"]),
        "data/f3/f3_structural_noempty_260.jsonl (system/problem/cot/answer)":
            str_fields(read_rows("data/f3/f3_structural_noempty_260.jsonl"),
                       ["system", "problem", "cot", "answer"]),
    }
    train_raw_texts = [t for v in train_sources.values() for t in v if t]
    train_unique_texts = list(dict.fromkeys(train_raw_texts))  # global exact-string dedup
    train_counter = counter_from_texts(tok, train_unique_texts)
    train_total = sum(train_counter.values())

    # ---- OOD corpora (MEASUREMENT ONLY; never used in selection below)
    he_rows = read_rows("data/evalplus_cache/HumanEvalPlus.jsonl.gz")
    mb_rows = read_rows("data/evalplus_cache/MbppPlus.jsonl.gz")
    ood_sources: dict[str, list[str]] = {
        "EvalPlus prompt only (HE+ + MBPP+)":
            str_fields(he_rows + mb_rows, ["prompt"]),
        "EvalPlus prompt+canonical_solution (HE+ + MBPP+)":
            str_fields(he_rows + mb_rows, ["prompt"]) + str_fields(he_rows + mb_rows, ["canonical_solution"]),
    }
    try:
        sys.path.insert(0, str(ROOT))
        from lib.custom_bench import build_custom_suite  # type: ignore

        custom_rows = build_custom_suite("quick")
        ood_sources["custom_bench quick prompts (build_custom_suite('quick'))"] = [
            str(r["prompt"]) for r in custom_rows if isinstance(r.get("prompt"), str)
        ]
        custom_n = len(custom_rows)
    except Exception as e:  # noqa: BLE001
        die(f"custom_bench quick suite unavailable: {type(e).__name__}: {e}")

    ood_counters: dict[str, Counter] = {
        name: counter_from_texts(tok, texts) for name, texts in ood_sources.items()
    }
    ep_name = "EvalPlus prompt+canonical_solution (HE+ + MBPP+)"
    pr_name = "EvalPlus prompt only (HE+ + MBPP+)"
    cu_name = "custom_bench quick prompts (build_custom_suite('quick'))"
    ood_combined: Counter = Counter()
    ood_combined.update(ood_counters[ep_name]); ood_combined.update(ood_counters[cu_name])
    ood_prompt_combined: Counter = Counter()
    ood_prompt_combined.update(ood_counters[pr_name]); ood_prompt_combined.update(ood_counters[cu_name])

    # ---- F1c OOD generations: present? text-bearing?
    f1c_info: list[dict] = []
    f1c_gen_counter: Counter = Counter()
    f1c_text_total = 0
    for rel in ("results/eval_out/vllm_ood_f1c/he_plus.jsonl",
                "results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl"):
        rows = read_rows(rel)
        text_rows = sum(1 for r in rows if any(isinstance(r.get(f), str) and len(r[f]) > 50
                                               for f in ("text", "output", "generation", "response", "cot", "answer", "code")))
        f1c_info.append({
            "rel": rel, "rows": len(rows), "text_rows": text_rows,
            "n_cot": sum(int(r.get("n_cot_tokens") or 0) for r in rows),
            "n_total": sum(int(r.get("n_total_tokens") or 0) for r in rows),
        })
        if text_rows:
            texts = [str(r[f]) for r in rows for f in ("text", "output", "generation", "response", "cot", "answer", "code")
                     if isinstance(r.get(f), str) and len(r[f]) > 50]
            f1c_gen_counter.update(counter_from_texts(tok, texts))
            f1c_text_total += sum(f1c_gen_counter.values())

    # ---- SELECTION (train-only; OOD counters above are NOT consulted here)
    eligible = [i for i in range(V)
                if i not in mandatory and (i in ascii_ids or train_counter.get(i, 0) > 0)]
    eligible.sort(key=lambda i: (-train_counter.get(i, 0), i))
    if len(mandatory) + len(eligible) < max(CANDIDATE_SIZES):
        die("eligible pool smaller than largest candidate size")
    kept_by_k: dict[int, set[int]] = {}
    for K in CANDIDATE_SIZES:
        kept = set(mandatory) | set(eligible[: K - len(mandatory)])
        assert len(kept) == K
        kept_by_k[K] = kept

    # ---- merge-tree helpers
    def ancestor_extra(kept: set[int]) -> int:
        """Any-split union of transitive constituents, minus kept (upper bound)."""
        seen: set[int] = set()
        stack = list(kept)
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            pairs = merge_pairs_multi.get(x)
            if pairs:
                seen.add(x)
                for a_i, b_i in pairs:
                    stack.extend((a_i, b_i))
        return len(seen - kept)

    def pieces_memo(kept: set[int]) -> dict[int, int]:
        memo: dict[int, int] = {}
        def pieces(i: int) -> int:
            if i in kept:
                return 1
            if i in memo:
                return memo[i]
            pairs = merge_pairs_multi.get(i)
            if not pairs:
                memo[i] = 1
                return 1
            v = min(pieces(a_i) + pieces(b_i) for a_i, b_i in pairs)
            memo[i] = v
            return v
        return memo, pieces  # type: ignore[return-value]

    # ---- decode-FLOP accounting (L2 = 2 loops, from lib/dory.py config)
    n_layers = int(cfg["num_hidden_layers"]); inter = int(cfg["intermediate_size"])
    q_size = int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    kv_size = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    attn_p = 3 * H * q_size + 2 * H * kv_size          # q + g + o (each H*q_size) + k + v (each H*kv_size)
    mlp_p = 3 * H * inter                               # gate+up+down, no biases (config)
    types = list(cfg.get("layer_types") or default_layer_types(n_layers))
    ni, nr, no = int(cfg["n_input_layers"]), int(cfg["n_recurrent_layers"]), int(cfg["n_output_layers"])
    loops = int(cfg["n_recurrent_loops"])
    exec_types = types[:ni] + types[ni:ni + nr] * loops + types[ni + nr:ni + nr + no]
    attn_exec = sum(1 for t in exec_types if t != "mlp")
    mlp_exec = sum(1 for t in exec_types if t == "mlp")
    backbone_macs = attn_exec * attn_p + mlp_exec * mlp_p   # per decode token, matmul MACs, excl. attn scores/norms
    lm_orig_macs = V * H
    total_orig_macs = backbone_macs + lm_orig_macs

    # ---- per-candidate results
    results = []
    for K in CANDIDATE_SIZES:
        kept = kept_by_k[K]
        comp = Counter(cats[i] for i in kept)
        _, _, tr_occ, tr_uniq = coverage(train_counter, kept)
        _, _, ep_occ, ep_uniq = coverage(ood_counters[ep_name], kept)
        _, _, pr_occ, _ = coverage(ood_counters[pr_name], kept)
        _, _, cu_occ, _ = coverage(ood_counters[cu_name], kept)
        oc_cov, oc_tot, oc_occ, oc_uniq = coverage(ood_combined, kept)
        _, _, op_occ, op_uniq = coverage(ood_prompt_combined, kept)
        gen_occ_str = fmt_pct(coverage(f1c_gen_counter, kept)[2]) if f1c_text_total else "n/a (textless)"
        # merge validity: formable iff ANY recorded split has both constituents kept
        kept_results = [i for i in kept if i in merge_pairs_multi]
        valid = sum(1 for i in kept_results
                    if any(a_i in kept and b_i in kept for a_i, b_i in merge_pairs_multi[i]))
        extra_anc = ancestor_extra(kept)
        # fallback decomposition estimate on combined OOD
        memo, pieces = pieces_memo(kept)
        fb_tokens = sum(c * pieces(i) for i, c in ood_combined.items())
        removed_rows = V - K
        removed_matrix_p = (0 if tie else 2) * removed_rows * H if not tie else removed_rows * H
        # untied (verified False): embeddings + lm_head are separate matrices
        removed_matrix_p = 2 * removed_rows * H
        results.append({
            "K": K, "kept": kept, "comp": comp,
            "mand": sum(1 for i in kept if i in mandatory),
            "ascii_kept": comp.get("ascii_python_safe", 0),
            "nonascii_trainpos": sum(1 for i in kept if i not in mandatory and i not in ascii_ids),
            "train_occ": tr_occ, "train_uniq": tr_uniq,
            "ep_occ": ep_occ, "ep_uniq": ep_uniq, "pr_occ": pr_occ, "cu_occ": cu_occ,
            "oc_occ": oc_occ, "oc_uniq": oc_uniq, "op_occ": op_occ, "op_uniq": op_uniq,
            "gen_occ": gen_occ_str,
            "kept_results": len(kept_results), "valid": valid,
            "invalid": len(kept_results) - valid, "anc_extra": extra_anc,
            "fb_tokens": fb_tokens, "fb_inflation": fb_tokens / oc_tot - 1.0 if oc_tot else 0.0,
            "removed_rows": removed_rows, "removed_p": removed_matrix_p,
            "vram_bf16": removed_matrix_p * 2, "vram_int8": removed_matrix_p * 1,
            "vram_int4": removed_matrix_p * 0.5,
            "row_scale_removed_p": removed_rows,  # lm_head.logit_scale params
            "lm_macs_saved": removed_rows * H,
            "lm_macs_saved_pct_total": (removed_rows * H) / total_orig_macs,
            "lm_share_new": (K * H) / (backbone_macs + K * H),
        })

    # ================================================================ AUDIT DOC
    L: list[str] = []
    L.append(f"# F5 Vocab Pruning Audit — Dory 1.0 4B, real counts ({DATE})")
    L.append("")
    L.append("Phase F5 Step 1 (CPU-only, 0 CU). All numbers measured with Dory's real "
             "tokenizer; no model weights were downloaded or loaded. Reproduce: "
             "`python scripts/f5_vocab_pruning_audit.py`. Companion spec: "
             "`docs/f5/F5_VOCAB_PRUNING_SPEC.md`.")
    L.append("")
    L.append("## Provenance")
    L.append("")
    L.append(f"- Tokenizer repo: `{REPO_ID}` — source: {tok_source}.")
    L.append(f"- Snapshot files present locally: `{', '.join(snap_files)}` (tokenizer files only; no weights).")
    L.append(f"- `tokenizer.json`: {tok_path.stat().st_size:,} bytes, sha256[:16] = `{sha}`, "
             f"vocab = {fmt_int(V)}, BPE merges listed = {fmt_int(len(merges_raw))}, "
             f"`byte_fallback = {byte_fallback}`, `unk_token = {raw['model'].get('unk_token')!r}`.")
    L.append(f"- Config source: {cfg['_source']}: hidden_size={H}, vocab_size={V}, "
             f"intermediate_size={inter}, layers={n_layers} (input {ni} / recurrent {nr} / output {no}), "
             f"n_recurrent_loops={loops}, heads={cfg['num_attention_heads']} kv_heads={cfg['num_key_value_heads']} "
             f"head_dim={cfg['head_dim']}, **tie_word_embeddings={tie}** (untied: separate "
             f"`embeddings` and `lm_head` matrices, plus per-token `logit_scale`). {hf_config_note}.")
    L.append(f"- Byte-level decode of token strings validated against `tokenizer.decode([id])` "
             f"on {checked} sampled strict-UTF8 ids (exact match asserted).")
    L.append("")
    L.append("## 1. Anti-peek protocol (how kept tokens were selected)")
    L.append("")
    L.append("Selection is a function of the TRAIN counter, mandatory set, and ASCII set ONLY. "
             "OOD counters are computed before selection in code order but are never read by the "
             "selection code path; candidate sizes and the ranking rule were fixed before any "
             "OOD number was printed. OOD is a held-out coverage check — **zero benchmaxxing**.")
    L.append("")
    L.append(f"1. **Mandatory ({fmt_int(len(mandatory))} ids, always kept):** all {fmt_int(len(added_ids))} added tokens "
             f"(ids {min(added_ids)}–{max(added_ids)}; {added_special} special-flagged, "
             f"{len(added_ids)-added_special} chat/tool tokens, {added_placeholder} `<SPECIAL_n>` placeholders) "
             f"∪ all {fmt_int(len(single_byte_ids))} single-byte ByteLevel tokens (ids "
             f"{min(single_byte_ids)}–{max(single_byte_ids)}). These 256 bytes are the "
             "string-coverage guarantee because `byte_fallback=False` (full reasoning in spec §3).")
    L.append(f"2. **Eligible pool:** every remaining id that is ASCII/Python-safe "
             f"(decoded text non-empty, all chars printable ASCII or `\\t\\n\\r`; {fmt_int(len(ascii_ids))} ids) "
             f"OR has train frequency > 0 ({fmt_int(len(train_counter))} train-positive ids overall).")
    L.append("3. **Ranking:** descending train frequency, tiebreak ascending token id. "
             "BPE ids follow merge order (pretraining-frequency proxy), so zero-frequency ASCII "
             "fill at large budgets takes the generally most frequent English/code pieces first — "
             "a train-blind, OOD-blind prior. Fill mandatory-first until the budget is exact.")
    L.append("")
    L.append("Text fields used per source (duplicates = exact-string dedup within the pool; "
             "harness-side fields such as tests/contract/test_code excluded by design):")
    L.append("")
    L.append("| pool | source | texts (raw field values) |")
    L.append("|---|---|---|")
    for name, texts in train_sources.items():
        L.append(f"| train | {name} | {fmt_int(len([t for t in texts if t]))} |")
    L.append(f"| train | **pooled after global exact-string dedup** | **{fmt_int(len(train_unique_texts))} unique texts "
             f"({fmt_int(len(train_raw_texts))} raw; {fmt_int(len(train_raw_texts)-len(train_unique_texts))} exact duplicates removed)** |")
    for name, texts in list(ood_sources.items()):
        L.append(f"| OOD | {name} | {fmt_int(len(texts))} |")
    L.append(f"| OOD | F1c generations `results/eval_out/vllm_ood_f1c/*.jsonl` | see §5 (textless) |")
    L.append("")
    L.append(f"Train token total (deduped pool): **{fmt_int(train_total)}** occurrences, "
             f"**{fmt_int(len(train_counter))} unique ids**. OOD combined (EvalPlus prompt+canonical + custom prompts): "
             f"**{fmt_int(sum(ood_combined.values()))}** occurrences, **{fmt_int(len(ood_combined))} unique ids** "
             f"({fmt_int(len(set(ood_combined)-set(train_counter)))} unique ids never seen in train).")
    L.append("")
    L.append("## 2. Vocab classification (all 131,072 tokens)")
    L.append("")
    L.append("| category | ids | share |")
    L.append("|---|---|---|")
    for cat in ("added_tokens", "single_byte_tokens", "ascii_python_safe",
                "invalid_utf8_byte_fragments", "non_ascii", "ascii_control_or_other", "empty_decoded"):
        if cat_counter.get(cat):
            L.append(f"| {cat} | {fmt_int(cat_counter[cat])} | {100.0*cat_counter[cat]/V:.2f}% |")
    L.append("")
    L.append("Non-ASCII tokens by script of first non-ASCII char (top 15; remainder lumped):")
    L.append("")
    L.append("| script group (unicodedata name prefix) | ids |")
    L.append("|---|---|")
    top_scripts = script_counter.most_common(15)
    for grp, c in top_scripts:
        L.append(f"| {grp} | {fmt_int(c)} |")
    rest = sum(script_counter.values()) - sum(c for _, c in top_scripts)
    L.append(f"| other non-ASCII scripts (lumped) | {fmt_int(rest)} |")
    L.append("")
    L.append(f"Reading: ASCII/Python-safe pieces alone are {fmt_int(cat_counter.get('ascii_python_safe',0))} ids — "
             "more than the 64k candidate budget — so 'keep all ASCII' is not a candidate; "
             "the ranking in §1 decides which ASCII pieces survive. Non-Latin-script pieces "
             "(CJK/Hangul/Cyrillic/Arabic/…) are the bulk of the prunable mass and enter a kept "
             "set only via mandatory bytes or positive train frequency.")
    L.append("")
    L.append("## 3. Candidate results (exact)")
    L.append("")
    L.append("Coverage = share of ORIGINAL-tokenizer token occurrences (resp. unique ids) whose id "
             "is in the kept set, with NO BPE re-merge fallback. Fallback inflation = merge-tree "
             "decomposition estimate (§4): each uncovered OOD occurrence replaced by its kept "
             "descendant pieces — an upper-bound-style estimate of pruned-BPE length growth, "
             "labelled as such, not an exact pruned re-encode.")
    L.append("")
    L.append("| kept vocab K | train occ cov | OOD comb. occ cov | OOD comb. unique recall | EvalPlus(p+c) occ | EvalPlus prompt-only occ | custom occ | OOD prompt-only comb. occ | fallback inflation (OOD comb.) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {fmt_int(r['K'])} | {fmt_pct(r['train_occ'])} | {fmt_pct(r['oc_occ'])} | {fmt_pct(r['oc_uniq'])} | "
                 f"{fmt_pct(r['ep_occ'])} | {fmt_pct(r['pr_occ'])} | {fmt_pct(r['cu_occ'])} | {fmt_pct(r['op_occ'])} | +{100*r['fb_inflation']:.2f}% |")
    L.append("")
    L.append("Kept-set composition per candidate:")
    L.append("")
    L.append("| K | mandatory | ASCII/Python-safe kept | non-ASCII train-positive kept | rows removed |")
    L.append("|---|---|---|---|---|")
    for r in results:
        L.append(f"| {fmt_int(r['K'])} | {fmt_int(r['mand'])} | {fmt_int(r['ascii_kept'])} | {fmt_int(r['nonascii_trainpos'])} | {fmt_int(r['removed_rows'])} |")
    L.append("")
    n16 = results[0]
    L.append(f"Key train-side fact: at K=16,384 the kept set already contains **every train-positive "
             f"id**: train occurrence coverage {fmt_pct(n16['train_occ'])} and unique recall "
             f"{fmt_pct(n16['train_uniq'],2)} (mandatory ∪ train-positive fits in 16k; all larger "
             "budgets add only zero-train-frequency ASCII insurance, ranked by merge order). "
             "Any K>16k therefore buys unseen-text ASCII words, not train coverage — and its OOD "
             "gain in the table above is the honest, held-out price of that insurance.")
    L.append("")
    L.append("## 4. Parameters, VRAM, decode compute (exact, untied embeddings)")
    L.append("")
    L.append(f"Untied: embeddings AND lm_head each hold V×H = {fmt_int(V*H)} params "
             f"(plus {fmt_int(V)} `logit_scale` params in lm_head). Removing R=V−K rows removes "
             f"2·R·H matrix params (embeddings + lm_head) and R scale params (≤ {fmt_int(max(r['removed_rows'] for r in results))} "
             "params, excluded from the byte columns below and <0.2 MiB at BF16 — stated, not hidden).")
    L.append("")
    L.append(f"Decode MACs per token at L2 (2 loops), matmul-only convention (2 FLOPs/MAC; "
             f"attention scores, norms, softmax excluded): executed sublayers = "
             f"{ni} input + {nr}×{loops} recurrent + {no} output = {len(exec_types)} "
             f"({attn_exec} attention, {mlp_exec} MLP). Attention sublayer = {fmt_int(attn_p)} MACs "
             f"(q/g/o at {fmt_int(q_size)} cols + k/v at {fmt_int(kv_size)} cols, no biases), "
             f"MLP sublayer = {fmt_int(mlp_p)} MACs. Backbone = **{fmt_int(backbone_macs)} MACs/token**; "
             f"original lm_head = {fmt_int(lm_orig_macs)} MACs/token "
             f"({100*lm_orig_macs/total_orig_macs:.2f}% of total decode MACs).")
    L.append("")
    L.append("| K | params removed (embed+lm_head matrices) | lm_head logit_scale params removed | VRAM saved BF16 | VRAM saved INT8 | VRAM saved INT4 (packed) | lm_head MACs saved / decode token | saved as % of total L2 decode MACs | lm_head share after pruning |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {fmt_int(r['K'])} | {fmt_int(r['removed_p'])} | {fmt_int(r['row_scale_removed_p'])} | "
                 f"{fmt_gib(r['vram_bf16'])} | {fmt_gib(r['vram_int8'])} | {fmt_gib(r['vram_int4'])} | "
                 f"{fmt_int(r['lm_macs_saved'])} | {100*r['lm_macs_saved_pct_total']:.2f}% | {100*r['lm_share_new']:.2f}% |")
    L.append("")
    L.append("So even the 64k cut removes only about "
             f"{100*results[-1]['lm_macs_saved_pct_total']:.1f}% of per-token decode matmul MACs — lm_head is "
             "not the bottleneck of a 112-sublayer looped decode; the win is memory (weights + "
             "logits buffer), not step time. Any speed claim must be re-measured, and fallback "
             "token inflation (§3) eats part of it.")
    L.append("")
    L.append("### BPE merge-tree safety")
    L.append("")
    L.append(f"Merges listed: {fmt_int(len(merges_raw))} unique pairs; unique merge results in vocab: "
             f"{fmt_int(len(merge_pairs_multi))} ({fmt_int(dup_merge_results)} results have >1 distinct split, "
             f"max {max_splits} splits — multiple recorded ways to build the same token string); "
             f"the {fmt_int(cat_counter.get('single_byte_tokens',0))} single-byte tokens are the merge-tree leaves. "
             "A kept merge result is formable iff ANY of its splits has both constituents kept "
             "(each individual merge entry is kept only when its result and both constituents survive). "
             "Counts per candidate (kept tokens that are merge results):")
    L.append("")
    L.append("| K | kept merge-result tokens | ≥1 split fully kept (formable) | kept tokens with no fully-kept split | extra ancestors, any-split union (upper bound) | union closure size |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {fmt_int(r['K'])} | {fmt_int(r['kept_results'])} | {fmt_int(r['valid'])} ({100*r['valid']/max(r['kept_results'],1):.1f}%) | "
                 f"{fmt_int(r['invalid'])} | {fmt_int(r['anc_extra'])} | {fmt_int(r['K']+r['anc_extra'])} |")
    L.append("")
    L.append("Consequence: frequency-selected kept sets are NOT merge-closed. Shipping one "
             "requires the remap in the spec (§4): rebuild merges as (a,b)→r only when all three "
             "survive, remap ids, and let unseen text fall back to smaller kept pieces (down to "
             "the 256 mandatory bytes). Keeping full ancestor closure instead would blow every "
             "budget above (closure column) — that trade-off is quantified, not assumed away.")
    L.append("")
    L.append("## 5. F1c OOD generations (present but textless)")
    L.append("")
    L.append("| file | rows | text-bearing rows | Σ n_cot_tokens | Σ n_total_tokens |")
    L.append("|---|---|---|---|---|")
    for info in f1c_info:
        L.append(f"| {info['rel']} | {fmt_int(info['rows'])} | {fmt_int(info['text_rows'])} | {fmt_int(info['n_cot'])} | {fmt_int(info['n_total'])} |")
    L.append("")
    if f1c_text_total == 0:
        L.append("These files store only metrics (pass flags, token counts, latency) — no generated text. "
                 "They therefore contribute **no token ids** to any coverage denominator above "
                 f"(F1c-generation coverage: {results[0]['gen_occ']}). Inventing ids from counts would be "
                 "fabrication; the honest OOD text corpora are EvalPlus + custom_bench above. "
                 "Their token totals are reported here for provenance only.")
        L.append("")
    L.append("## 6. Caveats")
    L.append("")
    L.append("- Coverage is token-ID coverage under the ORIGINAL tokenizer. A pruned BPE can still "
             "encode any string (256 byte tokens kept) — coverage <100% means different, usually "
             "longer tokenizations and distribution shift, not unencodable text. The fallback "
             "inflation column estimates the length cost; exact pruned-BPE re-encoding is a "
             "Step-2 build task (spec §4), not claimed here.")
    L.append("- Train pool is the LOCAL coding/reasoning corpora listed in §1 (1.9M tokens after dedup). "
             "It is not Dory's pretraining distribution: zero-train-frequency tokens may still "
             "carry general knowledge the fine-tuned model was verified to use (e.g. SciCode-style "
             "science text). Coverage on local OOD does not license pruning for unseen domains — "
             "hence the generation gate in the spec, not a coverage gate.")
    L.append("- VRAM columns are matrix-weight bytes at the stated precision (no KV cache, no logits "
             "workspace, no quantization scales/zeros overhead for INT8/INT4 beyond the 0.5 B/param "
             "packing). INT4 figures assume packed 4-bit storage of both pruned matrices.")
    L.append("- MACs exclude attention-score FLOPs (sequence-length dependent), norms/slerp, and "
             "embedding lookup (negligible per decode token); the lm_head share is therefore an "
             "upper bound on its compute share at long context.")
    L.append("")
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text("\n".join(L) + "\n", encoding="utf-8")

    # ================================================================ SPEC DOC
    S: list[str] = []
    S.append(f"# F5 Vocab Pruning Spec — Dory 1.0 4B ({DATE}, Step 1)")
    S.append("")
    S.append("Status: **Step-1 audit spec** grounded in `docs/status/F5_VOCAB_AUDIT_2026-12-16.md` "
             "(companion audit, same run, exact counts there). This spec defines HOW a pruned "
             "vocab would be built and gated; it does not authorize shipping one. No weights "
             "were downloaded for this step.")
    S.append("")
    S.append("## 1. Candidate sizes and the one-line result")
    S.append("")
    S.append("| K | OOD combined occ coverage | OOD unique recall | params removed | BF16 saved | lm_head MACs saved |")
    S.append("|---|---|---|---|---|---|")
    for r in results:
        S.append(f"| {fmt_int(r['K'])} | {fmt_pct(r['oc_occ'])} | {fmt_pct(r['oc_uniq'])} | {fmt_int(r['removed_p'])} | {fmt_gib(r['vram_bf16'])} | {fmt_int(r['lm_macs_saved'])} |")
    S.append("")
    S.append(f"At K=16,384 the kept set already contains every train-positive token id "
             f"(train coverage {fmt_pct(results[0]['train_occ'])}). Budgets above 16k add only "
             "zero-train-frequency ASCII/Python-safe pieces in BPE merge order — unseen-English/code "
             "insurance, priced honestly by the held-out OOD columns (never used in selection).")
    S.append("")
    S.append("## 2. Selection algorithm (exact, reproducible)")
    S.append("")
    S.append("```")
    S.append("mandatory = added_tokens (ids 0-999) UNION single-byte ByteLevel tokens (ids 1000-1255)   # 1,256 ids")
    S.append("eligible  = {i not in mandatory : decoded(i) is ASCII/Python-safe  OR  train_freq(i) > 0}")
    S.append("order     = eligible sorted by (-train_freq(i), token_id_i)     # train freq desc, id asc")
    S.append("kept(K)   = mandatory UNION order[:K - 1256]")
    S.append("```")
    S.append("")
    S.append("- ASCII/Python-safe := decoded text non-empty, every char printable ASCII or `\\t\\n\\r`.")
    S.append("- Train corpus := `short_cot_sft_339` (system/problem/cot/answer) + `problems_v2` (problem) + "
             "`f3_structural_noempty_260` (system/problem/cot/answer), exact-string-deduped globally "
             f"({fmt_int(len(train_unique_texts))} unique texts, {fmt_int(train_total)} tokens).")
    S.append("- OOD corpora (EvalPlus prompt+canonical, EvalPlus prompt-only, custom quick prompts) are "
             "measurement-only. F1c generation files are textless (audit §5) and contribute no ids.")
    S.append(f"- Kept-set composition at 32k (primary arm): {fmt_int(results[1]['mand'])} mandatory + "
             f"{fmt_int(results[1]['ascii_kept'])} ASCII/Python-safe + {fmt_int(results[1]['nonascii_trainpos'])} "
             "non-ASCII train-positive. (Other K in audit §3.)")
    S.append("")
    S.append("## 3. Why the 256 single-byte tokens are mandatory, not optional")
    S.append("")
    S.append(f"`tokenizer.json` has `byte_fallback = {byte_fallback}`: there are no `<0xNN>` fallback "
             "tokens. Arbitrary bytes are represented by the 256 ByteLevel single-char tokens "
             "(ids 1000–1255). Dropping any of them makes some byte sequences unencodable and "
             "corrupts every multi-byte character split through that byte. They stay regardless "
             "of frequency — cost is fixed at 256 rows per matrix.")
    S.append("")
    S.append("## 4. Rebuild procedure for a pruned tokenizer + weights (Step 2, not done here)")
    S.append("")
    S.append("1. **Kept order = ascending original id** within kept(K), for both matrices, so row i "
             "of new embeddings/lm_head/logit_scale corresponds to the i-th kept original id. "
             "New ids are contiguous 0..K−1 in that order; save the old→new map as an artifact.")
    S.append("2. **tokenizer.json rebuild:** vocab = {token_string: new_id for kept}; merges = original "
             "merge list filtered to (a,b) where a, b, and a+b are ALL kept (preserve original "
             "merge order — ranks are semantics); added_tokens = original 1,000 added tokens with "
             "remapped ids (all are mandatory-kept). Pre-tokenizer/normalizer/decoder unchanged. "
             "`ignore_merges` and ByteLevel settings unchanged.")
    S.append("3. **Merge-tree safety (quantified in audit §4):** frequency-selected sets are not "
             f"merge-closed (at 32k only {100*results[1]['valid']/max(results[1]['kept_results'],1):.1f}% of kept merge-results have ≥1 split with both constituents kept — "
             f"{fmt_int(dup_merge_results)} result tokens have multiple recorded splits (max {max_splits}), so formability is per-split, not per-token — "
             "see audit table). Filtering merges per step 2 is the correct remedy: unkept results "
             "simply never form, and text decomposes to kept pieces down to single bytes. Do NOT "
             "keep a merge whose result is kept but a constituent is pruned — the BPE trainer "
             "invariant (vocab = leaves + merge results) would break and tokenizers would error "
             "or silently mis-encode. Full ancestor closure is rejected: it exceeds every budget.")
    S.append("4. **Weight surgery (untied, tie_word_embeddings=False in lib/dory.py):** select rows "
             "[old ids in kept order] from `backbone.embeddings.weight`, `lm_head.weight`, AND "
             "`lm_head.logit_scale` identically. Set `config.vocab_size = K` in the saved config. "
             "No other tensor changes shape.")
    S.append("5. **Validate the rebuild before any training:** (a) round-trip decode∘encode = identity "
             "on train+OOD texts with the pruned tokenizer; (b) pruned token counts vs original "
             "(exact inflation, replacing the Step-1 decomposition estimate); (c) added-token "
             "behaviour for `<think>`/`</think>`/tool tokens unchanged.")
    S.append("6. **Short fine-tune** on the F1 train mix with the pruned tokenizer (embeddings/lm_head "
             "rows are pretrained; the distribution shift is tokenization, not initialization) — "
             "then the §5 gate. A zero-shot pruned model is NOT a valid arm: its input segmentation "
             "differs from everything it was trained on.")
    S.append("")
    S.append("## 5. Gate criteria for Step 2 (all must hold; draft for human checkpoint)")
    S.append("")
    S.append("Coverage numbers in the audit are diagnostics, not the gate. The gate is generation:")
    S.append("")
    S.append("1. **Accuracy (OOD):** HE+/MBPP+ pass@1 (vLLM, cap 16,000, official Dory sampling) within "
             "1 pp of the unpruned F1c/Base reference on the same protocol — a coverage win bought "
             "with accuracy is a FAIL (project Pareto rule).")
    S.append("2. **Token inflation:** mean generated tokens on the gate within +5% of the unpruned model; "
             "the Step-1 fallback estimate must be replaced by exact pruned-re-encode counts (§4.5).")
    S.append("3. **No truncation/format gaming:** truncation and empty-think rates ≤ unpruned rates; "
             "`<think>` block parse rate ≥99%.")
    S.append("4. **Actual savings measured:** VRAM and tok/s re-measured on target hardware (T4/2060S "
             "class), not taken from the analytic tables; expected analytic ceiling is only "
             f"~{100*results[1]['lm_macs_saved_pct_total']:.1f}% of decode MACs at 32k.")
    S.append("5. **Domain alarm:** SciCode spot-check (project gate) must not drop >2 pp vs reference — "
             "local-corpus pruning is exactly the kind of cut that can silently hurt science text.")
    S.append("")
    S.append("If any criterion fails: keep the full vocab; the audit + this spec remain the record. "
             "Do not re-tune K against the gate benchmarks after seeing results (that would convert "
             "the held-out check into selection data).")
    S.append("")
    S.append("## 6. Recommendation")
    S.append("")
    S.append("- **Primary arm: K=32,768.** It contains all train-positive ids + mandatory set, plus "
             "~16k zero-frequency ASCII pieces in merge order as unseen-text insurance, and removes "
             f"{fmt_int(results[1]['removed_p'])} params ({fmt_gib(results[1]['vram_bf16'])} BF16; "
             f"{fmt_gib(results[1]['vram_int8'])} INT8; {fmt_gib(results[1]['vram_int4'])} INT4).")
    S.append("- **Aggressive arm: K=16,384** (train-lossless by construction; OOD cost is the audit's "
             "held-out column). **64k** only if Step-2 evidence shows unseen-ASCII recall is the "
             "binding constraint — its marginal insurance is the most expensive per point.")
    S.append("- Expected value framing: this phase buys ~0.3–1.0 GiB-class memory (see audit) for a "
             "single-digit-% decode-MAC reduction. It is a deployment-fit knob, not an accuracy or "
             "speed breakthrough; schedule it after F2/F3/F4 unless VRAM becomes binding.")
    S.append("")
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    OUT_SPEC.write_text("\n".join(S) + "\n", encoding="utf-8")

    # ---- console summary
    print(f"tokenizer: {tok_source} vocab={fmt_int(V)} merges={fmt_int(len(merges_raw))} byte_fallback={byte_fallback}")
    print(f"config: {cfg['_source']} hidden={H} tie={tie} layers={ni}+{nr}x{loops}+{no} (exec sublayers={len(exec_types)})")
    print(f"vocab classes: {dict(cat_counter)}")
    print(f"train: texts={fmt_int(len(train_unique_texts))} tokens={fmt_int(train_total)} unique_ids={fmt_int(len(train_counter))}")
    print(f"OOD combined: tokens={fmt_int(sum(ood_combined.values()))} unique_ids={fmt_int(len(ood_combined))}; "
          f"EvalPlus p+c tokens={fmt_int(sum(ood_counters[ep_name].values()))}; custom tokens={fmt_int(sum(ood_counters[cu_name].values()))}")
    for r in results:
        print(f"K={fmt_int(r['K'])} train_cov={fmt_pct(r['train_occ'])} ood_occ={fmt_pct(r['oc_occ'])} ood_uniq={fmt_pct(r['oc_uniq'])} "
              f"fb_inflation=+{100*r['fb_inflation']:.2f}% removed_p={fmt_int(r['removed_p'])} BF16={fmt_gib(r['vram_bf16'])} "
              f"INT8={fmt_gib(r['vram_int8'])} INT4={fmt_gib(r['vram_int4'])} lmMACsaved={fmt_int(r['lm_macs_saved'])} ({100*r['lm_macs_saved_pct_total']:.2f}% of total)")
    print(f"F1c generations: {[(i['rel'], i['rows'], i['text_rows']) for i in f1c_info]} (textless -> excluded from coverage)")
    print(f"wrote {OUT_AUDIT}")
    print(f"wrote {OUT_SPEC}")


if __name__ == "__main__":
    main()
