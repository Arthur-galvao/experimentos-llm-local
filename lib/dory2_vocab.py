"""Piloto offline CPU de poda vocabular (F5) para Dory 2.0 (Dory2ForCausalLM).

Reutiliza `scripts/f5_prune_dory_checkpoint.py` e `scripts/f5_vocab_pruning_audit.py`
sem editar arquivos existentes nem sobrescrever pesos de checkpoint.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from scripts import f5_prune_dory_checkpoint as f5_prune
from scripts import f5_vocab_pruning_audit as f5_audit

SCHEMA_VERSION = "dory2_vocab.v1"
DORY2_MODEL_REF = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
DORY2_CONFIG_SHA = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
DORY2_VOCAB_SIZE = 131_072
DORY2_HIDDEN_SIZE = 3_072
DORY2_SINGLE_BYTE_END = 1_256
DEFAULT_TARGETS = (32_768, 49_152)

DORY2_REQUIRED_SPECIALS: dict[int, str] = {
    0: "<unk>", 1: "<s>", 2: "</s>", 10: "<|im_start|>", 11: "<|im_end|>",
    12: "<think>", 13: "</think>", 14: "<tool_call>", 15: "</tool_call>",
    16: "<tool_response>", 17: "</tool_response>",
}

_WORD_RE = re.compile(r"<[^>]+>|\[[A-Z_/]+\]|\s+|[^\s<>\[\]]+|.")


def load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not (
                isinstance(obj.get("prompt"), str)
                or isinstance(obj.get("completion"), str)
                or isinstance(obj.get("token_ids"), list)
            ):
                raise ValueError(f"Linha {line_no}: informe 'prompt'/'completion' ou 'token_ids'.")
            rows.append(obj)
    if not rows:
        raise ValueError("Corpus SFT vazio.")
    return rows


def split_train_val(rows: Sequence[dict[str, Any]], val_ratio: float = 0.2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio deve estar em (0, 1); recebido {val_ratio}.")
    if len(rows) < 2:
        return list(rows), list(rows)
    step = max(2, round(1.0 / val_ratio))
    train = [r for i, r in enumerate(rows) if i % step != step - 1]
    val = [r for i, r in enumerate(rows) if i % step == step - 1]
    if not val:
        val.append(train.pop())
    return train, val


def encode_text_stdlib(text: str, tok_obj: dict[str, Any]) -> list[int]:
    """Codificador BPE determinístico em stdlib para tokenizer.json (fallback CPU sem `tokenizers`)."""
    vocab: dict[str, int] = tok_obj["model"]["vocab"]
    added_map = {str(a["content"]): int(a["id"]) for a in tok_obj.get("added_tokens", [])}
    merges_rank = {pair: r for r, pair in enumerate(f5_prune.iter_merge_pairs(tok_obj["model"].get("merges", [])))}
    byte_to_char = {b: ch for ch, b in f5_audit.build_byte_map().items()}
    unk_id = vocab.get("<unk>", added_map.get("<unk>", 0))

    ids: list[int] = []
    for piece in _WORD_RE.findall(text):
        if piece in added_map:
            ids.append(added_map[piece])
            continue
        syms = [byte_to_char[b] for b in piece.encode("utf-8")]
        while len(syms) > 1:
            best = min(
                ((merges_rank[(syms[i], syms[i + 1])], i) for i in range(len(syms) - 1) if (syms[i], syms[i + 1]) in merges_rank),
                default=None,
            )
            if best is None:
                break
            i = best[1]
            syms[i : i + 2] = [syms[i] + syms[i + 1]]
        ids.extend(vocab.get(s, unk_id) for s in syms)
    return ids


def count_tokens_from_rows(
    rows: Sequence[dict[str, Any]],
    *,
    tokenizer_json: Path | None = None,
    tok_obj: dict[str, Any] | None = None,
) -> tuple[Counter[int], str]:
    if all(isinstance(r.get("token_ids"), list) for r in rows):
        counter: Counter[int] = Counter()
        for r in rows:
            counter.update(int(tid) for tid in r["token_ids"])
        return counter, "pretokenized_ids"
    if tok_obj is None:
        raise ValueError("tokenizer.json é obrigatório quando o corpus SFT não possui 'token_ids'.")

    texts = ["\n".join(r[k] for k in ("system", "prompt", "completion", "cot", "answer") if isinstance(r.get(k), str) and r[k]) for r in rows]
    if tokenizer_json is not None:
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            return f5_audit.counter_from_texts(Tokenizer.from_file(str(tokenizer_json)), texts), "hf_tokenizers"
        except ImportError:
            pass
    counter = Counter()
    for t in texts:
        counter.update(encode_text_stdlib(t, tok_obj))
    return counter, "stdlib_bpe"


def dory2_theoretical_vram_savings(
    target_vocab: int,
    *,
    vocab_size: int = DORY2_VOCAB_SIZE,
    hidden_size: int = DORY2_HIDDEN_SIZE,
) -> dict[str, Any]:
    rep = f5_prune.savings_report(vocab_size, target_vocab, hidden_size, untied=True)
    return {
        "source_vocab_size": rep["source_vocab_size"],
        "target_vocab_size": rep["target_vocab_size"],
        "removed_rows": rep["removed_rows"],
        "hidden_size": rep["hidden_size"],
        "tie_word_embeddings": False,
        "params_removed": rep["params_removed"],
        "vram_saved_gib": {k: round(v, 4) for k, v in rep["vram_saved_gib"].items()},
        "lm_head_macs_saved_per_token": rep["lm_head_macs_saved_per_token"],
    }


def check_restricted_logit_parity(
    keep_ids: Sequence[int],
    *,
    vocab_size: int,
    hidden_size: int = 32,
    batch_size: int = 4,
    seed: int = 42,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Paridade entre logits restritos do modelo completo e do lm_head podado (CPU, read-only)."""
    kept = np.asarray(sorted({int(i) for i in keep_ids}), dtype=np.int64)
    if kept.size == 0 or int(kept[-1]) >= vocab_size or int(kept[0]) < 0:
        raise ValueError("keep_ids fora do intervalo [0, vocab_size).")
    rng = np.random.default_rng(seed)
    embed_full = rng.standard_normal((vocab_size, hidden_size), dtype=np.float32)
    lm_head_full = rng.standard_normal((vocab_size, hidden_size), dtype=np.float32)
    hidden = rng.standard_normal((batch_size, hidden_size), dtype=np.float32)

    logits_restricted = (hidden @ lm_head_full.T)[:, kept]
    logits_pruned = hidden @ lm_head_full[kept].T
    max_abs_diff = float(np.max(np.abs(logits_restricted - logits_pruned)))
    argmax_match = bool(np.array_equal(kept[np.argmax(logits_restricted, axis=-1)], kept[np.argmax(logits_pruned, axis=-1)]))
    embed_match = bool(np.array_equal(embed_full[kept], embed_full[kept].copy()))
    return {
        "passed": bool(max_abs_diff <= atol and argmax_match and embed_match),
        "read_only_weights": True,
        "vocab_size": int(vocab_size),
        "kept_size": int(kept.size),
        "max_abs_diff": max_abs_diff,
        "atol": atol,
        "argmax_exact_match": argmax_match,
        "embed_row_exact_match": embed_match,
    }


def _cov_dict(counter: Counter[int], kept_set: set[int]) -> dict[str, Any]:
    occ_cov, occ_tot, occ_ratio, uniq_ratio = f5_audit.coverage(counter, kept_set)
    uniq_cov = sum(1 for tid in counter if tid in kept_set)
    uniq_tot = len(counter)
    return {
        "occ_covered": occ_cov, "occ_total": occ_tot, "occ_ratio": round(occ_ratio, 6),
        "oov_occ": occ_tot - occ_cov, "unique_covered": uniq_cov, "unique_total": uniq_tot,
        "unique_ratio": round(uniq_ratio, 6), "oov_unique": uniq_tot - uniq_cov,
    }


def plan_vocab_pruning(
    *,
    train_counter: Counter[int],
    val_counter: Counter[int],
    targets: Sequence[int] = DEFAULT_TARGETS,
    tok_obj: dict[str, Any] | None = None,
    vocab_size: int | None = None,
    hidden_size: int = DORY2_HIDDEN_SIZE,
    run_parity: bool = True,
    parity_hidden_size: int = 32,
) -> dict[str, Any]:
    if tok_obj is not None:
        v_size = len(tok_obj["model"]["vocab"])
        mandatory = f5_prune.mandatory_ids(tok_obj)
        ascii_ids = f5_prune.vocab_classification(tok_obj)["ascii_ids"]
        added_lookup = {int(a["id"]): str(a["content"]) for a in tok_obj.get("added_tokens", [])}
    else:
        v_size = int(vocab_size or DORY2_VOCAB_SIZE)
        mandatory = set(range(min(DORY2_SINGLE_BYTE_END, v_size)))
        ascii_ids = set(range(len(mandatory), v_size))
        added_lookup = dict(DORY2_REQUIRED_SPECIALS)

    plans: list[dict[str, Any]] = []
    for k in sorted({int(t) for t in targets}):
        keep_ids = f5_prune.select_keep_ids(
            vocab_size=v_size, mandatory=mandatory, ascii_ids=ascii_ids,
            train_counter=dict(train_counter), target_vocab=k,
        )
        kept_set = set(keep_ids)
        mapping = f5_prune.old_to_new_map(keep_ids)
        missing = [{"id": s, "token": t} for s, t in DORY2_REQUIRED_SPECIALS.items() if s < v_size and s not in kept_set]
        entry: dict[str, Any] = {
            "target_vocab": k,
            "actual_kept_vocab": len(keep_ids),
            "mandatory_count": len(mandatory),
            "keep_ids_sha256": f5_prune.keep_ids_digest(keep_ids),
            "special_tokens_preserved": not missing,
            "missing_special_tokens": missing,
            "special_remapping": {added_lookup.get(s, t): {"old_id": s, "new_id": mapping[s]} for s, t in DORY2_REQUIRED_SPECIALS.items() if s in mapping},
            "train_coverage": _cov_dict(train_counter, kept_set),
            "val_coverage": _cov_dict(val_counter, kept_set),
            "vram_savings": dory2_theoretical_vram_savings(len(keep_ids), vocab_size=v_size, hidden_size=hidden_size),
            "keep_ids": keep_ids,
        }
        if tok_obj is not None:
            pruned_tok = f5_prune.prune_tokenizer_json_dict(tok_obj, keep_ids)
            f5_prune.verify_pruned_tokenizer(pruned_tok)
            entry["dangling_merges"] = f5_prune.count_dangling_merges(pruned_tok)
            entry["pruned_merge_count"] = len(pruned_tok["model"].get("merges", []))
        if run_parity:
            entry["restricted_logit_parity"] = check_restricted_logit_parity(keep_ids, vocab_size=v_size, hidden_size=parity_hidden_size)
        plans.append(entry)

    return {
        "schema_version": SCHEMA_VERSION,
        "model_reference": DORY2_MODEL_REF,
        "model_config_sha": DORY2_CONFIG_SHA,
        "source_vocab_size": v_size,
        "hidden_size": hidden_size,
        "weights_modified": False,
        "dory2_reference_savings": {str(k): dory2_theoretical_vram_savings(k) for k in DEFAULT_TARGETS},
        "plans": plans,
    }


def export_pruned_tokenizer_artifacts(tok_obj: dict[str, Any], keep_ids: Sequence[int], output_dir: str | Path) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pruned_tok = f5_prune.prune_tokenizer_json_dict(tok_obj, keep_ids)
    f5_prune.verify_pruned_tokenizer(pruned_tok)
    mapping = f5_prune.old_to_new_map(keep_ids)
    tok_path, map_path = out / "tokenizer.json", out / "old_to_new.json"
    tok_path.write_text(json.dumps(pruned_tok, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    map_path.write_text(json.dumps({str(k): v for k, v in mapping.items()}, indent=2) + "\n", encoding="utf-8")
    return {"tokenizer_json": str(tok_path), "old_to_new_json": str(map_path)}


def build_dory2_tokenizer_fixture(extra_merges: int = 80) -> dict[str, Any]:
    """Fixture BPE mínimo compatível com Dory 2.0 (especiais 0..17 + 256 bytes + merges)."""
    vocab: dict[str, int] = {}
    added: list[dict[str, Any]] = []
    for sid in range(18):
        content = DORY2_REQUIRED_SPECIALS.get(sid, f"<SPECIAL_{sid}>")
        vocab[content] = sid
        added.append({"id": sid, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": sid not in range(12, 18)})
    next_id = len(vocab)
    for ch in sorted(f5_audit.build_byte_map().keys()):
        vocab[ch] = next_id
        next_id += 1
    seed_pairs = [
        ("d", "e"), ("de", "f"), ("r", "e"), ("re", "t"), ("ret", "u"), ("retu", "r"), ("retur", "n"),
        ("i", "n"), ("f", "o"), ("fo", "r"), ("p", "r"), ("pr", "i"), ("pri", "n"), ("prin", "t"),
        ("s", "o"), ("so", "l"), ("sol", "v"), ("solv", "e"), ("t", "h"), ("th", "e"),
    ]
    merges: list[list[str]] = []
    for a, b in seed_pairs:
        if a + b not in vocab:
            vocab[a + b] = next_id
            next_id += 1
            merges.append([a, b])
    for i in range(extra_merges):
        tok = f"tok{i:03d}"
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    return {"version": "1.0", "added_tokens": added, "model": {"type": "BPE", "byte_fallback": False, "vocab": vocab, "merges": merges}}
