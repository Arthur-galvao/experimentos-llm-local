#!/usr/bin/env python3
"""F5 Step 2: offline vocab pruning for the Dory 1.0 4B checkpoint (CPU, deterministic).

Implements the rebuild procedure of docs/f5/F5_VOCAB_PRUNING_SPEC.md §4 on top of the
Step-1 audit (docs/status/F5_VOCAB_AUDIT_2026-12-16.md + scripts/f5_vocab_pruning_audit.py):

  * kept(K) = the audit's train-only ranking: mandatory ids (1,000 added tokens, ids 0-999,
    + 256 single-byte ByteLevel tokens, ids 1000-1255 = 1,256) plus ASCII/Python-safe or
    train-positive ids by descending train frequency (ties: ascending id). The audit module
    itself supplies the classifier and corpus helpers, so the selection cannot drift from it.
    An explicit id list can be given instead (--keep-ids-json / --plan-json).
  * old_id -> new_id remap in ascending-original-id order (new ids dense 0..K-1), so the
    mandatory ids keep theirs: <think>=12, </think>=13, bos=1, eos=2, pad=0.
  * tokenizer.json rebuild: vocab filtered + remapped; a merge survives only when BOTH
    pieces AND the merged result survive (no dangling merge, original order kept);
    added_tokens ids remapped; pre-tokenizer / normalizer / decoder untouched.
  * untied weight surgery (tie_word_embeddings=False): rows [keep_ids] of
    backbone.embeddings.weight (or model.embed_tokens.weight, auto-detected), lm_head.weight
    and lm_head.logit_scale; config.vocab_size = K.

Usage:
  python scripts/f5_prune_dory_checkpoint.py --help
  python scripts/f5_prune_dory_checkpoint.py --dry-run-plan [--target-vocab K]
  python scripts/f5_prune_dory_checkpoint.py --mode plan --checkpoint-dir DIR \\
      --target-vocab 32768 --output-dir OUT_DIR [--keep-ids-json keep.json]
  python scripts/f5_prune_dory_checkpoint.py --mode prune --checkpoint-dir DIR \\
      --output-dir OUT_DIR --target-vocab 32768 [--plan-json OUT_DIR/f5_prune_plan.json]

torch / safetensors are imported only by `--mode prune`; `tokenizers` only when the kept set
has to be ranked from the train corpora. `--help`, `--dry-run-plan` and `--mode plan` with
`--keep-ids-json` run on the Python stdlib alone (unit tests: tests/test_f5_pruner.py).

Outputs (`--output-dir`): pruned weights + model.safetensors.index.json (prune mode),
tokenizer.json, tokenizer_config.json, config.json, f5_prune_plan.json (keep_ids + old->new
map), f5_savings_report.json (params / VRAM / lm_head MACs) and, in prune mode,
f5_prune_manifest.json (provenance + verification). Nothing is trained here: the short
fine-tune (spec §4.6) and the §5 gate still apply before a pruned model is used.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import struct
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

TOOL = "scripts/f5_prune_dory_checkpoint.py"
SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "scripts" / "f5_vocab_pruning_audit.py"
AUDIT_DOC = "docs/status/F5_VOCAB_AUDIT_2026-12-16.md"
SPEC_DOC = "docs/f5/F5_VOCAB_PRUNING_SPEC.md"
DEFAULT_TARGET_VOCAB = 32768
CANDIDATE_SIZES = (16384, 32768, 49152, 65536)
PLAN_FILE = "f5_prune_plan.json"
REPORT_FILE = "f5_savings_report.json"
MANIFEST_FILE = "f5_prune_manifest.json"
INDEX_FILE = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"
GIB = 2 ** 30
DEFAULT_SHARD_BYTES = 2 * GIB  # same cap as scripts/t4_validate.py; bounds peak RAM
# Tensor names with one row per vocab entry (untied Dory, lib/dory.py DoryForCausalLM).
EMBEDDING_KEY_CANDIDATES = (
    "backbone.embeddings.weight",
    "model.embed_tokens.weight",
    "backbone.embed_tokens.weight",
    "model.embeddings.weight",
    "embed_tokens.weight",
)
LM_HEAD_KEY_CANDIDATES = ("lm_head.weight",)
LOGIT_SCALE_KEY_CANDIDATES = ("lm_head.logit_scale",)
REGENERATED_FILES = {PLAN_FILE, REPORT_FILE, MANIFEST_FILE}
REWRITTEN_FILES = {INDEX_FILE, SINGLE_FILE, "config.json", "generation_config.json",
                   "tokenizer.json", "tokenizer_config.json", "added_tokens.json"}
# config.json / generation_config.json keys holding token ids. `*_token_id` must stay valid
# (error if pruned); the suppression lists are filtered (a pruned id needs no suppression).
ID_LIST_KEYS = ("suppress_token_ids", "begin_suppress_tokens")
_DTYPE_SIZES = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


class PruneError(ValueError):
    """Expected, user-facing failure: bad input or a violated invariant."""


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- verified Dory profile
@dataclass(frozen=True)
class DoryProfile:
    """Dory 1.0 4B facts verified by the Step-1 audit (lib/dory.py DoryConfig + tokenizer.json)."""

    repo_id: str = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    vocab_size: int = 131072
    hidden_size: int = 2560
    num_hidden_layers: int = 72
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    n_input_layers: int = 16
    n_recurrent_layers: int = 40
    n_output_layers: int = 16
    n_recurrent_loops: int = 2
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    n_added_tokens: int = 1000
    n_single_byte_tokens: int = 256
    think_id: int = 12
    think_end_id: int = 13


DORY = DoryProfile()


def default_layer_types(n: int) -> list[str]:
    """Same pattern as lib/dory.py and the audit script."""
    pattern = ["sliding_attention", "mlp", "sliding_attention", "mlp",
               "sliding_attention", "mlp", "full_attention", "mlp"]
    return [pattern[i % 8] for i in range(n)]


def dory_decode_macs(config: dict | None = None) -> dict:
    """Per-decode-token matmul MACs at L2, same accounting as the audit (§4)."""
    c = asdict(DORY)
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
                "head_dim", "num_hidden_layers", "n_input_layers", "n_recurrent_layers",
                "n_output_layers", "n_recurrent_loops"):
        if config and isinstance(config.get(key), int):
            c[key] = int(config[key])
    hidden, inter = c["hidden_size"], c["intermediate_size"]
    q_size = c["num_attention_heads"] * c["head_dim"]
    kv_size = c["num_key_value_heads"] * c["head_dim"]
    attention = 3 * hidden * q_size + 2 * hidden * kv_size  # q + g + o, k + v (no biases)
    mlp = 3 * hidden * inter  # gate + up + down
    types = list((config or {}).get("layer_types") or default_layer_types(c["num_hidden_layers"]))
    n_in, n_rec, n_out, loops = (c["n_input_layers"], c["n_recurrent_layers"],
                                 c["n_output_layers"], c["n_recurrent_loops"])
    executed = types[:n_in] + types[n_in:n_in + n_rec] * loops + types[n_in + n_rec:n_in + n_rec + n_out]
    n_attention = sum(1 for t in executed if t != "mlp")
    n_mlp = len(executed) - n_attention
    return {
        "executed_sublayers": len(executed),
        "attention_sublayers": n_attention,
        "mlp_sublayers": n_mlp,
        "attention_macs_per_sublayer": attention,
        "mlp_macs_per_sublayer": mlp,
        "backbone_macs_per_token": n_attention * attention + n_mlp * mlp,
    }


def savings_report(vocab_size: int, target_vocab: int, hidden_size: int, *,
                   untied: bool = True, decode_macs: dict | None = None) -> dict:
    """Exact params / VRAM / lm_head MACs saved by V -> K rows (audit §4 formulas)."""
    v, k, h = int(vocab_size), int(target_vocab), int(hidden_size)
    if h <= 0 or not 0 < k <= v:
        raise PruneError(f"invalid pruning target: vocab_size={v} target_vocab={k} hidden_size={h}")
    removed = v - k
    dec = decode_macs or dory_decode_macs()
    backbone = int(dec["backbone_macs_per_token"])
    params_removed = (2 if untied else 1) * removed * h  # embeddings + lm_head matrices
    lm_saved = removed * h
    total_before = backbone + v * h
    return {
        "source_vocab_size": v,
        "target_vocab_size": k,
        "removed_rows": removed,
        "hidden_size": h,
        "tie_word_embeddings": not untied,
        "params_removed": params_removed,
        "logit_scale_params_removed": removed,
        "vram_saved_bytes": {
            "bf16": params_removed * 2,
            "int8": params_removed,
            "int4": params_removed // 2,
        },
        "vram_saved_gib": {
            "bf16": params_removed * 2 / GIB,
            "int8": params_removed / GIB,
            "int4": params_removed / 2 / GIB,
        },
        "matrix_params_each": {"before": v * h, "after": k * h},
        "lm_head_macs_saved_per_token": lm_saved,
        "backbone_macs_per_token": backbone,
        "lm_head_macs_saved_pct_of_total_decode_macs": lm_saved / total_before,
        "lm_head_share_of_decode_macs_before": v * h / total_before,
        "lm_head_share_of_decode_macs_after": k * h / (backbone + k * h),
        "decode_macs": dec,
    }


# ---------------------------------------------------------------- tokenizer.json helpers (pure, stdlib)
def inverse_vocab(vocab: dict[str, int]) -> dict[int, str]:
    """id -> token string; validates that ids are dense 0..V-1 (true for Dory)."""
    inv = {int(i): s for s, i in vocab.items()}
    if sorted(inv) != list(range(len(inv))):
        raise PruneError("tokenizer vocab ids are not dense 0..V-1; only dense vocabs are supported")
    return inv


def iter_merge_pairs(merges: Sequence[Any]) -> Iterator[tuple[str, str]]:
    """Yield (left, right) for merges given as 2-item lists (Dory) or 'a b' strings."""
    for merge in merges:
        if isinstance(merge, (list, tuple)):
            if len(merge) != 2:
                raise PruneError(f"malformed merge entry (expected 2 pieces): {merge!r}")
            yield str(merge[0]), str(merge[1])
        elif isinstance(merge, str):
            parts = merge.split(" ")
            if len(parts) != 2:
                raise PruneError(f"malformed merge entry (expected 'a b'): {merge!r}")
            yield parts[0], parts[1]
        else:
            raise PruneError(f"malformed merge entry: {merge!r}")


def count_dangling_merges(tok_obj: dict) -> int:
    """Merges whose left piece, right piece or merged result is missing from the vocab."""
    tokens = set(tok_obj["model"]["vocab"])
    return sum(1 for a, b in iter_merge_pairs(tok_obj["model"].get("merges", []))
               if a not in tokens or b not in tokens or (a + b) not in tokens)


def mandatory_ids(tok_obj: dict) -> set[int]:
    """Added tokens + single-byte (1-char) base tokens: the string-coverage guarantee."""
    added = {int(a["id"]) for a in tok_obj.get("added_tokens", [])}
    return added | {int(i) for s, i in tok_obj["model"]["vocab"].items() if len(s) == 1}


def old_to_new_map(keep_ids: Sequence[int]) -> dict[int, int]:
    """Ascending original id -> dense new id (spec §4.1)."""
    kept = sorted({int(i) for i in keep_ids})
    if not kept:
        raise PruneError("keep set is empty")
    return {old: new for new, old in enumerate(kept)}


def prune_tokenizer_json_dict(tok_obj: dict, keep_ids: Sequence[int]) -> dict:
    """Return a pruned copy of a BPE `tokenizer.json` object (the input is not mutated).

    - model.vocab: kept tokens only, ids remapped densely to 0..K-1 (ascending original id);
    - model.merges: original order and form preserved, but only entries whose left piece,
      right piece AND merged result are all kept (no dangling merge can remain);
    - added_tokens: same entries with remapped ids (every added token is mandatory);
    - everything else (normalizer, pre_tokenizer, post_processor, decoder, ByteLevel and
      `ignore_merges` settings) is carried over unchanged.
    """
    model = tok_obj.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise PruneError("tokenizer.json has no model.vocab")
    if model.get("type", "BPE") != "BPE":
        raise PruneError(f"only BPE tokenizers are supported (model.type={model.get('type')!r})")
    inv = inverse_vocab(model["vocab"])
    remap = old_to_new_map(keep_ids)
    unknown = sorted(set(remap) - set(inv))
    if unknown:
        raise PruneError(f"{len(unknown)} keep ids are not in the vocab (e.g. {unknown[:8]})")

    added = tok_obj.get("added_tokens", [])
    dropped = [a.get("content") for a in added if int(a["id"]) not in remap]
    if dropped:
        raise PruneError(f"{len(dropped)} added (mandatory) tokens are not kept, e.g. {dropped[:8]}")
    missing_bytes = sorted(mandatory_ids(tok_obj) - set(remap))
    if missing_bytes:
        raise PruneError(f"{len(missing_bytes)} mandatory (added + single-byte) tokens are not kept, "
                         f"e.g. ids {missing_bytes[:8]}; every byte must stay encodable")

    new_vocab = {inv[old]: remap[old] for old in sorted(remap)}
    for entry in added:  # an added token must sit in the vocab under its own content
        content, old = str(entry["content"]), int(entry["id"])
        if old in inv and inv[old] != content:
            raise PruneError(f"added token {content!r} (id {old}) differs from vocab entry {inv[old]!r}")
        new_vocab[content] = remap[old]
    kept_tokens = set(new_vocab)

    merges = model.get("merges") or []
    new_merges = [m for m, (x, y) in zip(merges, iter_merge_pairs(merges))
                  if x in kept_tokens and y in kept_tokens and (x + y) in kept_tokens]

    new = dict(tok_obj)
    new_model = dict(model)
    new_model["vocab"] = new_vocab
    new_model["merges"] = new_merges
    new["model"] = new_model
    new["added_tokens"] = [{**entry, "id": remap[int(entry["id"])]} for entry in added]
    verify_pruned_tokenizer(new)
    return new


def verify_pruned_tokenizer(tok_obj: dict) -> None:
    """Invariants of a rebuilt tokenizer.json; raises PruneError if any is broken."""
    vocab = tok_obj["model"]["vocab"]
    ids = sorted(int(i) for i in vocab.values())
    if ids != list(range(len(ids))):
        raise PruneError("pruned vocab ids are not dense 0..K-1")
    if len(set(vocab)) != len(vocab):
        raise PruneError("pruned vocab has duplicate token strings")
    dangling = count_dangling_merges(tok_obj)
    if dangling:
        raise PruneError(f"pruned tokenizer still has {dangling} dangling merges")
    for entry in tok_obj.get("added_tokens", []):
        if vocab.get(str(entry["content"])) != int(entry["id"]):
            raise PruneError(f"added token {entry.get('content')!r} is inconsistent with the pruned vocab")


def prune_tokenizer_config_dict(cfg_obj: dict, old_to_new: dict[int, int]) -> dict:
    """Remap the `added_tokens_decoder` keys (stringified ids); everything else is unchanged."""
    new = dict(cfg_obj)
    decoder = cfg_obj.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        remapped: dict[int, dict] = {}
        for key, value in decoder.items():
            old = int(key)
            if old not in old_to_new:
                raise PruneError(f"tokenizer_config.json: added token id {old} is not in the keep set")
            remapped[old_to_new[old]] = dict(value)
        new["added_tokens_decoder"] = {str(k): remapped[k] for k in sorted(remapped)}
    return new


def _remap_id(old_to_new: dict[int, int], value: int, where: str) -> int:
    if value < 0:  # -1 / -100 style "unset" sentinels
        return value
    if value not in old_to_new:
        raise PruneError(f"{where}: token id {value} is pruned; add it to the keep set")
    return old_to_new[value]


def remap_hf_config_dict(cfg_obj: dict, old_to_new: dict[int, int], *,
                         target_vocab: int | None = None) -> dict:
    """Copy of config.json / generation_config.json with token ids remapped.

    Every `*_token_id` (int or list of ints) must survive the prune (else PruneError);
    suppression lists are filtered to the kept ids; `vocab_size` is set to `target_vocab`.
    """
    new = dict(cfg_obj)
    for key, value in cfg_obj.items():
        if key.endswith("_token_id") and not isinstance(value, bool):
            if isinstance(value, int):
                new[key] = _remap_id(old_to_new, int(value), key)
            elif isinstance(value, list) and all(isinstance(x, int) for x in value):
                new[key] = [_remap_id(old_to_new, int(x), key) for x in value]
        elif key in ID_LIST_KEYS and isinstance(value, list):
            new[key] = [old_to_new[int(x)] for x in value if int(x) in old_to_new]
        elif key == "bad_words_ids" and isinstance(value, list):
            new[key] = [[old_to_new[int(x)] for x in row if int(x) in old_to_new]
                        for row in value if isinstance(row, list)]
            new[key] = [row for row in new[key] if row]
    if target_vocab is not None:
        new["vocab_size"] = int(target_vocab)
    return new


# ---------------------------------------------------------------- kept-set selection (audit §2)
def select_keep_ids(*, vocab_size: int, mandatory: set[int], ascii_ids: set[int],
                    train_counter: dict[int, int], target_vocab: int) -> list[int]:
    """Exact Step-1 selection (spec §2), returned in ascending original-id order.

    eligible = not mandatory and (ASCII/Python-safe or train_freq > 0), ranked by
    (-train_freq, id); kept(K) = mandatory UNION order[:K - len(mandatory)].
    """
    mandatory = set(mandatory)
    if not len(mandatory) <= target_vocab <= vocab_size:
        raise PruneError(f"target vocab {target_vocab} is outside [{len(mandatory)}, {vocab_size}]")
    eligible = [i for i in range(vocab_size)
                if i not in mandatory and (i in ascii_ids or train_counter.get(i, 0) > 0)]
    eligible.sort(key=lambda i: (-train_counter.get(i, 0), i))
    need = target_vocab - len(mandatory)
    if need > 0 and not eligible:
        raise PruneError(f"eligible pool ({len(eligible)}) is too small for K={target_vocab}")
    # Mirror the audit's slice: if the pool is smaller than K but non-empty, keep every
    # eligible id (the audit itself does not pad or reject this case).
    kept = mandatory | set(eligible[:need])
    return sorted(kept)


_AUDIT = None


def _load_audit():
    """The Step-1 audit script (stdlib at import): classifier + corpus helpers, shared as-is."""
    global _AUDIT
    if _AUDIT is None:
        if not AUDIT_SCRIPT.exists():
            raise PruneError(f"audit script not found: {AUDIT_SCRIPT}")
        spec = importlib.util.spec_from_file_location("f5_vocab_pruning_audit", AUDIT_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _AUDIT = module
    return _AUDIT


def vocab_classification(tok_obj: dict) -> dict:
    """Category per id from the audit's classifier -> {"cats": [...], "ascii_ids": set}."""
    audit = _load_audit()
    inv = inverse_vocab(tok_obj["model"]["vocab"])
    added_ids = {int(a["id"]) for a in tok_obj.get("added_tokens", [])}
    cats = [audit.classify(i, inv[i], added_ids)[0] for i in range(len(inv))]
    return {"cats": cats,
            "ascii_ids": {i for i, cat in enumerate(cats) if cat == "ascii_python_safe"}}


# Mirrors the TRAIN pool of scripts/f5_vocab_pruning_audit.py main() (selection only, no OOD).
TRAIN_SOURCES = (
    ("data/f1a/short_cot_sft_339.jsonl", ("system", "problem", "cot", "answer")),
    ("data/f1a/problems_v2.jsonl", ("problem",)),
    ("data/f3/f3_structural_noempty_260.jsonl", ("system", "problem", "cot", "answer")),
)


def compute_train_counter(tokenizer_json: Path) -> tuple[dict[int, int], dict]:
    """Train token counts over the audit's deduplicated train pool (needs `tokenizers`)."""
    audit = _load_audit()
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise PruneError(f"ranking the kept set needs the `tokenizers` package ({e}); "
                         "or pass --keep-ids-json") from e
    texts: list[str] = []
    per_source = {}
    for rel, fields in TRAIN_SOURCES:
        if not (audit.ROOT / rel).exists():
            raise PruneError(f"train corpus missing: {audit.ROOT / rel} (required to match the Step-1 audit)")
        found = audit.str_fields(audit.read_rows(rel), list(fields))
        per_source[rel] = len(found)
        texts.extend(found)
    unique = list(dict.fromkeys(t for t in texts if t))
    counter = audit.counter_from_texts(Tokenizer.from_file(str(tokenizer_json)), unique)
    return dict(counter), {"unique_texts": len(unique), "tokens": sum(counter.values()),
                           "unique_ids": len(counter), "texts_per_source": per_source}


def rank_keep_ids(tok_obj: dict, tokenizer_json: Path, target_vocab: int) -> tuple[list[int], dict]:
    """Kept ids by the audit's train-only ranking, plus a provenance block for the plan."""
    classification = vocab_classification(tok_obj)
    counter, train_info = compute_train_counter(Path(tokenizer_json))
    keep = select_keep_ids(vocab_size=len(tok_obj["model"]["vocab"]), mandatory=mandatory_ids(tok_obj),
                           ascii_ids=classification["ascii_ids"], train_counter=counter,
                           target_vocab=target_vocab)
    return keep, {"method": "train_freq_ranking", "target_vocab": target_vocab, "train": train_info}


def merge_tree_stats(tok_obj: dict, keep_ids: Sequence[int]) -> dict:
    """Audit §4 formability counts for a kept set.

    `formable` matches the audit (ANY recorded split has both constituents kept). A kept
    token can still be unbuildable when a constituent is itself only formable through pruned
    pieces, so the recursive count is reported too: those rows survive in the weights but the
    pruned BPE never emits them (text falls back to smaller kept pieces, spec §4.3).
    """
    vocab = tok_obj["model"]["vocab"]
    splits: dict[int, list[tuple[int, int]]] = {}
    for a, b in iter_merge_pairs(tok_obj["model"].get("merges", [])):
        if a in vocab and b in vocab and (a + b) in vocab:
            splits.setdefault(int(vocab[a + b]), []).append((int(vocab[a]), int(vocab[b])))
    kept = set(keep_ids)
    results = [i for i in kept if i in splits]
    formable = sum(1 for i in results if any(x in kept and y in kept for x, y in splits[i]))
    memo: dict[int, bool] = {}

    def buildable(i: int) -> bool:
        if i not in memo:
            memo[i] = i in kept and (not splits.get(i) or any(buildable(x) and buildable(y)
                                                               for x, y in splits[i]))
        return memo[i]

    recursive = sum(1 for i in results if buildable(i))
    return {"kept_merge_result_tokens": len(results), "formable": formable,
            "not_formable": len(results) - formable, "recursively_formable": recursive,
            "not_recursively_formable": len(results) - recursive}


def composition_stats(tok_obj: dict, keep_ids: Sequence[int]) -> dict:
    """Kept-set composition: mandatory / ASCII-Python-safe / non-ASCII train-positive."""
    cats = vocab_classification(tok_obj)["cats"]
    mandatory = mandatory_ids(tok_obj)
    kept = list(keep_ids)
    by_category = Counter(cats[i] for i in kept)
    return {
        "kept": len(kept),
        "mandatory": sum(1 for i in kept if i in mandatory),
        "ascii_python_safe": by_category.get("ascii_python_safe", 0),
        "non_ascii_train_positive": sum(1 for i in kept if i not in mandatory
                                        and cats[i] != "ascii_python_safe"),
        "by_category": dict(sorted(by_category.items())),
    }


# ---------------------------------------------------------------- Dory identity checks
def _check(name: str, expected: Any, actual: Any) -> dict:
    return {"name": name, "expected": expected, "actual": actual, "ok": actual == expected}


def dory_tokenizer_checks(tok_obj: dict) -> list[dict]:
    """Facts of the verified Dory tokenizer.json that a prune must preserve."""
    model, vocab = tok_obj["model"], tok_obj["model"]["vocab"]
    added = tok_obj.get("added_tokens", [])
    added_ids = sorted(int(a["id"]) for a in added)
    byte_ids = sorted(int(i) for s, i in vocab.items() if len(s) == 1 and int(i) not in set(added_ids))
    by_content = {str(a["content"]): int(a["id"]) for a in added}
    return [
        _check("model.type", "BPE", model.get("type")),
        _check("vocab_size", DORY.vocab_size, len(vocab)),
        _check("added_tokens_count", DORY.n_added_tokens, len(added)),
        _check("added_tokens_ids_are_0_999", True, added_ids == list(range(DORY.n_added_tokens))),
        _check("<think>_id", DORY.think_id, by_content.get("<think>")),
        _check("</think>_id", DORY.think_end_id, by_content.get("</think>")),
        _check("single_byte_token_count", DORY.n_single_byte_tokens, len(byte_ids)),
        _check("single_byte_token_ids_are_1000_1255", True,
               byte_ids == list(range(DORY.n_added_tokens, DORY.n_added_tokens + DORY.n_single_byte_tokens))),
        _check("byte_fallback", False, model.get("byte_fallback")),
    ]


def dory_config_checks(cfg_obj: dict) -> list[dict]:
    return [
        _check("config.hidden_size", DORY.hidden_size, cfg_obj.get("hidden_size")),
        _check("config.vocab_size", DORY.vocab_size, cfg_obj.get("vocab_size")),
        _check("config.tie_word_embeddings", DORY.tie_word_embeddings,
               bool(cfg_obj.get("tie_word_embeddings", False))),
    ]


def enforce_checks(checks: list[dict], strict: bool) -> None:
    failed = [c for c in checks if not c["ok"]]
    if failed and strict:
        detail = "; ".join(f"{c['name']}: expected {c['expected']!r}, got {c['actual']!r}" for c in failed)
        raise PruneError(f"input does not match the verified Dory 1.0 4B profile ({detail}). "
                         "Pass --allow-non-dory only for synthetic / non-Dory inputs.")


# ---------------------------------------------------------------- plan
@dataclass
class PrunePlan:
    """What both modes share: the keep set, the id remap and the rebuilt tokenizer files."""

    source_vocab_size: int
    target_vocab_size: int
    keep_ids: list[int]
    old_to_new: dict[int, int]
    pruned_tokenizer: dict
    pruned_tokenizer_config: dict | None
    checks: list[dict]
    selection: dict
    stats: dict
    special_tokens: dict[str, dict]
    config_ids: dict[str, dict]
    source: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "tool": TOOL,
            "schema_version": SCHEMA_VERSION,
            "spec": f"{SPEC_DOC} §4 (rebuild procedure)",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_vocab_size": self.source_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "removed_rows": self.source_vocab_size - self.target_vocab_size,
            "keep_order": "ascending_original_id: new embeddings/lm_head/logit_scale row i is the "
                          "original row keep_ids[i]; new ids are dense 0..K-1",
            "keep_ids": self.keep_ids,
            "keep_ids_sha256": keep_ids_digest(self.keep_ids),
            "old_to_new": self.old_to_new,
            "selection": self.selection,
            "tokenizer_stats": self.stats,
            "special_tokens": self.special_tokens,
            "config_token_ids": self.config_ids,
            "dory_checks": self.checks,
            "source": self.source,
        }


def keep_ids_digest(keep_ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(keep_ids)).encode()).hexdigest()


def build_prune_plan(tok_obj: dict, keep_ids: Sequence[int], *, tok_cfg_obj: dict | None = None,
                     source_cfg: dict | None = None, strict_dory: bool = True,
                     selection: dict | None = None) -> PrunePlan:
    """Validate the keep set against the tokenizer and build every derived artifact."""
    source_v = len(tok_obj["model"]["vocab"])
    remap = old_to_new_map(keep_ids)
    kept = sorted(remap)
    missing = sorted(mandatory_ids(tok_obj) - set(kept))
    if missing:
        raise PruneError(f"{len(missing)} mandatory tokens (added + single-byte) are not in the keep "
                         f"set, e.g. ids {missing[:10]}; every byte must stay encodable (spec §3)")
    checks = dory_tokenizer_checks(tok_obj)
    if source_cfg is not None:
        checks += dory_config_checks(source_cfg)
        if "vocab_size" in source_cfg and int(source_cfg["vocab_size"]) != source_v:
            raise PruneError(f"config.json vocab_size={source_cfg['vocab_size']} != tokenizer vocab "
                             f"({source_v})")
    enforce_checks(checks, strict_dory)

    pruned = prune_tokenizer_json_dict(tok_obj, kept)
    pruned_cfg = (prune_tokenizer_config_dict(tok_cfg_obj, remap)
                  if isinstance(tok_cfg_obj, dict) else None)
    config_ids = {}
    if source_cfg is not None:
        for key, value in source_cfg.items():
            if key.endswith("_token_id") and isinstance(value, (int, list)) and not isinstance(value, bool):
                config_ids[key] = {"before": value,
                                   "after": remap_hf_config_dict({key: value}, remap)[key]}
    special_tokens = {
        str(entry["content"]): {"old_id": int(entry["id"]), "new_id": remap[int(entry["id"])],
                               "special": bool(entry.get("special"))}
        for entry in tok_obj.get("added_tokens", [])
    }
    stats = {
        "vocab_size": len(pruned["model"]["vocab"]),
        "merges_before": len(tok_obj["model"].get("merges", [])),
        "merges_after": len(pruned["model"]["merges"]),
        "dangling_merges_before": count_dangling_merges(tok_obj),
        "dangling_merges_after": count_dangling_merges(pruned),
        "composition": composition_stats(tok_obj, kept),
        "merge_tree": merge_tree_stats(tok_obj, kept),
    }
    stats["merges_removed"] = stats["merges_before"] - stats["merges_after"]
    return PrunePlan(
        source_vocab_size=source_v, target_vocab_size=len(kept), keep_ids=kept, old_to_new=remap,
        pruned_tokenizer=pruned, pruned_tokenizer_config=pruned_cfg, checks=checks,
        selection=selection or {"method": "keep_ids_json"}, stats=stats,
        special_tokens=special_tokens, config_ids=config_ids,
    )


def load_keep_ids_json(path: Path) -> list[int]:
    """Accept a plain id list, or a plan / object carrying a `keep_ids` (or `kept_ids`) list."""
    obj = _load_json(path)
    if isinstance(obj, dict):
        obj = next((obj[k] for k in ("keep_ids", "kept_ids", "keep") if isinstance(obj.get(k), list)), None)
    if (not isinstance(obj, list) or not obj
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in obj)):
        raise PruneError(f"--keep-ids-json must be a JSON list of integer token ids: {path}")
    if len(set(obj)) != len(obj):
        raise PruneError(f"--keep-ids-json has duplicate ids: {path}")
    return sorted(int(x) for x in obj)


# ---------------------------------------------------------------- small file helpers
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PruneError(f"cannot read JSON {path}: {e}") from e


def _write_json(path: Path, obj: Any, *, ensure_ascii: bool = True) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=ensure_ascii)
        handle.write("\n")


def default_dory_tokenizer_path() -> Path:
    """Dory tokenizer.json from the local HF cache (nothing is downloaded)."""
    base = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{DORY.repo_id.replace('/', '--')}"
    snapshots = base / "snapshots"
    found = sorted(snapshots.glob("*/tokenizer.json")) if snapshots.exists() else []
    if not found:
        raise PruneError("Dory tokenizer.json not found in the HF cache; "
                         "pass --checkpoint-dir or --tokenizer-json")
    return found[0]


# ---------------------------------------------------------------- checkpoint I/O
def read_safetensors_header(path: Path) -> dict:
    """Parse a safetensors header with the stdlib (names / shapes / dtypes; no torch)."""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > 512 * 2 ** 20:
            raise PruneError(f"implausible safetensors header size in {path}")
        return json.loads(handle.read(length))


def header_nbytes(header: dict) -> int:
    """Sum of the tensor byte sizes described by a safetensors header."""
    total = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        size = _DTYPE_SIZES.get(str(info.get("dtype", "")).upper())
        if size is None:
            raise PruneError(f"unsupported tensor dtype {info.get('dtype')!r} for {name}")
        total += size * math.prod(info.get("shape", []))
    return total


def resolve_shards(checkpoint_dir: Path) -> tuple[dict[str, str] | None, list[Path]]:
    """(weight_map, or None for a single-file checkpoint; shard paths in a stable order)."""
    index = checkpoint_dir / INDEX_FILE
    if index.exists():
        weight_map = _load_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise PruneError(f"{index} has no weight_map")
        shards = [checkpoint_dir / name for name in sorted(set(weight_map.values()))]
    elif (checkpoint_dir / SINGLE_FILE).exists():
        weight_map, shards = None, [checkpoint_dir / SINGLE_FILE]
    else:
        raise PruneError(f"no {INDEX_FILE} or {SINGLE_FILE} in {checkpoint_dir}")
    missing = [str(p) for p in shards if not p.exists()]
    if missing:
        raise PruneError(f"shards listed in the index are missing: {missing}")
    return weight_map, shards


def detect_vocab_tensors(keys: Sequence[str]) -> dict[str, str | None]:
    """Embedding / lm_head / logit_scale tensor names, auto-detected from the checkpoint keys."""

    def first(candidates: Sequence[str]) -> str | None:
        return next((k for k in candidates if k in set(keys)), None)

    return {"embedding": first(EMBEDDING_KEY_CANDIDATES), "lm_head": first(LM_HEAD_KEY_CANDIDATES),
            "logit_scale": first(LOGIT_SCALE_KEY_CANDIDATES)}


class TorchSafetensorsIO:
    """The only place where torch / safetensors are imported.

    File / tensor API used by `prune_checkpoint` (any object with these methods works, which
    is how the unit tests drive the same code without torch):
      shard_keys(path), shard_metadata(path), shard_nbytes(path);
      open_shard(path) -> context manager with keys() / get_tensor(name);
      select_rows(t, rows) -> tensor with `rows` picked along dim 0 (same dtype);
      describe(t) -> {"shape", "dtype", "nbytes"}; tensors_equal(a, b);
      save_shard(tensors, path, metadata).
    """

    def __init__(self) -> None:
        try:
            import torch
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError as e:
            raise PruneError(f"`--mode prune` needs torch + safetensors installed ({e})") from e
        self._torch, self._open, self._save = torch, safe_open, save_file

    def shard_keys(self, path: Path) -> list[str]:
        return [k for k in read_safetensors_header(path) if k != "__metadata__"]

    def shard_metadata(self, path: Path) -> dict[str, str]:
        return read_safetensors_header(path).get("__metadata__") or {}

    def shard_nbytes(self, path: Path) -> int:
        return header_nbytes(read_safetensors_header(path))

    def open_shard(self, path: Path):
        return self._open(str(path), framework="pt", device="cpu")

    def select_rows(self, tensor, rows: Sequence[int]):
        index = self._torch.tensor(list(rows), dtype=self._torch.long)
        return tensor.index_select(0, index).contiguous()

    def describe(self, tensor) -> dict:
        return {"shape": [int(d) for d in tensor.shape],
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "nbytes": int(tensor.numel()) * int(tensor.element_size())}

    def tensors_equal(self, a, b) -> bool:
        return bool(self._torch.equal(a, b))

    def save_shard(self, tensors: dict, path: Path, metadata: dict[str, str]) -> None:
        self._save({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)


def _check_output_dir(checkpoint_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and not overwrite:
        raise PruneError(f"--output-dir already exists: {output_dir} (pass --overwrite to replace it)")
    if output_dir.exists() and not output_dir.is_dir():
        raise PruneError(f"--output-dir is not a directory: {output_dir}")
    if output_dir.resolve().is_relative_to(checkpoint_dir.resolve()):
        raise PruneError(f"--output-dir must not be the checkpoint dir or inside it: {output_dir}")


def _existing_ancestor(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _copy_side_files(tmp: Path, checkpoint_dir: Path) -> list[str]:
    """Copy every file that is neither a weight shard nor one this tool rewrites."""
    copied = []
    for path in sorted(checkpoint_dir.iterdir()):
        if path.is_file() and path.suffix != ".safetensors" and path.name not in REWRITTEN_FILES | REGENERATED_FILES:
            shutil.copy2(path, tmp / path.name)
            copied.append(path.name)
    return copied


def _load_source_tensor(io, name: str, weight_map: dict[str, str] | None, shards: list[Path], folder: Path):
    path = folder / weight_map[name] if weight_map else shards[0]
    with io.open_shard(path) as handle:
        return handle.get_tensor(name)


def prune_checkpoint(io, *, checkpoint_dir: Path, output_dir: Path, plan: PrunePlan,
                     source_cfg: dict, strict_dory: bool = True, overwrite: bool = False,
                     shard_size_bytes: int = DEFAULT_SHARD_BYTES,
                     log: Callable[[str], None] = _log) -> dict:
    """Rewrite the checkpoint with every vocab-sized tensor sliced to `plan.keep_ids`.

    Shards are re-packed under a byte cap (one input shard in memory at a time), the index is
    regenerated, and each pruned tensor is re-read and compared row-for-row with its source.
    Returns the manifest (also written to `output_dir / MANIFEST_FILE`).
    """
    checkpoint_dir, output_dir = Path(checkpoint_dir), Path(output_dir)
    _check_output_dir(checkpoint_dir, output_dir, overwrite)
    weight_map, shards = resolve_shards(checkpoint_dir)
    all_keys = sorted(weight_map) if weight_map else sorted(io.shard_keys(shards[0]))
    names = detect_vocab_tensors(all_keys)
    if names["embedding"] is None:
        raise PruneError(f"no embedding tensor in {checkpoint_dir} (looked for {EMBEDDING_KEY_CANDIDATES})")
    if names["lm_head"] is None:
        raise PruneError("no lm_head.weight in the checkpoint: this tool prunes untied Dory "
                         "checkpoints (tie_word_embeddings=False)")
    prunable = {k for k in names.values() if k}
    source_v = plan.source_vocab_size

    total_before = sum(io.shard_nbytes(p) for p in shards)
    free = shutil.disk_usage(_existing_ancestor(output_dir)).free
    if free < total_before:
        raise PruneError(f"not enough disk space for {output_dir}: need ~{total_before / GIB:.2f} GiB, "
                         f"have {free / GIB:.2f} GiB")

    tmp = output_dir.with_name(output_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    log(f"prune: {checkpoint_dir} -> {output_dir} (V={source_v:,} K={plan.target_vocab_size:,}; "
        f"slicing {sorted(prunable)})")
    try:
        metadata = next((m for m in (io.shard_metadata(p) for p in shards) if m), {})
        metadata = {"format": "pt", **metadata}
        weight_map_out: dict[str, str] = {}
        out_shards: list[dict] = []
        current: dict[str, Any] = {}
        size = {"shard": 0, "total": 0}
        before: dict[str, dict] = {}
        after: dict[str, dict] = {}

        def flush() -> None:
            if not current:
                return
            name = f"model-{len(out_shards) + 1:05d}.safetensors"
            io.save_shard(current, tmp / name, metadata)
            weight_map_out.update({k: name for k in current})
            out_shards.append({"name": name, "n_tensors": len(current), "bytes": size["shard"]})
            current.clear()
            size["shard"] = 0

        for path in shards:  # one input shard in memory at a time
            with io.open_shard(path) as handle:
                for key in sorted(handle.keys()):
                    tensor = handle.get_tensor(key)
                    before[key] = io.describe(tensor)
                    if key in prunable:
                        if before[key]["shape"][0] != source_v:
                            raise PruneError(f"{key} has {before[key]['shape'][0]} rows but the "
                                             f"tokenizer vocab is {source_v}")
                        tensor = io.select_rows(tensor, plan.keep_ids)
                        after[key] = io.describe(tensor)
                    nbytes = io.describe(tensor)["nbytes"]
                    current[key] = tensor
                    size["shard"] += nbytes
                    size["total"] += nbytes
                    if size["shard"] >= shard_size_bytes:
                        flush()
            log(f"  processed {path.name}")
        flush()
        if set(after) != prunable:
            raise PruneError(f"vocab tensors missing from the shards: {sorted(prunable - set(after))}")

        # --- verification pass over the written files (structure + pruned tensor contents)
        expected: dict[str, dict] = {**before, **after}
        leftover: list[str] = []
        counted = 0
        for info in out_shards:
            with io.open_shard(tmp / info["name"]) as handle:
                if set(handle.keys()) != {k for k, s in weight_map_out.items() if s == info["name"]}:
                    raise PruneError(f"shard {info['name']} does not hold exactly the tensors of the index")
                for key in handle.keys():
                    written = io.describe(handle.get_tensor(key))
                    if written != expected[key]:
                        raise PruneError(f"verification failed: {key} is {written}, expected {expected[key]}")
                    counted += written["nbytes"]
                    if key not in prunable and written["shape"] and written["shape"][0] == source_v:
                        leftover.append(key)
        if counted != size["total"]:
            raise PruneError(f"size accounting mismatch: tensors sum to {counted}, index says {size['total']}")
        if leftover and strict_dory:
            raise PruneError(f"unexpected tensors with {source_v} rows were left untouched: {leftover}")
        for key in sorted(prunable):
            source = _load_source_tensor(io, key, weight_map, shards, checkpoint_dir)
            expected_rows = io.select_rows(source, plan.keep_ids)
            with io.open_shard(tmp / weight_map_out[key]) as handle:
                if not io.tensors_equal(expected_rows, handle.get_tensor(key)):
                    raise PruneError(f"verification failed: {key} differs from the source rows at keep_ids")
        _write_json(tmp / INDEX_FILE, {"metadata": {"total_size": size["total"]},
                                       "weight_map": {k: weight_map_out[k] for k in sorted(weight_map_out)}})

        # --- tokenizer / config / side files
        _write_json(tmp / "tokenizer.json", plan.pruned_tokenizer, ensure_ascii=False)
        if plan.pruned_tokenizer_config is not None:
            _write_json(tmp / "tokenizer_config.json", plan.pruned_tokenizer_config, ensure_ascii=False)
        _write_json(tmp / "config.json",
                    remap_hf_config_dict(source_cfg, plan.old_to_new, target_vocab=plan.target_vocab_size))
        gen_path = checkpoint_dir / "generation_config.json"
        if gen_path.exists():
            _write_json(tmp / "generation_config.json",
                        remap_hf_config_dict(_load_json(gen_path), plan.old_to_new))
        added_path = checkpoint_dir / "added_tokens.json"
        if added_path.exists():
            _write_json(tmp / "added_tokens.json",
                        {k: plan.old_to_new[int(i)] for k, i in _load_json(added_path).items()
                         if int(i) in plan.old_to_new})
        copied = _copy_side_files(tmp, checkpoint_dir)

        savings = savings_report(source_v, plan.target_vocab_size, before[names["embedding"]]["shape"][1],
                                 decode_macs=dory_decode_macs(source_cfg))
        savings["measured"] = {
            "pruned_tensors_bytes_before": sum(before[k]["nbytes"] for k in prunable),
            "pruned_tensors_bytes_after": sum(after[k]["nbytes"] for k in prunable),
        }
        plan.source = {**plan.source, "checkpoint_dir": str(checkpoint_dir),
                       "index_sha256": sha256_file(checkpoint_dir / INDEX_FILE)
                       if (checkpoint_dir / INDEX_FILE).exists() else None}
        _write_json(tmp / PLAN_FILE, plan.to_json())
        _write_json(tmp / REPORT_FILE, savings)
        manifest = {
            "tool": TOOL,
            "tool_sha256": sha256_file(Path(__file__)),
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checkpoint_dir": str(checkpoint_dir),
            "output_dir": str(output_dir),
            "source_vocab_size": source_v,
            "target_vocab_size": plan.target_vocab_size,
            "keep_order": "ascending_original_id",
            "keep_ids_sha256": keep_ids_digest(plan.keep_ids),
            "tensors": {role: {"name": key, "before": before[key], "after": after.get(key)}
                        for role, key in names.items() if key},
            "source": {**plan.source,
                       "shards": [{"name": p.name, "bytes": p.stat().st_size} for p in shards],
                       "total_size_before": total_before},
            "output": {"shards": out_shards, "total_size": size["total"], "index": INDEX_FILE,
                       "files_copied_unchanged": copied},
            "savings": savings,
            "dory_checks": plan.checks,
            "verification": {"pruned_tensors_match_source_rows": True,
                             "tensors_checked": len(expected),
                             "leftover_vocab_shaped_tensors": leftover},
            "plan_file": PLAN_FILE,
            "report_file": REPORT_FILE,
        }
        _write_json(tmp / MANIFEST_FILE, manifest)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        tmp.rename(output_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log(f"done: {len(out_shards)} shard(s), {size['total'] / GIB:.2f} GiB "
        f"(-{(total_before - size['total']) / GIB:.3f} GiB); manifest: {output_dir / MANIFEST_FILE}")
    return manifest


# ---------------------------------------------------------------- CLI
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL,
        description="F5 vocab pruning for the Dory 1.0 4B checkpoint: kept-set selection, old->new "
                    "id remap, tokenizer.json rebuild and untied embedding / lm_head row surgery.",
        epilog="torch / safetensors are imported only by --mode prune; --help, --dry-run-plan and "
               "--mode plan with --keep-ids-json need the Python stdlib alone.",
    )
    parser.add_argument("--mode", choices=("plan", "prune"), default="plan",
                        help="plan: keep set + id remap + pruned tokenizer + savings report (no "
                             "torch); prune: also rewrite the checkpoint weights (default: plan)")
    parser.add_argument("--dry-run-plan", action="store_true",
                        help="savings report from the verified Dory constants only "
                             "(no tokenizer, no weights, no corpora)")
    parser.add_argument("--checkpoint-dir", help="HF checkpoint dir (plan: reads the JSON files; "
                                                 "prune: also the safetensors weights)")
    parser.add_argument("--output-dir", help="where the plan / pruned checkpoint is written")
    parser.add_argument("--tokenizer-json",
                        help="tokenizer.json (default: --checkpoint-dir/tokenizer.json, else the local HF cache)")
    parser.add_argument("--tokenizer-config-json",
                        help="tokenizer_config.json (default: next to the tokenizer)")
    parser.add_argument("--config-json", help="config.json (default: next to the tokenizer)")
    parser.add_argument("--keep-ids-json",
                        help="JSON list of original token ids to keep (default: the audit's train-frequency ranking)")
    parser.add_argument("--plan-json", help=f"reuse keep_ids from a {PLAN_FILE} written by --mode plan "
                                            "(its tokenizer sha256 must match)")
    parser.add_argument("--target-vocab", type=int, default=None,
                        help=f"K, the kept vocab size (default {DEFAULT_TARGET_VOCAB}; must agree with "
                             "--keep-ids-json / --plan-json when both are given)")
    parser.add_argument("--allow-non-dory", action="store_true",
                        help="skip the strict Dory 1.0 4B identity checks (synthetic / non-Dory inputs)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing --output-dir (prune mode)")
    parser.add_argument("--shard-size-gib", type=float, default=2.0,
                        help="output shard byte cap (default 2; bounds peak RAM)")
    return parser


def _resolve_input_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    if args.checkpoint_dir:
        base = Path(args.checkpoint_dir)
        if not base.is_dir():
            raise PruneError(f"--checkpoint-dir is not a directory: {base}")
        tokenizer = Path(args.tokenizer_json) if args.tokenizer_json else base / "tokenizer.json"
        config = Path(args.config_json) if args.config_json else base / "config.json"
        tokenizer_config = (Path(args.tokenizer_config_json) if args.tokenizer_config_json
                            else base / "tokenizer_config.json")
    elif args.tokenizer_json:
        tokenizer = Path(args.tokenizer_json)
        config = Path(args.config_json) if args.config_json else tokenizer.with_name("config.json")
        tokenizer_config = (Path(args.tokenizer_config_json) if args.tokenizer_config_json
                            else tokenizer.with_name("tokenizer_config.json"))
    else:
        tokenizer = default_dory_tokenizer_path()
        config, tokenizer_config = tokenizer.with_name("config.json"), tokenizer.with_name("tokenizer_config.json")
    pick = lambda p: p if p.exists() else None  # noqa: E731
    return {"tokenizer": pick(tokenizer), "config": pick(config), "tokenizer_config": pick(tokenizer_config)}


def _load_tokenizer_objects(paths: dict) -> tuple[dict, dict | None, dict | None]:
    if paths["tokenizer"] is None:
        raise PruneError("tokenizer.json not found; pass --checkpoint-dir or --tokenizer-json")
    tokenizer = _load_json(paths["tokenizer"])
    if not isinstance(tokenizer, dict) or not isinstance(tokenizer.get("model"), dict):
        raise PruneError(f"{paths['tokenizer']} is not a tokenizer.json")
    config = _load_json(paths["config"]) if paths["config"] else None
    tokenizer_config = _load_json(paths["tokenizer_config"]) if paths["tokenizer_config"] else None
    if config is not None and not isinstance(config, dict):
        raise PruneError(f"{paths['config']} is not a JSON object")
    return tokenizer, tokenizer_config, config


def _resolve_keep_ids(args: argparse.Namespace, tok_obj: dict, tokenizer_path: Path) -> tuple[list[int], dict]:
    if args.plan_json and args.keep_ids_json:
        raise PruneError("pass either --plan-json or --keep-ids-json, not both")
    if args.plan_json:
        plan_obj = _load_json(Path(args.plan_json))
        keep = plan_obj.get("keep_ids") if isinstance(plan_obj, dict) else None
        if not isinstance(keep, list):
            raise PruneError(f"{args.plan_json} is not a plan file (no keep_ids)")
        recorded = plan_obj.get("source", {}).get("tokenizer_json_sha256")
        if recorded != sha256_file(tokenizer_path):
            raise PruneError(f"{args.plan_json} was built for a different tokenizer.json")
        return sorted(int(x) for x in keep), {"method": "plan_json", "path": str(args.plan_json)}
    if args.keep_ids_json:
        return load_keep_ids_json(Path(args.keep_ids_json)), {"method": "keep_ids_json",
                                                               "path": str(args.keep_ids_json)}
    target = args.target_vocab or DEFAULT_TARGET_VOCAB
    return rank_keep_ids(tok_obj, tokenizer_path, target)


def _plan_from_args(args: argparse.Namespace, paths: dict) -> PrunePlan:
    tok_obj, tok_cfg, config = _load_tokenizer_objects(paths)
    keep, selection = _resolve_keep_ids(args, tok_obj, paths["tokenizer"])
    if args.target_vocab is not None and len(keep) != args.target_vocab:
        raise PruneError(f"--target-vocab {args.target_vocab} != {len(keep)} ids in the keep set")
    plan = build_prune_plan(tok_obj, keep, tok_cfg_obj=tok_cfg, source_cfg=config,
                            strict_dory=not args.allow_non_dory, selection=selection)
    plan.source = {
        "tokenizer_json": str(paths["tokenizer"]),
        "tokenizer_json_sha256": sha256_file(paths["tokenizer"]),
        "tokenizer_config_json_sha256": (sha256_file(paths["tokenizer_config"])
                                         if paths["tokenizer_config"] else None),
        "config_json_sha256": sha256_file(paths["config"]) if paths["config"] else None,
        "audit": AUDIT_DOC,
        "spec": SPEC_DOC,
    }
    return plan


def _savings_for(plan: PrunePlan, config: dict | None) -> dict:
    hidden = config.get("hidden_size") if isinstance(config, dict) else None
    untied = not bool(config.get("tie_word_embeddings")) if isinstance(config, dict) else True
    return savings_report(plan.source_vocab_size, plan.target_vocab_size,
                          int(hidden) if isinstance(hidden, int) else DORY.hidden_size, untied=untied)


def cmd_dry_run_plan(args: argparse.Namespace) -> int:
    target = args.target_vocab or DEFAULT_TARGET_VOCAB
    report = {
        "tool": TOOL,
        "mode": "dry-run-plan",
        "profile": "Dory 1.0 4B verified constants (no tokenizer / weights / corpora read)",
        "config": asdict(DORY),
        "target_vocab": target,
        "savings": savings_report(DORY.vocab_size, target, DORY.hidden_size),
        "candidates": {str(k): savings_report(DORY.vocab_size, k, DORY.hidden_size) for k in CANDIDATE_SIZES},
        "audit": AUDIT_DOC,
    }
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_json(out / REPORT_FILE, report)
    print(json.dumps(report, indent=2))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    paths = _resolve_input_paths(args)
    plan = _plan_from_args(args, paths)
    savings = _savings_for(plan, _load_json(paths["config"]) if paths["config"] else None)
    if not args.output_dir:
        print(json.dumps({k: v for k, v in plan.to_json().items() if k not in ("keep_ids", "old_to_new")},
                         indent=2))
        return 0
    out = Path(args.output_dir)
    if out.resolve() == paths["tokenizer"].parent.resolve():
        raise PruneError(f"--output-dir is the tokenizer's own folder; the pruned tokenizer.json "
                         f"would overwrite the source ({paths['tokenizer']})")
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "tokenizer.json", plan.pruned_tokenizer, ensure_ascii=False)
    if plan.pruned_tokenizer_config is not None:
        _write_json(out / "tokenizer_config.json", plan.pruned_tokenizer_config, ensure_ascii=False)
    _write_json(out / PLAN_FILE, plan.to_json())
    _write_json(out / REPORT_FILE, {**savings, "plan_file": PLAN_FILE})
    _log(f"plan: V={plan.source_vocab_size:,} K={plan.target_vocab_size:,} "
         f"merges {plan.stats['merges_before']:,}->{plan.stats['merges_after']:,} "
         f"params_removed={savings['params_removed']:,} "
         f"BF16={savings['vram_saved_gib']['bf16']:.3f} GiB")
    _log(f"wrote {out / PLAN_FILE}, {out / REPORT_FILE}, {out / 'tokenizer.json'}")
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    if not args.checkpoint_dir or not args.output_dir:
        raise PruneError("--mode prune needs --checkpoint-dir and --output-dir")
    paths = _resolve_input_paths(args)
    if paths["config"] is None:
        raise PruneError(f"config.json is required for --mode prune ({args.checkpoint_dir})")
    if paths["tokenizer_config"] is None:
        _log("note: no tokenizer_config.json beside the tokenizer; only tokenizer.json is rewritten")
    plan = _plan_from_args(args, paths)
    io = TorchSafetensorsIO()  # torch / safetensors are imported here, and only here
    manifest = prune_checkpoint(
        io, checkpoint_dir=Path(args.checkpoint_dir), output_dir=Path(args.output_dir), plan=plan,
        source_cfg=_load_json(paths["config"]), strict_dory=not args.allow_non_dory,
        overwrite=args.overwrite, shard_size_bytes=int(args.shard_size_gib * GIB))
    savings = manifest["savings"]
    _log(f"pruned: V={manifest['source_vocab_size']:,} K={manifest['target_vocab_size']:,} "
         f"params_removed={savings['params_removed']:,} BF16={savings['vram_saved_gib']['bf16']:.3f} GiB")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _build_arg_parser().parse_args(argv)
    try:
        if args.dry_run_plan:
            if args.checkpoint_dir or args.mode == "prune":
                raise PruneError("--dry-run-plan takes no --checkpoint-dir and is not --mode prune")
            return cmd_dry_run_plan(args)
        return cmd_prune(args) if args.mode == "prune" else cmd_plan(args)
    except PruneError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
