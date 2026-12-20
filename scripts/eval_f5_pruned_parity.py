#!/usr/bin/env python3
"""F5 Step 3: parity verification for a pruned Dory checkpoint (plan-driven).

Compares an original Dory 1.0 4B checkpoint with its F5-pruned counterpart using the
``f5_prune_plan.json`` written by ``scripts/f5_prune_dory_checkpoint.py --mode plan``.

Two modes:

  * ``--dry-run`` (default, CPU, stdlib only, torch/transformers never imported):
      - plan consistency: K == len(keep_ids), keep_ids sorted/unique/in range,
        old_to_new is exactly the dense ascending bijection 0..K-1, keep_ids_sha256,
        removed_rows and tokenizer_stats agree with the plan;
      - tokenizer: the kept vocab is dense, every mandatory (added + single-byte) id is
        kept, every kept id exists in the source vocab, special-token ids are preserved;
      - byte-level round-trip: encode -> decode reproduces the input bytes for sample
        texts (ASCII, accents, emoji, code, whitespace), on the ORIGINAL tokenizer and
        on the pruned one (read from --pruned, else rebuilt from the plan's keep_ids);
      - if a pruned checkpoint is given: its tokenizer.json must equal the rebuilt one
        and its config.json vocab_size / *_token_id must match the plan.

  * real mode (needs ``--original``, ``--pruned`` and torch + transformers, lazily
    imported): loads both models, builds prompts out of kept-vocabulary tokens and
    reports next-token top-1 agreement plus the max absolute logit difference over the
    kept vocabulary (original logits re-indexed by keep_ids vs pruned logits).

Usage:
  python scripts/eval_f5_pruned_parity.py --dry-run --plan data/f5/prune_plan_32k.json
  python scripts/eval_f5_pruned_parity.py --dry-run --plan data/f5/prune_plan_32k.json --original ORIG_DIR --pruned PRUNED_DIR
  python scripts/eval_f5_pruned_parity.py --plan data/f5/prune_plan_32k.json --original ORIG_DIR --pruned PRUNED_DIR --device cuda

Exit code: 0 when every check passes, 1 on a failed check or an expected input error.
The JSON report is printed on stdout; errors go to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

TOOL = "scripts/eval_f5_pruned_parity.py"
SCHEMA_VERSION = 1
DEFAULT_MAX_LOGIT_DIFF = 1e-2
DEFAULT_MIN_TOP1_AGREEMENT = 1.0
DEFAULT_N_PROMPTS = 8
DEFAULT_PROMPT_SEED = 0
ROUNDTRIP_TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "def f(x):\n    return {'k': [x, x + 1]}  # comment\n",
    "Ação, coração, não: acentuação em português.",
    "Emoji: 🚀🧠 and CJK: 統計学習 · Greek: αβγ",
    "  leading and trailing whitespace\twith tabs\r\nand CRLF  ",
    "",
)


class ParityError(ValueError):
    """Expected, user-facing failure: bad input or a violated parity invariant."""


# ---------------------------------------------------------------- small helpers
def _load_json(path: Path) -> object:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ParityError(f"cannot read JSON {path}: {e}") from e


def keep_ids_digest(keep_ids: list[int]) -> str:
    """Same digest as scripts/f5_prune_dory_checkpoint.py: sha256 of the JSON id list."""
    return hashlib.sha256(json.dumps([int(i) for i in keep_ids]).encode()).hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check(name: str, ok: bool, detail: str = "", *, skipped: bool = False) -> dict:
    return {"name": name, "ok": bool(ok), "skipped": bool(skipped), "detail": detail}


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.4f}%"


# ---------------------------------------------------------------- plan validation
def validate_plan(plan: object) -> dict:
    """Structural invariants of an f5_prune_plan.json; raises ParityError when broken.

    Returns a short summary (V, K, removed rows, digest).
    """
    if not isinstance(plan, dict):
        raise ParityError("plan is not a JSON object")
    missing = [k for k in ("source_vocab_size", "target_vocab_size", "keep_ids", "old_to_new",
                           "keep_ids_sha256", "removed_rows") if k not in plan]
    if missing:
        raise ParityError(f"plan is missing required keys: {missing}")
    source_v = plan["source_vocab_size"]
    target_k = plan["target_vocab_size"]
    if not _is_int(source_v) or source_v <= 0:
        raise ParityError(f"source_vocab_size is not a positive int: {source_v!r}")
    if not _is_int(target_k) or not 0 < target_k <= source_v:
        raise ParityError(f"target_vocab_size is outside (0, source_vocab_size]: {target_k!r}")

    keep = plan["keep_ids"]
    if not isinstance(keep, list) or not keep or not all(_is_int(i) for i in keep):
        raise ParityError("keep_ids is not a non-empty list of integer ids")
    if len(set(keep)) != len(keep):
        raise ParityError("keep_ids has duplicate ids")
    if keep != sorted(keep):
        raise ParityError("keep_ids is not in ascending original-id order")
    if not all(0 <= i < source_v for i in keep):
        raise ParityError(f"keep_ids has ids outside [0, {source_v})")
    if len(keep) != target_k:
        raise ParityError(f"target_vocab_size {target_k} != {len(keep)} ids in keep_ids")

    if plan["removed_rows"] != source_v - target_k:
        raise ParityError(f"removed_rows {plan['removed_rows']!r} != {source_v} - {target_k}")

    remap = plan["old_to_new"]
    if not isinstance(remap, dict):
        raise ParityError("old_to_new is not a JSON object")
    try:
        remap = {int(k): int(v) for k, v in remap.items()}
    except (TypeError, ValueError) as e:
        raise ParityError(f"old_to_new has non-integer keys/values: {e}") from e
    if len(remap) != len(plan["old_to_new"]):
        raise ParityError("old_to_new has colliding keys after int conversion")
    if set(remap) != set(keep):
        missing_ids = sorted(set(keep) - set(remap))
        extra_ids = sorted(set(remap) - set(keep))
        raise ParityError(f"old_to_new keys differ from keep_ids (missing {missing_ids[:8]}, "
                          f"extra {extra_ids[:8]})")
    if sorted(remap.values()) != list(range(target_k)):
        raise ParityError("old_to_new values are not exactly the dense range 0..K-1")
    expected = {old: new for new, old in enumerate(keep)}
    wrong = [old for old in keep if remap[old] != expected[old]][:8]
    if wrong:
        raise ParityError(f"old_to_new is not the ascending-order remap (e.g. ids {wrong})")

    if plan["keep_ids_sha256"] != keep_ids_digest(keep):
        raise ParityError("keep_ids_sha256 does not match keep_ids")

    stats = plan.get("tokenizer_stats")
    if isinstance(stats, dict) and "vocab_size" in stats and stats["vocab_size"] != target_k:
        raise ParityError(f"tokenizer_stats.vocab_size {stats['vocab_size']} != {target_k}")
    return {"source_vocab_size": source_v, "target_vocab_size": target_k,
            "removed_rows": source_v - target_k, "keep_ids_sha256": plan["keep_ids_sha256"]}


def _plan_checks(plan: dict) -> list[dict]:
    summary = validate_plan(plan)
    keep = [int(i) for i in plan["keep_ids"]]
    remap = {int(k): int(v) for k, v in plan["old_to_new"].items()}
    checks = [
        _check("plan.structure", True,
               f"V={summary['source_vocab_size']:,} K={summary['target_vocab_size']:,} "
               f"removed={summary['removed_rows']:,}"),
        _check("plan.keep_ids_ascending_unique",
               keep == sorted(set(keep)) and all(0 <= i < summary["source_vocab_size"] for i in keep),
               f"{len(keep):,} ids"),
        _check("plan.old_to_new_bijection",
               set(remap) == set(keep) and sorted(remap.values()) == list(range(len(keep)))
               and all(remap[old] == new for new, old in enumerate(keep)),
               "kept id -> dense 0..K-1 in ascending original-id order"),
        _check("plan.keep_ids_sha256", plan["keep_ids_sha256"] == keep_ids_digest(keep),
               str(plan["keep_ids_sha256"])),
        _check("plan.removed_rows", plan["removed_rows"] == summary["removed_rows"],
               f"{plan['removed_rows']:,} rows"),
    ]
    stats = plan.get("tokenizer_stats")
    checks.append(_check("plan.tokenizer_stats",
                         not isinstance(stats, dict) or stats.get("vocab_size") == len(keep),
                         f"vocab_size={stats.get('vocab_size') if isinstance(stats, dict) else 'n/a'}"))
    return checks


# ---------------------------------------------------------------- byte-level BPE (stdlib)
def _byte_to_char() -> dict[int, str]:
    """GPT-2 ByteLevel alphabet: byte -> printable unicode char."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_TO_CHAR = _byte_to_char()
_CHAR_TO_BYTE = {c: b for b, c in _BYTE_TO_CHAR.items()}


def added_contents(tok: dict) -> set[str]:
    return {str(a["content"]) for a in tok.get("added_tokens", [])}


def mandatory_ids(tok: dict) -> set[int]:
    """Added-token ids plus every single-character (byte) token: the coverage guarantee."""
    added = {int(a["id"]) for a in tok.get("added_tokens", [])}
    return added | {int(i) for s, i in tok["model"]["vocab"].items() if len(s) == 1}


def _merge_pairs(merges) -> list[tuple[str, str]]:
    pairs = []
    for m in merges:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            pairs.append((str(m[0]), str(m[1])))
        elif isinstance(m, str) and len(m.split(" ")) == 2:
            a, b = m.split(" ")
            pairs.append((a, b))
        else:
            raise ParityError(f"malformed merge entry: {m!r}")
    return pairs


def derive_pruned_tokenizer(tok: dict, keep_ids) -> dict:
    """Rebuild tokenizer.json for `keep_ids` (same rule as scripts/f5_prune_dory_checkpoint.py)."""
    model = tok.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise ParityError("tokenizer.json has no model.vocab")
    if model.get("type", "BPE") != "BPE":
        raise ParityError(f"only BPE tokenizers are supported (model.type={model.get('type')!r})")
    vocab = model["vocab"]
    inv = {int(i): s for s, i in vocab.items()}
    if sorted(inv) != list(range(len(inv))):
        raise ParityError("source vocab ids are not dense 0..V-1")
    keep = sorted({int(i) for i in keep_ids})
    if not keep:
        raise ParityError("keep set is empty")
    unknown = [i for i in keep if i not in inv]
    if unknown:
        raise ParityError(f"{len(unknown)} keep ids are not in the source vocab (e.g. {unknown[:8]})")
    remap = {old: new for new, old in enumerate(keep)}
    missing = sorted(mandatory_ids(tok) - set(keep))
    if missing:
        raise ParityError(f"{len(missing)} mandatory (added + single-byte) tokens are not kept, "
                          f"e.g. ids {missing[:8]}")
    new_vocab = {inv[old]: remap[old] for old in keep}
    for entry in tok.get("added_tokens", []):
        new_vocab[str(entry["content"])] = remap[int(entry["id"])]
    kept_tokens = set(new_vocab)
    merges = model.get("merges") or []
    new_merges = [m for m, (a, b) in zip(merges, _merge_pairs(merges))
                  if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens]
    new = dict(tok)
    new_model = dict(model)
    new_model["vocab"] = new_vocab
    new_model["merges"] = new_merges
    new["model"] = new_model
    new["added_tokens"] = [{**entry, "id": remap[int(entry["id"])]}
                           for entry in tok.get("added_tokens", [])]
    return new


def _split_added(text: str, added: set[str]) -> list[tuple[bool, str]]:
    """Split text into (is_added_token, chunk) parts, longest added token first."""
    if not added:
        return [(False, text)]
    ordered = sorted(added, key=len, reverse=True)
    parts: list[tuple[bool, str]] = []
    buf, i = "", 0
    while i < len(text):
        match = next((a for a in ordered if a and text.startswith(a, i)), None)
        if match:
            if buf:
                parts.append((False, buf))
                buf = ""
            parts.append((True, match))
            i += len(match)
        else:
            buf += text[i]
            i += 1
    if buf:
        parts.append((False, buf))
    return parts


def _encode_segment(segment: str, vocab: dict[str, int], ranks: dict[tuple[str, str], int]) -> list[str]:
    symbols = [_BYTE_TO_CHAR[b] for b in segment.encode("utf-8")]
    while len(symbols) > 1:
        best = None
        for left, right in zip(symbols, symbols[1:]):
            rank = ranks.get((left, right))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, left, right)
        if best is None:
            break
        _, a, b = best
        merged, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    missing = [s for s in symbols if s not in vocab]
    if missing:
        raise ParityError(f"{len(missing)} encoded pieces are not in the vocab (e.g. {missing[:4]})")
    return symbols


def bpe_encode(text: str, tok: dict) -> list[str]:
    """Byte-level BPE encode (no regex pre-tokenizer): added tokens are matched literally."""
    vocab = tok["model"]["vocab"]
    ranks = {pair: rank for rank, pair in enumerate(_merge_pairs(tok["model"].get("merges") or []))}
    added = added_contents(tok)
    pieces: list[str] = []
    for is_added, chunk in _split_added(text, added):
        pieces.extend([chunk] if is_added else _encode_segment(chunk, vocab, ranks))
    return pieces


def decode_pieces(pieces, tok: dict) -> bytes:
    """ByteLevel decode: added tokens are literal text, everything else maps char -> byte."""
    added = added_contents(tok)
    out = bytearray()
    for piece in pieces:
        if piece in added:
            out.extend(piece.encode("utf-8"))
            continue
        for ch in piece:
            if ch not in _CHAR_TO_BYTE:
                raise ParityError(f"token piece {piece!r} is not byte-level decodable")
            out.append(_CHAR_TO_BYTE[ch])
    return bytes(out)


def roundtrip(texts, tok: dict) -> list[dict]:
    """encode -> decode per text; every result must reproduce the exact input bytes."""
    results = []
    for text in texts:
        pieces = bpe_encode(text, tok)
        decoded = decode_pieces(pieces, tok)
        results.append({"text": text, "pieces": len(pieces),
                        "ok": decoded == text.encode("utf-8"),
                        "decoded": decoded.decode("utf-8", "replace") if decoded != text.encode("utf-8") else None})
    return results


def decoder_coverage(tok: dict, keep_ids) -> tuple[int, list[int]]:
    """How many kept token strings the ByteLevel decoder can turn back into bytes."""
    inv = {int(i): s for s, i in tok["model"]["vocab"].items()}
    added = added_contents(tok)
    ok, bad = 0, []
    for old in keep_ids:
        token = inv[int(old)]
        if token in added or all(ch in _CHAR_TO_BYTE for ch in token):
            ok += 1
        else:
            bad.append(int(old))
    return ok, bad


# ---------------------------------------------------------------- dry run
def _resolve_tokenizer_path(args, plan: dict) -> Path | None:
    candidates = []
    if args.tokenizer_json:
        candidates.append(Path(args.tokenizer_json))
    if args.original:
        candidates.append(Path(args.original) / "tokenizer.json")
    source = plan.get("source") if isinstance(plan.get("source"), dict) else {}
    if source.get("tokenizer_json"):
        candidates.append(Path(str(source["tokenizer_json"])))
    return next((p for p in candidates if p.is_file()), None)


def _tokenizer_checks(tok_path: Path | None, plan: dict, pruned_dir: Path | None) -> list[dict]:
    if tok_path is None:
        return [_check("tokenizer.source_loaded", False, "no tokenizer.json found", skipped=True)]
    tok = _load_json(tok_path)
    if not isinstance(tok, dict) or not isinstance(tok.get("model"), dict):
        raise ParityError(f"{tok_path} is not a tokenizer.json")
    keep = [int(i) for i in plan["keep_ids"]]
    remap = {int(k): int(v) for k, v in plan["old_to_new"].items()}
    vocab = tok["model"]["vocab"]
    checks = [
        _check("tokenizer.source_loaded", True, str(tok_path)),
        _check("tokenizer.source_vocab_matches_plan", len(vocab) == plan["source_vocab_size"],
               f"vocab={len(vocab):,} plan={plan['source_vocab_size']:,}"),
    ]
    recorded = (plan.get("source") or {}).get("tokenizer_json_sha256")
    if recorded:
        actual = hashlib.sha256(tok_path.read_bytes()).hexdigest()
        checks.append(_check("tokenizer.source_sha256", actual == recorded,
                             f"{actual[:16]}... vs plan {str(recorded)[:16]}..."))
    mandatory = mandatory_ids(tok)
    missing = sorted(mandatory - set(keep))
    checks.append(_check("tokenizer.mandatory_ids_kept", not missing,
                         f"{len(mandatory)} mandatory ids, missing {missing[:8]}"))
    unknown = sorted(set(keep) - set(vocab.values()))
    checks.append(_check("tokenizer.keep_ids_in_source_vocab", not unknown,
                         f"unknown ids {unknown[:8]}"))
    inv = {int(i): s for s, i in vocab.items()}
    dense = sorted(remap.values()) == list(range(len(keep)))
    order_ok = all(remap[old] == new for new, old in enumerate(keep))
    checks.append(_check("tokenizer.old_to_new_bijection", dense and order_ok,
                         "kept ids map onto dense 0..K-1 in ascending order"))

    specials = plan.get("special_tokens") if isinstance(plan.get("special_tokens"), dict) else {}
    keep_set = set(keep)
    preserved, shifted, moved = True, True, []
    for entry in specials.values():
        old, new = int(entry.get("old_id", -1)), int(entry.get("new_id", -1))
        if old not in remap or remap[old] != new:
            preserved = False
            moved.append((old, new))
        # expected shift: every pruned id below `old` moves it down by one
        if old >= 0 and new != old - sum(1 for i in range(old) if i not in keep_set):
            shifted = False
            moved.append((old, new, "unexpected shift"))
    required = {c: e for c, e in specials.items()
                if c in ("<unk>", "<s>", "</s>", "<pad>")
                or c.strip() in ("think", "think_end")}
    required_preserved = all(int(e["new_id"]) == int(e["old_id"]) for e in required.values())
    checks.append(_check("tokenizer.special_tokens_consistent", preserved,
                         f"{len(specials)} entries, inconsistent {moved[:8]}"))
    checks.append(_check("tokenizer.special_tokens_expected_shift", shifted,
                         f"{len(specials)} entries, unexpected {moved[:8]}"))
    checks.append(_check("tokenizer.required_special_ids_preserved", required_preserved,
                         f"required {sorted(required)}"))

    # pruned tokenizer: read from --pruned when present, else rebuild from the plan
    pruned_tok = None
    origin = "rebuilt from keep_ids"
    if pruned_dir is not None and (Path(pruned_dir) / "tokenizer.json").is_file():
        pruned_tok = _load_json(Path(pruned_dir) / "tokenizer.json")
        origin = str(Path(pruned_dir) / "tokenizer.json")
    try:
        rebuilt = derive_pruned_tokenizer(tok, keep)
    except ParityError as e:
        checks.append(_check("tokenizer.pruned_rebuild", False, str(e)))
        return checks
    checks.append(_check("tokenizer.pruned_rebuild", True,
                         f"K={len(rebuilt['model']['vocab']):,}, merges={len(rebuilt['model']['merges']):,}"))
    if pruned_tok is not None:
        same = (pruned_tok.get("model", {}).get("vocab") == rebuilt["model"]["vocab"]
                and _merge_pairs(pruned_tok.get("model", {}).get("merges") or [])
                == _merge_pairs(rebuilt["model"]["merges"])
                and [{k: a[k] for k in ("id", "content")} for a in pruned_tok.get("added_tokens", [])]
                == [{k: a[k] for k in ("id", "content")} for a in rebuilt["added_tokens"]])
        checks.append(_check("tokenizer.pruned_matches_plan", same,
                             f"pruned tokenizer at {origin} vs plan-rebuilt"))
    else:
        checks.append(_check("tokenizer.pruned_matches_plan", True,
                             f"no pruned tokenizer given; using one {origin}", skipped=True))
    pruned = pruned_tok if isinstance(pruned_tok, dict) and pruned_tok.get("model") else rebuilt
    pruned_vocab = pruned["model"]["vocab"]
    checks.append(_check("tokenizer.pruned_vocab_dense",
                         sorted(pruned_vocab.values()) == list(range(len(keep))),
                         f"K={len(pruned_vocab):,}"))
    kept_ok, bad = decoder_coverage(pruned, range(len(keep)))
    checks.append(_check("tokenizer.pruned_decoder_covers_kept_vocab", not bad,
                         f"{kept_ok:,}/{len(keep):,} kept tokens decodable, bad {bad[:8]}"))

    try:
        orig_rt = roundtrip(ROUNDTRIP_TEXTS, tok)
        checks.append(_check("tokenizer.roundtrip_original", all(r["ok"] for r in orig_rt),
                             f"{sum(r['ok'] for r in orig_rt)}/{len(orig_rt)} sample texts"))
    except ParityError as e:
        checks.append(_check("tokenizer.roundtrip_original", False, str(e)))
    try:
        pruned_rt = roundtrip(ROUNDTRIP_TEXTS, pruned)
        checks.append(_check("tokenizer.roundtrip_pruned", all(r["ok"] for r in pruned_rt),
                             f"{sum(r['ok'] for r in pruned_rt)}/{len(pruned_rt)} sample texts"))
    except ParityError as e:
        checks.append(_check("tokenizer.roundtrip_pruned", False, str(e)))
    return checks


def _config_checks(plan: dict, original_dir: Path | None, pruned_dir: Path | None) -> list[dict]:
    remap = {int(k): int(v) for k, v in plan["old_to_new"].items()}
    checks = []
    orig_cfg = None
    if original_dir is not None and (Path(original_dir) / "config.json").is_file():
        orig_cfg = _load_json(Path(original_dir) / "config.json")
        if isinstance(orig_cfg, dict):
            checks.append(_check("config.original_vocab_size",
                                 orig_cfg.get("vocab_size") == plan["source_vocab_size"],
                                 f"vocab_size={orig_cfg.get('vocab_size')}"))
    if pruned_dir is not None and (Path(pruned_dir) / "config.json").is_file():
        cfg = _load_json(Path(pruned_dir) / "config.json")
        if isinstance(cfg, dict):
            checks.append(_check("config.pruned_vocab_size", cfg.get("vocab_size") == plan["target_vocab_size"],
                                 f"vocab_size={cfg.get('vocab_size')}"))
            bad, mismatched = [], []
            for key, value in cfg.items():
                if not key.endswith("_token_id") or isinstance(value, bool):
                    continue
                values = value if isinstance(value, list) else [value]
                for item in values:
                    if _is_int(item) and item not in set(remap.values()):
                        bad.append((key, item))
                if isinstance(orig_cfg, dict) and key in orig_cfg:
                    old = orig_cfg[key]
                    expected = ([remap.get(x) for x in old] if isinstance(old, list)
                                else remap.get(old) if _is_int(old) else old)
                    if value != expected:
                        mismatched.append((key, old, value, expected))
            checks.append(_check("config.pruned_token_ids_in_range", not bad, f"bad {bad[:8]}"))
            checks.append(_check("config.pruned_token_ids_remapped", not mismatched,
                                 f"mismatched {mismatched[:4]}"))
    if not checks:
        checks.append(_check("config.available", True, "no config.json given", skipped=True))
    return checks


def run_dry_run(args, plan: dict) -> dict:
    checks = _plan_checks(plan)
    original = Path(args.original) if args.original else None
    pruned = Path(args.pruned) if args.pruned else None
    checks += _tokenizer_checks(_resolve_tokenizer_path(args, plan), plan, pruned)
    checks += _config_checks(plan, original, pruned)
    return _report("dry-run", plan, checks, extra={"tokenizer_json": str(_resolve_tokenizer_path(args, plan))})


def _report(mode: str, plan: dict, checks: list[dict], extra: dict | None = None) -> dict:
    failed = [c["name"] for c in checks if not c["ok"] and not c["skipped"]]
    skipped = [c["name"] for c in checks if c.get("skipped")]
    report = {
        "tool": TOOL,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "plan": {"source_vocab_size": plan.get("source_vocab_size"),
                 "target_vocab_size": plan.get("target_vocab_size"),
                 "removed_rows": plan.get("removed_rows"),
                 "keep_ids_sha256": plan.get("keep_ids_sha256")},
        "checks": checks,
        "summary": {"checks": len(checks), "passed": len(checks) - len(failed) - len(skipped),
                    "failed": len(failed), "skipped": len(skipped),
                    "failed_names": failed, "skipped_names": skipped},
        "verdict": "PASS" if not failed else "FAIL",
    }
    report.update(extra or {})
    return report


# ---------------------------------------------------------------- real (GPU/CPU) parity
def build_parity_prompts(tok: dict, keep_ids, n: int, seed: int) -> list[str]:
    """Deterministic prompts assembled from kept-vocabulary token strings."""
    inv = {int(i): s for s, i in tok["model"]["vocab"].items()}
    added = added_contents(tok)
    usable = [int(i) for i in keep_ids
              if int(i) in inv and inv[int(i)] not in added
              and all(ch in _CHAR_TO_BYTE for ch in inv[int(i)])]
    if not usable:
        raise ParityError("no kept token is byte-level decodable; cannot build parity prompts")
    rng = random.Random(seed)
    prompts = []
    while len(prompts) < n:
        picked = [usable[rng.randrange(len(usable))] for _ in range(24)]
        text = decode_pieces([inv[i] for i in picked], tok).decode("utf-8", "ignore").strip()
        if text:
            prompts.append(text)
    return prompts


def _pick_dtype(torch, name: str, device: str):
    if name != "auto":
        return getattr(torch, name)
    return torch.bfloat16 if device.startswith("cuda") else torch.float32


def run_gpu(args, plan: dict) -> dict:
    if not args.original or not args.pruned:
        raise ParityError("real parity mode needs --original and --pruned checkpoint dirs "
                          "(use --dry-run on CPU)")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ParityError(f"real parity mode needs torch + transformers installed ({e}); "
                           "use --dry-run on CPU") from e

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _pick_dtype(torch, args.dtype, device)
    keep = [int(i) for i in plan["keep_ids"]]
    try:
        orig_tok = AutoTokenizer.from_pretrained(args.original, trust_remote_code=True)
        pruned_tok = AutoTokenizer.from_pretrained(args.pruned, trust_remote_code=True)
        orig = AutoModelForCausalLM.from_pretrained(args.original, trust_remote_code=True,
                                                   dtype=dtype).to(device).eval()
        pruned = AutoModelForCausalLM.from_pretrained(args.pruned, trust_remote_code=True,
                                                     dtype=dtype).to(device).eval()
    except (OSError, ValueError, RuntimeError) as e:
        raise ParityError(f"cannot load the checkpoints ({args.original}, {args.pruned}): {e}") from e

    pruned_v = int(getattr(pruned.config, "vocab_size", -1))
    checks = [_check("model.pruned_vocab_size", pruned_v == plan["target_vocab_size"],
                     f"config.vocab_size={pruned_v} plan={plan['target_vocab_size']}")]
    tok_path = _resolve_tokenizer_path(args, plan)
    source_tok = _load_json(tok_path) if tok_path is not None else None
    if source_tok is None:
        raise ParityError("no source tokenizer.json to build prompts from; pass --tokenizer-json")
    prompts = build_parity_prompts(source_tok, keep, args.n_prompts, args.prompt_seed)
    keep_index = torch.tensor(keep, dtype=torch.long, device=device)

    rows, agreements, max_diffs = [], 0, []
    with torch.no_grad():
        for prompt in prompts:
            o_in = orig_tok(prompt, return_tensors="pt").to(device)
            p_in = pruned_tok(prompt, return_tensors="pt").to(device)
            o_logits = orig(**o_in).logits[0, -1, :].float()[keep_index]
            p_logits = pruned(**p_in).logits[0, -1, :].float()
            if p_logits.numel() != len(keep):
                raise ParityError(f"pruned logits have {p_logits.numel()} entries, plan K={len(keep)}")
            agree = int(o_logits.argmax()) == int(p_logits.argmax())
            diff = float((o_logits - p_logits).abs().max())
            agreements += agree
            max_diffs.append(diff)
            rows.append({"prompt": prompt[:80], "tokens_original": int(o_in["input_ids"].shape[1]),
                         "tokens_pruned": int(p_in["input_ids"].shape[1]),
                         "top1_original_old_id": keep[int(o_logits.argmax())],
                         "top1_pruned_old_id": keep[int(p_logits.argmax())],
                         "top1_agree": agree, "max_logit_diff": diff})
    rate = agreements / len(rows)
    worst = max(max_diffs) if max_diffs else 0.0
    checks += [
        _check("parity.top1_agreement", rate >= args.min_top1_agreement,
               f"{agreements}/{len(rows)} = {_fmt_pct(rate)} (min {_fmt_pct(args.min_top1_agreement)})"),
        _check("parity.max_logit_diff", worst <= args.max_logit_diff,
               f"{worst:.6g} (max {args.max_logit_diff:g})"),
    ]
    return _report("real", plan, checks,
                   extra={"device": device, "dtype": str(dtype).replace("torch.", ""),
                          "top1_agreement": rate, "max_logit_diff": worst, "prompts": rows})


# ---------------------------------------------------------------- CLI
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL,
        description="Parity verification between an original Dory checkpoint and an F5-pruned one, "
                    "driven by an f5_prune_plan.json.")
    parser.add_argument("--plan", required=True, help="f5_prune_plan.json written by --mode plan")
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU/stdlib checks: plan consistency, id bijection, special ids, "
                             "byte-level tokenizer round-trip (no torch)")
    parser.add_argument("--original", help="original Dory checkpoint dir")
    parser.add_argument("--pruned", help="F5-pruned checkpoint dir")
    parser.add_argument("--tokenizer-json",
                        help="source tokenizer.json (default: --original/tokenizer.json, else plan source)")
    parser.add_argument("--device", default="auto", help="real mode device: auto | cpu | cuda (default auto)")
    parser.add_argument("--dtype", default="auto",
                        help="real mode dtype: auto | float32 | bfloat16 | float16 (default auto)")
    parser.add_argument("--n-prompts", type=int, default=DEFAULT_N_PROMPTS,
                        help=f"real mode prompts (default {DEFAULT_N_PROMPTS})")
    parser.add_argument("--prompt-seed", type=int, default=DEFAULT_PROMPT_SEED,
                        help=f"deterministic prompt seed (default {DEFAULT_PROMPT_SEED})")
    parser.add_argument("--min-top1-agreement", type=float, default=DEFAULT_MIN_TOP1_AGREEMENT,
                        help=f"required next-token top-1 agreement (default {DEFAULT_MIN_TOP1_AGREEMENT})")
    parser.add_argument("--max-logit-diff", type=float, default=DEFAULT_MAX_LOGIT_DIFF,
                        help=f"allowed max abs logit difference (default {DEFAULT_MAX_LOGIT_DIFF})")
    return parser


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _build_arg_parser().parse_args(argv)
    try:
        if args.n_prompts <= 0:
            raise ParityError("--n-prompts must be positive")
        plan = _load_json(Path(args.plan))
        if not isinstance(plan, dict):
            raise ParityError(f"{args.plan} is not a plan JSON object")
        report = run_dry_run(args, plan) if args.dry_run else run_gpu(args, plan)
    except ParityError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
