#!/usr/bin/env python3
"""0-CU contamination audit: local training sets vs HumanEval+ / MBPP+ (Paper P4).

Methodology matches the custom-suite audit already reported in
``docs/status/CONTAMINATION_AUDIT_2026-12-16.md`` (and the F1a dedup in
``lib/f1a.py``):

* normalized exact match (lowercase, non-alnum -> space, collapse whitespace)
* word-shingle (8-gram and 13-gram) Jaccard / containment via inverted index,
  raw and with the fixed OOD header stripped where applicable
* ``entry_point`` overlap (call/def style) in train prompts
* task-id namespace overlap

Containment uses the same definition as ``lib/f1a._overlap_checker``:
``shared / min(|train_shingles|, |ood_shingles|)``. The F1a training-pool dedup
dropped any problem with >= 0.3 of its 13-grams shared with a single benchmark
item (``OVERLAP_THRESHOLD = 0.3``); this script also reports the > 0.2 counts
used in the custom-suite audit.

OOD prompt sources are tried in order:
  0. ``--fetch-evalplus``: download the official EvalPlus GitHub release
     ``.jsonl.gz`` files (stdlib ``urllib.request`` + ``gzip``) into
     ``data/evalplus_cache/`` and verify the counts (164 HE+ / 378 MBPP+)
     and task_ids against the eval JSONLs (fail loudly on mismatch)
  1. that same local cache (``data/evalplus_cache/*.jsonl[.gz]``), auto-used
     when present — no network needed on later runs
  2. ``prompt``/``entry_point`` fields inside the eval JSONLs, if present
  3. the ``evalplus`` package, if installed (raw ``prompt`` field, unwrapped)
  4. a HuggingFace cache snapshot of ``evalplus/humanevalplus`` /
     ``evalplus/mbppplus`` (``local_files_only=True``)

If no source yields prompts, the n-gram/exact/entry_point metrics are reported
as NOT ASSESSABLE (never as 0/clean); only the task-id namespace check, which
needs no prompts, is reported numerically.

Stdlib-only on the paths exercised here (fetch/cache use ``urllib.request``
and ``gzip``); ``pyarrow`` is used opportunistically only if a cached parquet
snapshot exists and the library is installed.

Usage:
    python scripts/audit_contamination_ood.py [--root PATH] [--fetch-evalplus]
        [--evalplus-cache PATH]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[a-z0-9]+")
HEADER_MARKERS = (
    "complete the following python 3 function",
    "solve the following programming problem in python 3",
    "solve the following competitive programming problem in python 3",
)

TRAIN_FILES = [
    "data/f1a/short_cot_sft_339.jsonl",
    "data/f1a/problems_v2.jsonl",
    "data/f3/f3_structural_noempty_260.jsonl",
]
OOD_JSONLS = {
    "HE+": "results/eval_out/vllm_ood_f1c/he_plus.jsonl",
    "MBPP+": "results/eval_out/vllm_ood_f1c/mbpp_plus.jsonl",
}
HF_DATASETS = {"HE+": "evalplus/humanevalplus", "MBPP+": "evalplus/mbppplus"}
# Official EvalPlus GitHub release assets (prompt + entry_point per problem).
EVALPLUS_RELEASE_URLS = {
    "HE+": (
        "https://github.com/evalplus/humanevalplus_release/releases/download/"
        "v0.1.10/HumanEvalPlus.jsonl.gz"
    ),
    "MBPP+": (
        "https://github.com/evalplus/mbppplus_release/releases/download/"
        "v0.2.0/MbppPlus.jsonl.gz"
    ),
}
EVALPLUS_CACHE_FILENAMES = {
    "HE+": "HumanEvalPlus.jsonl.gz",
    "MBPP+": "MbppPlus.jsonl.gz",
}
EXPECTED_COUNTS = {"HE+": 164, "MBPP+": 378}
DEFAULT_EVALPLUS_CACHE_DIR = "data/evalplus_cache"


def words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def normalized(text: str) -> str:
    return " ".join(words(text))


def shingles(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return (
        {tuple(w[i : i + n]) for i in range(len(w) - n + 1)} if len(w) >= n else set()
    )


def strip_header(text: str) -> str:
    """Drop a leading fixed instruction header (first paragraph) if present."""
    low = (text or "").lower()
    if any(low.lstrip().startswith(m) for m in HEADER_MARKERS):
        parts = (text or "").split("\n\n", 1)
        return parts[1] if len(parts) == 2 else text
    return text


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_train(
    root: Path,
) -> tuple[list[dict], dict[str, int], list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (deduped problem docs, per-file rows, notes, user texts, solution texts).

    User texts (``user``) and solution texts (``solution``/``answer`` code) are
    deduplicated by normalized form and used for the entry_point checks.
    """
    docs: dict[str, dict] = {}  # normalized problem -> doc (first seen wins)
    user_texts: list[tuple[str, str]] = []  # (task_id, user) for exact/entry checks
    solution_texts: list[tuple[str, str]] = []  # (task_id, solution code)
    seen_user: set[str] = set()
    seen_solution: set[str] = set()
    counts: dict[str, int] = {}
    notes: list[str] = []
    for rel in TRAIN_FILES:
        path = root / rel
        if not path.exists():
            notes.append(f"missing (skipped): {rel}")
            continue
        rows = load_jsonl(path)
        counts[rel] = len(rows)
        for r in rows:
            tid = str(r.get("task_id") or "?")
            prob = str(r.get("problem") or "")
            if prob:
                docs.setdefault(
                    normalized(prob), {"task_id": tid, "text": prob, "source": rel}
                )
            usr = str(r.get("user") or "")
            if usr and normalized(usr) not in seen_user:
                seen_user.add(normalized(usr))
                user_texts.append((tid, usr))
            # Solutions live in `answer` (fenced code) in the SFT files; accept
            # an explicit `solution` field too. problems_v2 has neither.
            sol = str(r.get("solution") or r.get("answer") or "")
            if sol and normalized(sol) not in seen_solution:
                seen_solution.add(normalized(sol))
                solution_texts.append((tid, sol))
    return list(docs.values()), counts, notes, user_texts, solution_texts


def _items_from_json_obj(obj) -> list[dict]:
    """Normalize evalplus/HF item containers to {task_id, prompt, entry_point}."""
    out: list[dict] = []
    items = obj.values() if isinstance(obj, dict) else obj
    for it in items or []:
        if not isinstance(it, dict):
            continue
        prompt = str(it.get("prompt") or "")
        if prompt:
            out.append(
                {
                    "task_id": str(it.get("task_id") or ""),
                    "prompt": prompt,
                    "entry_point": str(it.get("entry_point") or ""),
                }
            )
    return out


def _load_parquet_snapshot(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return []
    rows = pq.read_table(path).to_pylist()
    return _items_from_json_obj(rows)


def try_hf_cache(bench: str) -> tuple[list[dict], str]:
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError:
        return [], "huggingface_hub not installed"
    try:
        snap = snapshot_download(
            HF_DATASETS[bench], repo_type="dataset", local_files_only=True
        )
    except Exception as exc:  # noqa: BLE001 - offline cache miss is a normal outcome
        return [], f"no local HF cache for {HF_DATASETS[bench]} ({type(exc).__name__})"
    snap_path = Path(snap)
    for cand in sorted(snap_path.rglob("*.jsonl")) + sorted(snap_path.rglob("*.json")):
        try:
            if cand.suffix == ".jsonl":
                return _items_from_json_obj(load_jsonl(cand)), f"HF cache jsonl: {cand}"
            return _items_from_json_obj(
                json.loads(cand.read_text(encoding="utf-8"))
            ), f"HF cache json: {cand}"
        except (OSError, ValueError):
            continue
    for cand in sorted(snap_path.rglob("*.parquet")):
        items = _load_parquet_snapshot(cand)
        if items:
            return items, f"HF cache parquet (pyarrow): {cand}"
        return [], f"HF cache parquet found but pyarrow unavailable/unreadable: {cand}"
    return [], f"HF cache snapshot has no prompt-bearing file: {snap_path}"


def verify_ood_items(root: Path, bench: str, items: list[dict]) -> str:
    """Check count vs EXPECTED_COUNTS and task_ids vs the eval JSONL."""
    expected = EXPECTED_COUNTS[bench]
    parts = [f"n={len(items)} expected={expected}"]
    ok = len(items) == expected
    rel = OOD_JSONLS[bench]
    path = root / rel
    if path.exists():
        eval_tids = {
            str(r.get("task_id") or r.get("item_id") or "")
            for r in load_jsonl(path)
        }
        item_tids = {it["task_id"] for it in items}
        if item_tids == eval_tids:
            parts.append(f"task_ids match {rel} ({len(eval_tids)}/{len(eval_tids)})")
        else:
            ok = False
            parts.append(
                f"MISMATCH task_ids vs {rel}: "
                f"only_in_items={sorted(item_tids - eval_tids)[:5]} "
                f"only_in_eval={sorted(eval_tids - item_tids)[:5]}"
            )
    else:
        parts.append(f"no eval jsonl at {rel} to compare task_ids against")
    prefix = "verified" if ok else "VERIFY-FAILED"
    return f"{prefix}: " + "; ".join(parts)


def fetch_evalplus(root: Path, bench: str, cache_dir: Path) -> tuple[list[dict], str]:
    """Download the official release .jsonl.gz via urllib; verify; cache raw bytes."""
    url = EVALPLUS_RELEASE_URLS[bench]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / EVALPLUS_CACHE_FILENAMES[bench]
    req = urllib.request.Request(
        url, headers={"User-Agent": "coder-comprimido-contamination-audit/1.0"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    cache_path.write_bytes(data)
    text = gzip.decompress(data).decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    items = _items_from_json_obj(rows)
    note = verify_ood_items(root, bench, items)
    if note.startswith("VERIFY-FAILED"):
        raise ValueError(f"downloaded {bench} items failed verification: {note}")
    return items, f"fetched {url} -> {cache_path} ({len(data)} bytes); {note}"


def try_evalplus_cache(bench: str, cache_dir: Path) -> tuple[list[dict], str]:
    """Load data/evalplus_cache/<file>.jsonl[.gz] if present (auto-use, no network)."""
    gz_name = EVALPLUS_CACHE_FILENAMES[bench]
    plain_name = gz_name[: -len(".gz")]
    for cand in (cache_dir / gz_name, cache_dir / plain_name):
        if not cand.exists():
            continue
        try:
            if cand.suffix == ".gz":
                text = gzip.decompress(cand.read_bytes()).decode("utf-8")
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                rows = load_jsonl(cand)
        except (OSError, ValueError) as exc:
            return [], f"evalplus_cache {cand} unreadable ({type(exc).__name__}: {exc})"
        items = _items_from_json_obj(rows)
        return items, f"evalplus_cache: {cand} ({len(items)} items)"
    return [], f"no evalplus cache file under {cache_dir}"


def load_ood(
    root: Path, bench: str, cache_dir: Path, fetch: bool = False
) -> tuple[list[dict], list[str]]:
    """Return (items with prompt/entry_point, attempt log). Empty prompts => unassessable."""
    log: list[str] = []
    if fetch:
        try:
            items, note = fetch_evalplus(root, bench, cache_dir)
            log.append(f"fetch_evalplus: {note}")
            log.append(f"source=evalplus_fetch ({len(items)} items)")
            return items, log
        except Exception as exc:  # noqa: BLE001 - fall back to cache/other sources
            log.append(f"fetch_evalplus: failed ({type(exc).__name__}: {exc})")
    items, note = try_evalplus_cache(bench, cache_dir)
    log.append(f"evalplus_cache: {note}")
    if items:
        log.append(f"source=evalplus_cache ({len(items)} items)")
        log.append(f"verify: {verify_ood_items(root, bench, items)}")
        return items, log
    rel = OOD_JSONLS[bench]
    path = root / rel
    rows = load_jsonl(path) if path.exists() else []
    log.append(
        f"{rel}: {len(rows)} rows, fields={sorted(rows[0].keys()) if rows else []}"
    )
    with_prompts = [
        {
            "task_id": str(r.get("task_id") or r.get("item_id") or ""),
            "prompt": str(r.get("prompt") or ""),
            "entry_point": str(r.get("entry_point") or ""),
        }
        for r in rows
        if r.get("prompt")
    ]
    if with_prompts:
        log.append(f"source=jsonl_prompt ({len(with_prompts)} items with prompt)")
        return with_prompts, log
    log.append("jsonl has no prompt/entry_point fields (task_ids only)")

    # evalplus package (raw prompt, NOT lib.evals._build_coding_prompt-wrapped:
    # wrapping would add identical boilerplate to every OOD item).
    try:
        if bench == "HE+":
            from evalplus.data import get_human_eval_plus  # type: ignore[import-not-found]

            raw = get_human_eval_plus()
        else:
            from evalplus.data import get_mbpp_plus  # type: ignore[import-not-found]

            raw = get_mbpp_plus()
        items = _items_from_json_obj(
            raw if isinstance(raw, dict) else {str(k): v for k, v in enumerate(raw)}
        )
        if items:
            log.append(f"source=evalplus_package ({len(items)} items)")
            return items, log
        log.append("evalplus_package: no prompt-bearing items")
    except ImportError:
        log.append("evalplus package: not installed")
    except Exception as exc:  # noqa: BLE001
        log.append(f"evalplus package: failed ({type(exc).__name__}: {exc})")

    items, note = try_hf_cache(bench)
    log.append(f"hf_cache: {note}")
    if items:
        log.append(f"source=hf_cache ({len(items)} items)")
        return items, log
    return [], log


def audit(
    train_docs: list[dict],
    user_texts: list[tuple[str, str]],
    ood_items: list[dict],
    solution_texts: list[tuple[str, str]] | None = None,
) -> dict:
    train_norm = {normalized(d["text"]): d["task_id"] for d in train_docs}
    train_user_norm = {normalized(u): tid for tid, u in user_texts}
    res: dict = {"n_train_docs": len(train_docs), "n_ood_items": len(ood_items)}

    # entry_point checks (any-word and call/def style) over train prompt
    # (problem + user) and solution (answer/solution code) texts
    train_texts_all = (
        [(d["task_id"], d["text"]) for d in train_docs]
        + list(user_texts)
        + list(solution_texts or [])
    )
    eps = [
        (it["task_id"], it["entry_point"]) for it in ood_items if it.get("entry_point")
    ]
    call_hits, word_hits = [], []
    for otid, ep in eps:
        pat_word = re.compile(r"\b" + re.escape(ep) + r"\b")
        pat_call = re.compile(
            r"\bdef\s+" + re.escape(ep) + r"\s*\(|\b" + re.escape(ep) + r"\s*\("
        )
        for ttid, text in train_texts_all:
            if pat_call.search(text):
                call_hits.append({"ood": otid, "entry_point": ep, "train": ttid})
                break
        for ttid, text in train_texts_all:
            if pat_word.search(text):
                word_hits.append({"ood": otid, "entry_point": ep, "train": ttid})
                break
    res["entry_points_total"] = len({ep for _, ep in eps})
    res["entry_point_call_hits"] = call_hits
    res["entry_point_word_hits"] = word_hits

    for label, ood_text_of in (
        ("raw", lambda it: it["prompt"]),
        ("stripped", lambda it: strip_header(it["prompt"])),
    ):
        exact = []
        for it in ood_items:
            nrm = normalized(ood_text_of(it))
            if nrm and nrm in train_norm:
                exact.append({"ood": it["task_id"], "train": train_norm[nrm]})
            elif nrm and nrm in train_user_norm:
                exact.append({"ood": it["task_id"], "train_user": train_user_norm[nrm]})
        res[f"exact_{label}"] = exact

        for n in (8, 13):
            train_sets = [shingles(d["text"], n) for d in train_docs]
            index: dict[tuple[str, ...], list[int]] = defaultdict(list)
            vocab_train: set[tuple[str, ...]] = set()
            for i, s in enumerate(train_sets):
                vocab_train |= s
                for g in s:
                    index[g].append(i)
            vocab_ood: set[tuple[str, ...]] = set()
            pairs: list[dict] = []
            zero_ood = 0
            for it in ood_items:
                oset = shingles(ood_text_of(it), n)
                vocab_ood |= oset
                if not oset:
                    zero_ood += 1
                    continue
                hits = Counter(i for g in oset for i in index.get(g, ()))
                for ti, inter in hits.items():
                    tset = train_sets[ti]
                    union = len(oset) + len(tset) - inter
                    pairs.append(
                        {
                            "ood": it["task_id"],
                            "train": train_docs[ti]["task_id"],
                            "shared": inter,
                            "jaccard": inter / union if union else 0.0,
                            "containment": inter / min(len(oset), len(tset))
                            if min(len(oset), len(tset))
                            else 0.0,
                            "example": " ".join(min(oset & tset))
                            if oset & tset
                            else "",
                        }
                    )
            pairs.sort(key=lambda p: (-p["containment"], -p["jaccard"], -p["shared"]))
            res[f"{n}g_{label}"] = {
                "distinct_shared_shingles": len(vocab_train & vocab_ood),
                "pairs_sharing_ge1": len(pairs),
                "pairs_total": len(train_docs) * len(ood_items),
                "ood_items_zero_shingles": zero_ood,
                "max_containment": max((p["containment"] for p in pairs), default=0.0),
                "max_jaccard": max((p["jaccard"] for p in pairs), default=0.0),
                "n_containment_gt_0.2": sum(1 for p in pairs if p["containment"] > 0.2),
                "n_jaccard_gt_0.2": sum(1 for p in pairs if p["jaccard"] > 0.2),
                "n_containment_ge_0.3": sum(
                    1 for p in pairs if p["containment"] >= 0.3
                ),
                "n_jaccard_ge_0.3": sum(1 for p in pairs if p["jaccard"] >= 0.3),
                "top_pairs": pairs[:5],
            }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument(
        "--fetch-evalplus",
        action="store_true",
        help="download official EvalPlus release .jsonl.gz files into the cache",
    )
    ap.add_argument(
        "--evalplus-cache",
        default=DEFAULT_EVALPLUS_CACHE_DIR,
        help="EvalPlus cache dir (default: data/evalplus_cache; relative to --root)",
    )
    args = ap.parse_args()
    root = Path(args.root)
    cache_dir = Path(args.evalplus_cache)
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir

    train_docs, counts, notes, user_texts, solution_texts = load_train(root)
    print("=== TRAIN ===")
    for rel, c in counts.items():
        print(f"  {rel}: {c} rows")
    for n in notes:
        print(f"  note: {n}")
    print(f"  deduped problem docs (unique normalized): {len(train_docs)}")
    print(
        f"  user texts checked (deduped): {len(user_texts)}; "
        f"solution texts checked (deduped): {len(solution_texts)}"
    )

    train_tids = {d["task_id"] for d in train_docs}
    for bench in ("HE+", "MBPP+"):
        print(f"\n=== {bench} ===")
        ood_items, log = load_ood(root, bench, cache_dir, fetch=args.fetch_evalplus)
        for line in log:
            print(f"  attempt: {line}")
        jsonl_path = root / OOD_JSONLS[bench]
        ood_tids = (
            {str(r.get("task_id") or r.get("item_id")) for r in load_jsonl(jsonl_path)}
            if jsonl_path.exists()
            else set()
        )
        overlap_tids = sorted(train_tids & ood_tids)
        print(
            f"  OOD rows in eval jsonl: {len(ood_tids)}; task_id overlap with train: {len(overlap_tids)} {overlap_tids[:10]}"
        )
        print(
            f"  namespaces: train={sorted({t.split('/')[0] for t in train_tids})} ood={sorted({t.split('/')[0] for t in ood_tids})}"
        )
        if not ood_items:
            print(
                "  RESULT: NOT ASSESSABLE LOCALLY (no prompts/entry_points from any local source)"
            )
            print(
                "          exact / 8-gram / 13-gram / entry_point metrics: NOT MEASURED (not 0)"
            )
            continue
        res = audit(train_docs, user_texts, ood_items, solution_texts)
        print(f"  OOD items with prompts: {res['n_ood_items']}")
        print(
            f"  exact normalized (raw): {len(res['exact_raw'])} {res['exact_raw'][:5]}"
        )
        print(
            f"  exact normalized (stripped): {len(res['exact_stripped'])} {res['exact_stripped'][:5]}"
        )
        print(
            f"  entry_points: total_distinct={res['entry_points_total']} "
            f"call/def hits={len(res['entry_point_call_hits'])} {res['entry_point_call_hits'][:10]} "
            f"any-word hits={len(res['entry_point_word_hits'])} {res['entry_point_word_hits'][:10]}"
        )
        for n in (8, 13):
            for label in ("raw", "stripped"):
                m = res[f"{n}g_{label}"]
                print(
                    f"  {n}-gram/{label}: distinct_shared={m['distinct_shared_shingles']} "
                    f"pairs>=1={m['pairs_sharing_ge1']}/{m['pairs_total']} "
                    f"max_containment={m['max_containment']:.4f} max_jaccard={m['max_jaccard']:.4f} "
                    f">0.2 cont/jac={m['n_containment_gt_0.2']}/{m['n_jaccard_gt_0.2']} "
                    f">=0.3 cont/jac={m['n_containment_ge_0.3']}/{m['n_jaccard_ge_0.3']} "
                    f"ood_zero_shingles={m['ood_items_zero_shingles']}"
                )
                for p in m["top_pairs"]:
                    print(
                        f"    top: cont={p['containment']:.4f} jac={p['jaccard']:.4f} shared={p['shared']} "
                        f"ood={p['ood']} train={p['train']} example={p['example']!r}"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
