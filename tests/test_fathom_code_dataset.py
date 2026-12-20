#!/usr/bin/env python3
"""Unit tests for scripts/merge_validate_fathom_code.py (stdlib unittest).

All fixtures are synthetic and live in a temporary directory: a 4-row source
JSONL, 4 shard files and a tiny WordLevel tokenizer.json. No real dataset,
shard or Dory checkpoint is required, and nothing outside the temp dir is
touched.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "merge_validate_fathom_code.py"

# Whitespace + WordLevel: every whitespace-separated word is exactly 1 token,
# unknown words collapse to [UNK]. Empty string -> 0 tokens.
TOKENIZER_JSON = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"},
}


def load_module():
    spec = importlib.util.spec_from_file_location("merge_validate_fathom_code", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def source_rows() -> list[dict]:
    return [
        {"task_id": "t1", "problem": "p1", "cot": "a b c", "answer": "A1", "n_cot_tokens": 3},
        {"task_id": "t2", "problem": "p2", "cot": "", "answer": "A2", "n_cot_tokens": 0},
        {"task_id": "t3", "problem": "p3", "cot": "a b", "answer": "A3", "n_cot_tokens": 2},
        {"task_id": "t4", "problem": "p4", "cot": "a b c d", "answer": "A4", "n_cot_tokens": 4},
    ]


# Distilled cot per source row: before [3,0,2,4] -> after [2,1,1,2].
DISTILLED = {"t1": "a b", "t2": "a", "t3": "a", "t4": "a b"}


class Fixture:
    """Synthetic source + 4 shards + tokenizer in a temp directory."""

    def __init__(self, tmp: Path, rows: list[dict] | None = None, distilled: dict | None = None):
        self.tmp = tmp
        self.source = tmp / "source.jsonl"
        self.shards = tmp / "shards"
        self.shards.mkdir()
        self.tokenizer = tmp / "tokenizer.json"
        self.out_jsonl = tmp / "out" / "merged.jsonl"
        self.out_stats = tmp / "out" / "stats.json"
        self.out_md = tmp / "out" / "report.md"
        self.rows = rows if rows is not None else source_rows()
        self.distilled = dict(distilled if distilled is not None else DISTILLED)
        self.write_source()
        self.write_shards()
        self.tokenizer.write_text(json.dumps(TOKENIZER_JSON), encoding="utf-8")

    def write_source(self) -> None:
        self.source.write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8"
        )

    def shard_rows(self) -> list[list[dict]]:
        """Round-robin the source rows over 4 shards, replacing only `cot`."""
        out: list[list[dict]] = [[], [], [], []]
        for i, row in enumerate(self.rows):
            new = dict(row)
            if row["task_id"] in self.distilled:
                new["cot"] = self.distilled[row["task_id"]]
                # Deliberately keep the stale source count: the merger must recount.
            out[i % 4].append(new)
        return out

    def write_shards(self, shards: list[list[dict]] | None = None) -> None:
        shards = shards if shards is not None else self.shard_rows()
        for i, rows in enumerate(shards):
            (self.shards / f"shard_{i}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )

    def argv(self, *extra: str) -> list[str]:
        return [
            "--source", str(self.source),
            "--shards-dir", str(self.shards),
            "--tokenizer-json", str(self.tokenizer),
            "--out-jsonl", str(self.out_jsonl),
            "--out-stats", str(self.out_stats),
            "--out-md", str(self.out_md),
            *extra,
        ]


class FathomCodeDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_module()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.fx = Fixture(Path(self._tmp.name))

    def run_main(self, *extra: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.mod.main(self.fx.argv(*extra))

    def merge(self):
        return self.mod.merge_and_validate(
            source_path=self.fx.source,
            shards_dir=self.fx.shards,
            tokenizer_json=self.fx.tokenizer,
            out_jsonl=self.fx.out_jsonl,
            out_stats=self.fx.out_stats,
            out_md=self.fx.out_md,
        )

    # ------------------------------------------------------------ happy path
    def test_happy_path_merge_and_outputs(self) -> None:
        self.assertEqual(self.run_main(), 0)
        rows = [json.loads(l) for l in self.fx.out_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["task_id"] for r in rows], ["t1", "t2", "t3", "t4"])
        self.assertEqual([r["n_cot_tokens"] for r in rows], [2, 1, 1, 2])
        self.assertEqual([r["answer"] for r in rows], ["A1", "A2", "A3", "A4"])
        self.assertEqual([r["cot"] for r in rows], ["a b", "a", "a", "a b"])
        self.assertTrue(self.fx.out_stats.is_file())
        self.assertTrue(self.fx.out_md.is_file())
        self.assertIn("Fathom-Code", self.fx.out_md.read_text(encoding="utf-8"))

    def test_exact_token_statistics(self) -> None:
        self.assertEqual(self.run_main(), 0)
        stats = json.loads(self.fx.out_stats.read_text(encoding="utf-8"))
        t = stats["tokens"]
        b, a = t["before_all"], t["after_all"]
        # before [3,0,2,4] / after [2,1,1,2]
        self.assertEqual((b["n"], b["total"], b["mean"], b["median"], b["p90"], b["max"]), (4, 9, 2.25, 2.5, 3.7, 4))
        self.assertEqual((a["n"], a["total"], a["mean"], a["median"], a["p90"], a["max"]), (4, 6, 1.5, 1.5, 2.0, 2))
        self.assertEqual(t["reduction_pct_all"], 33.33)
        self.assertEqual(t["n_originally_nonempty"], 3)
        self.assertEqual((t["before_nonempty"]["total"], t["after_nonempty"]["total"]), (9, 5))
        self.assertEqual(t["reduction_pct_nonempty"], 44.44)
        self.assertEqual((t["fit_window_pct_before"], t["fit_window_pct_after"]), (100.0, 100.0))
        v = stats["verification"]
        self.assertEqual(v["merged_rows"], 4)
        self.assertEqual(v["answer_bit_identical_rows"], 4)
        self.assertEqual(v["empty_cot_rows"], 0)
        self.assertEqual(v["fenced_code_rows"], 0)
        self.assertEqual(v["sft_schema_compatible_rows"], 4)
        # Every shard kept the stale source count; all 4 were corrected by recount.
        self.assertEqual(v["n_cot_tokens_field_mismatches_corrected"], 4)

    def test_dist_stats_and_percentile_exact(self) -> None:
        self.assertEqual(self.mod.percentile([0, 2, 3, 4], 0.9), 3.7)
        self.assertEqual(self.mod.percentile([1, 2, 3, 4], 0.5), 2.5)
        d = self.mod.dist_stats([0, 2, 3, 4])
        self.assertEqual((d["total"], d["mean"], d["median"], d["p90"], d["max"]), (9, 2.25, 2.5, 3.7, 4))
        d2 = self.mod.dist_stats([1, 1, 2, 2])
        self.assertEqual((d2["total"], d2["mean"], d2["median"], d2["p90"], d2["max"]), (6, 1.5, 1.5, 2.0, 2))

    def test_check_only_writes_nothing(self) -> None:
        self.assertEqual(self.run_main("--check-only"), 0)
        self.assertFalse(self.fx.out_jsonl.exists())
        self.assertFalse(self.fx.out_stats.exists())
        self.assertFalse(self.fx.out_md.exists())

    # ------------------------------------------------------------ rejections
    def test_answer_must_be_bit_identical(self) -> None:
        shards = self.fx.shard_rows()
        target = next(r for rows in shards for r in rows if r["task_id"] == "t2")
        target["answer"] = "A2 "  # one trailing space is still a mismatch
        self.fx.write_shards(shards)
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("not bit-identical", str(cm.exception))

    def test_empty_cot_rejected(self) -> None:
        self.fx.distilled["t3"] = "   \n\t "
        self.fx.write_shards()
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("empty CoT", str(cm.exception))

    def test_fenced_code_leak_rejected(self) -> None:
        self.fx.distilled["t1"] = "a ```python\nprint(1)\n``` b"
        self.fx.write_shards()
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("fenced code block", str(cm.exception))

    def test_row_count_mismatch_rejected(self) -> None:
        shards = self.fx.shard_rows()
        shards[3] = []  # drop t4
        self.fx.write_shards(shards)
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        msg = str(cm.exception)
        self.assertIn("row-count mismatch", msg)
        self.assertIn("missing row", msg)

    def test_duplicate_task_id_rejected(self) -> None:
        shards = self.fx.shard_rows()
        shards[1].append(dict(shards[0][0]))  # t1 appears twice
        self.fx.write_shards(shards)
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("duplicate task_id", str(cm.exception))

    def test_unknown_task_id_rejected(self) -> None:
        shards = self.fx.shard_rows()
        shards[0][0] = dict(shards[0][0], task_id="not-in-source")
        self.fx.write_shards(shards)
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("not present in source", str(cm.exception))

    def test_missing_shard_file_rejected(self) -> None:
        (self.fx.shards / "shard_2.jsonl").unlink()
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("missing shard file", str(cm.exception))

    def test_missing_shards_dir_is_fatal_not_crash(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.mod.merge_and_validate(
                source_path=self.fx.source,
                shards_dir=self.fx.tmp / "does_not_exist",
                tokenizer_json=self.fx.tokenizer,
            )

    def test_sft_schema_incompatible_rejected(self) -> None:
        rows = source_rows()
        for r in rows:
            r.pop("problem", None)
        self.fx.rows = rows
        self.fx.write_source()
        self.fx.write_shards()
        with self.assertRaises(self.mod.ValidationError) as cm:
            self.merge()
        self.assertIn("SFT schema incompatible", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
