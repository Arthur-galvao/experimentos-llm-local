"""Unit tests for the F3 CoT-BPE ceiling measurement."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import f3_cot_bpe_ceiling as bpe_mod  # noqa: E402


class TestCotBPE(unittest.TestCase):
    def setUp(self) -> None:
        self.train = [
            [1, 2, 3, 1, 2, 3, 1, 2, 3],
            [4, 5, 4, 5, 4, 5],
            [1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
        ]
        self.ood = [[1, 2, 3, 1, 2, 3, 9, 8], [4, 5, 4, 5, 7]]

    def test_merge_determinism(self) -> None:
        a = bpe_mod.train_bpe(self.train, k_max=12, base_vocab_size=100)
        b = bpe_mod.train_bpe(self.train, k_max=12, base_vocab_size=100)
        self.assertEqual(a.merges, b.merges)
        self.assertEqual(a.merge_counts, b.merge_counts)
        self.assertEqual(a.rank, b.rank)

    def test_lossless_roundtrip(self) -> None:
        bpe = bpe_mod.train_bpe(self.train, k_max=12, base_vocab_size=100)
        for seq in self.train + self.ood:
            for k in (1, 3, 6, 12):
                compressed = bpe_mod.compress(seq, bpe, max_rank=k)
                self.assertEqual(bpe_mod.expand(compressed, bpe), list(seq))
                self.assertLessEqual(len(compressed), len(seq))

    def test_self_pair_overlap_roundtrip(self) -> None:
        seqs = [[7, 7, 7, 7, 7], [7, 7, 3, 7, 7]]
        bpe = bpe_mod.train_bpe(seqs, k_max=8, base_vocab_size=100)
        for seq in seqs:
            for k in (1, 2, 4, 8):
                self.assertEqual(
                    bpe_mod.expand(bpe_mod.compress(seq, bpe, max_rank=k), bpe),
                    list(seq),
                )

    def test_compression_monotonic_in_k(self) -> None:
        bpe = bpe_mod.train_bpe(self.train, k_max=12, base_vocab_size=100)
        for seq in self.train + self.ood:
            ranks = bpe_mod.encode_with_ranks(seq, bpe, max_rank=12)
            lengths = [
                bpe_mod.lengths_at(len(seq), ranks, [k])[k] for k in range(13)
            ]
            self.assertEqual(
                lengths, sorted(lengths, reverse=True), "length must not increase with K"
            )
            for k in range(13):
                self.assertEqual(
                    lengths[k], len(bpe_mod.compress(seq, bpe, max_rank=k))
                )

    def test_out_of_sample_application(self) -> None:
        bpe = bpe_mod.train_bpe(self.train, k_max=12, base_vocab_size=100)
        seq = self.ood[0]
        ranks = bpe_mod.encode_with_ranks(seq, bpe, max_rank=12)
        self.assertTrue(ranks, "learned patterns should apply to held-out token IDs")
        self.assertEqual(
            bpe_mod.expand(bpe_mod.compress(seq, bpe, max_rank=12), bpe), list(seq)
        )
        compressed_len = bpe_mod.lengths_at(len(seq), ranks, [12])[12]
        self.assertLess(compressed_len, len(seq))


if __name__ == "__main__":
    unittest.main()

