"""F5 pruned-checkpoint parity script (scripts/eval_f5_pruned_parity.py).

Stdlib only, CPU, no torch: the dry-run path, the plan validator, the byte-level
round-trip and the CLI (in a subprocess with torch / transformers blocked) are tested.
The real 32k / 49k plans under data/f5 are checked against their own invariants.
"""

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_f5_pruned_parity.py"
PLAN_32K = ROOT / "data" / "f5" / "prune_plan_32k.json"
PLAN_49K = ROOT / "data" / "f5" / "prune_plan_49k.json"

_spec = importlib.util.spec_from_file_location("eval_f5_pruned_parity", SCRIPT)
parity = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = parity
_spec.loader.exec_module(parity)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- synthetic BPE tokenizer
ADDED = ("<unk>", "<s>", "</s>", "<pad>", " think", " think_end")
PIECES = ("Ġt", "he", "Ġthe", "the", "in", "Ġin", "re", "Ġthere", "Ã©", "Ġx", "Ġx.")
MERGES = (("Ġ", "t"), ("h", "e"), ("Ġt", "he"), ("t", "he"), ("i", "n"), ("Ġ", "in"), ("r", "e"),
          ("Ġthe", "re"), ("Ã", "©"), ("Ġ", "x"), ("Ġx", "."), ("QQ", "ZZ"))
KEPT_PIECES = ("Ġt", "he", "the", "in", "Ã©", "Ġx.")


def _byte_alphabet():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def _synth_tokenizer(*, added_last=False, str_merges=False):
    alphabet = _byte_alphabet()
    added = [dict(content=c, single_word=False, lstrip=False, rstrip=False, normalized=False,
                  special=c in ("<unk>", "<s>", "</s>", "<pad>")) for c in ADDED]
    base = alphabet + list(PIECES)
    tokens = base + [a["content"] for a in added] if added_last else [a["content"] for a in added] + base
    vocab = {t: i for i, t in enumerate(tokens)}
    for entry in added:
        entry["id"] = vocab[entry["content"]]
    merges = [f"{a} {b}" for a, b in MERGES] if str_merges else [[a, b] for a, b in MERGES]
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                          "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": True, "vocab": vocab, "merges": merges},
    }


def _keep_ids(tok):
    names = list(_byte_alphabet()) + list(ADDED) + list(KEPT_PIECES)
    return sorted(tok["model"]["vocab"][n] for n in names)


TEXTS = ("hello there", "ação e coração", "emoji 🚀 ok", "def f(x):\n    return x + 1\n",
         "  spaces\tand\ttabs  ", "")


# ---------------------------------------------------------------- real plans
class TestRealPlans(unittest.TestCase):
    def test_32k_plan_is_consistent(self):
        plan = _read_json(PLAN_32K)
        summary = parity.validate_plan(plan)
        self.assertEqual((summary["source_vocab_size"], summary["target_vocab_size"],
                          summary["removed_rows"]), (131072, 32768, 98304))
        self.assertEqual(plan["old_to_new"]["12"], 12)  #  think
        self.assertEqual(plan["old_to_new"]["13"], 13)  #  think_end
        self.assertTrue(all(plan["old_to_new"][str(i)] == i for i in range(1256)))

    def test_49k_plan_is_consistent(self):
        plan = _read_json(PLAN_49K)
        summary = parity.validate_plan(plan)
        self.assertEqual((summary["source_vocab_size"], summary["target_vocab_size"],
                          summary["removed_rows"]), (131072, 49152, 81920))

    def test_49k_extends_32k(self):
        small = set(_read_json(PLAN_32K)["keep_ids"])
        big = set(_read_json(PLAN_49K)["keep_ids"])
        self.assertLess(len(small), len(big))
        self.assertLessEqual(small, big)  # same train-only ranking, larger budget


# ---------------------------------------------------------------- malformed plans
class TestMalformedPlans(unittest.TestCase):
    def setUp(self):
        self.plan = _read_json(PLAN_32K)

    def _mutated(self, **changes):
        plan = copy.deepcopy(self.plan)
        for key, value in changes.items():
            plan[key] = value
        return plan

    def test_not_an_object(self):
        for bad in ([], "x", 3, None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(parity.ParityError, "not a JSON object"):
                    parity.validate_plan(bad)

    def test_missing_required_key(self):
        plan = copy.deepcopy(self.plan)
        del plan["keep_ids"]
        with self.assertRaisesRegex(parity.ParityError, "missing required keys"):
            parity.validate_plan(plan)

    def test_target_vocab_mismatch(self):
        with self.assertRaisesRegex(parity.ParityError, "target_vocab_size"):
            parity.validate_plan(self._mutated(target_vocab_size=32767))

    def test_duplicate_keep_id(self):
        keep = list(self.plan["keep_ids"])
        keep[1] = keep[0]
        with self.assertRaisesRegex(parity.ParityError, "duplicate"):
            parity.validate_plan(self._mutated(keep_ids=keep))

    def test_unsorted_keep_ids(self):
        keep = list(self.plan["keep_ids"])
        keep[0], keep[1] = keep[1], keep[0]
        with self.assertRaisesRegex(parity.ParityError, "ascending"):
            parity.validate_plan(self._mutated(keep_ids=keep))

    def test_keep_id_out_of_range(self):
        keep = list(self.plan["keep_ids"])
        keep[-1] = self.plan["source_vocab_size"]
        with self.assertRaisesRegex(parity.ParityError, "outside"):
            parity.validate_plan(self._mutated(keep_ids=keep))

    def test_keep_ids_not_integers(self):
        keep = list(self.plan["keep_ids"])
        keep[0] = "12"
        with self.assertRaisesRegex(parity.ParityError, "integer ids"):
            parity.validate_plan(self._mutated(keep_ids=keep))

    def test_tampered_sha256(self):
        with self.assertRaisesRegex(parity.ParityError, "keep_ids_sha256"):
            parity.validate_plan(self._mutated(keep_ids_sha256="0" * 64))

    def test_removed_rows_mismatch(self):
        with self.assertRaisesRegex(parity.ParityError, "removed_rows"):
            parity.validate_plan(self._mutated(removed_rows=1))

    def test_old_to_new_missing_key(self):
        remap = dict(self.plan["old_to_new"])
        del remap[str(self.plan["keep_ids"][-1])]
        with self.assertRaisesRegex(parity.ParityError, "keys differ"):
            parity.validate_plan(self._mutated(old_to_new=remap))

    def test_old_to_new_duplicate_value(self):
        remap = dict(self.plan["old_to_new"])
        first, second = str(self.plan["keep_ids"][0]), str(self.plan["keep_ids"][1])
        remap[second] = remap[first]
        with self.assertRaisesRegex(parity.ParityError, "dense range"):
            parity.validate_plan(self._mutated(old_to_new=remap))

    def test_old_to_new_wrong_order(self):
        remap = dict(self.plan["old_to_new"])
        a, b = str(self.plan["keep_ids"][0]), str(self.plan["keep_ids"][1])
        remap[a], remap[b] = remap[b], remap[a]
        with self.assertRaisesRegex(parity.ParityError, "ascending-order remap"):
            parity.validate_plan(self._mutated(old_to_new=remap))

    def test_tokenizer_stats_vocab_mismatch(self):
        stats = dict(self.plan["tokenizer_stats"])
        stats["vocab_size"] = 1
        with self.assertRaisesRegex(parity.ParityError, "tokenizer_stats"):
            parity.validate_plan(self._mutated(tokenizer_stats=stats))


# ---------------------------------------------------------------- derived tokenizer + round-trip
class TestDerivedTokenizer(unittest.TestCase):
    def test_roundtrip_original_and_pruned(self):
        tok = _synth_tokenizer()
        keep = _keep_ids(tok)
        pruned = parity.derive_pruned_tokenizer(tok, keep)
        for name, obj in (("original", tok), ("pruned", pruned)):
            results = parity.roundtrip(TEXTS, obj)
            self.assertEqual([r["ok"] for r in results], [True] * len(TEXTS), name)

    def test_pruned_vocab_is_dense_and_filtered(self):
        for added_last in (False, True):
            for str_merges in (False, True):
                with self.subTest(added_last=added_last, str_merges=str_merges):
                    tok = _synth_tokenizer(added_last=added_last, str_merges=str_merges)
                    keep = _keep_ids(tok)
                    pruned = parity.derive_pruned_tokenizer(tok, keep)
                    vocab = pruned["model"]["vocab"]
                    self.assertEqual(sorted(vocab.values()), list(range(len(keep))))
                    for name in _byte_alphabet() + list(ADDED):
                        self.assertIn(name, vocab)
                    for piece in ("Ġthe", "Ġin", "re", "Ġthere", "Ġx"):
                        self.assertNotIn(piece, vocab)
                    for a, b in parity._merge_pairs(pruned["model"]["merges"]):
                        self.assertIn(a, vocab)
                        self.assertIn(b, vocab)
                        self.assertIn(a + b, vocab)  # no dangling merge

    def test_input_not_mutated(self):
        tok = _synth_tokenizer()
        snapshot = copy.deepcopy(tok)
        parity.derive_pruned_tokenizer(tok, _keep_ids(tok))
        self.assertEqual(tok, snapshot)

    def test_mandatory_token_dropped(self):
        tok = _synth_tokenizer()
        keep = [i for i in _keep_ids(tok) if i != tok["model"]["vocab"]["<s>"]]
        with self.assertRaisesRegex(parity.ParityError, "mandatory"):
            parity.derive_pruned_tokenizer(tok, keep)

    def test_unknown_keep_id(self):
        tok = _synth_tokenizer()
        with self.assertRaisesRegex(parity.ParityError, "not in the source vocab"):
            parity.derive_pruned_tokenizer(tok, _keep_ids(tok) + [10 ** 6])

    def test_empty_keep_set(self):
        with self.assertRaisesRegex(parity.ParityError, "empty"):
            parity.derive_pruned_tokenizer(_synth_tokenizer(), [])

    def test_non_bpe_rejected(self):
        tok = _synth_tokenizer()
        tok["model"]["type"] = "WordPiece"
        with self.assertRaisesRegex(parity.ParityError, "BPE"):
            parity.derive_pruned_tokenizer(tok, _keep_ids(tok))

    def test_decoder_coverage(self):
        tok = _synth_tokenizer()
        keep = _keep_ids(tok)
        ok, bad = parity.decoder_coverage(tok, keep)
        self.assertEqual((ok, bad), (len(keep), []))

    def test_prompts_are_kept_vocabulary(self):
        tok = _synth_tokenizer()
        keep = _keep_ids(tok)
        prompts = parity.build_parity_prompts(tok, keep, 4, seed=3)
        self.assertEqual(len(prompts), 4)
        vocab = tok["model"]["vocab"]
        for prompt in prompts:
            self.assertTrue(prompt)
            for piece in parity.bpe_encode(prompt, tok):
                self.assertIn(piece, vocab)


# ---------------------------------------------------------------- dry-run report
def _args(*argv):
    return parity._build_arg_parser().parse_args(list(argv))


class TestDryRunReport(unittest.TestCase):
    def test_plan_only_report_passes(self):
        # No tokenizer reachable: the tokenizer checks are skipped, the plan checks pass.
        plan = _read_json(PLAN_32K)
        plan["source"] = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            report = parity.run_dry_run(_args("--dry-run", "--plan", str(path)), plan)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertIn("tokenizer.source_loaded", report["summary"]["skipped_names"])

    def test_wrong_tokenizer_fails(self):
        plan = _read_json(PLAN_32K)
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = Path(tmp) / "tokenizer.json"
            tok_path.write_text(json.dumps(_synth_tokenizer(), ensure_ascii=False), encoding="utf-8")
            report = parity.run_dry_run(
                _args("--dry-run", "--plan", str(PLAN_32K), "--tokenizer-json", str(tok_path)), plan)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("tokenizer.source_vocab_matches_plan", report["summary"]["failed_names"])

    def test_tampered_plan_raises(self):
        plan = _read_json(PLAN_32K)
        plan["target_vocab_size"] = 1
        with self.assertRaises(parity.ParityError):
            parity.run_dry_run(_args("--dry-run", "--plan", str(PLAN_32K)), plan)


# ---------------------------------------------------------------- CLI
_BLOCK = (
    "import sys, runpy\n"
    "for name in ('torch', 'transformers', 'safetensors', 'accelerate', 'numpy'):\n"
    "    sys.modules[name] = None\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)


def _cli(*argv):
    return subprocess.run([sys.executable, "-c", _BLOCK, str(SCRIPT), *argv], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))


class TestCli(unittest.TestCase):
    def test_help_without_torch(self):
        res = _cli("--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for flag in ("--plan", "--dry-run", "--original", "--pruned", "--device", "--dtype",
                     "--max-logit-diff", "--min-top1-agreement"):
            self.assertIn(flag, res.stdout)

    def test_dry_run_on_the_real_32k_plan(self):
        res = _cli("--dry-run", "--plan", str(PLAN_32K))
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["plan"]["target_vocab_size"], 32768)
        self.assertEqual(report["summary"]["failed"], 0)

    def test_dry_run_on_the_real_49k_plan(self):
        res = _cli("--dry-run", "--plan", str(PLAN_49K))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["plan"]["target_vocab_size"], 49152)

    def test_real_mode_without_checkpoints_or_torch_fails_clearly(self):
        res = _cli("--plan", str(PLAN_32K))
        self.assertEqual(res.returncode, 1)
        self.assertIn("--original and --pruned", res.stderr)
        self.assertNotIn("Traceback", res.stderr)

    def test_missing_plan_fails_cleanly(self):
        res = _cli("--dry-run", "--plan", "does_not_exist.json")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FATAL", res.stderr)
        self.assertNotIn("Traceback", res.stderr)

    def test_plan_argument_is_required(self):
        res = _cli("--dry-run")
        self.assertEqual(res.returncode, 2)  # argparse usage error


if __name__ == "__main__":
    unittest.main()
