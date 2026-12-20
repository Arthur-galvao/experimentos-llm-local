"""F5 vocab pruner (scripts/f5_prune_dory_checkpoint.py): tokenizer rebuild, id remap, savings,
checkpoint rewrite and CLI.

Stdlib only: torch / safetensors / tokenizers are never imported here. The checkpoint rewrite
is driven through a tiny fake tensor IO that implements the same duck-typed API as the script's
TorchSafetensorsIO, and the CLI runs in a subprocess with those packages blocked. The one test
that reads the real Dory tokenizer from the HF cache is skipped when the cache, `tokenizers` or
the train corpora are not available.
"""

import ast
import copy
import importlib.util
import json
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "f5_prune_dory_checkpoint.py"

# load only the script (stdlib at import), as in test_f3_dsl.py / test_registry_runs.py
_spec = importlib.util.spec_from_file_location("f5_prune_dory_checkpoint", SCRIPT)
f5 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = f5
_spec.loader.exec_module(f5)

# ---------------------------------------------------------------- synthetic BPE tokenizer
# 8 added tokens + the 256-char ByteLevel alphabet (every byte stays encodable) + 11 merged
# pieces, with merges covering every case the rebuild has to get right.
ADDED = (("<unk>", True), ("<s>", True), ("</s>", True), ("<pad>", True),
         ("<think>", False), ("</think>", False), ("<tool_call>", False), ("</tool_call>", False))
PIECES = ("Ġt", "he", "Ġthe", "the", "in", "Ġin", "re", "Ġthere", "Ã©", "Ġx", "Ġx.")
MERGES = (("Ġ", "t"), ("h", "e"), ("Ġt", "he"), ("t", "he"), ("i", "n"), ("Ġ", "in"), ("r", "e"),
          ("Ġthe", "re"), ("Ã", "©"), ("Ġ", "x"), ("Ġx", "."), ("QQ", "ZZ"))
KEPT_PIECES = ("Ġt", "he", "the", "in", "Ã©", "Ġx.")
PRUNED_PIECES = ("Ġthe", "Ġin", "re", "Ġthere", "Ġx")
# ("Ġt","he") result pruned; ("Ġ","in") result pruned; ("r","e") result pruned; ("Ġthe","re")
# both pruned; ("Ġ","x") result pruned; ("Ġx",".") result KEPT but a constituent is pruned
# (the forbidden dangling case of spec §4.3); ("QQ","ZZ") is already dangling in the source.
EXPECTED_MERGES = (("Ġ", "t"), ("h", "e"), ("t", "he"), ("i", "n"), ("Ã", "©"))


def _byte_alphabet():
    """GPT-2 ByteLevel byte -> unicode alphabet (the 256 single-char tokens)."""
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
    added = [dict(content=c, single_word=False, lstrip=False, rstrip=False, normalized=False, special=sp)
             for c, sp in ADDED]
    base = alphabet + list(PIECES)
    tokens = base + [a["content"] for a in added] if added_last else [a["content"] for a in added] + base
    vocab = {t: i for i, t in enumerate(tokens)}
    for a in added:
        a["id"] = vocab[a["content"]]
    merges = [f"{x} {y}" for x, y in MERGES] if str_merges else [[x, y] for x, y in MERGES]
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s+(?!\\S)|\\s+"},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": True, "vocab": vocab, "merges": merges},
    }


def _keep_ids(tok):
    names = list(_byte_alphabet()) + [c for c, _ in ADDED] + list(KEPT_PIECES)
    return sorted(tok["model"]["vocab"][n] for n in names)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Audit §4 table (untied, H=2560): K -> params removed, logit_scale params removed,
# GiB saved (BF16, INT8, INT4), lm_head MACs saved, % of total L2 decode MACs, lm_head share after.
AUDIT_ROWS = {
    16384: (587_202_560, 114_688, 1.094, 0.547, 0.273, 293_601_280, 5.36, 0.81),
    32768: (503_316_480, 98_304, 0.938, 0.469, 0.234, 251_658_240, 4.60, 1.61),
    49152: (419_430_400, 81_920, 0.781, 0.391, 0.195, 209_715_200, 3.83, 2.39),
    65536: (335_544_320, 65_536, 0.625, 0.312, 0.156, 167_772_160, 3.07, 3.16),
}


class TestPruneTokenizerJsonDict(unittest.TestCase):
    def test_dense_ids_and_mandatory_tokens_preserved(self):
        tok = _synth_tokenizer()
        keep = _keep_ids(tok)
        new = f5.prune_tokenizer_json_dict(tok, keep)
        vocab = new["model"]["vocab"]
        self.assertEqual(len(vocab), len(keep))
        self.assertEqual(sorted(vocab.values()), list(range(len(keep))))  # dense 0..K-1
        for name in _byte_alphabet() + [c for c, _ in ADDED]:  # the 256 bytes and every added token
            self.assertIn(name, vocab)
        for piece in PRUNED_PIECES:
            self.assertNotIn(piece, vocab)
        for piece in KEPT_PIECES:
            self.assertIn(piece, vocab)
        for name, old in tok["model"]["vocab"].items():  # ascending original id order
            if old in keep:
                self.assertEqual(vocab[name], keep.index(old))
        added = {a["content"]: a["id"] for a in new["added_tokens"]}
        self.assertEqual(added, {c: tok["model"]["vocab"][c] for c, _ in ADDED})  # added first -> identity
        self.assertEqual(f5.count_dangling_merges(new), 0)

    def test_merges_filtered_no_dangling_and_order_kept(self):
        for str_merges in (False, True):
            with self.subTest(str_merges=str_merges):
                tok = _synth_tokenizer(str_merges=str_merges)
                new = f5.prune_tokenizer_json_dict(tok, _keep_ids(tok))
                self.assertEqual(list(f5.iter_merge_pairs(new["model"]["merges"])),
                                 [tuple(p) for p in EXPECTED_MERGES])
                expected_form = ([f"{a} {b}" for a, b in EXPECTED_MERGES] if str_merges
                                 else [list(p) for p in EXPECTED_MERGES])
                self.assertEqual(new["model"]["merges"], expected_form)  # original form preserved
                self.assertEqual(f5.count_dangling_merges(tok), 1)  # ("QQ","ZZ") in the source
                self.assertEqual(f5.count_dangling_merges(new), 0)
                # "Ġx." survives in the vocab although its only split lost a constituent: the
                # merge is dropped (never a dangling merge), the token simply never forms.
                self.assertIn("Ġx.", new["model"]["vocab"])
                self.assertNotIn("Ġx", new["model"]["vocab"])

    def test_input_not_mutated_and_other_sections_unchanged(self):
        tok = _synth_tokenizer()
        snapshot = copy.deepcopy(tok)
        new = f5.prune_tokenizer_json_dict(tok, _keep_ids(tok))
        self.assertEqual(tok, snapshot)
        for key in ("version", "truncation", "padding", "normalizer", "pre_tokenizer",
                    "post_processor", "decoder"):
            self.assertEqual(new[key], tok[key])
        for key, value in tok["model"].items():
            if key not in ("vocab", "merges"):
                self.assertEqual(new["model"][key], value)  # ByteLevel / ignore_merges settings
        self.assertEqual(new["added_tokens"][4]["special"], False)  # <think> keeps its flags

    def test_rejects_invalid_keep_sets(self):
        tok = _synth_tokenizer()
        keep = _keep_ids(tok)
        without_think = [i for i in keep if i != tok["model"]["vocab"]["<think>"]]
        with self.assertRaisesRegex(f5.PruneError, "added"):
            f5.prune_tokenizer_json_dict(tok, without_think)
        alphabet_id = tok["model"]["vocab"][_byte_alphabet()[0]]
        with self.assertRaises(f5.PruneError):  # mandatory byte dropped
            f5.prune_tokenizer_json_dict(tok, [i for i in keep if i != alphabet_id])
        with self.assertRaises(f5.PruneError):
            f5.prune_tokenizer_json_dict(tok, keep + [10 ** 6])  # id outside the vocab
        with self.assertRaises(f5.PruneError):
            f5.prune_tokenizer_json_dict(tok, [])
        wordpiece = _synth_tokenizer()
        wordpiece["model"]["type"] = "WordPiece"
        with self.assertRaises(f5.PruneError):
            f5.prune_tokenizer_json_dict(wordpiece, _keep_ids(wordpiece))


class TestRemapConsistency(unittest.TestCase):
    def test_dory_mandatory_ids_keep_their_ids(self):
        d = f5.DORY
        self.assertEqual((d.vocab_size, d.hidden_size, d.tie_word_embeddings), (131072, 2560, False))
        self.assertEqual((d.bos_token_id, d.eos_token_id, d.pad_token_id), (1, 2, 0))
        self.assertEqual((d.think_id, d.think_end_id), (12, 13))
        self.assertEqual(d.n_added_tokens + d.n_single_byte_tokens, 1256)
        mandatory = list(range(1256))  # added 0..999 + single-byte 1000..1255
        remap = f5.old_to_new_map(mandatory + [5000, 6000, 131071])
        self.assertEqual([remap[i] for i in mandatory], mandatory)  # ascending order -> identity
        self.assertEqual([remap[i] for i in (5000, 6000, 131071)], [1256, 1257, 1258])

    def test_added_last_layout_updates_every_file_consistently(self):
        tok = _synth_tokenizer(added_last=True)
        keep = _keep_ids(tok)
        old = tok["model"]["vocab"]
        self.assertEqual(len(keep), 270)
        self.assertEqual((old["<think>"], old["</think>"], old["<s>"], old["</s>"], old["<pad>"]),
                         (271, 272, 268, 269, 270))
        tok_cfg = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>", "eos_token": "</s>",
                   "pad_token": "<pad>",
                   "added_tokens_decoder": {str(a["id"]): {"content": a["content"], "special": a["special"]}
                                            for a in tok["added_tokens"]}}
        cfg = {"model_type": "dory", "hidden_size": 4, "vocab_size": len(old),
               "tie_word_embeddings": False, "bos_token_id": 268, "eos_token_id": 269, "pad_token_id": 270,
               "n_recurrent_loops": 2}
        plan = f5.build_prune_plan(tok, keep, tok_cfg_obj=tok_cfg, source_cfg=cfg, strict_dory=False)
        new_vocab = plan.pruned_tokenizer["model"]["vocab"]
        # five pruned ids sit below the added tokens, so every added id shifts down accordingly
        self.assertEqual((new_vocab["<think>"], new_vocab["</think>"], new_vocab["<s>"], new_vocab["</s>"],
                          new_vocab["<pad>"]), (266, 267, 263, 264, 265))
        added = {a["content"]: a["id"] for a in plan.pruned_tokenizer["added_tokens"]}
        self.assertEqual(added["<think>"], new_vocab["<think>"])  # tokenizer.json agrees with itself
        self.assertEqual(plan.special_tokens["<think>"], {"old_id": 271, "new_id": 266, "special": False})
        self.assertEqual(plan.special_tokens["</think>"], {"old_id": 272, "new_id": 267, "special": False})
        self.assertEqual(plan.config_ids["bos_token_id"], {"before": 268, "after": 263})
        self.assertEqual(plan.config_ids["eos_token_id"], {"before": 269, "after": 264})
        self.assertEqual(plan.config_ids["pad_token_id"], {"before": 270, "after": 265})
        # config.json / tokenizer_config.json / tokenizer.json all point at the same new ids
        cfg_out = f5.remap_hf_config_dict(cfg, plan.old_to_new, target_vocab=plan.target_vocab_size)
        self.assertEqual((cfg_out["bos_token_id"], cfg_out["eos_token_id"], cfg_out["pad_token_id"]),
                         (new_vocab["<s>"], new_vocab["</s>"], new_vocab["<pad>"]))
        self.assertEqual(cfg_out["vocab_size"], 270)
        self.assertEqual(cfg_out["n_recurrent_loops"], 2)  # unrelated keys untouched
        decoder = plan.pruned_tokenizer_config["added_tokens_decoder"]
        self.assertEqual(sorted(map(int, decoder)),
                         sorted(a["id"] for a in plan.pruned_tokenizer["added_tokens"]))
        self.assertEqual(decoder[str(new_vocab["<think>"])]["content"], "<think>")
        self.assertEqual(plan.pruned_tokenizer_config["eos_token"], "</s>")  # token strings unchanged
        self.assertEqual(plan.source_vocab_size, 275)
        self.assertEqual(plan.target_vocab_size, 270)

    def test_config_id_rules(self):
        remap = {0: 0, 2: 1, 5: 2, 9: 3}
        cfg = {"eos_token_id": [2, 5], "pad_token_id": None, "forced_eos_token_id": 9,
               "label_smoothing": 0.1, "vocab_size": 10}
        out = f5.remap_hf_config_dict(cfg, remap, target_vocab=4)
        self.assertEqual(out, {"eos_token_id": [1, 2], "pad_token_id": None, "forced_eos_token_id": 3,
                               "label_smoothing": 0.1, "vocab_size": 4})
        gen = {"eos_token_id": 5, "suppress_token_ids": [1, 2, 7, 9], "begin_suppress_tokens": [0, 4],
               "bad_words_ids": [[5, 3], [2, 9]]}
        out = f5.remap_hf_config_dict(gen, remap)
        self.assertEqual(out["eos_token_id"], 2)
        self.assertEqual(out["suppress_token_ids"], [1, 3])  # pruned ids dropped, the rest remapped
        self.assertEqual(out["begin_suppress_tokens"], [0])
        self.assertEqual(out["bad_words_ids"], [[2], [1, 3]])
        self.assertNotIn("vocab_size", out)
        with self.assertRaisesRegex(f5.PruneError, "pruned"):
            f5.remap_hf_config_dict({"bos_token_id": 7}, remap)  # a pruned id is never silently kept
        with self.assertRaisesRegex(f5.PruneError, "not in the keep set"):
            f5.prune_tokenizer_config_dict({"added_tokens_decoder": {"7": {}}}, remap)

    def test_strict_dory_checks_reject_synthetic_tokenizer(self):
        tok = _synth_tokenizer()
        with self.assertRaisesRegex(f5.PruneError, "Dory 1.0 4B profile"):
            f5.build_prune_plan(tok, _keep_ids(tok))  # strict by default
        plan = f5.build_prune_plan(tok, _keep_ids(tok), strict_dory=False)
        ok = {c["name"] for c in plan.checks if c["ok"]}
        self.assertEqual(ok, {"model.type", "single_byte_token_count", "byte_fallback"})
        self.assertIn("vocab_size", {c["name"] for c in plan.checks if not c["ok"]})
        tied = f5.dory_config_checks({"hidden_size": 2560, "vocab_size": 131072, "tie_word_embeddings": True})
        self.assertEqual([c["name"] for c in tied if not c["ok"]], ["config.tie_word_embeddings"])
        bad_vocab = _synth_tokenizer()
        with self.assertRaisesRegex(f5.PruneError, "vocab_size=64"):
            f5.build_prune_plan(bad_vocab, _keep_ids(bad_vocab), strict_dory=False,
                                source_cfg={"hidden_size": 4, "vocab_size": 64})


class TestSavings(unittest.TestCase):
    def test_matches_step1_audit_table(self):
        dec = f5.dory_decode_macs()
        self.assertEqual(dec["backbone_macs_per_token"], 5_138_022_400)
        self.assertEqual((dec["executed_sublayers"], dec["attention_sublayers"], dec["mlp_sublayers"]),
                         (112, 56, 56))
        self.assertEqual((dec["attention_macs_per_sublayer"], dec["mlp_macs_per_sublayer"]),
                         (36_700_160, 55_050_240))
        for k, (params, scale, bf16, int8, int4, macs, pct, share) in AUDIT_ROWS.items():
            with self.subTest(k=k):
                rep = f5.savings_report(131072, k, 2560)
                self.assertEqual(rep["removed_rows"], 131072 - k)
                self.assertEqual(rep["params_removed"], params)  # embeddings + lm_head matrices
                self.assertEqual(rep["logit_scale_params_removed"], scale)
                gib = {name: round(value, 3) for name, value in rep["vram_saved_gib"].items()}
                self.assertEqual((gib["bf16"], gib["int8"], gib["int4"]), (bf16, int8, int4))
                self.assertEqual(rep["vram_saved_bytes"]["bf16"], params * 2)
                self.assertEqual(rep["lm_head_macs_saved_per_token"], macs)
                self.assertEqual(round(100 * rep["lm_head_macs_saved_pct_of_total_decode_macs"], 2), pct)
                self.assertEqual(round(100 * rep["lm_head_share_of_decode_macs_after"], 2), share)

    def test_headline_for_k_32768(self):
        rep = f5.savings_report(131072, 32768, 2560)
        self.assertEqual(round(rep["params_removed"] / 1e6, 1), 503.3)
        self.assertEqual(round(rep["vram_saved_gib"]["bf16"], 3), 0.938)
        self.assertEqual(rep["vram_saved_bytes"]["bf16"], 1_006_632_960)
        self.assertEqual(rep["tie_word_embeddings"], False)
        self.assertEqual(f5.savings_report(131072, 131072, 2560)["params_removed"], 0)
        with self.assertRaises(f5.PruneError):
            f5.savings_report(131072, 0, 2560)
        tied = f5.savings_report(131072, 32768, 2560, untied=False)
        self.assertEqual(tied["params_removed"], 98_304 * 2560)  # one matrix only


class TestSelection(unittest.TestCase):
    def test_matches_audit_selection_code(self):
        rng = random.Random(7)

        def audit_reference(v, mandatory, ascii_ids, counter, k):  # scripts/f5_vocab_pruning_audit.py main()
            eligible = [i for i in range(v)
                        if i not in mandatory and (i in ascii_ids or counter.get(i, 0) > 0)]
            eligible.sort(key=lambda i: (-counter.get(i, 0), i))
            return set(mandatory) | set(eligible[: k - len(mandatory)])

        for _ in range(50):
            v = rng.randint(40, 400)
            mandatory = set(rng.sample(range(v), 5))
            ascii_ids = set(rng.sample(range(v), v // 3))
            counter = {i: rng.randint(1, 30) for i in rng.sample(range(v), v // 4)}
            k = rng.randint(5, v)
            self.assertEqual(set(f5.select_keep_ids(vocab_size=v, mandatory=mandatory, ascii_ids=ascii_ids,
                                                    train_counter=counter, target_vocab=k)),
                             audit_reference(v, mandatory, ascii_ids, counter, k))
        keep = f5.select_keep_ids(vocab_size=10, mandatory={0, 1}, ascii_ids=set(),
                                  train_counter={4: 1, 7: 1}, target_vocab=4)
        self.assertEqual(keep, [0, 1, 4, 7])  # mandatory first, train-positive by id, ascending output
        with self.assertRaisesRegex(f5.PruneError, "too small"):
            f5.select_keep_ids(vocab_size=10, mandatory={0, 1}, ascii_ids=set(), train_counter={},
                               target_vocab=4)
        with self.assertRaisesRegex(f5.PruneError, "outside"):
            f5.select_keep_ids(vocab_size=10, mandatory={0, 1}, ascii_ids=set(), train_counter={},
                               target_vocab=1)

    def test_mandatory_composition_and_merge_tree_stats(self):
        tok = _synth_tokenizer()
        self.assertEqual(f5.mandatory_ids(tok), set(range(256 + len(ADDED))))
        stats = f5.merge_tree_stats(tok, _keep_ids(tok))
        self.assertEqual(stats["kept_merge_result_tokens"], len(KEPT_PIECES))
        self.assertEqual((stats["formable"], stats["not_formable"]), (len(KEPT_PIECES) - 1, 1))  # "Ġx."
        self.assertEqual(stats["not_recursively_formable"], 1)
        comp = f5.composition_stats(tok, _keep_ids(tok))
        self.assertEqual((comp["mandatory"], comp["kept"]), (264, 270))


# ---------------------------------------------------------------- fake tensor IO (no torch)
class _FT:
    """Fake tensor: list of rows (or scalars for 1-D) plus a dtype name."""

    def __init__(self, rows, dtype="bf16"):
        self.rows, self.dtype = rows, dtype

    @property
    def shape(self):
        first = self.rows[0]
        return (len(self.rows), len(first)) if isinstance(first, list) else (len(self.rows),)

    def numel(self):
        return sum(len(r) for r in self.rows) if isinstance(self.rows[0], list) else len(self.rows)

    def __eq__(self, other):
        return isinstance(other, _FT) and self.rows == other.rows and self.dtype == other.dtype

    __hash__ = None


class _Shard:
    def __init__(self, payload):
        self.payload = payload

    def keys(self):
        return sorted(self.payload["tensors"])

    def get_tensor(self, name):
        return copy.deepcopy(self.payload["tensors"][name])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeIO:
    """Same duck-typed API as f5.TorchSafetensorsIO, storing tensors with pickle."""

    SIZES = {"bf16": 2, "fp32": 4}

    @staticmethod
    def _load(path):
        with open(path, "rb") as handle:
            return pickle.load(handle)

    def save_shard(self, tensors, path, metadata):
        with open(path, "wb") as handle:
            pickle.dump({"tensors": tensors, "metadata": metadata}, handle)

    def shard_keys(self, path):
        return sorted(self._load(path)["tensors"])

    def shard_metadata(self, path):
        return dict(self._load(path).get("metadata") or {})

    def shard_nbytes(self, path):
        return sum(self.describe(t)["nbytes"] for t in self._load(path)["tensors"].values())

    def open_shard(self, path):
        return _Shard(self._load(path))

    def select_rows(self, tensor, rows):
        return _FT([tensor.rows[i] for i in rows], tensor.dtype)

    def describe(self, tensor):
        return {"shape": list(tensor.shape), "dtype": tensor.dtype,
                "nbytes": tensor.numel() * self.SIZES[tensor.dtype]}

    def tensors_equal(self, a, b):
        return a == b


def _make_checkpoint(folder: Path, tok: dict, *, single_file=False,
                     embedding_key="backbone.embeddings.weight", extra=None) -> dict:
    """Fake Dory-shaped checkpoint: sharded (or single-file) weights + tokenizer / config files."""
    folder.mkdir(parents=True)
    v, h = len(tok["model"]["vocab"]), 4
    tensors = {
        embedding_key: _FT([[i, i + 1, i + 2, i + 3] for i in range(v)]),
        "lm_head.weight": _FT([[100 * i + j for j in range(h)] for i in range(v)]),
        "lm_head.logit_scale": _FT([i / 8 for i in range(v)], dtype="fp32"),
        "backbone.layers.0.mlp.gate_proj.weight": _FT([[1, 2, 3, 4]] * 8),
        "backbone.layers.0.attn_alpha": _FT([7, 7, 7, 7]),
    }
    tensors.update(extra or {})
    io = FakeIO()
    names = sorted(tensors)
    if single_file:
        io.save_shard(tensors, folder / "model.safetensors", {"format": "pt"})
    else:
        first, second = names[:3], names[3:]
        io.save_shard({k: tensors[k] for k in first}, folder / "model-00001-of-00002.safetensors",
                      {"format": "pt"})
        io.save_shard({k: tensors[k] for k in second}, folder / "model-00002-of-00002.safetensors",
                      {"format": "pt"})
        (folder / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": 0},
            "weight_map": {k: ("model-00001-of-00002.safetensors" if k in first
                               else "model-00002-of-00002.safetensors") for k in names}}), encoding="utf-8")
    (folder / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>", "eos_token": "</s>",
        "pad_token": "<pad>",
        "added_tokens_decoder": {str(a["id"]): {"content": a["content"], "special": a["special"]}
                                 for a in tok["added_tokens"]}}), encoding="utf-8")
    old = tok["model"]["vocab"]
    (folder / "config.json").write_text(json.dumps({
        "model_type": "dory", "hidden_size": h, "vocab_size": v, "tie_word_embeddings": False,
        "bos_token_id": old["<s>"], "eos_token_id": old["</s>"], "pad_token_id": old["<pad>"]}),
        encoding="utf-8")
    (folder / "generation_config.json").write_text(json.dumps({
        "eos_token_id": [old["</s>"], old["<pad>"]],
        "suppress_token_ids": [old["</s>"], old["Ġthere"], old["<unk>"]],
        "do_sample": True}), encoding="utf-8")
    (folder / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")
    return tensors


class TestPruneCheckpoint(unittest.TestCase):
    """`prune_checkpoint` end to end through FakeIO: the same routine --mode prune runs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.tok = _synth_tokenizer(added_last=True)  # added ids shift: a real remap, not identity
        self.keep = _keep_ids(self.tok)

    def _checkpoint(self, name, **kwargs):
        src = self.tmp / name
        tensors = _make_checkpoint(src, self.tok, **kwargs)
        cfg = _read_json(src / "config.json")
        plan = f5.build_prune_plan(self.tok, self.keep, tok_cfg_obj=_read_json(src / "tokenizer_config.json"),
                                   source_cfg=cfg, strict_dory=False)
        return src, tensors, cfg, plan

    def _prune(self, src, out, cfg, plan, **kwargs):
        kwargs.setdefault("strict_dory", False)
        return f5.prune_checkpoint(FakeIO(), checkpoint_dir=src, output_dir=out, plan=plan,
                                   source_cfg=cfg, log=lambda *_: None, **kwargs)

    def _load_output(self, out):
        index = _read_json(out / "model.safetensors.index.json")
        loaded = {}
        io = FakeIO()
        for shard in sorted(set(index["weight_map"].values())):
            with io.open_shard(out / shard) as handle:
                loaded.update({k: handle.get_tensor(k) for k in handle.keys()})
        return index, loaded

    def test_rows_are_selected_in_keep_ids_order(self):
        for single_file in (False, True):
            with self.subTest(single_file=single_file):
                tag = int(single_file)
                src, tensors, cfg, plan = self._checkpoint(f"ckpt_{tag}", single_file=single_file)
                out = self.tmp / f"pruned_{tag}"
                manifest = self._prune(src, out, cfg, plan)
                index, loaded = self._load_output(out)
                io = FakeIO()
                self.assertEqual(sorted(loaded), sorted(tensors))
                self.assertEqual(index["metadata"]["total_size"],
                                 sum(io.describe(t)["nbytes"] for t in loaded.values()))
                for key in ("backbone.embeddings.weight", "lm_head.weight"):
                    self.assertEqual(loaded[key].rows, [tensors[key].rows[i] for i in self.keep])
                    self.assertEqual(loaded[key].shape, (270, 4))
                    self.assertEqual(loaded[key].dtype, tensors[key].dtype)  # dtype preserved
                self.assertEqual(loaded["lm_head.logit_scale"].rows,
                                 [tensors["lm_head.logit_scale"].rows[i] for i in self.keep])
                for key in ("backbone.layers.0.mlp.gate_proj.weight", "backbone.layers.0.attn_alpha"):
                    self.assertEqual(loaded[key], tensors[key])  # untouched tensors are identical
                self.assertEqual(set(index["weight_map"].values()), {"model-00001.safetensors"})
                self.assertTrue((out / "model-00001.safetensors").is_file())
                self.assertEqual(manifest["verification"]["pruned_tensors_match_source_rows"], True)
                self.assertEqual(manifest["tensors"]["embedding"]["before"]["shape"], [275, 4])
                self.assertEqual(manifest["tensors"]["embedding"]["after"]["shape"], [270, 4])
                self.assertEqual(manifest["tensors"]["lm_head"]["after"]["nbytes"], 270 * 4 * 2)
                self.assertEqual(manifest["tensors"]["logit_scale"]["after"]["nbytes"], 270 * 4)
                self.assertEqual(manifest["source_vocab_size"], 275)
                self.assertEqual(manifest["target_vocab_size"], 270)
                self.assertEqual(manifest["savings"]["measured"], {
                    "pruned_tensors_bytes_before": 275 * 4 * 2 * 2 + 275 * 4,
                    "pruned_tensors_bytes_after": 270 * 4 * 2 * 2 + 270 * 4})

    def test_shards_are_repacked_under_the_byte_cap(self):
        src, tensors, cfg, plan = self._checkpoint("ckpt_cap")
        manifest = self._prune(src, self.tmp / "pruned_cap", cfg, plan, shard_size_bytes=3000)
        shards = manifest["output"]["shards"]
        self.assertEqual(len(shards), 2)
        self.assertEqual([s["n_tensors"] for s in shards], [4, 1])
        self.assertEqual([s["bytes"] for s in shards], [2160 + 8 + 64 + 1080, 2160])
        self.assertEqual(manifest["output"]["total_size"], sum(s["bytes"] for s in shards))
        _, loaded = self._load_output(self.tmp / "pruned_cap")
        self.assertEqual(sorted(loaded), sorted(tensors))

    def test_config_tokenizer_and_side_files(self):
        src, tensors, cfg, plan = self._checkpoint("ckpt_files")
        out = self.tmp / "pruned_files"
        self._prune(src, out, cfg, plan)
        cfg_out = _read_json(out / "config.json")
        tok = _read_json(out / "tokenizer.json")
        tok_cfg = _read_json(out / "tokenizer_config.json")
        gen = _read_json(out / "generation_config.json")
        vocab = tok["model"]["vocab"]
        self.assertEqual(cfg_out["vocab_size"], 270)
        self.assertEqual((cfg_out["bos_token_id"], cfg_out["eos_token_id"], cfg_out["pad_token_id"]),
                         (vocab["<s>"], vocab["</s>"], vocab["<pad>"]))
        self.assertEqual((cfg_out["bos_token_id"], cfg_out["eos_token_id"], cfg_out["pad_token_id"]),
                         (263, 264, 265))
        self.assertEqual(len(vocab), 270)
        self.assertEqual({a["content"]: a["id"] for a in tok["added_tokens"]}["<think>"], 266)
        self.assertEqual(list(f5.iter_merge_pairs(tok["model"]["merges"])),
                         [tuple(p) for p in EXPECTED_MERGES])
        self.assertEqual(sorted(map(int, tok_cfg["added_tokens_decoder"])),
                         sorted(a["id"] for a in tok["added_tokens"]))
        self.assertEqual(gen["eos_token_id"], [vocab["</s>"], vocab["<pad>"]])
        self.assertEqual(gen["suppress_token_ids"], [vocab["</s>"], vocab["<unk>"]])  # "Ġthere" pruned
        self.assertEqual(gen["do_sample"], True)
        self.assertEqual((out / "chat_template.jinja").read_text(encoding="utf-8"),
                         "{{ messages[0].content }}")
        self.assertEqual(sorted(p.name for p in out.iterdir()), [
            "chat_template.jinja", "config.json", "f5_prune_manifest.json", "f5_prune_plan.json",
            "f5_savings_report.json", "generation_config.json", "model-00001.safetensors",
            "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"])
        written = _read_json(out / "f5_prune_plan.json")
        self.assertEqual(written["keep_ids"], self.keep)
        self.assertEqual([written["old_to_new"][str(i)] for i in self.keep], list(range(270)))
        self.assertEqual(written["source"]["checkpoint_dir"], str(src))

    def test_embedding_key_is_auto_detected(self):
        src, tensors, cfg, plan = self._checkpoint("ckpt_key", embedding_key="model.embed_tokens.weight")
        manifest = self._prune(src, self.tmp / "pruned_key", cfg, plan)
        self.assertEqual(manifest["tensors"]["embedding"]["name"], "model.embed_tokens.weight")
        _, loaded = self._load_output(self.tmp / "pruned_key")
        self.assertEqual(loaded["model.embed_tokens.weight"].rows,
                         [tensors["model.embed_tokens.weight"].rows[i] for i in self.keep])

    def test_refuses_unsafe_targets_and_cleans_up(self):
        src, tensors, cfg, plan = self._checkpoint("ckpt_refuse")
        out = self.tmp / "pruned_refuse"
        with self.assertRaisesRegex(f5.PruneError, "inside it"):
            self._prune(src, src / "nested", cfg, plan)
        self._prune(src, out, cfg, plan)
        with self.assertRaisesRegex(f5.PruneError, "already exists"):
            self._prune(src, out, cfg, plan)
        self._prune(src, out, cfg, plan, overwrite=True)
        self.assertFalse((self.tmp / "pruned_refuse.tmp").exists())  # no temp dir left behind

    def test_leftover_vocab_shaped_tensor(self):
        src, tensors, cfg, plan = self._checkpoint(
            "ckpt_left", extra={"backbone.layers.0.some_rows": _FT([[1, 2, 3, 4]] * 275)})
        out = self.tmp / "pruned_left"
        with self.assertRaisesRegex(f5.PruneError, "left untouched"):
            self._prune(src, out, cfg, plan, strict_dory=True)
        self.assertFalse(out.exists())
        manifest = self._prune(src, out, cfg, plan)  # tolerated (--allow-non-dory), but recorded
        self.assertEqual(manifest["verification"]["leftover_vocab_shaped_tensors"],
                         ["backbone.layers.0.some_rows"])

    def test_row_count_mismatch_is_rejected(self):
        src, tensors, cfg, plan = self._checkpoint("ckpt_rows")
        plan.source_vocab_size = 274  # tokenizer vocab no longer matches the embedding rows
        with self.assertRaisesRegex(f5.PruneError, "rows but the tokenizer vocab is 274"):
            self._prune(src, self.tmp / "pruned_rows", cfg, plan)
        self.assertFalse((self.tmp / "pruned_rows").exists())


# ---------------------------------------------------------------- CLI (subprocess, heavy imports blocked)
_BLOCK = (
    "import sys, runpy\n"
    "for name in ('torch', 'safetensors', 'tokenizers', 'numpy', 'transformers', 'huggingface_hub'):\n"
    "    sys.modules[name] = None\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)


def _cli(*args):
    return subprocess.run([sys.executable, "-c", _BLOCK, str(SCRIPT), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.tok = _synth_tokenizer()
        self.keep = _keep_ids(self.tok)
        self.src = self.tmp / "tok"
        self.src.mkdir()
        (self.src / "tokenizer.json").write_text(json.dumps(self.tok, ensure_ascii=False), encoding="utf-8")
        self.keep_file = self.tmp / "keep.json"
        self.keep_file.write_text(json.dumps(self.keep), encoding="utf-8")
        self.base = ("--mode", "plan", "--tokenizer-json", str(self.src / "tokenizer.json"),
                     "--keep-ids-json", str(self.keep_file), "--output-dir", str(self.tmp / "out"))

    def test_help_works_without_torch(self):
        res = _cli("--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        for flag in ("--mode", "--dry-run-plan", "--checkpoint-dir", "--output-dir", "--keep-ids-json",
                     "--plan-json", "--target-vocab", "--allow-non-dory", "--overwrite"):
            self.assertIn(flag, res.stdout)

    def test_dry_run_plan_prints_audit_savings(self):
        res = _cli("--dry-run-plan", "--target-vocab", "32768")
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["savings"]["params_removed"], 503_316_480)
        self.assertEqual(round(report["savings"]["vram_saved_gib"]["bf16"], 3), 0.938)
        self.assertEqual(sorted(report["candidates"]), ["16384", "32768", "49152", "65536"])
        self.assertEqual(report["config"]["vocab_size"], 131072)
        self.assertEqual(_cli("--dry-run-plan", "--checkpoint-dir", ".").returncode, 1)

    def test_mode_plan_on_synthetic_tokenizer(self):
        out = self.tmp / "out"
        res = _cli(*self.base, "--target-vocab", str(len(self.keep)), "--allow-non-dory")
        self.assertEqual(res.returncode, 0, res.stderr)
        plan = _read_json(out / "f5_prune_plan.json")
        self.assertEqual(plan["keep_ids"], self.keep)
        self.assertEqual([plan["old_to_new"][str(i)] for i in self.keep], list(range(len(self.keep))))
        self.assertEqual(plan["selection"]["method"], "keep_ids_json")
        self.assertEqual(plan["tokenizer_stats"]["dangling_merges_after"], 0)
        pruned = _read_json(out / "tokenizer.json")
        self.assertEqual(sorted(pruned["model"]["vocab"].values()), list(range(len(self.keep))))
        self.assertEqual(list(f5.iter_merge_pairs(pruned["model"]["merges"])),
                         [tuple(p) for p in EXPECTED_MERGES])
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["f5_prune_plan.json", "f5_savings_report.json", "tokenizer.json"])
        # a plan file is a valid --plan-json input and reproduces the same keep set
        res = _cli("--mode", "plan", "--tokenizer-json", str(self.src / "tokenizer.json"),
                   "--plan-json", str(out / "f5_prune_plan.json"), "--output-dir", str(self.tmp / "out2"),
                   "--allow-non-dory")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(_read_json(self.tmp / "out2" / "f5_prune_plan.json")["keep_ids_sha256"],
                         plan["keep_ids_sha256"])

    def test_mode_plan_rejects_bad_inputs(self):
        res = _cli(*self.base)  # a synthetic tokenizer is not the verified Dory profile
        self.assertEqual(res.returncode, 1)
        self.assertIn("Dory 1.0 4B profile", res.stderr)
        res = _cli(*self.base, "--allow-non-dory", "--target-vocab", "999")
        self.assertEqual(res.returncode, 1)
        self.assertIn("--target-vocab 999", res.stderr)
        res = _cli("--mode", "plan", "--tokenizer-json", str(self.src / "tokenizer.json"),
                   "--keep-ids-json", str(self.keep_file), "--allow-non-dory", "--output-dir", str(self.src))
        self.assertEqual(res.returncode, 1)
        self.assertIn("would overwrite", res.stderr)
        self.keep_file.write_text(json.dumps(self.keep[1:]), encoding="utf-8")  # a mandatory id is gone
        res = _cli(*self.base, "--allow-non-dory")
        self.assertEqual(res.returncode, 1)
        self.assertIn("mandatory", res.stderr)
        self.assertEqual((self.src / "tokenizer.json").read_text(encoding="utf-8"),
                         json.dumps(self.tok, ensure_ascii=False))  # the source is never touched
        self.assertFalse((self.tmp / "out").exists())

    def test_prune_without_torch_fails_clearly(self):
        ckpt = self.tmp / "ckpt"
        ckpt.mkdir()
        (ckpt / "tokenizer.json").write_text(json.dumps(self.tok, ensure_ascii=False), encoding="utf-8")
        (ckpt / "config.json").write_text(json.dumps({"vocab_size": len(self.tok["model"]["vocab"])}),
                                          encoding="utf-8")
        res = _cli("--mode", "prune", "--checkpoint-dir", str(ckpt), "--output-dir", str(self.tmp / "o"),
                   "--keep-ids-json", str(self.keep_file), "--allow-non-dory")
        self.assertEqual(res.returncode, 1)
        self.assertIn("torch + safetensors", res.stderr)
        self.assertNotIn("Traceback", res.stderr)


class TestLazyImports(unittest.TestCase):
    def test_heavy_modules_are_not_imported_at_module_level(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        heavy = {"torch", "safetensors", "tokenizers", "numpy", "transformers", "huggingface_hub"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            self.assertFalse(names & heavy, f"module-level import of {names & heavy}")

    def test_importing_the_script_does_not_load_torch(self):
        if importlib.util.find_spec("torch") is not None:
            self.skipTest("torch is installed here; the subprocess tests cover the lazy import")
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("safetensors", sys.modules)


def _dory_ready():
    if importlib.util.find_spec("tokenizers") is None:
        return False
    try:
        f5.default_dory_tokenizer_path()
    except f5.PruneError:
        return False
    return all((ROOT / rel).exists() for rel, _ in f5.TRAIN_SOURCES)


@unittest.skipUnless(_dory_ready(), "needs the Dory tokenizer in the HF cache, `tokenizers` and the corpora")
class TestAuditParityRealDory(unittest.TestCase):
    def test_kept_set_reproduces_the_step1_audit_at_32k(self):
        path = f5.default_dory_tokenizer_path()
        tok = _read_json(path)
        self.assertTrue(all(c["ok"] for c in f5.dory_tokenizer_checks(tok)))
        keep, info = f5.rank_keep_ids(tok, path, 32768)
        self.assertEqual((info["train"]["unique_texts"], info["train"]["tokens"], info["train"]["unique_ids"]),
                         (1359, 1_901_849, 14_509))  # audit §1
        plan = f5.build_prune_plan(tok, keep)  # strict Dory checks on
        comp = plan.stats["composition"]
        self.assertEqual((comp["mandatory"], comp["ascii_python_safe"], comp["non_ascii_train_positive"]),
                         (1256, 31_066, 446))  # audit §3, K=32,768
        tree = plan.stats["merge_tree"]
        self.assertEqual((tree["kept_merge_result_tokens"], tree["formable"], tree["not_formable"]),
                         (31_512, 31_123, 389))  # audit §4
        self.assertEqual(plan.stats["dangling_merges_after"], 0)
        self.assertEqual(len(plan.keep_ids), 32768)
        self.assertEqual(plan.special_tokens["<think>"], {"old_id": 12, "new_id": 12, "special": False})
        self.assertEqual(plan.special_tokens["</think>"], {"old_id": 13, "new_id": 13, "special": False})
        self.assertTrue(all(plan.old_to_new[i] == i for i in range(1256)))


if __name__ == "__main__":
    unittest.main()
