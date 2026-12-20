"""F3 DSL v1: parser, reverse parser, validator + 338-row smoke validation."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# load only lib/f3_dsl.py (stdlib-only, no torch), as in test_registry_runs.py
_spec = importlib.util.spec_from_file_location("f3_dsl", ROOT / "lib" / "f3_dsl.py")
f3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f3)

VALID_COT = (
    "spec: inp -> out iff ret <= n\n"
    "goal: ret ans iff ok\n"
    "inv: all x in set => imp holds\n"
    "ALGO: init x:=0; loop: each elem; ret x\n"
    "edge: empty; n=1; dup\n"
    "CASE: n=0 -> ret empty\n"
    "chk: ex: n=1 => ok; neg: n=0 => fail\n"
    "step: next: print ans"
)
VALID_ANSWER = "```python\nprint(1)\n```"


class TestParse(unittest.TestCase):
    def test_canonical_sections(self):
        p = f3.parse_f3_cot(VALID_COT)
        self.assertEqual(p["spec"], ["inp -> out iff ret <= n"])
        self.assertEqual(p["goal"], ["ret ans iff ok"])
        self.assertEqual(p["inv"], ["all x in set => imp holds"])
        self.assertEqual(p["algo"], ["init x:=0; loop: each elem; ret x"])
        self.assertEqual(p["edge"], ["empty; n=1; dup"])
        self.assertEqual(p["case"], ["n=0 -> ret empty"])
        self.assertEqual(p["chk"], ["ex: n=1 => ok; neg: n=0 => fail"])
        self.assertEqual(p["step"], ["next: print ans"])
        self.assertEqual(p["unlabeled"], [])
        m = p["metrics"]
        self.assertTrue(m["has_structure"])
        self.assertEqual(m["section_coverage"], 1.0)
        self.assertEqual(m["fenced_code_blocks"], 0)
        self.assertEqual(m["hesitation_hits"], 0)
        self.assertFalse(m["empty_cot"])

    def test_continuation_and_unlabeled(self):
        p = f3.parse_f3_cot("preamble line\nspec: first\ncontinued line\nALGO: ret x")
        self.assertEqual(p["unlabeled"], ["preamble line"])
        self.assertEqual(p["spec"], ["first", "continued line"])
        self.assertEqual(p["algo"], ["ret x"])

    def test_think_tags_stripped(self):
        p = f3.parse_f3_cot("<think>spec: x\nALGO: ret x</think>\nfinal answer here")
        self.assertEqual(p["spec"], ["x"])
        self.assertEqual(p["algo"], ["ret x"])

    def test_empty_cot(self):
        for text in ("", "   \n\n", None):
            p = f3.parse_f3_cot(text)
            self.assertTrue(p["metrics"]["empty_cot"])
            self.assertFalse(p["metrics"]["has_structure"])
            self.assertEqual(p["metrics"]["section_coverage"], 0.0)
            for k in f3.ALL_SECTION_KEYS:
                self.assertEqual(p[k], [])
            self.assertEqual(f3.reverse_parse_to_prose(p), "")

    def test_operator_counts_mask_longest_first(self):
        p = f3.parse_f3_cot(VALID_COT)
        ops = p["operator_counts"]
        self.assertEqual(p["operators"], ops)
        self.assertEqual(ops.get("->"), 2)   # spec + CASE
        self.assertEqual(ops.get("<="), 1)
        self.assertEqual(ops.get(":="), 1)
        self.assertEqual(ops.get("iff"), 2)  # spec + goal
        self.assertNotIn("<=>", ops)         # never miscounted inside <=>
        q = f3.parse_f3_cot("spec: a <=> b => c")
        self.assertEqual(q["operator_counts"].get("<=>"), 1)
        self.assertEqual(q["operator_counts"].get("=>"), 1)

    def test_fenced_and_hesitation_metrics(self):
        p = f3.parse_f3_cot("Let's think about spec: x\n```python\ncode\n```\nwait, actually hmm")
        self.assertEqual(p["metrics"]["fenced_code_blocks"], 1)
        self.assertGreaterEqual(p["metrics"]["hesitation_hits"], 3)
        single = f3.parse_f3_cot("spec: x\n```python\nunclosed")
        self.assertEqual(single["metrics"]["fenced_code_blocks"], 1)


class TestReverseParse(unittest.TestCase):
    def test_expansion_headings_and_operators(self):
        prose = f3.reverse_parse_to_prose(f3.parse_f3_cot(VALID_COT))
        for heading in ("Specification:", "Goal:", "Invariant:", "Algorithm:",
                        "Edge cases:", "Cases:", "Check:", "Next step:"):
            self.assertIn(heading, prose)
        lowered = prose.lower()  # lines are sentence-cased during expansion
        self.assertIn("if and only if", lowered)     # iff / <=>
        self.assertIn("therefore", lowered)          # =>
        self.assertIn("maps to", lowered)            # ->
        self.assertIn("is at most", lowered)         # <=
        self.assertIn("initialize", lowered)         # init
        self.assertIn("in the loop:", lowered)       # loop:
        self.assertIn("for each element", lowered)   # each
        self.assertIn("for example:", lowered)       # ex:
        self.assertIn("return", lowered)             # ret
        self.assertIn("print answer", lowered)       # ans, in step section

    def test_deterministic_and_no_double_expansion(self):
        a = f3.reverse_parse_to_prose(f3.parse_f3_cot(VALID_COT))
        b = f3.reverse_parse_to_prose(f3.parse_f3_cot(VALID_COT))
        self.assertEqual(a, b)
        self.assertNotIn("for for", a)
        self.assertNotIn("\x00", a)

    def test_unlabeled_becomes_notes(self):
        prose = f3.reverse_parse_to_prose(f3.parse_f3_cot("some preamble\nspec: inp -> out"))
        self.assertIn("Notes:", prose)
        self.assertIn("input maps to output", prose.lower())


class TestValidate(unittest.TestCase):
    def test_valid_trace_ok(self):
        r = f3.validate_f3_trace(VALID_COT, VALID_ANSWER)
        self.assertTrue(r["ok"], r["issues"])
        self.assertEqual(r["issues"], [])

    def test_empty_answer_fails(self):
        for ans in ("", "  ", None):
            r = f3.validate_f3_trace(VALID_COT, ans)
            self.assertFalse(r["ok"])
            self.assertIn("empty_answer", r["issues"])

    def test_empty_cot_fails(self):
        r = f3.validate_f3_trace("", VALID_ANSWER)
        self.assertFalse(r["ok"])
        self.assertIn("empty_cot", r["issues"])
        self.assertEqual(r["metrics"]["section_coverage"], 0.0)

    def test_fenced_code_leak_fails(self):
        cot = "spec: inp -> out\nALGO: loop: ret x\nchk: ex: ok\n```python\nprint(1)\n```"
        r = f3.validate_f3_trace(cot, VALID_ANSWER)
        self.assertFalse(r["ok"])
        self.assertIn("fenced_code_in_cot", r["issues"])
        self.assertGreaterEqual(r["metrics"]["fenced_code_blocks"], 1)

    def test_hesitation_fails(self):
        cot = "let's think. " + VALID_COT
        r = f3.validate_f3_trace(cot, VALID_ANSWER)
        self.assertFalse(r["ok"])
        self.assertIn("hesitation_markers", r["issues"])
        self.assertGreater(r["metrics"]["hesitation_hits"], 0)

    def test_missing_structure_and_core_fail(self):
        r = f3.validate_f3_trace("just some prose with no markers", VALID_ANSWER)
        self.assertFalse(r["ok"])
        self.assertIn("missing_structure", r["issues"])
        r2 = f3.validate_f3_trace("spec: inp -> out", VALID_ANSWER)
        self.assertFalse(r2["ok"])
        self.assertTrue(any(i.startswith("missing_core_sections:") for i in r2["issues"]))


class TestGrammarFile(unittest.TestCase):
    def test_gbnf_markers_and_no_fenced_code(self):
        text = (ROOT / "docs" / "f3" / "f3_dsl_v1.gbnf").read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^root\s+::=\s*block\+")
        for marker in ('"spec:"', '"goal:"', '"inv:"', '"ALGO:"', '"edge:"',
                       '"CASE:"', '"chk:"', '"step:"'):
            self.assertIn(marker, text)
        for op in ('"->"', '"<=>"', '"=>"', '"<="', '">="', '"!="', '":="'):
            self.assertIn(op, text)
        self.assertNotIn("```", text)  # fenced code excluded by construction


class TestSmoke338(unittest.TestCase):
    def test_all_rows_no_crash_and_stats(self):
        path = ROOT / "data" / "f3" / "f3_structural_sft_338.jsonl"
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        errors, valid = [], 0
        empty = has_structure = fenced_rows = hesitation_rows = 0
        coverage_nonempty = 0.0
        for i, row in enumerate(rows):
            cot, answer = row.get("cot") or "", row.get("answer") or ""
            try:
                parsed = f3.parse_f3_cot(cot)
                prose = f3.reverse_parse_to_prose(parsed)
                verdict = f3.validate_f3_trace(cot, answer)
                if verdict["ok"]:
                    valid += 1
                if parsed["metrics"]["empty_cot"]:
                    empty += 1
                else:
                    coverage_nonempty += parsed["metrics"]["section_coverage"]
                    if not prose.strip():
                        errors.append(f"row {i}: empty prose for non-empty cot")
                if parsed["metrics"]["has_structure"]:
                    has_structure += 1
                if parsed["metrics"]["fenced_code_blocks"] > 0:
                    fenced_rows += 1
                if parsed["metrics"]["hesitation_hits"] > 0:
                    hesitation_rows += 1
            except Exception as exc:  # noqa: BLE001 - smoke test: collect, don't abort
                errors.append(f"row {i}: {exc!r}")

        nonempty = len(rows) - empty
        mean_cov = coverage_nonempty / nonempty if nonempty else 0.0
        print(
            f"SMOKE338 total={len(rows)} empty={empty} has_structure={has_structure} "
            f"valid={valid} fenced_rows={fenced_rows} hesitation_rows={hesitation_rows} "
            f"mean_coverage_nonempty={mean_cov:.3f}"
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 338)
        self.assertEqual(empty, 78)
        self.assertEqual(nonempty, 260)
        # every non-empty row in this corpus carries at least one line-start marker
        self.assertEqual(has_structure, 260)
        # independently recount fenced-code rows straight from the raw cot fields
        raw_fenced = sum(1 for r in rows if "```" in (r.get("cot") or ""))
        self.assertEqual(fenced_rows, raw_fenced)
        self.assertGreater(fenced_rows, 0)
        self.assertTrue(all((r.get("answer") or "").strip() for r in rows))
        self.assertGreater(mean_cov, 0.3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
