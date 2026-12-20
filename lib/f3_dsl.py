"""F3 DSL v1: deterministic parser, reverse parser (prose expansion), validator.

Implements docs/f3/F3_DSL_SPEC_v1.md sections 2-4 (canonical line-start
markers, measured shorthand operators, deterministic expansion) for the
telegraphic-symbolic <think> format. Stdlib-only; no GPU/torch deps.

Canonical markers (audit section 4, cheapest newline-context forms):
spec:, goal:, inv:, ALGO:, edge:, CASE:, chk:, step:
Matching is line-start anchored and case-insensitive (canonical forms are
exact-case); continuation lines belong to the current section, lines before
the first marker are `unlabeled`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

# --- markers / sections -------------------------------------------------------

SECTION_KEYS = ["spec", "goal", "inv", "algo", "edge", "case", "chk", "step"]
ALL_SECTION_KEYS = SECTION_KEYS + ["unlabeled"]
CORE_SECTIONS = ("spec", "algo", "chk")

_HEADINGS = {
    "spec": "Specification",
    "goal": "Goal",
    "inv": "Invariant",
    "algo": "Algorithm",
    "edge": "Edge cases",
    "case": "Cases",
    "chk": "Check",
    "step": "Next step",
    "unlabeled": "Notes",
}
# canonical output order for reverse expansion
_EXPAND_ORDER = ["spec", "goal", "inv", "algo", "edge", "case", "chk", "step", "unlabeled"]

_MARKER_RE = re.compile(
    r"^\s*(spec|goal|inv|ALGO|algo|edge|CASE|case|chk|step)\s*:\s*(.*?)\s*$",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>(.*)", re.DOTALL | re.IGNORECASE)

_FENCE = "```"

# --- operators ----------------------------------------------------------------

# Symbol operators, masked longest-first so "<=>" is never counted as "=>".
_SYMBOL_OPS = ["<=>", "->", "=>", ":=", "==", "!=", "<=", ">=", "<", ">", "&&", "||", "&", "|"]
# Distinctive shorthand word operators (word-boundary counted).
_WORD_OPS = [
    "iff", "equiv", "imp", "le", "ge", "ne", "bec", "mem", "dedup", "init",
    "loop", "ret", "each", "all", "ex", "mod", "inp", "out", "ans", "contra", "pf",
]

# Hesitation/filler phrases deleted (never translated) per spec section 3.
# Greedy longest-match so "let's think about" counts once, not three times.
_HESITATION_PHRASES = [
    "we need to think about", "let's think about", "let me think",
    "let's think", "in other words", "hold on", "actually", "hmm",
    "okay", "wait,", "wait", "let's",
]
_HESITATION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in sorted(_HESITATION_PHRASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _strip_think(text: str) -> str:
    m = _THINK_RE.search(text)
    if m:
        return m.group(1)
    m = _THINK_OPEN_RE.search(text)
    if m:
        return m.group(1)
    return text


def _count_fenced_blocks(text: str) -> int:
    occ = text.count(_FENCE)
    return occ // 2 + (occ % 2)  # an unclosed fence still counts as one block


def _hesitation_counts(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for m in _HESITATION_RE.finditer(text):
        key = m.group(0).lower().rstrip(",")
        # normalize variants back to the canonical phrase when possible
        for p in _HESITATION_PHRASES:
            if m.group(0).lower().startswith(p.rstrip(",")) or p.rstrip(",") == key:
                key = p
                break
        counts[key] = counts.get(key, 0) + 1
    return counts


def _operator_counts(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    remaining = text
    for op in _SYMBOL_OPS:
        n = remaining.count(op)
        if n:
            counts[op] = n
            remaining = remaining.replace(op, " " * len(op))
    for w in _WORD_OPS:
        n = len(re.findall(r"\b" + re.escape(w) + r"\b", text))
        if n:
            counts[w] = n
    n = text.count("O()")
    if n:
        counts["O()"] = n
    return counts


# --- public API ---------------------------------------------------------------

def parse_f3_cot(text: Optional[str]) -> dict:
    """Deterministically parse an F3-v1 CoT into structured sections.

    Returns a dict with one list of content lines per section key
    (spec, goal, inv, algo, edge, case, chk, step, unlabeled), `operators`
    and `operator_counts` (same dict), `hesitation_detail`, and `metrics`:
    has_structure (bool), section_coverage (present labeled sections / 8),
    fenced_code_blocks (int, fence pairs; unclosed fence counts as one),
    hesitation_hits (int), plus total/labeled/unlabeled line counts,
    sections_present, and empty_cot. <think>...</think> tags are stripped
    when present; blank lines are dropped.
    """
    body = _strip_think(text or "")
    parsed: dict = {k: [] for k in ALL_SECTION_KEYS}
    seen: List[str] = []
    current = "unlabeled"
    total_lines = 0
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        total_lines += 1
        m = _MARKER_RE.match(raw_line)
        if m:
            current = m.group(1).lower()
            if current not in seen:
                seen.append(current)
            content = m.group(2).strip()
            if content:
                parsed[current].append(content)
        else:
            parsed[current].append(line)

    labeled = len(seen)
    metrics = {
        "has_structure": labeled > 0,
        "sections_present": list(seen),
        "section_coverage": (labeled / len(SECTION_KEYS)) if SECTION_KEYS else 0.0,
        "fenced_code_blocks": _count_fenced_blocks(body),
        "hesitation_hits": sum(_hesitation_counts(body).values()),
        "total_lines": total_lines,
        "labeled_lines": labeled,
        "unlabeled_lines": total_lines - labeled,
        "empty_cot": total_lines == 0,
    }
    parsed["operators"] = _operator_counts(body)
    parsed["operator_counts"] = parsed["operators"]
    parsed["hesitation_detail"] = _hesitation_counts(body)
    parsed["metrics"] = metrics
    return parsed


# --- reverse expansion (spec section 4, deterministic) ------------------------

def _expand_line(line: str) -> str:
    s = line
    # complexity notation first (before generic paren content is touched)
    s = re.sub(r"O\(([^)]+)\)", r"time complexity O(\1)", s)
    s = s.replace("O()", "time complexity")
    # unicode symbols (spec section 3 measured forms)
    for sym, prose in [
        ("⇔", " if and only if "), ("⇒", " therefore "), ("→", " maps to "),
        ("Σ", " sum over all "), ("Π", " product over all "), ("∈", " is in the set "),
        ("≤", " is at most "), ("≥", " is at least "), ("∀", " for all "),
        ("∃", " there exists "), ("∧", " and "), ("∨", " or "), ("¬", " not "),
        ("∅", " the empty set "), ("⊥", " contradiction "),
    ]:
        s = s.replace(sym, prose)
    # symbol operators, longest first
    for sym, prose in [
        ("<=>", " if and only if "), ("=>", " therefore "), ("->", " maps to "),
        (":=", " is set to "), ("&&", " and "), ("||", " or "),
        ("==", " equals "), ("!=", " is not equal to "),
        ("<=", " is at most "), (">=", " is at least "),
        ("<", " is less than "), (">", " is greater than "),
        ("&", " and "), ("|", " or "),
    ]:
        s = s.replace(sym, prose)
    s = re.sub(r"!(?=\s|$)", " not ", s)
    s = s.replace("=", " equals ")
    # colon shorthand prefixes (longest/most-specific first)
    for prefix, prose in [
        ("ex:", "for example:"), ("note:", "note that"), ("given:", "suppose that"),
        ("let:", "let us consider"), ("use:", "we can use"), ("need:", "we need to"),
    ]:
        s = re.sub(r"\b" + re.escape(prefix), prose, s)
    s = re.sub(r"\bloop:", "\x00zzloopzz\x00", s)  # protect from word expansion below
    # word shorthands, word-boundary only; guard already-expanded phrases
    s = re.sub(r"\bfor each element\b", "\x00each\x00", s)
    s = re.sub(r"\bfor all\b", "\x00all\x00", s)
    word_map = [
        ("iff", "if and only if"), ("equiv", "is equivalent to"), ("imp", "implies"),
        ("bec", "because"), ("le", "is at most"), ("ge", "is at least"),
        ("ne", "is not equal to"), ("each", "for each element"), ("all", "for all"),
        ("ex", "there exists"), ("mem", "memory"), ("dedup", "deduplicate"),
        ("init", "initialize"), ("loop", "iterate over"), ("ret", "return"),
        ("mod", "modulo"), ("inp", "input"), ("out", "output"),
        ("ans", "answer"), ("pf", "proof"), ("contra", "by contradiction"),
    ]
    for w, prose in word_map:
        s = re.sub(r"\b" + re.escape(w) + r"\b", prose, s)
    s = s.replace("\x00each\x00", "for each element").replace("\x00all\x00", "for all")
    s = s.replace("\x00zzloopzz\x00", "in the loop:")
    # tidy whitespace/punctuation spacing, sentence-case the first letter
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.;,])", r"\1", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def reverse_parse_to_prose(parsed: dict) -> str:
    """Expand a parsed F3-v1 block dict back into a readable English outline.

    Deterministic: canonical section order, longest-match operator expansion
    (spec section 4). Empty sections are skipped; an all-empty parse -> "".
    """
    if not parsed:
        return ""
    blocks: List[str] = []
    for key in _EXPAND_ORDER:
        lines = parsed.get(key) or []
        expanded = [_expand_line(str(ln)) for ln in lines]
        expanded = [ln for ln in expanded if ln]
        if not expanded:
            continue
        body = "\n".join("- " + ln for ln in expanded)
        blocks.append(f"{_HEADINGS[key]}:\n{body}")
    return "\n\n".join(blocks)


def validate_f3_trace(cot: Optional[str], answer: Optional[str]) -> dict:
    """Validate one F3 trace. Returns {"ok": bool, "issues": [...], "metrics": {...}}.

    Failure issues: empty_answer, fenced_code_in_cot, empty_cot,
    missing_structure, missing_core_sections:<names> (core = spec/algo/chk),
    hesitation_markers. `ok` is True iff issues is empty.
    """
    parsed = parse_f3_cot(cot)
    metrics = dict(parsed["metrics"])
    issues: List[str] = []

    if not answer or not str(answer).strip():
        issues.append("empty_answer")
    if metrics["fenced_code_blocks"] > 0:
        issues.append("fenced_code_in_cot")
    if metrics["empty_cot"]:
        issues.append("empty_cot")
    elif not metrics["has_structure"]:
        issues.append("missing_structure")
    else:
        missing_core = [k for k in CORE_SECTIONS if k not in metrics["sections_present"]]
        if missing_core:
            issues.append("missing_core_sections:" + ",".join(missing_core))
    if metrics["hesitation_hits"] > 0:
        issues.append("hesitation_markers")

    return {"ok": not issues, "issues": issues, "metrics": metrics}
