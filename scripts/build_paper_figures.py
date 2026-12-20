#!/usr/bin/env python3
"""Build publication-grade, self-contained SVG figures for the Dory paper.

Usage::

    python scripts/build_paper_figures.py

Python stdlib only (no matplotlib, no third-party fonts, no external links).
Every plotted number is a *verified* value transcribed from one of these files:

  * docs/paper/DRAFT_DORY_COMPRESSION.md                     (paper draft, sections 4.5 / 4.6)
  * docs/status/OOD_AUTOPSY_F1C_2026-12-16.md               (OOD autopsy, sections 1 / 2)
  * data/f3/stats_f3_clean.json                             (exact F3 clean-v2 token counts)
  * docs/status/F5_VOCAB_AUDIT_2026-12-16.md                (vocab pruning, sections 3 / 4)
  * docs/f4/F4_SPHERICAL_COCONUT_SPEC.md                    (cost equations, section 2)

Derived quantities (percentages, ratios) are recomputed *from* those verified
values and asserted against the values printed in the ledgers. No number is
extrapolated, estimated, or invented. Where a value is definitional rather than
measured (the unpruned 131K vocabulary), it is labelled as such in the figure.

Fig. 1 also carries an explicit auto-load hook for upcoming Night1 / F3
Pareto JSONs in results/eval_out/night1_ablations/: files with HE+/MBPP+
Pareto records are plotted automatically; absent or not-yet-compatible files
are skipped gracefully and the status is printed on the figure.
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

# Repository-relative destinations (resolved inside main(); module level stays
# pure so the repo's scripts/ AST audit in tests/test_critical.py stays happy).
FIG_DIR_REL = "docs/paper/figures"
NIGHT1_DIR_REL = "results/eval_out/night1_ablations"
FATHOM_DIR_REL = "results/eval_out/wave3_fathom_move37"
# Short display names for auto-loaded Night1/F3 arms (fallback: de-underscored tag).
NIGHT1_LABELS = {
    "f1c_guard16": "F1c+Guard16",
    "f1b_f3prompt": "F1b+F3Prompt",
    "f3_struct_ood": "F3-Clean",
    "fathom_code_ood": "Fathom-Code LoRA",
}
# F1b Pure SFT merged OOD summaries (overall + thinking/empty-CoT split).
F1B_OOD_REL = {
    "he_plus": "results/eval_out/night1_ablations/f1b_ood_he_plus_summary.json",
    "mbpp_plus": "results/eval_out/night1_ablations/f1b_ood_mbpp_plus_summary.json",
}
F1B_OOD_REQUIRED = ("n", "pass1", "cot_mean", "total_mean", "wall_s",
                    "thinking_pass1", "empty_cot_pass1", "n_thinking", "n_empty_cot")

# --------------------------------------------------------------------------
# Design tokens: Okabe-Ito colorblind-safe palette, crisp academic white
# --------------------------------------------------------------------------
INK = "#1A1A1A"
MUTED = "#555555"
AXIS = "#333333"
GRID = "#E5E5E5"
LIGHT = "#F7F7F7"
WHITE = "#FFFFFF"
BLUE = "#0072B2"        # Okabe-Ito blue: Base L2
VERMILLION = "#D55E00"  # Okabe-Ito vermillion: F1c overall
GREEN = "#009E73"       # Okabe-Ito bluish green: conditional thinking
ORANGE = "#E69F00"      # Okabe-Ito orange
SKY = "#56B4E9"         # Okabe-Ito sky blue
PURPLE = "#CC79A7"      # Okabe-Ito reddish purple
FONT = "Helvetica, Arial, sans-serif"  # generic stack, no font file / link
FORBIDDEN = ("NaN", "None", "nan", "none")

# --------------------------------------------------------------------------
# Verified data (transcription only; provenance in comments)
# --------------------------------------------------------------------------

# docs/paper/DRAFT_DORY_COMPRESSION.md §4.5 + docs/status/OOD_AUTOPSY_F1C_2026-12-16.md §1/§2
PARETO = {
    "he_plus": {
        "label": "HumanEval+", "n": 164,
        "base": {"pass1": 0.902439, "total": 5465.604, "passed": 148},  # gate row, line 9
        "f1c": {"pass1": 0.859756, "total": 1226.02, "passed": 141},
        "think": {"pass1": 0.930233, "total": 1984.23, "n": 86, "passed": 80},
        "nothink": {"pass1": 0.782051, "total": 390.05, "n": 78, "passed": 61},
        "delta_pp": -4.27, "speedup": 4.46,          # autopsy §1 exact deltas
        "fail_share": 73.9, "fisher_p": "0.0072",
    },
    "mbpp_plus": {
        "label": "MBPP+", "n": 378,
        "base": {"pass1": 0.785714, "total": 4215.987, "passed": 297},  # gate row, line 10
        "f1c": {"pass1": 0.722222, "total": 853.76, "passed": 273},
        "think": {"pass1": 0.840206, "total": 1440.42, "n": 194, "passed": 163},
        "nothink": {"pass1": 0.597826, "total": 235.21, "n": 184, "passed": 110},
        "delta_pp": -6.35, "speedup": 4.94,
        "fail_share": 70.5, "fisher_p": "1.7e-7",
    },
}

# docs/paper/DRAFT_DORY_COMPRESSION.md §4.6 + data/f3/stats_f3_clean.json
F1A_TOKENS = 1_037_365          # "338 traces, 1,037,365 think tokens"
LEXICAL_PCT = 1.66             # "lexical swaps alone save only 1.66% combined"
BPE_REJECTED = 14              # "14 intuitive rules rejected by BPE ... not applied"
STRUCTURAL_V1 = 523_266        # stats_f3_clean.json before_tokens.total
CLEAN_V2 = 520_999             # stats_f3_clean.json after_tokens.total
REDUCTION_TOKENS = 2_267       # stats_f3_clean.json reduction_tokens
REDUCTION_PCT_V1 = 49.56       # draft §4.6 "1,037,365 -> 523,266 (-49.56%)"
CLEAN_PCT_VS_260 = 0.43        # stats_f3_clean.json reduction_pct_vs_input_260
FENCED_STRIPPED = 747          # draft §4.6 "stripping 747 fenced code drafts"
HESITATIONS_REMOVED = 1434     # stats_f3_clean.json hesitation_hits / hesitation_phrases_removed
GBNF_OK = 260                  # stats_f3_clean.json compliance_after.ok_rows
GBNF_TOTAL = 260               # stats_f3_clean.json n_rows_out
GBNF_PCT = 100.0               # stats_f3_clean.json compliance_after.ok_pct
BIT_IDENTICAL = 338            # draft §4.6 "338/338 answers bit-identical"

# docs/f4/F4_SPHERICAL_COCONUT_SPEC.md §2 (cost equations) and its companion
# calculator `python scripts/f4_spherical_coconut_proto.py --analyze-compute`
# (defaults: prompt=512, think_f1c=1200, think_f3=600, code=350, K=16,
#  latent_replaces=240). Values are matmul GFLOP/problem, one decimal as printed.
F4_GFLOP = [
    ("Vertical L4 (on F3)", 24184.7),
    ("F1c (L2 all)", 20413.2),
    ("F3-clean (L2 all)", 14373.4),
    ("Spherical Coconut L2", 12127.9),
    ("Spherical Coconut L1", 10349.5),
]

# docs/status/F5_VOCAB_AUDIT_2026-12-16.md §3 (OOD comb. occ cov) and §4 (VRAM saved)
# (label, K, BF16 GiB, INT8 GiB, OOD coverage %)
F5 = [
    ("16K", 16384, 1.094, 0.547, 95.621),
    ("32K", 32768, 0.938, 0.469, 98.245),
    ("49K", 49152, 0.781, 0.391, 99.312),
    ("65K", 65536, 0.625, 0.312, 99.727),
    # Definitional baseline (NOT a table measurement): K = V => 0 rows removed,
    # so 0 GiB saved and every original id is kept => 100% coverage by definition.
    ("131K", 131072, 0.0, 0.0, 100.0),
]


def f4_accounting_check() -> None:
    """Recompute the F4 bars from the spec's §2 equations; assert parity.

    M(L) = 2 * (16 + 20L) * 83,886,080 / 1e9 GFLOP/position,
    lm_head = 0.671 GFLOP per visible generated position (335,544,320 params).
    Pair = one attn sublayer (28,835,840) + one mlp (55,050,240) = 83,886,080.
    """
    pair, lm_head = 83_886_080, 335_544_320
    p, t1, t3, code, k, replaced = 512, 1200, 600, 350, 16, 240
    latent_seg, remaining = k + 2, t3 - replaced

    def gflop(segments, visible):
        pair_touches = sum(c * (16 + 20 * loops) for c, loops in segments) * pair
        return 2.0 * (pair_touches + visible * lm_head) / 1e9

    computed = {
        "Vertical L4 (on F3)": gflop([(p + t3 + code, 4)], t3 + code),
        "F1c (L2 all)": gflop([(p + t1 + code, 2)], t1 + code),
        "F3-clean (L2 all)": gflop([(p + t3 + code, 2)], t3 + code),
        "Spherical Coconut L2": gflop(
            [(p, 2), (latent_seg, 2), (remaining + code, 2)], 2 + remaining + code),
        "Spherical Coconut L1": gflop(
            [(p, 1), (latent_seg, 1), (remaining + code, 2)], 2 + remaining + code),
    }
    for name, printed in F4_GFLOP:
        assert abs(computed[name] - printed) < 0.06, (name, computed[name], printed)


def f3_check() -> float:
    """Recompute the -49.78% funnel reduction from the two exact token counts."""
    pct = (1.0 - CLEAN_V2 / F1A_TOKENS) * 100.0
    assert round(pct, 2) == 49.78, pct
    assert round((1.0 - STRUCTURAL_V1 / F1A_TOKENS) * 100.0, 2) == REDUCTION_PCT_V1
    assert STRUCTURAL_V1 - CLEAN_V2 == REDUCTION_TOKENS
    return pct


# --------------------------------------------------------------------------
# Minimal, dependency-free SVG canvas
# --------------------------------------------------------------------------

def esc(value) -> str:
    return (str(value).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def num(value) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite coordinate")
        s = f"{value:.2f}".rstrip("0").rstrip(".")
        return s or "0"
    return str(value)


def text_width(s, size):
    """Conservative monospace-ish width estimate for a label (no font metrics)."""
    return len(s) * size * 0.55


def text_box(x, y, s, size, anchor="start"):
    """Bounding box (x, y, w, h) of a baseline-anchored label."""
    w, h = text_width(s, size), size * 1.15
    if anchor == "end":
        x -= w
    elif anchor == "middle":
        x -= w / 2
    return (x, y - size * 0.85, w, h)


def _overlap_area(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = min(ax + aw, bx + bw) - max(ax, bx)
    dy = min(ay + ah, by + bh) - max(ay, by)
    return dx * dy if dx > 0 and dy > 0 else 0.0


def place_label(x, y, s, size, markers, placed):
    """Pick the least-overlapping candidate offset (candidate order breaks ties)."""
    candidates = [
        (x + 10, y - 9, "start"), (x + 10, y + 16, "start"),
        (x - 10, y - 9, "end"), (x - 10, y + 16, "end"),
        (x, y - 14, "middle"), (x, y + 22, "middle"),
        (x + 10, y - 27, "start"), (x - 10, y + 34, "end"),
        (x + 10, y + 34, "start"), (x - 10, y - 27, "end"),
        (x + 10, y - 45, "start"), (x - 10, y + 52, "end"),
        (x + 14, y + 52, "start"), (x - 14, y - 45, "end"),
    ]
    best = None
    for cx, cy, anchor in candidates:
        box = text_box(cx, cy, s, size, anchor)
        score = sum(_overlap_area(box, (mx - r, my - r, 2 * r, 2 * r))
                    for mx, my, r in markers)
        score += sum(_overlap_area(box, b) for b in placed) * 1.5
        if best is None or score < best[0]:
            best = (score, cx, cy, anchor, box)
        if score == 0:
            break
    _score, cx, cy, anchor, box = best
    placed.append(box)
    return cx, cy, anchor


def attrs(**kw) -> str:
    out = []
    for key, value in kw.items():
        if value is None:
            continue
        out.append(f'{key.replace("_", "-")}="{esc(value)}"')
    return " ".join(out)


class SVG:
    def __init__(self, width, height, title, desc):
        self.width, self.height = width, height
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg {attrs(xmlns="http://www.w3.org/2000/svg", width=width, height=height, viewBox=f"0 0 {width} {height}", role="img", **{"aria-labelledby": "figtitle figdesc"})}>',
            f'  <title id="figtitle">{esc(title)}</title>',
            f'  <desc id="figdesc">{esc(desc)}</desc>',
            f'  <rect {attrs(x=0, y=0, width=width, height=height, fill=WHITE)}/>',
        ]

    def add(self, markup):
        self.parts.append("  " + markup)

    def rect(self, x, y, w, h, **kw):
        self.add(f'<rect {attrs(x=num(x), y=num(y), width=num(w), height=num(h), **kw)}/>')

    def line(self, x1, y1, x2, y2, **kw):
        self.add(f'<line {attrs(x1=num(x1), y1=num(y1), x2=num(x2), y2=num(y2), **kw)}/>')

    def circle(self, cx, cy, r, **kw):
        self.add(f'<circle {attrs(cx=num(cx), cy=num(cy), r=num(r), **kw)}/>')

    def polygon(self, points, **kw):
        pts = " ".join(f"{num(x)},{num(y)}" for x, y in points)
        self.add(f'<polygon {attrs(points=pts, **kw)}/>')

    def text(self, x, y, s, size=12, fill=INK, anchor="start", weight="normal", **kw):
        self.add(f'<text {attrs(x=num(x), y=num(y), font_family=FONT, font_size=num(size), fill=fill, text_anchor=anchor, font_weight=weight, **kw)}>{esc(s)}</text>')

    def label_box(self, x, y, w, h, s, size=10.5, fill=INK, weight="bold"):
        """Small white-backed label so text stays readable over bars/grid."""
        self.rect(x, y, w, h, fill=WHITE, opacity=0.9)
        self.text(x + w / 2, y + h - 3, s, size=size, fill=fill, anchor="middle", weight=weight)

    def swatch(self, x, y, color, label, marker="rect", size=11.5, hollow=False):
        fill = WHITE if hollow else color
        if marker == "rect":
            self.rect(x, y - 10, 13, 13, fill=fill, stroke=color, stroke_width=2 if hollow else 1)
        elif marker == "circle":
            self.circle(x + 6, y - 4, 6.5, fill=fill, stroke=color, stroke_width=2 if hollow else 1)
        elif marker == "diamond":
            self.polygon([(x + 6, y - 12), (x + 13, y - 4), (x + 6, y + 4), (x - 1, y - 4)],
                         fill=fill, stroke=color, stroke_width=2 if hollow else 1)
        elif marker == "line":
            self.line(x, y - 4, x + 13, y - 4, stroke=color, stroke_width=2, stroke_dasharray="4 3")
            self.circle(x + 6, y - 4, 3.5, fill=color)
        self.text(x + 20, y, label, size=size, fill=INK)

    def dashed_note(self, x, y, w, h, lines, size=11, color=MUTED, fill="#FCFCFC"):
        self.rect(x, y, w, h, fill=fill, stroke=color, stroke_width=1.2, stroke_dasharray="5 4")
        for i, (txt, bold) in enumerate(lines):
            self.text(x + 14, y + 20 + i * (size + 6), txt, size=size,
                      fill=INK if bold else color, weight="bold" if bold else "normal")

    def save(self, path: Path):
        raw = "\n".join(self.parts + ["</svg>", ""])
        for bad in FORBIDDEN:
            if bad in raw:
                raise ValueError(f"{path.name}: forbidden token {bad!r} in SVG")
        ET.fromstring(raw)  # strict XML validation at generation time
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8", newline="\n")
        return path, len(raw.encode("utf-8"))


# --------------------------------------------------------------------------
# Auto-load hook for upcoming Night1 / F3 Pareto JSONs
# --------------------------------------------------------------------------

def _walk_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_dicts(v)


def _first(rec, *keys):
    for key in keys:
        if key in rec and isinstance(rec[key], (int, float)) and not isinstance(rec[key], bool):
            return float(rec[key])
    return None


def load_night1_points(night1_dir: Path, fathom_dir: Path | None = None):
    """Auto-load hook: results/eval_out/night1_ablations/*.json (+ Fathom OOD summaries).

    Accepts only explicit HE+/MBPP+ Pareto records (a bench field plus pass@1
    and mean total tokens), so unrelated artifacts are skipped, never guessed.
    The Fathom-Code LoRA arm is read from
    results/eval_out/wave3_fathom_move37/fathom_code_ood_*_summary.json.
    Returns (points, scanned_count, status_text).
    """
    files = []
    if night1_dir.is_dir():
        files.extend(sorted(night1_dir.glob("*.json")))
    if fathom_dir is not None and fathom_dir.is_dir():
        files.extend(sorted(fathom_dir.glob("fathom_code_ood_*_summary.json")))
    if not files:
        return [], 0, "directory absent yet — skipped"
    explicit = [p for p in files if p.stem.startswith("f1b_ood_")]
    files = [p for p in files if not p.stem.startswith("f1b_ood_")]
    points = []
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            continue
        for rec in _walk_dicts(payload):
            bench = str(rec.get("bench", rec.get("benchmark", rec.get("suite", "")))).lower()
            if "he_plus" in bench or "humaneval" in bench:
                key = "he_plus"
            elif "mbpp" in bench:
                key = "mbpp_plus"
            else:
                continue
            pass1 = _first(rec, "pass1", "pass_at_1", "pass@1")
            total = _first(rec, "n_total_tokens_mean", "total_mean", "mean_total_tokens")
            if pass1 is None or total is None or not (0.0 <= pass1 <= 1.0) or total <= 0:
                continue
            name = str(rec.get("tag", rec.get("name", rec.get("model", path.stem))))
            name = NIGHT1_LABELS.get(name, name.replace("_summary", "").replace("_", " "))
            points.append((key, total, pass1, name))
    if not points:
        status = (f"{len(files)} JSON file(s) scanned, 0 Pareto points loaded — "
                  "Night1/F3 HE+/MBPP+ results pending; gracefully skipped")
    else:
        n_he = sum(1 for p in points if p[0] == "he_plus")
        n_mb = len(points) - n_he
        status = (f"{len(files)} JSON file(s) scanned, {len(points)} Pareto point(s) "
                  f"auto-loaded (HE+ {n_he}, MBPP+ {n_mb})")
    if explicit:
        status += f"; F1b OOD ({len(explicit)} file(s)) plotted explicitly"
    return points, len(files), status


def load_f1b_ood(root: Path) -> dict[str, dict]:
    """Read the F1b OOD summaries; skip a file gracefully if absent/incompatible."""
    loaded: dict[str, dict] = {}
    for key, rel in F1B_OOD_REL.items():
        path = root / rel
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            continue
        if not isinstance(payload, dict):
            continue
        if not all(k in payload for k in F1B_OOD_REQUIRED):
            continue
        loaded[key] = payload
    return loaded


# --------------------------------------------------------------------------
# Figure 1 — OOD Pareto (two panels)
# --------------------------------------------------------------------------

def fig1(path: Path, hook, f1b):
    points, _scanned, status = hook
    s = SVG(1360, 720,
            "Figure 1. OOD Pareto: pass@1 versus mean total tokens for F1c s10, F1b OOD merged and F0 Base L2",
            "Two-panel scatter plot. HumanEval+ n=164 and MBPP+ n=378, F1c s10 merged and "
            "F1b Pure SFT merged OOD versus F0 Base L2 gate rows, plus the self-selected "
            "F1c conditional-thinking subgroup with an explicit selection-bias caveat and "
            "the F1b OOD thinking/empty-CoT split. An auto-load hook reports Night1/F3 "
            "ablation JSON status.")
    s.text(40, 38, "Figure 1 — OOD Pareto: pass@1 vs mean total tokens", size=19, weight="bold")
    s.text(40, 62, "EvalPlus via vLLM, L2, T=1.0, top_p=0.95, cap 16,000; F0 Base L2 gate rows are the "
                   "primary comparator (Δpass@1 unpaired, McNemar N/A)", size=11.5, fill=MUTED)

    TOP, BOTTOM, YMIN, YMAX = 130, 500, 0.60, 1.00

    def Y(v):
        return BOTTOM - (v - YMIN) / (YMAX - YMIN) * (BOTTOM - TOP)

    panels = [("he_plus", 90, 640, 6000.0), ("mbpp_plus", 760, 1310, 5000.0)]
    for key, x0, x1, xmax in panels:
        d = PARETO[key]

        def X(v, x0=x0, x1=x1, xmax=xmax):
            return x0 + v / xmax * (x1 - x0)

        s.text((x0 + x1) / 2, 104, f'{d["label"]} (n={d["n"]})', size=14, weight="bold", anchor="middle")
        s.rect(x0, TOP, x1 - x0, BOTTOM - TOP, fill=WHITE, stroke=AXIS, stroke_width=1.2)
        for i in range(9):
            v = 0.60 + 0.05 * i
            yy = Y(v)
            s.line(x0, yy, x1, yy, stroke=GRID, stroke_width=1)
            s.text(x0 - 9, yy + 4, f"{v:.2f}", size=10.5, fill=MUTED, anchor="end")
        for v in range(0, int(xmax) + 1, 1000):
            xx = X(v)
            s.line(xx, TOP, xx, BOTTOM, stroke=GRID, stroke_width=1)
            s.text(xx, BOTTOM + 18, "0" if v == 0 else f"{v // 1000}k", size=10.5,
                   fill=MUTED, anchor="middle")
        s.text(28, (TOP + BOTTOM) / 2, "Pass@1", size=12, fill=INK, anchor="middle",
               transform=f"rotate(-90 28 {(TOP + BOTTOM) / 2})")
        s.text((x0 + x1) / 2, BOTTOM + 42, "Mean total tokens / problem", size=12,
               fill=INK, anchor="middle")

        base, f1c, think = d["base"], d["f1c"], d["think"]
        pb, pf, pt = (X(base["total"]), Y(base["pass1"])), (X(f1c["total"]), Y(f1c["pass1"])), \
                     (X(think["total"]), Y(think["pass1"]))

        # Verified trade-off connector and conditional Pareto frontier (behind points).
        s.line(*pb, *pf, stroke="#9A9A9A", stroke_width=1.4, stroke_dasharray="6 4")
        s.text((pb[0] + pf[0]) / 2, (pb[1] + pf[1]) / 2 + 22,
               f'{d["delta_pp"]:+.2f} pp  |  {d["speedup"]}× fewer total tokens',
               size=10.5, fill=MUTED, anchor="middle")
        s.line(*pf, *pt, stroke=GREEN, stroke_width=1.8, stroke_dasharray="5 3", opacity=0.85)
        s.text((pf[0] + pt[0]) / 2 - 70, (pf[1] + pt[1]) / 2 + 4,
               "conditional frontier", size=9.5, fill=GREEN, anchor="middle")

        # Selection-bias caveat: dashed box + leader to the conditional point.
        box_x, box_y, box_w, box_h = x0 + 270, 395, 270, 80
        s.line(box_x + 8, box_y + 12, pt[0], pt[1], stroke="#B0B0B0",
               stroke_width=1, stroke_dasharray="3 4")
        s.dashed_note(box_x, box_y, box_w, box_h, [
            ("Selection-bias caveat:", True),
            ("F1c conditional-thinking is a self-", False),
            ("selected, model-chosen subgroup;", False),
            ("Δpass@1 unpaired — not causal.", False),
        ], size=10.5, color=MUTED)

        # Auto-loaded Night1/F3 points (hollow orange), labels collision-placed.
        auto_here = [p for p in points if p[0] == key]
        fb = f1b.get(key)
        pfb = (X(fb["total_mean"]), Y(fb["pass1"])) if fb else None
        markers = [(pb[0], pb[1], 9), (pf[0], pf[1], 9), (pt[0], pt[1], 10)]
        markers += [(X(t), Y(pp), 8) for _, t, pp, _ in auto_here]
        if pfb:
            markers.append((pfb[0], pfb[1], 15))
        placed = []
        placed.append(text_box((pb[0] + pf[0]) / 2, (pb[1] + pf[1]) / 2 + 22,
                               f'{d["delta_pp"]:+.2f} pp  |  {d["speedup"]}× fewer total tokens',
                               10.5, "middle"))
        placed.append(text_box((pf[0] + pt[0]) / 2 - 70, (pf[1] + pt[1]) / 2 + 4,
                               "conditional frontier", 9.5, "middle"))
        for lx, ly, ls, lsize, lanchor in [
            (pb[0] - 13, pb[1] - 8, f'Base L2  {base["pass1"]:.4f}', 11, "end"),
            (pb[0] - 13, pb[1] + 9, f'{base["total"]:,.1f} tok  ({base["passed"]}/{d["n"]})', 10, "end"),
            (pf[0] + 13, pf[1] + 18, f'F1c overall  {f1c["pass1"]:.4f}', 11, "start"),
            (pf[0] + 13, pf[1] + 34, f'{f1c["total"]:,.1f} tok  ({f1c["passed"]}/{d["n"]})', 10, "start"),
            (pt[0] + 13, pt[1] - 14, f'F1c thinking  {think["pass1"]:.4f}', 11, "start"),
            (pt[0] + 13, pt[1], f'{think["total"]:,.2f} tok  (n={think["n"]})', 10, "start"),
        ]:
            placed.append(text_box(lx, ly, ls, lsize, lanchor))
        if pfb:
            placed.append(text_box(pfb[0] + 16, pfb[1] - 34,
                                   f'F1b OOD  {fb["pass1"]:.4f}', 11))
            placed.append(text_box(pfb[0] + 16, pfb[1] - 20,
                                   f'think {fb["thinking_pass1"]:.4f} · '
                                   f'empty {fb["empty_cot_pass1"]:.4f}', 10))
        for _pkey, total, pass1, name in auto_here:
            xx, yy = X(total), Y(pass1)
            s.circle(xx, yy, 7, fill=WHITE, stroke=ORANGE, stroke_width=2.4)
            label = f"{name} {pass1:.4f}"
            tx, ty, anchor = place_label(xx, yy, label, 9.5, markers, placed)
            s.text(tx, ty, label, size=9.5, fill=ORANGE, anchor=anchor)

        # Points: shape+color redundancy (colorblind-safe).
        s.circle(*pb, 8, fill=BLUE, stroke=WHITE, stroke_width=2)
        s.rect(pf[0] - 7.5, pf[1] - 7.5, 15, 15, fill=VERMILLION, stroke=WHITE, stroke_width=2)
        s.polygon([(pt[0], pt[1] - 9), (pt[0] + 9, pt[1]), (pt[0], pt[1] + 9), (pt[0] - 9, pt[1])],
                  fill=GREEN, stroke=WHITE, stroke_width=2)

        # Direct data labels (exact values, rounded for display only).
        s.text(pb[0] - 13, pb[1] - 8, f'Base L2  {base["pass1"]:.4f}', size=11,
               fill=BLUE, weight="bold", anchor="end")
        s.text(pb[0] - 13, pb[1] + 9, f'{base["total"]:,.1f} tok  ({base["passed"]}/{d["n"]})',
               size=10, fill=MUTED, anchor="end")
        s.text(pf[0] + 13, pf[1] + 18, f'F1c overall  {f1c["pass1"]:.4f}', size=11,
               fill=VERMILLION, weight="bold")
        s.text(pf[0] + 13, pf[1] + 34, f'{f1c["total"]:,.1f} tok  ({f1c["passed"]}/{d["n"]})',
               size=10, fill=MUTED)
        s.text(pt[0] + 13, pt[1] - 14, f'F1c thinking  {think["pass1"]:.4f}', size=11,
               fill=GREEN, weight="bold")
        s.text(pt[0] + 13, pt[1], f'{think["total"]:,.2f} tok  (n={think["n"]})',
               size=10, fill=MUTED)

        # F1b OOD merged (overall point + recorded thinking/empty-CoT split).
        if pfb:
            pfb = (X(fb["total_mean"]), Y(fb["pass1"]))
            s.polygon([(pfb[0], pfb[1] - 14), (pfb[0] + 14, pfb[1]),
                       (pfb[0], pfb[1] + 14), (pfb[0] - 14, pfb[1])],
                      fill=WHITE, stroke=PURPLE, stroke_width=2.4)
            s.text(pfb[0] + 16, pfb[1] - 34, f'F1b OOD  {fb["pass1"]:.4f}', size=11,
                   fill=PURPLE, weight="bold")
            s.text(pfb[0] + 16, pfb[1] - 20,
                   f'think {fb["thinking_pass1"]:.4f} · empty {fb["empty_cot_pass1"]:.4f}',
                   size=10, fill=MUTED)

    # Legend
    s.line(40, 560, 1320, 560, stroke=GRID, stroke_width=1)
    s.swatch(60, 585, BLUE, "Base L2 (F0 gate row)", marker="circle")
    s.swatch(300, 585, VERMILLION, "F1c s10 overall", marker="rect")
    s.swatch(530, 585, GREEN, "F1c conditional-thinking", marker="diamond")
    s.swatch(800, 585, PURPLE, "F1b OOD merged (overall; split labelled)", marker="diamond", hollow=True)
    s.swatch(1150, 585, ORANGE, "Night1/F3/Fathom auto-loaded", marker="circle", hollow=True)

    # Clearly labelled auto-load hook status box
    s.rect(40, 610, 1280, 88, fill=LIGHT, stroke=ORANGE, stroke_width=1.4, stroke_dasharray="6 4")
    s.text(58, 634, "AUTO-LOAD HOOK  ·  night1_ablations/*.json  +  wave3_fathom_move37/fathom_code_ood_*_summary.json",
           size=12.5, weight="bold", fill=INK)
    s.text(58, 655, "Upcoming Night1/F3 JSONs and the Fathom-Code LoRA OOD summaries with "
                    "bench=he_plus|mbpp_plus, pass@1 and mean total tokens are plotted "
                    "automatically as hollow markers.", size=11, fill=MUTED)
    s.text(58, 676, f"Status: {status}.", size=11, fill=ORANGE, weight="bold")
    s.text(58, 693, "No pending result is imputed: absent or not-yet-compatible files are skipped gracefully "
                    "(0 fabricated values).", size=10.5, fill=MUTED)
    return s.save(path)


# --------------------------------------------------------------------------
# Figure 2 — premature nothink autopsy (grouped bars)
# --------------------------------------------------------------------------

def fig2(path: Path, f1b):
    s = SVG(1200, 780,
            "Figure 2. Premature nothink autopsy: pass@1 by CoT-emission subgroup for F1c and F1b",
            "Grouped bar chart of pass@1 on HumanEval+ (n=164) and MBPP+ (n=378) for "
            "Base L2, F1c overall/thinking/nothink and F1b OOD overall/thinking/empty-CoT, "
            "with Fisher exact p=0.0072 and p=1.7e-7 for F1c.")
    s.text(40, 40, "Figure 2 — Premature `nothink` autopsy: pass@1 by CoT-emission subgroup",
           size=19, weight="bold")
    s.text(40, 64, "F1c s10 merged and F1b Pure SFT merged OOD (vLLM EvalPlus) vs F0 Base L2 gate rows; "
                   "exact subgroup counts and two-sided Fisher exact tests (F1c)", size=11.5, fill=MUTED)
    s.text(40, 88, "Fisher exact (empty-CoT vs thinking): HE+ p=0.0072 (OR=0.269)  ·  "
                   "MBPP+ p=1.7e-7 (OR=0.283)", size=11.5, fill=INK)

    LEFT, RIGHT, TOP, BOTTOM = 110, 1150, 170, 560
    s.rect(LEFT, TOP, RIGHT - LEFT, BOTTOM - TOP, fill=WHITE, stroke=AXIS, stroke_width=1.2)
    for i in range(6):
        v = i * 0.2
        yy = BOTTOM - v * (BOTTOM - TOP)
        s.line(LEFT, yy, RIGHT, yy, stroke=GRID, stroke_width=1)
        s.text(LEFT - 10, yy + 4, f"{v:.1f}", size=10.5, fill=MUTED, anchor="end")
    s.text(48, (TOP + BOTTOM) / 2, "Pass@1", size=12, anchor="middle",
           transform=f"rotate(-90 48 {(TOP + BOTTOM) / 2})")

    groups = [("he_plus", 350), ("mbpp_plus", 880)]

    for key, center in groups:
        d = PARETO[key]
        fb = f1b.get(key)
        # (name, color, pass1, in-bar count, x label, n label)
        bars = [
            ("Base L2", BLUE, d["base"]["pass1"], f'{d["base"]["passed"]}/{d["n"]}', "Base", f'n={d["n"]}'),
            ("F1c overall", ORANGE, d["f1c"]["pass1"], f'{d["f1c"]["passed"]}/{d["n"]}', "F1c", f'n={d["n"]}'),
            ("F1c thinking", GREEN, d["think"]["pass1"], f'{d["think"]["passed"]}/{d["think"]["n"]}',
             "F1c thk", f'n={d["think"]["n"]}'),
            ("F1c nothink", VERMILLION, d["nothink"]["pass1"], f'{d["nothink"]["passed"]}/{d["nothink"]["n"]}',
             "F1c no", f'n={d["nothink"]["n"]}'),
        ]
        if fb:
            bars += [
                ("F1b OOD overall", PURPLE, fb["pass1"], "", "F1b", f'n={fb["n"]}'),
                ("F1b OOD thinking", GREEN, fb["thinking_pass1"], "", "F1b thk", f'n={fb["n_thinking"]}'),
                ("F1b OOD empty-CoT", VERMILLION, fb["empty_cot_pass1"], "", "F1b no", f'n={fb["n_empty_cot"]}'),
            ]
        n_bars = len(bars)
        bw, gap = (64, 14) if n_bars == 4 else (40, 8)
        start = center - (n_bars * bw + (n_bars - 1) * gap) / 2
        tops = []
        for i, (_name, color, pass1, inside, short, under) in enumerate(bars):
            x = start + i * (bw + gap)
            y = BOTTOM - pass1 * (BOTTOM - TOP)
            tops.append((y, x + bw / 2))
            s.rect(x, y, bw, BOTTOM - y, fill=color, stroke=WHITE, stroke_width=1)
            s.text(x + bw / 2, y - 9, f'{pass1:.4f}', size=11.5 if n_bars == 4 else 9.5,
                   weight="bold", fill=INK, anchor="middle")
            if inside:
                s.text(x + bw / 2, y + 17, inside, size=9.5, fill=WHITE, anchor="middle")
            s.text(x + bw / 2, 588, short, size=10.5 if n_bars == 4 else 9.5,
                   fill=INK, anchor="middle")
            s.text(x + bw / 2, 604, under, size=10 if n_bars == 4 else 9,
                   fill=MUTED, anchor="middle")
        # Fisher bracket: F1c thinking (index 2) vs F1c premature nothink (index 3)
        y_top = min(tops[2][0], tops[3][0])
        by = max(165, y_top - 34)
        x1, x2 = tops[2][1], tops[3][1]
        s.line(x1, by, x2, by, stroke=AXIS, stroke_width=1.2, stroke_dasharray="4 3")
        s.line(x1, by, x1, by + 9, stroke=AXIS, stroke_width=1.2, stroke_dasharray="4 3")
        s.line(x2, by, x2, by + 9, stroke=AXIS, stroke_width=1.2, stroke_dasharray="4 3")
        s.text((x1 + x2) / 2, by - 8, f'Fisher p={d["fisher_p"]}', size=11,
               weight="bold", fill=VERMILLION, anchor="middle")
        s.text(center, 634, f'{d["label"]} (n={d["n"]})', size=13, weight="bold", anchor="middle")

    s.swatch(60, 668, BLUE, "Base L2 (F0 gate rows)", marker="rect")
    s.swatch(400, 668, ORANGE, "F1c s10 overall", marker="rect")
    s.swatch(680, 668, PURPLE, "F1b OOD merged overall", marker="rect")
    s.swatch(60, 694, GREEN, "thinking, n_cot>0 (F1c n=86/194; F1b n=92/225)", marker="rect")
    s.swatch(680, 694, VERMILLION, "nothink / empty-CoT (F1c n=78/184; F1b n=72/153)", marker="rect")
    s.line(40, 712, 1160, 712, stroke=GRID, stroke_width=1)
    s.text(40, 736, "73.9% (17/23) of HE+ failures and 70.5% (74/105) of MBPP+ failures are empty-CoT "
                    "(F1c); truncation is 0 in both groups — wrong direct answers, not budget cutoffs.",
           size=10.5, fill=MUTED)
    if f1b.get("he_plus") and f1b.get("mbpp_plus"):
        hb, mb = f1b["he_plus"], f1b["mbpp_plus"]
        s.text(40, 754,
               f"F1b OOD empty-CoT share: {hb['empty_cot_rate'] * 100:.1f}% HE+ "
               f"({hb['n_empty_cot']}/{hb['n']}) · {mb['empty_cot_rate'] * 100:.1f}% MBPP+ "
               f"({mb['n_empty_cot']}/{mb['n']}); no Fisher test recorded for F1b.",
               size=10.5, fill=MUTED)
    return s.save(path)


# --------------------------------------------------------------------------
# Figure 3 — F3 compression funnel
# --------------------------------------------------------------------------

def fig3(path: Path, reduction_pct: float):
    s = SVG(1200, 720,
            "Figure 3. F3 compression funnel on the Dory 131K tokenizer",
            "Horizontal waterfall of exact think-token counts: F1a baseline 1,037,365, "
            "pure lexical -1.66% with 14 BPE-rejected rules, F3 Structural v1 523,266 and "
            "F3 Structural Clean v2 520,999 (-49.78%), with verified compliance callouts.")
    s.text(40, 40, "Figure 3 — F3 compression funnel on the Dory 131K tokenizer", size=19, weight="bold")
    s.text(40, 64, "Exact token counts under tokenizer.json (no BPE re-merge fallback); "
                   "338 traces at F1a, 260 non-empty traces at clean v2", size=11.5, fill=MUTED)

    X0, X1, BAR_W = 330, 1130, 800
    def X(v):
        return X0 + v / F1A_TOKENS * BAR_W

    for v in (0, 250_000, 500_000, 750_000, 1_000_000):
        xx = X(v)
        s.line(xx, 140, xx, 520, stroke=GRID, stroke_width=1)
        s.text(xx, 540, "0" if v == 0 else f"{v // 1000}K", size=10.5, fill=MUTED, anchor="middle")
    s.line(X0, 520, X1, 520, stroke=AXIS, stroke_width=1.2)
    s.text((X0 + X1) / 2, 566, "Exact think tokens (Dory 131K tokenizer.json)", size=12, anchor="middle")

    # Stage 1 — F1a baseline
    s.text(315, 188, "F1a baseline", size=12.5, weight="bold", anchor="end")
    s.text(315, 204, "(338 traces)", size=10.5, fill=MUTED, anchor="end")
    s.rect(X0, 170, BAR_W, 46, fill=BLUE)
    s.text(X1 - 14, 200, f"{F1A_TOKENS:,} tok", size=14, weight="bold",
           fill=WHITE, anchor="end")

    # Stage 2 — pure lexical (rejected): no absolute count is fabricated
    s.text(315, 266, "Pure lexical", size=12.5, weight="bold", anchor="end")
    s.text(315, 282, "(not applied)", size=10.5, fill=MUTED, anchor="end")
    s.rect(X0, 250, BAR_W, 30, fill="#FFFDF2", stroke=ORANGE,
           stroke_width=1.4, stroke_dasharray="6 4")
    s.text(X0 + 14, 270,
           f"Lexical swaps alone: −{LEXICAL_PCT}% combined only  ·  "
           f"{BPE_REJECTED} intuitive rules BPE-rejected (not strictly cheaper, not applied)",
           size=11.5, fill=INK, weight="bold")

    # Stage 3 — F3 Structural v1 (verified 260-row 523,266)
    v1_end = X(STRUCTURAL_V1)
    s.text(315, 348, "F3 Structural v1", size=12.5, weight="bold", anchor="end")
    s.text(315, 364, "(260 rows, pre-clean)", size=10.5, fill=MUTED, anchor="end")
    s.rect(X0, 330, v1_end - X0, 46, fill=ORANGE)
    s.text(v1_end + 12, 359, f"{STRUCTURAL_V1:,} tok   (−{REDUCTION_PCT_V1:.2f}% vs F1a)",
           size=12, weight="bold", fill=INK)

    # Stage 4 — F3 Structural Clean v2 (final)
    v2_end = X(CLEAN_V2)
    s.text(315, 428, "F3 Structural", size=12.5, weight="bold", anchor="end")
    s.text(315, 444, "Clean v2", size=12.5, weight="bold", anchor="end")
    s.rect(X0, 410, v2_end - X0, 46, fill=GREEN)
    s.text(v2_end + 12, 433, f"{CLEAN_V2:,} tok", size=14, weight="bold", fill=GREEN)
    s.text(v2_end + 12, 451, f"−{reduction_pct:.2f}% vs F1a baseline", size=11.5,
           weight="bold", fill=VERMILLION)
    s.text(v2_end + 12, 481,
           f"clean-v2 step: −{REDUCTION_TOKENS:,} tok (−{CLEAN_PCT_VS_260}% vs 260-row input)",
           size=10.5, fill=MUTED)
    s.line(v1_end, 380, v2_end, 405, stroke=MUTED, stroke_width=1.2, stroke_dasharray="4 3")

    # Verified callouts
    s.rect(40, 585, 1120, 112, fill="#F7FBF9", stroke=GREEN, stroke_width=1.3,
           stroke_dasharray="6 4")
    s.text(60, 610, "F3 Structural Clean v2 — verified callouts", size=12.5, weight="bold")
    callouts = [
        (60, [f"{FENCED_STRIPPED} fenced code blocks", "stripped from <think>"]),
        (330, [f"{HESITATIONS_REMOVED:,} hesitation phrases", "removed"]),
        (600, [f"{GBNF_OK}/{GBNF_TOTAL} rows", f"{GBNF_PCT:.0f}% GBNF-compliant"]),
        (870, [f"{BIT_IDENTICAL}/{BIT_IDENTICAL} answers", "bit-identical"]),
    ]
    for x, lines in callouts:
        s.text(x, 644, lines[0], size=12, weight="bold", fill=INK)
        s.text(x, 664, lines[1], size=11, fill=MUTED)
    s.text(60, 688, "Sources: DRAFT_DORY_COMPRESSION.md §4.6; data/f3/stats_f3_clean.json "
                    "(after_tokens.total, cleaning_counters, compliance_after).",
           size=10, fill=MUTED)
    return s.save(path)


# --------------------------------------------------------------------------
# Figure 4 — orthogonal axes: compute accounting + vocab pruning
# --------------------------------------------------------------------------

def fig4(path: Path):
    s = SVG(1400, 760,
            "Figure 4. Orthogonal compression axes: F4 GFLOP/problem accounting and F5 vocab pruning",
            "Left panel: matmul GFLOP/problem for Vertical L4, F1c, F3-clean, Coconut-L2 and "
            "Coconut-L1 from the F4 spec's cost equations (design-only accounting). Right panel: "
            "F5 VRAM saved in GiB at BF16 and INT8 versus OOD token coverage across K=16K/32K/"
            "49K/65K/131K.")
    s.text(40, 40, "Figure 4 — Orthogonal axes: compute accounting and vocab pruning",
           size=19, weight="bold")
    s.text(40, 64, "F4 §2 cost equations (design-only, 0 CU)  ·  F5 §3–§4 exact vocab-pruning audit "
                   "(untied embeddings, real 131,072-id tokenizer)", size=11.5, fill=MUTED)
    s.text(70, 100, "A · GFLOP / problem across compression axes", size=13.5, weight="bold")
    s.text(760, 100, "B · VRAM savings vs OOD token coverage", size=13.5, weight="bold")
    s.line(720, 120, 720, 660, stroke=GRID, stroke_width=1.2)

    # ---- Panel A: horizontal bars (F4 exact accounting) ----
    AX, GMAX, SPAN = 250, 27000.0, 370.0
    def G(v):
        return AX + v / GMAX * SPAN

    for v in range(0, 25001, 5000):
        xx = G(v)
        s.line(xx, 140, xx, 510, stroke=GRID, stroke_width=1)
        s.text(xx, 528, f"{v // 1000}k", size=10.5, fill=MUTED, anchor="middle")
    s.line(AX, 510, AX + SPAN, 510, stroke=AXIS, stroke_width=1.2)
    s.text(AX + SPAN / 2, 556, "Matmul GFLOP / problem (2 FLOP/MAC)", size=12, anchor="middle")
    for i, (name, value) in enumerate(F4_GFLOP):
        y = 170 + i * 70
        s.text(240, y + 23, name, size=11.5, anchor="end")
        s.rect(AX, y, G(value) - AX, 34, fill=SKY, stroke=WHITE, stroke_width=1)
        s.text(G(value) + 8, y + 23, f"{value:,.1f}", size=11.5, weight="bold", fill=INK)

    s.text(60, 588, "F4 §2 equations; workload: prompt=512, think_f1c=1200, think_f3=600,",
           size=10.5, fill=MUTED)
    s.text(60, 605, "code=350, K=16 latent, replaces=240 think tok (calculator defaults).",
           size=10.5, fill=MUTED)
    s.text(60, 622, "Design-only, 0 CU: accounting under stated workload assumptions,",
           size=10.5, fill=VERMILLION, weight="bold")
    s.text(60, 639, "NOT a measured result (spec §6 verdict). Attention-score FLOPs,",
           size=10.5, fill=MUTED)
    s.text(60, 656, "norms and softmax excluded; lm_head on visible generated positions only.",
           size=10.5, fill=MUTED)
    s.swatch(60, 684, SKY, "F4 matmul GFLOP / problem", marker="rect", size=10.5)

    # ---- Panel B: dual-axis bars + coverage line ----
    PL, PR, PT, PB = 790, 1340, 170, 500
    s.rect(PL, PT, PR - PL, PB - PT, fill=WHITE, stroke=AXIS, stroke_width=1.2)
    GIBMAX, COVMIN, COVMAX = 1.2, 94.0, 100.0
    def YG(v):
        return PB - v / GIBMAX * (PB - PT)
    def YC(v):
        return PB - (v - COVMIN) / (COVMAX - COVMIN) * (PB - PT)

    for i in range(5):
        v = i * 0.3
        yy = YG(v)
        s.line(PL, yy, PR, yy, stroke=GRID, stroke_width=1)
        s.text(PL - 8, yy + 4, f"{v:.1f}", size=10, fill=MUTED, anchor="end")
    for v in range(94, 101):
        yy = YC(v)
        s.text(PR + 8, yy + 4, f"{v}", size=10, fill=MUTED, anchor="start")
    s.text(758, (PT + PB) / 2, "VRAM saved (GiB)", size=11.5, anchor="middle",
           transform=f"rotate(-90 758 {(PT + PB) / 2})")
    s.text(1382, (PT + PB) / 2, "OOD coverage (%)", size=11.5, anchor="middle",
           transform=f"rotate(90 1382 {(PT + PB) / 2})")

    xs = [840, 950, 1060, 1170, 1280]
    # bars first, then coverage line on top
    for (label, k, bf16, int8, cov), cx in zip(F5, xs):
        for offset, value, color in ((-28, bf16, BLUE), (2, int8, ORANGE)):
            y = YG(value)
            if value > 0:
                s.rect(cx + offset, y, 26, PB - y, fill=color, stroke=WHITE, stroke_width=1)
            s.text(cx + offset + 13, y - 6, f"{value:.3f}", size=9.5,
                   fill=INK, anchor="middle", weight="bold")
        s.text(cx, 520, label, size=11, anchor="middle", weight="bold")
        s.text(cx, 536, f"K={k:,}", size=9.5, fill=MUTED, anchor="middle")
    coverage_pts = list(zip(xs, [YC(row[4]) for row in F5]))
    for (x1, y1), (x2, y2) in pairwise(coverage_pts):
        s.line(x1, y1, x2, y2, stroke=GREEN, stroke_width=2.4)
    for (label, k, bf16, int8, cov), (cx, cy) in zip(F5, coverage_pts):
        s.circle(cx, cy, 5, fill=GREEN, stroke=WHITE, stroke_width=1.6)
        s.label_box(cx - 30, cy - 26, 60, 17, f"{cov:.3f}%", size=9.5, fill=GREEN)
    s.text((PL + PR) / 2, 560, "Kept vocabulary size K (131,072-id Dory tokenizer)",
           size=11.5, anchor="middle")
    s.text(790, 588, "131K = unpruned baseline: 0 rows removed ⇒ 0 GiB and 100% coverage by definition "
                     "(not an audit table row).", size=10, fill=MUTED)
    s.swatch(790, 620, BLUE, "VRAM saved BF16 (GiB)", marker="rect", size=10.5)
    s.swatch(1010, 620, ORANGE, "VRAM saved INT8 (GiB)", marker="rect", size=10.5)
    s.swatch(790, 646, GREEN, "OOD combined occurrence coverage (%)  [right axis zoomed 94–100%]",
             marker="line", size=10.5)
    s.text(40, 716, "Sources: docs/f4/F4_SPHERICAL_COCONUT_SPEC.md §2 (equations + --analyze-compute); "
                    "docs/status/F5_VOCAB_AUDIT_2026-12-16.md §3–§4.", size=10.5, fill=MUTED)
    return s.save(path)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / FIG_DIR_REL
    night1_dir = root / NIGHT1_DIR_REL
    fathom_dir = root / FATHOM_DIR_REL
    f4_accounting_check()
    reduction_pct = f3_check()
    hook = load_night1_points(night1_dir, fathom_dir)
    f1b = load_f1b_ood(root)
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        fig1(fig_dir / "fig1_ood_pareto_he_mbpp.svg", hook, f1b),
        fig2(fig_dir / "fig2_nothink_autopsy.svg", f1b),
        fig3(fig_dir / "fig3_f3_compression_funnel.svg", reduction_pct),
        fig4(fig_dir / "fig4_orthogonal_axes_compute.svg"),
    ]
    print(f"Night1/F3 auto-load hook: {hook[2]}")
    for path, size in outputs:
        raw = path.read_text(encoding="utf-8")
        ET.parse(path)  # explicit parse validation (requirement)
        assert raw.strip(), path
        assert not any(bad in raw for bad in FORBIDDEN), path
        root = ET.parse(path).getroot()
        assert root.tag.endswith("svg") and len(list(root)) > 10, path
        print(f"OK  {path.name}  {size:,} bytes  valid XML  no NaN/None")
    return 0


if __name__ == "__main__":
    sys.exit(main())
