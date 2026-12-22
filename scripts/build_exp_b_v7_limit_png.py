#!/usr/bin/env python3
"""Build the publication-ready Pareto limit chart for Exp B v7.

Exp B v7 is the zero-train iterative greedy cosine-merge sweep: CoT reduction
fractions run from 10% (about 1.1:1) up to 93.75% (16:1) for four compression
arms under selective spherical compression. Every plotted number and
annotation is read from the JSON at runtime, nothing is hard-coded.

Usage::

    python scripts/build_exp_b_v7_limit_png.py \
        --input results/eval_out/wave9_spherical_limit_v7/limit_v7.json \
        --output docs/paper/figures/png/exp_b_v7_greedy_limit.png
    python scripts/build_exp_b_v7_limit_png.py --self-test

Expected schema::

    {
      "fractions": [0.10, 0.20, ..., 0.875, 0.9375],
      "c0_full_nll": 1.23,
      "c8_drop_cot_nll": 1.78,
      "arms": {
        "uniform_renumbered": {
          "0.10": {"dNLL" | "delta_nll": .., "gap_recovery_pct": ..,
                   "eff_ratio": .., "mean_slots": .., "n": ..},
          ...
        },
        "uniform_preserved": {...},
        "greedy_cosine_drop": {...},
        "greedy_cosine_mass": {...}
      },
      "paired_ci95": {
        "greedy_mass_minus_uniform_pres": {"0.10": [lo, hi] | null, ...},
        "greedy_mass_minus_greedy_drop": {...},
        "uniform_pres_minus_uniform_renum": {...}
      },
      "pareto_knees" | "pareto_knee": {
        "greedy_cosine_mass": {"99": 0.10, "97": 0.20, "95": 0.30,
                               "90": 0.40, "80": 0.70}
      }
    }

Fraction keys are matched by float value, so ``"0.1"``, ``"0.10"`` and
``0.1`` all address the same point; keys above 1 are read as percentages
(``"10"`` == ``0.10``). Cells are tolerant to shape: per-fraction fields may be
nested under a fraction or a field name, ``arms`` may be a list of flat
records, and ``dNLL`` may be spelled ``delta_nll``. NaN values and ``null``
confidence intervals are skipped. When an arm does not carry
``gap_recovery_pct`` it is derived from the no-CoT gap:
``100 * (1 - dNLL / (c8_drop_cot_nll - c0_full_nll))``.

Two panels:

  * Left  -- Gap recovery (%) vs CoT token reduction (%), all four arms, with
    dashed fidelity guides at 95%, 90% and 80%. A star marks every greedy
    cosine-mass point whose ``greedy_mass_minus_uniform_pres`` paired 95% CI
    upper bound is < 0 (statistically significant win).
  * Right -- Code delta-NLL (lower is better) vs CoT token reduction, with the
    Full-CoT C0 line at 0.0, the No-CoT C8 ceiling, and a box with the Pareto
    knees (>=95%, >=90%, >=80% max reduction) for greedy cosine-mass vs
    greedy cosine-drop vs uniform-preserved.

The x axis carries the reduction percentage plus a secondary ratio axis at the
2:1, 4:1, 8:1 and 16:1 milestones. Agg backend, 185 DPI, white background,
Okabe-Ito colorblind-safe palette. The output is validated after rendering
(PNG magic bytes, dimensions, size).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
SRC_REL = "results/eval_out/wave9_spherical_limit_v7/limit_v7.json"
OUT_REL = "docs/paper/figures/png/exp_b_v7_greedy_limit.png"

DPI = 185
FIGSIZE = (14.5, 5.8)
MIN_PNG_BYTES = 20_000

# Okabe-Ito colorblind-safe palette + crisp academic white background.
INK = "#1A1A1A"
MUTED = "#555555"
AXIS = "#333333"
GRID = "#E5E5E5"
WHITE = "#FFFFFF"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
GREY = "#777777"
RED = "#C81E1E"

# arm id -> (legend label, color, linestyle, marker, linewidth, markersize)
ARM_STYLE = {
    "uniform_renumbered": ("Uniform (renumbered)", GREY, ":", "o", 1.9, 6),
    "uniform_preserved": ("Uniform (preserved)", SKY, "--", "s", 2.0, 7),
    "greedy_cosine_drop": ("Greedy cosine (drop)", ORANGE, "-.", "^", 2.0, 7),
    "greedy_cosine_mass": ("Greedy cosine (mass)", VERMILLION, "-", "o", 3.0, 8),
}

# Milestones on the secondary ratio axis: (reduction %, label, alignment).
MILESTONES = (
    (50.0, "50% (2:1)", "center"),
    (70.0, "70%", "right"),
    (75.0, "75% (4:1)", "center"),
    (87.5, "87.5% (8:1)", "center"),
    (93.75, "93.75% (16:1)", "left"),
)
GUIDES = (50.0, 75.0, 87.5, 93.75)
FIDELITY_GUIDES = (95.0, 90.0, 80.0)

# Paired comparisons: (arm drawn with stars, CI entry name).
STAR_ARM = "greedy_cosine_mass"
STAR_CI = "greedy_mass_minus_uniform_pres"

# Pareto knee annotation: (arm, short name), in display order.
KNEE_ARMS = (
    ("greedy_cosine_mass", "mass"),
    ("greedy_cosine_drop", "drop"),
    ("uniform_preserved", "preserved"),
)
KNEE_THRESHOLDS = (95, 90, 80)

BASE_FIELDS = (
    "gap_recovery_pct",
    "dNLL",
    "delta_nll",
    "delta_nll_code",
    "code_nll",
    "nll",
    "eff_ratio",
    "mean_slots",
    "n",
)


# --------------------------------------------------------------------------- io
def _as_float(value: object) -> float | None:
    """A finite real number as float, or None for booleans / strings / NaN / missing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fraction_key(raw: object) -> float | None:
    """Canonical fraction key: ``"0.1"``, ``"0.10"``, ``0.1`` and ``"10"`` agree.

    Values above 1 are interpreted as percentages (``10`` -> ``0.10``).
    """
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if value > 1.0:
        value /= 100.0
    return round(value, 6)


def _fraction_map(value: object) -> dict[float, float]:
    """Normalise a per-fraction field (dict keyed by fraction or aligned list)."""
    out: dict[float, float] = {}
    if isinstance(value, dict):
        for key, raw in value.items():
            fraction = _fraction_key(key)
            number = _as_float(raw)
            if fraction is not None and number is not None:
                out[fraction] = number
    return out


def _fractions(doc: dict, records: dict[str, dict[float, dict[str, float]]]) -> list[float]:
    """Sorted fraction list from ``fractions``, falling back to arm/CI keys."""
    found: set[float] = set()
    declared = doc.get("fractions")
    if isinstance(declared, (list, tuple)):
        for raw in declared:
            fraction = _fraction_key(raw)
            if fraction is not None:
                found.add(fraction)
    for per_fraction in records.values():
        found.update(per_fraction)
    if not found:
        raise ValueError("no fractions found: expected 'fractions' or arm fraction keys")
    return sorted(found)


def _arm_records(
    arms: object, fractions: list[float]
) -> dict[str, dict[float, dict[str, float]]]:
    """Normalise ``arms`` to ``{arm: {fraction: {field: value}}}``.

    Accepts ``{name: {"<field>": {fraction: value}}}``, ``{name: {fraction: {"<field>": value}}}``
    and a list of flat records carrying ``arm``/``name`` and ``fraction``/``ratio``.
    """
    records: dict[str, dict[float, dict[str, float]]] = {}
    if isinstance(arms, dict):
        for name, payload in arms.items():
            if not isinstance(payload, dict):
                continue
            per_fraction = records.setdefault(str(name), {})
            for field in BASE_FIELDS:
                for fraction, number in _fraction_map(payload.get(field)).items():
                    per_fraction.setdefault(fraction, {})[field] = number
            for key, value in payload.items():
                fraction = _fraction_key(key)
                if fraction is None or not isinstance(value, dict):
                    continue
                for field in BASE_FIELDS:
                    number = _as_float(value.get(field))
                    if number is not None:
                        per_fraction.setdefault(fraction, {})[field] = number
    elif isinstance(arms, list):
        for row in arms:
            if not isinstance(row, dict):
                continue
            name = row.get("arm") or row.get("name")
            fraction = _fraction_key(row.get("fraction", row.get("ratio")))
            if name is None or fraction is None:
                continue
            bucket = records.setdefault(str(name), {}).setdefault(fraction, {})
            for field in BASE_FIELDS:
                number = _as_float(row.get(field))
                if number is not None:
                    bucket[field] = number
    # Keep only fractions that were declared (when a declaration exists).
    if fractions:
        allowed = set(fractions)
        for per_fraction in records.values():
            for fraction in list(per_fraction):
                if fraction not in allowed:
                    per_fraction.pop(fraction)
    return records


def _delta_nll(
    fields: dict[float, dict[str, float]], c0_full_nll: float | None
) -> dict[float, float]:
    """Delta-NLL per fraction: explicit delta first, else NLL minus the C0 baseline."""
    out: dict[float, float] = {}
    for fraction, values in fields.items():
        if "dNLL" in values:
            out[fraction] = values["dNLL"]
        elif "delta_nll" in values:
            out[fraction] = values["delta_nll"]
        elif "delta_nll_code" in values:
            out[fraction] = values["delta_nll_code"]
        elif c0_full_nll is not None:
            nll = values.get("code_nll", values.get("nll"))
            if nll is not None:
                out[fraction] = nll - c0_full_nll
    return out


def _pair(value: object) -> tuple[float, float] | None:
    """A (lo, hi) confidence interval from ``[lo, hi]`` or ``{"lo": .., "hi": ..}``."""
    if isinstance(value, dict):
        lo = _as_float(value.get("lo", value.get("low")))
        hi = _as_float(value.get("hi", value.get("high")))
        return (lo, hi) if lo is not None and hi is not None else None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = _as_float(value[0]), _as_float(value[1])
        return (lo, hi) if lo is not None and hi is not None else None
    return None


def _ci_pairs(value: object) -> dict[float, tuple[float, float]]:
    """Recursively collect ``{fraction: (lo, hi)}`` pairs from a possibly nested entry."""
    out: dict[float, tuple[float, float]] = {}
    if not isinstance(value, dict):
        return out
    for key, raw in value.items():
        fraction = _fraction_key(key)
        if fraction is None:
            out.update(_ci_pairs(raw))
            continue
        pair = _pair(raw)
        if pair is not None:
            out[fraction] = pair
    return out


def paired_ci95(doc: dict, name: str) -> dict[float, tuple[float, float]]:
    """``{fraction: (lo, hi)}`` for a paired comparison such as ``greedy_mass_minus_uniform_pres``."""
    aliases = (name, name.replace("_minus_", "_vs_"), name.replace("_minus_", " - "))
    for container in (doc.get("paired_ci95") or {}, doc):
        if not isinstance(container, dict):
            continue
        for alias in aliases:
            entry = container.get(alias)
            if entry is None:
                entry = container.get(f"paired_ci95_{alias}")
            if entry is not None:
                return _ci_pairs(entry)
    return {}


def pareto_knees(doc: dict) -> dict[str, dict[int, float]]:
    """``{arm: {threshold_pct: max_reduction_pct}}`` from ``pareto_knees``/``pareto_knee``."""
    raw = doc.get("pareto_knees") or doc.get("pareto_knee") or {}
    knees: dict[str, dict[int, float]] = {}
    if not isinstance(raw, dict):
        return knees
    for arm, payload in raw.items():
        if not isinstance(payload, dict):
            continue
        per_threshold: dict[int, float] = {}
        for key, value in payload.items():
            fraction = _fraction_key(value)
            if fraction is None:
                continue
            # "95", "at_95pct" and "max_fraction_at_95pct" name the same threshold.
            match = re.search(r"(\d+)", str(key))
            if match is None:
                continue
            per_threshold[int(match.group(1))] = 100.0 * fraction
        if per_threshold:
            knees[str(arm)] = per_threshold
    return knees


def _resolve(path: str | Path) -> Path:
    """Resolve repo-relative defaults against the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


# ------------------------------------------------------------------------ style
def _percents(fractions: list[float]) -> list[float]:
    return [100.0 * fraction for fraction in fractions]


def _tick_label(value: float) -> str:
    """Compact percent label: 10 -> ``10%``, 87.5 -> ``87.5%``, 93.75 -> ``93.75%``."""
    return f"{value:g}%"


def style_axes(ax, percents: list[float]) -> None:
    ax.set_facecolor(WHITE)
    ax.xaxis.set_major_locator(FixedLocator(percents))
    ax.xaxis.set_major_formatter(FixedFormatter([_tick_label(p) for p in percents]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=AXIS, labelsize=9)
    ax.set_xlim(min(percents) - 2.5, max(percents) + 12.0)
    for guide in GUIDES:
        ax.axvline(guide, color=MUTED, linewidth=0.8, alpha=0.25, zorder=0)


def add_ratio_axis(ax) -> None:
    """Top secondary axis with the token-ratio milestones (2:1, 4:1, 8:1, 16:1)."""
    top = ax.secondary_xaxis("top")
    top.set_xticks([value for value, _, _ in MILESTONES])
    top.set_xticklabels([text for _, text, _ in MILESTONES], fontsize=7.5)
    for tick, (_, _, align) in zip(top.get_xticklabels(), MILESTONES):
        tick.set_horizontalalignment(align)
    top.tick_params(axis="x", colors=MUTED, length=3, pad=2)
    top.spines["top"].set_color(AXIS)
    top.spines["top"].set_linewidth(1.0)


def _label_endpoints(
    ax,
    series: dict[str, dict[float, float]],
    template: str,
    dx: float,
) -> None:
    """Label the first and last fraction of every series, nudged apart vertically.

    Labels are stacked downward from the highest point, clamped inside the
    axes, and coloured like their curve so no leader lines are needed.
    """
    groups: dict[str, list[tuple[float, float, str, str]]] = {"left": [], "right": []}
    for name, values in series.items():
        if not values:
            continue
        style = ARM_STYLE.get(name)
        color = style[1] if style else INK
        xs = sorted(values)
        for x, side in ((xs[0], "left"), (xs[-1], "right")):
            groups[side].append((x, values[x], template.format(values[x]), color))
    y_lo, y_hi = ax.get_ylim()
    span = (y_hi - y_lo) or 1.0
    min_gap = 0.045 * span
    edge = 0.02 * span
    x_lo, x_hi = ax.get_xlim()
    for items in groups.values():
        items.sort(key=lambda item: -item[1])
        placed: list[float] = []
        for _, value, _, _ in items:
            target = value if not placed else min(value, placed[-1] - min_gap)
            placed.append(target)
        overflow = (y_lo + edge) - placed[-1]
        if overflow > 0:
            placed = [label_y + overflow for label_y in placed]
        for (x, _value, text, color), label_y in zip(items, placed):
            x_text = min(max(100.0 * x + dx, x_lo + 0.5), x_hi - 0.5)
            ax.text(
                x_text,
                label_y + 0.012 * span,
                text,
                fontsize=8,
                fontweight="bold",
                color=color,
                va="bottom",
                ha="left",
                zorder=6,
            )


# ------------------------------------------------------------------------ build
def build_chart(input_path: Path, output_path: Path) -> Path:
    doc = json.loads(input_path.read_text(encoding="utf-8"))
    records = _arm_records(doc.get("arms") or {}, [])
    fractions = _fractions(doc, records)
    percents = _percents(fractions)
    c0 = _as_float(doc.get("c0_full_nll"))
    c8 = _as_float(doc.get("c8_drop_cot_nll"))
    c8_gap = c8 - c0 if c8 is not None and c0 is not None else None
    ci_star = paired_ci95(doc, STAR_CI)

    gap: dict[str, dict[float, float]] = {}
    delta: dict[str, dict[float, float]] = {}
    for arm in ARM_STYLE:
        fields = records.get(arm, {})
        arm_delta = _delta_nll(fields, c0)
        delta[arm] = arm_delta
        recovery: dict[float, float] = {}
        for fraction in fractions:
            explicit = fields.get(fraction, {}).get("gap_recovery_pct")
            if explicit is not None:
                recovery[fraction] = explicit
            elif fraction in arm_delta and c8_gap is not None and c8_gap != 0.0:
                recovery[fraction] = 100.0 * (1.0 - arm_delta[fraction] / c8_gap)
        gap[arm] = recovery

    if not any(gap.values()) and not any(delta.values()):
        raise ValueError(f"{input_path}: no arm data for {sorted(ARM_STYLE)}")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)

    # ------------------------------------------------------------- left panel
    style_axes(ax_l, percents)
    for arm, (label, color, linestyle, marker, linewidth, markersize) in ARM_STYLE.items():
        values = gap[arm]
        xs = [100.0 * f for f in fractions if f in values]
        if not xs:
            continue
        ys = [values[f] for f in fractions if f in values]
        ax_l.plot(
            xs,
            ys,
            marker=marker,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
            markersize=markersize,
            label=label,
            zorder=3,
        )

    all_gap = [value for series in gap.values() for value in series.values()]
    lo = min([0.0, *all_gap])
    hi = max([100.0, *all_gap])
    pad = 0.08 * ((hi - lo) or 1.0)
    ax_l.set_ylim(lo - pad, hi + pad)

    for level in FIDELITY_GUIDES:
        ax_l.axhline(
            level,
            color=MUTED,
            linestyle="--",
            linewidth=1.0,
            alpha=0.85,
            zorder=1,
        )
    x_text = max(percents)
    for level in FIDELITY_GUIDES:
        ax_l.text(
            x_text,
            level,
            f" {level:g}%",
            color=MUTED,
            fontsize=8.5,
            va="bottom" if level != 80.0 else "top",
            ha="right",
        )
    ax_l.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)

    significant = 0
    starred = gap[STAR_ARM]
    for fraction in fractions:
        pair = ci_star.get(fraction)
        if pair is None or pair[1] >= 0.0 or fraction not in starred:
            continue
        significant += 1
        ax_l.plot(
            [100.0 * fraction],
            [starred[fraction]],
            marker="*",
            markersize=17,
            color=ORANGE,
            markeredgecolor=INK,
            markeredgewidth=0.6,
            linestyle="none",
            zorder=7,
        )

    _label_endpoints(ax_l, gap, "{:.1f}%", dx=0.6)
    add_ratio_axis(ax_l)

    handles, labels = ax_l.get_legend_handles_labels()
    if significant:
        star_label = f"★ CI upper < 0 ({significant} fractions, win)"
        handles.append(
            Line2D(
                [],
                [],
                marker="*",
                markersize=12,
                color=ORANGE,
                markeredgecolor=INK,
                markeredgewidth=0.6,
                linestyle="none",
                label=star_label,
            )
        )
        labels.append(star_label)
    ax_l.legend(
        handles,
        labels,
        loc="lower left",
        fontsize=8.5,
        frameon=True,
        framealpha=0.95,
        edgecolor=GRID,
    )

    ax_l.set_xlabel("CoT Token Reduction (%)", fontsize=11, color=INK)
    ax_l.set_ylabel("Gap Recovery (%)", fontsize=11, color=INK)
    ax_l.set_title(
        "Gap Recovery (%) vs CoT Token Reduction",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )

    # ------------------------------------------------------------ right panel
    style_axes(ax_r, percents)
    for arm, (label, color, linestyle, marker, linewidth, markersize) in ARM_STYLE.items():
        values = delta[arm]
        xs = [100.0 * f for f in fractions if f in values]
        if not xs:
            continue
        ys = [values[f] for f in fractions if f in values]
        ax_r.plot(
            xs,
            ys,
            marker=marker,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
            markersize=markersize,
            label=label,
            zorder=3,
        )

    right_values = [value for series in delta.values() for value in series.values()]
    right_values.append(0.0)
    if c8_gap is not None:
        right_values.append(c8_gap)
    r_lo, r_hi = min(right_values), max(right_values)
    r_pad = 0.12 * ((r_hi - r_lo) or 1.0)
    ax_r.set_ylim(r_lo - r_pad, r_hi + r_pad)

    ax_r.axhline(
        0.0, color=AXIS, linewidth=1.0, zorder=1, label="Full CoT (C0) = 0.0"
    )
    if c8_gap is not None:
        ax_r.axhline(
            c8_gap,
            color=RED,
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=1,
            label="No CoT (C8 ceiling)",
        )

    _label_endpoints(ax_r, {STAR_ARM: delta[STAR_ARM]}, "{:+.3f}", dx=0.6)

    knees = pareto_knees(doc)
    knee_lines = ["Pareto knee · max reduction at fidelity"]
    for threshold in KNEE_THRESHOLDS:
        parts = []
        for arm, short in KNEE_ARMS:
            value = knees.get(arm, {}).get(threshold)
            if value is not None:
                parts.append(f"{short} {value:.1f}%")
        if parts:
            knee_lines.append(f"≥{threshold}%: " + " · ".join(parts))
    ax_r.text(
        0.02,
        0.98,
        "\n".join(knee_lines),
        transform=ax_r.transAxes,
        fontsize=8.5,
        color=INK,
        va="top",
        ha="left",
        zorder=8,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": WHITE, "edgecolor": GRID, "alpha": 0.95},
    )

    ax_r.set_xlabel("CoT Token Reduction (%)", fontsize=11, color=INK)
    ax_r.set_ylabel("Code ΔNLL vs Full CoT (lower is better)", fontsize=11, color=INK)
    ax_r.set_title(
        "Code ΔNLL vs CoT Token Reduction",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )
    ax_r.legend(
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        framealpha=0.95,
        edgecolor=GRID,
    )

    fig.suptitle(
        "Exp B v7 · Zero-Train Iterative Greedy Cosine-Merge · "
        f"n_val={doc.get('n_val', '?')} · fractions {percents[0]:g}–{percents[-1]:g}%",
        fontsize=13,
        fontweight="bold",
        color=INK,
        x=0.01,
        ha="left",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return output_path


def validate_png(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG (bad magic bytes)"
    width, height = struct.unpack(">II", data[16:24])
    assert width >= 800, f"{path} too narrow: {width}px"
    assert len(data) > MIN_PNG_BYTES, f"{path} suspiciously small: {len(data)} bytes"
    return width, height, len(data)


# -------------------------------------------------------------------- self-test
def _synthetic_doc() -> dict:
    """Small but realistic v7 document used only by ``--self-test``.

    Mirrors the ``limit_v7.json`` shape: fraction-keyed arm cells with mixed
    ``dNLL`` / ``delta_nll`` spellings, a ``null`` CI, and per-arm knees at
    99/97/95/90/80.
    """
    fractions = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.875, 0.9375]
    table = {
        "uniform_renumbered": (
            [40.0, 37.5, 34.8, 31.9, 28.4, 24.6, 20.1, 17.4, 14.2, 9.6, 5.1],
            [0.402, 0.419, 0.437, 0.456, 0.480, 0.505, 0.535, 0.553, 0.575, 0.606, 0.636],
        ),
        "uniform_preserved": (
            [55.0, 52.6, 49.8, 46.7, 43.0, 38.9, 34.2, 31.3, 27.8, 22.4, 16.9],
            [0.302, 0.318, 0.337, 0.357, 0.382, 0.409, 0.441, 0.460, 0.484, 0.520, 0.557],
        ),
        "greedy_cosine_drop": (
            [63.0, 61.2, 59.1, 56.5, 53.2, 49.4, 44.6, 41.4, 37.5, 31.2, 24.8],
            [0.248, 0.260, 0.274, 0.290, 0.312, 0.337, 0.369, 0.390, 0.417, 0.457, 0.499],
        ),
        "greedy_cosine_mass": (
            [84.0, 82.7, 81.4, 79.8, 77.6, 75.1, 71.6, 69.3, 66.0, 59.8, 52.6],
            [0.107, 0.116, 0.125, 0.136, 0.151, 0.167, 0.190, 0.206, 0.228, 0.265, 0.307],
        ),
    }
    arms = {
        arm: {
            f"{fraction:.4f}": {
                ("dNLL" if index % 2 == 0 else "delta_nll"): d_nll,
                "gap_recovery_pct": recovery,
                "eff_ratio": 1.0 / (1.0 - fraction),
                "mean_slots": 64.0 * (1.0 - fraction),
                "n": 96,
            }
            for index, (fraction, recovery, d_nll) in enumerate(
                zip(fractions, recoveries, d_nlls)
            )
        }
        for arm, (recoveries, d_nlls) in table.items()
    }
    ci_keys = [f"{fraction:.4f}" for fraction in fractions]
    ci_mass_vs_pres = [
        [-0.004, 0.018],
        None,
        [-0.012, 0.006],
        [-0.020, -0.002],
        [-0.028, -0.006],
        [-0.036, -0.010],
        [-0.044, -0.015],
        [-0.050, -0.020],
        [-0.058, -0.026],
        [-0.068, -0.034],
        [-0.078, -0.041],
    ]
    return {
        "mode": "smoke",
        "model": "synthetic",
        "fractions": fractions,
        "n_val": 96,
        "c0_full_nll": 1.204,
        "c8_drop_cot_nll": 1.758,
        "arms": arms,
        "paired_ci95": {
            "greedy_mass_minus_uniform_pres": dict(zip(ci_keys, ci_mass_vs_pres)),
            "greedy_mass_minus_greedy_drop": {
                ci_keys[4]: [-0.030, 0.002],
                ci_keys[8]: [-0.048, -0.004],
            },
            "uniform_pres_minus_uniform_renum": {ci_keys[4]: [-0.160, -0.060]},
        },
        "pareto_knee": {
            "greedy_cosine_mass": {
                "max_fraction_at_99pct": 0.50,
                "max_fraction_at_97pct": 0.70,
                "max_fraction_at_95pct": 0.75,
                "max_fraction_at_90pct": 0.875,
                "max_fraction_at_80pct": 0.9375,
            },
            "greedy_cosine_drop": {
                "max_fraction_at_99pct": 0.30,
                "max_fraction_at_97pct": 0.50,
                "max_fraction_at_95pct": 0.60,
                "max_fraction_at_90pct": 0.75,
                "max_fraction_at_80pct": 0.875,
            },
            "uniform_preserved": {
                "max_fraction_at_99pct": 0.20,
                "max_fraction_at_97pct": 0.30,
                "max_fraction_at_95pct": 0.40,
                "max_fraction_at_90pct": 0.60,
                "max_fraction_at_80pct": 0.75,
            },
        },
    }


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "limit_v7.json"
        target = tmp_path / "exp_b_v7_greedy_limit.png"
        source.write_text(json.dumps(_synthetic_doc(), indent=2), encoding="utf-8")
        build_chart(source, target)
        width, height, size = validate_png(target)
        print(f"self-test OK: PNG magic bytes OK | {width}x{height} px | {size:,} bytes")
    return 0


# ------------------------------------------------------------------------ entry
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=SRC_REL, help=f"v7 JSON (default: {SRC_REL})")
    parser.add_argument("--output", default=OUT_REL, help=f"PNG path (default: {OUT_REL})")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="render a synthetic JSON in a temp dir, validate the PNG and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _self_test()
    out = build_chart(_resolve(args.input), _resolve(args.output))
    width, height, size = validate_png(out)
    print(f"wrote {out}")
    print(f"  PNG magic bytes OK | {width}x{height} px | {size:,} bytes | {DPI} DPI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
