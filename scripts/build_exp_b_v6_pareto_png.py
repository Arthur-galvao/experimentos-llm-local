#!/usr/bin/env python3
"""Build the publication-ready Pareto chart for Exp B v6 (Frozen-Dory).

Exp B v6 sweeps CoT reduction fractions from 5% to 50% for four compression
arms under selective spherical compression. Every plotted number and
annotation is read from the JSON at runtime, nothing is hard-coded.

Usage::

    python scripts/build_exp_b_v6_pareto_png.py \
        --input results/eval_out/wave9_spherical_pareto_v6/pareto_v6.json \
        --output docs/paper/figures/png/exp_b_v6_frozen_pareto.png
    python scripts/build_exp_b_v6_pareto_png.py --self-test

Expected schema::

    {
      "fractions": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
      "c0_full_nll": 1.23,
      "c8_drop_cot_nll": 1.78,
      "arms": {
        "uniform_renumbered": {
          "0.05": {"dNLL" | "delta_nll": .., "gap_recovery_pct": ..,
                   "eff_ratio": .., "mean_slots": .., "n": ..},
          ...
        },
        "uniform_preserved": {...},
        "salience_zero_train": {...},
        "learned_gate_frozen": {...}
      },
      "paired_ci95": {
        "learned_minus_uniform": {"0.05": [lo, hi] | null, ...},
        "learned_minus_salience": {...},
        "preserved_minus_renumbered": {...}
      },
      "pareto_knees": {
        "learned_gate_frozen": {"99": 0.10, "97": 0.20, "95": 0.30, "90": 0.40}
      }
    }

Fraction keys are matched by float value, so ``"0.1"``, ``"0.10"`` and
``0.1`` all address the same point; keys above 1 are read as percentages
(``"5"`` == ``0.05``). Cells are tolerant to shape: per-fraction fields may be
nested under a fraction or a field name, ``arms`` may be a list of flat
records, and ``dNLL`` may be spelled ``delta_nll``. NaN values and ``null``
confidence intervals are skipped. When an arm does not carry
``gap_recovery_pct`` it is derived from the no-CoT gap:
``100 * (1 - dNLL / (c8_drop_cot_nll - c0_full_nll))``.

Two panels:

  * Left  -- Gap recovery (%) vs CoT token reduction (%), all four arms,
    with the 99% (subtle) and 95% (dashed) high-fidelity Pareto zone. A star
    marks every learned-gate point whose ``learned_minus_uniform`` paired 95%
    CI upper bound is < 0 (statistically significant win).
  * Right -- Code delta-NLL (lower is better) vs CoT token reduction, with
    the Full-CoT C0 line at 0.0, a shaded lossless-like band, and a box with
    the Pareto knees (>=95% and >=97% max reduction) for the learned gate vs
    the preserved uniform arm.

Agg backend, 185 DPI, white background, Okabe-Ito colorblind-safe palette.
The output is validated after rendering (PNG magic bytes, dimensions, size).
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
SRC_REL = "results/eval_out/wave9_spherical_pareto_v6/pareto_v6.json"
OUT_REL = "docs/paper/figures/png/exp_b_v6_frozen_pareto.png"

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
    "salience_zero_train": ("Salience (zero-train)", ORANGE, "-.", "^", 2.0, 7),
    "learned_gate_frozen": ("Learned gate (frozen)", VERMILLION, "-", "o", 2.8, 8),
}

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

    Values above 1 are interpreted as percentages (``5`` -> ``0.05``).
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
    """``{fraction: (lo, hi)}`` for a paired comparison such as ``learned_minus_uniform``."""
    for container in (doc.get("paired_ci95") or {}, doc):
        if not isinstance(container, dict):
            continue
        entry = container.get(name)
        if entry is None:
            entry = container.get(f"paired_ci95_{name}")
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
            # Both "95" and "max_fraction_at_95pct" name the same threshold.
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


def style_axes(ax, percents: list[float]) -> None:
    ax.set_facecolor(WHITE)
    ax.xaxis.set_major_locator(FixedLocator(percents))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{p:.0f}%" for p in percents]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=AXIS, labelsize=10)
    ax.set_xlim(min(percents) - 2.5, max(percents) + 7.5)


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
            ax.text(
                100.0 * x + dx,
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
    ci_uniform = paired_ci95(doc, "learned_minus_uniform")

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

    ax_l.axhline(
        99.0, color=MUTED, linestyle="-", linewidth=0.9, alpha=0.55, zorder=1,
        label="99% high-fidelity zone",
    )
    ax_l.axhline(
        95.0, color=MUTED, linestyle="--", linewidth=1.1, zorder=1,
        label="95% high-fidelity zone",
    )
    x_text = max(percents)
    ax_l.text(x_text, 99.0, " 99%", color=MUTED, fontsize=8.5, va="bottom", ha="right")
    ax_l.text(x_text, 95.0, " 95%", color=MUTED, fontsize=8.5, va="top", ha="right")
    ax_l.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)

    significant = 0
    learned = gap["learned_gate_frozen"]
    for fraction in fractions:
        pair = ci_uniform.get(fraction)
        if pair is None or pair[1] >= 0.0 or fraction not in learned:
            continue
        significant += 1
        ax_l.plot(
            [100.0 * fraction],
            [learned[fraction]],
            marker="*",
            markersize=16,
            color=ORANGE,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            linestyle="none",
            zorder=7,
        )

    _label_endpoints(ax_l, gap, "{:.1f}%", dx=0.6)

    handles, labels = ax_l.get_legend_handles_labels()
    if significant:
        handles.append(
            Line2D(
                [],
                [],
                marker="*",
                markersize=12,
                color=ORANGE,
                markeredgecolor=INK,
                markeredgewidth=0.5,
                linestyle="none",
                label=f"CI upper < 0 ({significant} fractions, win)",
            )
        )
        labels.append(f"CI upper < 0 ({significant} fractions, win)")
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
    r_lo, r_hi = min(right_values), max(right_values)
    r_pad = 0.12 * ((r_hi - r_lo) or 1.0)
    ax_r.set_ylim(min(0.0, r_lo) - r_pad, r_hi + r_pad)

    band = 0.03 * ((r_hi - r_lo) or 1.0)
    ax_r.axhspan(-band, band, color=GREEN, alpha=0.09, zorder=0, label="Lossless-like band")
    ax_r.axhline(
        0.0, color=AXIS, linewidth=1.0, zorder=1, label="Full CoT (C0) = 0.0"
    )

    _label_endpoints(
        ax_r, {"learned_gate_frozen": delta["learned_gate_frozen"]}, "{:+.3f}", dx=0.6
    )

    knees = pareto_knees(doc)
    knee_lines = ["Pareto knee (max reduction at fidelity)"]
    for threshold in (95, 97):
        parts = []
        for arm, short in (("learned_gate_frozen", "learned"), ("uniform_preserved", "preserved")):
            value = knees.get(arm, {}).get(threshold)
            if value is not None:
                parts.append(f"{short} {value:.0f}%")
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
        "Exp B v6 · Frozen-Dory selective spherical compression · "
        f"n_val={doc.get('n_val', '?')} · fractions {percents[0]:.0f}–{percents[-1]:.0f}%",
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
    """Small but realistic v6 document used only by ``--self-test``.

    Mirrors the ``pareto_v6.json`` shape: fraction-keyed arm cells with mixed
    ``dNLL`` / ``delta_nll`` spellings, a ``null`` CI, and per-arm knees.
    """
    fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    table = {
        "uniform_renumbered": (
            [38.0, 36.2, 34.0, 31.5, 28.8, 25.4, 19.1, 12.6],
            [0.420, 0.432, 0.448, 0.464, 0.483, 0.506, 0.549, 0.593],
        ),
        "uniform_preserved": (
            [55.0, 53.1, 51.0, 48.4, 45.2, 41.0, 33.5, 25.0],
            [0.305, 0.318, 0.331, 0.349, 0.371, 0.400, 0.451, 0.508],
        ),
        "salience_zero_train": (
            [62.0, 60.4, 58.2, 55.7, 52.6, 48.9, 41.2, 32.8],
            [0.258, 0.269, 0.284, 0.301, 0.322, 0.347, 0.399, 0.456],
        ),
        "learned_gate_frozen": (
            [83.0, 81.6, 80.0, 78.1, 75.8, 73.0, 67.2, 60.4],
            [0.115, 0.125, 0.136, 0.149, 0.164, 0.184, 0.223, 0.269],
        ),
    }
    arms = {
        arm: {
            f"{fraction:.2f}": {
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
    return {
        "mode": "smoke",
        "model": "synthetic",
        "fractions": fractions,
        "n_val": 96,
        "c0_full_nll": 1.204,
        "c8_drop_cot_nll": 1.758,
        "arms": arms,
        "paired_ci95": {
            "learned_minus_uniform": {
                "0.05": [-0.010, 0.028],
                "0.10": None,
                "0.15": [-0.040, -0.004],
                "0.20": [-0.055, -0.012],
                "0.25": [-0.060, -0.015],
                "0.30": [-0.070, -0.018],
                "0.40": [-0.080, -0.022],
                "0.50": [-0.090, -0.026],
            },
            "learned_minus_salience": {"0.50": [-0.030, 0.004]},
            "preserved_minus_renumbered": {"0.50": [-0.120, -0.040]},
        },
        "pareto_knees": {
            "learned_gate_frozen": {"99": 0.15, "97": 0.30, "95": 0.40, "90": 0.50},
            "uniform_preserved": {"99": 0.05, "97": 0.10, "95": 0.20, "90": 0.30},
        },
    }


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "pareto_v6.json"
        target = tmp_path / "exp_b_v6_frozen_pareto.png"
        source.write_text(json.dumps(_synthetic_doc(), indent=2), encoding="utf-8")
        build_chart(source, target)
        width, height, size = validate_png(target)
        print(f"self-test OK: PNG magic bytes OK | {width}x{height} px | {size:,} bytes")
    return 0


# ------------------------------------------------------------------------ entry
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=SRC_REL, help=f"v6 JSON (default: {SRC_REL})")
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
