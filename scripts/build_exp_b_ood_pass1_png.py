#!/usr/bin/env python3
"""Build the publication-ready Functional OOD pass@1 Pareto chart for Exp B.

Exp B is the selective spherical CoT-compression sweep. This figure compares the
functional OOD ``pass@1`` of the ``uniform_preserved`` (RoPE float32) arm against
the CoT compression budget, and (optionally) against the v7 NLL gap-recovery
proxy so a reader can see at a glance whether NLL predicts pass@1 or diverges.

Every plotted number and annotation is read from the JSON at runtime; nothing is
hard-coded.

Usage::

    python scripts/build_exp_b_ood_pass1_png.py \
        --input results/eval_out/wave10_ood_pass1_pareto/ood_pass1_pareto.json \
        --output docs/paper/figures/png/exp_b_ood_pass1_pareto.png \
        --nll-ref results/eval_out/wave9_spherical_limit_v7/limit_v7.json
    python scripts/build_exp_b_ood_pass1_png.py --self-test

Expected schema::

    {
      "benchmark": "functional_ood",
      "n_problems": 160,
      "c0_pass1": 0.58,
      "c8_pass1": 0.31,
      "fractions": [0.0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.75, 1.00],
      "points" | "by_fraction": {
        "0.40": {
          "pass1": 0.562, "delta_pp_vs_c0": -1.8, "retention_pct": 93.3,
          "effective_ratio": 1.667, "mean_cot_slots": 76.8,
          "mcnemar_p_vs_c0": 0.41,
          "flips_c0_pass_f_fail": 4, "flips_c0_fail_f_pass": 2
        },
        ...
      },
      "verdict": {"status": "GO", "best_fraction_go": 0.50, "reason": "..."}
    }

Fraction keys are matched by float value, so ``"0.4"``, ``"0.40"`` and ``0.4``
all address the same point; keys above 1 are read as percentages (``"40"`` ==
``0.40``). Point fields are tolerant to common spellings (``pass@1`` ->
``pass1``, ``eff_ratio`` -> ``effective_ratio``, ``p_value`` ->
``mcnemar_p_vs_c0``, ...), ``points`` may be a list of flat records, and a
field-first map (``{"pass1": {"0.4": 0.56}}``) is accepted too.

Two panels:

  * Left  -- Functional OOD pass@1 (%) vs CoT compression (%), from C0 (0%) to
    C8 (100%), with the C0 baseline, the C0 - 3 pp light-green tolerance band and
    the C8 lower bound. Every point carries its exact pass@1 (%), points whose
    McNemar p vs C0 is < 0.05 get a hollow ring and a dagger. The top axis maps
    the compression to token ratios (1x, 1.25x, 1.67x, 2:1, ...).
  * Right -- CoT gain retention (%) of pass@1 (normalised between C8 and C0)
    from 20% to 75%, with GO (90%) and PARTIAL (70%) thresholds, the verdict
    badge, and -- when --nll-ref exists -- the v7 NLL uniform-preserved gap
    recovery as a dashed grey curve for a direct NLL-vs-pass@1 comparison.

Agg backend, 185 DPI, white background, Okabe-Ito colorblind-safe palette. The
output is validated after rendering (PNG magic bytes, dimensions, size).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
SRC_REL = "results/eval_out/wave10_ood_pass1_pareto/ood_pass1_pareto.json"
OUT_REL = "docs/paper/figures/png/exp_b_ood_pass1_pareto.png"
NLL_REF_REL = "results/eval_out/wave9_spherical_limit_v7/limit_v7.json"

DPI = 185
FIGSIZE = (14.5, 5.8)
MIN_PNG_BYTES = 20_000
TOLERANCE_PP = 3.0
GO_RETENTION = 90.0
PARTIAL_RETENTION = 70.0
PVALUE_ALPHA = 0.05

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
GREY = "#777777"
RED = "#C81E1E"

# Compression fraction -> token-ratio milestone shown on the top axis.
MILESTONES = {
    0.0: "1×",
    0.20: "1.25×",
    0.40: "1.67×",
    0.50: "2:1",
    0.60: "2.5×",
    0.70: "3.33×",
    0.75: "4:1",
    1.0: "Drop",
}

# Point field -> accepted spellings, most canonical first.
POINT_ALIASES = {
    "pass1": ("pass1", "pass@1", "pass_at_1", "pass_1", "accuracy"),
    "delta_pp_vs_c0": ("delta_pp_vs_c0", "delta_pp", "delta_pass1_pp"),
    "retention_pct": ("retention_pct", "retention", "cot_gain_retention_pct"),
    "effective_ratio": ("effective_ratio", "eff_ratio", "ratio"),
    "mean_cot_slots": ("mean_cot_slots", "mean_slots", "cot_slots"),
    "mcnemar_p_vs_c0": ("mcnemar_p_vs_c0", "mcnemar_p", "p_value", "p_vs_c0"),
    "flips_c0_pass_f_fail": ("flips_c0_pass_f_fail", "flips_pass_to_fail"),
    "flips_c0_fail_f_pass": ("flips_c0_fail_f_pass", "flips_fail_to_pass"),
}


# --------------------------------------------------------------------------- io
def _as_float(value: object) -> float | None:
    """A finite real number as float, or None for booleans / strings / NaN / missing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fraction_key(raw: object) -> float | None:
    """Canonical fraction key: ``"0.4"``, ``"0.40"``, ``0.4`` and ``"40"`` agree.

    Values above 1 are interpreted as percentages (``40`` -> ``0.40``).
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


def _pass_pct(value: float | None) -> float | None:
    """pass@1 as a percentage: fractions in [0, 1] are scaled, larger values kept."""
    if value is None:
        return None
    return 100.0 * value if value <= 1.0 else value


def _point_cell(payload: dict) -> dict[str, float]:
    """Normalise one fraction's point payload to canonical field names."""
    cell: dict[str, float] = {}
    for field, aliases in POINT_ALIASES.items():
        for alias in aliases:
            number = _as_float(payload.get(alias))
            if number is not None:
                cell[field] = number
                break
    return cell


def _point_records(doc: dict) -> dict[float, dict[str, float]]:
    """``{fraction: {field: value}}`` from ``points`` / ``by_fraction`` / ``per_fraction``.

    Accepts a fraction-keyed map, a field-first map and a list of flat records.
    """
    raw = doc.get("points")
    if raw is None:
        raw = doc.get("by_fraction")
    if raw is None:
        raw = doc.get("per_fraction")
    records: dict[float, dict[str, float]] = {}
    if isinstance(raw, dict):
        for key, payload in raw.items():
            fraction = _fraction_key(key)
            if fraction is None or not isinstance(payload, dict):
                continue
            cell = _point_cell(payload)
            if cell:
                records[fraction] = cell
        if not records:
            # Field-first shape: {"pass1": {"0.4": 0.56}, "mcnemar_p_vs_c0": ...}.
            for field, aliases in POINT_ALIASES.items():
                for alias in aliases:
                    mapping = raw.get(alias)
                    if not isinstance(mapping, dict):
                        continue
                    for key, value in mapping.items():
                        fraction = _fraction_key(key)
                        number = _as_float(value)
                        if fraction is not None and number is not None:
                            records.setdefault(fraction, {})[field] = number
                    break
    elif isinstance(raw, list):
        for row in raw:
            if not isinstance(row, dict):
                continue
            fraction = _fraction_key(
                row.get("fraction", row.get("compression", row.get("reduction")))
            )
            if fraction is None:
                continue
            cell = _point_cell(row)
            if cell:
                records[fraction] = cell
    return records


def pass_series(
    doc: dict, records: dict[float, dict[str, float]]
) -> tuple[dict[float, float], float | None, float | None]:
    """pass@1 (%) per fraction plus the C0/C8 endpoints, filled from the doc if absent."""
    series: dict[float, float] = {}
    for fraction, cell in records.items():
        value = _pass_pct(cell.get("pass1"))
        if value is not None:
            series[fraction] = value
    c0 = _pass_pct(_as_float(doc.get("c0_pass1")))
    if c0 is None:
        c0 = _pass_pct(_as_float(doc.get("c0_full_pass1")))
    c8 = _pass_pct(_as_float(doc.get("c8_pass1")))
    if c8 is None:
        c8 = _pass_pct(_as_float(doc.get("c8_drop_cot_pass1")))
    if c0 is None:
        c0 = series.get(0.0)
    if c8 is None:
        c8 = series.get(1.0)
    if c0 is not None:
        series.setdefault(0.0, c0)
    if c8 is not None:
        series.setdefault(1.0, c8)
    return series, c0, c8


def retention_series(
    records: dict[float, dict[str, float]],
    c0: float | None,
    c8: float | None,
) -> dict[float, float]:
    """CoT gain retention (%) for interior fractions: (pass1(f) - C8) / (C0 - C8)."""
    out: dict[float, float] = {}
    gap = c0 - c8 if c0 is not None and c8 is not None else None
    for fraction in sorted(records):
        if not 0.0 < fraction < 1.0:
            continue
        cell = records[fraction]
        explicit = cell.get("retention_pct")
        if explicit is not None:
            out[fraction] = explicit
            continue
        value = _pass_pct(cell.get("pass1"))
        if value is not None and gap is not None and gap != 0.0:
            out[fraction] = 100.0 * (value - c8) / gap
    return out


def nll_recovery(doc: dict) -> dict[float, float]:
    """v7 NLL gap recovery (%) for the ``uniform_preserved`` arm.

    Reads an explicit ``gap_recovery_pct`` first and otherwise derives it from
    ``dNLL`` / ``delta_nll`` against the no-CoT gap ``c8_drop_cot_nll - c0_full_nll``.
    """
    arms = doc.get("arms")
    payload: dict | None = None
    if isinstance(arms, dict):
        candidate = arms.get("uniform_preserved")
        payload = candidate if isinstance(candidate, dict) else None
    elif isinstance(arms, list):
        for row in arms:
            if not isinstance(row, dict):
                continue
            name = row.get("arm") or row.get("name")
            if name == "uniform_preserved":
                fraction = _fraction_key(row.get("fraction", row.get("ratio")))
                recovery = _as_float(row.get("gap_recovery_pct"))
                if fraction is not None and recovery is not None:
                    payload = payload or {}
                    payload[fraction] = {"gap_recovery_pct": recovery}

    out: dict[float, float] = {}
    if not isinstance(payload, dict):
        return out
    c0 = _as_float(doc.get("c0_full_nll"))
    c8 = _as_float(doc.get("c8_drop_cot_nll"))
    gap = c8 - c0 if c0 is not None and c8 is not None else None
    for key, value in payload.items():
        fraction = _fraction_key(key)
        if fraction is None or not isinstance(value, dict):
            continue
        explicit = _as_float(value.get("gap_recovery_pct"))
        if explicit is not None:
            out[fraction] = explicit
            continue
        delta = _as_float(value.get("dNLL", value.get("delta_nll")))
        if delta is not None and gap:
            out[fraction] = 100.0 * (1.0 - delta / gap)
    # Field-first shape: {"gap_recovery_pct": {"0.4": 79.8}, "dNLL": {...}}.
    for field in ("gap_recovery_pct", "dNLL", "delta_nll"):
        mapping = payload.get(field)
        if not isinstance(mapping, dict):
            continue
        for key, value in mapping.items():
            fraction = _fraction_key(key)
            number = _as_float(value)
            if fraction is None or number is None or fraction in out:
                continue
            if field == "gap_recovery_pct":
                out[fraction] = number
            elif gap:
                out[fraction] = 100.0 * (1.0 - number / gap)
    return out


def _resolve(path: str | Path) -> Path:
    """Resolve repo-relative defaults against the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


# ------------------------------------------------------------------------ style
def _tick_label(value: float) -> str:
    """Compact percent label: 20 -> ``20%``, 87.5 -> ``87.5%``."""
    return f"{value:g}%"


def style_axes(ax, percents: list[float], xlim: tuple[float, float]) -> None:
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
    ax.set_xlim(*xlim)


def add_ratio_axis(ax, fractions: list[float]) -> None:
    """Top secondary axis with the token-ratio milestones (2:1, 4:1, ...)."""
    ticks = [
        (100.0 * fraction, MILESTONES[fraction])
        for fraction in fractions
        if fraction in MILESTONES
    ]
    if not ticks:
        return
    top = ax.secondary_xaxis("top")
    top.set_xticks([value for value, _ in ticks])
    top.set_xticklabels([text for _, text in ticks], fontsize=8)
    for tick, (value, _) in zip(top.get_xticklabels(), ticks):
        align = "left" if value <= 0.0 else "right" if value >= 100.0 else "center"
        tick.set_horizontalalignment(align)
    top.tick_params(axis="x", colors=MUTED, length=3, pad=2)
    top.spines["top"].set_color(AXIS)
    top.spines["top"].set_linewidth(1.0)


def _annotate_points(
    ax,
    xs: list[float],
    ys: list[float],
    significant: list[bool],
) -> None:
    """Label every point with its exact value, alternating sides to avoid overlap."""
    y_lo, y_hi = ax.get_ylim()
    span = (y_hi - y_lo) or 1.0
    offset = 0.024 * span
    sides: list[str] = []
    for index, y in enumerate(ys):
        if index == 0:
            side = "above"
        elif index == len(ys) - 1 or (
            abs(y - ys[index - 1]) < 0.06 * span and sides[-1] == "above"
        ):
            side = "below"
        else:
            side = "above"
        sides.append(side)
    for x, y, side, flag in zip(xs, ys, sides, significant):
        text_y = y + offset if side == "above" else y - offset
        if side == "above" and text_y > y_hi - 0.01 * span:
            side, text_y = "below", y - offset
        elif side == "below" and text_y < y_lo + 0.01 * span:
            side, text_y = "above", y + offset
        label = f"{y:.1f}%" + ("†" if flag else "")
        ax.text(
            x,
            text_y,
            label,
            ha="center",
            va="bottom" if side == "above" else "top",
            fontsize=8,
            fontweight="bold",
            color=INK,
            zorder=7,
        )


def _line_label(ax, x: float, y: float, text: str, above: bool) -> None:
    """Small muted label sitting next to a reference line, kept inside the axes."""
    y_lo, y_hi = ax.get_ylim()
    span = (y_hi - y_lo) or 1.0
    y_text = y + 0.008 * span if above else y - 0.008 * span
    y_text = min(max(y_text, y_lo + 0.005 * span), y_hi - 0.005 * span)
    ax.text(
        x,
        y_text,
        text,
        fontsize=8,
        color=MUTED,
        ha="left" if x < 50.0 else "right",
        va="bottom" if above else "top",
        zorder=5,
    )


def _verdict_color(status: str) -> str:
    normalised = status.upper().replace("_", "-")
    if "NO" in normalised or "FAIL" in normalised:
        return RED
    if "PARTIAL" in normalised:
        return ORANGE
    if normalised in ("GO", "PASS", "OK") or normalised.startswith("GO"):
        return GREEN
    return GREY


def _verdict_badge(ax, verdict: dict) -> None:
    """Opaque badge with the verdict status, best GO fraction and a wrapped reason."""
    status_raw = verdict.get("status")
    status = str(status_raw).upper() if status_raw is not None else "?"
    color = _verdict_color(status)
    lines = [f"Verdict: {status}"]
    best = verdict.get("best_fraction_go")
    if best is None:
        best = verdict.get("best_fraction_ge40")
    if best is not None:
        fraction = _fraction_key(best)
        lines.append(f"best f = {100.0 * fraction:g}%" if fraction is not None else f"best f = {best}")
    reason = verdict.get("reason")
    if reason:
        compact = textwrap.shorten(str(reason), width=115, placeholder="…")
        lines.append(textwrap.fill(compact, width=42))
    ax.text(
        0.98,
        0.035,
        "\n".join(lines),
        transform=ax.transAxes,
        fontsize=8.5,
        color=color,
        ha="right",
        va="bottom",
        zorder=9,
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": WHITE,
            "edgecolor": color,
            "linewidth": 1.4,
            "alpha": 0.96,
        },
    )


# ------------------------------------------------------------------------ build
def build_chart(
    input_path: Path,
    output_path: Path,
    nll_ref_path: Path | None = None,
) -> Path:
    doc = json.loads(input_path.read_text(encoding="utf-8"))
    records = _point_records(doc)
    series, c0, c8 = pass_series(doc, records)
    if not series:
        raise ValueError(
            f"{input_path}: no pass@1 points found in 'points'/'by_fraction'/'per_fraction'"
        )
    fractions = sorted(series)
    percents = [100.0 * fraction for fraction in fractions]
    significant = {
        fraction: (
            (p := records.get(fraction, {}).get("mcnemar_p_vs_c0")) is not None
            and p < PVALUE_ALPHA
        )
        for fraction in fractions
    }

    nll: dict[float, float] = {}
    if nll_ref_path is not None and Path(nll_ref_path).is_file():
        nll = nll_recovery(json.loads(Path(nll_ref_path).read_text(encoding="utf-8")))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)

    # ------------------------------------------------------------- left panel
    style_axes(ax_l, percents, (min(percents) - 3.0, max(percents) + 5.0))
    ys = [series[fraction] for fraction in fractions]

    bounds = [value for value in (c0, c8) if value is not None]
    if c0 is not None:
        bounds.extend([c0 - TOLERANCE_PP, c0])
    lo = max(0.0, min([*ys, *bounds]) - 6.0)
    hi = max([*ys, *bounds]) + 6.0
    ax_l.set_ylim(lo, hi)

    if c0 is not None:
        ax_l.axhspan(
            c0 - TOLERANCE_PP,
            c0,
            color=GREEN,
            alpha=0.13,
            linewidth=0,
            zorder=1,
        )
        ax_l.axhline(c0, color=GREY, linestyle="--", linewidth=1.1, zorder=2)
        _line_label(ax_l, 1.5, c0, "C0_full baseline", above=False)
    if c8 is not None:
        ax_l.axhline(c8, color=RED, linestyle="--", linewidth=1.1, zorder=2)
        _line_label(ax_l, 98.5, c8, "C8_drop_cot lower bound", above=True)

    ax_l.plot(
        percents,
        ys,
        color=VERMILLION,
        marker="o",
        markersize=7,
        markeredgecolor=WHITE,
        markeredgewidth=0.8,
        linewidth=2.8,
        zorder=4,
        label="uniform_preserved (RoPE float32)",
    )
    for fraction, x, y in zip(fractions, percents, ys):
        if significant[fraction]:
            ax_l.plot(
                [x],
                [y],
                marker="o",
                markersize=13,
                markerfacecolor="none",
                markeredgecolor=INK,
                markeredgewidth=1.2,
                linestyle="none",
                zorder=6,
            )

    _annotate_points(
        ax_l,
        percents,
        ys,
        [significant[fraction] for fraction in fractions],
    )
    add_ratio_axis(ax_l, fractions)

    handles = [
        Line2D(
            [],
            [],
            color=VERMILLION,
            marker="o",
            markersize=7,
            linewidth=2.8,
            label="uniform_preserved (RoPE float32)",
        )
    ]
    if c0 is not None:
        handles.append(
            Line2D([], [], color=GREY, linestyle="--", linewidth=1.1, label="C0_full baseline")
        )
        handles.append(
            Patch(
                facecolor=GREEN,
                alpha=0.13,
                edgecolor="none",
                label=f"C0 − {TOLERANCE_PP:g} pp tolerance",
            )
        )
    if c8 is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=RED,
                linestyle="--",
                linewidth=1.1,
                label="C8_drop_cot lower bound",
            )
        )
    if any(significant.values()):
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                markersize=9,
                markerfacecolor="none",
                markeredgecolor=INK,
                linestyle="none",
                label=f"† McNemar p < {PVALUE_ALPHA:g} vs C0",
            )
        )
    ax_l.legend(
        handles=handles,
        loc="lower left",
        fontsize=8.5,
        frameon=True,
        framealpha=0.95,
        edgecolor=GRID,
    )
    ax_l.set_xlabel("CoT Compression (%)", fontsize=11, color=INK)
    ax_l.set_ylabel("Functional OOD pass@1 (%)", fontsize=11, color=INK)
    ax_l.set_title(
        "Functional OOD pass@1 (%) vs CoT Compression",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )

    # ------------------------------------------------------------ right panel
    retention = retention_series(records, c0, c8)
    ret_percents = [100.0 * fraction for fraction in sorted(retention)]
    style_axes(
        ax_r,
        ret_percents or [20.0, 40.0, 60.0, 80.0],
        (15.0, 80.0),
    )

    right_values = [*retention.values(), GO_RETENTION, PARTIAL_RETENTION]
    right_values.extend(value for fraction, value in nll.items() if 15.0 <= 100.0 * fraction <= 80.0)
    r_lo = max(-5.0, min(right_values) - 8.0)
    r_hi = max(105.0, max(right_values) + 8.0)
    ax_r.set_ylim(r_lo, r_hi)

    ax_r.axhline(GO_RETENTION, color=GREEN, linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)
    ax_r.axhline(PARTIAL_RETENTION, color=ORANGE, linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)
    ax_r.text(
        16.0,
        GO_RETENTION,
        f"GO ≥ {GO_RETENTION:g}%",
        color=GREEN,
        fontsize=8,
        va="bottom",
        ha="left",
    )
    ax_r.text(
        16.0,
        PARTIAL_RETENTION,
        f"PARTIAL ≥ {PARTIAL_RETENTION:g}%",
        color=ORANGE,
        fontsize=8,
        va="bottom",
        ha="left",
    )

    if retention:
        ax_r.plot(
            ret_percents,
            [retention[fraction] for fraction in sorted(retention)],
            color=BLUE,
            marker="o",
            markersize=6,
            markeredgecolor=WHITE,
            markeredgewidth=0.7,
            linewidth=2.6,
            zorder=4,
            label="pass@1 CoT gain retention",
        )
    if nll:
        nll_fractions = sorted(nll)
        ax_r.plot(
            [100.0 * fraction for fraction in nll_fractions],
            [nll[fraction] for fraction in nll_fractions],
            color=GREY,
            linestyle="--",
            marker="s",
            markersize=4.5,
            linewidth=1.6,
            alpha=0.9,
            zorder=3,
            label="v7 NLL gap recovery (uniform-preserved)",
        )

    legend_handles = []
    if retention:
        legend_handles.append(
            Line2D(
                [],
                [],
                color=BLUE,
                marker="o",
                markersize=6,
                linewidth=2.6,
                label="pass@1 CoT gain retention",
            )
        )
    if nll:
        legend_handles.append(
            Line2D(
                [],
                [],
                color=GREY,
                linestyle="--",
                marker="s",
                markersize=4.5,
                linewidth=1.6,
                label="v7 NLL gap recovery (uniform-preserved)",
            )
        )
    if legend_handles:
        ax_r.legend(
            handles=legend_handles,
            loc="upper right",
            fontsize=8.5,
            frameon=True,
            framealpha=0.95,
            edgecolor=GRID,
        )

    verdict = doc.get("verdict")
    if isinstance(verdict, dict):
        _verdict_badge(ax_r, verdict)

    ax_r.set_xlabel("CoT Compression (%)", fontsize=11, color=INK)
    ax_r.set_ylabel("CoT Gain Retention (%)", fontsize=11, color=INK)
    ax_r.set_title(
        "CoT Gain Retention · pass@1 vs NLL proxy",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )

    benchmark = doc.get("benchmark", "?")
    n_problems = doc.get("n_problems", "?")
    fig.suptitle(
        "Exp B · Functional OOD pass@1 Pareto Validation · "
        f"{benchmark} · n_problems={n_problems} · "
        f"fractions {percents[0]:g}–{percents[-1]:g}%",
        fontsize=13,
        fontweight="bold",
        color=INK,
        x=0.01,
        ha="left",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return output_path


def validate_png(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG (bad magic bytes)"
    width, height = struct.unpack(">II", data[16:24])
    expected_w = round(FIGSIZE[0] * DPI)
    expected_h = round(FIGSIZE[1] * DPI)
    assert abs(width - expected_w) <= 2, f"{path}: width {width}px != ~{expected_w}px"
    assert abs(height - expected_h) <= 2, f"{path}: height {height}px != ~{expected_h}px"
    assert len(data) > MIN_PNG_BYTES, f"{path} suspiciously small: {len(data)} bytes"
    return width, height, len(data)


# -------------------------------------------------------------------- self-test
def _synthetic_doc() -> dict:
    """Small but realistic OOD pass@1 document used only by ``--self-test``.

    Mirrors ``ood_pass1_pareto.json``: fraction-keyed points with the exact
    fields of the real run, one significant McNemar flip, a verdict block.
    """
    c0 = 0.580
    c8 = 0.310
    rows = {
        0.0: (0.580, 1.000, 0.0, 0),
        0.20: (0.575, 0.720, 2.0, 1),
        0.40: (0.562, 0.410, 2.0, 1),
        0.50: (0.555, 0.280, 3.0, 2),
        0.60: (0.541, 0.040, 5.0, 3),
        0.70: (0.520, 0.008, 7.0, 4),
        0.75: (0.505, 0.004, 8.0, 5),
        1.0: (0.310, 1.000, 0.0, 0),
    }
    points = {}
    for fraction, (pass1, p_value, flips_fail, flips_pass) in rows.items():
        retention = 100.0 * (pass1 - c8) / (c0 - c8)
        points[f"{fraction:.2f}"] = {
            "pass1": pass1,
            "delta_pp_vs_c0": 100.0 * (pass1 - c0),
            "retention_pct": retention,
            "effective_ratio": 1.0 / (1.0 - fraction) if fraction < 1.0 else None,
            "mean_cot_slots": 128.0 * (1.0 - fraction),
            "mcnemar_p_vs_c0": p_value,
            "flips_c0_pass_f_fail": flips_pass,
            "flips_c0_fail_f_pass": flips_fail,
        }
    return {
        "benchmark": "functional_ood_synthetic",
        "n_problems": 160,
        "c0_pass1": c0,
        "c8_pass1": c8,
        "fractions": [0.0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.75, 1.00],
        "points": points,
        "verdict": {
            "status": "GO",
            "best_fraction_go": 0.50,
            "reason": (
                "pass@1 retention stays above 90% through 50% compression; "
                "McNemar becomes significant only beyond 60%."
            ),
        },
    }


def _synthetic_nll_doc() -> dict:
    """Synthetic v7 limit doc so ``--self-test`` also exercises the NLL overlay."""
    fractions = [0.10, 0.20, 0.40, 0.50, 0.60, 0.70, 0.75, 0.875, 0.9375]
    recovery = [98.0, 96.5, 94.0, 92.0, 89.5, 86.0, 83.0, 74.0, 66.0]
    return {
        "fractions": fractions,
        "c0_full_nll": 1.204,
        "c8_drop_cot_nll": 1.758,
        "arms": {
            "uniform_preserved": {
                f"{fraction:.4f}": {
                    "gap_recovery_pct": value,
                    "eff_ratio": 1.0 / (1.0 - fraction),
                }
                for fraction, value in zip(fractions, recovery)
            }
        },
    }


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "ood_pass1_pareto.json"
        nll_ref = tmp_path / "limit_v7.json"
        target = tmp_path / "exp_b_ood_pass1_pareto.png"
        source.write_text(json.dumps(_synthetic_doc(), indent=2), encoding="utf-8")
        nll_ref.write_text(json.dumps(_synthetic_nll_doc(), indent=2), encoding="utf-8")
        build_chart(source, target, nll_ref)
        width, height, size = validate_png(target)
        print(
            f"self-test OK: PNG magic bytes OK | {width}x{height} px | "
            f"{size:,} bytes | {DPI} DPI"
        )
    return 0


# ------------------------------------------------------------------------ entry
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=SRC_REL, help=f"OOD pass@1 JSON (default: {SRC_REL})")
    parser.add_argument("--output", default=OUT_REL, help=f"PNG path (default: {OUT_REL})")
    parser.add_argument(
        "--nll-ref",
        default=None,
        help=(
            "optional v7 limit JSON to overlay the NLL gap-recovery curve on "
            f"panel B (e.g. {NLL_REF_REL})"
        ),
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="render synthetic JSON in a temp dir, validate the PNG and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _self_test()
    nll_ref = _resolve(args.nll_ref) if args.nll_ref else None
    if nll_ref is not None and not nll_ref.is_file():
        print(f"note: --nll-ref {nll_ref} not found, skipping the NLL overlay")
        nll_ref = None
    out = build_chart(_resolve(args.input), _resolve(args.output), nll_ref)
    width, height, size = validate_png(out)
    print(f"wrote {out}")
    print(f"  PNG magic bytes OK | {width}x{height} px | {size:,} bytes | {DPI} DPI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
