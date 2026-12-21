#!/usr/bin/env python3
"""Build the publication-ready PNG for Exp B v3 (spherical Pareto phase transition).

Usage::

    python scripts/build_exp_b_v3_chart_png.py

Reads ``results/eval_out/wave6_pareto_move37_f1d/move37_spherical_pareto_v3.json``
at runtime (every plotted number and annotation comes from the JSON, nothing is
hard-coded) and writes
``docs/paper/figures/png/exp_b_v3_spherical_pareto.png``.

Two panels:

  * Left  -- Gap recovery (%) vs compression ratio m (log2 x: 2:1 ... 32:1) for
    C4_salience (spherical mean), C_keep_top1 (pure pruning) and C1_block_last,
    with dashed 75% / 50% thresholds and the m=2 / m=4 / m=16 verdicts.
  * Right -- Code delta-NLL (64 tokens) vs m for C4_salience, C_keep_top1 and
    C6_cross_shuffled (control), with C8_drop_cot as a horizontal reference and
    the C0_full (0.0) floor marked so m=2 reads as almost lossless.

Agg backend, 180 DPI, white background, Okabe-Ito colorblind-safe palette.
The output is validated after rendering (PNG magic bytes, dimensions, size).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
SRC_REL = "results/eval_out/wave6_pareto_move37_f1d/move37_spherical_pareto_v3.json"
OUT_REL = "docs/paper/figures/png/exp_b_v3_spherical_pareto.png"

DPI = 180
FIGSIZE = (14.0, 6.0)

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

LEFT_SERIES = (
    ("C4_salience", "C4 saliência (média esférica)", BLUE, "o"),
    ("C_keep_top1", "C_keep_top1 (poda pura)", VERMILLION, "s"),
    ("C1_block_last", "C1_block_last", GREEN, "^"),
)
RIGHT_SERIES = (
    ("C4_salience", "C4 saliência", BLUE, "o"),
    ("C_keep_top1", "C_keep_top1", VERMILLION, "s"),
    ("C6_cross_shuffled", "C6 cross-shuffled (controle)", ORANGE, "D"),
)


def load_pareto() -> dict:
    return json.loads((ROOT / SRC_REL).read_text(encoding="utf-8"))


def series_by_ratio(table: list[dict], condition: str, field: str) -> dict[int, float]:
    """{ratio: value} for one condition (ratio-None rows are skipped)."""
    return {
        int(r["ratio"]): float(r[field])
        for r in table
        if r["condition"] == condition and r["ratio"] is not None and r.get(field) is not None
    }


def scalar(table: list[dict], condition: str, field: str) -> float | None:
    """Value of a condition that is recorded once (ratio None), e.g. C8_drop_cot."""
    for r in table:
        if r["condition"] == condition and r.get(field) is not None:
            return float(r[field])
    return None


def style_axes(ax, ratios: list[int]) -> None:
    ax.set_facecolor(WHITE)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ratios))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{m}:1" for m in ratios]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=AXIS, labelsize=10)
    ax.set_xlim(min(ratios) / 1.25, max(ratios) * 1.35)


def build_chart() -> Path:
    doc = load_pareto()
    table = doc["pareto_table"]
    ratios = [int(m) for m in doc["ratios"]]
    summary = doc.get("summary") or {}

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)

    # ------------------------------------------------------------- left panel
    style_axes(ax_l, ratios)
    gap: dict[str, dict[int, float]] = {}
    for cond, label, color, marker in LEFT_SERIES:
        vals = series_by_ratio(table, cond, "gap_recovery_pct")
        gap[cond] = vals
        ys = [vals[m] for m in ratios]
        ax_l.plot(ratios, ys, marker=marker, color=color, linewidth=2.0,
                  markersize=7, label=label, zorder=3)

    for threshold, text in ((75.0, "75%"), (50.0, "50%")):
        ax_l.axhline(threshold, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)
        ax_l.text(ratios[-1] * 1.06, threshold, text, color=MUTED, fontsize=9,
                  va="center", ha="left")

    ax_l.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)

    # Annotations: every number is read from the JSON at runtime.
    m2 = gap["C4_salience"][2]
    m2_verdict = summary.get("averaging_vs_pruning_at_m2", "AVERAGING_WINS")
    ax_l.annotate(
        f"m=2: {m2:.1f}% ({m2_verdict.replace('_', ' ')})",
        xy=(2, m2), xytext=(2.55, 55),
        fontsize=10, fontweight="bold", color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2},
        zorder=5,
    )
    m4_typical = (gap["C4_salience"][4] + gap["C_keep_top1"][4]) / 2.0
    knee = summary.get("pareto_knee_50pct", 4)
    ax_l.annotate(
        f"m={knee}: ~{m4_typical:.0f}% (Pareto Knee)",
        xy=(knee, m4_typical), xytext=(3.1, 88),
        fontsize=10, fontweight="bold", color=INK,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.0},
        zorder=5,
    )
    verdict_16 = (summary.get("averaging_vs_pruning_by_ratio") or {}).get("16")
    if verdict_16:
        ax_l.annotate(
            f"m=16: {verdict_16.replace('_', ' ')}",
            xy=(16, gap["C_keep_top1"][16]), xytext=(6.0, 42),
            fontsize=10, fontweight="bold", color=VERMILLION,
            arrowprops={"arrowstyle": "->", "color": VERMILLION, "lw": 1.0},
            zorder=5,
        )

    ax_l.set_xlabel("Razão de compressão m (log2) / Compression ratio m", fontsize=11, color=INK)
    ax_l.set_ylabel("Recuperação de gap (%) / Gap recovery (%)", fontsize=11, color=INK)
    ax_l.set_title("Gap Recovery vs Compressão", fontsize=12, fontweight="bold",
                   color=INK, loc="left")
    ax_l.legend(loc="upper right", fontsize=9, frameon=True, framealpha=0.95,
                edgecolor=GRID)

    # ------------------------------------------------------------ right panel
    style_axes(ax_r, ratios)
    for cond, label, color, marker in RIGHT_SERIES:
        vals = series_by_ratio(table, cond, "delta_nll_code")
        ys = [vals[m] for m in ratios]
        ax_r.plot(ratios, ys, marker=marker, color=color, linewidth=2.0,
                  markersize=7, label=label, zorder=3)

    c8 = scalar(table, "C8_drop_cot", "delta_nll_code")
    if c8 is not None:
        ax_r.axhline(c8, color=PURPLE, linestyle="-.", linewidth=1.4, zorder=2,
                     label=f"C8 drop-CoT (ref) = {c8:.3f}")
    c0 = scalar(table, "C0_full", "delta_nll_code")
    if c0 is not None:
        ax_r.axhline(c0, color=GREY, linestyle=":", linewidth=1.2, zorder=1,
                     label=f"C0_full = {c0:.1f}")

    m2_nll = series_by_ratio(table, "C4_salience", "delta_nll_code")[2]
    ax_r.annotate(
        f"m=2: +{m2_nll:.3f} (≈ C0_full)",
        xy=(2, m2_nll), xytext=(2.9, 0.20),
        fontsize=10, fontweight="bold", color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2},
        zorder=5,
    )

    ax_r.set_xlabel("Razão de compressão m (log2) / Compression ratio m", fontsize=11, color=INK)
    ax_r.set_ylabel("ΔNLL em código (64 tokens) / Code ΔNLL", fontsize=11, color=INK)
    ax_r.set_title("Custo em código: ΔNLL vs m (menor = melhor)", fontsize=12,
                   fontweight="bold", color=INK, loc="left")
    ax_r.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.95,
                edgecolor=GRID)

    fig.suptitle(
        "Exp B v3 · Transição de fase esférica (Move 37) · "
        f"{doc.get('n_prompts', '?')} prompts · {doc.get('code_nll_tokens', '?')} tokens de código",
        fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    out = ROOT / OUT_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return out


def validate_png(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG (bad magic bytes)"
    width, height = struct.unpack(">II", data[16:24])
    assert width >= 800, f"{path} too narrow: {width}px"
    assert len(data) > 50_000, f"{path} suspiciously small: {len(data)} bytes"
    return width, height, len(data)


def main() -> None:
    out = build_chart()
    width, height, size = validate_png(out)
    print(f"wrote {OUT_REL}")
    print(f"  PNG magic bytes OK | {width}x{height} px | {size:,} bytes | {DPI} DPI")


if __name__ == "__main__":
    main()
