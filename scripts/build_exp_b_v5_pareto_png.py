#!/usr/bin/env python3
"""Build the publication-ready Pareto chart for Exp B v5 (learned spherical gate).

Usage::

    python scripts/build_exp_b_v5_pareto_png.py \
        --input results/eval_out/wave8_spherical_gate_v5/spherical_gate_v5.json \
        --output docs/paper/figures/png/exp_b_v5_learned_pareto.png
    python scripts/build_exp_b_v5_pareto_png.py --self-test

Every plotted number and annotation is read from the JSON at runtime, nothing
is hard-coded. Expected schema::

    {
      "ratios": [2, 4, 8, 16, 32],
      "arms": {
        "zero_train_uniform": {
          "2": {"dNLL": .., "gap_recovery_pct": .., "eff_ratio": .., "mean_slots": .., "n": ..},
          ...
        },
        "uniform_trained": {...},
        "learned_gate_trained": {...}
      },
      "c0_full_nll": 1.23,
      "c8_drop_cot_nll": 1.78,
      "paired_ci95": {"learned_minus_uniform": {"2": [lo, hi] | null, ...}},
      "n_val": 96,
      "n_train": 384
    }

Cells are tolerant to shape: per-ratio fields may be nested under a ratio or a
field name (``{arm: {"<field>": {ratio: value}}}``), ``arms`` may be a list of
flat records ``{"arm": name, "ratio": m, "dNLL": .., "gap_recovery_pct": ..}``,
and ``dNLL`` may be spelled ``delta_nll_code`` / ``delta_nll``. NaN values and
``null`` confidence intervals are skipped.
When an arm does not carry ``gap_recovery_pct`` it is derived from the no-CoT
gap: ``100 * (1 - dNLL / (c8_drop_cot_nll - c0_full_nll))``.
``paired_ci95`` may nest the metric
(``{"learned_minus_uniform": {"delta_nll_code": {...}}}``) and each pair may be
``[lo, hi]`` or ``{"lo": .., "hi": ..}``. A star marks every ratio whose
``learned_minus_uniform`` CI upper bound is < 0: the paired delta-NLL
difference is significantly negative, i.e. a statistically significant win
over the uniform arm.

Two panels:

  * Left  -- Code NLL gap recovery (%) vs compression ratio (log2 x: 2:1 ...
    32:1) for the zero-train uniform, uniform-trained and learned-gate arms,
    with the 90% high-fidelity bar.
  * Right -- Code delta-NLL (lower is better) vs compression ratio, with the
    1:1 oracle at 0.0 and the no-CoT ceiling (C8 - C0) as a dashed red line.

Agg backend, 185 DPI, white background, Okabe-Ito colorblind-safe palette.
The output is validated after rendering (PNG magic bytes, dimensions, size).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
SRC_REL = "results/eval_out/wave8_spherical_gate_v5/spherical_gate_v5.json"
OUT_REL = "docs/paper/figures/png/exp_b_v5_learned_pareto.png"

DPI = 185
FIGSIZE = (14.0, 5.8)
HIGH_FIDELITY_PCT = 90.0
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
    "zero_train_uniform": ("Zero-Train Uniform", GREY, "--", "s", 2.0, 7),
    "uniform_trained": ("Uniform Trained (LoRA)", BLUE, "-", "^", 2.0, 7),
    "learned_gate_trained": (
        "Learned Spherical Gate (LoRA)",
        VERMILLION,
        "-",
        "o",
        2.6,
        8,
    ),
}

BASE_FIELDS = ("gap_recovery_pct", "dNLL", "delta_nll_code", "delta_nll", "code_nll", "nll")


# --------------------------------------------------------------------------- io
def _as_float(value: object) -> float | None:
    """A finite real number as float, or None for booleans / strings / NaN / missing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _ratio_keyed(value: object, ratios: list[int]) -> dict[int, float]:
    """Normalise a per-ratio field (dict keyed by ratio or list aligned to ratios)."""
    out: dict[int, float] = {}
    if isinstance(value, dict):
        for key, raw in value.items():
            try:
                ratio = int(key)
            except (TypeError, ValueError):
                continue
            number = _as_float(raw)
            if number is not None:
                out[ratio] = number
    elif isinstance(value, (list, tuple)):
        for ratio, raw in zip(ratios, value):
            number = _as_float(raw)
            if number is not None:
                out[int(ratio)] = number
    return out


def _arm_records(arms: object, ratios: list[int]) -> dict[str, dict[int, dict[str, float]]]:
    """Normalise ``arms`` to ``{arm: {ratio: {field: value}}}``.

    Accepts ``{name: {"<field>": {ratio: value}}}``, ``{name: {ratio: {"<field>": value}}}``
    and a list of flat records carrying ``arm`` and ``ratio``.
    """
    records: dict[str, dict[int, dict[str, float]]] = {}
    if isinstance(arms, dict):
        for name, payload in arms.items():
            if not isinstance(payload, dict):
                continue
            per_ratio = records.setdefault(str(name), {})
            for field in BASE_FIELDS:
                for ratio, number in _ratio_keyed(payload.get(field), ratios).items():
                    per_ratio.setdefault(ratio, {})[field] = number
            for key, value in payload.items():
                try:
                    ratio = int(key)
                except (TypeError, ValueError):
                    continue
                if not isinstance(value, dict):
                    continue
                for field in BASE_FIELDS:
                    number = _as_float(value.get(field))
                    if number is not None:
                        per_ratio.setdefault(ratio, {})[field] = number
    elif isinstance(arms, list):
        for row in arms:
            if not isinstance(row, dict):
                continue
            name = row.get("arm") or row.get("name")
            ratio = row.get("ratio")
            if name is None or ratio is None:
                continue
            bucket = records.setdefault(str(name), {}).setdefault(int(ratio), {})
            for field in BASE_FIELDS:
                number = _as_float(row.get(field))
                if number is not None:
                    bucket[field] = number
    return records


def _delta_nll(fields: dict[int, dict[str, float]], c0_full_nll: float | None) -> dict[int, float]:
    """Delta-NLL per ratio: explicit delta first, else NLL minus the C0 baseline."""
    out: dict[int, float] = {}
    for ratio, values in fields.items():
        if "dNLL" in values:
            out[ratio] = values["dNLL"]
        elif "delta_nll_code" in values:
            out[ratio] = values["delta_nll_code"]
        elif "delta_nll" in values:
            out[ratio] = values["delta_nll"]
        elif c0_full_nll is not None:
            nll = values.get("code_nll", values.get("nll"))
            if nll is not None:
                out[ratio] = nll - c0_full_nll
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


def _ci_pairs(value: object) -> dict[int, tuple[float, float]]:
    """Recursively collect ``{ratio: (lo, hi)}`` pairs from a possibly nested entry."""
    out: dict[int, tuple[float, float]] = {}
    if not isinstance(value, dict):
        return out
    for key, raw in value.items():
        try:
            ratio = int(key)
        except (TypeError, ValueError):
            out.update(_ci_pairs(raw))
            continue
        pair = _pair(raw)
        if pair is not None:
            out[ratio] = pair
    return out


def paired_ci95(doc: dict, name: str) -> dict[int, tuple[float, float]]:
    """``{ratio: (lo, hi)}`` for a paired comparison such as ``learned_minus_uniform``."""
    for container in (doc.get("paired_ci95") or {}, doc):
        if not isinstance(container, dict):
            continue
        entry = container.get(name)
        if entry is None:
            entry = container.get(f"paired_ci95_{name}")
        if entry is not None:
            return _ci_pairs(entry)
    return {}


def _resolve(path: str | Path) -> Path:
    """Resolve repo-relative defaults against the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


# ------------------------------------------------------------------------ style
def style_axes(ax, x_positions: list[int]) -> None:
    ax.set_facecolor(WHITE)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(x_positions))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{m}:1" for m in x_positions]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=AXIS, labelsize=10)
    ax.set_xlim(min(x_positions) / 1.25, max(x_positions) * 1.35)


def _label_endpoints(ax, series: dict[str, dict[int, float]], template: str) -> None:
    """Label the first and last ratio of every series, nudged apart vertically.

    Labels are stacked downward from the highest point, clamped inside the axes,
    and coloured like their curve so no leader lines are needed.
    """
    groups: dict[str, list[tuple[int, float, str, str]]] = {"left": [], "right": []}
    for name, values in series.items():
        if not values:
            continue
        color = ARM_STYLE[name][1]
        ratios = sorted(values)
        for ratio, side in ((ratios[0], "left"), (ratios[-1], "right")):
            groups[side].append((ratio, values[ratio], template.format(values[ratio]), color))
    y_lo, y_hi = ax.get_ylim()
    span = (y_hi - y_lo) or 1.0
    min_gap = 0.035 * span
    edge = 0.02 * span
    for side, items in groups.items():
        items.sort(key=lambda item: -item[1])
        placed: list[float] = []
        for _, value, _, _ in items:
            target = value if not placed else min(value, placed[-1] - min_gap)
            placed.append(target)
        overflow = (y_lo + edge) - placed[-1]
        if overflow > 0:
            placed = [label_y + overflow for label_y in placed]
        for (ratio, value, text, color), label_y in zip(items, placed):
            ax.text(
                ratio * 1.06,
                label_y + 0.012 * span,
                text,
                fontsize=8.5,
                fontweight="bold",
                color=color,
                va="bottom",
                ha="left",
                zorder=6,
            )


# ------------------------------------------------------------------------ build
def build_chart(input_path: Path, output_path: Path) -> Path:
    doc = json.loads(input_path.read_text(encoding="utf-8"))
    ratios = [int(m) for m in doc["ratios"]]
    records = _arm_records(doc.get("arms") or {}, ratios)
    c0 = _as_float(doc.get("c0_full_nll"))
    c8 = _as_float(doc.get("c8_drop_cot_nll"))
    c8_gap = c8 - c0 if c8 is not None and c0 is not None else None
    ci = paired_ci95(doc, "learned_minus_uniform")

    gap: dict[str, dict[int, float]] = {}
    delta: dict[str, dict[int, float]] = {}
    for arm in ARM_STYLE:
        fields = records.get(arm, {})
        arm_delta = _delta_nll(fields, c0)
        delta[arm] = arm_delta
        recovery: dict[int, float] = {}
        for ratio in ratios:
            explicit = fields.get(ratio, {}).get("gap_recovery_pct")
            if explicit is not None:
                recovery[ratio] = explicit
            elif ratio in arm_delta and c8_gap is not None and c8_gap != 0.0:
                recovery[ratio] = 100.0 * (1.0 - arm_delta[ratio] / c8_gap)
        gap[arm] = recovery

    if not any(gap.values()) and not any(delta.values()):
        raise ValueError(f"{input_path}: no arm data for {sorted(ARM_STYLE)}")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)

    # ------------------------------------------------------------- left panel
    style_axes(ax_l, ratios)
    for arm, (label, color, linestyle, marker, linewidth, markersize) in ARM_STYLE.items():
        values = gap[arm]
        xs = [m for m in ratios if m in values]
        if not xs:
            continue
        ys = [values[m] for m in xs]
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
    hi = max([HIGH_FIDELITY_PCT, *all_gap])
    pad = 0.08 * ((hi - lo) or 1.0)
    ax_l.set_ylim(lo - pad, hi + pad)

    ax_l.axhline(HIGH_FIDELITY_PCT, color=MUTED, linestyle="--", linewidth=1.0, zorder=1)
    ax_l.text(
        ratios[-1] * 1.06,
        HIGH_FIDELITY_PCT,
        f"High-fidelity bar: {HIGH_FIDELITY_PCT:.0f}%",
        color=MUTED,
        fontsize=9,
        va="center",
        ha="left",
    )
    ax_l.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)

    significant = 0
    learned = gap["learned_gate_trained"]
    for ratio in ratios:
        pair = ci.get(ratio)
        if pair is None or pair[1] >= 0.0 or ratio not in learned:
            continue
        significant += 1
        ax_l.plot(
            [ratio],
            [learned[ratio]],
            marker="*",
            markersize=15,
            color=ORANGE,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            linestyle="none",
            zorder=6,
        )

    _label_endpoints(ax_l, gap, "{:.1f}%")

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
                label=f"CI upper < 0 ({significant} ratios, win)",
            )
        )
        labels.append(f"CI upper < 0 ({significant} ratios, win)")
    ax_l.legend(
        handles,
        labels,
        loc="lower left",
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor=GRID,
    )

    ax_l.set_xlabel("Compression ratio (log2)", fontsize=11, color=INK)
    ax_l.set_ylabel("Code NLL gap recovery (%)", fontsize=11, color=INK)
    ax_l.set_title(
        "Code NLL Gap Recovery (%) vs Compression Ratio",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )

    # ------------------------------------------------------------ right panel
    x_positions = [1, *ratios]
    style_axes(ax_r, x_positions)
    for arm, (label, color, linestyle, marker, linewidth, markersize) in ARM_STYLE.items():
        values = delta[arm]
        xs = [m for m in ratios if m in values]
        if not xs:
            continue
        ys = [values[m] for m in xs]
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

    ax_r.plot(
        [x_positions[0]],
        [0.0],
        marker="D",
        markersize=8,
        color=GREY,
        linestyle="none",
        label="1:1 oracle (0.0)",
        zorder=4,
    )

    right_values = [value for series in delta.values() for value in series.values()]
    right_values.append(0.0)
    if c8_gap is not None:
        right_values.append(c8_gap)
        ax_r.axhline(
            c8_gap,
            color=RED,
            linestyle="--",
            linewidth=1.4,
            zorder=2,
            label=f"No CoT ceiling (C8-C0) = {c8_gap:.3f}",
        )
    r_lo, r_hi = min(right_values), max(right_values)
    r_pad = 0.12 * ((r_hi - r_lo) or 1.0)
    ax_r.set_ylim(min(0.0, r_lo) - r_pad, r_hi + r_pad)

    _label_endpoints(ax_r, {"learned_gate_trained": delta["learned_gate_trained"]}, "{:+.3f}")

    ax_r.set_xlabel("Compression ratio (log2)", fontsize=11, color=INK)
    ax_r.set_ylabel("Code ΔNLL (lower is better)", fontsize=11, color=INK)
    ax_r.set_title(
        "Code ΔNLL (lower is better) vs Compression Ratio",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
    )
    ax_r.legend(
        loc="lower right",
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor=GRID,
    )

    fig.suptitle(
        "Exp B v5 · Learned spherical gate · "
        f"n_train={doc.get('n_train', '?')} · n_val={doc.get('n_val', '?')}",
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
    """Small but realistic v5 document used only by ``--self-test``.

    Mirrors the ``spherical_gate_v5.json`` shape emitted by
    ``scripts/train_eval_spherical_gate_v5.py``: arms are ratio-keyed cells with
    ``dNLL`` / ``gap_recovery_pct``, and a CI may be ``None``.
    """
    ratios = [2, 4, 8, 16, 32]
    table = {
        "zero_train_uniform": (
            [62.0, 58.5, 51.2, 43.8, 31.4],
            [0.190, 0.221, 0.270, 0.333, 0.421],
        ),
        "uniform_trained": (
            [78.0, 74.2, 68.0, 60.1, 48.3],
            [0.122, 0.142, 0.176, 0.220, 0.285],
        ),
        "learned_gate_trained": (
            [93.0, 90.5, 86.0, 78.4, 66.2],
            [0.039, 0.053, 0.078, 0.121, 0.190],
        ),
    }
    arms = {
        arm: {
            str(ratio): {
                "dNLL": d_nll,
                "gap_recovery_pct": recovery,
                "eff_ratio": float(ratio),
                "mean_slots": float(ratio),
                "n": 96,
            }
            for ratio, recovery, d_nll in zip(ratios, recoveries, d_nlls)
        }
        for arm, (recoveries, d_nlls) in table.items()
    }
    return {
        "mode": "smoke",
        "model": "synthetic",
        "ratios": ratios,
        "n_train": 384,
        "n_val": 96,
        "c0_full_nll": 1.204,
        "c8_drop_cot_nll": 1.758,
        "arms": arms,
        "paired_ci95": {
            "learned_minus_uniform": {
                "2": [-0.010, 0.028],
                "4": None,
                "8": [-0.040, -0.004],
                "16": [-0.055, -0.012],
                "32": [-0.070, -0.018],
            }
        },
    }


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "spherical_gate_v5.json"
        target = tmp_path / "exp_b_v5_learned_pareto.png"
        source.write_text(json.dumps(_synthetic_doc(), indent=2), encoding="utf-8")
        build_chart(source, target)
        width, height, size = validate_png(target)
        print(f"self-test OK: PNG magic bytes OK | {width}x{height} px | {size:,} bytes")
    return 0


# ------------------------------------------------------------------------ entry
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=SRC_REL, help=f"v5 JSON (default: {SRC_REL})")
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
