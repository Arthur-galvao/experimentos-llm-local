#!/usr/bin/env python3
"""Build crisp, publication-grade PNG charts of Dory's empirical OOD progress.

Usage::

    python scripts/build_progress_charts_png.py

Outputs (docs/paper/figures/png/):
  * timeline_dory_progress.png  2-panel progression: Pass@1 (overall vs
    conditional thinking-only) on top, mean total tokens + speedups +
    empty-CoT share at the bottom.
  * pareto_ood_he_mbpp.png      side-by-side Pareto scatter (HE+ / MBPP+):
    mean total tokens vs Pass@1 for every stage, starred thinking-only
    points and empty-CoT drop arrows.

All numbers are read at runtime from verified JSON sources (never hardcoded):

  * results/results.jsonl  -> F0 Base L2 official OOD gate rows
  * results/eval_out/night1_ablations/f1b_ood_{he,mbpp}_plus_summary.json
  * results/eval_out/vllm_ood_f1c/{he,mbpp}_plus_summary.json
  * per-problem *.jsonl companions of those summaries (thinking/empty-CoT
    splits, recomputed and merged when a summary lacks them)
  * auto-load hook: results/eval_out/night1_ablations/
    {f3_struct_ood,f1c_guard16,f1b_f3prompt}_*_summary.json (+ .jsonl) are
    picked up automatically as soon as they appear; absent files are skipped
    gracefully. Dates on the x axis come from the source timestamps/mtimes.

Every output PNG is validated after rendering: PNG magic bytes, non-trivial
size and pixel dimensions >= 800 px wide.
"""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime
from pathlib import Path
from statistics import mean

FIG_DIR_REL = "docs/paper/figures/png"
RESULTS_JSONL_REL = "results/results.jsonl"
NIGHT1_DIR_REL = "results/eval_out/night1_ablations"
F1C_DIR_REL = "results/eval_out/vllm_ood_f1c"
FATHOM_DIR_REL = "results/eval_out/wave3_fathom_move37"
AUTO_PREFIXES = ("f3_struct_ood_", "f1c_guard16_", "f1b_f3prompt_")
BENCHES = ("he_plus", "mbpp_plus")
BENCH_LABEL = {"he_plus": "HE+", "mbpp_plus": "MBPP+"}
BENCH_N = {"he_plus": 164, "mbpp_plus": 378}
DPI = 190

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
BROWN = "#8C564B"
GREY = "#777777"
AUTO_COLORS = (GREEN, PURPLE, SKY)
AUTO_LABELS = {
    "f3_struct_ood": "F3 struct OOD",
    "f1c_guard16": "F1c guard-16",
    "f1b_f3prompt": "F1b F3-prompt",
}
# Manual label offsets (dx pt, dy pt, horizontal alignment) per panel/point.
LABEL_OFFSETS = {
    "he_plus": {
        "f0": (9, 8, "left"),
        "f1b": (11, 7, "left"),
        "f1c": (-11, -14, "right"),
        "f1b_think": (3, 13, "center"),
        "f1c_think": (-3, -18, "center"),
        "f1b_empty": (-7, -16, "right"),
        "f1c_empty": (10, -8, "left"),
        "fathom": (9, -14, "left"),
        "fathom_think": (0, 13, "center"),
        "fathom_empty": (-8, -12, "right"),
    },
    "mbpp_plus": {
        "f0": (8, 7, "left"),
        "f1b": (10, 7, "left"),
        "f1c": (-11, -15, "right"),
        "f1b_think": (-10, 2, "right"),
        "f1c_think": (10, 2, "left"),
        "f1b_empty": (11, -13, "left"),
        "f1c_empty": (-11, -13, "right"),
        "fathom": (9, -14, "left"),
        "fathom_think": (0, 13, "center"),
        "fathom_empty": (-8, -12, "right"),
    },
}


# --------------------------------------------------------------------------
# Data loading (runtime sources only)
# --------------------------------------------------------------------------

def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _walk_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _walk_dicts(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_dicts(value)


def _num(rec, *keys):
    for key in keys:
        value = rec.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def bench_key(text: str):
    low = text.lower()
    if "he_plus" in low or "humaneval" in low:
        return "he_plus"
    if "mbpp" in low:
        return "mbpp_plus"
    return None


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def summary_bench_point(path: Path, bench: str):
    """Extract one benchmark record (pass@1, total tokens, splits) from a summary."""
    payload = read_json(path)
    if not isinstance(payload, dict):
        return None
    best = None
    for rec in _walk_dicts(payload):
        pass1 = _num(rec, "pass1", "pass_at_1", "pass@1")
        total = _num(rec, "total_mean", "mean_total_tokens", "n_total_tokens_mean",
                     "tokens_total_mean")
        if pass1 is None or total is None or not 0.0 <= pass1 <= 1.0 or total <= 0:
            continue
        rec_bench = bench_key(str(rec.get("bench", rec.get("benchmark", rec.get("suite", "")))))
        if rec_bench is not None and rec_bench != bench:
            continue
        # Prefer records carrying the real per-bench fields over pareto echoes.
        score = (2 if rec_bench == bench else 1) + (1 if "total_mean" in rec else 0)
        if best is None or score > best[0]:
            best = (score, rec)
    if best is None:
        return None
    rec = best[1]
    return {
        "pass1": float(rec["pass1"]),
        "total_mean": _num(rec, "total_mean", "mean_total_tokens", "n_total_tokens_mean",
                           "tokens_total_mean"),
        "n": int(_num(rec, "n") or BENCH_N[bench]),
        "thinking_pass1": _num(rec, "thinking_pass1"),
        "thinking_total": _num(rec, "thinking_total_mean", "thinking_total"),
        "empty_pass1": _num(rec, "empty_cot_pass1"),
        "empty_total": _num(rec, "empty_cot_total_mean", "empty_cot_total"),
        "empty_rate": _num(rec, "empty_cot_rate"),
        "source": str(path),
    }


def jsonl_bench_point(path: Path):
    """Recompute overall / thinking-only / empty-CoT aggregates from per-problem rows."""
    rows = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and "passed" in rec:
                    rows.append(rec)
    except OSError:
        return None
    if not rows:
        return None

    def agg(subset):
        if not subset:
            return None, None
        pass1 = sum(bool(r["passed"]) for r in subset) / len(subset)
        total = mean(float(r.get("n_total_tokens") or 0.0) for r in subset)
        return pass1, total

    think = [r for r in rows if int(r.get("n_cot_tokens") or 0) > 0]
    empty = [r for r in rows if int(r.get("n_cot_tokens") or 0) == 0]
    pass1, total = agg(rows)
    think_pass1, think_total = agg(think)
    empty_pass1, empty_total = agg(empty)
    return {
        "pass1": pass1,
        "total_mean": total,
        "n": len(rows),
        "thinking_pass1": think_pass1,
        "thinking_total": think_total,
        "empty_pass1": empty_pass1,
        "empty_total": empty_total,
        "empty_rate": len(empty) / len(rows),
        "source": str(path),
    }


def merge_points(primary, secondary):
    out = dict(primary)
    for key, value in secondary.items():
        if out.get(key) is None and value is not None:
            out[key] = value
    return out


def load_stage_point(path: Path, bench: str):
    """Summary + its per-problem JSONL split (if present), merged field-wise."""
    if not path.is_file():
        return None
    point = summary_bench_point(path, bench)
    split_path = path.with_name(path.name.replace("_summary.json", ".jsonl"))
    split = jsonl_bench_point(split_path) if split_path.is_file() else None
    if split:
        point = merge_points(point, split) if point else split
    return point


def _load_benches(paths):
    out = {}
    for path in paths:
        bench = bench_key(path.name.replace("_summary.json", "")) or bench_key(path.name)
        if bench is None:
            continue
        point = load_stage_point(path, bench)
        if point:
            out[bench] = point
    return out


def _iso_date(mtime: float) -> str:
    return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")


def load_base_gate(path: Path):
    """Latest official F0 Base L2 OOD gate row per benchmark from results.jsonl."""
    rows = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                run_id = str(rec.get("run_id", ""))
                bench = bench_key(str(rec.get("bench", "")))
                if not run_id.upper().startswith("F0") or bench is None:
                    continue
                if str(rec.get("checkpoint", "base")) != "base":
                    continue
                pass1 = _num(rec, "pass1")
                total = _num(rec, "tokens_total_mean", "total_mean")
                if pass1 is None or total is None:
                    continue
                rows.append((str(rec.get("timestamp", "")), bench, pass1, total, run_id))
    except OSError:
        return {}
    latest = {}
    for stamp, bench, pass1, total, run_id in sorted(rows):
        latest[bench] = {
            "pass1": pass1,
            "total_mean": total,
            "n": BENCH_N[bench],
            "thinking_pass1": None,
            "thinking_total": None,
            "empty_pass1": None,
            "empty_total": None,
            "empty_rate": None,
            "timestamp": stamp,
            "source": f"{path}::{run_id}@{stamp}",
        }
    return latest


def _stage(key, label, short, color, marker, benches, date):
    return {"key": key, "label": label, "short": short, "color": color,
            "marker": marker, "benches": benches, "date": date}


def discover_auto_stages(night1_dir: Path):
    """Auto-load hook: plot new *_summary.json files as soon as they appear."""
    if not night1_dir.is_dir():
        return []
    files = []
    for prefix in AUTO_PREFIXES:
        files.extend(sorted(night1_dir.glob(prefix + "*_summary.json")))
    grouped = {}
    for path in files:
        stem = path.stem
        bench = None
        tag = stem
        for candidate in BENCHES:
            suffix = "_" + candidate + "_summary"
            if stem.endswith(suffix):
                bench = candidate
                tag = stem[: -len(suffix)]
                break
        if bench is None:
            continue
        grouped.setdefault(tag, {})[bench] = path
    stages = []
    for index, (tag, bench_files) in enumerate(sorted(grouped.items())):
        benches = {}
        newest = 0.0
        for bench, path in bench_files.items():
            point = load_stage_point(path, bench)
            if point:
                benches[bench] = point
            newest = max(newest, path.stat().st_mtime)
        if not benches:
            continue
        label = AUTO_LABELS.get(tag, tag.replace("_", " ").upper())
        stages.append(_stage(tag, label, label.split()[0], AUTO_COLORS[index % len(AUTO_COLORS)],
                             ("D", "v", "P")[index % 3], benches, _iso_date(newest)))
    stages.sort(key=lambda stage: (stage["date"], stage["key"]))
    return stages


def load_stages(root: Path):
    stages = []
    base = load_base_gate(root / RESULTS_JSONL_REL)
    if base:
        stamps = [pt["timestamp"] for pt in base.values() if pt.get("timestamp")]
        date = max(stamps)[:10] if stamps else "n/a"
        stages.append(_stage("f0", "F0 Base L2", "Base L2", BLUE, "o", base, date))

    f1b_paths = [root / NIGHT1_DIR_REL / f"f1b_ood_{bench}_summary.json" for bench in BENCHES]
    f1b = _load_benches(f1b_paths)
    if f1b:
        present = [p.stat().st_mtime for p in f1b_paths if p.is_file()]
        stages.append(_stage("f1b", "F1b Pure SFT", "F1b", ORANGE, "s", f1b,
                             _iso_date(max(present))))

    f1c_paths = [root / F1C_DIR_REL / f"{bench}_summary.json" for bench in BENCHES]
    f1c = _load_benches(f1c_paths)
    if f1c:
        present = [p.stat().st_mtime for p in f1c_paths if p.is_file()]
        stages.append(_stage("f1c", "F1c SFT+GRPO", "F1c", VERMILLION, "^", f1c,
                             _iso_date(max(present))))

    fathom_paths = [root / FATHOM_DIR_REL / f"fathom_code_ood_{bench}_summary.json"
                    for bench in BENCHES]
    fathom = _load_benches(fathom_paths)
    if fathom:
        present = [p.stat().st_mtime for p in fathom_paths if p.is_file()]
        stages.append(_stage("fathom", "Fathom-Code LoRA", "Fathom", BROWN, "h", fathom,
                             _iso_date(max(present))))

    stages.extend(discover_auto_stages(root / NIGHT1_DIR_REL))
    return stages


# --------------------------------------------------------------------------
# Shared matplotlib styling
# --------------------------------------------------------------------------

def _style_axes(ax):
    ax.set_facecolor(WHITE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=AXIS, labelsize=10)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _tick_labels(stages):
    return [f"{stage['label']}\n{stage['date']}" for stage in stages]


# --------------------------------------------------------------------------
# Figure 1: timeline (Pass@1 + token budget)
# --------------------------------------------------------------------------

def build_timeline(path: Path, stages):
    import matplotlib.pyplot as plt

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12.2, 8.8), dpi=DPI,
        gridspec_kw={"height_ratios": (1.35, 1.0)})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.20, hspace=0.24)
    xs = list(range(len(stages)))
    bench_color = {"he_plus": BLUE, "mbpp_plus": VERMILLION}
    bench_marker = {"he_plus": "o", "mbpp_plus": "s"}

    handles, labels = [], []
    for bench in BENCHES:
        ys = [stage["benches"].get(bench, {}).get("pass1") for stage in stages]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not pts:
            continue
        line, = ax_top.plot(
            [p[0] for p in pts], [p[1] for p in pts], color=bench_color[bench],
            lw=2.2, marker=bench_marker[bench], ms=7.5, mec=WHITE, mew=1.2,
            zorder=4)
        handles.append(line)
        labels.append(f"{BENCH_LABEL[bench]} overall")
        for x, y in pts:
            ax_top.annotate(
                f"{y * 100:.1f}%", (x, y), textcoords="offset points",
                xytext=(0, 9 if bench == "he_plus" else -16), ha="center",
                fontsize=8.8, color=bench_color[bench], fontweight="bold")

        tys = [stage["benches"].get(bench, {}).get("thinking_pass1") for stage in stages]
        tpts = [(x, y) for x, y in zip(xs, tys) if y is not None]
        if tpts:
            tline, = ax_top.plot(
                [p[0] for p in tpts], [p[1] for p in tpts], color=bench_color[bench],
                lw=1.5, ls=(0, (4, 3)), marker=bench_marker[bench], ms=7.5,
                mfc=WHITE, mec=bench_color[bench], mew=1.7, zorder=3)
            handles.append(tline)
            labels.append(f"{BENCH_LABEL[bench]} thinking-only")
            for x, y in tpts:
                # The F1b HE+ thinking peak gets a dedicated callout below.
                if bench == "he_plus" and stages[x]["key"] == "f1b":
                    continue
                ax_top.annotate(
                    f"{y * 100:.1f}%", (x, y), textcoords="offset points",
                    xytext=(19, -5), ha="left", fontsize=8.2,
                    color=bench_color[bench], style="italic")

    y_values = [stage["benches"][bench][key]
                for stage in stages for bench in BENCHES
                if stage["benches"].get(bench)
                for key in ("pass1", "thinking_pass1")
                if stage["benches"][bench].get(key) is not None]
    lo = max(0.0, min(y_values) - 0.05) if y_values else 0.66
    hi = (max(y_values) + 0.08) if y_values else 1.0
    ax_top.set_ylim(lo, max(hi, 1.0))
    ax_top.set_xlim(-0.5, len(stages) - 0.5)
    tick = int(lo * 20 + 0.999) / 20
    ticks = []
    while tick <= min(max(hi, 1.0), 1.0) + 1e-9:
        ticks.append(round(tick, 2))
        tick += 0.05
    ax_top.set_yticks(ticks)
    ax_top.set_yticklabels([f"{v * 100:.0f}%" for v in ticks])
    ax_top.set_ylabel("Pass@1 on OOD", fontsize=11, color=INK)
    ax_top.set_title(
        "Pass@1 per stage  ·  solid = overall  ·  dashed hollow = conditional thinking-only",
        fontsize=11.5, color=INK, loc="left", pad=10)
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels([])
    ax_top.tick_params(axis="x", length=0)

    index = {stage["key"]: i for i, stage in enumerate(stages)}
    f1b_think = (stages[index["f1b"]]["benches"].get("he_plus", {}).get("thinking_pass1")
                 if "f1b" in index else None)
    if f1b_think is not None:
        ax_top.annotate(
            f"F1b thinking-only peak {f1b_think * 100:.1f}%",
            xy=(index["f1b"], f1b_think),
            xytext=(index["f1b"] + 0.55, f1b_think + 0.062),
            arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.4,
                        "shrinkA": 2, "shrinkB": 7},
            fontsize=9.5, color=GREEN, fontweight="bold", va="center")

    # ---- bottom panel: mean total tokens, speedups, empty-CoT share ----
    means = [mean(p["total_mean"] for p in stage["benches"].values()) for stage in stages]
    ax_bot.bar(xs, means, width=0.58, color=[stage["color"] for stage in stages],
               alpha=0.9, edgecolor=WHITE, linewidth=1.2, zorder=3)
    head = max(means) if means else 1.0
    for i, (x, stage, value) in enumerate(zip(xs, stages, means)):
        speed = []
        for bench in BENCHES:
            point = stage["benches"].get(bench)
            base = stages[0]["benches"].get(bench) if stages else None
            if point and base and point["total_mean"]:
                speed.append(f"{BENCH_LABEL[bench]} {base['total_mean'] / point['total_mean']:.2f}×")
        if stage is stages[0]:
            speed_text = "1.0× (reference)"
        else:
            speed_text = "\n".join(speed) if speed else "speedup n/a"
        rates = [f"{BENCH_LABEL[b]} {stage['benches'][b]['empty_rate'] * 100:.1f}%"
                 for b in BENCHES
                 if stage["benches"].get(b) and stage["benches"][b].get("empty_rate") is not None]
        empty_text = ("∅CoT\n" + "\n".join(rates)) if rates else "∅CoT n/a"
        lift = head * (0.11 if i % 2 else 0.0)
        ax_bot.text(x, value + head * 0.045 + lift, speed_text, ha="center", va="bottom",
                    fontsize=7.8, color=INK, fontweight="bold", linespacing=1.05)
        ax_bot.text(x, value + head * 0.19 + lift, empty_text, ha="center", va="bottom",
                    fontsize=7.6, color=MUTED, linespacing=1.05)
        if value < head * 0.12:
            ax_bot.text(x, value + head * 0.012, f"{value:,.0f} tok", ha="center", va="bottom",
                        fontsize=8.0, color=stage["color"], fontweight="bold", zorder=4)
        else:
            ax_bot.text(x, value * 0.955, f"{value:,.0f} tok", ha="center", va="top",
                        fontsize=8.6, color=WHITE, fontweight="bold", zorder=4)

    ax_bot.set_xlim(-0.5, len(stages) - 0.5)
    ax_bot.set_ylim(0, head * 1.42)
    ax_bot.set_ylabel("Mean total tokens\n(prompt + CoT + code)", fontsize=11, color=INK)
    ax_bot.set_title(
        "Token budget per stage  ·  per-benchmark compression speedup vs F0 Base L2  ·  empty-CoT share",
        fontsize=11.5, color=INK, loc="left", pad=10)
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(_tick_labels(stages), fontsize=9.5, color=AXIS)
    _style_axes(ax_top)
    _style_axes(ax_bot)
    ax_bot.grid(True, axis="y", color=GRID, linewidth=0.8)

    fig.text(0.075, 0.962, "Dory OOD progress across training stages",
             fontsize=17, fontweight="bold", color=INK, va="center")
    fig.text(0.075, 0.928,
             "Verified OOD gate: HumanEval+ (n=164) and MBPP+ (n=378), greedy Pass@1 and mean total tokens per problem.",
             fontsize=10, color=MUTED, va="center")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.105),
               ncol=len(labels), frameon=False, fontsize=9.5)
    fig.text(0.5, 0.032,
             "Sources: results/results.jsonl · night1_ablations/f1b_ood_*_summary.json · vllm_ood_f1c/*_summary.json · "
             "wave3_fathom_move37/fathom_code_ood_*_summary.json (+ per-problem JSONL splits).",
             fontsize=7.4, color=MUTED, ha="center", va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Figure 2: Pareto frontier (HE+ / MBPP+)
# --------------------------------------------------------------------------

def pareto_front(points):
    """Non-dominated points: minimize tokens, maximize Pass@1."""
    front = []
    best_y = -1.0
    for x, y in sorted(points):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def build_pareto(path: Path, stages):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.3), dpi=DPI)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.85, bottom=0.21, wspace=0.13)

    for ax, bench in zip(axes, BENCHES):
        ax.set_xscale("log")
        ax.set_xlim(180, 9000)
        ax.set_ylim(0.54, 0.99)
        ax.xaxis.set_minor_formatter(NullFormatter())
        _style_axes(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8, which="major")

        measured = []
        requests = []
        occupied = []
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        log_lo, log_hi = math.log10(x_lo), math.log10(x_hi)

        def to_frac(px, py, log_lo=log_lo, log_hi=log_hi, y_lo=y_lo, y_hi=y_hi):
            return ((math.log10(px) - log_lo) / (log_hi - log_lo),
                    (py - y_lo) / (y_hi - y_lo))

        def occupy(px, py, half_w=0.008, half_h=0.012, occupied=occupied):
            fx, fy = to_frac(px, py)
            occupied.append((fx - half_w, fy - half_h, fx + half_w, fy + half_h))

        for stage in stages:
            point = stage["benches"].get(bench)
            if not point:
                continue
            x, y = point["total_mean"], point["pass1"]
            measured.append((x, y))
            occupy(x, y)
            ax.scatter(x, y, s=105, marker=stage["marker"], color=stage["color"],
                       edgecolor=WHITE, linewidth=1.1, zorder=6)
            requests.append((f"{stage['short']} {y * 100:.1f}%", (x, y),
                             stage["color"], "normal", 8.8))

            if point.get("thinking_pass1") is not None and point.get("thinking_total"):
                tx, ty = point["thinking_total"], point["thinking_pass1"]
                # Skip the star when the thinking subgroup is the whole run
                # (it would sit exactly on the overall marker and its label).
                if abs(tx - x) > 1e-6 or abs(ty - y) > 1e-9:
                    measured.append((tx, ty))
                    occupy(tx, ty, half_w=0.012, half_h=0.014)
                    ax.scatter(tx, ty, s=230, marker="*", facecolors=WHITE,
                               edgecolors=stage["color"], linewidths=1.5, zorder=7)
                    requests.append((f"{stage['short']} think {ty * 100:.1f}%", (tx, ty),
                                     stage["color"], "italic", 8.2))

            if point.get("empty_pass1") is not None and point.get("empty_total"):
                ex, ey = point["empty_total"], point["empty_pass1"]
                measured.append((ex, ey))
                occupy(ex, ey, half_w=0.006, half_h=0.010)
                ax.annotate("", xy=(ex, ey), xytext=(x, y),
                            arrowprops={"arrowstyle": "-|>", "color": GREY,
                                        "lw": 1.1, "shrinkA": 9, "shrinkB": 7,
                                        "connectionstyle": "arc3,rad=0.18"})
                ax.scatter(ex, ey, s=48, marker="X", color=GREY, zorder=6)
                requests.append((f"∅CoT {ey * 100:.1f}%", (ex, ey),
                                 GREY, "normal", 7.8))

        # Greedy label placement: pick the candidate offset with the least
        # overlap against markers and already-placed labels.
        candidates = [(8, 8, "left"), (8, -12, "left"), (-8, 8, "right"),
                      (-8, -12, "right"), (0, 14, "center"), (0, -18, "center"),
                      (14, 2, "left"), (-14, 2, "right"), (8, 22, "left"),
                      (-8, 24, "right"), (0, 30, "center"), (0, -30, "center")]
        placed = []
        for text, (px, py), color, style, fs in requests:
            fx, fy = to_frac(px, py)
            best, best_pen = None, None
            for dx, dy, ha in candidates:
                ox, oy = dx / 420.0, dy / 300.0
                width = len(text) * fs / 900.0
                height = fs / 250.0
                if ha == "left":
                    rx = fx + ox
                elif ha == "right":
                    rx = fx + ox - width
                else:
                    rx = fx + ox - width / 2
                ry = fy + oy - height / 2
                rect = (rx, ry, rx + width, ry + height)
                pen = 0.0
                if rect[0] < -0.02 or rect[2] > 1.02 or rect[1] < -0.02 or rect[3] > 1.02:
                    pen += 50.0
                for other in occupied + placed:
                    ow = max(0.0, min(rect[2], other[2]) - max(rect[0], other[0]))
                    oh = max(0.0, min(rect[3], other[3]) - max(rect[1], other[1]))
                    pen += ow * oh * 4000.0
                if best_pen is None or pen < best_pen:
                    best_pen, best = pen, (dx, dy, ha, rect)
            dx, dy, ha, rect = best
            ax.annotate(text, (px, py), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, fontsize=fs, color=color, style=style,
                        fontweight="bold", zorder=7)
            placed.append(rect)

        front = pareto_front(measured)
        if len(front) > 1:
            ax.plot([p[0] for p in front], [p[1] for p in front],
                    color="#BBBBBB", lw=1.3, ls=(0, (5, 3)), zorder=2)

        ax.set_title(f"{'HumanEval+' if bench == 'he_plus' else 'MBPP+'}  (n = {BENCH_N[bench]})",
                     fontsize=13, color=INK, loc="left", pad=8)
        ax.set_xlabel("Mean total tokens per problem (log scale)", fontsize=10.5, color=INK)

    axes[0].set_ylabel("Pass@1", fontsize=11, color=INK)

    proxy_stage = [Line2D([], [], marker=s["marker"], color=s["color"], lw=0,
                         ms=7, label=s["label"]) for s in stages]
    proxy_extra = [
        Line2D([], [], marker="*", color=WHITE, mec=MUTED, mew=1.3, ms=12, lw=0,
               label="thinking-only (self-selected)"),
        Line2D([], [], marker="X", color=GREY, lw=0, ms=7, label="empty-CoT + drop arrow"),
    ]
    fig.legend(handles=proxy_stage + proxy_extra, loc="lower center",
               bbox_to_anchor=(0.5, 0.085), ncol=5,
               frameon=False, fontsize=8.8)
    fig.text(0.07, 0.945, "OOD Pareto frontier: accuracy versus token budget",
             fontsize=17, fontweight="bold", color=INK, va="center")
    fig.text(0.07, 0.905,
             "Greedy Pass@1 vs mean total tokens per problem.  Dashed grey = empirical frontier;  "
             "stars = thinking-only subgroup;  arrows = empty-CoT drop.",
             fontsize=9.6, color=MUTED, va="center")
    fig.text(0.5, 0.025,
             "Sources: results/results.jsonl · night1_ablations/f1b_ood_*_summary.json · vllm_ood_f1c/*_summary.json · "
             "wave3_fathom_move37/fathom_code_ood_*_summary.json (+ per-problem JSONL splits) · auto-load hook.",
             fontsize=7.4, color=MUTED, ha="center", va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# PNG validation + main
# --------------------------------------------------------------------------

def png_info(path: Path):
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw.startswith(b"\x89PNG\r\n\x1a\n") or len(raw) < 2000:
        return None
    width, height = struct.unpack(">II", raw[16:24])
    return len(raw), width, height


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")

    root = repo_root()
    stages = load_stages(root)
    if not stages:
        print("No verified OOD sources found; nothing to plot.")
        return 1

    print(f"Loaded {len(stages)} stage(s):")
    for stage in stages:
        print(f"  [{stage['key']}] {stage['label']} ({stage['date']})")
        for bench in BENCHES:
            point = stage["benches"].get(bench)
            if not point:
                continue
            print(f"    {BENCH_LABEL[bench]:>5} n={point['n']:>3} "
                  f"pass1={_pct(point['pass1'])} total={point['total_mean']:8.1f} "
                  f"think={_pct(point.get('thinking_pass1'))} "
                  f"empty={_pct(point.get('empty_pass1'))} "
                  f"empty_rate={_pct(point.get('empty_rate'))}")

    fig_dir = root / FIG_DIR_REL
    outputs = [
        fig_dir / "timeline_dory_progress.png",
        fig_dir / "pareto_ood_he_mbpp.png",
    ]
    build_timeline(outputs[0], stages)
    build_pareto(outputs[1], stages)

    ok = True
    print("\nRendered PNGs:")
    for out in outputs:
        info = png_info(out)
        if info is None:
            ok = False
            print(f"  INVALID: {out}")
            continue
        size, width, height = info
        if width < 800:
            ok = False
        print(f"  {out.relative_to(root)}: {width}x{height} px, {size / 1024:.0f} KB")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
