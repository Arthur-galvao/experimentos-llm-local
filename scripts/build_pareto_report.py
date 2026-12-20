#!/usr/bin/env python3
"""Build docs/status/MEGAZORD_DASHBOARD.html from real JSON results (stdlib only).

Reads (relative to repo root, missing files are skipped gracefully):
  checkpoints/f1b_lora_r16_a100_8k/train_metrics.json
  results/eval_out/f1b_a100_8k_q18_4k.json
  results/eval_out/base_l2_q18_4k.json
  results/eval_out/f1c_s10_q18_4k.json                 (F1c paired gate)
  results/eval_out/paired_stats.json                   (paired CIs / McNemar / sign tests)
  results/eval_out/move37_f1b_n6_2k.json               (Move 37 l1_think_l2_code, n=6)
  results/eval_out/f2_adaptive_f1b_n6_2k.json          (F2 adaptive direct probe, n=6)
  checkpoints/floodgates_dory_k8/floodgates_bench.json
  checkpoints/f1c_lora_r16_s10/grpo_metrics.json       (F1c s10; s20 fallback if present)
  results/f1c_dryrun_metrics.json                      (optional, F1c dry-run)
  results/eval_out/vllm_ood_f1c/he_plus_summary.json   (F1c OOD HE+, vLLM)
  results/eval_out/vllm_ood_f1c/mbpp_plus_summary.json (F1c OOD MBPP+, vLLM)
  results/eval_out/vllm_ood_f1c/f1c_perturb_n12.json   (MaxxBench perturb n=12)

Output: self-contained dark-mode HTML, inline SVG charts, no CDN/matplotlib.
Usage:  python scripts/build_pareto_report.py [--root .] [--out docs/status/MEGAZORD_DASHBOARD.html]
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from datetime import datetime
from pathlib import Path

SOURCES = [
    ("checkpoints/f1b_lora_r16_a100_8k/train_metrics.json", "F1b training"),
    ("results/eval_out/f1b_a100_8k_q18_4k.json", "F1b paired gate"),
    ("results/eval_out/base_l2_q18_4k.json", "Base L2 paired gate"),
    ("results/eval_out/f1c_s10_q18_4k.json", "F1c paired gate"),
    ("results/eval_out/paired_stats.json", "Paired stats (F1b/F1c)"),
    ("results/eval_out/move37_f1b_n6_2k.json", "Move 37 l1_think_l2_code (n=6)"),
    ("results/eval_out/f2_adaptive_f1b_n6_2k.json", "F2 adaptive direct probe (n=6)"),
    ("checkpoints/floodgates_dory_k8/floodgates_bench.json", "Floodgates bench"),
    ("checkpoints/f1c_lora_r16_s10/grpo_metrics.json", "F1c GRPO s10 (L4)"),
    ("checkpoints/f1c_lora_r16_s20/grpo_metrics.json", "F1c GRPO s20 (fallback)"),
    ("results/f1c_dryrun_metrics.json", "F1c dry-run (optional)"),
    ("results/eval_out/vllm_ood_f1c/he_plus_summary.json", "F1c OOD HE+ summary (vLLM)"),
    ("results/eval_out/vllm_ood_f1c/mbpp_plus_summary.json", "F1c OOD MBPP+ summary (vLLM)"),
    ("results/eval_out/vllm_ood_f1c/f1c_perturb_n12.json", "F1c perturb n=12 (MaxxBench)"),
    ("results/eval_out/night1_ablations/f1c_guard16_he_plus_summary.json", "L4 OOD F1c+Guard16 HE+"),
    ("results/eval_out/night1_ablations/f1c_guard16_mbpp_plus_summary.json", "L4 OOD F1c+Guard16 MBPP+"),
    ("results/eval_out/night1_ablations/f1b_f3prompt_he_plus_summary.json", "L4 OOD F1b+F3Prompt HE+"),
    ("results/eval_out/night1_ablations/f3_struct_ood_he_plus_summary.json", "L4 OOD F3-Clean HE+"),
    ("results/eval_out/night1_ablations/f3_struct_ood_mbpp_plus_summary.json", "L4 OOD F3-Clean MBPP+"),
    ("results/eval_out/wave3_fathom_move37/fathom_code_ood_he_plus_summary.json", "Wave 3 Fathom-Code LoRA HE+"),
    ("results/eval_out/wave3_fathom_move37/fathom_code_ood_mbpp_plus_summary.json", "Wave 3 Fathom-Code LoRA MBPP+"),
]
# CU balance 2026-12-16: session dory-vllm-l4 spent 7.38 CU, 0 active sessions.
# Brief-reported: no JSON source on disk records CU. Supersedes 169.26 CU (2026-12-15).
CU_BALANCE = "161.65 CU"
C_F1B, C_BASE, C_ACC, C_BAD, C_WARN = "#38bdf8", "#a78bfa", "#34d399", "#f87171", "#fbbf24"


def load(root: Path, rel: str):
    p = root / rel
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:  # corrupt/partial file must not kill the report
        print(f"[warn] unreadable {rel}: {exc}", file=sys.stderr)
        return None


def esc(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def num(v, nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    try:
        return f"{float(v):,.{nd}f}"
    except (TypeError, ValueError):
        return esc(v)


def pct(v, nd=1):
    return "—" if v is None else f"{100 * float(v):.{nd}f}%"


def delta_pp(a, b):
    return "—" if a is None or b is None else f"{100 * (float(a) - float(b)):+.1f} pp"


def delta_pct(a, b):
    if a is None or b in (None, 0):
        return "—"
    return f"{100 * (float(a) / float(b) - 1):+.1f}%"


def moving_avg(ys, win=5):
    out = []
    for i in range(len(ys)):
        lo, hi = max(0, i - win + 1), i + 1
        out.append(sum(ys[lo:hi]) / (hi - lo))
    return out


# ---------------------------------------------------------------- SVG charts
def _ticks(lo, hi, n=5):
    if hi == lo:
        hi = lo + 1
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def line_chart(series, w=920, h=300, yfmt="{:.2f}", xlabel="step"):
    """series: [(label, color, [(x, y), ...]), ...]"""
    pts = [(x, y) for _, _, p in series for x, y in p if y is not None]
    if not pts:
        return '<p class="muted">No data.</p>'
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    pad = (y1 - y0) * 0.12 or 0.1; y0, y1 = y0 - pad, y1 + pad
    L, R, T, B = 64, 16, 14, 36
    iw, ih = w - L - R, h - T - B
    X = lambda x: L + iw * (0 if x1 == x0 else (x - x0) / (x1 - x0))
    Y = lambda y: T + ih * (1 - (y - y0) / (y1 - y0))
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" style="width:100%;height:auto">']
    for t in _ticks(y0, y1):
        s.append(f'<line x1="{L}" x2="{w-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#263145"/>'
                 f'<text x="{L-6}" y="{Y(t)+4:.1f}" fill="#8fa3bf" font-size="11" text-anchor="end">{yfmt.format(t)}</text>')
    for t in _ticks(float(x0), float(x1)):
        s.append(f'<text x="{X(t):.1f}" y="{h-12}" fill="#8fa3bf" font-size="11" text-anchor="middle">{t:g}</text>')
    s.append(f'<text x="{L+iw/2:.0f}" y="{h-1}" fill="#8fa3bf" font-size="11" text-anchor="middle">{esc(xlabel)}</text>')
    for label, color, p in series:
        clean = [(x, y) for x, y in p if y is not None]
        if not clean:
            continue
        d = " ".join(f"{'M' if i==0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(clean))
        s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
        lx, ly = clean[-1]
        s.append(f'<circle cx="{X(lx):.1f}" cy="{Y(ly):.1f}" r="4" fill="{color}"/>'
                 f'<text x="{X(lx)-4:.1f}" y="{Y(ly)-8:.1f}" fill="{color}" font-size="12" text-anchor="end">{esc(label)} {yfmt.format(ly)}</text>')
    legend = "".join(f'<span style="color:{c}">■</span> {esc(l)} &nbsp;' for l, c, _ in series)
    s.append(f'<text x="{L}" y="{T+4}" fill="#c9d6ea" font-size="12">{legend}</text></svg>')
    return "".join(s)


def bar_chart(groups, w=920, h=300, ymax=None, yfmt="{:.2f}"):
    """groups: [(category, [(label, value, color), ...]), ...]"""
    vals = [v for _, items in groups for _, v, _ in items if v is not None]
    if not vals:
        return '<p class="muted">No data.</p>'
    ymax = ymax if ymax is not None else max(vals) * 1.18 or 1
    L, R, T, B = 64, 16, 22, 40
    iw, ih = w - L - R, h - T - B
    gw = iw / max(1, len(groups))
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" style="width:100%;height:auto">']
    for t in _ticks(0.0, ymax):
        y = T + ih * (1 - t / ymax)
        s.append(f'<line x1="{L}" x2="{w-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#263145"/>'
                 f'<text x="{L-6}" y="{y+4:.1f}" fill="#8fa3bf" font-size="11" text-anchor="end">{yfmt.format(t)}</text>')
    labels = []
    for gi, (cat, items) in enumerate(groups):
        bw = min(44, gw * 0.62 / max(1, len(items)))
        total = bw * len(items) + 6 * (len(items) - 1)
        x = L + gi * gw + (gw - total) / 2
        for li, (lab, v, color) in enumerate(items):
            if v is None:
                continue
            bh = ih * float(v) / ymax
            y = T + ih - bh
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{color}"/>'
                     f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" fill="#e2e8f0" font-size="11" text-anchor="middle">{yfmt.format(float(v))}</text>')
            if lab not in labels:
                labels.append(lab)
            x += bw + 6
        s.append(f'<text x="{L+gi*gw+gw/2:.1f}" y="{h-14}" fill="#c9d6ea" font-size="12" text-anchor="middle">{esc(cat)}</text>')
    legend = " &nbsp; ".join(
        f'<span style="color:{ {lab: col for _, it in groups for lab, v, col in it}.get(l, "#fff")}">■</span> {esc(l)}'
        for l in labels)
    s.append(f'<text x="{L}" y="{T-8}" fill="#c9d6ea" font-size="12">{legend}</text></svg>')
    return "".join(s)


def table(headers, rows, cls=""):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(c if str(c).startswith("<") else f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{esc(cls)}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def badge(text, kind):
    return f'<span class="badge {esc(kind)}">{esc(text)}</span>'


# ------------------------------------------------------------------- sections
def gate_block(title, metric_key, label, fmt, ymax=None):
    """Overall + easy/medium/hard grouped bars + table for one eval metric."""
    cats = [("overall", "overall")] + [(t, t) for t in ("easy", "medium", "hard")]
    groups, rows = [], []
    for cat, key in cats:
        f1 = f1b_by.get(key) if f1b_by else None
        bs = base_by.get(key) if base_by else None
        fv, bv = (f1 or {}).get(metric_key), (bs or {}).get(metric_key)
        groups.append((cat, [("F1b", fv, C_F1B), ("Base L2", bv, C_BASE)]))
        if "pass1" in metric_key:
            d = delta_pp(fv, bv)
        elif "tokens" in metric_key:
            d = delta_pct(fv, bv)
        else:
            d = delta_pp(fv, bv)
        rows.append([cat, fmt(fv), fmt(bv), f"<td class='delta'>{d}</td>"])
    return (f"<h3>{esc(label)}</h3>{bar_chart(groups, yfmt=('{:.0%}' if metric_key in ('pass1','empty_cot_rate') else '{:,.0f}'), ymax=ymax)}"
            + table(["Tier", "F1b", "Base L2", "Δ F1b−Base"], rows))


def _paired_scope(paired, label, scope):
    """paired_stats.json candidate scope dict, or {} when absent."""
    for cand in (paired or {}).get("candidates", []):
        if cand.get("label") == label:
            return (cand.get("scopes") or {}).get(scope, {}) or {}
    return {}


def f2_section(d):
    if not d:
        return ("<h2>F2 — Adaptive Loops</h2><p class='muted'>⏳ Pending — "
                "<code>results/eval_out/f2_adaptive_f1b_n6_2k.json</code> not yet generated. "
                "Section auto-populates when the bench writes it.</p>")
    cfg = d.get("config", {})
    results = d.get("results", {}) if isinstance(d.get("results"), dict) else {}
    ad = results.get("adaptive_l1_l2", {}) if isinstance(results, dict) else {}
    refuted = isinstance(ad, dict) and ad.get("direct_top1_agreement_with_final") == 0.0
    verdict = badge("REFUTED", "bad") if refuted else badge("RECORDED", "warn")
    head = (f"<h2>F2 — Adaptive Loops (direct probe) {verdict}</h2><p class='muted'>Probe={esc(cfg.get('probe'))} · "
            f"conf_thresh={esc(cfg.get('conf_thresh'))} · hard_thresh={esc(cfg.get('hard_thresh'))} · "
            f"n_problems={esc(cfg.get('n_problems'))} · max_new_tokens={esc(cfg.get('max_new_tokens'))} · greedy</p>")
    lm = d.get("layer_math", {}).get("fixed_sublayers_per_token", {})
    if lm:
        head += "<p class='muted'>Fixed sublayers/token: " + ", ".join(f"{esc(k)}={esc(v)}" for k, v in lm.items()) + "</p>"
    if refuted:
        head += ("<p class='muted'>Clean negative: direct top1 agreement 0.0%, L1-exit 0.0%, no speedup. "
                 "Cause: h_loop1 precedes the 16-layer output block, so zero-shot "
                 "<code>lm_head(h_loop1)</code> is misaligned with the final distribution.</p>")
    rows, groups = [], []
    if isinstance(results, dict):
        for mode, r in results.items():
            if not isinstance(r, dict):
                continue
            eff = r.get("effective_layers_per_token", r.get("effective_layers_per_generated_token_excl_prefill"))
            rows.append([mode, num(eff, 2), num(r.get("mean_tokens_per_second", r.get("tokens_per_second")), 2),
                         num(r.get("mean_wall_seconds", r.get("wall_seconds")), 2),
                         pct(r.get("l1_exit_rate")), pct(r.get("l2_rate")), pct(r.get("l4_rate")),
                         num(r.get("direct_top1_agreement_with_final"), 4),
                         num(r.get("mean_probe_top1_prob"), 3)])
            groups.append((str(mode), [("eff layers/tok", eff, C_F1B)]))
    chart = bar_chart(groups, yfmt="{:,.1f}") if groups else ""
    tbl = table(["Mode", "Eff layers/tok", "tok/s", "Wall s (mean)", "L1-exit", "L2", "L4", "Direct top1 agree", "Mean probe top1 prob"], rows) if rows else ""
    return head + chart + tbl


def f1c_gate_section(f1c_doc, base_doc, paired):
    """F1c Dr. GRPO s10 paired gate vs Base L2 (custom_quick n=18, cap 4096)."""
    if not f1c_doc:
        return ("<h2>F1c Paired Gate — Dr. GRPO s10 vs Base L2</h2><p class='muted'>⏳ Pending — "
                "<code>results/eval_out/f1c_s10_q18_4k.json</code> not yet generated.</p>")
    def by(doc, key):
        return (doc.get("by_tier") or {}).get(key, {}) if key != "overall" else (doc.get("overall") or {})
    scopes = ("overall", "easy", "medium", "hard")
    groups_cot, rows = [], []
    for sc in scopes:
        fv = by(f1c_doc, sc); bv = by(base_doc or {}, sc)
        groups_cot.append((sc, [("F1c", fv.get("n_cot_tokens_mean"), C_F1B),
                                ("Base L2", bv.get("n_cot_tokens_mean"), C_BASE)]))
        ps = _paired_scope(paired, "f1c_s10_q18_4k", sc)
        cot = ps.get("cot_tokens", {}); pas = ps.get("pass", {}); wall = ps.get("wall_s", {})
        ci = cot.get("mean_delta_ci95") or []
        ci_s = f"[{num(ci[0],1)}, {num(ci[1],1)}]" if len(ci) == 2 else "—"
        sign_p = (cot.get("sign_test") or {}).get("p_value")
        rows.append([sc, f"{num(fv.get('pass1'),2)} vs {num(bv.get('pass1'),2)}",
                     (f"{num(bv.get('n_cot_tokens_mean'),1)} → {num(fv.get('n_cot_tokens_mean'),1)} "
                      f"({delta_pct(fv.get('n_cot_tokens_mean'), bv.get('n_cot_tokens_mean'))}; CI {ci_s}; sign p={num(sign_p,3)})"),
                     (f"{num(bv.get('n_total_tokens_mean'),1)} → {num(fv.get('n_total_tokens_mean'),1)} "
                      f"({delta_pct(fv.get('n_total_tokens_mean'), bv.get('n_total_tokens_mean'))})"),
                     f"{pct(bv.get('empty_cot_rate'))} → {pct(fv.get('empty_cot_rate'))}",
                     f"{num(wall.get('speedup'),2)}×" if wall.get("speedup") is not None else "—",
                     num(pas.get("mcnemar_p_value"), 3)])
    smp = f1c_doc.get("sampling") or {}
    head = (f"<h2>F1c Paired Gate — Dr. GRPO s10 vs Base L2 {badge('APPROVED / KEEP', 'ok')}</h2>"
            f"<p class='muted'>custom_quick n=18 · cap={esc(f1c_doc.get('max_new_tokens'))} · L2 · "
            f"T={esc(smp.get('temperature'))} · top_p={esc(smp.get('top_p'))} · seed={esc(smp.get('seed'))} · "
            f"wall={num(f1c_doc.get('wall_s'),1)}s · {num(f1c_doc.get('tokens_per_s'),1)} tok/s. "
            f"pass@1 identical (18/18 concordant, McNemar p=1.000); easy tier collapses to spontaneous "
            f"no-think (empty-CoT 100%, CoT −100%) with no pass loss. Same 4,096-cap censoring caveat as §2.</p>")
    return (head + "<h3>Mean CoT tokens — F1c vs Base L2</h3>"
            + bar_chart(groups_cot, yfmt="{:,.0f}")
            + table(["Scope", "pass@1 F1c vs Base", "CoT mean Base→F1c (Δ; 95% CI; sign p)",
                     "Total mean Base→F1c (Δ)", "Empty-CoT Base→F1c", "Wall speedup", "McNemar p"], rows))


# OOD vLLM gate constants from docs/status/OOD_AUTOPSY_F1C_2026-12-16.md:
# Base = F0 Base L2 gate rows (results/results.jsonl lines 9-10); subgroups recomputed
# from vllm_ood_f1c/*.jsonl with empty_cot == (n_cot_tokens == 0). Overall F1c rows are
# read live from the *_summary.json files so the dashboard stays truthful if they change.
OOD_BASE = {
    "HE+": {"pass1": 0.902439, "cot_mean": 5315.61, "total_mean": 5465.604},
    "MBPP+": {"pass1": 0.785714, "cot_mean": 4150.048, "total_mean": 4215.987},
}
OOD_GROUPS = {  # (label, n, pass1) thinking / empty-CoT, per autopsy §2
    "HE+": {"thinking": (86, 0.930233), "empty": (78, 0.782051), "fail_split": "17/23 (73.9%)", "fisher": "0.0072"},
    "MBPP+": {"thinking": (194, 0.840206), "empty": (184, 0.597826), "fail_split": "74/105 (70.5%)", "fisher": "1.7e-7"},
}


def _ood_row(doc):
    if not doc:
        return None
    benches = doc.get("benchmarks") or {}
    if benches:
        return next(iter(benches.values()))
    return doc.get("pareto") and next(iter(doc["pareto"].values())) or None


def ood_section(he_doc, mbpp_doc, perturb):
    he, mbpp = _ood_row(he_doc), _ood_row(mbpp_doc)
    if not he and not mbpp:
        return ("<h2>OOD vLLM &amp; Premature-Nothink Autopsy</h2><p class='muted'>⏳ Pending — "
                "<code>results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json</code> "
                "not yet generated. Section auto-populates when the OOD eval writes them.</p>")
    rows, groups = [], []
    for bench, f1c in (("HE+", he), ("MBPP+", mbpp)):
        if not f1c:
            rows.append([bench, "missing summary", "—", "—", "—", "—", "—", "—", "—"])
            continue
        base = OOD_BASE[bench]
        speedup = f"{base['total_mean'] / f1c['total_mean']:.2f}×" if f1c.get("total_mean") else "—"
        items = [("Base L2", base["pass1"], C_BASE),
                 ("F1c Overall", f1c.get("pass1"), C_F1B),
                 ("F1c Thinking", OOD_GROUPS[bench]["thinking"][1], C_ACC),
                 ("F1c Empty-CoT", OOD_GROUPS[bench]["empty"][1], C_BAD)]
        groups.append((bench, items))
        rows.append([bench, "Base L2 (gate)", OOD_GROUPS[bench]["thinking"][0] + OOD_GROUPS[bench]["empty"][0],
                     pct(base["pass1"], 2), num(base["cot_mean"], 1), num(base["total_mean"], 1), "—", "N/A", "N/A"])
        rows.append([bench, "F1c s10 merged (overall)", f1c.get("n"),
                     pct(f1c.get("pass1"), 2), f"{num(f1c.get('cot_mean'), 1)} ({delta_pct(f1c.get('cot_mean'), base['cot_mean'])})",
                     f"{num(f1c.get('total_mean'), 1)} ({delta_pct(f1c.get('total_mean'), base['total_mean'])} · {speedup})",
                     delta_pp(f1c.get("pass1"), base["pass1"]), pct(f1c.get("empty_cot_rate")), num(f1c.get("tok_per_s"), 1)])
        for label, key in (("F1c thinking", "thinking"), ("F1c empty-CoT (nothink)", "empty")):
            n, p1 = OOD_GROUPS[bench][key]
            rows.append([bench, f"{label} — fails {OOD_GROUPS[bench]['fail_split']}; Fisher p={OOD_GROUPS[bench]['fisher']}",
                         n, pct(p1, 2), "0" if key == "empty" else "—", "—", delta_pp(p1, base["pass1"]), "—", "—"])
    head = (f"<h2>OOD vLLM &amp; Premature-Nothink Autopsy {badge('CONDITIONAL / OVER-COMPRESSED', 'warn')}</h2>"
            "<p class='muted'>F1c <code>s10</code> merged, L2, vLLM, official sampling T=1.0 · top_p=0.95 · seed=42 · cap 16,000. "
            "Base = F0 Base L2 gate rows. Massive 4.5–4.9× total-token compression and the thinking subgroup beats Base, "
            "but <code>len_alpha=0.3</code> triggered premature <code>nothink</code>; needs F1b OOD ablation / "
            "F1c-v2 <code>len_alpha=0.1</code> or inference-time <code>&lt;/think&gt;</code> guard. "
            "Source: <code>docs/status/OOD_AUTOPSY_F1C_2026-12-16.md</code>.</p>")
    chart = ("<h3>pass@1 — Base L2 vs F1c Overall vs Thinking vs Empty-CoT</h3>"
             + bar_chart(groups, yfmt="{:.0%}", ymax=1.0))
    tbl = table(["Bench", "Model / group", "n", "pass@1", "CoT mean", "Total mean", "Δpass vs Base", "empty_cot", "tok/s"], rows)
    pert = ""
    if perturb:
        orig, pertub = perturb.get("original", {}), perturb.get("perturbed", {})
        pert = (f"<h3>Anti-Benchmaxxing — MaxxBench Perturb (n=12, cap 8192)</h3>"
                f"<p class='muted'>Contamination audit: 0 exact / 0 13-grams / 0/17 entry points "
                f"(<code>CONTAMINATION_AUDIT_2026-12-16.md</code>). Perturb pass@1 {num(orig.get('pass1'), 4)} → "
                f"{num(pertub.get('pass1'), 4)} (Δ={num(perturb.get('delta_pass1'), 4)}), "
                f"total_mean_ratio={num(perturb.get('total_mean_ratio'), 4)}; caveat: truncation-dominated / low-power "
                f"(trunc {pct(orig.get('trunc_rate'))} → {pct(pertub.get('trunc_rate'))}).</p>"
                + table(["Arm", "pass@1", "CoT mean", "Total mean", "Trunc", "Empty-CoT"],
                        [["Original", pct(orig.get("pass1"), 2), num(orig.get("cot_mean"), 1), num(orig.get("total_mean"), 1),
                          pct(orig.get("trunc_rate")), pct(orig.get("empty_cot_rate"))],
                         ["Perturbed", pct(pertub.get("pass1"), 2), num(pertub.get("cot_mean"), 1), num(pertub.get("total_mean"), 1),
                          pct(pertub.get("trunc_rate")), pct(pertub.get("empty_cot_rate"))]]))
    pending = ("<p class='muted'><b>PENDING:</b> <code>custom_quick</code> (126 uncensored) and Move 37 OOD (n=9) — "
               "Colab reclaimed <code>dory-vllm-l4</code> before completion.</p>")
    return head + chart + tbl + pert + pending


ABLATION_ARMS = [
    ("F1c + Think-Guard 16", "f1c_guard16", "STRICT PARETO DOMINANCE", "ok",
     "Beats Base L2 pass@1 on both benches at a fraction of the total tokens."),
    ("F1b + F3-Prompt", "f1b_f3prompt", "COMPRESSED (HE+ only)", "warn",
     "F3 prompting on F1b compresses HE+ heavily; MBPP+ was not evaluated."),
    ("F3-Structural-Clean", "f3_struct", "REFUTED accuracy recovery", "bad",
     "Cleaner structural data does not recover accuracy; it only shortens traces."),
    ("Fathom-Code LoRA", "fathom", "COMPRESSED (accuracy trade-off)", "warn",
     "Fathom-Code r16 LoRA cuts total tokens ~15.5× (HE+) / ~16.4× (MBPP+) versus Base L2 at lower pass@1."),
]


def ood_ablation_section(ablation):
    """L4 OOD ablation arms, values read live from the Night1 summary JSONs.

    ablation: {arm_key: {"HE+": doc | None, "MBPP+": doc | None}}.
    """
    if not any(d for docs in ablation.values() for d in docs.values()):
        return ("<h2>L4 OOD Ablation Arms</h2><p class='muted'>⏳ Pending — "
                "Night1 summary JSONs not found under <code>results/eval_out/night1_ablations/</code>.</p>")
    colors = {"f1c_guard16": C_ACC, "f1b_f3prompt": C_WARN, "f3_struct": C_BAD, "fathom": "#fb923c"}
    rows = []
    pass_items = {b: [("Base L2", OOD_BASE[b]["pass1"], C_BASE)] for b in ("HE+", "MBPP+")}
    tok_items = {b: [("Base L2", OOD_BASE[b]["total_mean"], C_BASE)] for b in ("HE+", "MBPP+")}
    for label, key, verdict, kind, why in ABLATION_ARMS:
        docs = ablation.get(key, {})
        color = colors[key]
        seen = 0
        for bench in ("HE+", "MBPP+"):
            doc = docs.get(bench)
            base = OOD_BASE[bench]
            if not doc or doc.get("pass1") is None or doc.get("total_mean") is None:
                continue
            seen += 1
            speedup = f"{base['total_mean'] / doc['total_mean']:.2f}×"
            rows.append([
                label if seen == 1 else "",
                bench, doc.get("n", "—"),
                pct(doc.get("pass1"), 2),
                delta_pp(doc.get("pass1"), base["pass1"]),
                num(doc.get("cot_mean"), 1),
                f"{num(doc.get('total_mean'), 1)} ({speedup})",
                pct(doc.get("empty_cot_rate")),
                badge(verdict, kind) if seen == 1 else "",
            ])
            pass_items[bench].append((label, doc["pass1"], color))
            tok_items[bench].append((label, doc["total_mean"], color))
        if seen == 0:
            rows.append([label, "no summary JSON", "—", "—", "—", "—", "—", "—", badge("PENDING", "warn")])
    head = ("<h2>L4 OOD Ablation Arms "
            + badge("F1c+Guard16 Pareto-dominant", "ok") + " "
            + badge("F3-Clean refuted", "bad") + "</h2>"
            "<p class='muted'>L2, vLLM, T=1.0 · top_p=0.95 · seed=42 · cap 16,000, HumanEval+ (n=164) and MBPP+ (n=378). "
            "Base = F0 Base L2 gate rows. Every number is read at build time from "
            "<code>results/eval_out/night1_ablations/*_summary.json</code> and "
            "<code>results/eval_out/wave3_fathom_move37/fathom_code_ood_*_summary.json</code>.</p>")
    chart = ("<h3>pass@1 by arm</h3>" + bar_chart([(b, pass_items[b]) for b in pass_items], yfmt="{:.0%}", ymax=1.0)
             + "<h3>Mean total tokens by arm</h3>"
             + bar_chart([(b, tok_items[b]) for b in tok_items], yfmt="{:,.0f}"))
    tbl = table(["Arm", "Bench", "n", "pass@1", "Δ vs Base", "CoT mean", "Total mean (speedup)",
                 "empty-CoT", "Verdict"], rows)
    rationale = "".join(f"<p class='muted'><b>{esc(label)}</b> ({esc(verdict)}): {esc(why)}</p>"
                        for label, _k, verdict, _kind, why in ABLATION_ARMS)
    return head + chart + tbl + rationale


def move37_section(d):
    if not d:
        return ("<h2>Move 37 — l1_think_l2_code on F1b</h2><p class='muted'>⏳ Pending — "
                "<code>results/eval_out/move37_f1b_n6_2k.json</code> not yet generated.</p>")
    cfg = d.get("config", {})
    results = d.get("results", {}) if isinstance(d.get("results"), dict) else {}
    l2 = results.get("l2", {}) or {}; mv = results.get("l1_think_l2_code", {}) or {}
    def ratio(a, b):
        return f"{float(a)/float(b):.2f}×" if a is not None and b not in (None, 0) else "—"
    head = (f"<h2>Move 37 — l1_think_l2_code on F1b {badge('KEEP*', 'ok')}</h2>"
            f"<p class='muted'>n={esc(cfg.get('n_problems'))} built-in prompts · cap={esc(cfg.get('max_new_tokens'))} · "
            f"greedy (T={esc(cfg.get('temperature'))}) · speedup verified on disk; OOD sandbox pass@1 still pending. "
            f"*KEEP* is conditional on that pending gate.</p>")
    groups = [("effective layers/tok", [("L2", l2.get("effective_layers_per_token"), C_BASE),
                                       ("l1_think_l2_code", mv.get("effective_layers_per_token"), C_F1B)]),
              ("decode tok/s", [("L2", l2.get("mean_tokens_per_second"), C_BASE),
                                ("l1_think_l2_code", mv.get("mean_tokens_per_second"), C_F1B)]),
              ("wall s", [("L2", l2.get("mean_wall_seconds"), C_BASE),
                          ("l1_think_l2_code", mv.get("mean_wall_seconds"), C_F1B)])]
    rows = [["L2 (baseline)", num(l2.get("effective_layers_per_token"), 2), pct(l2.get("l1_exit_rate")),
             num(l2.get("mean_tokens_per_second"), 2), num(l2.get("mean_wall_seconds"), 2)],
            ["l1_think_l2_code", num(mv.get("effective_layers_per_token"), 2), pct(mv.get("l1_exit_rate")),
             num(mv.get("mean_tokens_per_second"), 2), num(mv.get("mean_wall_seconds"), 2)],
            ["Δ l1_think_l2_code − L2", delta_pct(mv.get("effective_layers_per_token"), l2.get("effective_layers_per_token")),
             "—", ratio(mv.get("mean_tokens_per_second"), l2.get("mean_tokens_per_second")) + " decode speedup",
             f"{ratio(l2.get('mean_wall_seconds'), mv.get('mean_wall_seconds'))} wall speedup"]]
    return (head + bar_chart(groups, yfmt="{:,.1f}")
            + table(["Mode", "Eff layers/tok", "L1-exit", "Decode tok/s", "Wall s (mean)"], rows))


def f1c_section(d, dry=None):
    if not d:
        return ("<h2>F1c — GRPO Length-RL</h2><p class='muted'>⏳ Pending — "
                "<code>checkpoints/f1c_lora_r16_s10/grpo_metrics.json</code> (fallback s20) "
                "not yet generated. Section auto-populates when training writes it.</p>")
    steps = [s for s in d.get("steps", []) if s.get("skipped") is not True]
    summ = d.get("summary", {})
    kls = [s.get("kl_mean") for s in steps if s.get("kl_mean") is not None]
    kl_rng = f"{min(kls):.5f}–{max(kls):.5f}" if kls else "—"
    hw = (d.get("hardware") or {}).get("gpu", "L4")
    head = (f"<h2>F1c — GRPO Length-RL (Dr. GRPO, {esc(hw)})</h2><p class='muted'>"
            f"Optimizer steps={esc(summ.get('optimizer_steps'))} · rollouts={esc(summ.get('rollouts_generated'))} · "
            f"first→last pass_rate={num(summ.get('first_pass_rate'),4)}→{num(summ.get('last_pass_rate'),4)} · "
            f"mean passing tokens={num(summ.get('first_mean_passing_tokens'),0)}→{num(summ.get('last_mean_passing_tokens'),0)} · "
            f"KL mean range={kl_rng} · skipped zero-variance={esc(summ.get('skipped_groups_zero_variance'))} · "
            f"skipped too-long={esc(summ.get('skipped_rollouts_too_long'))} · "
            f"elapsed={num(summ.get('elapsed_s'),1)}s · peak VRAM={num(summ.get('peak_vram_gb'),2)} GB</p>")
    if dry:
        ds = dry.get("summary", {})
        head += (f"<p class='muted'>Dry-run (<code>results/f1c_dryrun_metrics.json</code>): "
                 f"{esc(ds.get('optimizer_steps'))} steps · rollouts={esc(ds.get('rollouts_generated'))} · "
                 f"peak VRAM={num(ds.get('peak_vram_gb'),2)} GB</p>")
    if not steps:
        return head + "<p class='muted'>No trained steps logged yet.</p>"
    xs = [s.get("step", i + 1) for i, s in enumerate(steps)]
    charts = ""
    charts += "<h3>Mean reward / pass rate</h3>" + line_chart([
        ("reward", C_F1B, [(x, s.get("mean_reward")) for x, s in zip(xs, steps)]),
        ("pass_rate", C_ACC, [(x, s.get("pass_rate")) for x, s in zip(xs, steps)]),
    ], yfmt="{:.3f}", xlabel="optimizer step")
    charts += "<h3>KL mean (kl_beta=0.04)</h3>" + line_chart([
        ("KL mean", C_WARN, [(x, s.get("kl_mean")) for x, s in zip(xs, steps)]),
    ], yfmt="{:.5f}", xlabel="optimizer step")
    charts += "<h3>Mean passing tokens (length pressure)</h3>" + line_chart([
        ("passing tok", C_WARN, [(x, s.get("mean_passing_tokens")) for x, s in zip(xs, steps)]),
        ("all tok", C_BASE, [(x, s.get("mean_total_tokens")) for x, s in zip(xs, steps)]),
    ], yfmt="{:,.0f}", xlabel="optimizer step")
    rows = [[s.get("step"), esc(s.get("task_id")), num(s.get("pass_rate"), 3), num(s.get("mean_reward"), 3),
             num(s.get("mean_passing_tokens"), 0), num(s.get("loss"), 4), num(s.get("kl_mean"), 5)]
            for s in steps]
    return head + charts + table(["Step", "Task", "Pass rate", "Mean reward", "Passing tok", "Loss", "KL mean"], rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve()
    ap.add_argument("--root", type=Path, default=here.parent.parent)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    root = args.root.resolve()
    out = (args.out or (root / "docs/status/MEGAZORD_DASHBOARD.html")).resolve()

    data = {rel: load(root, rel) for rel, _ in SOURCES}
    train = data["checkpoints/f1b_lora_r16_a100_8k/train_metrics.json"] or {}
    global f1b_by, base_by
    f1b_doc = data["results/eval_out/f1b_a100_8k_q18_4k.json"] or {}
    base_doc = data["results/eval_out/base_l2_q18_4k.json"] or {}
    def _by(doc):
        d = dict(doc.get("by_tier", {}))
        d["overall"] = doc.get("overall", {})
        return d
    f1b_by, base_by = _by(f1b_doc), _by(base_doc)
    f1b, base = f1b_by["overall"], base_by["overall"]
    flood = data["checkpoints/floodgates_dory_k8/floodgates_bench.json"] or {}
    fagg = flood.get("aggregate", {})
    f1c_doc = data["results/eval_out/f1c_s10_q18_4k.json"] or {}
    paired = data["results/eval_out/paired_stats.json"] or {}
    move37 = data["results/eval_out/move37_f1b_n6_2k.json"] or {}
    move37_res = move37.get("results", {}) if isinstance(move37.get("results"), dict) else {}
    mv_l2 = move37_res.get("l2", {}) or {}
    mv_m37 = move37_res.get("l1_think_l2_code", {}) or {}
    f2 = data["results/eval_out/f2_adaptive_f1b_n6_2k.json"]
    f2_res = (f2 or {}).get("results", {}) if isinstance((f2 or {}).get("results"), dict) else {}
    f2_ad = f2_res.get("adaptive_l1_l2", {}) or {}
    f2_l2 = f2_res.get("l2", {}) or {}
    # F1c: s10 is the completed L4 run; s20 only if it ever appears.
    f1c = (data["checkpoints/f1c_lora_r16_s10/grpo_metrics.json"]
           or data["checkpoints/f1c_lora_r16_s20/grpo_metrics.json"])
    f1c_dry = data["results/f1c_dryrun_metrics.json"]
    ood_he = data["results/eval_out/vllm_ood_f1c/he_plus_summary.json"]
    ood_mbpp = data["results/eval_out/vllm_ood_f1c/mbpp_plus_summary.json"]
    ood_perturb = data["results/eval_out/vllm_ood_f1c/f1c_perturb_n12.json"]
    ood_he_row, ood_mbpp_row = _ood_row(ood_he), _ood_row(ood_mbpp)
    ablation = {
        "f1c_guard16": {
            "HE+": data["results/eval_out/night1_ablations/f1c_guard16_he_plus_summary.json"],
            "MBPP+": data["results/eval_out/night1_ablations/f1c_guard16_mbpp_plus_summary.json"],
        },
        "f1b_f3prompt": {
            "HE+": data["results/eval_out/night1_ablations/f1b_f3prompt_he_plus_summary.json"],
        },
        "f3_struct": {
            "HE+": data["results/eval_out/night1_ablations/f3_struct_ood_he_plus_summary.json"],
            "MBPP+": data["results/eval_out/night1_ablations/f3_struct_ood_mbpp_plus_summary.json"],
        },
        "fathom": {
            "HE+": data["results/eval_out/wave3_fathom_move37/fathom_code_ood_he_plus_summary.json"],
            "MBPP+": data["results/eval_out/wave3_fathom_move37/fathom_code_ood_mbpp_plus_summary.json"],
        },
    }
    f1c_summ = (f1c or {}).get("summary", {})
    f1c_steps_n = len([s for s in (f1c or {}).get("steps", []) if s.get("skipped") is not True])
    f1c_kls = [s.get("kl_mean") for s in (f1c or {}).get("steps", []) if s.get("kl_mean") is not None]

    steps = train.get("steps", [])
    losses = [(s.get("step", i + 1), s.get("loss")) for i, s in enumerate(steps)]
    tsumm = train.get("summary", {})
    gpu = (train.get("hardware") or {}).get("gpu", "A100-40GB")
    have_gate = bool(f1b_doc and base_doc)
    trunc = f1b.get("truncation_rate")
    f1b_over, base_over = f1b, base

    # ---- KPI cards (real numbers only; missing -> em dash) ----
    def card(label, value, sub):
        return f'<div class="card"><div class="k">{esc(label)}</div><div class="v">{value}</div><div class="s">{esc(sub)}</div></div>'

    cards = "".join([
        card("F1b loss first → last", f"{num(tsumm.get('first_loss'),3)} → {num(tsumm.get('last_loss'),3)}",
             f"{tsumm.get('optimizer_steps','—')} steps · {esc(gpu)} · 8K"),
        card("Paired pass@1 (n=18, 4K cap)", f"{num(f1b_over.get('pass1'),2)} vs {num(base_over.get('pass1'),2)}",
             f"Δ {delta_pp(f1b_over.get('pass1'), base_over.get('pass1'))} · censored, see caveat"),
        card("Mean CoT tokens", f"{num(f1b_over.get('n_cot_tokens_mean'),0)} vs {num(base_over.get('n_cot_tokens_mean'),0)}",
             f"Δ {delta_pct(f1b_over.get('n_cot_tokens_mean'), base_over.get('n_cot_tokens_mean'))} (F1b vs Base)"),
        card("Wall-clock eval", f"{num(f1b_doc.get('wall_s'),0)}s vs {num(base_doc.get('wall_s'),0)}s",
             f"tokens/s {num(f1b_doc.get('tokens_per_s'),1)} vs {num(base_doc.get('tokens_per_s'),1)}"),
        card("Spontaneous no-think (easy)", pct((f1b_by.get('easy') or {}).get('empty_cot_rate')) + " vs " +
             pct((base_by.get('easy') or {}).get('empty_cot_rate')),
             "empty-CoT rate, easy tier (n=6)"),
        card("Floodgates speedup", f"{num(fagg.get('speedup_decode_vs_baseline'),2)}×",
             f"accept={pct(fagg.get('acceptance_rate'))} · REJECTED"),
        card("F1c gate CoT (easy, n=6)",
             f"{num((f1c_doc.get('by_tier') or {}).get('easy', {}).get('n_cot_tokens_mean'),0)} "
             f"vs {num((base_doc.get('by_tier') or {}).get('easy', {}).get('n_cot_tokens_mean'),0)}",
             "F1c vs Base L2 · pass@1 identical 0.3889 overall · APPROVED/KEEP"),
        card("Move 37 eff layers/tok",
             f"{num(mv_l2.get('effective_layers_per_token'),2)} → {num(mv_m37.get('effective_layers_per_token'),2)}",
             f"Δ {delta_pct(mv_m37.get('effective_layers_per_token'), mv_l2.get('effective_layers_per_token'))} · "
             f"L1-exit {pct(mv_m37.get('l1_exit_rate'))} · KEEP*"),
        card("F2 direct probe agreement",
             pct(f2_ad.get("direct_top1_agreement_with_final")) if f2_ad else "—",
             f"mean probe top1 prob {num(f2_ad.get('mean_probe_top1_prob'),3)} · REFUTED"
             if f2_ad else "f2_adaptive_f1b_n6_2k.json missing"),
        card("Colab CU balance", CU_BALANCE, "2026-12-16 · dory-vllm-l4 spent 7.38 CU · 0 active sessions"),
        card("F1c OOD HE+ pass@1 (vLLM)",
             f"{num(ood_he_row.get('pass1'), 4) if ood_he_row else '—'}",
             (f"Base {num(OOD_BASE['HE+']['pass1'], 4)} · Δ {delta_pp(ood_he_row.get('pass1'), OOD_BASE['HE+']['pass1'])} · "
              f"total {num(ood_he_row.get('total_mean'), 0)} tok · CONDITIONAL") if ood_he_row else "he_plus_summary.json missing"),
    ])

    loss_chart = (line_chart([("loss", C_F1B, losses),
                              ("loss MA5", C_WARN, [(x, y) for (x, _), y in zip(losses, moving_avg([y for _, y in losses]))])],
                             yfmt="{:.3f}", xlabel="optimizer step")
                  if losses else "<p class='muted'>Training metrics not found.</p>")
    loss_meta = (f"Epochs={esc((train.get('training') or {}).get('epochs'))} · lr={esc((train.get('training') or {}).get('lr'))} · "
                 f"max_seq_len={esc((train.get('training') or {}).get('max_seq_len'))} · "
                 f"tokens seen={num(tsumm.get('tokens_seen'),0)} · peak VRAM={num(tsumm.get('peak_vram_gb'),1)} GB · "
                 f"{num(tsumm.get('tokens_per_s'),1)} tok/s · elapsed={num(tsumm.get('elapsed_s'),0)}s")

    gate_html = ""
    if have_gate:
        gate_html = (
            gate_block("pass", "pass1", "Pass@1 — overall + easy / medium / hard", pct, ymax=1.0)
            + gate_block("cot", "n_cot_tokens_mean", "Mean CoT tokens", lambda v: num(v, 0))
            + gate_block("nothink", "empty_cot_rate", "Spontaneous no-think rate (empty-CoT)", pct, ymax=1.0)
            + "<h3>Wall-clock &amp; truncation</h3>"
            + bar_chart([("wall_s", [("F1b", f1b_doc.get("wall_s"), C_F1B), ("Base L2", base_doc.get("wall_s"), C_BASE)]),
                         ("truncation", [("F1b", trunc, C_BAD), ("Base L2", base.get("truncation_rate"), C_BAD)])], yfmt="{:,.0f}")
            + table(["Field", "F1b", "Base L2", "Δ"],
                    [["pass@1 overall", pct(f1b_over.get("pass1"), 2), pct(base_over.get("pass1"), 2), delta_pp(f1b_over.get("pass1"), base_over.get("pass1"))],
                     ["CoT mean", num(f1b_over.get("n_cot_tokens_mean"), 0), num(base_over.get("n_cot_tokens_mean"), 0),
                      delta_pct(f1b_over.get("n_cot_tokens_mean"), base_over.get("n_cot_tokens_mean"))],
                     ["Total mean", num(f1b_over.get("n_total_tokens_mean"), 0), num(base_over.get("n_total_tokens_mean"), 0),
                      delta_pct(f1b_over.get("n_total_tokens_mean"), base_over.get("n_total_tokens_mean"))],
                     ["wall_s", num(f1b_doc.get("wall_s"), 1), num(base_doc.get("wall_s"), 1),
                      delta_pct(f1b_doc.get("wall_s"), base_doc.get("wall_s"))],
                     ["tokens/s", num(f1b_doc.get("tokens_per_s"), 1), num(base_doc.get("tokens_per_s"), 1), "—"],
                     ["truncation", pct(trunc), pct(base_over.get("truncation_rate")), delta_pp(trunc, base_over.get("truncation_rate"))],
                     ["empty-CoT (overall)", pct(f1b_over.get("empty_cot_rate")), pct(base_over.get("empty_cot_rate")),
                      delta_pp(f1b_over.get("empty_cot_rate"), base_over.get("empty_cot_rate"))]]))
    else:
        gate_html = "<p class='muted'>Paired-gate JSONs not found — section will appear when both evals exist.</p>"

    flood_rows = [[r.get("prompt_idx"), num(r.get("baseline_wall_s"), 1), num(r.get("floodgates_wall_s"), 1),
                   num(r.get("speedup_decode_vs_baseline"), 3), pct(r.get("acceptance_rate")), num(r.get("accepted_per_verify"), 3)]
                  for r in flood.get("rows", [])]
    flood_chart = (bar_chart([("speedup ×", [("Floodgates", fagg.get("speedup_decode_vs_baseline"), C_BAD)])], yfmt="{:.2f}")
                   if fagg else "")

    ledger_rows = [
        ["F0 — Dory L1", "LCB quick 0.455 · custom_v3 0.849", "REJECT as base (kept as reference)", badge("REFERENCE", "warn"),
         "RESULTADOS_F0.md §2; E1_E4_ZERO_CU §E1.2"],
        ["F0 — Dory L2", "LCB quick 0.535 · custom_v3 0.913", "Best pass@1 at fixed token budget; control ativo", badge("KEEP · BASE", "ok"),
         "RESULTADOS_F0.md §2 (McNemar L2>L1 p≈0.002)"],
        ["F0 — Dory L4", "LCB quick 0.510 · custom_v3 0.913", "+0.0 pp vs L2 for ~1.8× latency — no gain", badge("NO-GAIN", "warn"),
         "RESULTADOS_F0.md §2; E1_E4 §E1.3"],
        ["L4 Self-Spec (theory)", "~90.5% seq agreement claimed at a≈0.9", "Headline theory only — NOT measured on disk; Floodgates bench below is the measured test", badge("CLAIMED", "warn"),
         "scripts/floodgates_dory_drafter.py:49 (theory, a=0.9)"],
        ["Floodgates K=8 (measured)",
         (f"speedup {num(fagg.get('speedup_decode_vs_baseline'),2)}× · accept {pct(fagg.get('acceptance_rate'))} · "
          f"accepted/verify {num(fagg.get('accepted_per_verify'),2)} (n={fagg.get('problems','—')})"),
         "Slower than baseline L2 verify — drafting cost not repaid", badge("REJECTED", "bad"),
         "checkpoints/floodgates_dory_k8/floodgates_bench.json"],
        ["F1b SFT LoRA r16 · A100 8K",
         (f"loss {num(tsumm.get('first_loss'),3)}→{num(tsumm.get('last_loss'),3)} · 80 steps · "
          f"CoT Δ {delta_pct(f1b_over.get('n_cot_tokens_mean'), base_over.get('n_cot_tokens_mean'))} @ Δpass@1 "
          f"{delta_pp(f1b_over.get('pass1'), base_over.get('pass1'))} (4K gate, censored)"),
         "Compression on easy tier without pass@1 loss in paired gate; final verdict needs 126-problem / 81,920-token gate",
         badge("APPROVED*", "ok"), "train_metrics.json + paired eval_out/*.json"],
        ["F2 Adaptive Loops (direct probe, conf=0.85, n=6)",
         (f"direct top1 agreement {pct(f2_ad.get('direct_top1_agreement_with_final'))} · "
          f"mean probe top1 prob {num(f2_ad.get('mean_probe_top1_prob'),3)} (L2 row {num(f2_l2.get('mean_probe_top1_prob'),3)}) · "
          f"L1-exit {pct(f2_ad.get('l1_exit_rate'))} · decode {num(f2_l2.get('mean_tokens_per_second'),2)}→"
          f"{num(f2_ad.get('mean_tokens_per_second'),2)} tok/s (1.00×)"
          if f2_ad else "results/eval_out/f2_adaptive_f1b_n6_2k.json not yet generated"),
         "h_loop1 precedes the 16-layer output block, so zero-shot lm_head(h_loop1) is misaligned — clean negative result",
         badge("REFUTED" if f2_ad else "PENDING", "bad" if f2_ad else "warn"),
         "results/eval_out/f2_adaptive_f1b_n6_2k.json"],
        ["F1c GRPO Length-RL (s10, L4) + paired gate",
         (f"train {f1c_summ.get('optimizer_steps','—')}/{f1c_steps_n} steps · {f1c_summ.get('rollouts_generated','—')} rollouts · "
          f"KL {(min(f1c_kls)):.5f}–{(max(f1c_kls)):.5f} peak {num(f1c_summ.get('peak_vram_gb'),2)} GB · "
          f"gates CoT overall Δ {delta_pct((f1c_doc.get('overall') or {}).get('n_cot_tokens_mean'), base_over.get('n_cot_tokens_mean'))} "
          f"@ Δpass@1 {delta_pp((f1c_doc.get('overall') or {}).get('pass1'), base_over.get('pass1'))} (n=18, 4K)"
          if f1c and f1c_kls else
          (f"gates CoT overall Δ {delta_pct((f1c_doc.get('overall') or {}).get('n_cot_tokens_mean'), base_over.get('n_cot_tokens_mean'))} "
           f"@ Δpass@1 {delta_pp((f1c_doc.get('overall') or {}).get('pass1'), base_over.get('pass1'))} (n=18, 4K)"
           if f1c_doc else "F1c train + gate JSONs not yet generated")),
         "Dr. GRPO on F1b: easy tier CoT −100% (6/6 spontaneous no-think, 23.27× wall) at identical pass@1 (McNemar p=1.000); same 4K censoring caveat",
         badge("APPROVED / KEEP" if f1c_doc else ("DONE" if f1c else "PENDING"), "ok" if (f1c_doc or f1c) else "warn"),
         "checkpoints/f1c_lora_r16_s10/grpo_metrics.json; results/eval_out/f1c_s10_q18_4k.json; paired_stats.json"],
        ["F1c OOD vLLM gate (s10 merged, L2, T=1.0/top_p=0.95)",
         (f"HE+ {pct(ood_he_row.get('pass1'), 2)} (Δ {delta_pp(ood_he_row.get('pass1'), OOD_BASE['HE+']['pass1'])} vs Base) · "
          f"total {num(ood_he_row.get('total_mean'), 0)} tok ({delta_pct(ood_he_row.get('total_mean'), OOD_BASE['HE+']['total_mean'])}) · "
          f"MBPP+ {pct(ood_mbpp_row.get('pass1'), 2)} (Δ {delta_pp(ood_mbpp_row.get('pass1'), OOD_BASE['MBPP+']['pass1'])}) · "
          f"total {num(ood_mbpp_row.get('total_mean'), 0)} tok ({delta_pct(ood_mbpp_row.get('total_mean'), OOD_BASE['MBPP+']['total_mean'])}) · "
          f"empty-CoT {pct(ood_he_row.get('empty_cot_rate'))}/{pct(ood_mbpp_row.get('empty_cot_rate'))} · "
          f"thinking 93.02%/84.02% vs nothink 78.21%/59.78%"
          if (ood_he_row and ood_mbpp_row) else "vllm_ood_f1c summaries not yet generated"),
         "4.5-4.9x compression + thinking subgroup beats Base, but len_alpha=0.3 triggered premature nothink (70-74% of fails in empty-CoT); needs F1b OOD ablation / F1c-v2 len_alpha=0.1 or </think> guard",
         badge("CONDITIONAL / OVER-COMPRESSED" if (ood_he_row and ood_mbpp_row) else "PENDING", "warn"),
         "results/eval_out/vllm_ood_f1c/{he_plus,mbpp_plus}_summary.json; f1c_perturb_n12.json; OOD_AUTOPSY_F1C_2026-12-16.md; CONTAMINATION_AUDIT_2026-12-16.md"],
        ["Move 37 geodesic gate (empirical, L4, on F1b merged)",
         "cos(h_in, h_loop1) = 0.02–0.09 (near-orthogonal)",
         "Naive geodesic exit gate REFUTED — hidden entering loop 1 is ~orthogonal to loop-1 output, so the cosine gate carries no usable signal",
         badge("REFUTED", "bad"), "scripts/f2_spherical_move37_bench.py; empirical Move 37 L4 run stacked on F1b merged"],
        ["Move 37 l1_think_l2_code (on F1b merged, n=6, cap 2048, greedy)",
         (f"eff layers/tok {num(mv_l2.get('effective_layers_per_token'),2)}→{num(mv_m37.get('effective_layers_per_token'),2)} "
          f"({delta_pct(mv_m37.get('effective_layers_per_token'), mv_l2.get('effective_layers_per_token'))}) · "
          f"L1-exit {pct(mv_m37.get('l1_exit_rate'))} · decode {num(mv_l2.get('mean_tokens_per_second'),2)}→"
          f"{num(mv_m37.get('mean_tokens_per_second'),2)} tok/s · wall {num(mv_l2.get('mean_wall_seconds'),2)}→"
          f"{num(mv_m37.get('mean_wall_seconds'),2)}s"
          if mv_m37 else "results/eval_out/move37_f1b_n6_2k.json not yet generated"),
         "Phase-asymmetric routing (L1 in think, L2 in code) speeds decode vs fixed L2 on disk; OOD sandbox pass@1 still pending",
         badge("KEEP*" if mv_m37 else "PENDING", "ok" if mv_m37 else "warn"),
         "results/eval_out/move37_f1b_n6_2k.json; scripts/f2_spherical_move37_bench.py"],
        ["Lossless HF decode opt (lib/dory.py + lib/gen.py)",
         "sliding-window KV cap 1024 + SDPA enable_gqa=True + logits_to_keep=1 · CPU parity ≤1.49e-8 fp32 (0.000e+00 for logits_to_keep=1) — parity brief-reported, no JSON source listed",
         "Lossless decode optimization; code presence verified in lib/dory.py/lib/gen.py",
         badge("KEEP*", "ok"), "lib/dory.py (sliding_window=1024, _HAS_SDPA_ENABLE_GQA); lib/gen.py (logits_to_keep=1)"],
    ]

    src_rows = [[f"<code>{esc(rel)}</code>", esc(label), badge("FOUND" if data[rel] else "MISSING (skipped)", "ok" if data[rel] else "warn")]
                for rel, label in SOURCES]
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    caveat = (f"<div class='caveat'>⚠️ <b>Budget-censored gate — not a capability result.</b> "
              f"n=18, cap 4,096 tokens: truncation {pct(trunc)} in both models (hard 6/6, medium 5/6). "
              f"pass@1 {pct(f1b_over.get('pass1'),2)} vs {pct(base_over.get('pass1'),2)} is therefore censored. "
              f"Publishable numbers require the 126-problem suite at 81,920 tokens + LCB/HE+/MBPP+ (eval_gate), paired.</div>"
              if have_gate else "")

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MEGAZORD Pareto Dashboard — coder-comprimido</title>
<style>
:root{{--bg:#0b1220;--panel:#111a2e;--line:#263145;--txt:#e2e8f0;--mut:#8fa3bf;--acc:#38bdf8}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--txt);font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif}}
main{{max-width:1080px;margin:auto;padding:28px 18px 48px}}h1{{font-size:28px;margin:0 0 4px}}h2{{font-size:21px;margin:34px 0 8px;border-bottom:1px solid var(--line);padding-bottom:6px}}h3{{font-size:16px;margin:22px 0 6px}}
.muted,.s{{color:var(--mut);font-size:13px}}code{{color:#7dd3fc}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}}.k{{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}}.v{{font-size:19px;font-weight:700;margin:4px 0}}
.caveat{{background:#2a2113;border:1px solid #fbbf24;color:#fde68a;border-radius:10px;padding:12px 14px;margin:14px 0}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:8px 0 4px}}
th,td{{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);font-size:13.5px;white-space:nowrap}}th{{color:var(--mut);text-transform:uppercase;font-size:11px;letter-spacing:.04em}}
td.delta{{color:var(--acc);font-weight:600}}
.badge{{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px}} .ok{{background:#14532d;color:#86efac}} .warn{{background:#713f12;color:#fde68a}} .bad{{background:#7f1d1d;color:#fecaca}}
section{{background:transparent}}svg{{background:var(--panel);border:1px solid var(--line);border-radius:10px}}
</style></head><body><main>
<h1>⚡ MEGAZORD Pareto Dashboard</h1>
<p class="muted">coder-comprimido · Dory 1.0 4B · accuracy × tokens × latency · generated {esc(now)} by <code>scripts/build_pareto_report.py</code> (stdlib only, inline SVG, no CDN)</p>
{caveat}
<div class="cards">{cards}</div>

<h2>1 · F1b Training Loss — LoRA r16, A100-40GB, 8K ({esc(tsumm.get('optimizer_steps', len(steps)))} steps)</h2>
<p class="muted">{loss_meta}</p>
{loss_chart}

<h2>2 · Paired Gate — F1b (merged) vs Base L2</h2>
<p class="muted">Identical protocol both JSONs: custom_quick / custom_v4, n=18, max_new_tokens=4096, T=1.0, top_p=0.95, seed=42, n_loops=2, backend hf. “Spontaneous no-think” = empty-CoT rate.</p>
{gate_html}

<h2>3 · Experiment Ledger — Keep / Revert</h2>
{table(["Experiment", "Headline (real numbers)", "Verdict rationale", "Decision", "Source"], ledger_rows)}
{flood_chart}
{table(["Prompt", "Baseline wall s", "Floodgates wall s", "Speedup ×", "Acceptance", "Accepted/verify"], flood_rows) if flood_rows else ""}

<p class="muted">CU balance: {CU_BALANCE} (2026-12-16; session dory-vllm-l4 spent 7.38 CU, 0 active sessions — brief-reported, no JSON source on disk).</p>
{f1c_gate_section(f1c_doc, base_doc, paired)}
{ood_section(ood_he, ood_mbpp, ood_perturb)}
{ood_ablation_section(ablation)}
{move37_section(move37)}
{f2_section(f2)}
{f1c_section(f1c, f1c_dry)}
<p class="muted">Lossless HF decode (lib/dory.py + lib/gen.py): sliding-window KV cap (1024) + SDPA enable_gqa=True + logits_to_keep=1; CPU parity ≤1.49e-8 fp32 (0.000e+00 for logits_to_keep=1), brief-reported.</p>

<h2>Sources</h2>
{table(["Path", "Feeds", "Status"], src_rows)}
<p class="muted">Regenerate: <code>python scripts/build_pareto_report.py</code> · Truncated generations count as failures; medians at the 4,096 cap indicate censoring, not convergence.</p>
</main></body></html>"""

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"[ok] wrote {out} ({out.stat().st_size/1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
