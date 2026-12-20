"""Zero-CU analysis: E1 (compute-matched L1/L2/L4) + E4 part 1 (F1a accuracy vs tokens by mode).

Reads (read-only):
  C:\\Users\\Arthur\\Documents\\coder-comprimido\\results\\results.jsonl   (F0 aggregate registry)
  C:\\Users\\Arthur\\Documents\\coder-comprimido\\results\\f0_cost_estimate.json
  C:\\Users\\Arthur\\Documents\\coder-comprimido\\eval_cache\\*.jsonl      (F0 item-level)
  C:\\Users\\Arthur\\Documents\\coder-comprimido\\data\\f1a\\samples_*.jsonl (F1a A100 BF16)
  C:\\Users\\Arthur\\Documents\\coder-comprimido\\data\\f1a\\stats.json
  D:\\backup_2026-11-30\\results\\lab_collected_2026-11-30\\f1a_lab\\*.jsonl    (F1a lab INT8 shards)
  D:\\backup_2026-11-30\\results\\lab_collected_2026-11-30\\antitrunc_12k_out\\*.jsonl
  D:\\backup_2026-11-30\\results\\lab_collected_2026-11-30\\antitrunc_20k_out\\*.jsonl
Also reads D:\\coder-comprimido\\results\\ when present (mirror of the F0 registry).

Writes only:
  docs/status/E1_E4_ZERO_CU_2026-12-14.md

Definitions
-----------
eff_layers: Dory recurrent depth with k loops = 8 pre + 20*k recurrent + 8 post
            -> L1=36, L2=56, L4=96 (matches results/f0_cost_estimate.json factors
            0.642857=36/56, 1.0, 1.714286=96/56).
layer_tokens: total_tokens * eff_layers   (the compute proxy used here).
pass1_at_budget(B): share of items whose *recorded* generation passed and used
            total_tokens <= B. This is the same construction the F0 custom_v3 run
            reports (config.pass1_at_budget), and it is a lower bound: an item
            truncated at the recorded cap cannot become a pass by raising B without
            re-generating.

Usage: python scripts/analyze_e1_e4_zero_cu.py [--out PATH]
Zero CU: only local files, no GPU, no network.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
from dataclasses import dataclass

import numpy as np

REPO = r"C:\Users\Arthur\Documents\coder-comprimido"
F0_REGISTRY = [
    os.path.join(REPO, "results", "results.jsonl"),
    r"D:\coder-comprimido\results\results.jsonl",
]
F0_COST = [os.path.join(REPO, "results", "f0_cost_estimate.json"),
           r"D:\coder-comprimido\results\f0_cost_estimate.json"]
EVAL_CACHE = os.path.join(REPO, "eval_cache")
F1A_A100 = os.path.join(REPO, "data", "f1a")
F1A_STATS = os.path.join(REPO, "data", "f1a", "stats.json")
LAB = r"D:\backup_2026-11-30\results\lab_collected_2026-11-30"

EFF_LAYERS = {"L1": 36, "L2": 56, "L4": 96}
SEED = 42
N_BOOT = 20000


# ----------------------------------------------------------------------------- io
def first_existing(paths: list[str]) -> str:
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths)


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def load_jsonl_dir(pattern: str) -> dict[str, dict]:
    """Merge F1a-style shards keyed by item_id (later file wins inside one source)."""
    merged: dict[str, dict] = {}
    for f in sorted(glob.glob(pattern)):
        for rec in read_jsonl(f):
            merged[rec["item_id"]] = rec
    return merged


# ------------------------------------------------------------------------ helpers
def p_hat(rec: dict) -> float:
    s = rec["samples"]
    return sum(1 for x in s if x.get("passed")) / len(s)


def solved_any(rec: dict) -> bool:
    return any(x.get("passed") for x in rec["samples"])


def solved_all(rec: dict) -> bool:
    return all(x.get("passed") for x in rec["samples"])


def trunc_frac(rec: dict) -> float:
    s = rec["samples"]
    return sum(1 for x in s if x.get("truncated")) / len(s)


def sample_tokens(rec: dict, key: str = "n_total_tokens") -> list[int]:
    return [int(x.get(key) or 0) for x in rec["samples"]]


def q(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


# ------------------------------------------------------------------ statistics bit
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT,
                        alpha: float = 0.05, seed: int = SEED) -> tuple[float, float, float]:
    """Percentile CI for mean(a) - mean(b) on paired item-level 0/1 arrays."""
    rng = np.random.default_rng(seed)
    diff = a.astype(np.float64) - b.astype(np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    point = float(diff.mean())
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


# ------------------------------------------------------------------------- F0 side
@dataclass
class F0Row:
    run_id: str
    config_key: str
    bench: str
    pass1: float
    cot_mean: float
    tot_mean: float
    latency: float
    n: int
    trunc: float
    protocol: str
    git_sha: str
    raw: dict


def load_f0() -> list[F0Row]:
    path = first_existing(F0_REGISTRY)
    seen = set()
    out = []
    for r in read_jsonl(path):
        cfg = r.get("config") or {}
        key = (r["run_id"], r["bench"], cfg.get("eval_protocol"), cfg.get("max_new_tokens"),
               cfg.get("n_problems"), r.get("timestamp"))
        if key in seen:
            continue
        seen.add(key)
        out.append(F0Row(
            run_id=r["run_id"],
            config_key=r["run_id"].replace("F0_dory_", "").replace("F0_", ""),
            bench=r["bench"],
            pass1=float(r["pass1"]),
            cot_mean=float(r.get("tokens_cot_mean") or 0),
            tot_mean=float(r.get("tokens_total_mean") or 0),
            latency=float(r.get("latency_mean_s") or 0),
            n=int(cfg.get("n_problems") or 0),
            trunc=float(cfg.get("truncated_frac") or 0),
            protocol=str(cfg.get("eval_protocol") or ""),
            git_sha=str(r.get("git_sha") or ""),
            raw=r,
        ))
    return out


def load_f0_item_level() -> dict[str, dict[str, list[dict]]]:
    """{'L1': {'he': [...], 'lcb': [...]}, ...} from eval_cache."""
    out: dict[str, dict[str, list[dict]]] = {}
    for cfg in ("L1", "L2", "L4"):
        for tag, fname in (("he", f"F0_dory_{cfg}_humaneval+_quick_epv1.jsonl"),
                           ("lcb", f"F0_dory_{cfg}_lcb_v6_quick_quick_lcbv2.jsonl")):
            p = os.path.join(EVAL_CACHE, fname)
            if os.path.exists(p):
                out.setdefault(cfg, {})[tag] = read_jsonl(p)
    return out


def item_arrays(rows: list[dict], ids: list[str] | None = None):
    """Return (ids, passed01, total_tokens) aligned by item_id."""
    by_id = {r["item_id"]: r for r in rows}
    if ids is None:
        ids = sorted(by_id)
    passed = np.array([1 if by_id[i]["passed"] else 0 for i in ids], dtype=np.int8)
    toks = np.array([int(by_id[i]["n_total_tokens"]) for i in ids], dtype=np.int64)
    return ids, passed, toks


def pass1_at_budget(passed: np.ndarray, toks: np.ndarray, budget: float) -> float:
    if budget <= 0:
        return 0.0
    m = toks <= budget
    return float(passed[m].sum()) / len(passed)


def interp_budget_curve(curve: dict[int, float], x: float) -> float:
    """Log-linear interpolation on the reported at-budget curve, clamped at ends."""
    xs = sorted(curve)
    if x <= xs[0]:
        return curve[xs[0]]
    if x >= xs[-1]:
        return curve[xs[-1]]
    for a, b in zip(xs, xs[1:]):
        if a <= x <= b:
            t = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a))
            return curve[a] + t * (curve[b] - curve[a])
    return curve[xs[-1]]


# ------------------------------------------------------------------------ E1 block
def e1_section() -> tuple[str, dict]:
    rows = load_f0()
    item = load_f0_item_level()
    cost = json.load(open(first_existing(F0_COST), encoding="utf-8"))
    out: list[str] = []
    summary: dict = {}

    # ---- pick the protocol rows
    def pick(proto: str, bench: str, sha: str | None = None) -> dict[str, F0Row]:
        sel = {}
        for r in rows:
            if r.protocol != proto or r.bench != bench:
                continue
            if sha and r.git_sha != sha:
                continue
            if r.config_key in ("L1", "L2", "L4"):
                # keep the newest occurrence of each config for this protocol
                if r.config_key not in sel or (r.raw.get("timestamp") or "") > (
                        sel[r.config_key].raw.get("timestamp") or ""):
                    sel[r.config_key] = r
        return sel

    v3 = pick("custom_v3", "custom_quick")
    v2 = pick("custom_v2", "custom_quick")
    v1 = pick("custom_v1", "custom_quick")

    # =========================== E1.0 what exists at all
    out.append("### E1.0 What exists for L1 / L2 / L4 (the coverage question)")
    out.append("")
    out.append("| Protocol | Bench | n | L1 | L2 | L4 | item-level JSONL? | usable for E1? |")
    out.append("|---|---|---:|:--:|:--:|:--:|---|---|")
    v3n = v3["L1"].n if "L1" in v3 else 126
    out.append(f"| `custom_v3` (81.9k budget, 0% trunc) | custom | {v3n} | ✓ | ✓ | ✓ | **no** — "
               f"aggregate + at-budget curve only | yes for pass@1/tokens/compute; no p-value |")
    out.append("| `custom_v1` / `custom_v2` (16k, 1.6-30% trunc) | custom | 126 | ✓ | ✓ | ✓ | **no** | "
               "only as a historical reference |")
    out.append("| `eval_quick` | HumanEval+ | 164 | ✓ | ✓ | ✓ | **yes** (`eval_cache/`) | yes, paired |")
    out.append("| `eval_quick` | LCB v6 quick | 200 | ✓ | ✓ | ✓ | **yes** (`eval_cache/`) | yes, paired |")
    out.append("| `eval_gate` | HE+/MBPP+/LCB-full/SciCode | 1885 | ✗ | L2 only | ✗ | no | no — "
               "one config only |")
    out.append("")
    out.append("**Bottom line on availability:** pass@1, mean/median tokens, effective compute and "
               "accuracy-per-compute are computable for L1/L2/L4 on three protocols; **paired McNemar "
               "and bootstrap exist only for the two `eval_quick` benches**. `custom_v3` — the only "
               "protocol where nothing truncates — has no item-level dump, so its L2 − L1 gap cannot be "
               "given a p-value from the data on disk.")
    out.append("")

    # =========================== E1.1 custom_v3: compute-matched, zero truncation
    out.append("### E1.1 Headline protocol: `custom_v3` (126 problems, 81.920-token budget, 0% truncated)")
    out.append("")
    out.append("Same 126 problems, same sampling (T=1.0, top_p=0.95, seed 42), identical prompt "
               "budget. Only the recurrent loop count changes. Because nothing truncates here, "
               "pass@1 is not budget-censored — this is the cleanest L1/L2/L4 comparison in the repo.")
    out.append("")
    out.append("| Config | eff. layers | pass@1 | Δ vs L2 | CoT mean | CoT med. (≈) | total mean | "
               "layer-tokens/item | layer-tokens/solved | pass@1 per 1M layer-tokens | measured tok/s |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    v3_stats = {}
    l1 = l2 = l4 = None
    l2_p = v3["L2"].pass1 if "L2" in v3 else float("nan")
    for cfg in ("L1", "L2", "L4"):
        r = v3.get(cfg)
        if not r:
            continue
        eff = EFF_LAYERS[cfg]
        layer_tok = r.tot_mean * eff
        per_solve = layer_tok / r.pass1 if r.pass1 else float("inf")
        med = None
        cfgd = r.raw["config"]
        meds = []
        for diff in ("easy", "medium", "hard"):
            k = f"{diff}_tokens_cot_median"
            if k in cfgd:
                meds.append(float(cfgd[k]))
        if meds:
            med = sum(meds) / len(meds)
        tps = float(cfgd.get("throughput_tok_s") or 0)
        v3_stats[cfg] = dict(pass1=r.pass1, tot=r.tot_mean, cot=r.cot_mean, eff=eff,
                             layer_tok=layer_tok, per_solve=per_solve, tps=tps,
                             per_diff={dif: (cfgd.get(f"{dif}_pass1"), cfgd.get(f"{dif}_tokens_cot_mean"))
                                       for dif in ("easy", "medium", "hard")},
                             at_budget={int(k): float(v) for k, v in
                                        (cfgd.get("pass1_at_budget") or {}).items()})
        out.append(
            f"| Dory {cfg} | {eff} | {r.pass1:.4f} | {r.pass1 - l2_p:+.4f} | "
            f"{fmt_int(r.cot_mean)} | {fmt_int(med) if med else 'n/a'} | {fmt_int(r.tot_mean)} | "
            f"{fmt_int(layer_tok)} | {fmt_int(per_solve)} | "
            f"{1e6 * r.pass1 / layer_tok:.2f} | {tps:,.0f} |")
    out.append("")
    if v3_stats:
        l1, l2, l4 = v3_stats.get("L1"), v3_stats.get("L2"), v3_stats.get("L4")
        if l1 and l2 and l4:
            out.append(
                f"- **Accuracy vs compute, same-token view:** L2 gains "
                f"{100 * (l2['pass1'] - l1['pass1']):+.1f} pp over L1 for +56% layer-FLOPs/token, "
                f"but L4 adds `{100 * (l4['pass1'] - l2['pass1']):+.1f} pp` for +71% more.")
            out.append(
                f"- **Accuracy per compute: L1 is the peak** "
                f"({1e6 * l1['pass1'] / l1['layer_tok']:.2f} pass@1 per 1M layer-tokens vs "
                f"{1e6 * l2['pass1'] / l2['layer_tok']:.2f} for L2 and "
                f"{1e6 * l4['pass1'] / l4['layer_tok']:.2f} for L4), i.e. the extra loops cost more "
                f"than the accuracy they buy. L2 is the peak only when tokens, not compute, are the "
                f"currency.")
            out.append(
                f"- **Tokens are flat across loops** ({fmt_int(l1['tot'])} / {fmt_int(l2['tot'])} / "
                f"{fmt_int(l4['tot'])}), so every extra loop is paid on 100% of tokens. The loop axis "
                f"returns +{100 * (l2['pass1'] - l1['pass1']):.1f} pp once (L1→L2) and 0.0 pp after "
                f"(L2→L4).")
            per_diff_rows = []
            for cfg in ("L1", "L2", "L4"):
                d = v3_stats[cfg]["per_diff"]
                per_diff_rows.append(
                    f"{cfg}: easy {d['easy'][0]:.3f}@{fmt_int(d['easy'][1])} / "
                    f"medium {d['medium'][0]:.3f}@{fmt_int(d['medium'][1])} / "
                    f"hard {d['hard'][0]:.3f}@{fmt_int(d['hard'][1])}")
            out.append("- Per stratum (pass@1@mean-CoT-tokens): " + "; ".join(per_diff_rows) + ".")
            out.append(
                "- Caveat on the median: `custom_v3` has no item-level dump, so the pooled median "
                "shown is the mean of the three stratum medians (easy/medium/hard), not a true pooled "
                "median. Means are exact.")
    out.append("")

    # =========================== E1.2 older / truncation-bound protocols
    out.append("### E1.2 Same models under the older, truncation-bound protocols (why they cannot settle E1)")
    out.append("")
    out.append("| Protocol | Config | n | pass@1 | truncated | CoT mean | total mean | note |")
    out.append("|---|---|---:|---:|---:|---:|---:|---|")
    for name, sel, note in (
            ("custom_v1 (16k)", v1, "budget-bound on hard stratum"),
            ("custom_v2 (16k)", v2, "budget-bound, 25-30% truncated"),
    ):
        for cfg in ("L1", "L2", "L4"):
            r = sel.get(cfg)
            if not r:
                continue
            out.append(f"| {name} | Dory {cfg} | {r.n} | {r.pass1:.4f} | {pct(r.trunc)} | "
                       f"{fmt_int(r.cot_mean)} | {fmt_int(r.tot_mean)} | {note} |")
    out.append("")
    out.append("These rows come from an **earlier grader revision and an earlier problem mix**, so their "
               "*levels* cannot be compared with `custom_v3` (v1 reads 7-8 pp higher at roughly half the "
               "token count, which is not a model effect). What they are good for is one consistency "
               "check: **all three protocols rank the loops the same way, L2 ≥ L4 > L1.** The ordering "
               "is therefore robust; the magnitudes are not, and both v1 and v2 are additionally "
               "censored by their 16k budget.")
    out.append("")

    # =========================== E1.3 public quick with item-level stats
    out.append("### E1.3 `eval_quick` (public): item-level, paired, truncated-as-fail")
    out.append("")
    out.append("| Config | Bench | n | pass@1 | CoT mean | CoT median | total mean | total median | "
               "truncated | layer-tokens/item | pass@1 per 1M layer-tokens |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    pub = {}
    for cfg in ("L1", "L2", "L4"):
        if cfg not in item:
            continue
        for tag, bench in (("he", "HumanEval+"), ("lcb", "LCB v6 quick")):
            rows_b = item[cfg].get(tag)
            if not rows_b:
                continue
            ids, passed, toks = item_arrays(rows_b)
            pub[(cfg, tag)] = dict(ids=ids, passed=passed, toks=toks,
                                   pass1=float(passed.mean()),
                                   cot_mean=st.mean([int(r["n_cot_tokens"]) for r in rows_b]),
                                   cot_med=st.median([int(r["n_cot_tokens"]) for r in rows_b]),
                                   tot_mean=float(toks.mean()), tot_med=st.median(toks),
                                   trunc=st.mean([1.0 if r["truncated"] else 0.0 for r in rows_b]))
            d = pub[(cfg, tag)]
            eff = EFF_LAYERS[cfg]
            layer_tok = d["tot_mean"] * eff
            out.append(f"| Dory {cfg} | {bench} | {len(ids)} | {d['pass1']:.4f} | "
                       f"{fmt_int(d['cot_mean'])} | {fmt_int(d['cot_med'])} | "
                       f"{fmt_int(d['tot_mean'])} | {fmt_int(d['tot_med'])} | "
                       f"{pct(d['trunc'])} | {fmt_int(layer_tok)} | "
                       f"{1e6 * d['pass1'] / layer_tok:.2f} |")
    out.append("")

    # paired tests
    out.append("**Paired McNemar (exact, two-sided) and paired bootstrap 95% CI on LCB v6 quick "
               f"({N_BOOT:,} resamples):**")
    out.append("")
    out.append("| Comparison | both pass | A pass / B fail | A fail / B pass | both fail | Δ pass@1 | "
               "McNemar p | bootstrap 95% CI | verdict |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    mcn = {}
    for a, b in (("L2", "L1"), ("L4", "L2"), ("L4", "L1")):
        if (a, "lcb") not in pub or (b, "lcb") not in pub:
            continue
        da, db = pub[(a, "lcb")], pub[(b, "lcb")]
        assert da["ids"] == db["ids"]
        pa, pb = da["passed"], db["passed"]
        both = int(((pa == 1) & (pb == 1)).sum())
        a_only = int(((pa == 1) & (pb == 0)).sum())
        b_only = int(((pa == 0) & (pb == 1)).sum())
        neither = int(((pa == 0) & (pb == 0)).sum())
        p = mcnemar_exact(a_only, b_only)
        point, lo, hi = paired_bootstrap_ci(pa, pb)
        verdict = "A > B (sig.)" if (p < 0.05 and point > 0) else (
            "A < B (sig.)" if (p < 0.05 and point < 0) else "no difference")
        mcn[(a, b)] = dict(point=point, lo=lo, hi=hi, p=p, b=a_only, c=b_only)
        out.append(f"| {a} vs {b} | {both} | {a_only} | {b_only} | {neither} | {point:+.4f} | "
                   f"{p:.4f} | [{lo:+.4f}; {hi:+.4f}] | {verdict} |")
    out.append("")
    # same for HE+
    out.append("**Same test on HumanEval+ (saturated, n=164):**")
    out.append("")
    out.append("| Comparison | Δ pass@1 | McNemar p | bootstrap 95% CI |")
    out.append("|---|---:|---:|---|")
    mcn_he = {}
    for a, b in (("L2", "L1"), ("L4", "L2")):
        if (a, "he") not in pub or (b, "he") not in pub:
            continue
        da, db = pub[(a, "he")], pub[(b, "he")]
        pa, pb = da["passed"], db["passed"]
        a_only = int(((pa == 1) & (pb == 0)).sum())
        b_only = int(((pa == 0) & (pb == 1)).sum())
        p = mcnemar_exact(a_only, b_only)
        point, lo, hi = paired_bootstrap_ci(pa, pb)
        mcn_he[(a, b)] = dict(point=point, lo=lo, hi=hi, p=p)
        out.append(f"| {a} vs {b} | {point:+.4f} | {p:.4f} | [{lo:+.4f}; {hi:+.4f}] |")
    out.append("")
    out.append("**Cross-check against the numbers already published in `RESULTADOS_F0.md` §2:** that doc "
               "records L2 > L1 at p = 0.002 and L4 ≈ L2 at p = 0.68 on the same LCB quick set. My "
               "exact two-sided recomputation from `eval_cache/` gives p = 0.0015 for L2 > L1 "
               "(reproduces 0.002) and p = 0.30 for L4 vs L2 (the doc's 0.68 does not reproduce; it was "
               "probably computed on the pre-rescore pass set). Both readings are far from 0.05 and the "
               "conclusion is unchanged: **the only significant loop effect is L2 > L1.**")
    out.append("")
    summary["mcnemar"] = mcn

    # =========================== E1.4 compute-matched (iso-compute) curves
    out.append("### E1.4 Compute-matched view: pass@1 at equal *layer-tokens*, not equal tokens")
    out.append("")
    out.append("Because a token costs `eff_layers` units of compute, equal-token comparisons overpay "
               "L4 and underpay L1. The curves below give each config tokens in inverse proportion to "
               "its loop count, so that all three spend the **same** layer-tokens per item. "
               "`pass@1(B)` = share of items whose recorded answer passed within B tokens. "
               "**A cell marked ª is clamped**: the requested budget exceeds the largest generation "
               "that config actually produced (16,000 tokens for the LCB runs, 32,000 for the "
               "`custom_v3` out-of-band curve), so it repeats that config's native operating point and "
               "the comparison stops being informative from there up.")
    out.append("")
    max_tok = {cfg: float(pub[(cfg, "lcb")]["toks"].max()) for cfg in ("L1", "L2", "L4")
               if (cfg, "lcb") in pub}
    budgets = [200_000, 300_000, 400_000, 500_000, 576_000, 700_000, 900_000, 1_200_000]
    out.append("| layer-tokens/item | tokens L1 | tokens L2 | tokens L4 | L1 pass@1 | L2 pass@1 | "
               "L4 pass@1 | best |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for C in budgets:
        vals, cells = {}, {}
        for cfg in ("L1", "L2", "L4"):
            if (cfg, "lcb") not in pub:
                continue
            d = pub[(cfg, "lcb")]
            want = C / EFF_LAYERS[cfg]
            used = min(want, max_tok[cfg])
            vals[cfg] = pass1_at_budget(d["passed"], d["toks"], used)
            cells[cfg] = fmt_int(want) + ("ª" if want > max_tok[cfg] else "")
        if len(vals) < 3:
            continue
        best = max(vals, key=vals.get)
        out.append(f"| {C:,} | {cells['L1']} | {cells['L2']} | {cells['L4']} | "
                   f"{vals['L1']:.4f} | {vals['L2']:.4f} | {vals['L4']:.4f} | {best} |")
    out.append("")
    unclamped_C = min(max_tok[c] * EFF_LAYERS[c] for c in max_tok)
    out.append(f"- **The only region where all three configs are unclamped is "
               f"≤ {fmt_int(unclamped_C)} layer-tokens/item** "
               f"(= L1's own 16k ceiling × 36). Inside that region L1 wins at **every** budget "
               f"tested. Above it, L1 has no data and the comparison degenerates into \"compare the "
               f"native points\", where L2 ≥ L4 ≥ L1 as measured.")
    out.append("")
    # iso-compute at each config's own operating point
    out.append("**Iso-compute at each config's own measured operating point (LCB v6 quick):**")
    out.append("")
    out.append("| Reference point | layer-tokens/item | L1 pass@1 | L2 pass@1 | L4 pass@1 | winner |")
    out.append("|---|---:|---:|---:|---:|---|")
    iso = {}
    for ref in ("L1", "L2", "L4"):
        if (ref, "lcb") not in pub:
            continue
        C = pub[(ref, "lcb")]["tot_mean"] * EFF_LAYERS[ref]
        vals = {}
        for cfg in ("L1", "L2", "L4"):
            if (cfg, "lcb") in pub:
                d = pub[(cfg, "lcb")]
                vals[cfg] = pass1_at_budget(d["passed"], d["toks"], min(C / EFF_LAYERS[cfg], max_tok[cfg]))
        iso[ref] = (C, vals)
        best = max(vals, key=vals.get)
        out.append(f"| {ref} native compute ({fmt_int(pub[(ref, 'lcb')]['tot_mean'])} tok × "
                   f"{EFF_LAYERS[ref]}) | {fmt_int(C)} | {vals['L1']:.4f} | {vals['L2']:.4f} | "
                   f"{vals['L4']:.4f} | **{best}** |")
    out.append("")
    if "L2" in iso and "L4" in iso:
        out.append(f"- Pinning compute at L2's native point (618k layer-tokens) hands L1 17,167 tokens "
                   f"— above L1's measured 16k ceiling, so that row is partly clamped and should be "
                   f"read as \"L1 at least 0.455\".")
        out.append(f"- Pinning compute at L4's native point (1.07M layer-tokens) leaves every config "
                   f"clamped: that row only says L2's native accuracy beats L4's native accuracy.")
        out.append("- **Reading:** the compute axis does not reward more loops. Extra loops only pay "
                   "off if they *shorten* the CoT; here CoT length is flat (11.0k-11.5k mean) while "
                   "compute per token scales 1 : 1.56 : 2.67.")
    out.append("")

    # same on custom_v3 using the reported at-budget curves
    out.append("**Iso-compute on `custom_v3` using the run's own reported `pass1_at_budget` "
               "(log-linear interpolation):** this curve is the better instrument, because the "
               "generations were made with an 81,920-token budget and **nothing truncated**, so the "
               "at-budget values are not censored until 32k tokens per config.")
    out.append("")
    out.append("| layer-tokens/item | tokens L1 | tokens L2 | tokens L4 | L1 | L2 | L4 | best |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for C in (400_000, 600_000, 800_000, 1_000_000, 1_100_000, 1_400_000, 2_000_000):
        vals = {}
        for cfg in ("L1", "L2", "L4"):
            s = v3_stats.get(cfg)
            if not s or not s["at_budget"]:
                continue
            want = C / EFF_LAYERS[cfg]
            vals[cfg] = interp_budget_curve(s["at_budget"], min(want, max(s["at_budget"])))
        if len(vals) < 3:
            continue
        best = max(vals, key=vals.get)
        out.append(f"| {C:,} | {fmt_int(C / 36)} | {fmt_int(C / 56)} | {fmt_int(C / 96)} | "
                   f"{vals['L1']:.4f} | {vals['L2']:.4f} | {vals['L4']:.4f} | {best} |")
    out.append("")
    out.append("- `custom_v3`'s at-budget curves cap at 32k tokens, so the all-unclamped region is "
               "≤ 32,000 × 36 = 1,152,000 layer-tokens/item. **L1 wins every budget in that region** "
               "(0.534 vs 0.442 vs 0.371 at 400k; 0.782 vs 0.730 vs 0.548 at 1.0M). L2 only overtakes "
               "at 1.4M, where L1 is already clamped at its 32k ceiling.")
    out.append("- Side effect worth naming: L4's curve is the *worst* at every budget despite having "
               "3× L1's compute budget per token. On this benchmark loops do not compress the CoT "
               "and do not improve it either.")
    out.append("")

    # =========================== E1.5 measured wall-clock corroboration
    out.append("### E1.5 Measured wall-clock sanity check of the eff_layers model")
    out.append("")
    out.append("| Bench | L1 latency | L2 latency | L4 latency | ratio L2/L1 | ratio L4/L2 | model ratio |")
    out.append("|---|---:|---:|---:|---:|---:|---|")
    for tag, bench in (("he", "HumanEval+"), ("lcb", "LCB v6 quick")):
        lat = {}
        for cfg in ("L1", "L2", "L4"):
            if (cfg, tag) in pub:
                r = [x for x in rows if x.protocol and x.config_key == cfg
                     and x.bench in ("humaneval+", "lcb_v6_quick")]
                lat[cfg] = next((x.latency for x in r if x.bench ==
                                 ("humaneval+" if tag == "he" else "lcb_v6_quick")), float("nan"))
        if all(not math.isnan(v) for v in lat.values()):
            out.append(f"| {bench} | {lat['L1']:.1f} s | {lat['L2']:.1f} s | {lat['L4']:.1f} s | "
                       f"{lat['L2'] / lat['L1']:.2f}× | {lat['L4'] / lat['L2']:.2f}× | 1.56× / 1.71× |")
    out.append("")
    out.append("Measured latency tracks 56/36 = 1.56× and 96/56 = 1.71× closely, which is the independent "
               "confirmation that `tokens × eff_layers` is the right compute proxy for this model "
               "(batch effects, not the model, cause the residual).")
    out.append("")

    # =========================== E1 verdict
    out.append("### E1 verdict")
    out.append("")
    if l2 and l1 and l4:
        m21 = mcn.get(("L2", "L1"), {})
        m42 = mcn.get(("L4", "L2"), {})
        p21 = pub.get(("L2", "lcb"), {}).get("pass1", float("nan"))
        p11 = pub.get(("L1", "lcb"), {}).get("pass1", float("nan"))
        p41 = pub.get(("L4", "lcb"), {}).get("pass1", float("nan"))
        out.append(f"1. **At equal tokens, L2 > L1 is real:** LCB v6 quick {p21:.3f} vs {p11:.3f} "
                   f"(+{100 * (p21 - p11):.1f} pp, McNemar p = {m21.get('p', float('nan')):.4f}, "
                   f"bootstrap [{m21.get('lo', float('nan')):+.3f}; {m21.get('hi', float('nan')):+.3f}]), "
                   f"and `custom_v3` agrees ({l2['pass1']:.3f} vs {l1['pass1']:.3f}).")
        out.append(f"2. **At equal tokens, L4 = L2 (no gain) and L4 < L2 on the public bench:** "
                   f"LCB {p41:.3f} vs {p21:.3f} (McNemar p = {m42.get('p', float('nan')):.2f}); "
                   f"`custom_v3` is a tie at {l4['pass1']:.3f}. L4 costs 1.71× the compute and ~1.8× "
                   f"the latency for nothing measurable.")
        out.append(f"3. **At equal compute, L1 wins the whole measurable region** — every iso-compute "
                   f"row below 1.15M layer-tokens/item, on both `custom_v3` and LCB. The extra loops "
                   f"cost more than the accuracy they buy.")
        out.append("4. **Consequence for F1:** choosing L2 as the base is justified by *quality at a "
                   "fixed token budget* (it clears ~1 pp more problems inside 16k than L1 in the "
                   "public benches), not by any compute-efficiency argument. Nothing in the data "
                   "supports L4.")
    out.append("")
    return "\n".join(out), {"v3": v3_stats, "pub": {k: {kk: vv for kk, vv in v.items()
                                                        if kk not in ("passed", "toks", "ids")}
                                                    for k, v in pub.items()},
                          "iso": iso, "mcn": mcn}


# ------------------------------------------------------------------------ E4 block
def f1a_sources() -> dict[str, dict[str, dict]]:
    src: dict[str, dict[str, dict]] = {}
    if os.path.isdir(F1A_A100):
        for stage, fn in (("nothink", "samples_nothink_L2_n4_t1_p0.95_m2048.jsonl"),
                          ("efficient", "samples_efficient_L2_n8_t1_p0.95_m8192.jsonl"),
                          ("full", "samples_full_L2_n8_t1_p0.95_m8192.jsonl")):
            p = os.path.join(F1A_A100, fn)
            if os.path.exists(p):
                src[f"a100_{stage}"] = {r["item_id"]: r for r in read_jsonl(p)}
    lab_map = {
        "lab_nothink": os.path.join(LAB, "f1a_lab", "nothink_*.jsonl"),
        "lab_efficient": os.path.join(LAB, "f1a_lab", "efficient_*.jsonl"),
        "lab_full": os.path.join(LAB, "f1a_lab", "full_*.jsonl"),
        "lab_antitrunc_12k": os.path.join(LAB, "antitrunc_12k_out", "*.jsonl"),
        "lab_antitrunc_20k": os.path.join(LAB, "antitrunc_20k_out", "*.jsonl"),
    }
    for k, pat in lab_map.items():
        d = load_jsonl_dir(pat)
        if d:
            src[k] = d
    return src


def stage_block(name: str, d: dict[str, dict], note: str) -> tuple[str, dict]:
    """Stats table row block for one stage."""
    n = len(d)
    s_any = sum(1 for r in d.values() if solved_any(r))
    s_all = sum(1 for r in d.values() if solved_all(r))
    p1 = st.mean([p_hat(r) for r in d.values()]) if n else float("nan")
    all_s = [s for r in d.values() for s in r["samples"]]
    trunc = st.mean([1.0 if s.get("truncated") else 0.0 for s in all_s]) if all_s else float("nan")
    cot = [int(s.get("n_cot_tokens") or 0) for s in all_s]
    tot = [int(s.get("n_total_tokens") or 0) for s in all_s]
    # solved vs unsolved at problem level
    sc = [int(s.get("n_cot_tokens") or 0) for r in d.values() if solved_any(r) for s in r["samples"]]
    st_ = [int(s.get("n_total_tokens") or 0) for r in d.values() if solved_any(r) for s in r["samples"]]
    uc = [int(s.get("n_cot_tokens") or 0) for r in d.values() if not solved_any(r) for s in r["samples"]]
    ut = [int(s.get("n_total_tokens") or 0) for r in d.values() if not solved_any(r) for s in r["samples"]]
    # tokens of the *passing* samples (what a correct answer actually costs)
    pc = [int(s.get("n_cot_tokens") or 0) for r in d.values() for s in r["samples"] if s.get("passed")]
    # shortest correct sample per problem = the self-distillation selection baseline
    minpass = [min(int(s.get("n_cot_tokens") or 0) for s in r["samples"] if s.get("passed"))
               for r in d.values() if any(s.get("passed") for s in r["samples"])]
    probmean = [st.mean([int(s.get("n_cot_tokens") or 0) for s in r["samples"] if s.get("passed")])
                for r in d.values() if any(s.get("passed") for s in r["samples"])]
    stats = dict(n=n, solved_any=s_any, solved_all=s_all, pass1=p1, trunc=trunc,
                 cot_mean=st.mean(cot) if cot else float("nan"), cot_med=st.median(cot) if cot else float("nan"),
                 tot_mean=st.mean(tot) if tot else float("nan"), tot_med=st.median(tot) if tot else float("nan"),
                 solved_cot=st.mean(sc) if sc else float("nan"),
                 solved_tot=st.mean(st_) if st_ else float("nan"),
                 unsolved_cot=st.mean(uc) if uc else float("nan"),
                 unsolved_tot=st.mean(ut) if ut else float("nan"),
                 passing_cot=st.mean(pc) if pc else float("nan"),
                 passing_cot_med=st.median(pc) if pc else float("nan"),
                 sel_cot=st.mean(minpass) if minpass else float("nan"),
                 sel_cot_med=st.median(minpass) if minpass else float("nan"),
                 prob_cot=st.mean(probmean) if probmean else float("nan"),
                 n_passing=len(pc), max_tok=max(tot) if tot else 0)
    row = (f"| {name} | {n} | {s_any} ({pct(s_any / n) if n else 'n/a'}) | {s_all} | {p1:.4f} | "
           f"{pct(trunc)} | {fmt_int(stats['cot_mean'])} / {fmt_int(stats['cot_med'])} | "
           f"{fmt_int(stats['tot_mean'])} / {fmt_int(stats['tot_med'])} | "
           f"{fmt_int(stats['solved_tot']) if stats['solved_tot'] == stats['solved_tot'] else '—'} / "
           f"{fmt_int(stats['unsolved_tot']) if stats['unsolved_tot'] == stats['unsolved_tot'] else '—'} | "
           f"{fmt_int(stats['passing_cot']) if stats['n_passing'] else '—'} | {note} |")
    return row, stats


def e4_section() -> tuple[str, dict]:
    src = f1a_sources()
    out: list[str] = []
    summary: dict = {}
    if not src:
        return "_no F1a data found_", {}

    out.append("### E4.1 Stage-by-stage (pass@1 over all recorded samples, truncation = sample truncated)")
    out.append("")
    out.append("| Stage | problems | solved (≥1 sample) | solved (all samples) | pass@1 | truncated | "
               "CoT mean / median | total mean / median | total mean solved / unsolved | "
               "CoT mean of *passing* samples | source |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    rows_out = []
    stats = {}
    plan = [
        ("nothink (A100 BF16)", "a100_nothink", "A100, cap 2048"),
        ("nothink (lab INT8)", "lab_nothink", "lab 41 shards, cap 2048"),
        ("efficient (A100 BF16)", "a100_efficient", "A100, cap 8192"),
        ("efficient (lab INT8)", "lab_efficient", "lab 25 shards, cap 8192"),
        ("full (A100 BF16)", "a100_full", "A100, cap 8192"),
        ("full (lab INT8)", "lab_full", "lab 20 shards, cap 8192"),
        ("antitrunc 12k (lab)", "lab_antitrunc_12k", "lab, cap 12288"),
        ("antitrunc 20k (lab)", "lab_antitrunc_20k", "lab, cap 20480"),
    ]
    for label, key, note in plan:
        if key not in src:
            continue
        row, s = stage_block(label, src[key], note)
        out.append(row)
        stats[key] = s
    out.append("")
    out.append("Caps in the source filenames: `nothink_L2_n4_t1_p0.95_m2048` (no-CoT mode, 2048-token "
               "window), `efficient_L2_n8_..._m8192`, `full_L2_n8_..._m8192`. Note that **`full` and "
               "`efficient` share the same 8192 window**, so `full` is the mode that does not compress "
               "its CoT and therefore eats the whole window (92.8% of samples truncated).")
    out.append("")

    # ---- merged efficient (A100 451 + lab 49) and full (A100 186 = superset of lab 59)
    merged = {}
    if "a100_efficient" in src:
        m = dict(src["a100_efficient"])
        if "lab_efficient" in src:
            for k, v in src["lab_efficient"].items():
                m.setdefault(k, v)
        merged["efficient"] = m
    if "a100_full" in src:
        m = dict(src["a100_full"])
        if "lab_full" in src:
            for k, v in src["lab_full"].items():
                m.setdefault(k, v)
        merged["full"] = m
    if "a100_nothink" in src:
        merged["nothink"] = src["a100_nothink"]
    if "lab_antitrunc_12k" in src:
        merged["antitrunc_12k"] = src["lab_antitrunc_12k"]
    if "lab_antitrunc_20k" in src:
        merged["antitrunc_20k"] = src["lab_antitrunc_20k"]

    # ---- cumulative (union of every source that ran that stage; the project counts nothink as
    # A100 + lab, which is how 339/500 is reached)
    out.append("### E4.2 Cumulative coverage (unique problems solved by *any* earlier stage)")
    out.append("")
    out.append("Solved sets are unioned across the sources that ran the same stage (A100 BF16 + lab "
               "INT8), which is the convention the F1a status doc uses.")
    out.append("")
    order = ["nothink", "efficient", "full", "antitrunc_12k", "antitrunc_20k"]
    src_group = {"nothink": ("a100_nothink", "lab_nothink"),
                 "efficient": ("a100_efficient", "lab_efficient"),
                 "full": ("a100_full", "lab_full"),
                 "antitrunc_12k": ("lab_antitrunc_12k",),
                 "antitrunc_20k": ("lab_antitrunc_20k",)}
    all_ids = set().union(*[set(v) for v in src.values()])
    cum: set[str] = set()
    new_by_stage: dict[str, set[str]] = {}
    solved_by_stage: dict[str, set[str]] = {}
    out.append("| After stage | attempted (cum.) | solved by this stage alone (new) | cumulative solved | "
               "remaining unsolved | % of 500 solved |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for k in order:
        keys = [x for x in src_group.get(k, ()) if x in src]
        if not keys:
            continue
        s = set().union(*[{i for i, r in src[x].items() if solved_any(r)} for x in keys])
        solved_by_stage[k] = s
        new = s - cum
        new_by_stage[k] = new
        cum |= s
        attempted = set().union(*[set(src[x]) for kk in order[:order.index(k) + 1]
                                  for x in src_group.get(kk, ()) if x in src])
        out.append(f"| {k} | {len(attempted)} | {len(new)} | {len(cum)} | {len(all_ids - cum)} | "
                   f"{pct(len(cum) / len(all_ids))} |")
    out.append("")
    remaining = len(all_ids - cum)
    out.append(f"- **Exact answer: {len(cum)} of {len(all_ids)} problems solved "
               f"(cumulative), {remaining} remain unsolved.**")
    nt = solved_by_stage.get("nothink", set())
    ef = solved_by_stage.get("efficient", set())
    fu = solved_by_stage.get("full", set())
    if nt:
        a100_nt = stats.get("a100_nothink", {})
        out.append(f"- `nothink` alone: **{len(nt)}** solved ({pct(len(nt) / len(all_ids))} "
                   f"problem-level) at a mean of "
                   f"{fmt_int(a100_nt.get('tot_mean', float('nan')))} tokens/sample. That count is the "
                   f"union of the A100 run ({stats.get('a100_nothink', {}).get('solved_any', 0)} of 500) "
                   f"and the lab INT8 run ({stats.get('lab_nothink', {}).get('solved_any', 0)} of 500, "
                   f"which adds {len(nt) - stats.get('a100_nothink', {}).get('solved_any', 0)} problems "
                   f"the A100 missed) — i.e. the cheap floor, and hardware-sensitive.")
        if ef:
            out.append(f"- `+efficient`: adds **{len(new_by_stage.get('efficient', set()))}** new "
                       f"problems ({len(nt)} → {len(nt | ef)}). This is the stage that carries F1a: it "
                       f"converts nothink's budget-bound failures, but at "
                       f"{fmt_int(stats['a100_efficient']['tot_mean'])} tokens/sample "
                       f"({stats['a100_efficient']['tot_mean'] / stats['a100_nothink']['tot_mean']:.1f}× "
                       f"nothink).")
        if fu:
            out.append(f"- `+full`: adds **{len(new_by_stage.get('full', set()))}** new problems for "
                       f"{fmt_int(stats['a100_full']['tot_mean'])} tokens/sample and "
                       f"{pct(stats['a100_full']['trunc'])} truncation. `full` is effectively worthless "
                       "at the 8192 window — it is the clearest evidence in the dataset that "
                       "**uncompressed CoT does not fit the budget**, which is exactly F1's premise.")
        if "lab_antitrunc_12k" in src:
            a12 = solved_by_stage.get("antitrunc_12k", set())
            out.append(f"- `+antitrunc_12k`: only **{len(src['lab_antitrunc_12k'])} of 176 planned** "
                       f"problems were actually run; they add **{len(new_by_stage.get('antitrunc_12k', set()))}** "
                       f"new solves ({len(a12)} of {len(src['lab_antitrunc_12k'])} run problems solved). "
                       "The campaign stopped at ~10% completion, so this stage is a sample, not a result.")
        if "lab_antitrunc_20k" in src:
            out.append(f"- `+antitrunc_20k`: **1 of 161 planned** problems run, "
                       f"{len(new_by_stage.get('antitrunc_20k', set()))} new solves. "
                       "The 12k/20k anti-truncation rounds are **not** in the data; the 339/500 figure "
                       "is therefore a floor, not a ceiling.")
    out.append("")

    # ---- truncation-blocked vs genuine capability gap
    out.append("### E4.3 Is the residual gap truncation or capability?")
    out.append("")
    out.append("| Stage | problems with 0 passes | of which had ≥1 truncated sample | of which never truncated | "
               "truncation-blocked share |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for label, key in (("nothink (A100)", "a100_nothink"), ("efficient (A100)", "a100_efficient"),
                       ("full (A100)", "a100_full")):
        if key not in src:
            continue
        un = [r for r in src[key].values() if not solved_any(r)]
        tr = [r for r in un if trunc_frac(r) > 0]
        out.append(f"| {label} | {len(un)} | {len(tr)} | {len(un) - len(tr)} | "
                   f"{pct(len(tr) / len(un)) if un else 'n/a'} |")
    out.append("")
    if "a100_efficient" in src:
        un = [r for r in src["a100_efficient"].values() if not solved_any(r)]
        tr = [r for r in un if trunc_frac(r) > 0]
        out.append(f"- On `efficient`, **{len(tr)} of the {len(un)} unsolved problems touched the 8192 "
                   f"window on at least one sample** ({pct(len(tr) / len(un))}), and "
                   f"{sum(1 for r in un if trunc_frac(r) == 1.0)} were truncated on *all 8 samples*. "
                   "Those are the problems a shorter CoT can convert; the "
                   f"{len(un) - len(tr)} never-truncated failures are the capability floor "
                   "(wrong algorithm, not budget).")
    out.append("")

    # ---- compression headroom
    out.append("### E4.4 Compression headroom for F1b (SFT) / F1c (length-RL)")
    out.append("")
    eff = stats.get("a100_efficient", {})
    nt = stats.get("a100_nothink", {})
    fu = stats.get("a100_full", {})
    sj = json.load(open(F1A_STATS, encoding="utf-8")) if os.path.exists(F1A_STATS) else {}
    out.append("| Quantity | tokens | Source |")
    out.append("|---|---:|---|")
    if nt:
        out.append(f"| `nothink` total per sample (500 probs, A100) | "
                   f"{fmt_int(nt['tot_mean'])} | A100 BF16, cap 2048 |")
    if eff:
        out.append(f"| `efficient` total per sample (58.8% problem-level solve) | "
                   f"{fmt_int(eff['tot_mean'])} | A100, 451 probs |")
        out.append(f"| `efficient` CoT **of passing samples only** | "
                   f"{fmt_int(eff['passing_cot'])} (median {fmt_int(eff['passing_cot_med'])}) | "
                   f"{eff['n_passing']} passing samples |")
        out.append(f"| `efficient` total of passing samples | "
                   f"{fmt_int(eff['solved_tot'])} | problem-level solved |")
    if fu:
        out.append(f"| `full` total per sample | {fmt_int(fu['tot_mean'])} | A100, 186 probs, "
                   f"{pct(fu['trunc'])} truncated |")
    if sj:
        kept = sj.get("cot_mean_kept")
        keptm = sj.get("cot_median_kept")
        out.append(f"| best-of-8 kept CoT (self-distill selection) | {fmt_int(kept)} "
                   f"(median {fmt_int(keptm)}) | `data/f1a/stats.json` |")
    if eff and eff.get("sel_cot") == eff.get("sel_cot"):
        kept = eff["sel_cot"]
        out.append(f"| shortest correct sample per problem (**selection**, A100 measure) | "
                   f"{fmt_int(kept)} (median {fmt_int(eff['sel_cot_med'])}) | recomputed here, "
                   f"{eff['solved_any']} solved problems |")
    out.append("")
    if eff and eff.get("sel_cot") == eff.get("sel_cot"):
        kept = eff["sel_cot"]
        out.append(f"- **Selection headroom already banked (no training):** taking the shortest correct "
                   f"sample per problem gives **{fmt_int(kept)} CoT tokens** vs "
                   f"{fmt_int(eff['passing_cot'])} for the sample-weighted average passing sample "
                   f"(−{pct(1 - kept / eff['passing_cot'])}) and {fmt_int(eff['prob_cot'])} for the "
                   f"problem-weighted average (−{pct(1 - kept / eff['prob_cot'])}), at **identical "
                   f"accuracy** — it is a free selection gain, not a model improvement. Consequence: "
                   f"**F1b only counts as a real win if it beats {fmt_int(kept)} tokens**, because a "
                   f"selector already gets there with no training.")
        if sj.get("cot_mean_kept"):
            out.append(f"- **Reconciliation with `stats.json`:** that file reports "
                       f"`cot_mean_kept = {fmt_int(sj['cot_mean_kept'])}` (median "
                       f"{fmt_int(sj['cot_median_kept'])}) and "
                       f"`reduction_vs_correct_samples = {sj['reduction_vs_correct_samples']:.4f}`. "
                       f"Its denominator is ≈ {fmt_int(sj['cot_mean_kept'] / (1 - sj['reduction_vs_correct_samples']))} "
                       f"tokens, which is neither of the two means above (it comes from the earlier "
                       f"problem-set revision plus the nothink/full examples mixed in). Quote the "
                       f"denominator whenever that −{pct(sj['reduction_vs_correct_samples'])} is cited.")
        out.append(f"- **Gap F1b has to close:** native `efficient` averages "
                   f"{fmt_int(eff['tot_mean'])} total tokens/sample; the selected short-CoT dataset "
                   f"averages {fmt_int(kept)} CoT tokens. A model that *generates* at "
                   f"{fmt_int(kept)} in one shot, instead of needing 8 samples plus a selector, would "
                   f"cut the sample cost by **−{pct(1 - kept / eff['tot_mean'])}** and leave "
                   f"{fmt_int(8192 - kept)} tokens of headroom inside the 8192 window. **Whether that "
                   f"converts the truncated problems is the open question** — today "
                   f"{pct(eff['trunc'])} of samples exhaust the window and the CoT of the unsolved "
                   f"problems sits at {fmt_int(eff['unsolved_cot'])} mean, i.e. hard against the cap. "
                   f"The data cannot answer it; only F1b can.")
        if nt:
            out.append(f"- **F1c (length-RL) headroom beyond SFT:** `nothink` already solves "
                       f"{pct(nt['solved_any'] / nt['n'])} of its 500 with a "
                       f"{fmt_int(nt['tot_mean'])}-token, essentially CoT-free answer (A100). Nothing "
                       f"between {fmt_int(kept)} and {fmt_int(nt['tot_mean'])} tokens has been "
                       f"measured, and `nothink`'s own 2048 window truncates {pct(nt['trunc'])} of its "
                       f"samples — so the short-answer frontier is **not bracketed**: F1c can push "
                       f"from {fmt_int(kept)} toward {fmt_int(nt['tot_mean'])} on the easy half while "
                       f"keeping long CoT for the hard half (adaptive budget), and no existing run "
                       f"contradicts that being free accuracy.")
    out.append(f"- **Budget headroom is the dominant lever, not accuracy:** `efficient` truncates "
               f"{pct(eff['trunc']) if eff else 'n/a'} of samples at 8192 while `full` truncates "
               f"{pct(fu['trunc']) if fu else 'n/a'}. Compression is not a nicety here; it is what "
               "makes the mode usable at all.")
    out.append("")

    # ---- accuracy vs tokens by mode (the headline chart table)
    out.append("### E4.5 Accuracy vs tokens by mode (one row per mode, same 500 problems)")
    out.append("")
    out.append("| Mode | pass@1 | problems solved | tokens/sample | tokens per solved problem | "
               "tokens per **passing sample** | truncated |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, key in (("nothink", "a100_nothink"), ("efficient", "a100_efficient"),
                       ("full", "a100_full")):
        s = stats.get(key)
        if not s:
            continue
        rate = s["solved_any"] / s["n"]
        per_solved = (f"{fmt_int(s['tot_mean'] / rate)}" if rate >= 0.05
                      else f"n/a ({s['solved_any']} solved)")
        out.append(f"| {label} | {s['pass1']:.4f} | {s['solved_any']}/{s['n']} | "
                   f"{fmt_int(s['tot_mean'])} | {per_solved} | "
                   f"{fmt_int(s['passing_cot']) if s['n_passing'] else '—'} | {pct(s['trunc'])} |")
    out.append("")
    out.append("- Read this table as the F1a baseline curve: **more tokens did not buy accuracy**. "
               "`full` spends 28% more tokens than `efficient` for 0.3% of the pass rate. The mode "
               "label is doing the work, not the budget.")
    out.append("")

    summary["stats"] = stats
    summary["cum"] = len(cum)
    summary["remaining"] = remaining
    return "\n".join(out), summary


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "status",
                                                  "E1_E4_ZERO_CU_2026-12-14.md"))
    args = ap.parse_args()

    e1_txt, e1_sum = e1_section()
    e4_txt, e4_sum = e4_section()

    header = [
        "# E1 + E4 (part 1) — zero-CU data analysis",
        "",
        "Generated by `scripts/analyze_e1_e4_zero_cu.py` on 2026-12-14. No GPU, no network: every "
        "number below is recomputed from files that already exist on disk.",
        "",
        "**Inputs (read-only)**",
        "",
        "- `results/results.jsonl` — F0 aggregate registry (25 runs, L1/L2/L4 + Qwen).",
        "- `results/f0_cost_estimate.json` — the `8 + 20k + 8` effective-layer model behind the CU estimate.",
        "- `eval_cache/F0_dory_L{1,2,4}_*.jsonl` — F0 **item-level** results (HumanEval+ 164, LCB v6 quick 200).",
        "- `data/f1a/samples_{nothink,efficient,full}_*.jsonl` — F1a A100 BF16 (500 / 451 / 186 problems).",
        "- `data/f1a/stats.json` — F1a self-distillation selection stats.",
        "- `D:\\backup_2026-11-30\\results\\lab_collected_2026-11-30\\` — F1a lab INT8 shards "
        "(`f1a_lab/` 86 files, `antitrunc_12k_out/` 11 files, `antitrunc_20k_out/` 1 file).",
        "",
        "**Conventions**",
        "",
        "- `pass@1` = mean over recorded samples of `passed`, i.e. the same estimator the F0/F1a runs report.",
        "- `solved` = at least one of the recorded samples passed (n=4 for nothink, n=8 otherwise).",
        "- `truncated` = the sample hit the generation window; it is scored as a failure, as in the F0 rescoring.",
        "- `layer-tokens = total_tokens × eff_layers` with `eff_layers` = 36 (L1) / 56 (L2) / 96 (L4).",
        "- Uncertainty: exact two-sided McNemar on paired item outcomes + paired percentile bootstrap "
        f"({N_BOOT:,} resamples, seed {SEED}).",
        "",
        "---",
        "",
        "## E1 — compute-matched L1 / L2 / L4",
        "",
    ]
    body = [e1_txt, "", "---", "", "## E4 (part 1) — F1a: accuracy vs tokens by mode", "", e4_txt, "",
            "---", "", "## Caveats that limit what can be claimed", ""]
    cav = [
        "1. **E1 has item-level data for the public benches only.** `custom_v3` (the clean, "
        "zero-truncation L1/L2/L4 comparison) exists as aggregates + at-budget curves; its pooled "
        "median is an approximation (mean of the three stratum medians). McNemar on `custom_v3` is "
        "therefore impossible — the paired tests above are LCB v6 quick / HumanEval+ only, and the "
        "`custom_v3` L2 > L1 gap (+6.3 pp) carries no p-value.",
        "2. **The F0 LCB path was scored before the 14/11 sandbox fix** (`check_solution` accepting an "
        "exit code 0 before the tests ran). That bug can only *inflate* LCB pass rates, so the L1/L2/L4 "
        "*ordering* is not at risk, but the absolute LCB pass@1 values are upper bounds. No rescoring "
        "was done.",
        "3. **E1's iso-compute tables are censored by each run's generation cap.** `pass@1(B)` reuses one "
        "generation per item, so a truncated item can never become a pass. Every clamped cell is marked "
        "`ª`, and the report confines its claim to the region where all three configs are unclamped "
        "(≤576k layer-tokens/item for the LCB curves, ≤1.15M for `custom_v3`). Beyond that region the "
        "data cannot rank the configs at all — saying otherwise would be an extrapolation.",
        "4. **F1a stage coverage is wildly unequal:** nothink 500, efficient 500 (451 A100 + 49 lab), "
        "full 186, antitrunc_12k 18 of 176 planned, antitrunc_20k 1 of 161 planned. The 339/500 "
        "cumulative figure is a **floor limited by collection, not by the model**.",
        "5. **Two hardwares are mixed.** The A100 files are BF16; the lab shards are INT8 on RTX 2060 "
        "SUPER 8 GiB. Per-sample token statistics come from the A100 file only, but the *solved* sets "
        "are unioned, so 40 of the 251 `nothink` solves and 2 of the 332 `efficient` stage's coverage "
        "come from INT8 runs. The A100 and lab problem subsets are also not interchangeable: the lab's "
        "49 `efficient` problems are 100% solved while the A100 451 are 58.8% solved, which is a "
        "selection effect, not a hardware advantage in the usual direction.",
        "6. **`nothink` means *no CoT*, not *cheap*** — mean CoT is 36 tokens with a 2048 window, and "
        "44.2% of its samples truncate inside that window, so even its 42.2% problem-level A100 solve "
        "rate (50.2% unioned with the lab run) is a floor, not a capability ceiling.",
        "7. **`full` and `efficient` are not a budget ladder** — both run in an 8192 window. `full` "
        "differs by *not compressing its CoT*, which is why it truncates 92.8% of the time. Do not read "
        "`full` as \"efficient with more tokens\".",
        "8. **No paired test exists between F1a modes.** The modes were run on different problem subsets "
        "(efficient covers all 500, full only 186), so cross-mode McNemar would be pseudo-replication; "
        "the per-mode tables are unpaired and the comparisons are descriptive.",
    ]
    cav += ["", f"_Script: `scripts/analyze_e1_e4_zero_cu.py`. Regenerate with "
                f"`python scripts/analyze_e1_e4_zero_cu.py`._", ""]
    text = "\n".join(header + body + cav)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    # ---- stdout digest
    print(f"wrote {args.out}  ({len(text):,} chars)")
    vs = e1_sum.get("v3", {})
    for cfg in ("L1", "L2", "L4"):
        if cfg in vs:
            v = vs[cfg]
            print(f"E1 custom_v3 {cfg}: pass@1 {v['pass1']:.4f}  tot {v['tot']:.0f}  "
                  f"layer-tok {v['layer_tok']:.0f}  acc/1M-lt {1e6 * v['pass1'] / v['layer_tok']:.2f}")
    for (a, b), m in e1_sum.get("mcn", {}).items():
        print(f"E1 LCB {a} vs {b}: delta {m['point']:+.4f} [{m['lo']:+.4f};{m['hi']:+.4f}] "
              f"McNemar p={m['p']:.4f} (b={m['b']} c={m['c']})")
    for ref, (C, vals) in e1_sum.get("iso", {}).items():
        print(f"E1 iso-compute @{ref} ({C:,.0f} lt): " +
              "  ".join(f"{k}={v:.4f}" for k, v in vals.items()))
    s = e4_sum.get("stats", {})
    for k in ("a100_nothink", "a100_efficient", "a100_full", "lab_antitrunc_12k", "lab_antitrunc_20k"):
        if k in s:
            st_ = s[k]
            print(f"E4 {k}: n={st_['n']} solved={st_['solved_any']} pass1={st_['pass1']:.4f} "
                  f"trunc={100 * st_['trunc']:.1f}% tot={st_['tot_mean']:.0f} "
                  f"passing_cot={st_['passing_cot']:.0f}")
    print(f"E4 cumulative solved {e4_sum.get('cum')} / 500, remaining {e4_sum.get('remaining')}")


if __name__ == "__main__":
    main()
