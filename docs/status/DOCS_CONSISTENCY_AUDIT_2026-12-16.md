# Docs Consistency Audit — Dory (2026-12-16, read-only)

Scope: `docs/paper/DRAFT_DORY_COMPRESSION.md` (DRAFT), `RESULTADOS_F1.md` (F1),
`docs/status/STATUS_2026-12-16.md` (STATUS), `docs/status/MEGAZORD_LEDGER_2026-12-15.md` (LEDGER),
`docs/status/OOD_AUTOPSY_F1C_2026-12-16.md` (AUTOPSY), `README.md` + `VISAO_GERAL.md` §8,
`results/runs/*.jsonl` via `lib.registry.load_results()` (37 rows = 25 legacy `results/results.jsonl`
+ 12 run rows; verified by execution) and spot-checked source JSONs. 0 broken Markdown links.

## Verified consistent metrics (all docs + registry/JSON agree)

| Item | Canonical values (consistent everywhere) |
|---|---|
| HE+ OOD (n=164, vLLM 16k) | Base gate 0.9024 (148/164), CoT 5,315.6, Total 5,465.6; F1c 0.8598 (141/164), CoT 958.8, Total 1,226.0; Δ−4.27pp, CoT−81.96%, Total−77.57% (4.46×), empty 47.56%, 141.2 tok/s, trunc F1c 0% |
| MBPP+ OOD (n=378) | Base 0.7857 (297/378), CoT 4,150.0, Total 4,216.0, trunc 1.32% (5/378); F1c 0.7222 (273/378), CoT 707.8, Total 853.8; Δ−6.35pp, −82.95%, −79.75% (4.94×), empty 48.68%, 178.4 tok/s |
| Premature-`nothink` autopsy | HE+ thinking 93.02% (80/86) vs `nothink` 78.21% (61/78), 73.9% failures (17/23), Fisher p=0.0072 OR=0.269; MBPP+ 84.02% (163/194) vs 59.78% (110/184), 70.5% (74/105), p=1.7e-7 OR=0.283; median fail CoT 0 both |
| q18 gate F1b (n=18, 4k, censored) | pass@1 0.3889=Base=0.3889 (7/18), McNemar p=1.000 (18/18 concordant in F1b/base and F1c/base joins); CoT 2,862.17 vs 3,509.28 (−18.4%), Total −18.3%; easy −71.5% (690.0 vs 2,419.17, empty 2/6), medium −5.3%, hard 0/0; trunc 61.11% (11/18) both; F1b CoT CI [−1,098.9;−254.7] sign p=0.016 |
| q18 gate F1c s10 | pass@1 0.3889; CoT 2,615.8 vs 3,509.3 (−25.5%, CI [−1,439.0;−370.9], sign p=0.016); easy CoT 0.0 (−100%, 6/6 empty, wall 23.27×), medium −6.5%, hard unchanged; empty 33.3% overall |
| Loop axis | `custom_v3` n=126/81,920: L1 0.8492/12,304; L2 0.9127/10,460; L4 0.9127/10,344 (eff.layers 36/56/96). Paired: LCB L2>L1 Δ+0.0800 p=0.0015 CI[+0.035;+0.130]; L4vsL2 p=0.3018; L4vsL1 p=0.0347; HE+ nulls p=0.2266/1.0000 (DRAFT only, E1_E4-sourced, disclosed non-repro of old p=0.68 note) |
| F1a→F1b train | 500 pool/339 solved/338 examples (eff252/nothink78/full3/antitrunc5, empty 78=23.08%); LoRA r16 α32, 32,440,320/4,007,669,760, 320 effective (18 skipped), 80 steps, loss 0.678026→0.374578, 712.6 tok/s (9.10 CU = brief-only, flagged as such in all docs) |
| F1c train | 10 steps, 48 rollouts (40 trained, 2 zero-var groups), len_alpha=0.3, elapsed 6,196.32s, peak 13.848GB, KL 0.000374–0.000858; first→last NOT paired (all docs) |
| Move 37 (F1b n=6 built-in) | eff.layers/tok 116.94→81.64 (−30.2%), l1_exit 83.2%, decode 5.85→8.31 tok/s (1.42×), wall 1.30×; verdict KEEP* speed-only, functional OOD pass@1 `[PENDING]` everywhere |
| F2 direct probe | agreement 0.0%, l1_exit 0.0%, 1.00× decode, eff.layers unchanged 116.94 → REFUTED (all docs) |
| Floodgates K=8 (n=4) | acceptance 0.1387 (13.87%), accepted/verify 1.0978, speedup 0.527× (0.53×), token_match 0.3291, steps=200 JSON supersedes brief-150 → REJECTED (all docs) |
| Perturb n=12 (cap 8,192) | pass@1 0.3333→0.3333 (Δ0.0), total_mean_ratio 0.9989, cot_mean_ratio 0.8914, trunc 0.667→0.583; low-power/truncation-dominated caveat everywhere |
| Contamination (custom) | 0 exact, 0 pairs >0.2 Jaccard/containment @8/13-grams, 0 shared 13-grams, max contain. 0.0108 / max Jaccard 0.0019, 0/17 entry_points, 878 train rows/500 unique pool; HE+/MBPP+ explicitly NOT locally audited (unknown, not clean) everywhere |
| CU balance | 161.65 CU, 0 active sessions (dory-vllm-l4 7.38 CU reclaimed), supersedes 169.26 → in F1/STATUS/LEDGER/README/VISAO identically; DRAFT omits total (only the flagged 9.10 CU F1b brief value) — omission, not conflict |
| Verdict strings | F1c dev **APPROVED/KEEP** < OOD **CONDITIONAL/OVER-COMPRESSED**; Move37 KEEP*; F2 REFUTED; Floodgates REJECTED; geodesic REFUTED — identical in all 7 docs |
| `[PENDING]` set | custom_quick 126 uncensored, Move37 OOD (n=9 per F1/STATUS/LEDGER/VISAO; DRAFT P1 unnumbered), F1b-merged OOD ablation/F1c-v2, LCB/SciCode, HE+/MBPP+ contamination, powered perturb, truncation diagnostic (DRAFT P5) — same substance; DRAFT tags `[PENDING]` ×16 P1–P6, PT docs use "pendente" |

## Discrepancies / stale items (none touches a headline result)

- **D1 (minor, Methods):** DRAFT:66 blanket "paired bootstrap 20,000 resamples" vs q18 source =
  10,000 (`RESULTADOS_F1.md:46`, `STATUS_2026-12-16.md:42`, `MEGAZORD_LEDGER_2026-12-15.md:130`,
  `paired_stats.json:n_boot=10000` verified). 20,000 is correct only for the loop-axis/E1_E4 tests
  (DRAFT:118). Fix: scope the 20k claim to §4.1.
- **D2 (minor, rounding):** DRAFT:272 "mean probe top-1 probability 0.328" is the L2 row
  (0.328067); the adaptive row is 0.329572 (`MEGAZORD_LEDGER_2026-12-15.md:166`,
  `STATUS_2026-12-16.md:90`, JSON verified). No conclusion affected (agreement 0.0% both rows).
- **D3 (stale status):** F3 tokenizer audit EXISTS complete (`docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`:
  338 traces, 1,037,365 think tok, lexical phrase load 2.42%, combined substitution saving 1.66%,
  48 concepts × 4 forms, 0 CU) but none of the 7 audited docs cite it; all still say
  "F3 começando agora/auditoria…" future-tense (`README.md:24`, `VISAO_GERAL.md:174`,
  `STATUS_2026-12-16.md:20,94`, `RESULTADOS_F1.md:134`). Numbers themselves conflict-free
  (except mean non-empty CoT 3,989.9 audit:30 vs 3,990.0 elsewhere — 0.1-tok rounding).
- **D4 (scope ambiguity):** geodesic cos — DRAFT:270 "≈0.02–0.09" (unlabeled range) vs
  mean_cos_in_l1 0.036–0.038 in PT docs (`RESULTADOS_F1.md:87`, `STATUS_2026-12-16.md:75`);
  JSON means are 0.037709/0.035676. Different statistics, same verdict; label DRAFT's as range.
- **D5 (imprecision):** trunc ≈0 wording `RESULTADOS_F1.md:7` ("nos dois lados") and DRAFT:9
  abstract ("0% truncated" next to MBPP+ deltas) blur Base MBPP+ trunc 1.32% (5/378)
  (DRAFT:222, AUTOPSY:37). Tables are exact; prose should say "F1c 0%, Base 1.32%".
- **D6 (stale internal):** `MEGAZORD_LEDGER_2026-12-15.md:98` lists Floodgates as a next milestone,
  superseded by its own §4.3 REJECTED at :144-151. Harmless but stale.
- **D7 (unverifiable refs):** `STATUS_2026-12-16.md:3` predecessor files (PROJETO_DOCUMENTACAO_COMPLETA,
  STATUS_2026-11-16/23, T4_RESULTADO_2026-11-17, LAB_TUNING_2026-11-18) absent in this checkout
  (bare backtick refs, not Markdown links; 0 Markdown links broken). Likely Drive-only.
- **Explained, not hidden:** DRAFT:158 alternative F1a statistic (`cot_mean_kept=3,803`,
  reduction 0.2274, ≈4,923 denominator) vs canonical 0.2248 — DRAFT itself demands the denominator
  be quoted. Registry `pass1=0.0` rows for Move37/F2/Floodgates probes are probe artifacts,
  correctly never cited as accuracy by any doc.

## Paper-readiness checklist

**Already publication-grade (cite as-is):** loop-axis equal-token/equal-compute story with paired
McNemar+bootstrap (LCB/HE+) and uncensored `custom_v3`; F1a cascade/selection economics and the
"must beat shortest-correct baseline" bar; F1b/F1c q18 results *with* censoring caveat and per-tier
split; F1c OOD HE+/MBPP+ table with unpaired deltas honestly flagged (no fabricated McNemar),
premature-`nothink` autopsy (Fisher p/OR, bimodality) as a negative-mechanism finding;
Floodgates/F2/geodesic refutations with killing numbers; contamination audit (custom) + explicit
HE+/MBPP+ unknown; CU/provenance discipline.

**Strictly required before submission (empirical, = DRAFT P1–P6):**
1. P3: uncensored `custom_quick` n=126 @81,920, F1b/F1c vs Base paired per-tier (pass×tokens×trunc).
2. P6: F1b-merged HE+/MBPP+ vLLM ablation (same protocol) → attribute `nothink` to F1b vs GRPO;
   then F1c-v2 (`len_alpha=0.1`/guard) vs pre-registered bar (≤1pp of Base, ≥50% token cut, empty≤20%).
3. P1: Move 37 functional OOD pass@1 (sandboxed, n=9 planned) before any accuracy claim.
4. P2: LCB/SciCode paired F1b/F1c on vLLM + HE+/MBPP+ prompt-level contamination check.
5. P4+P5: powered perturbation (n≥126, uncensored, prompts stored); 11-problem 8k truncation diagnostic.
6. Editorial fixes D1–D5 above + integrate F3 audit (D3) if F3 is claimed.

**Verdict: core numbers CLEAN (0 discrepancies in any headline metric across all 7 docs + registry);
7 minor/stale items D1–D7 to fix editorially. Not yet submittable as a final-results paper until P1–P6 run —
the draft's own `[PENDING]` registry already says exactly this.**
