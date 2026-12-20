# LaTeX / bibliography audit --- 2026-12-20

Scope: `docs/paper/latex/main.tex` (read-only), `docs/paper/latex/references.bib`
(edited only for the `% TODO` resolution described below).
Checker: comment-aware Python pass over both files (braces, `\cite`/`\ref`,
`\begin`/`\end` nesting, figure paths), plus manual review of every TODO entry
against primary sources.

## Verdict

**PASS with one figure-path warning.** No broken citations, no broken
cross-references, no brace or environment imbalance. Of 11 BibTeX entries,
1 TODO was resolved from a verified primary source (nGPT), 3 remain
deliberately unresolved (kept as clean arXiv/placeholder entries).

## Checks

| Check | Result | Evidence |
|---|---|---|
| `\cite{...}` keys exist in `references.bib` | **PASS** | 24 citation keys, 0 missing. `nvidia2026autofa` is defined but uncited (intentional placeholder). |
| `\ref{...}` targets a `\label{...}` | **PASS** | 72 `\ref`, 45 `\label`, 0 missing, 0 duplicate labels. |
| Unused labels | INFO | 23 labels are never `\ref`'d (tables/figures/sections referenced by name only, e.g. `tab:ood`, `tab:pending`, `fig:axes`). Not an error. |
| Brace balance | **PASS** | Final depth 0, never negative. |
| `\begin`/`\end` matching | **PASS** | Every environment matches in count and nesting order. |
| Figure paths (`\figplaceholder` -> `../figures/<name>.pdf/.svg`) | **WARN** | `fig1_ood_pareto_he_mbpp` and `fig4_orthogonal_axes_compute` exist as SVG; **`fig2_cot_compression_tiers` and `fig3_negative_results` do not exist**. The figures directory contains `fig2_nothink_autopsy.svg` and `fig3_f3_compression_funnel.svg` instead. No figure PDFs exist yet, so all four render via the `\IfFileExists` placeholder box (compiles, but no real figure). `main.tex` itself already flags fig2/fig3 filenames as provisional (lines 734-736, 849-851). |
| BibTeX entry structure | **PASS** | 11 entries; comments kept outside entries; no unbalanced entry braces. |

## `% TODO` resolution in `references.bib`

| Entry | Status | Action |
|---|---|---|
| `loshchilov2024ngpt` | **RESOLVED** | Verified **ICLR 2025** (poster). Converted `@article` -> `@inproceedings`, `booktitle = ICLR`, `year = 2025`, `note = arXiv:2410.01131`. **Author list was wrong** (listed Yosinski/Liu/Ranzato/You); corrected to the verified arXiv/OpenReview list: Loshchilov, Hsieh, Sun, Ginsburg. Key name kept stable (`...2024...`). |
| `geiping2025huginn` | **UNRESOLVED (kept as arXiv preprint)** | arXiv:2502.05171 lists no venue. Secondary records conflict (ICML 2025 virtual page vs. a NeurIPS 2025 proceedings PDF), so no venue was asserted. TODO replaced by a factual note. |
| `liu2025drgrpo` | **UNRESOLVED (kept as arXiv preprint)** | arXiv:2503.20783 lists no venue. Secondary citations conflict (COLM 2025 vs. ICLR 2026). TODO replaced by a factual note. |
| `nvidia2026autofa` | **RESOLVED as "no paper exists"** | Toolkit only; no arXiv ID or paper. Comment now says so explicitly; remains uncited. |

Verified sources: `arxiv.org/abs/2410.01131`, `arxiv.org/abs/2502.05171`,
`arxiv.org/abs/2503.20783`, OpenReview `se4vjm7h4E`, `iclr.cc/virtual/2025`.

## Checklist: tables/sections to update when the named experiments finish

Line numbers refer to the current `main.tex`.

### Exp 2 --- F1b-F3Prompt (F1b retrained on F3-clean prompts)
- `sec:f1b` (295-314): training config/dataset description.
- `tab:f1b-training` (546-568): dataset tokens, steps, loss, VRAM.
- `tab:f1b-gate` (570-591): paired fast-gate pass@1 / CoT / truncation.
- `tab:f1b-tiers` (602-617): per-tier Base/F1b/F1c CoT columns.
- `sec:f1bresults` narrative (593-661), incl. the easy-tier 71.5% claim and the mandatory caveat.
- `sec:pending` `tab:pending` P6 row (894-898) and the F3 paragraph (910-915).
- Abstract F1b sentences (67-75), Conclusion F1b sentences (1088-1093), Limitations item on censoring (1020-1026).

### Exp 3 --- F1c-Guard16 (F1c with inference-time end-of-think guard, 16k)
- `sec:f1c` paired fast gate (663-702): pass@1, CoT, empty-CoT, wall speedup.
- `tab:f1b-tiers` (602-617): F1c CoT column and per-tier deltas.
- `sec:ood` (740-853): `tab:ood` (744-771), `tab:nothink` (815-831), conditional-on-CoT text (801-813).
- `tab:pending` P6 row (894-898): "F1c-v2 (`len_alpha=0.1` or end-of-think guard)".
- Abstract F1c/OOD sentences (76-105), Conclusion (1093-1099), Limitations item 7 (1063-1073).

### Exp 4 --- L4 Exp 4 (F3-Clean)
- If it produces an L4 checkpoint: `sec:loop` (381-468), `tab:loop-custom-v3` (384-403), `tab:loop-mcnemar` (405-422), `tab:loop-raw` (424-436), `fig:axes` (470-479), Limitations item on `custom_v3` (1044-1050).
- F3-clean corpus/training: `app:f3` (1190-1218), `tab:f3` (1193-1218), `tab:pending` F3 paragraph (910-915).
- `app:f4` (1220-1272): the conditional-GO gate explicitly requires an F3-clean checkpoint, so the F4 gate status (1266-1272) and `tab:f4` (1230-1256) notes may need updating.
- Abstract loop-axis sentences (60-66), Conclusion loop-axis sentences (1083-1088).

## Notes

- `main.tex` was not edited.
- Minor: entry keys `loshchilov2024ngpt` and `hao2024coconut` encode years that no longer match their `year` fields (2025). Keys are stable identifiers and were left unchanged.
