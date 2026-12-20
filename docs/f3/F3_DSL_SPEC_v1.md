# F3 DSL Spec v1 — Telegraphic-Symbolic CoT (2026-12-16)

Status: **Step-1 spec, empirically grounded in `docs/status/F3_TOKENIZER_AUDIT_2026-12-16.md`** (companion audit, same run). No training is authorized by this document alone; F3a corpus construction requires the human checkpoint noted in `VISAO_GERAL.md`.

## 1. Format

Reasoning inside `<think>...</think>` uses short labeled blocks. A block marker must be the cheapest measured line-start form in Dory's tokenizer (audit §4): `spec:` `goal:` `inv:` `ALGO:` `edge:` `chk:` (plus `step:` / `CASE:` when used). Each marker begins a new line; content follows on the same line (telegraphic) or following lines until the next marker.

```
spec: inp -> out; constr <= ...
goal: ret ... iff ...
inv: ...
ALGO: init ...; loop: ...; ret ...
edge: empty; n=1; dup; overflow
CASE: a: ... -> ...
chk: ex: ... => ok; neg: ... => fail
step: next: ...
```

This skeleton is illustrative of the *syntax only* — it is not a measured trace and carries no empirical length claim.

## 2. Block semantics

| marker | meaning | content rule |
|---|---|---|
| `spec:` | restated problem spec | telegraphic nouns/relations only; no prose |
| `goal:` | what the code must return | one line, `->`/`=>` relations |
| `inv:` | loop/data invariant claimed | must be checkable in chk: |
| `ALGO:` | algorithm sketch | steps separated by `;`, `init`/`loop`/`ret` keywords |
| `edge:` | edge cases enumerated | comma list, telegraphic |
| `CASE:` | case split | one case per line: `case: cond -> outcome` |
| `chk:` | verification | concrete example(s) traced by hand + negative case |
| `step:` | next action / continuation | only when reasoning continues past one block-set |

## 3. Rewrite rules (only measured 1-token-or-cheaper wins)

Every rule below was applied in the audit estimator only because its replacement is strictly cheaper than the source phrase in Dory's tokenizer (standalone counts in audit §3/§6). Rules that failed the measurement were rejected and are listed in audit §6 — they must not be used.

| # | verbose source | DSL form | Dory tok (src → dst) | kind |
|---|---|---|---|---|
| 1 | it is important to note that | `note:` | 6 → 2 | replace |
| 2 | we need to think about | `` | 5 → 0 | delete |
| 3 | let's think about | `` | 4 → 0 | delete |
| 4 | for each element | `each` | 3 → 1 | replace |
| 5 | in other words, | `` | 4 → 0 | delete |
| 6 | let us consider | `let:` | 3 → 2 | replace |
| 7 | if and only if | `iff` | 4 → 1 | replace |
| 8 | let's consider | `let:` | 3 → 2 | replace |
| 9 | make sure that | `chk:` | 3 → 2 | replace |
| 10 | we initialize | `init` | 2 → 1 | replace |
| 11 | let me think | `` | 3 → 0 | delete |
| 12 | suppose that | `given:` | 3 → 2 | replace |
| 13 | let's think | `` | 3 → 0 | delete |
| 14 | in order to | `to` | 3 → 1 | replace |
| 15 | we need to | `need:` | 3 → 2 | replace |
| 16 | we can use | `use:` | 3 → 2 | replace |
| 17 | actually, | `` | 3 → 0 | delete |
| 18 | therefore | `so` | 2 → 1 | replace |
| 19 | we should | `must` | 2 → 1 | replace |
| 20 | such that | `:` | 2 → 1 | replace |
| 21 | for each | `each` | 2 → 1 | replace |
| 22 | hold on | `` | 2 → 0 | delete |
| 23 | for all | `all` | 2 → 1 | replace |
| 24 | however | `but` | 2 → 1 | replace |
| 25 | we must | `must` | 2 → 1 | replace |
| 26 | we can | `can` | 2 → 1 | replace |
| 27 | wait, | `` | 2 → 0 | delete |
| 28 | okay, | `` | 3 → 0 | delete |
| 29 | hence | `so` | 2 → 1 | replace |
| 30 | hmm, | `` | 3 → 0 | delete |

Concept-level cheapest forms (audit §3) recommended for generated DSL text:

| concept | recommended form | tok | alternatives measured |
|---|---|---|---|
| for each element | `each` | 1 | verbose `for each element`=3; telegraphic `each`=1; ascii/math `∀∈`=4; CJK `每`=1 |
| time complexity | `O()` | 2 | verbose `time complexity`=2; telegraphic `O()`=2; ascii/math `O(n)`=3; CJK `复杂度`=3 |
| space complexity | `mem` | 1 | verbose `space complexity`=2; telegraphic `mem`=1; ascii/math `O(1)`=4; CJK `空间复杂度`=5 |
| if and only if | `iff` | 1 | verbose `if and only if`=4; telegraphic `iff`=1; ascii/math `<=>`=2; CJK `若且唯若`=4 |
| therefore | `so` | 1 | verbose `therefore`=2; telegraphic `so`=1; ascii/math `=>`=1; CJK `所以`=1 |
| because (causal arrow) | `bec` | 1 | verbose `because`=1; telegraphic `bec`=1; ascii/math `->`=1; CJK `因为`=1 |
| check edge case | `edge:` | 2 | verbose `check edge case`=3; telegraphic `edge:`=2; ascii/math `chk edge`=2; CJK `检查边界`=5 |
| initialize | `init` | 1 | verbose `initialize`=1; telegraphic `init`=1; ascii/math `:=0`=2; CJK `初始化`=3 |
| return | `ret` | 1 | verbose `return`=1; telegraphic `ret`=1; ascii/math `->>`=2; CJK `返回`=1 |
| iterate over | `loop` | 1 | verbose `iterate over`=2; telegraphic `loop`=1; ascii/math `for:`=2; CJK `遍历`=2 |
| for all | `all` | 1 | verbose `for all`=2; telegraphic `all`=1; ascii/math `∀`=2; CJK `对所有`=2 |
| there exists | `ex` | 1 | verbose `there exists`=2; telegraphic `ex`=1; ascii/math `∃`=2; CJK `存在`=1 |
| not equal | `ne` | 1 | verbose `not equal`=2; telegraphic `ne`=1; ascii/math `!=`=1; CJK `不等`=2 |
| less than or equal | `le` | 1 | verbose `less than or equal`=4; telegraphic `le`=1; ascii/math `<=`=1; CJK `小于等于`=4 |
| greater than or equal | `ge` | 1 | verbose `greater than or equal`=4; telegraphic `ge`=1; ascii/math `>=`=1; CJK `大于等于`=4 |
| implies | `imp` | 1 | verbose `implies`=1; telegraphic `imp`=1; ascii/math `=>`=1; CJK `蕴含`=4 |
| equivalent | `equiv` | 1 | verbose `equivalent`=1; telegraphic `equiv`=1; ascii/math `<=>`=2; CJK `等价`=2 |
| logical and | `&` | 1 | verbose `and`=1; telegraphic `&`=1; ascii/math `∧`=2; CJK `且`=1 |
| logical or | `\|` | 1 | verbose `or`=1; telegraphic `\|`=1; ascii/math `∨`=2; CJK `或`=1 |
| logical not | `!` | 1 | verbose `not`=1; telegraphic `!`=1; ascii/math `¬`=2; CJK `非`=1 |
| empty case | `empty` | 1 | verbose `empty case`=2; telegraphic `empty`=1; ascii/math `∅`=2; CJK `空情况`=2 |
| base case | `base` | 1 | verbose `base case`=2; telegraphic `base:`=2; ascii/math `base`=1; CJK `基础情形`=5 |
| sort ascending | `sort ascending` | 2 | verbose `sort ascending`=2; telegraphic `sort↑`=4; ascii/math `sort_asc`=3; CJK `升序排序`=4 |
| deduplicate | `dedup` | 2 | verbose `deduplicate`=3; telegraphic `dedup`=2; ascii/math `uniq`=2; CJK `去重`=2 |
| loop invariant | `inv` | 1 | verbose `loop invariant`=2; telegraphic `INV:`=3; ascii/math `inv`=1; CJK `不变量`=3 |
| specification | `spec` | 1 | verbose `specification`=2; telegraphic `SPEC:`=3; ascii/math `spec`=1; CJK `规格说明`=3 |
| algorithm | `algorithm` | 1 | verbose `algorithm`=1; telegraphic `ALGO:`=3; ascii/math `algo`=2; CJK `算法`=2 |
| verify step | `chk` | 1 | verbose `verify`=1; telegraphic `CHK:`=3; ascii/math `chk`=1; CJK `验证`=2 |
| for example | `例如` | 1 | verbose `for example`=2; telegraphic `e.g.`=3; ascii/math `ex:`=2; CJK `例如`=1 |
| however | `but` | 1 | verbose `however`=2; telegraphic `but`=1; ascii/math `;`=1; CJK `然而`=1 |
| actually | `act` | 1 | verbose `actually`=2; telegraphic `act`=1; ascii/math `:=`=1; CJK `其实`=1 |
| wait / reconsider | `?` | 1 | verbose `wait`=1; telegraphic `?`=1; ascii/math `??`=1; CJK `等一下`=2 |
| notice that | `note` | 1 | verbose `notice that`=2; telegraphic `note:`=2; ascii/math `note`=1; CJK `注意`=1 |
| check whether | `if?` | 2 | verbose `check if`=2; telegraphic `if?`=2; ascii/math `if:`=2; CJK `检查是否`=5 |
| we need to | `must` | 1 | verbose `we need to`=3; telegraphic `need:`=2; ascii/math `must`=1; CJK `需要`=1 |
| we can use | `use` | 1 | verbose `we can use`=3; telegraphic `use:`=2; ascii/math `use`=1; CJK `使用`=1 |
| let us consider | `let:` | 2 | verbose `let us consider`=3; telegraphic `let:`=2; ascii/math `given:`=2; CJK `考虑`=2 |
| solution | `ans` | 1 | verbose `solution`=1; telegraphic `ans:`=2; ascii/math `ans`=1; CJK `答案`=1 |
| input | `inp` | 1 | verbose `input`=1; telegraphic `inp`=1; ascii/math `in:`=2; CJK `输入`=1 |
| output | `out` | 1 | verbose `output`=1; telegraphic `out`=1; ascii/math `out:`=2; CJK `输出`=2 |
| constraint | `<=` | 1 | verbose `constraint`=1; telegraphic `constr`=2; ascii/math `<=`=1; CJK `约束`=2 |
| proof | `pf` | 1 | verbose `proof`=1; telegraphic `pf`=1; ascii/math `QED`=2; CJK `证明`=1 |
| by contradiction | `contra` | 1 | verbose `by contradiction`=2; telegraphic `contra`=1; ascii/math `⊥`=3; CJK `反证`=2 |
| modulo | `mod` | 1 | verbose `modulo`=2; telegraphic `mod`=1; ascii/math `%`=1; CJK `取模`=2 |
| sum over all | `Σ` | 1 | verbose `sum over all`=3; telegraphic `Σ`=1; ascii/math `sum`=1; CJK `求和`=2 |
| product over all | `Π` | 1 | verbose `product over all`=3; telegraphic `Π`=1; ascii/math `prod`=1; CJK `连乘`=3 |
| in the set | `∈` | 2 | verbose `in the set`=3; telegraphic `∈set`=3; ascii/math `∈`=2; CJK `属于`=2 |
| edge cases (plural) | `edge` | 1 | verbose `edge cases`=2; telegraphic `edges:`=2; ascii/math `edge`=1; CJK `边界情况`=3 |

Hard rules:

- `=>` = implication/conclusion only; `->` = maps-to/returns/causes only; `<=>`/`iff` = equivalence only. Never interchange them (audit §3 shows `<=>` may cost more than `iff` — use the cheaper measured form for that concept).
- `!=`, `<=`, `>=` (ASCII, 1 tok measured) are preferred over their Unicode counterparts unless the concept table shows the Unicode form uniquely cheapest (e.g. a measured 1-token `≤`).
- No filler: hesitation openers (`let's think`, `wait,`, `actually,`, …) are deleted, never translated.
- CJK forms are allowed ONLY where the measured cost is strictly below the ASCII/telegraphic form for that concept (audit §3); a CJK marker must appear in the reverse dictionary (§4) before use.
- Numbers, identifiers, and code fragments stay verbatim ASCII.

## 4. Reverse-readability (deterministic expansion)

The DSL is a *compression of the trace surface*, not a cipher: every DSL token form maps back to exactly one expansion via the tables in §3 (concept table) and §3 rules (phrase table). Expansion is deterministic: longest-match first, markers (§2) are structural and never expand to prose, `=>`→"therefore/implies" per §3 context rule, `->`→"returns/maps to". A trace is F3-valid only if (a) it parses block-by-block per §2, (b) every form used appears in the measured tables, and (c) expansion yields grammatical telegraphic English with the same claims.

## 5. Estimated headroom on the 338 F1a traces (measured estimator, conservative)

- Original think tokens: **1,037,365**.
- filler-deletion only: **1,023,974** (1.29% saved, 13,391 tokens).
- phrase-replacement only: **1,020,335** (1.64% saved, 17,030 tokens).
- combined (delete + replace): **1,020,129** (1.66% saved, 17,236 tokens).
- De-duplicated verbose-phrase load: 2.42% of think tokens — the lexical ceiling for phrase substitution alone on existing texts.
- A trained F3 model additionally drops English syntax (articles, auxiliaries, clause structure), so generation-length savings *can* exceed the lexical estimator — but that excess is a hypothesis to be tested at the F3 gate, not a number licensed by this audit.

## 6. Anti-benchmaxxing / F3 gate criteria (all must hold)

F3 passes only if, on **OOD** benchmarks (`HE+` / `MBPP+`, held out from any F3 SFT data), with identical decoding settings to the F1b/F1c English short-CoT baselines:

1. **Pareto shift:** the (accuracy × mean-tokens) point lies strictly left of both F1b and F1c — i.e. NO accuracy loss at equal-or-fewer tokens, OR equal accuracy with ≥30% fewer mean think tokens. A token saving bought with an accuracy drop below the F1 frontier is a FAIL, not a win.
2. **No in-domain-only win:** gains must appear on OOD `HE+`/`MBPP+`; an improvement confined to the F1a/TACO-style distribution is a FAIL (benchmaxxing guard).
3. **No truncation gaming:** empty-think rate, truncation rate, and answer-extraction failure rate must each be ≤ the F1b/F1c rates; savings from emitting empty/shorter-but-wrong traces are a FAIL.
4. **Per-task accounting:** report mean/median/p95 think tokens *per solved and per unsolved task* separately (no hiding verbosity on failures), plus the full accuracy×tokens frontier, not a single point.
5. **Format validity:** ≥99% of sampled F3 traces parse per §2 and use only forms in the measured tables (§3); traces requiring unmeasured symbols are invalid generations, counted as failures.
6. **Contamination discipline:** F3 corpus tasks disjoint from `HE+`/`MBPP+` (and their canaries); any overlap voids the gate run.
7. **Reversibility spot-check:** a random 50-trace sample expands (§4) to the same claims with no semantic drift (human or independent-model adjudication, recorded).

If any criterion fails: revert to F1b/F1c English short-CoT (keep the audit + this spec as the record of why). Do not tune the gate thresholds post-hoc to pass a finished run.

## 7. Next steps (not authorized here)

- F3a: build DSL corpus by deterministic rewrite of verified F1a CoTs using §3 rules only; validate parse-rate and expansion round-trip.
- F3 SFT + gate eval exactly per §6. DSL-token additions to the vocabulary (VISAO F3 row) are out of scope for v1: v1 uses only existing Dory tokens, since audit §3 shows existing 1-token forms already dominate.

