"""F1b: SFT "short-CoT" com os 339 problemas do F1a já resolvidos — 0 GPU, 0 CU.

O F1a já pagou a GPU: gerou 4-8 amostras por problema e rodou os testes no sandbox. O que sobrou, por
problema, é o trace CORRETO de menos tokens. Este script monta o dataset de SFT direto dessas amostras
salvas: não gera, não roda sandbox, só lê, escolhe e grava.

Seleção (SEER / shortest-correct), a mesma convenção de `lib/f1a.py:build_sft`:
1. resolvido no `nothink` com TODAS as amostras certas (`p_hat == 1.0`, o que `lib/f1a._solved` exige) vira
   exemplo de CoT vazia: a amostra certa mais curta do `nothink` (CoT vazia primeiro, se houver);
2. senão, a amostra certa mais curta entre `efficient`, `full`, `antitrunc_12k` e `antitrunc_20k`.
   A comparação é pelo total (CoT + resposta): pela CoT sozinha ganharia o trace que empurra o raciocínio
   para depois do fecho do bloco de raciocínio.
Só entram amostras com `passed=True` no sandbox, `truncated=False` e resposta não vazia.

Fontes (A100 + lab, deduplicadas por `source_idx`; o estágio não vem dentro da linha):
- `data/f1a/samples_<estágio>_*.jsonl` (A100);
- `results/lab_backup_2026-11-30/lab_collected_2026-11-30/f1a_lab/<estágio>_*.jsonl` (lab);
- `.../quality/shard*.jsonl` (estágio lido do `.meta.json` ao lado: todas as metas dizem `efficient`);
- `.../antitrunc_12k_out/*.jsonl` e `.../antitrunc_20k_out/*.jsonl`.
Sem os shards `quality/` a união não fecha os 339: eles contribuem problemas resolvidos que não aparecem
em nenhum outro arquivo.

Saídas (mesmo schema de `data/short_cot_sft.jsonl`, gravado em `lib/f1a.py:545-551`):
- `data/f1a/short_cot_sft_339.jsonl`;
- `data/f1a/stats_339.json`.

Uso:
  python scripts/build_f1a_sft_339.py --dry-run   # relatório, não grava nada
  python scripts/build_f1a_sft_339.py             # grava os dois arquivos
  python scripts/build_f1a_sft_339.py --verify    # relê o gravado e reconfere contagem/estágios/tokens
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

STAGES = ("nothink", "efficient", "full", "antitrunc_12k", "antitrunc_20k")
THINKING_STAGES = STAGES[1:]
N_SOLVED_EXPECTED = 339
EMPTY_COT_FRAC = 0.2  # igual a `lib/f1a.EMPTY_COT_FRAC`; aqui só informa o teto, nenhum exemplo é cortado
PROBLEMS_REL = Path("data/f1a/problems_v2.jsonl")
SFT_REL = Path("data/f1a/short_cot_sft_339.jsonl")
STATS_REL = Path("data/f1a/stats_339.json")
LAB_REL = Path("results/lab_backup_2026-11-30/lab_collected_2026-11-30")
ANTITRUNC_DIRS = (("antitrunc_12k_out", "antitrunc_12k"), ("antitrunc_20k_out", "antitrunc_20k"))
# Ordem exata das chaves gravadas por `lib/f1a.py` (mais o `samples_file`), conferida em --verify.
EXPECTED_KEYS = (
    "task_id", "problem", "cot", "answer", "n_cot_tokens", "n_total_tokens", "empty_cot", "stage",
    "p_hat", "n_correct", "mean_total_correct", "system", "user", "samples_file",
)

# Cópias literais de `lib/evals.py:251-277`; usadas só se o import de `lib.evals` falhar, e conferidas
# contra ele quando o import funciona (divergência aborta em vez de gravar prompt errado).
_FALLBACK_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
_FALLBACK_FORMAT_STARTER = (
    "You will use the following starter code to write the solution to the problem and enclose your code "
    "within delimiters."
)
_FALLBACK_FORMAT_PLAIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
    "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)


def _fallback_build_lcb_prompt(question_content: str, starter_code: str = "") -> str:
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {_FALLBACK_FORMAT_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {_FALLBACK_FORMAT_PLAIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def lcb_prompt_builder(repo_root: Path):
    """`(system, build_user)` do prompt de avaliação do LCB, vindos de `lib/evals.py`."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from lib.evals import LCB_SYSTEM_MESSAGE, _build_lcb_prompt
    except Exception as exc:  # noqa: BLE001 - sem dependências do eval: cai nos literais
        print(f"[f1b] AVISO: lib.evals indisponível ({type(exc).__name__}); usando literais locais.")
        return _FALLBACK_SYSTEM, _fallback_build_lcb_prompt
    if LCB_SYSTEM_MESSAGE != _FALLBACK_SYSTEM or _build_lcb_prompt("Q", "") != _fallback_build_lcb_prompt("Q", ""):
        raise SystemExit("[f1b] ERRO: os literais locais divergem de lib/evals.py; sincronize o script.")
    return LCB_SYSTEM_MESSAGE, _build_lcb_prompt


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _stage_from_meta(path: Path) -> str | None:
    meta = path.with_name(f"{path.stem}.meta.json")
    if not meta.exists():
        return None
    try:
        stage = json.loads(meta.read_text(encoding="utf-8")).get("stage")
    except (OSError, ValueError):
        return None
    return str(stage) if stage else None


def discover_sources(repo_root: Path) -> list[dict]:
    """Arquivos de amostras e o estágio de cada um (a linha gravada não registra o estágio)."""
    sources: list[dict] = []
    missing_meta: list[str] = []

    def add(path: Path, stage: str, how: str) -> None:
        sources.append({"path": path, "stage": stage, "stage_from": how})

    for path in sorted((repo_root / "data" / "f1a").glob("samples_*.jsonl")):
        stage = path.name.split("_")[1]
        if stage in STAGES:
            add(path, stage, "filename")
    lab = repo_root / LAB_REL
    for path in sorted((lab / "f1a_lab").glob("*.jsonl")):
        stage = path.name.split("_")[0]
        if stage in STAGES:
            add(path, stage, "filename")
    for path in sorted((lab / "quality").glob("shard*.jsonl")):
        stage = _stage_from_meta(path)
        if stage is None:
            missing_meta.append(_rel(path, repo_root))
            add(path, "efficient", "fallback")
        elif stage in STAGES:
            add(path, stage, "meta")
        else:
            print(f"[f1b] AVISO: {_rel(path, repo_root)} com estagio {stage!r} desconhecido; fora.")
    if missing_meta:
        print(f"[f1b] AVISO: {len(missing_meta)} shard(s) quality sem .meta.json legivel; assumindo "
              f"'efficient' (todas as metas presentes dizem efficient): {', '.join(missing_meta)}")
    for sub, stage in ANTITRUNC_DIRS:
        for path in sorted((lab / sub).glob("*.jsonl")):
            add(path, stage, "dirname")
    return sources


def load_rows(sources: list[dict], repo_root: Path):
    """`(pools, p_hats, per_stage_files, n_rows)`: pools[estágio][task_id] = amostras com procedência."""
    pools: dict = defaultdict(lambda: defaultdict(list))
    p_hats: dict = defaultdict(lambda: defaultdict(list))
    per_stage_files: dict = defaultdict(dict)
    n_rows = 0
    for src in sources:
        rel, stage = _rel(src["path"], repo_root), src["stage"]
        n_file = 0
        with src["path"].open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row.get("item_id") or f"taco/{row['source_idx']}")
                n_rows += 1
                n_file += 1
                p_hats[stage][tid].append(float(row.get("p_hat") or 0.0))
                for sample in row.get("samples") or ():
                    pools[stage][tid].append({**sample, "_file": rel})
        per_stage_files[stage][rel] = n_file
    return pools, p_hats, per_stage_files, n_rows


def is_usable(sample: dict) -> bool:
    """Amostra que pode virar exemplo: passou no sandbox, não truncou e tem resposta não vazia."""
    return (
        bool(sample.get("passed"))
        and not sample.get("truncated")
        and bool(str(sample.get("answer") or "").strip())
    )


def _tokens(sample: dict) -> int:
    return int(sample.get("n_total_tokens") or 0)


def select_examples(problems: list[dict], pools: dict, p_hats: dict, system: str, build_user):
    """Um exemplo por problema resolvido. Devolve `(exemplos, contadores)`."""
    examples: list[dict] = []
    fallbacks: list[str] = []
    flaky: list[str] = []
    skipped: list[str] = []
    for prob in problems:
        tid = prob["task_id"]
        stages_run = [s for s in STAGES if p_hats.get(s, {}).get(tid)]
        if not any(max(p_hats[s][tid]) > 0.0 for s in stages_run):
            continue
        chosen = None
        if "nothink" in stages_run and max(p_hats["nothink"][tid]) >= 1.0 - 1e-9:
            ok = [s for s in pools["nothink"][tid] if is_usable(s)]
            if ok:
                # CoT vazia de verdade primeiro: é o alvo do modo sem raciocínio.
                best = min(ok, key=lambda s: (bool(str(s.get("cot") or "").strip()), _tokens(s)))
                chosen = ("nothink", best, ok)
            else:
                fallbacks.append(tid)  # resolvido no nothink, mas sem amostra utilizável
        if chosen is None:
            cands = [(st, s) for st in THINKING_STAGES for s in pools[st].get(tid, ()) if is_usable(s)]
            if cands:
                stage, best = min(cands, key=lambda c: (_tokens(c[1]), c[0]))
                ok = [s for s in pools[stage][tid] if is_usable(s)]
                chosen = (stage, best, ok)
        if chosen is None:
            # Resolvido só em parte das amostras do `nothink` e sem nenhum trace com raciocínio: fica o
            # trace curto que passou. O `p_hat` gravado mostra que é acerto instável, não solução garantida.
            ok = [s for s in pools["nothink"].get(tid, ()) if is_usable(s)]
            if ok:
                best = min(ok, key=lambda s: (bool(str(s.get("cot") or "").strip()), _tokens(s)))
                chosen = ("nothink", best, ok)
                flaky.append(tid)
        if chosen is None:
            skipped.append(tid)
            continue
        stage, best, ok = chosen
        cot = str(best.get("cot") or "")
        examples.append(
            {
                "task_id": tid,
                "problem": prob["problem"],
                "cot": cot,
                "answer": best["answer"],
                "n_cot_tokens": int(best.get("n_cot_tokens") or 0),
                "n_total_tokens": _tokens(best),
                "empty_cot": not cot.strip(),
                "stage": stage,
                # pior->melhor observado por estágio: o mesmo problema pode ter rodado em vários shards.
                "p_hat": {s: max(p_hats[s][tid]) for s in stages_run},
                "n_correct": len(ok),
                "mean_total_correct": round(statistics.mean(_tokens(s) for s in ok), 1),
                "system": system,
                "user": build_user(prob["problem"], ""),
                "samples_file": best["_file"],
            }
        )
    counters = {"fallbacks": fallbacks, "skipped": skipped, "flaky": flaky}
    return examples, counters


def _p90(values: list[int]) -> int:
    """Percentil 90 por posto mais próximo (sem interpolação, para casar com um relatório manual)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)]


def _len_stats(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 1),
        "p90": _p90(values),
        "max": max(values),
    }


def build_stats(examples: list[dict], problems: list[dict], pools: dict, p_hats: dict,
                per_stage_files: dict, n_rows: int, counters: dict, sources: list[dict]) -> dict:
    solved = {p["task_id"] for p in problems if any(p_hats.get(s, {}).get(p["task_id"]) and
                                                   max(p_hats[s][p["task_id"]]) > 0.0 for s in STAGES)}
    per_stage = {}
    for stage in STAGES:
        passed = trunc = empty = 0
        for tid in p_hats.get(stage, {}):
            for s in pools[stage].get(tid, ()):
                if s.get("passed"):
                    passed += 1
                    trunc += bool(s.get("truncated"))
                    empty += not str(s.get("answer") or "").strip()
        per_stage[stage] = {
            "n_rows": sum(n for rel, n in per_stage_files.get(stage, {}).items()),
            "n_files": len(per_stage_files.get(stage, {})),
            "n_problems": len(p_hats.get(stage, {})),
            "n_problems_solved": sum(max(v) > 0.0 for v in p_hats.get(stage, {}).values()),
            "n_passing_samples": passed,
            "n_passing_truncated": trunc,
            "n_passing_empty_answer": empty,
        }
    thinking = [e for e in examples if not e["empty_cot"]]
    empties = len(examples) - len(thinking)
    max_empty = int(EMPTY_COT_FRAC / (1 - EMPTY_COT_FRAC) * len(thinking)) if thinking else 0
    paired = [1 - e["n_total_tokens"] / e["mean_total_correct"] for e in thinking
              if e["n_correct"] >= 2 and e["mean_total_correct"]]
    totals = [e["n_total_tokens"] for e in examples]
    return {
        "config": {
            "problems": PROBLEMS_REL.as_posix(),
            "selection": "seer_shortest_correct",
            "n_solved_expected": N_SOLVED_EXPECTED,
            "empty_cot_frac_policy": EMPTY_COT_FRAC,
            "stages": list(STAGES),
            "sources": {_rel(s["path"], PROBLEMS_REL.parents[2]): s["stage"] for s in sources},
        },
        "n_rows_read": n_rows,
        "n_problems_available": len(problems),
        "n_solved_union": len(solved),
        "n_examples": len(examples),
        "examples_by_stage": dict(Counter(e["stage"] for e in examples)),
        "empty_cot": {
            "n": empties,
            "frac_of_examples": round(empties / len(examples), 4) if examples else 0.0,
            "frac_vs_thinking": round(empties / len(thinking), 4) if thinking else 0.0,
            "cap_20pct_would_cut": max(0, empties - max_empty),
            "cut_applied": 0,
        },
        "tokens": {
            "total_all_examples": _len_stats(totals),
            "total_thinking": _len_stats([e["n_total_tokens"] for e in thinking]),
            "cot_thinking": _len_stats([e["n_cot_tokens"] for e in thinking]),
        },
        "n_over_4096_total_tokens": sum(t > 4096 for t in totals),
        "n_over_8192_total_tokens": sum(t > 8192 for t in totals),
        "reduction_vs_correct_samples": round(statistics.mean(paired), 4) if paired else 0.0,
        "per_stage_samples": per_stage,
        "discarded": {
            "n_solved_without_usable_sample": len(counters["skipped"]),
            "task_ids_solved_without_usable_sample": counters["skipped"],
            "n_nothink_fallback_to_thinking": len(counters["fallbacks"]),
            "task_ids_nothink_fallback": counters["fallbacks"],
            "n_flaky_nothink_examples": len(counters["flaky"]),
            "task_ids_flaky_nothink": counters["flaky"],
        },
        "checks": {
            "n_solved_union_is_339": len(solved) == N_SOLVED_EXPECTED,
            "n_examples_eq_solved_minus_unusable": len(examples) == len(solved) - len(counters["skipped"]),
            "one_example_per_problem": len({e["task_id"] for e in examples}) == len(examples),
            "all_answers_non_empty": all(e["answer"].strip() for e in examples),
            "all_problems_have_tests": all(len(p.get("tests") or ()) >= 5 for p in problems
                                           if p["task_id"] in {e["task_id"] for e in examples}),
            "empty_cot_matches_cot": all(e["empty_cot"] == (not e["cot"].strip()) for e in examples),
        },
    }


def _load_problems(repo_root: Path) -> list[dict]:
    with (repo_root / PROBLEMS_REL).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Monta o SFT short-CoT dos 339 problemas resolvidos do F1a.")
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="só o relatório, não grava")
    ap.add_argument("--verify", action="store_true", help="relê o que foi gravado e reconfere")
    args = ap.parse_args()
    repo_root = args.repo_root or Path(__file__).resolve().parent.parent
    if args.verify:
        raise SystemExit(verify(repo_root))

    system, build_user = lcb_prompt_builder(repo_root)
    problems = _load_problems(repo_root)
    sources = discover_sources(repo_root)
    print(f"[f1b] {len(sources)} arquivos de amostras em {len({s['stage'] for s in sources})} estágios.")
    pools, p_hats, per_stage_files, n_rows = load_rows(sources, repo_root)
    print(f"[f1b] {n_rows} linhas lidas; {len(problems)} problemas em {PROBLEMS_REL.as_posix()}.")

    examples, counters = select_examples(problems, pools, p_hats, system, build_user)
    stats = build_stats(examples, problems, pools, p_hats, per_stage_files, n_rows, counters, sources)
    if stats["n_solved_union"] != N_SOLVED_EXPECTED:
        print(f"[f1b] AVISO: união resolvida = {stats['n_solved_union']} (esperado {N_SOLVED_EXPECTED}).")

    sft_path, stats_path = repo_root / SFT_REL, repo_root / STATS_REL
    print(f"[f1b] {len(examples)} exemplos | por estágio: {stats['examples_by_stage']}")
    print(f"[f1b] tokens totais: {stats['tokens']['total_all_examples']}")
    print(f"[f1b] CoT (com raciocínio): {stats['tokens']['cot_thinking']}")
    print(f"[f1b] descartes: {stats['discarded']['n_solved_without_usable_sample']} sem amostra usável, "
          f"{stats['discarded']['n_nothink_fallback_to_thinking']} fallback nothink->thinking")
    if args.dry_run:
        print("[f1b] --dry-run: nada gravado.")
        return
    sft_path.parent.mkdir(parents=True, exist_ok=True)
    with sft_path.open("w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[f1b] gravados {_rel(sft_path, repo_root)} e {_rel(stats_path, repo_root)}")
    raise SystemExit(verify(repo_root))


def verify(repo_root: Path) -> int:
    """Relê os arquivos gravados e reconfere tudo de forma independente do build."""
    sft_path, stats_path = repo_root / SFT_REL, repo_root / STATS_REL
    with sft_path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    ids = {p["task_id"] for p in _load_problems(repo_root)}
    by_stage = dict(Counter(r["stage"] for r in rows))
    checks = {
        "n_examples_matches_solved_minus_unusable": len(rows) == (
            stats["n_solved_union"] - stats["discarded"]["n_solved_without_usable_sample"]
        ),
        "n_solved_union_is_339": stats["n_solved_union"] == N_SOLVED_EXPECTED,
        "unique_task_ids": len({r["task_id"] for r in rows}) == len(rows),
        "all_ids_in_problems_v2": all(r["task_id"] in ids for r in rows),
        "schema_keys_exact": all(tuple(r) == EXPECTED_KEYS for r in rows),
        "answers_non_empty": all(r["answer"].strip() for r in rows),
        "empty_cot_matches_cot": all(r["empty_cot"] == (not r["cot"].strip()) for r in rows),
        "stages_known": all(r["stage"] in STAGES for r in rows),
        "system_user_present": all(r["system"].strip() and r["user"].strip() for r in rows),
        "stats_count_matches": stats["n_examples"] == len(rows),
        "stats_stage_matches": stats["examples_by_stage"] == by_stage,
        "stats_tokens_match": stats["tokens"]["total_all_examples"] == _len_stats([r["n_total_tokens"] for r in rows]),
    }
    for name, ok in checks.items():
        print(f"[verify] {'OK  ' if ok else 'FALHA'} {name}")
    print(f"[verify] {len(rows)} exemplos | estágios: {by_stage}")
    print(f"[verify] tokens totais: {_len_stats([r['n_total_tokens'] for r in rows])}")
    for row in (rows[0], next((r for r in rows if r["stage"] == "nothink"), rows[0])):
        head = row["answer"].replace("\n", " ")[:90]
        print(f"[verify] ex {row['task_id']} stage={row['stage']} cot={row['n_cot_tokens']} "
              f"total={row['n_total_tokens']} empty={row['empty_cot']} ans={head!r}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    main()
