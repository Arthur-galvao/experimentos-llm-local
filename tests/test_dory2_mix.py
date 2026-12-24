"""Testes em CPU para piloto SFT pareado (`lib.dory2_mix` e `scripts.dory2_mix`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from lib.dory2_data import BuildConfig, sha256_file
from lib.dory2_mix import build_paired_sft_mix, is_blank_think
from scripts import dory2_mix as cli


def _row(
    task_id: str,
    prompt: str,
    *,
    reasoning: str,
    content: str = "print(1)",
    completion_tokens: int = 50,
    loops: int = 2,
    passed: bool = True,
    benchmark: str = "taco",
    seed: int = 42,
) -> dict:
    return {
        "task_id": task_id,
        "benchmark": benchmark,
        "arm": f"dory2_L{loops}_last",
        "seed": seed,
        "passed": passed,
        "prompt_tokens": 30,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": 0 if not reasoning.strip() else 20,
        "elapsed_s": 0.2,
        "truncated": False,
        "empty": False,
        "model": "dory",
        "loops": loops,
        "kv_mode": "last_loop",
        "prompt": prompt,
        "content": content,
        "reasoning": reasoning,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_paired_mix_fixes_ids_split_reports_coverage_loss_and_preserves_raw(tmp_path: Path) -> None:
    leaked_prompt = (
        "Given an array of n positive integers compute the maximum subarray sum modulo "
        "ten thousand and seven for all queries efficiently"
    )
    rollouts = _write_jsonl(
        tmp_path / "taco_rollouts.jsonl",
        [
            # t1: tem nothink mais curto (20 tok) e think (60 tok) -> baseline escolhe nothink, no_nothink escolhe think
            _row("taco/1", "Read x and print 2*x.", reasoning="", completion_tokens=20, seed=42),
            _row("taco/1", "Read x and print 2*x.", reasoning="Multiply by two.", completion_tokens=60, seed=43),
            # t2: só passa com think -> ambos escolhem o mesmo trace think
            _row("taco/2", "Read a, b and print a+b.", reasoning="Add a and b.", completion_tokens=45, seed=42),
            # t3: só passa com nothink -> entra no baseline unpaired, mas gera perda de cobertura no pareado
            _row("taco/3", "Print hello world.", reasoning="", completion_tokens=10, seed=42),
            # t4: ambos com think (mais um item para exercitar split train/val)
            _row("taco/4", "Read n and print n*n.", reasoning="Square n.", completion_tokens=40, seed=42),
            # t5: vaza holdout por 13-gram -> deve ser bloqueado em ambos os braços
            _row("taco/5", leaked_prompt + " right now.", reasoning="Solve queries.", completion_tokens=50, seed=42),
        ],
    )
    holdout = _write_jsonl(tmp_path / "holdout.jsonl", [{"task_id": "lcb/99", "prompt": leaked_prompt}])
    raw_sha_before = sha256_file(rollouts)

    out_dir = tmp_path / "mix_out"
    report = build_paired_sft_mix(
        [rollouts],
        out_dir,
        config=BuildConfig(train_sources=("taco",), val_ratio=0.35, split_seed=42),
        holdout_paths=[holdout],
    )

    # Dados brutos intactos
    assert sha256_file(rollouts) == raw_sha_before

    # Unpaired vs paired e perda de cobertura
    assert report["unpaired"]["baseline_count"] == 4  # t1, t2, t3, t4 (t5 bloqueado por holdout)
    assert report["unpaired"]["no_nothink_count"] == 3  # t1, t2, t4
    assert report["paired"]["common_count"] == 3
    assert report["paired"]["dropped_from_baseline_count"] == 1
    assert report["paired"]["coverage_loss_vs_baseline_pct"] == 25.0
    assert report["paired"]["baseline_blank_think_count"] == 1  # t1 no baseline
    assert report["paired"]["no_nothink_blank_think_count"] == 0
    assert report["paired"]["differing_completion_count"] == 1  # t1 difere entre braços
    assert report["anti_leakage"]["holdout_rejected_baseline"]["holdout_prompt_ngram"] == 1
    assert report["anti_leakage"]["holdout_rejected_no_nothink"]["holdout_prompt_ngram"] == 1

    # Mesmos IDs e mesmo split train/val nos dois braços
    b_train = _read_jsonl(out_dir / "baseline" / "train.jsonl")
    b_val = _read_jsonl(out_dir / "baseline" / "val.jsonl")
    t_train = _read_jsonl(out_dir / "no_nothink" / "train.jsonl")
    t_val = _read_jsonl(out_dir / "no_nothink" / "val.jsonl")

    assert [r["task_id"] for r in b_train] == [r["task_id"] for r in t_train]
    assert [r["task_id"] for r in b_val] == [r["task_id"] for r in t_val]
    assert set(r["task_id"] for r in b_train).isdisjoint(r["task_id"] for r in b_val)
    assert all(not is_blank_think(r["completion"]) for r in t_train + t_val)
    assert any(is_blank_think(r["completion"]) for r in b_train + b_val)


def test_cli_runs_and_complies_with_test_critical_ast_guard(tmp_path: Path) -> None:
    rollouts = _write_jsonl(
        tmp_path / "r.jsonl",
        [
            _row("taco/1", "Prompt one.", reasoning="", completion_tokens=15),
            _row("taco/1", "Prompt one.", reasoning="Step one.", completion_tokens=35),
        ],
    )
    out_dir = tmp_path / "cli_out"
    rc = cli.main(["--rollouts", str(rollouts), "--out-dir", str(out_dir), "--val-ratio", "0.0"])
    assert rc == 0
    report = json.loads((out_dir / "paired_report.json").read_text(encoding="utf-8"))
    assert report["paired"]["common_count"] == 1
    assert report["paired"]["no_nothink_blank_think_count"] == 0

    sf = Path(__file__).resolve().parent.parent / "scripts" / "dory2_mix.py"
    tree = ast.parse(sf.read_text(encoding="utf-8"), filename=str(sf))
    has_main = any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    ifs = [n for n in tree.body if isinstance(n, ast.If)]
    assert has_main and len(ifs) == 1
    assert "__name__" in ast.unparse(ifs[0].test) and "__main__" in ast.unparse(ifs[0].test)
