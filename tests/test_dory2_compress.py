"""Minimal offline unit tests with small doubles for Dory2 compression interfaces."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lib.dory2_compress as dc
from scripts import dory2_compress as cli
from lib.dory2_compress import (
    C0_FULL,
    C8_DROP,
    compress_states,
    evaluate_samples,
    load_jsonl_samples,
    load_npy_sample,
    parse_ratio_or_fraction,
    permute_sample,
    synthetic_cot_sample,
    synthetic_grid,
    target_slots,
)


def test_budget_ratio_parser_and_required_controls() -> None:
    assert [target_slots(8, f) for f in (0.0, 0.5, 0.75, 1.0)] == [8, 4, 2, 1]
    assert target_slots(7, 0.5) == 3
    assert parse_ratio_or_fraction("1:1") == pytest.approx(0.0)
    assert parse_ratio_or_fraction("2:1") == pytest.approx(0.5)
    assert parse_ratio_or_fraction("2.5:1") == pytest.approx(0.60)
    assert parse_ratio_or_fraction("2.5") == pytest.approx(0.60)
    assert parse_ratio_or_fraction("4:1") == pytest.approx(0.75)
    assert [target_slots(20, f) for f in (0.0, 0.5, 0.6, 0.75)] == [20, 10, 8, 5]
    x = np.arange(24, dtype=np.float64).reshape(8, 3) + 1.0
    assert compress_states(x, 4, C0_FULL)["verbatim_position_coverage"] == 1.0
    assert len(compress_states(x, 4, C8_DROP)["vec"]) == 0
    assert compress_states(x, 4, "uniform_preserved")["span_coverage"] == 1.0
    assert compress_states(x, 4, "random_drop", seed=3)["span_coverage"] == pytest.approx(0.5)
    assert np.array_equal(compress_states(x, 4, "truncate_tail")["pos"], np.arange(4.0))


def test_low_high_redundancy_and_permutation_controls() -> None:
    high = synthetic_cot_sample(18, 12, 7, "high")
    low = synthetic_cot_sample(18, 12, 7, "low")

    def adjacent_cosine(x: np.ndarray) -> float:
        return float(np.mean([x[i] @ x[i + 1] / (np.linalg.norm(x[i]) * np.linalg.norm(x[i + 1])) for i in range(len(x) - 1)]))

    assert adjacent_cosine(high) > adjacent_cosine(low)
    sample = permute_sample({"vec": high[:6].copy(), "seed": 7, "replicate": 0, "regime": "high"})
    assert sample["permuted"] is True
    assert sorted(sample["permutation"]) == list(range(6))
    assert all(any(np.allclose(row, base) for base in high[:6]) for row in sample["vec"])
    assert np.array_equal(permute_sample({"vec": high[:6], "seed": 7, "replicate": 0})["permutation"], sample["permutation"])


def test_synthetic_grid_pairs_exact_vectors_across_arms(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = synthetic_grid([6], [7], 4, ["low"], n_samples=1, permute_order=True)[0]
    expected = sample["vec"].copy()
    seen: dict[str, np.ndarray] = {}
    original = dc.compress_states

    def spy(x: np.ndarray, slots: int, arm: str, seed: int = 0) -> dict:
        seen[arm] = np.asarray(x).copy()
        return original(x, slots, arm, seed)

    monkeypatch.setattr(dc, "compress_states", spy)
    evaluate_samples([sample], [0.5], seed=7)
    assert set(seen) == set(dc.ALL_ARMS)
    assert all(np.array_equal(vec, expected) for vec in seen.values())


def test_grouped_mean_interval_realized_ratio_and_uniform_baseline() -> None:
    rng = np.random.default_rng(3)
    samples = []
    for replicate in range(2):
        vec = rng.normal(size=(6, 5)) + np.linspace(0.0, 1.0, 6)[:, None]
        samples.append({"vec": vec, "seed": 11, "replicate": replicate, "regime": "low", "length": 6, "permuted": False})
    report = evaluate_samples(samples, [0.5], seed=11)
    cells = {(c["arm"], c["regime"], c["length"]): c for c in report["cells"]}
    uniform = cells[("uniform_preserved", "low", 6)]
    assert uniform["n"] == 2 and uniform["paired_n"] == 2
    assert uniform["realized_ratio"] == pytest.approx(2.0)
    vec25 = rng.normal(size=(10, 5)) + np.linspace(0.0, 1.0, 10)[:, None]
    report25 = evaluate_samples([{"vec": vec25, "seed": 11, "replicate": 0, "regime": "low", "length": 10, "permuted": False}], [0.6], seed=11)
    cell25 = next(c for c in report25["cells"] if c["arm"] == "uniform_preserved")
    assert cell25["slots_target"] == pytest.approx(4.0)
    assert cell25["realized_ratio"] == pytest.approx(2.5)
    assert uniform["recovery_ci95_lo"] <= uniform["recovery"] <= uniform["recovery_ci95_hi"]
    assert uniform["recovery_min"] <= uniform["recovery"] <= uniform["recovery_max"]
    assert uniform["uniform_delta"] == pytest.approx(0.0)
    assert cells[(C0_FULL, "low", 6)]["recovery"] == pytest.approx(1.0)
    assert cells[(C8_DROP, "low", 6)]["recovery"] == pytest.approx(0.0)
    assert cells[("greedy_cosine_mass", "low", 6)]["positions_monotonic_all"] is True


def test_reasoning_jsonl_and_uniform_cancellation_fallback(tmp_path: Path) -> None:
    inp = tmp_path / "rows.jsonl"
    inp.write_text(json.dumps({"reasoning": "alpha beta gamma delta"}) + "\n", encoding="utf-8")
    rows = load_jsonl_samples(inp, dim=4, seed=2)
    assert len(rows) == 1 and rows[0]["vec"].shape == (4, 4)

    v = np.array([1.0, -2.0, 3.0])
    packed = compress_states(np.stack([v, -v]), 1, "uniform_preserved")
    target_rms = float(np.sqrt(np.mean(v * v)))
    assert np.allclose(packed["vec"][0], v)
    assert float(np.sqrt(np.mean(packed["vec"][0] ** 2))) == pytest.approx(target_rms)
    assert np.linalg.norm(packed["vec"][0]) > 0.0


def test_npy_input_validation_and_pickle_rejection(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float64).reshape(4, 3) + 0.5
    valid = tmp_path / "states.npy"
    np.save(valid, x)
    loaded = load_npy_sample(valid, seed=9)
    assert len(loaded) == 1 and np.array_equal(loaded[0]["vec"], x)
    assert loaded[0]["regime"] == "npy" and loaded[0]["length"] == 4

    object_path = tmp_path / "object.npy"
    np.save(object_path, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="invalid .npy"):
        load_npy_sample(object_path)
    bad_shape = tmp_path / "bad_shape.npy"
    np.save(bad_shape, np.ones(3))
    with pytest.raises(ValueError, match="finite real 2D"):
        load_npy_sample(bad_shape)

    proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_compress", "--dry-run", "--input", str(valid)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(proc.stdout)["paired_sample_units"] == 1


def test_cli_dry_run_validates_grid_without_running_battery() -> None:
    proc = subprocess.run(
        [
            sys.executable, "-m", "scripts.dory2_compress", "--dry-run",
            "--seeds", "7,19,42", "--lengths", "32,64", "--redundancy", "low,high",
            "--permute-order", "--n-samples", "2", "--ratios", "1:1,2:1,4:1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert plan["paired_sample_units"] == 3 * 2 * 2 * 2
    assert plan["planned_eval_records"] == 24 * 3 * len(dc.ALL_ARMS)
    assert plan["permute_order"] is True
    assert plan["note"] == "validation only; no compression battery was run"


def test_parse_ratio_rejects_ambiguous_scalar_one_and_zero_denominator() -> None:
    for bad in ("1", "1.0", "2:0", "1:0", "0.5:1", "-0.2"):
        with pytest.raises(ValueError):
            parse_ratio_or_fraction(bad)


def test_jsonl_empty_reasoning_skip_strict_and_single_seed_validation(tmp_path: Path) -> None:
    inp = tmp_path / "mixed.jsonl"
    inp.write_text(
        json.dumps({"reasoning": ""}) + "\n"
        + json.dumps({"reasoning": "step one step two step three"}) + "\n",
        encoding="utf-8",
    )
    stats: dict[str, int] = {}
    rows = load_jsonl_samples(inp, dim=4, seed=7, stats=stats)
    assert len(rows) == 1 and stats["skipped_empty"] == 1

    with pytest.raises(ValueError, match="empty think span"):
        load_jsonl_samples(inp, dim=4, seed=7, strict_empty=True)

    only_empty = tmp_path / "empty.jsonl"
    only_empty.write_text(json.dumps({"reasoning": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable samples"):
        load_jsonl_samples(only_empty, dim=4, seed=7)

    with pytest.raises(ValueError, match="incompatible with --input"):
        cli.run_cli(["--input", str(inp), "--seeds", "7,19", "--dry-run"])

    rep = cli.run_cli(["--input", str(inp), "--seeds", "19", "--ratios", "1:1,2:1"])
    assert rep["seeds"] == [19] and rep["seed"] == 19 and rep["skipped_empty"] == 1
    assert rep["synthetic"] is False and rep["pilot_only"] is True

    synthetic_rep = cli.run_cli(["--lengths", "8", "--ratios", "1:1"])
    assert synthetic_rep["synthetic"] is True and synthetic_rep["pilot_only"] is True
