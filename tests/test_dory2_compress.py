"""Minimal offline unit tests with small doubles for Dory2 compression interfaces."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import lib.dory2_compress as dc
from lib.dory2_compress import (
    C0_FULL,
    C8_DROP,
    compress_states,
    evaluate_samples,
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
