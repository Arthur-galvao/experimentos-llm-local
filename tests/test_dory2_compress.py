"""CPU tests for the Dory2.0 offline post-decode CoT compression pilot."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lib.dory2_compress import (
    C0_FULL,
    C8_DROP,
    compress_states,
    evaluate_samples,
    greedy_compress,
    load_jsonl_samples,
    parse_ratio_or_fraction,
    synthetic_cot_sample,
    synthetic_samples,
    target_slots,
)
from scripts.dory2_compress import run_cli


def test_target_slots_matches_exp_b_v7_budget() -> None:
    assert target_slots(8, 0.0) == 8
    assert target_slots(8, 0.5) == 4
    assert target_slots(8, 0.75) == 2
    assert target_slots(8, 1.0) == 1
    assert target_slots(7, 0.5) == 3  # round(3.5)=4 removed tokens
    with pytest.raises(ValueError):
        target_slots(0, 0.5)
    with pytest.raises(ValueError):
        target_slots(8, 1.1)


def test_ratio_parser_required_ratios() -> None:
    assert parse_ratio_or_fraction("1:1") == pytest.approx(0.0)
    assert parse_ratio_or_fraction("2:1") == pytest.approx(0.5)
    assert parse_ratio_or_fraction("4:1") == pytest.approx(0.75)
    assert parse_ratio_or_fraction("0.75") == pytest.approx(0.75)


def test_greedy_mass_positions_and_euclidean_rms_geometry() -> None:
    x = synthetic_cot_sample(length=32, dim=16, seed=4)
    vec, pos, covered, verbatim = greedy_compress(x, 8, "mass")
    assert vec.shape == (8, 16)
    assert pos.shape == (8,)
    assert np.all(np.diff(pos) > 0.0)
    assert pos[0] >= 0.0 and pos[-1] < 32.0
    assert np.any(np.abs(pos - np.round(pos)) > 1e-9)  # fractional RoPE span centers
    assert covered == pytest.approx(1.0)
    assert verbatim < 1.0
    # Euclidean RMS preservation, not nGPT unit-sphere projection: L2 is far above 1 in d=16.
    assert float(np.median(np.linalg.norm(vec, axis=1))) > 2.0
    row_rms = np.sqrt(np.mean(vec * vec, axis=1))
    assert np.all(row_rms > 0.5)


def test_random_and_truncate_controls_are_deterministic_and_cover_expected_positions() -> None:
    x = synthetic_cot_sample(length=32, dim=16, seed=5)
    a = compress_states(x, 8, "random_drop", seed=123)
    b = compress_states(x, 8, "random_drop", seed=123)
    assert np.array_equal(a["pos"], b["pos"])
    assert a["span_coverage"] == pytest.approx(8 / 32)
    assert a["verbatim_position_coverage"] == pytest.approx(8 / 32)
    t = compress_states(x, 8, "truncate_tail", seed=123)
    assert np.array_equal(t["pos"], np.arange(8, dtype=np.float64))
    assert t["span_coverage"] == pytest.approx(8 / 32)
    d = compress_states(x, 8, C8_DROP, seed=123)
    assert len(d["vec"]) == 0 and d["span_coverage"] == 0.0


def _cells(report: dict) -> dict[tuple[str, float], dict]:
    return {(c["arm"], c["fraction"]): c for c in report["cells"]}


def test_recovery_invariants_controls_positions_and_costs() -> None:
    samples = synthetic_samples(n_samples=3, length=32, dim=24, seed=10)
    report = evaluate_samples(samples, [0.0, 0.5, 0.75], seed=10, loops=2)
    cells = _cells(report)
    for fraction in (0.0, 0.5, 0.75):
        assert cells[(C0_FULL, fraction)]["recovery"] == pytest.approx(1.0, abs=1e-12)
        assert cells[(C8_DROP, fraction)]["recovery"] == pytest.approx(0.0, abs=1e-12)
        assert cells[(C8_DROP, fraction)]["span_coverage"] == pytest.approx(0.0)
        for arm in ("greedy_cosine_mass", "greedy_cosine_drop", "uniform_preserved", "random_drop", "truncate_tail"):
            cell = cells[(arm, fraction)]
            assert cell["positions_monotonic_all"] is True
            assert cell["decode_think_tokens"] == pytest.approx(32.0)
            assert cell["decode_think_tokens_saved"] == pytest.approx(0.0)
            assert cell["gdp_state_bytes_delta"] == pytest.approx(0.0)
            assert cell["compression_ms"] >= 0.0

    half = cells[("greedy_cosine_mass", 0.5)]
    assert half["slots_target"] == pytest.approx(16.0)
    assert half["slots_effective"] == pytest.approx(16.0)
    assert half["effective_ratio"] == pytest.approx(2.0)
    assert half["kv_last_loop_after_bytes"] == pytest.approx(half["kv_last_loop_before_bytes"] / 2.0)
    assert half["kv_per_loop_after_bytes"] == pytest.approx(half["kv_per_loop_before_bytes"] / 2.0)
    assert half["effective_rank_after"] <= half["effective_rank_before"] + 1e-9
    assert cells[("greedy_cosine_mass", 0.75)]["effective_ratio"] == pytest.approx(4.0)
    assert cells[("random_drop", 0.5)]["span_coverage"] == pytest.approx(0.5)
    assert cells[("truncate_tail", 0.5)]["span_coverage"] == pytest.approx(0.5)


def test_jsonl_input_loader_and_cli(tmp_path: Path) -> None:
    inp = tmp_path / "traces.jsonl"
    rows = [
        {"completion": "<think>alpha beta gamma delta epsilon zeta</think>answer"},
        {"think": "step one step two step three step four step five"},
    ]
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_jsonl_samples(inp, dim=12, seed=3)
    assert len(loaded) == 2 and loaded[0].shape[1] == 12 and loaded[0].shape[0] > 0

    out = tmp_path / "report.json"
    report = run_cli([
        "--input", str(inp), "--output", str(out), "--n-samples", "2",
        "--length", "24", "--dim", "12", "--ratios", "1:1,2:1,4:1", "--summary",
    ])
    assert out.exists() and report["source"] == str(inp)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["n_samples"] == 2
    assert "records" in saved and "cells" in saved

    proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_compress", "--summary", "--n-samples", "2", "--length", "24", "--dim", "12"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "greedy_cosine_mass" in proc.stdout
    assert "post-CoT compression cannot reduce decode tokens" in proc.stdout
    assert "4.0:1" in proc.stdout
