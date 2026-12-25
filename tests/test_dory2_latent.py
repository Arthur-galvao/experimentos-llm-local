"""CPU unit and CLI tests for Dory2.0 F4 (latent feedback) and F6 (orthogonal alignment/evolution)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lib.dory2_latent import (
    DORY2_4B,
    LatentFeedbackConfig,
    cayley_low_rank_rotate,
    compare_f4_arms,
    evaluate_alignment_pair,
    linear_cka,
    load_state_pairs,
    make_synthetic_dory2_states,
    procrustes_align,
    rms_norm,
    run_f4_feedback_rollout,
    run_f6_evolution_demo,
)
from scripts.dory2_latent import run_cli


def test_dory2_geometry_and_kv_accounting() -> None:
    assert DORY2_4B.hidden_size == 3072
    assert DORY2_4B.n_input_layers == 14
    assert DORY2_4B.n_recurrent_layers == 24
    assert DORY2_4B.n_output_layers == 14
    assert [DORY2_4B.effective_layers(k) for k in (1, 2, 3, 4)] == [52, 76, 100, 124]

    # last_loop keeps attention KV flat wrt loops; per_loop grows with recurrent full-attn slots (3 per loop)
    kv_last_1 = DORY2_4B.full_attn_kv_bytes(10, loops=1, kv_mode="last_loop")
    kv_last_4 = DORY2_4B.full_attn_kv_bytes(10, loops=4, kv_mode="last_loop")
    kv_per_4 = DORY2_4B.full_attn_kv_bytes(10, loops=4, kv_mode="per_loop")
    assert kv_last_1 == kv_last_4
    assert kv_per_4 > kv_last_4
    assert kv_per_4 / kv_last_1 == pytest.approx((2 + 1 + 3 * 4) / (2 + 1 + 3 * 1))


def test_euclidean_rmsnorm_is_not_unit_hypersphere() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 2.5, size=(8, 64))
    y = rms_norm(x)
    # RMSNorm sets RMS ~= 1.0, so L2 norm ~= sqrt(d) = 8.0, NOT nGPT unit sphere (1.0)
    row_rms = np.sqrt(np.mean(y * y, axis=-1))
    row_l2 = np.linalg.norm(y, axis=-1)
    assert np.allclose(row_rms, 1.0, atol=1e-4)
    assert np.allclose(row_l2, np.sqrt(64), atol=1e-2)


def test_f4_feedback_vs_random_and_zero_controls() -> None:
    states_a, _ = make_synthetic_dory2_states(n_samples=24, dim=64, seed=3)
    res = compare_f4_arms(states_a, k_latent=4, loops=2, kv_mode="last_loop", rank=8, seed=3)
    arms = res["arms"]
    assert set(arms.keys()) == {"feedback", "random_control", "zero_control"}
    # Feedback preserves input direction better than matched-RMS random noise
    assert arms["feedback"]["final_vs_init_cosine"] > arms["random_control"]["final_vs_init_cosine"] + 0.04
    assert res["deltas"]["feedback_minus_random_cos"] > 0.04
    # Zero control collapses norm relative to feedback because z=0 attenuates residual blend
    assert arms["zero_control"]["final_rms"] < arms["feedback"]["final_rms"]


def test_f4_scales_to_full_dory2_hidden_size_3072() -> None:
    rng = np.random.default_rng(11)
    h0 = rng.normal(0.0, 1.2, size=(4, DORY2_4B.hidden_size))
    cfg = LatentFeedbackConfig(dim=DORY2_4B.hidden_size, k_latent=2, mode="feedback", rank=16, seed=11)
    out = run_f4_feedback_rollout(h0, cfg)
    assert out["final_states"].shape == (4, 3072)
    assert out["extra_sublayers_per_episode"] == (2 + 2) * DORY2_4B.effective_layers(2)


def test_f6_procrustes_so_and_null_control() -> None:
    x, y = make_synthetic_dory2_states(n_samples=48, dim=32, seed=5, noise_std=0.05)
    aligned = procrustes_align(x, y, enforce_so=True, seed=5)
    assert aligned["orthogonality_err"] < 1e-10
    assert aligned["det_q"] == pytest.approx(1.0, abs=1e-6)
    assert aligned["n_train"] > 0 and aligned["n_test"] > 0
    assert aligned["n_train"] + aligned["n_test"] == aligned["n_samples"]
    assert aligned["train_mean_cos_after"] > aligned["train_mean_cos_before"]
    assert aligned["train_rel_error_after"] < aligned["train_rel_error_before"]
    assert aligned["test_rms_ratio_mean"] == pytest.approx(1.15, abs=0.1)

    repeated = procrustes_align(x, y, enforce_so=True, seed=5)
    assert np.allclose(repeated["q_matrix"], aligned["q_matrix"])

    # CKA is invariant to orthogonal rotations
    q = aligned["q_matrix"]
    assert linear_cka(x, y) == pytest.approx(linear_cka(x @ q, y), abs=1e-9)

    pair_eval = evaluate_alignment_pair(x, y, enforce_so=True, seed=5)
    assert pair_eval["test_gain_cos_over_control"] > 0.25
    assert pair_eval["test_gain_cka_over_control"] > 0.25
    assert pair_eval["oos_gain_cos_over_control"] == pytest.approx(pair_eval["test_gain_cos_over_control"])


def test_f6_cayley_rotation_norm_preservation_at_dory2_dim() -> None:
    rng = np.random.default_rng(19)
    d = DORY2_4B.hidden_size  # 3072
    x = rng.normal(0.0, 1.0, size=(6, d))
    u = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, 4))
    v = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, 4))
    x_rot = cayley_low_rank_rotate(x, u, v, scale=0.25)
    assert np.allclose(np.linalg.norm(x_rot, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-9)


def test_f6_evolution_demo_improves_monotonic() -> None:
    x, y = make_synthetic_dory2_states(n_samples=20, dim=24, seed=9, noise_std=0.05)
    evo = run_f6_evolution_demo(x, y, generations=10, pop_size=8, rank=4, sigma=0.12, seed=9)
    assert evo["train_best_cosine"] >= evo["train_init_cosine"]
    assert evo["train_history"] == sorted(evo["train_history"])
    assert evo["test_rms_preserved_err"] < 1e-4
    assert evo["test_gain_over_permuted"] > 0.25
    assert evo["n_train"] > 0 and evo["n_test"] > 0


def test_f6_pure_noise_oos_near_zero_structured_pair_keeps_gain() -> None:
    rng = np.random.default_rng(123)
    x_noise = rng.normal(0.0, 1.0, size=(48, 32))
    y_noise = rng.normal(0.0, 1.0, size=(48, 32))

    noise_pair = evaluate_alignment_pair(x_noise, y_noise, enforce_so=True, seed=17)
    noise_evo = run_f6_evolution_demo(x_noise, y_noise, generations=8, pop_size=6, rank=3, sigma=0.12, seed=17)
    assert abs(noise_pair["true_pair"]["test_mean_cos_after"]) < 0.10
    assert abs(noise_evo["test_best_cosine"]) < 0.10

    x_struct, y_struct = make_synthetic_dory2_states(n_samples=48, dim=32, seed=17, noise_std=0.05)
    struct_pair = evaluate_alignment_pair(x_struct, y_struct, enforce_so=True, seed=17)
    struct_evo = run_f6_evolution_demo(x_struct, y_struct, generations=8, pop_size=6, rank=3, sigma=0.12, seed=17)
    assert struct_pair["test_gain_cos_over_control"] > 0.40
    assert struct_evo["test_gain_over_permuted"] > 0.40
    assert struct_pair["true_pair"]["test_mean_cos_after"] > 0.5
    assert struct_evo["test_best_cosine"] > 0.7


def test_load_exported_states_npz_and_jsonl(tmp_path: Path) -> None:
    x, y = make_synthetic_dory2_states(n_samples=10, dim=16, seed=1)
    npz_path = tmp_path / "pairs.npz"
    np.savez(npz_path, h_in=x, h_out=y)
    la, lb = load_state_pairs(npz_path)
    assert lb is not None and np.allclose(la, x) and np.allclose(lb, y)

    jsonl_path = tmp_path / "pairs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ra, rb in zip(x.tolist(), y.tolist()):
            fh.write(json.dumps({"state_a": ra, "state_b": rb}) + "\n")
    ja, jb = load_state_pairs(jsonl_path)
    assert jb is not None and np.allclose(ja, x) and np.allclose(jb, y)


def test_cli_demo_and_exported_states(tmp_path: Path) -> None:
    out_json = tmp_path / "demo.json"
    rep = run_cli(["--mode", "demo", "--dim", "32", "--samples", "48", "--enforce-so", "--output-json", str(out_json)])
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["synthetic"] is True and loaded["pilot_only"] is True
    assert loaded["f4"]["arms"]["feedback"]["final_vs_init_cosine"] > loaded["f4"]["arms"]["random_control"]["final_vs_init_cosine"]
    assert loaded["f6_alignment"]["test_gain_cos_over_control"] > 0.2
    assert rep["f6_evolution"]["train_best_cosine"] >= rep["f6_evolution"]["train_init_cosine"]
    assert rep["f6_evolution"]["test_gain_over_permuted"] > 0.2

    # Subprocess smoke via python -m scripts.dory2_latent
    x, y = make_synthetic_dory2_states(n_samples=16, dim=16, seed=2)
    npz_path = tmp_path / "exported.npz"
    np.savez(npz_path, states_a=x, states_b=y)
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.dory2_latent", "--mode", "f6", "--states", str(npz_path), "--enforce-so"],
        check=True,
        capture_output=True,
        text=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["source"] == str(npz_path)
    assert parsed["synthetic"] is False and parsed["pilot_only"] is True
    assert parsed["f6_alignment"]["true_pair"]["det_q"] == pytest.approx(1.0, abs=1e-6)
