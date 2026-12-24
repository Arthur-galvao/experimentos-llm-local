"""F4 (Coconut latent feedback) + F6 (orthogonal alignment & evolution) CPU prototypes for Dory2.0-4B.

Explicitly adapted to Dory2.0-4B Euclidean/RMSNorm hybrid GDP+GQA geometry
(config.json SHA d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) without assuming nGPT unit-sphere constraints.
Conditional research tracks (only enter after F1-F3 saturate). Pure NumPy on CPU.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class Dory2Geometry:
    """Official Dory2.0-4B-BF16 structural constants (Euclidean + RMSNorm, non-nGPT)."""

    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 131_072
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    max_loops: int = 4
    loop_cond_hidden: int = 256
    loop_adapter_rank: int = 256
    rms_norm_eps: float = 1e-5
    # Full-attention slot counts per block from config.json layer_types (52 layers total)
    input_full_attn: int = 2
    recurrent_full_attn: int = 3
    output_full_attn: int = 1
    # Gated DeltaProduct (linear_attention) state dims (constant wrt seq_len)
    gdp_layers_total: int = 22
    gdp_value_heads: int = 96
    gdp_value_dim: int = 32
    gdp_key_heads: int = 8
    gdp_key_dim: int = 64

    def effective_layers(self, loops: int) -> int:
        if loops < 1:
            raise ValueError(f"loops must be >= 1, got {loops}")
        return self.n_input_layers + self.n_output_layers + self.n_recurrent_layers * int(loops)

    def full_attn_kv_bytes(self, seq_len: int, loops: int, kv_mode: str = "last_loop", dtype_bytes: int = 2) -> int:
        if kv_mode not in ("per_loop", "last_loop"):
            raise ValueError(f"kv_mode must be per_loop|last_loop, got {kv_mode!r}")
        mult = int(loops) if kv_mode == "per_loop" else 1
        slots = self.input_full_attn + self.output_full_attn + self.recurrent_full_attn * mult
        return int(slots * seq_len * 2 * self.num_kv_heads * self.head_dim * dtype_bytes)


DORY2_4B = Dory2Geometry()


def rms_norm(x: np.ndarray, eps: float = DORY2_4B.rms_norm_eps) -> np.ndarray:
    """Row-wise RMSNorm (Dory2.0 geometry: preserves direction without forcing unit L2 norm)."""
    arr = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + eps)
    return arr / rms


def rms_match(x: np.ndarray, target_rms: float, eps: float = DORY2_4B.rms_norm_eps) -> np.ndarray:
    return rms_norm(x, eps=eps) * float(target_rms)


def row_cosines(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return np.sum(a * b, axis=-1) / np.maximum(na * nb, eps)


def effective_rank(x: np.ndarray, eps: float = 1e-12) -> float:
    """Roy-Vetterli effective rank exp(H(p)) of singular values."""
    arr = np.asarray(x, dtype=np.float64)
    centered = arr - arr.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    s = s[s > eps]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Centered linear CKA in [0, 1], invariant to orthogonal transforms and isotropic scaling."""
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)
    cross = xc.T @ yc
    num = float(np.sum(cross * cross))
    den = float(np.linalg.norm(xc.T @ xc, "fro") * np.linalg.norm(yc.T @ yc, "fro"))
    return num / max(den, eps)


# ---------------------------------------------------------------------------
# F4 — Latent Feedback Prototype + Random / Zero Controls (Euclidean RMSNorm)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LatentFeedbackConfig:
    dim: int = 64
    k_latent: int = 4
    mode: str = "feedback"  # feedback | random_control | zero_control
    loops: int = 2
    kv_mode: str = "last_loop"
    rank: int = 16  # low-rank adapter I + B@A (matches Dory2 loop_adapter_rank pattern)
    init_std: float = 0.02
    target_rms: float | None = None
    seed: int = 0


def make_demo_recurrent_step(dim: int, seed: int = 0, mix: float = 0.25) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    """Lightweight CPU proxy for Dory2 recurrent block + loop_input_mixing (non-nGPT RMSNorm)."""
    rng = np.random.default_rng(seed)
    r = min(16, max(2, dim // 4))
    u = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, r))
    v = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, r))

    def step(h_in: np.ndarray, z_lat: np.ndarray, step_idx: int) -> np.ndarray:
        # Mimics Dory2 loop_input_mixing: residual blend of h_in and latent feedback + gated update
        blended = (1.0 - mix) * h_in + mix * z_lat
        normed = rms_norm(blended)
        gate = np.tanh(0.15 * (step_idx + 1))
        delta = (normed @ u) @ v.T
        return blended + gate * delta

    return step


def run_f4_feedback_rollout(
    init_states: np.ndarray,
    cfg: LatentFeedbackConfig,
    step_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run K latent feedback steps under `feedback`, `random_control`, or `zero_control`."""
    if cfg.mode not in ("feedback", "random_control", "zero_control"):
        raise ValueError(f"Unsupported F4 mode: {cfg.mode!r}")
    h0 = np.asarray(init_states, dtype=np.float64)
    if h0.ndim != 2 or h0.shape[1] != cfg.dim:
        raise ValueError(f"init_states must have shape (N, {cfg.dim}), got {h0.shape}")
    if cfg.k_latent < 1:
        raise ValueError(f"k_latent must be >= 1, got {cfg.k_latent}")

    rng = np.random.default_rng(cfg.seed)
    fn = step_fn or make_demo_recurrent_step(cfg.dim, seed=cfg.seed + 101)
    init_rms = float(np.sqrt(np.mean(h0 * h0)))
    target_rms = float(cfg.target_rms if cfg.target_rms is not None else max(init_rms, 1e-6))

    # Near-identity low-rank W_lat = I + B @ A (avoids d x d memory at d=3072)
    r = min(cfg.rank, cfg.dim)
    a_mat = rng.normal(0.0, cfg.init_std / np.sqrt(r), size=(cfg.dim, r))
    b_mat = rng.normal(0.0, cfg.init_std / np.sqrt(cfg.dim), size=(r, cfg.dim))

    h = h0.copy()
    step_cosines: list[float] = []
    rms_trace: list[float] = [init_rms]

    for k in range(cfg.k_latent):
        if cfg.mode == "feedback":
            projected = h + (h @ a_mat) @ b_mat
            z = rms_match(projected, target_rms)
        elif cfg.mode == "random_control":
            z = rms_match(rng.normal(0.0, 1.0, size=h.shape), target_rms)
        else:  # zero_control
            z = np.zeros_like(h)
        h_next = fn(h0, z, k)
        step_cosines.append(float(np.mean(row_cosines(h, h_next))))
        rms_trace.append(float(np.sqrt(np.mean(h_next * h_next))))
        h = h_next

    final_rms = rms_trace[-1]
    geom = DORY2_4B
    return {
        "mode": cfg.mode,
        "dim": cfg.dim,
        "n_samples": int(h0.shape[0]),
        "k_latent": cfg.k_latent,
        "loops": cfg.loops,
        "kv_mode": cfg.kv_mode,
        "init_rms": init_rms,
        "final_rms": final_rms,
        "rms_drift_ratio": final_rms / max(init_rms, 1e-12),
        "step_cosine_mean": float(np.mean(step_cosines)),
        "final_vs_init_cosine": float(np.mean(row_cosines(h0, h))),
        "final_l2_distance_mean": float(np.mean(np.linalg.norm(h - h0, axis=-1))),
        "final_effective_rank": effective_rank(h),
        "extra_sublayers_per_episode": (cfg.k_latent + 2) * geom.effective_layers(cfg.loops),
        "extra_full_attn_kv_bytes": geom.full_attn_kv_bytes(cfg.k_latent + 2, cfg.loops, cfg.kv_mode),
        "final_states": h,
    }


def compare_f4_arms(
    init_states: np.ndarray,
    k_latent: int = 4,
    loops: int = 2,
    kv_mode: str = "last_loop",
    rank: int = 16,
    seed: int = 0,
    step_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compare latent feedback against matched-RMS random and zero controls on identical inputs."""
    h0 = np.asarray(init_states, dtype=np.float64)
    dim = int(h0.shape[1])
    fn = step_fn or make_demo_recurrent_step(dim, seed=seed + 101)
    arms: dict[str, dict[str, Any]] = {}
    for mode in ("feedback", "random_control", "zero_control"):
        cfg = LatentFeedbackConfig(dim=dim, k_latent=k_latent, mode=mode, loops=loops, kv_mode=kv_mode, rank=rank, seed=seed)
        res = run_f4_feedback_rollout(h0, cfg, step_fn=fn)
        res.pop("final_states")
        arms[mode] = res
    return {
        "geometry": asdict(DORY2_4B),
        "arms": arms,
        "deltas": {
            "feedback_minus_random_cos": arms["feedback"]["final_vs_init_cosine"] - arms["random_control"]["final_vs_init_cosine"],
            "feedback_minus_zero_cos": arms["feedback"]["final_vs_init_cosine"] - arms["zero_control"]["final_vs_init_cosine"],
        },
    }


# ---------------------------------------------------------------------------
# F6 — Orthogonal Procrustes Alignment + Low-Rank Cayley SO(d) Evolution
# ---------------------------------------------------------------------------
def cayley_low_rank_rotate(x: np.ndarray, u: np.ndarray, v: np.ndarray, scale: float = 0.05) -> np.ndarray:
    """Apply norm-preserving SO(d) Cayley rotation (I - A)(I + A)^-1 on the right in O(N*d*r + r^3).

    Skew-symmetric A = scale * (U V^T - V U^T) = B C with B = [U, -V], C = scale * [V^T; U^T].
    Woodbury gives (I + B C)^-1 = I - B (I + C B)^-1 C, so X @ (I - A)(I + A)^-1 = X - 2 (X B) (I + C B)^-1 C.
    """
    arr = np.asarray(x, dtype=np.float64)
    u_m = np.asarray(u, dtype=np.float64)
    v_m = np.asarray(v, dtype=np.float64)
    b_mat = np.concatenate([u_m, -v_m], axis=1)  # (d, 2r)
    c_mat = float(scale) * np.concatenate([v_m.T, u_m.T], axis=0)  # (2r, d)
    m_mat = np.eye(b_mat.shape[1], dtype=np.float64) + c_mat @ b_mat
    proj = np.linalg.solve(m_mat.T, (arr @ b_mat).T).T  # (N, 2r)
    return arr - 2.0 * (proj @ c_mat)


def _deterministic_train_test_split(
    n_samples: int,
    train_frac: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded row split with guaranteed non-empty train and held-out test partitions."""
    if n_samples < 2:
        raise ValueError(f"out-of-sample evaluation requires at least 2 paired rows, got {n_samples}")
    if not 0.0 < float(train_frac) < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    order = np.random.default_rng(seed).permutation(n_samples)
    n_train = int(np.floor(n_samples * float(train_frac)))
    n_train = max(1, min(n_samples - 1, n_train))
    return order[:n_train], order[n_train:]


def _rms_ratio_mean(x: np.ndarray, y: np.ndarray) -> float:
    rms_x = np.sqrt(np.mean(x * x, axis=-1))
    rms_y = np.sqrt(np.mean(y * y, axis=-1))
    return float(np.mean(rms_y / np.maximum(rms_x, 1e-12)))


def _permuted_within_split(y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, seed: int) -> np.ndarray:
    """Permute target rows independently inside train and test, avoiding cross-split leakage."""
    rng = np.random.default_rng(seed + 104729)
    out = np.asarray(y, dtype=np.float64).copy()
    train_perm = rng.permutation(len(train_idx))
    test_perm = rng.permutation(len(test_idx))
    out[train_idx] = out[train_idx[train_perm]]
    out[test_idx] = out[test_idx[test_perm]]
    return out


def _split_center_normalize(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    center: bool,
    normalize_rms: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center with train-only means, then optionally apply row-wise RMS normalization."""
    x_train_raw = x[train_idx]
    y_train_raw = y[train_idx]
    x_mean = x_train_raw.mean(axis=0, keepdims=True) if center else np.zeros((1, x.shape[1]))
    y_mean = y_train_raw.mean(axis=0, keepdims=True) if center else np.zeros((1, y.shape[1]))

    def prep(arr: np.ndarray, mean: np.ndarray) -> np.ndarray:
        out = arr - mean if center else arr.copy()
        return rms_norm(out) if normalize_rms else out

    return (
        prep(x_train_raw, x_mean),
        prep(y_train_raw, y_mean),
        prep(x[test_idx], x_mean),
        prep(y[test_idx], y_mean),
    )


def _orthogonal_alignment_metrics(xp: np.ndarray, yp: np.ndarray, q_mat: np.ndarray) -> dict[str, float]:
    aligned = xp @ q_mat
    denom = max(float(np.linalg.norm(yp, "fro")), 1e-12)
    return {
        "mse_before": float(np.mean((xp - yp) ** 2)),
        "mse_after": float(np.mean((aligned - yp) ** 2)),
        "rel_error_before": float(np.linalg.norm(xp - yp, "fro") / denom),
        "rel_error_after": float(np.linalg.norm(aligned - yp, "fro") / denom),
        "mean_cos_before": float(np.mean(row_cosines(xp, yp))),
        "mean_cos_after": float(np.mean(row_cosines(aligned, yp))),
        "linear_cka": linear_cka(xp, yp),
    }


def procrustes_align(
    x: np.ndarray,
    y: np.ndarray,
    enforce_so: bool = False,
    center: bool = True,
    normalize_rms: bool = True,
    train_frac: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit orthogonal Procrustes on a deterministic train split and evaluate it held out.

    Centering means are estimated only from the training rows. The returned
    ``train_*`` metrics are fit diagnostics; ``test_*`` metrics are the
    out-of-sample evaluation. Legacy unprefixed metric names mirror ``test_*``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 2:
        raise ValueError(f"x and y must be 2D with identical shape, got {xa.shape} vs {ya.shape}")

    train_idx, test_idx = _deterministic_train_test_split(xa.shape[0], train_frac=train_frac, seed=seed)
    xp_train, yp_train, xp_test, yp_test = _split_center_normalize(
        xa,
        ya,
        train_idx,
        test_idx,
        center=center,
        normalize_rms=normalize_rms,
    )

    u_s, _, vt_s = np.linalg.svd(xp_train.T @ yp_train, full_matrices=False)
    q_mat = u_s @ vt_s
    if enforce_so and np.linalg.det(q_mat) < 0:
        u_s[:, -1] *= -1.0
        q_mat = u_s @ vt_s

    train_metrics = _orthogonal_alignment_metrics(xp_train, yp_train, q_mat)
    test_metrics = _orthogonal_alignment_metrics(xp_test, yp_test, q_mat)
    result: dict[str, Any] = {
        "n_samples": int(xa.shape[0]),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "dim": int(xa.shape[1]),
        "train_frac": float(train_frac),
        "split_seed": int(seed),
        "enforce_so": bool(enforce_so),
        "orthogonality_err": float(np.linalg.norm(q_mat.T @ q_mat - np.eye(xa.shape[1]), "fro")),
        "det_q": float(np.linalg.det(q_mat)),
        "rms_ratio_mean": _rms_ratio_mean(xa, ya),
        "train_rms_ratio_mean": _rms_ratio_mean(xa[train_idx], ya[train_idx]),
        "test_rms_ratio_mean": _rms_ratio_mean(xa[test_idx], ya[test_idx]),
        "q_matrix": q_mat,
    }
    for key, value in train_metrics.items():
        result[f"train_{key}"] = value
    for key, value in test_metrics.items():
        result[f"test_{key}"] = value
        result[f"oos_{key}"] = value
        result[key] = value
    return result


def evaluate_alignment_pair(
    x: np.ndarray,
    y: np.ndarray,
    enforce_so: bool = False,
    seed: int = 0,
    train_frac: float = 0.5,
) -> dict[str, Any]:
    """Compare true vs row-permuted Procrustes under the same train→test protocol."""
    ya = np.asarray(y, dtype=np.float64)
    train_idx, test_idx = _deterministic_train_test_split(ya.shape[0], train_frac=train_frac, seed=seed)
    y_perm = _permuted_within_split(ya, train_idx, test_idx, seed)
    true_res = procrustes_align(x, y, enforce_so=enforce_so, train_frac=train_frac, seed=seed)
    true_res.pop("q_matrix")
    null_res = procrustes_align(x, y_perm, enforce_so=enforce_so, train_frac=train_frac, seed=seed)
    null_res.pop("q_matrix")
    train_gain_cos = true_res["train_mean_cos_after"] - null_res["train_mean_cos_after"]
    test_gain_cos = true_res["test_mean_cos_after"] - null_res["test_mean_cos_after"]
    train_gain_cka = true_res["train_linear_cka"] - null_res["train_linear_cka"]
    test_gain_cka = true_res["test_linear_cka"] - null_res["test_linear_cka"]
    return {
        "true_pair": true_res,
        "permuted_control": null_res,
        "train_gain_cos_over_control": train_gain_cos,
        "test_gain_cos_over_control": test_gain_cos,
        "oos_gain_cos_over_control": test_gain_cos,
        "train_gain_cka_over_control": train_gain_cka,
        "test_gain_cka_over_control": test_gain_cka,
        "oos_gain_cka_over_control": test_gain_cka,
        "gain_cos_over_control": test_gain_cos,
        "gain_cka_over_control": test_gain_cka,
    }


def run_f6_evolution_demo(
    source_states: np.ndarray,
    target_states: np.ndarray,
    generations: int = 12,
    pop_size: int = 8,
    rank: int = 4,
    sigma: float = 0.08,
    seed: int = 0,
    train_frac: float = 0.5,
) -> dict[str, Any]:
    """Fit a Cayley SO(d) rotation chain on train rows only and evaluate it held out.

    The permuted control receives identical split indices, train-only centering,
    population size, generations, and random-search seed, making the comparison
    out-of-sample and budget-matched.
    """
    src_raw = np.asarray(source_states, dtype=np.float64)
    tgt_raw = np.asarray(target_states, dtype=np.float64)
    if src_raw.shape != tgt_raw.shape or src_raw.ndim != 2:
        raise ValueError(f"source_states and target_states must be 2D with identical shape, got {src_raw.shape} vs {tgt_raw.shape}")

    train_idx, test_idx = _deterministic_train_test_split(src_raw.shape[0], train_frac=train_frac, seed=seed)
    d = int(src_raw.shape[1])
    r = min(rank, d)

    def prepare_split(target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return _split_center_normalize(
            src_raw,
            target,
            train_idx,
            test_idx,
            center=True,
            normalize_rms=True,
        )

    def fitness(states: np.ndarray, target_train: np.ndarray) -> float:
        return float(np.mean(row_cosines(states, target_train)))

    def fit_chain(src_train: np.ndarray, tgt_train: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[float]]:
        rng = np.random.default_rng(seed + 1)
        best_states = src_train.copy()
        best_fit = fitness(best_states, tgt_train)
        history = [best_fit]
        chain: list[tuple[np.ndarray, np.ndarray, float]] = []

        for _ in range(generations):
            cand_best_s, cand_best_f = best_states, best_fit
            cand_step: tuple[np.ndarray, np.ndarray, float] | None = None
            for c in range(pop_size):
                step_scale = sigma * (2.0 if c == pop_size - 1 else 1.0)  # exploratory child
                u = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, r))
                v = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, r))
                mutated = cayley_low_rank_rotate(best_states, u, v, scale=step_scale)
                f = fitness(mutated, tgt_train)
                if f > cand_best_f:
                    cand_best_s, cand_best_f = mutated, f
                    cand_step = (u, v, step_scale)
            if cand_step is not None:
                chain.append(cand_step)
            best_states, best_fit = cand_best_s, cand_best_f
            history.append(best_fit)
        return chain, history

    def apply_chain(states: np.ndarray, chain: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
        out = states.copy()
        for u, v, step_scale in chain:
            out = cayley_low_rank_rotate(out, u, v, scale=step_scale)
        return out

    def evaluate_chain(
        src_train: np.ndarray,
        tgt_train: np.ndarray,
        src_test: np.ndarray,
        tgt_test: np.ndarray,
    ) -> dict[str, Any]:
        chain, train_history = fit_chain(src_train, tgt_train)
        train_best = apply_chain(src_train, chain)
        test_best = apply_chain(src_test, chain)

        def rms_err(before: np.ndarray, after: np.ndarray) -> float:
            rms_before = np.sqrt(np.mean(before * before, axis=-1))
            rms_after = np.sqrt(np.mean(after * after, axis=-1))
            return float(np.max(np.abs(rms_after - rms_before)))

        train_init = float(train_history[0])
        train_best_cos = float(train_history[-1])
        test_init = fitness(src_test, tgt_test)
        test_best_cos = fitness(test_best, tgt_test)
        return {
            "train_init_cosine": train_init,
            "train_best_cosine": train_best_cos,
            "train_improvement": train_best_cos - train_init,
            "train_history": [float(v) for v in train_history],
            "test_init_cosine": test_init,
            "test_best_cosine": test_best_cos,
            "test_improvement": test_best_cos - test_init,
            "train_rms_preserved_err": rms_err(src_train, train_best),
            "test_rms_preserved_err": rms_err(src_test, test_best),
            "n_rotations": len(chain),
        }

    src_train, tgt_train, src_test, tgt_test = prepare_split(tgt_raw)
    true_eval = evaluate_chain(src_train, tgt_train, src_test, tgt_test)

    tgt_perm = _permuted_within_split(tgt_raw, train_idx, test_idx, seed)
    perm_src_train, perm_tgt_train, perm_src_test, perm_tgt_test = prepare_split(tgt_perm)
    perm_eval = evaluate_chain(perm_src_train, perm_tgt_train, perm_src_test, perm_tgt_test)

    result: dict[str, Any] = {
        "generations": int(generations),
        "pop_size": int(pop_size),
        "rank": int(r),
        "n_samples": int(src_raw.shape[0]),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_frac": float(train_frac),
        "split_seed": int(seed),
    }
    result.update(true_eval)
    for key, value in perm_eval.items():
        result[f"permuted_{key}"] = value
    result["test_gain_over_permuted"] = true_eval["test_best_cosine"] - perm_eval["test_best_cosine"]
    result["oos_gain_over_permuted"] = result["test_gain_over_permuted"]
    result["test_init_gain_over_permuted"] = true_eval["test_init_cosine"] - perm_eval["test_init_cosine"]
    result["test_improvement_gain_over_permuted"] = true_eval["test_improvement"] - perm_eval["test_improvement"]
    return result


# ---------------------------------------------------------------------------
# Exported States I/O + Synthetic Dory2 Demo Generator
# ---------------------------------------------------------------------------
def make_synthetic_dory2_states(
    n_samples: int = 32,
    dim: int = 64,
    seed: int = 0,
    noise_std: float = 0.08,
    rotation_rank: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic (states_a, states_b) pair with non-unit Euclidean RMS + SO(d) drift."""
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.7, 1.6, size=(n_samples, 1))
    states_a = rng.normal(0.0, 1.0, size=(n_samples, dim)) * scales
    r = min(rotation_rank, dim)
    u = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, r))
    v = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, r))
    rotated = cayley_low_rank_rotate(states_a, u, v, scale=0.35)
    states_b = rotated * 1.15 + rng.normal(0.0, noise_std, size=states_a.shape)
    return states_a, states_b


def load_state_pairs(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load exported hidden states from `.npz` or `.jsonl` (single array or paired A/B)."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p) as data:
            keys = set(data.files)
            for ka, kb in (("states_a", "states_b"), ("h_in", "h_out"), ("x", "y")):
                if ka in keys and kb in keys:
                    return np.asarray(data[ka], dtype=np.float64), np.asarray(data[kb], dtype=np.float64)
            if "states" in keys:
                return np.asarray(data["states"], dtype=np.float64), None
            raise ValueError(f"Unsupported .npz keys {sorted(keys)}; expected states or states_a/states_b")

    if p.suffix == ".jsonl":
        rows_a, rows_b = [], []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "state_a" in rec and "state_b" in rec:
                    rows_a.append(rec["state_a"])
                    rows_b.append(rec["state_b"])
                elif "state" in rec:
                    rows_a.append(rec["state"])
                else:
                    raise ValueError("JSONL records must contain 'state' or 'state_a' + 'state_b'")
        if not rows_a:
            raise ValueError(f"No records found in {p}")
        return np.asarray(rows_a, dtype=np.float64), (np.asarray(rows_b, dtype=np.float64) if rows_b else None)

    raise ValueError(f"Unsupported state file format: {p.suffix!r} (use .npz or .jsonl)")
