"""F6 Hyperspherical Weight Evolution + SO(d) rotation + Procrustes prototype.

CPU-testable prototype for Dory nGPT weight evolution on the unit hypersphere
(justnorm), with three mutation families and orthogonal alignment:

  * ``mutate_tangent_retract``  -- tangent-space perturbation + spherical retraction
  * ``mutate_cayley_rotation``  -- norm-preserving Cayley rotation ``(I-A)(I+A)^-1``
                                   applied in O(d*k + k^3) via a low-rank skew ``A``
  * ``apply_householder_chain`` -- O(d*k) chain of Householder reflectors
  * ``procrustes_align_and_rotate`` -- orthogonal Procrustes alignment, optionally
                                   interpolated along SO(d) (alpha in [0, 1])

An evolutionary loop (``run_evolution``) with elitism, exploratory high-sigma
children, a canary early-rejection hook and a pluggable judge (deterministic
pass@1 verifier as the primary score + optional LLM qualitative judge hook,
defaulting to ``opencode-go/muse-ember-1.1``) ties the pieces together.

Nothing here trains, downloads, or spends compute. numpy is used for linear
algebra when available; a pure-Python stdlib fallback keeps every invariant
runnable on CPU without torch.

CLI::

    python scripts/f6_spherical_evolution_proto.py --mode dry-run
    python scripts/f6_spherical_evolution_proto.py --mode dry-run --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

try:  # optional acceleration only; never required
    import numpy as _np
except Exception:  # pragma: no cover - exercised only when numpy is absent
    _np = None

EPS = 1e-12
RowMatrix = List[List[float]]


# ---------------------------------------------------------------------------
# Minimal linear algebra (numpy fast path, pure-Python fallback)
# ---------------------------------------------------------------------------
def _rows(W: Sequence[Sequence[float]]) -> RowMatrix:
    """Normalise any matrix-like input to a list of float lists."""
    return [[float(x) for x in row] for row in W]


def _shape(W: Sequence[Sequence[float]]):
    return len(W), (len(W[0]) if W else 0)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(_dot(v, v))


def _transpose(A: Sequence[Sequence[float]]) -> RowMatrix:
    return [list(col) for col in zip(*A)]


def _matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> RowMatrix:
    n, m = _shape(A)
    m2, _ = _shape(B)
    if m != m2:
        raise ValueError(f"shape mismatch: {n}x{m} @ {m2}x?")
    if _np is not None:
        return (_np.asarray(A, dtype=float) @ _np.asarray(B, dtype=float)).tolist()
    Bt = _transpose(B)
    return [[_dot(row, col) for col in Bt] for row in A]


def _eye(n: int) -> RowMatrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _inverse(A: Sequence[Sequence[float]]) -> RowMatrix:
    """Gauss-Jordan inverse with partial pivoting (numpy when available)."""
    if _np is not None:
        return _np.linalg.inv(_np.asarray(A, dtype=float)).tolist()
    n = len(A)
    M = [
        [float(x) for x in row] + [1.0 if i == j else 0.0 for j in range(n)]
        for i, row in enumerate(A)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-14:
            raise ValueError("singular matrix")
        M[col], M[pivot] = M[pivot], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [row[n:] for row in M]


def _det(A: Sequence[Sequence[float]]) -> float:
    if _np is not None:
        return float(_np.linalg.det(_np.asarray(A, dtype=float)))
    n = len(A)
    M = _rows(A)
    d = 1.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-15:
            return 0.0
        if p != c:
            M[c], M[p] = M[p], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return d


def _frobenius(A: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


def _sym_eig_jacobi(
    A: Sequence[Sequence[float]], max_sweeps: int = 100, tol: float = 1e-13
):
    """Cyclic Jacobi eigendecomposition of a symmetric matrix (fallback path)."""
    n = len(A)
    a = _rows(A)
    V = _eye(n)
    for _ in range(max_sweeps):
        off = math.sqrt(
            sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        )
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for i in range(n):
                    aip, aiq = a[i][p], a[i][q]
                    a[i][p] = c * aip - s * aiq
                    a[i][q] = s * aip + c * aiq
                for i in range(n):
                    api, aqi = a[p][i], a[q][i]
                    a[p][i] = c * api - s * aqi
                    a[q][i] = s * api + c * aqi
                for i in range(n):
                    vip, viq = V[i][p], V[i][q]
                    V[i][p] = c * vip - s * viq
                    V[i][q] = s * vip + c * viq
    return [a[i][i] for i in range(n)], V


def _polar(M: Sequence[Sequence[float]]) -> RowMatrix:
    """Orthogonal polar factor ``U V^T`` of ``M = U S V^T``."""
    M = _rows(M)
    if _np is not None:
        U, _, Vt = _np.linalg.svd(_np.asarray(M, dtype=float))
        return (U @ Vt).tolist()
    MtM = _matmul(_transpose(M), M)
    vals, vecs = _sym_eig_jacobi(MtM)
    inv = [[0.0] * len(vals) for _ in vals]
    for i, v in enumerate(vals):
        inv[i][i] = 1.0 / math.sqrt(v) if v > 1e-15 else 0.0
    invsqrt = _matmul(_matmul(vecs, inv), _transpose(vecs))
    return _matmul(M, invsqrt)


def orthogonality_error(Q: Sequence[Sequence[float]]) -> float:
    """max |Q^T Q - I|; 0.0 means exactly orthogonal."""
    QtQ = _matmul(_transpose(Q), Q)
    n = len(QtQ)
    return max(
        abs(QtQ[i][j] - (1.0 if i == j else 0.0)) for i in range(n) for j in range(n)
    )


# ---------------------------------------------------------------------------
# Hyperspherical projection (Dory nGPT justnorm)
# ---------------------------------------------------------------------------
def justnorm(W: Sequence[Sequence[float]], eps: float = EPS) -> RowMatrix:
    """Row-wise L2 normalisation: every row lands on the unit hypersphere."""
    if not W:
        return []
    rectangular = len({len(row) for row in W}) <= 1
    if _np is not None and rectangular:
        A = _np.asarray(W, dtype=float)
        norms = _np.linalg.norm(A, axis=1, keepdims=True)
        return (A / _np.maximum(norms, eps)).tolist()
    out = []
    for row in W:
        n = _norm(row)
        n = n if n > eps else eps
        out.append([x / n for x in row])
    return out


# ---------------------------------------------------------------------------
# Mutation (a): tangent-space perturbation + spherical retraction
# ---------------------------------------------------------------------------
def _sample_noise(rng: random.Random, dim: int, heavy_tail: Optional[float] = None):
    """N(0, 1) noise, or unit-variance Student-t when ``heavy_tail`` is set."""
    if heavy_tail and heavy_tail > 0:
        df = float(heavy_tail)
        scale = math.sqrt((df - 2.0) / df) if df > 2.0 else 1.0
        out = []
        for _ in range(dim):
            g = rng.gauss(0.0, 1.0)
            chi2 = rng.gammavariate(df / 2.0, 2.0)
            out.append(scale * g / math.sqrt(max(chi2 / df, 1e-12)))
        return out
    return [rng.gauss(0.0, 1.0) for _ in range(dim)]


def mutate_tangent_retract(
    W: Sequence[Sequence[float]],
    sigma: float = 0.5,
    rng: Optional[random.Random] = None,
    heavy_tail: Optional[float] = None,
    sigmas: Optional[Sequence[float]] = None,
) -> RowMatrix:
    """Perturb rows in the tangent space of the sphere, then retract.

    For each row ``w`` (unit norm): draw ``g``, project it onto the tangent
    space ``g_t = g - (g.w) w``, step ``w + sigma * g_t`` and renormalise.
    ``sigmas`` (multiple scales) or ``heavy_tail`` (Student-t) give
    high-variance exploratory children.
    """
    rng = rng or random.Random()
    W = _rows(W)
    scales = [float(s) for s in sigmas] if sigmas else [float(sigma)]
    out = []
    for row in W:
        w = justnorm([row])[0]
        g = _sample_noise(rng, len(w), heavy_tail)
        s = scales[rng.randrange(len(scales))] if len(scales) > 1 else scales[0]
        gw = _dot(g, w)
        tangent = [gi - gw * wi for gi, wi in zip(g, w)]
        out.append(justnorm([[wi + s * ti for wi, ti in zip(w, tangent)]])[0])
    return out


# ---------------------------------------------------------------------------
# Mutation (b): SO(d) rotations -- Cayley low-rank and Householder chain
# ---------------------------------------------------------------------------
def skew_low_rank(U: Sequence[Sequence[float]], V: Sequence[Sequence[float]]) -> RowMatrix:
    """Skew-symmetric ``A = U V^T - V U^T`` (rank <= 2k)."""
    UVt = _matmul(U, _transpose(V))
    VUt = _matmul(V, _transpose(U))
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(UVt, VUt)]


def cayley_matrix_from_skew(A: Sequence[Sequence[float]]) -> RowMatrix:
    """Full Cayley transform ``Q = (I - A)(I + A)^-1``; O(d^3), small d only."""
    d = len(A)
    I = _eye(d)
    IpA = [[a + b for a, b in zip(ri, ra)] for ri, ra in zip(I, A)]
    ImA = [[a - b for a, b in zip(ri, ra)] for ri, ra in zip(I, A)]
    return _matmul(ImA, _inverse(IpA))


def cayley_apply_lowrank(
    W: Sequence[Sequence[float]],
    U: Sequence[Sequence[float]],
    V: Sequence[Sequence[float]],
) -> RowMatrix:
    """Apply ``Q = (I-A)(I+A)^-1`` with ``A = U V^T - V U^T`` to each row.

    Uses the Woodbury identity: with ``B = [U, -V]`` and ``C = [V, U]``,
    ``A = B C^T`` and ``Q = I - 2 B (I_{2k} + C^T B)^-1 C^T``, i.e.
    O(d*k + k^3) instead of O(d^3).
    """
    W = _rows(W)
    if not W:
        return []
    d = len(W[0])
    k = len(U[0]) if U else 0
    B = [[U[i][j] for j in range(k)] + [-V[i][j] for j in range(k)] for i in range(d)]
    C = [[V[i][j] for j in range(k)] + [U[i][j] for j in range(k)] for i in range(d)]
    CtB = _matmul(_transpose(C), B)
    G = [[CtB[i][j] + (1.0 if i == j else 0.0) for j in range(2 * k)] for i in range(2 * k)]
    M = _matmul(B, _inverse(G))  # d x 2k
    Ct = _transpose(C)
    out = []
    for w in W:
        ct = [_dot(c, w) for c in Ct]
        out.append([wi - 2.0 * _dot(mrow, ct) for wi, mrow in zip(w, M)])
    return out


def _normalise_columns(A: RowMatrix) -> RowMatrix:
    n, k = _shape(A)
    out = _rows(A)
    for j in range(k):
        nrm = math.sqrt(sum(out[i][j] ** 2 for i in range(n)))
        if nrm > EPS:
            for i in range(n):
                out[i][j] /= nrm
    return out


def mutate_cayley_rotation(
    W: Sequence[Sequence[float]],
    rank: int = 4,
    angle_scale: float = 1.0,
    rng: Optional[random.Random] = None,
) -> RowMatrix:
    """Rotate rows by a low-rank Cayley rotation, preserving every norm.

    ``Q = (I - A)(I + A)^-1`` with skew ``A = s (U V^T - V U^T)``. Cost is
    O(n*d*k + d*k^2 + k^3) for n rows of dimension d.
    """
    rng = rng or random.Random()
    W = _rows(W)
    if not W:
        return []
    d = len(W[0])
    k = max(1, min(int(rank), max(1, d // 2)))
    U = _normalise_columns([[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(d)])
    V = _normalise_columns([[rng.gauss(0.0, 1.0) for _ in range(k)] for _ in range(d)])
    s = float(angle_scale)
    U = [[x * s for x in row] for row in U]
    return cayley_apply_lowrank(W, U, V)


def sample_householder_reflectors(
    dim: int, k: int, rng: Optional[random.Random] = None
) -> RowMatrix:
    """``k`` random unit vectors defining reflectors ``H_i = I - 2 v_i v_i^T``."""
    rng = rng or random.Random()
    return [
        justnorm([[rng.gauss(0.0, 1.0) for _ in range(dim)]])[0] for _ in range(k)
    ]


def apply_householder_chain(
    W: Sequence[Sequence[float]], reflectors: Sequence[Sequence[float]]
) -> RowMatrix:
    """Apply ``H_1 ... H_k`` to each row in O(n*d*k) -- never forms d x d."""
    out = _rows(W)
    for v in reflectors:
        for i, row in enumerate(out):
            proj = _dot(v, row)
            out[i] = [x - 2.0 * proj * vi for x, vi in zip(row, v)]
    return out


def householder_matrix(reflectors: Sequence[Sequence[float]]) -> RowMatrix:
    """Materialise the chain as a d x d matrix (small d only)."""
    if not reflectors:
        return []
    return apply_householder_chain(_eye(len(reflectors[0])), reflectors)


# ---------------------------------------------------------------------------
# Mutation (c): Procrustes alignment and SO(d) interpolation
# ---------------------------------------------------------------------------
def procrustes_align(
    X_src: Sequence[Sequence[float]], X_tgt: Sequence[Sequence[float]]
) -> tuple:
    """Orthogonal ``Q`` minimising ``||X_src Q - X_tgt||_F``.

    With ``M = X_src^T X_tgt = U S V^T``, the optimum is ``Q = U V^T``.
    Returns ``(Q, residual)`` where residual is the Frobenius norm after
    alignment.
    """
    X = _rows(X_src)
    Y = _rows(X_tgt)
    if _shape(X)[0] != _shape(Y)[0] or _shape(X)[1] != _shape(Y)[1]:
        raise ValueError("X_src and X_tgt must have the same shape")
    M = _matmul(_transpose(X), Y)
    Q = _polar(M)
    residual = _frobenius([[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_matmul(X, Q), Y)])
    return Q, residual


def so_interpolate(Q: Sequence[Sequence[float]], alpha: float) -> RowMatrix:
    """Partial rotation on SO(d): ``polar((1-alpha) I + alpha Q)``.

    A linear-tangent interpolation retracted back onto SO(d); exact at
    alpha=0 (identity) and alpha=1 (Q), orthogonal for every alpha.
    """
    Q = _rows(Q)
    d = len(Q)
    a = float(alpha)
    M = [
        [(1.0 - a) * (1.0 if i == j else 0.0) + a * Q[i][j] for j in range(d)]
        for i in range(d)
    ]
    return _polar(M)


def procrustes_align_and_rotate(
    X_src: Sequence[Sequence[float]],
    X_tgt: Sequence[Sequence[float]],
    alpha: float = 1.0,
) -> Dict[str, object]:
    """Procrustes alignment, then a geodesic-style partial rotation ``Q^alpha``.

    ``alpha=1`` applies the full alignment; smaller values move only part of
    the way (Platonic representation alignment / anchored fine-tuning).
    """
    Q, residual = procrustes_align(X_src, X_tgt)
    Qa = so_interpolate(Q, alpha)
    X = _rows(X_src)
    Y = _rows(X_tgt)
    aligned = _matmul(X, Qa)
    residual_alpha = _frobenius(
        [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(aligned, Y)]
    )
    return {
        "Q": Q,
        "Q_alpha": Qa,
        "alpha": float(alpha),
        "residual": residual,
        "residual_alpha": residual_alpha,
        "aligned": aligned,
    }


# ---------------------------------------------------------------------------
# Judge interface: deterministic verifier (primary) + LLM qualitative hook
# ---------------------------------------------------------------------------
DEFAULT_JUDGE_MODEL = "opencode-go/muse-ember-1.1"


@dataclass
class JudgeSpec:
    """Pluggable judge.

    ``deterministic`` is the primary pass@1 score in [0, 1] (code verifier,
    unit tests, exact match...). ``llm_judge`` is an optional qualitative hook
    (chain-of-thought quality, style) -- by default modelled as Muse Ember 1.1
    but never called implicitly: no network, no compute. Plug a callable that
    talks to an OpenAI-compatible endpoint (or a T3 delegate) to enable it.
    """

    deterministic: Callable[[Sequence[float]], float]
    llm_judge: Optional[Callable[[Sequence[float], dict], float]] = None
    model_id: str = DEFAULT_JUDGE_MODEL
    llm_weight: float = 0.0

    def score(self, individual: Sequence[float], context: Optional[dict] = None) -> Dict[str, Optional[float]]:
        context = context or {}
        pass_at_1 = float(self.deterministic(individual))
        qualitative: Optional[float] = None
        if self.llm_judge is not None:
            qualitative = float(self.llm_judge(individual, context))
        if qualitative is None:
            combined = pass_at_1
        else:
            w = min(max(self.llm_weight, 0.0), 1.0)
            combined = (1.0 - w) * pass_at_1 + w * qualitative
        return {
            "pass_at_1": pass_at_1,
            "llm_qualitative": qualitative,
            "combined": combined,
        }


def default_canary(individual: Sequence[float], tol: float = 1e-6) -> bool:
    """Early-rejection hook: True means 'reject before spending judge compute'."""
    if not individual:
        return True
    if any(not math.isfinite(x) for x in individual):
        return True
    return abs(_norm(individual) - 1.0) > tol


# ---------------------------------------------------------------------------
# Evolutionary loop
# ---------------------------------------------------------------------------
def _toy_target(dim: int, rng: random.Random) -> List[float]:
    return justnorm([[rng.gauss(0.0, 1.0) for _ in range(dim)]])[0]


def run_evolution(
    dim: int = 32,
    pop_size: int = 24,
    generations: int = 20,
    mutation: str = "tangent",
    sigma: float = 0.6,
    sigmas: Optional[Sequence[float]] = None,
    heavy_tail: Optional[float] = None,
    rank: int = 4,
    angle_scale: float = 1.0,
    elite_frac: float = 0.25,
    seed: int = 0,
    target: Optional[Sequence[float]] = None,
    judge: Optional[JudgeSpec] = None,
    canary: Optional[Callable[[Sequence[float]], bool]] = None,
    collapse_tol: float = 1e-3,
    outlier_tol: float = 0.05,
) -> Dict[str, object]:
    """Evolve unit vectors on the sphere against a toy target.

    Returns a dict with the best individual, its fitness and a per-generation
    history tracking ``n_outliers`` (exploratory children far from their
    parent) versus ``n_collapsed`` (children that barely moved).
    """
    # Independent streams keep runs reproducible regardless of whether the
    # caller supplies a target (no accidental population/target collisions).
    target_rng = random.Random(seed)
    pop_rng = random.Random(seed + 1)
    rng = random.Random(seed + 2)
    target = list(target) if target is not None else _toy_target(dim, target_rng)
    target = justnorm([target])[0]
    judge = judge or JudgeSpec(
        deterministic=lambda w: (_dot(w, target) + 1.0) / 2.0
    )
    canary = canary or default_canary
    if mutation not in {"gaussian", "tangent", "rotation", "householder"}:
        raise ValueError(f"unknown mutation: {mutation}")

    population = [
        justnorm([[pop_rng.gauss(0.0, 1.0) for _ in range(dim)]])[0]
        for _ in range(pop_size)
    ]
    n_elite = max(1, int(round(pop_size * elite_frac)))
    history: List[Dict[str, float]] = []
    best_ind = population[0]
    best_fitness = float("-inf")

    for gen in range(generations):
        scores = []
        rejected = 0
        for ind in population:
            if canary(ind):
                rejected += 1
                scores.append(-1e9)
                continue
            res = judge.score(ind, {"generation": gen})
            scores.append(float(res["combined"]))
        order = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
        elites = [population[i] for i in order[:n_elite]]
        if scores[order[0]] > best_fitness:
            best_fitness = scores[order[0]]
            best_ind = population[order[0]]

        s = float(sigmas[gen % len(sigmas)]) if sigmas else float(sigma)
        children: List[List[float]] = []
        distances: List[float] = []
        for _ in range(pop_size - n_elite):
            parent = elites[rng.randrange(len(elites))]
            if mutation == "gaussian":
                noise = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                child = justnorm([[p + s * n for p, n in zip(parent, noise)]])[0]
            elif mutation == "tangent":
                child = mutate_tangent_retract(
                    [parent], sigma=s, rng=rng, heavy_tail=heavy_tail
                )[0]
            elif mutation == "rotation":
                child = mutate_cayley_rotation(
                    [parent], rank=rank, angle_scale=s * angle_scale, rng=rng
                )[0]
            else:  # householder
                k = max(1, int(rank))
                refl = sample_householder_reflectors(dim, k, rng)
                child = apply_householder_chain([parent], refl)[0]
            children.append(child)
            distances.append(max(0.0, 1.0 - _dot(parent, child)))

        median_dist = (
            sorted(distances)[len(distances) // 2] if distances else 0.0
        )
        n_collapsed = sum(1 for dd in distances if dd < collapse_tol)
        n_outliers = sum(1 for dd in distances if dd > outlier_tol)

        history.append(
            {
                "generation": gen,
                "best": max(scores),
                "mean": sum(scores) / len(scores),
                "elite_mean": sum(scores[i] for i in order[:n_elite]) / n_elite,
                "n_outliers": n_outliers,
                "n_collapsed": n_collapsed,
                "n_rejected": rejected,
                "median_parent_distance": median_dist,
                "sigma": s,
            }
        )
        population = elites + children

    return {
        "mutation": mutation,
        "dim": dim,
        "pop_size": pop_size,
        "generations": generations,
        "seed": seed,
        "best": best_ind,
        "best_fitness": best_fitness,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Toy dry-run benchmark: isotropic Gaussian vs tangent vs Cayley rotation
# ---------------------------------------------------------------------------
def run_evolution_demo(
    dim: int = 32, pop_size: int = 24, generations: int = 20, seed: int = 0
) -> Dict[str, object]:
    """Compare the three mutation families on the same toy sphere problem."""
    target = _toy_target(dim, random.Random(seed))
    configs = {
        "isotropic_gaussian": {"mutation": "gaussian", "sigma": 0.7},
        "tangent_retract": {"mutation": "tangent", "sigma": 0.7},
        "cayley_rotation": {
            "mutation": "rotation",
            "sigma": 0.7,
            "rank": min(4, max(1, dim // 2)),
        },
    }
    strategies = {}
    for name, cfg in configs.items():
        res = run_evolution(
            dim=dim,
            pop_size=pop_size,
            generations=generations,
            seed=seed,
            target=target,
            **cfg,
        )
        hist = res["history"]
        strategies[name] = {
            "best_fitness": round(float(res["best_fitness"]), 6),
            "initial_mean": round(float(hist[0]["mean"]), 6),
            "final_mean": round(float(hist[-1]["mean"]), 6),
            "outlier_children": int(sum(h["n_outliers"] for h in hist)),
            "collapsed_children": int(sum(h["n_collapsed"] for h in hist)),
        }
    return {
        "mode": "dry-run",
        "dim": dim,
        "population": pop_size,
        "generations": generations,
        "seed": seed,
        "strategies": strategies,
    }


def _format_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# F6 dry-run: hyperspherical evolution",
        "",
        f"dim={summary['dim']} pop={summary['population']} "
        f"gens={summary['generations']} seed={summary['seed']}",
        "",
        "| strategy | best fitness | initial mean | final mean | outliers | collapsed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in summary["strategies"].items():
        lines.append(
            f"| {name} | {s['best_fitness']:.4f} | {s['initial_mean']:.4f} | "
            f"{s['final_mean']:.4f} | {s['outlier_children']} | "
            f"{s['collapsed_children']} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["dry-run"], default="dry-run")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args(argv)

    summary = run_evolution_demo(
        dim=args.dim,
        pop_size=args.population,
        generations=args.generations,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(_format_markdown(summary))
        print()
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
