"""F6 hyperspherical evolution prototype: CPU-only invariants.

Covers scripts/f6_spherical_evolution_proto.py:
  - justnorm lands every row exactly on the unit hypersphere
  - tangent retraction and Cayley/Householder mutations preserve ||row|| == 1
  - rotations are exactly orthogonal (Q^T Q == I) with |det(Q)| == 1
  - low-rank Cayley application matches the dense (I-A)(I+A)^-1 matrix
  - Procrustes recovers an exact known rotation on synthetic representations,
    and SO(d) interpolation stays orthogonal for every alpha
  - the evolutionary loop improves fitness and tracks outlier vs collapsed
    children, canary rejection is honoured, the judge hook is pluggable
  - `--mode dry-run` exits 0

Stdlib unittest only; torch is never imported.
"""

import importlib.util
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "f6_spherical_evolution_proto.py"


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    # dataclasses + `from __future__ import annotations` needs the module
    # registered in sys.modules before exec_module.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


f6 = _load("f6_spherical_evolution_proto", Path("scripts") / "f6_spherical_evolution_proto.py")


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _matmul(A, B):
    Bt = [list(c) for c in zip(*B)]
    return [[_dot(row, col) for col in Bt] for row in A]


def _transpose(A):
    return [list(c) for c in zip(*A)]


def _orthogonality_error(Q):
    QtQ = _matmul(_transpose(Q), Q)
    n = len(QtQ)
    return max(
        abs(QtQ[i][j] - (1.0 if i == j else 0.0)) for i in range(n) for j in range(n)
    )


class TestHypersphericalProjection(unittest.TestCase):
    def test_justnorm_rows_unit(self):
        W = [[3.0, 4.0], [0.0, 0.0], [1.0, -1.0, 2.0, 0.0]]
        out = f6.justnorm(W)
        for row, src in zip(out, W):
            if any(src):
                self.assertAlmostEqual(_norm(row), 1.0, places=12)
            else:  # Dory justnorm keeps the zero row at zero (eps inside sqrt)
                self.assertEqual(row, [0.0, 0.0])
        self.assertAlmostEqual(out[0][0], 0.6, places=12)
        self.assertAlmostEqual(out[0][1], 0.8, places=12)

    def test_justnorm_empty(self):
        self.assertEqual(f6.justnorm([]), [])


class TestTangentRetract(unittest.TestCase):
    def test_norm_preserved_single_sigma(self):
        import random

        W = f6.justnorm([[random.Random(i).gauss(0, 1) for _ in range(8)] for i in range(5)])
        for sigma in (0.01, 0.5, 2.0):
            out = f6.mutate_tangent_retract(W, sigma, random.Random(7))
            for row in out:
                self.assertAlmostEqual(_norm(row), 1.0, places=12)

    def test_norm_preserved_multi_sigma_and_heavy_tail(self):
        import random

        W = f6.justnorm([[1.0, 2.0, -3.0, 0.5]] * 4)
        out = f6.mutate_tangent_retract(
            W, rng=random.Random(3), sigmas=[0.01, 1.0, 3.0], heavy_tail=3.0
        )
        for row in out:
            self.assertAlmostEqual(_norm(row), 1.0, places=12)

    def test_tangent_step_improves_target(self):
        import random

        rng = random.Random(0)
        target = f6.justnorm([[rng.gauss(0, 1) for _ in range(16)]])[0]
        start = f6.justnorm([[rng.gauss(0, 1) for _ in range(16)]])[0]
        before = _dot(start, target)
        best = before
        for _ in range(20):
            child = f6.mutate_tangent_retract([start], 0.5, rng)[0]
            best = max(best, _dot(child, target))
        self.assertGreater(best, before)


class TestCayleyRotation(unittest.TestCase):
    def _lowrank(self, d=6, k=2, scale=0.8, seed=0):
        import random

        rng = random.Random(seed)
        U = f6._normalise_columns([[rng.gauss(0, 1) for _ in range(k)] for _ in range(d)])
        V = f6._normalise_columns([[rng.gauss(0, 1) for _ in range(k)] for _ in range(d)])
        U = [[x * scale for x in row] for row in U]
        return U, V

    def test_cayley_orthogonal_and_det_one(self):
        U, V = self._lowrank()
        A = f6.skew_low_rank(U, V)
        Q = f6.cayley_matrix_from_skew(A)
        self.assertLess(_orthogonality_error(Q), 1e-12)
        self.assertAlmostEqual(f6._det(Q), 1.0, places=10)

    def test_lowrank_matches_dense(self):
        U, V = self._lowrank()
        A = f6.skew_low_rank(U, V)
        Q = f6.cayley_matrix_from_skew(A)
        W = f6.justnorm([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        fast = f6.cayley_apply_lowrank(W, U, V)
        dense = _matmul(W, _transpose(Q))  # w -> Q w in row form
        for rf, rd in zip(fast, dense):
            for a, b in zip(rf, rd):
                self.assertAlmostEqual(a, b, places=12)

    def test_mutation_preserves_norm(self):
        import random

        W = f6.justnorm([[1.0, -2.0, 0.5, 3.0, 0.0, 1.0, 2.0, -1.0]] * 3)
        out = f6.mutate_cayley_rotation(W, rank=3, angle_scale=1.5, rng=random.Random(11))
        for row in out:
            self.assertAlmostEqual(_norm(row), 1.0, places=12)

    def test_zero_rank_is_identity(self):
        import random

        W = f6.justnorm([[1.0, 2.0, 3.0, 4.0]])
        U = [[0.0] for _ in range(4)]
        V = [[0.0] for _ in range(4)]
        out = f6.cayley_apply_lowrank(W, U, V)
        for a, b in zip(out[0], W[0]):
            self.assertAlmostEqual(a, b, places=12)


class TestHouseholder(unittest.TestCase):
    def test_orthogonal_and_chain_norm(self):
        import random

        rng = random.Random(5)
        dim = 7
        refl = f6.sample_householder_reflectors(dim, 4, rng)
        H = f6.householder_matrix(refl)
        self.assertLess(_orthogonality_error(H), 1e-12)
        self.assertAlmostEqual(abs(f6._det(H)), 1.0, places=10)
        self.assertAlmostEqual(f6._det(H), 1.0, places=10)  # even chain -> rotation

        W = f6.justnorm([[rng.gauss(0, 1) for _ in range(dim)] for _ in range(4)])
        out = f6.apply_householder_chain(W, refl)
        for row in out:
            self.assertAlmostEqual(_norm(row), 1.0, places=12)

    def test_single_reflector_flips_determinant(self):
        import random

        rng = random.Random(2)
        H = f6.householder_matrix(f6.sample_householder_reflectors(5, 1, rng))
        self.assertLess(_orthogonality_error(H), 1e-12)
        self.assertAlmostEqual(f6._det(H), -1.0, places=10)


class TestProcrustes(unittest.TestCase):
    def _known_rotation(self, d=6, k=2, seed=1):
        import random

        rng = random.Random(seed)
        U = f6._normalise_columns([[rng.gauss(0, 1) for _ in range(k)] for _ in range(d)])
        V = f6._normalise_columns([[rng.gauss(0, 1) for _ in range(k)] for _ in range(d)])
        return f6.cayley_matrix_from_skew(f6.skew_low_rank(U, V))

    def test_recovers_exact_rotation(self):
        import random

        rng = random.Random(9)
        Q_true = self._known_rotation()
        X_src = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(10)]
        X_tgt = _matmul(X_src, Q_true)

        Q, residual = f6.procrustes_align(X_src, X_tgt)
        self.assertLess(_orthogonality_error(Q), 1e-10)
        self.assertLess(residual, 1e-9)
        for a, b in zip(Q, Q_true):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=8)

    def test_interpolation_stays_orthogonal(self):
        Q_true = self._known_rotation(seed=4)
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            Qa = f6.so_interpolate(Q_true, alpha)
            self.assertLess(_orthogonality_error(Qa), 1e-10)
            self.assertAlmostEqual(abs(f6._det(Qa)), 1.0, places=8)
        for a, b in zip(f6.so_interpolate(Q_true, 0.0), f6._eye(6)):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=10)
        for a, b in zip(f6.so_interpolate(Q_true, 1.0), Q_true):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=8)

    def test_procrustes_align_and_rotate_alpha(self):
        import random

        rng = random.Random(13)
        Q_true = self._known_rotation(seed=6)
        X_src = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(10)]
        X_tgt = _matmul(X_src, Q_true)
        res = f6.procrustes_align_and_rotate(X_src, X_tgt, alpha=1.0)
        self.assertLess(res["residual"], 1e-9)
        self.assertLess(res["residual_alpha"], 1e-8)
        self.assertEqual(len(res["aligned"]), len(X_src))

        partial = f6.procrustes_align_and_rotate(X_src, X_tgt, alpha=0.5)
        self.assertGreater(partial["residual_alpha"], res["residual_alpha"])


class TestEvolution(unittest.TestCase):
    def test_improves_over_generations(self):
        res = f6.run_evolution(
            dim=12, pop_size=16, generations=12, mutation="tangent", sigma=0.5, seed=3
        )
        hist = res["history"]
        self.assertGreater(hist[-1]["mean"], hist[0]["mean"])
        self.assertGreaterEqual(res["best_fitness"], hist[0]["best"])
        self.assertEqual(len(hist), 12)

    def test_tracks_outliers_and_collapsed(self):
        res = f6.run_evolution(
            dim=10,
            pop_size=16,
            generations=4,
            mutation="tangent",
            sigmas=[2.0, 1e-6],
            seed=1,
        )
        outliers = sum(h["n_outliers"] for h in res["history"])
        collapsed = sum(h["n_collapsed"] for h in res["history"])
        self.assertGreater(outliers, 0)
        self.assertGreater(collapsed, 0)
        for h in res["history"]:
            self.assertGreaterEqual(h["n_outliers"], 0)
            self.assertGreaterEqual(h["n_collapsed"], 0)
            self.assertLessEqual(h["n_outliers"] + h["n_collapsed"], 16)

    def test_canary_rejects_early(self):
        seen = []

        def canary(ind):
            seen.append(ind)
            return True  # reject everything

        res = f6.run_evolution(
            dim=6, pop_size=8, generations=2, seed=0, canary=canary
        )
        self.assertEqual(res["history"][0]["n_rejected"], 8)
        self.assertEqual(len(seen), 8 * 2)

    def test_judge_spec_llm_hook(self):
        calls = []

        def llm_judge(ind, ctx):
            calls.append(ctx.get("generation"))
            return 0.5

        judge = f6.JudgeSpec(
            deterministic=lambda w: 0.8,
            llm_judge=llm_judge,
            llm_weight=0.5,
        )
        self.assertEqual(judge.model_id, "opencode-go/muse-ember-1.1")
        out = judge.score([1.0, 0.0], {"generation": 2})
        self.assertAlmostEqual(out["pass_at_1"], 0.8)
        self.assertAlmostEqual(out["llm_qualitative"], 0.5)
        self.assertAlmostEqual(out["combined"], 0.65)
        self.assertEqual(calls, [2])

    def test_judge_without_llm_hook_uses_pass_at_1(self):
        judge = f6.JudgeSpec(deterministic=lambda w: 0.25)
        out = judge.score([1.0, 0.0])
        self.assertIsNone(out["llm_qualitative"])
        self.assertAlmostEqual(out["combined"], 0.25)

    def test_all_mutations_run(self):
        for mut in ("gaussian", "tangent", "rotation", "householder"):
            res = f6.run_evolution(
                dim=8,
                pop_size=10,
                generations=3,
                mutation=mut,
                sigma=0.5,
                rank=2,
                seed=0,
            )
            self.assertEqual(len(res["history"]), 3)
            for row in [res["best"]]:
                self.assertAlmostEqual(_norm(row), 1.0, places=12)

    def test_unknown_mutation_raises(self):
        with self.assertRaises(ValueError):
            f6.run_evolution(dim=4, pop_size=4, generations=1, mutation="nope")


class TestCLI(unittest.TestCase):
    def test_dry_run_exits_zero(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--mode",
                "dry-run",
                "--dim",
                "12",
                "--population",
                "10",
                "--generations",
                "5",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["mode"], "dry-run")
        self.assertEqual(
            set(summary["strategies"]),
            {"isotropic_gaussian", "tangent_retract", "cayley_rotation"},
        )


if __name__ == "__main__":
    unittest.main()
