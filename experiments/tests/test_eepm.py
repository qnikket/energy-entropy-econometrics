"""Checks of the prototype solver against an independent convex solver."""
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eepm  # noqa: E402


def objective(w, A, h, v, G, eta, m):
    kl = eta * np.sum(np.where(w > 0, w * np.log(np.maximum(w, 1e-300) / m), 0))
    return (G * np.linalg.norm(A.T @ w) + h @ w) ** 2 + np.sum(v * w**2) + kl


def reference(A, h, v, G, eta, m):
    unit = np.sqrt(np.min((G * np.linalg.norm(A, axis=1) + h) ** 2 + v))  # keeps the solver well scaled
    w = cp.Variable(len(h), nonneg=True)
    obj = cp.square(G / unit * cp.norm(A.T @ w) + (h / unit) @ w) + cp.sum_squares(cp.multiply(np.sqrt(v) / unit, w))
    if eta:
        obj += eta / unit**2 * cp.sum(cp.rel_entr(w, m))
    cp.Problem(cp.Minimize(obj), [cp.sum(w) == 1]).solve(solver=cp.CLARABEL)
    w = np.maximum(w.value, 0)
    return w / w.sum()


@pytest.mark.parametrize("seed", range(40))
def test_matches_independent_solver(seed):
    rng = np.random.default_rng(seed)
    n, p = int(rng.choice([15, 60, 200])), int(rng.choice([1, 3, 6]))
    G, M = 2.0 ** rng.integers(-4, 6), 2.0 ** rng.integers(-4, 7)
    eta = float(rng.choice([0, 0, 0.01, 0.5]))
    X = rng.normal(size=(n, p))
    x = rng.normal(size=p) * rng.choice([0, 1, 3])  # some queries sit outside the data
    A, v = X - x, 1 / rng.integers(1, 20, n).astype(float)
    h, m = M / 2 * (A**2).sum(1), np.full(n, 1 / n)
    w, gap, _, _ = eepm.solve(A, h, v, G, eta, np.log(m), 1e-7)
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-9
    ours, theirs = objective(w, A, h, v, G, eta, m), objective(reference(A, h, v, G, eta, m), A, h, v, G, eta, m)
    assert ours <= theirs + 1e-5 * abs(theirs)
    assert abs(gap) < 1e-5


def test_screening_is_exact():
    rng = np.random.default_rng(1)
    X, y, c = rng.normal(size=(600, 3)), rng.normal(size=(600, 1)), np.ones(600)
    Q, own, lm = rng.normal(size=(40, 3)), -np.ones(40, np.int64), np.zeros(600)
    for G, M in ((0.5, 0.5), (4, 4), (32, 1 / 32)):
        a = eepm.predict(X, y, c, Q, own, G, M, 0.0, lm, 50, 1e-9)[0]
        b = eepm.predict(X, y, c, Q, own, G, M, 0.0, lm, 10**9, 1e-9)[0]
        assert np.allclose(a, b, atol=1e-4)


def test_far_queries_match_too():
    rng = np.random.default_rng(0)
    X, y, c = rng.normal(size=(300, 8)), rng.normal(size=(300, 1)), np.ones(300)
    Q, lm = 3 * rng.normal(size=(12, 8)), np.zeros(300)
    f, _, _ = eepm.predict_checked(X, y, c, Q, -np.ones(12, np.int64), 8.0, 1 / 32, 0.0, lm, 10**9, 1e-7)
    for q in range(12):
        A = X - Q[q]
        w = reference(A, (A**2).sum(1) / 64, 1 / c, 8.0, 0, None)
        assert abs(f[q, 0] - w @ y[:, 0]) < 2e-3


def test_equal_when_nothing_distinguishes_rows():
    A = np.zeros((7, 2))
    w = eepm.solve(A, np.zeros(7), np.ones(7), 1.0, 0.0, np.zeros(7), 1e-9)[0]
    assert np.allclose(w, 1 / 7, atol=1e-6)


def test_weights_follow_visits_not_rows():
    A, c = np.zeros((3, 1)), np.array([1.0, 3.0, 6.0])
    w = eepm.solve(A, np.zeros(3), 1 / c, 1.0, 0.0, np.zeros(3), 1e-9)[0]
    assert np.allclose(w, c / 10, atol=1e-6)


def test_mismatch_only_matches_general_solver():
    rng = np.random.default_rng(3)
    D = rng.uniform(1, 5, (10, 80))
    W = eepm.mismatch_only(D, 0.3)
    for q in range(10):
        w = eepm.solve(np.zeros((80, 1)), 0.3 * D[q], np.ones(80), 0.0, 0.0, np.zeros(80), 1e-10)[0]
        assert np.allclose(W[q], w, atol=1e-5)


def test_recovers_a_smooth_function():
    rng = np.random.default_rng(4)
    X = rng.uniform(-2, 2, (300, 2))
    f = lambda Z: np.sin(Z[:, 0]) + 0.5 * Z[:, 1] ** 2  # noqa: E731
    fit = eepm.EEPM().fit(X, f(X) + 0.3 * rng.normal(size=300))
    Q = rng.uniform(-1.5, 1.5, (200, 2))
    assert np.sqrt(np.mean((fit.predict(Q) - f(Q)) ** 2)) < 0.15
    assert abs(fit.gap_).max() < 1e-5
