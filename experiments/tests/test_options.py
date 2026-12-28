"""The distribution nearest to a reference must really be the nearest one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from scipy.stats import norm

import level4_options as lv


def market(skew, spread=0.03, near=0.05):
    """Synthetic option list with a volatility that falls as the strike rises."""
    F, K = 100.0, np.arange(70.0, 121.0, 1.0)
    x = np.log(K / F)
    call = K >= F
    price = lv.black(F, K, 0.06 * np.exp(-skew * x), 1.0, call)
    seen = abs(x) <= near
    return F, lv.payoff(F, 1.0, K[seen], call[seen]), price[seen], np.maximum(spread * price[seen], 0.01)


@pytest.mark.parametrize("skew", [0.5, 2.0, 4.0])
def test_entropy_solution_is_optimal_even_when_the_reference_has_tiny_tails(skew):
    F, A, price, half = market(skew)
    m = norm.pdf(lv.X, -0.0018, 0.06) + 1e-12
    m /= m.sum()
    q = lv.constrained("entropy", m, F, A, price, half)
    miss = np.maximum(abs(A @ q - price) / half - 1, 0).sum()
    assert abs(q.sum() - 1) < 1e-8 and abs(np.exp(lv.X) @ q - 1) < 1e-7
    value = np.sum(q * np.log(np.maximum(q, 1e-300) / m)) + 100 * miss
    # weak duality: for any multipliers, the dual value is a lower bound on the best possible value
    assert value - lv.LAST["bound"] < 1e-6 * (1 + value)


def test_entropy_solution_matches_a_convex_solver_on_an_easy_problem():
    import cvxpy as cp
    F, A, price, half = market(1.0)
    m = np.full(len(lv.X), 1 / len(lv.X))
    q, z = cp.Variable(len(lv.X), nonneg=True), cp.Variable(len(price), nonneg=True)
    rules = [cp.sum(q) == 1, np.exp(lv.X) @ q == 1, cp.abs(cp.multiply(1 / half, A @ q - price)) <= 1 + z]
    best = cp.Problem(cp.Minimize(cp.sum(cp.rel_entr(q, m)) + 100 * cp.sum(z)), rules).solve(solver=cp.CLARABEL)
    mine = lv.constrained("entropy", m, F, A, price, half)
    value = np.sum(mine * np.log(np.maximum(mine, 1e-300) / m)) + 100 * np.maximum(abs(A @ mine - price) / half - 1, 0).sum()
    assert abs(value - best) < 1e-5
