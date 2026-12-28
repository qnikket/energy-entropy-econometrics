"""The competing methods must work as well as they can, or a win over them means nothing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common import Smoother, _smooth
from eepm import EEPM, GRID_G, GRID_M


def test_local_linear_extrapolates_along_the_slope_at_the_edge():
    """With a narrow bandwidth, a distant query must not collapse onto the nearest point."""
    x = np.linspace(0, 3, 200)
    y = np.sin(3 * x) + np.random.default_rng(0).normal(0, 0.02, 200)
    m = Smoother(True).fit(x[:, None], y)
    assert m.width_ < 0.5
    near, far = m.predict(np.array([[3.5], [4.0]])) - np.sin(9)
    slope = 3 * np.cos(9)
    assert abs(near / (0.5 * slope) - 1) < 0.25 and abs(far / slope - 1) < 0.25


def test_kernel_average_is_centred_at_the_query_everywhere():
    x = np.linspace(0, 1, 30)
    m = Smoother(False).fit(x[:, None], x**2)
    z = (1.4 - m.mean_[0]) / m.sd_[0]
    w = np.exp(-0.5 * ((m.X[:, 0] - z) ** 2 - np.min((m.X[:, 0] - z) ** 2)) / m.width_**2)
    assert abs(m.predict(np.array([[1.4]]))[0] - w @ x**2 / w.sum()) < 1e-10


def test_leave_one_out_equals_refitting_without_the_row():
    x = np.linspace(-1.5, 1.5, 10)[:, None]
    Y = np.random.default_rng(3).normal(size=(10, 1)) + 2 * x
    for linear in (False, True):
        for width in (0.1, 0.5):
            own = _smooth(x, Y, np.ones(10), x, np.arange(10), width, linear)
            for i in range(10):
                refit = _smooth(np.delete(x, i, 0), np.delete(Y, i, 0), np.ones(9), x[i:i + 1], np.array([-1]), width, linear)
                assert abs(own[i, 0] - refit[0, 0]) < 1e-6


def test_local_linear_leans_on_real_rows_when_inputs_move_together():
    """The corner of the data box can be empty. The line must be fitted where there are data."""
    rng = np.random.default_rng(4)
    t = rng.uniform(-1, 1, 400)
    X = np.column_stack([t, t + rng.normal(0, 0.05, 400)])
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.01, 400)
    q = np.array([[1.5, -1.0], [1.3, 1.3], [-1.4, -1.2]])
    f = _smooth(X, y[:, None], np.ones(400), q, -np.ones(3, np.int64), 0.3, True)[:, 0]
    assert np.allclose(f, q[:, 0] - 2 * q[:, 1], atol=0.3)


def test_smoothers_are_unchanged_inside_the_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 2))
    y = np.sin(X[:, 0]) + X[:, 1]
    q = X[np.all(abs(X) < 1, axis=1)][:10] + 0.01
    for linear in (False, True):
        m = Smoother(linear).fit(X, y)
        Z, z = (X - m.mean_) / m.sd_, (q - m.mean_) / m.sd_
        for k in range(len(q)):
            w = np.exp(-0.5 * np.sum((Z - z[k]) ** 2, axis=1) / m.width_**2)
            A = np.column_stack([np.ones(80), Z - z[k]]) if linear else np.ones((80, 1))
            by_hand = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))[0]
            assert abs(m.predict(q[k:k + 1])[0] - by_hand) < 1e-3


def test_entropy_is_tuned_together_with_the_mismatch_strength():
    """Entropy flattens the weights, so its best partner is a larger M than without entropy."""
    rng = np.random.default_rng(2)
    X = np.sort(rng.uniform(-1, 1, 120))[:, None]
    y = np.sin(3 * X[:, 0]) + rng.normal(0, 0.3, 120)
    fit = EEPM(entropy=True).fit(X, y)
    tried = {(M, eta) for _, M, eta in fit.path_}
    for eta in (1e-2, 1e-1, 1.0):
        assert len({M for M, e in tried if e == eta}) >= 3
    assert fit.path_[fit.best_] == min(fit.path_.values())


def test_tuning_finds_the_best_setting_on_the_grid():
    """G and M trade off, so moving one at a time can stop short of the best pair."""
    missed = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = rng.uniform(-1, 1, (60, 1 + seed % 3))
        y = np.sin(3 * X[:, 0]) + X.sum(1) ** 2 + rng.normal(0, 0.5, 60)
        fit = EEPM().fit(X, y)
        missed += fit.path_[fit.best_] > 1.01 * min(fit._loss(g, m, 0.0) for g in GRID_G for m in GRID_M)
    assert missed == 0
