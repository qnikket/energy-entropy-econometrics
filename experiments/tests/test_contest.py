"""The contest must not favour anybody. Each check here is a fault that an auditor found before the scores were read."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("questions", "states")]
import contest  # noqa: E402
import rivals  # noqa: E402


def test_no_slice_is_a_hair_wide():
    r = np.random.default_rng(0)
    y = np.r_[np.zeros(400), np.full(120, 0.8), r.random(1480) * 2]
    v, cuts = np.unique(y), contest.slices(y)
    below = np.searchsorted(v, cuts) - 1
    assert np.allclose(cuts, (v[below] + v[below + 1]) / 2)
    assert np.searchsorted(cuts, 0.0) == 0 and np.searchsorted(cuts, v[1]) == 1  # the large pile has a slice of its own
    held = np.bincount(np.searchsorted(cuts, y), minlength=len(cuts) + 1)
    assert held.min() >= 0.005 * len(y) and len(cuts) >= 14


def test_an_empty_label_is_not_read_as_the_first_label():
    train = pd.DataFrame(dict(g=pd.Series(["a", None, "b", "a"], dtype=object), v=[1.0, 2.0, np.nan, 4.0]))
    X, Z = rivals.matrix(train, train)
    assert not np.array_equal(np.delete(X[0], 1), np.delete(X[1], 1))
    assert len(np.unique(X[:3, 2:], axis=0)) == 3 and np.array_equal(X, Z)


@pytest.mark.parametrize("copies", [1, 3])
def test_trees_do_not_tune_themselves_on_copies_of_their_own_rows(copies):
    r = np.random.default_rng(1)
    n = 400
    y = r.integers(0, 4, n).astype(float)  # nothing to learn
    X = np.vstack([np.c_[np.ones(n), r.normal(size=(n, 5))]] * copies)
    q = np.c_[np.ones(500), r.normal(size=(500, 5))]
    F = rivals.tuned_trees(X, np.tile(y, copies), q, np.arange(3) + 0.5, copies)[0]
    P = np.diff(np.c_[np.zeros(500), F, np.ones(500)], axis=1)
    assert np.abs(P - 0.25).max() < 0.2


def test_an_outcome_with_few_values_or_a_pile_gets_the_right_slices():
    """The two steps ended in a crash on an outcome with twelve values. Plain shares must come back exactly."""
    r = np.random.default_rng(2)

    def labels(X, k, Q):
        return np.tile(np.bincount(k, minlength=t.many) / len(k), (len(Q), 1))

    def amount(X, v, Q):
        return np.tile(np.bincount(np.searchsorted(t.cuts, v), minlength=t.many) / len(v), (len(Q), 1))

    few = r.choice(np.arange(12.0), 1000, p=np.r_[0.3, 0.2, np.full(10, 0.05)])
    zeros = np.where(r.random(1000) < 0.3, 0, r.gamma(2, 1, 1000))
    middle = np.where(r.random(1000) < 0.2, 0.8, r.random(1000) * 2)
    for y in (few, zeros, middle):
        t = contest.Target(pd.DataFrame(dict(y=y)), "y")
        P = contest.in_steps(np.zeros((1000, 1)), y, np.zeros((3, 1)), t, labels, amount)
        assert np.allclose(P, np.bincount(np.searchsorted(t.cuts, y), minlength=t.many) / 1000)


def test_a_bin_with_a_common_value_at_its_edge_is_split_by_its_rows():
    y = np.r_[np.full(90, 1.0), np.linspace(1.1, 1.9, 10)]
    ((i, w),) = contest._at(np.array([1.05]), np.array([0.0, 1.0, 2.0, 3.0]), y)
    assert i == 1 and w == 0.9


def test_rivals_may_use_the_order_of_the_slices():
    r = np.random.default_rng(3)
    x = r.normal(size=(1500, 3))
    y = x[:, 0] + 0.3 * r.normal(size=1500)
    t = contest.Target(pd.DataFrame(dict(y=y[:1000])), "y")
    X, k = np.c_[np.ones(1500), x], np.searchsorted(t.cuts, y)
    F, held_out = rivals.tuned_average(X[:1000], y[:1000], X[1000:], t.cuts)
    by_label = rivals.tuned_trees(X[:1000], k[:1000].astype(float), X[1000:], np.arange(t.many - 1) + 0.5)[0]
    loss = [t.loss(contest._by_cut(A), k[1000:]).mean() for A in (F, by_label)]
    assert loss[0] < loss[1] - 0.05
    out = np.random.default_rng(0).permutation(1000) % 5 == 0
    assert len(held_out) == out.sum() and abs(t.loss(contest._by_cut(held_out), k[:1000][out]).mean() - loss[0]) < 0.15


def test_ranks_put_a_cut_between_the_values_it_separates():
    y = np.r_[np.zeros(30), np.arange(1, 71)]
    f, at = contest.ranks(y)
    cuts = np.array([0.5, 10.5, 70.5])
    assert (f(np.array([0.0, 10.0, 70.0])) < at(cuts)).all()
    assert (f(np.array([1.0, 11.0])) > at(cuts[:2])).all()


def test_the_scores_are_not_read_before_all_jobs_are_in(tmp_path):
    pd.DataFrame(dict(method="system", table="earnings", repeat=0, question="forward", row=[1, 2], loss=1.0, seconds=1.0)).to_csv(
        tmp_path / "one.csv.gz", index=False
    )
    with pytest.raises(SystemExit, match="1 of 270"):
        contest.read(tmp_path)
