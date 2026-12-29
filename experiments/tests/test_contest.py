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
