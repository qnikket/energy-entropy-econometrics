"""Checks of the counting models used for the four questions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "questions"))
import papers  # noqa: E402
import payments  # noqa: E402
import printed  # noqa: E402
import shares  # noqa: E402


def test_the_ways_to_print_a_pair_match_brute_force():
    r = np.random.default_rng(0)
    error, t = 2.5 + r.uniform(size=400_000), 1.8 + 0.2 * r.uniform(size=400_000)
    c = np.floor(t * error + 0.5)
    K = printed.ways([5, 6, 4], [3] * 3, [1] * 3)
    inside = (printed.MIDDLE > 1.8) & (printed.MIDDLE < 2)
    ours = np.asarray(K[:, inside].sum(1)).ravel() / inside.sum()
    assert ours == pytest.approx([(c == j).mean() for j in (5, 6, 4)], abs=0.004)


@pytest.mark.parametrize("s, r", [(2, 1), (7, 1), (33, 1), (150, 1), (12, 10.0), (40, 0.1)])
def test_every_true_t_prints_something(s, r):
    c = np.arange(0, int(13 * s / r) + 2)
    K, inside = printed.ways(c, np.full(len(c), s), np.full(len(c), r)), printed.in_window(c, s, r)
    assert np.asarray(K.sum(0)).ravel()[printed.MIDDLE < 11] == pytest.approx(1, abs=1e-9)
    assert np.asarray(K[inside].sum(0)).ravel() == pytest.approx(printed.all_ways([s], [r])[0], abs=1e-9)


def _literature(step, n=12_000, seed=0):
    r = np.random.default_rng(seed)
    t = r.gamma(1.5, 1.6, 4 * n)
    t = t[r.random(len(t)) < np.where(t > 1.96, 1, 1 / (1 + step))][:n]
    s = r.choice([1, 2, 3, 5, 8, 14, 27, 60, 130, 400], len(t))
    c = np.floor(t * (s + r.uniform(-0.5, 0.5, len(t))) + 0.5)
    return pd.DataFrame(dict(c=c, s=s, r=1.0, article=r.integers(0, 200, len(t))))


def test_rounding_alone_is_not_taken_for_selection():
    d = _literature(0.0)
    ours, plain = printed.counting(printed.prepare(d), 1.96), printed.published("no fix", d, 1.96)
    assert abs(ours.step) < 2.6 * ours.step_error
    assert plain.step > 3 * plain.step_error


def test_real_selection_is_found():
    ours = printed.counting(printed.prepare(_literature(0.6)), 1.96)
    assert ours.step == pytest.approx(np.log(1.6), abs=2.6 * ours.step_error)
    assert ours.step > 3 * ours.step_error


def test_dropped_final_zeros_are_put_back():
    x = papers.digits(pd.Series(["0.250", "1.2", "3", "a"]), pd.Series(["0.1", "0.35", "2", "1"]))
    assert x.c[:3].tolist() == [250, 120, 3] and x.s[:3].tolist() == [100, 35, 2]
    assert x.fine.tolist() == [True, True, True, False]


def test_payments_split_finds_nothing_when_rates_are_dealt_at_random():
    r = np.random.default_rng(1)
    d = pd.DataFrame(
        dict(size=r.choice([2000, 3000, 4000, 5000, 7500, 10_000.0], 9000), rate=r.choice(np.arange(8, 20) / 100, 9000), months=36)
    ).assign(cell=r.integers(0, 5, 9000))
    C = payments.Cells(d)
    seen, ways, pull, error = C.split(payments.on_target(C.pay, 15))
    assert abs(pull) < 3 * error
    m = C.expected(payments.on_target(C.pay, 15), 0.3)
    assert np.bincount(C.i, m, C.sizes) == pytest.approx(np.bincount(C.i, C.n, C.sizes), rel=1e-4)


def test_payments_split_finds_borrowers_who_aim():
    r = np.random.default_rng(2)
    d = pd.DataFrame(
        dict(size=r.choice(np.arange(20, 200) * 100.0, 20_000), rate=r.choice(np.arange(60, 200) / 1000, 20_000), months=36, cell=0)
    )
    q = payments.aiming(d, 0.02, r)
    seen, ways, pull, error = payments.Cells(q).split(payments.on_target(payments.Cells(q).pay))
    assert pull > 5 * error


def test_unchanged_prices_match_brute_force():
    x = stats.t.rvs(4, size=400_000, random_state=0)
    u = np.random.default_rng(0).random(len(x))
    for a in (0.3, 1, 4):
        k = np.abs(np.floor(x / a + u))
        for j in (0, 1, 2):
            assert float(shares.Ways(4).table(np.array(a), np.array(float(j)))) == pytest.approx((k == j).mean(), abs=0.004)


def test_the_list_in_use_is_read_from_last_digits():
    r = np.random.default_rng(3)
    v = 300 + 100 * r.random(20_000)
    use = r.choice([0.05, 0.5, 1.0], len(v), p=[0.6, 0.1, 0.3])
    x = pd.DataFrame(dict(share="a", day="20240101", last=np.round(np.round(v / use) * use, 2)))
    lists, w = shares.lists_used(x, pd.Series({"a|202401": 0.05}))[0.05, 2]
    assert dict(zip(lists, w))[0.05] == pytest.approx(0.6, abs=0.03) and dict(zip(lists, w))[1.0] == pytest.approx(0.3, abs=0.03)


def test_articles_with_the_same_number_in_two_journals_are_two_articles(tmp_path):
    d = pd.DataFrame(dict(mu_str=["1.20", "0.50", "0.70", "2.10"], sigma_str=["0.60", "0.21", "0.33", "1.00"], report="s", method="IV"))
    d = d.assign(article=[1, 1, 1, 2], journal=["A", "B", "A", "A"], year=[2015, 2015, 2018, 2015], FINANCE=0)
    d.to_stata(tmp_path / "MM_new.dta", write_index=False)
    assert papers.recent(tmp_path).article.nunique() == 4


@pytest.mark.parametrize("method", ["counting the ways", "no fix"])
def test_equal_say_for_every_article(method):
    """One article with 50 copies of its tests must not count more than the others."""

    def read(x):
        return printed.counting(printed.prepare(x), 1.96) if method == "counting the ways" else printed.published(method, x, 1.96)

    d = _literature(0.0, n=3000)
    many = pd.concat([d, *[d[d.article == 0]] * 50], ignore_index=True)
    a, b = read(printed.one_say(d)), read(printed.one_say(many))
    assert abs(a.step - b.step) < 0.03 * a.step_error and a.step_error == pytest.approx(b.step_error, rel=0.02)
    assert abs(read(many).step - read(d).step) > 0.3 * a.step_error  # without it, that article does count more
