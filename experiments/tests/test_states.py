"""The states tools against exact sums and against standard software."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "states"))
from counting import Dial, compare, dip, links, price, split, wells  # noqa: E402
from system import build, chances, fit_logit, inside, load, page, room  # noqa: E402


def line_world(n=500, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(r.normal(size=(n, 3)), columns=["a", "b", "c"])
    d["pay"] = 1 + d.a - 0.5 * d.b + r.normal(size=n)
    d["work"] = (d.a + d.c + r.logistic(size=n) > 0).astype(int)
    return d


def mixed_world(n=1500, seed=0):
    r = np.random.default_rng(seed)
    job = r.choice(["x", "y"], n, p=[0.6, 0.4])
    school = r.integers(8, 19, n)
    age = r.uniform(18, 65, n)
    pay = np.exp(2 + 0.08 * school + 0.01 * age + np.where(job == "x", 0.2, 0.7) * r.normal(size=n))
    return pd.DataFrame(dict(job=job, school=school, age=age, pay=pay))


# ---------------------------------------------------------------- counting


def test_no_count_no_cause():
    s = split([(100, 1000), (400, 1000)])
    assert s.cause == "not settled" and s.ways is None and s.break_even == pytest.approx(4)


def test_twin_worlds_split_by_the_count():
    table = [(100, 1000), (400, 1000)]
    more_ways = split(table, [(1, 10), (4, 10)])
    cheaper = split(table, [(1, 10), (1, 10)])
    assert more_ways.cause == "ways" and more_ways.pull == pytest.approx(0)
    assert cheaper.cause == "pull" and cheaper.pull == pytest.approx(np.log(4))


def test_split_error_matches_logit():
    v = np.array([(120, 380), (190, 310)])
    X = np.c_[np.ones(2), [0, 1]]
    fit = sm.GLM(v, X, family=sm.families.Binomial()).fit()
    s = split(v)
    assert s.total == pytest.approx(fit.params[1], abs=1e-8) and s.error == pytest.approx(fit.bse[1], rel=1e-6)


def test_price_is_poisson_with_an_offset():
    r = np.random.default_rng(0)
    ways, h = r.uniform(1, 5, 12), np.arange(12.0)
    n = r.poisson(40 * ways * np.exp(-0.2 * h))
    cost, cov, expected = price(n, ways, h)
    fit = sm.GLM(n, sm.add_constant(h), family=sm.families.Poisson(), offset=np.log(ways)).fit(tol=1e-14)
    assert -cost[0] == pytest.approx(fit.params[1], abs=1e-9)
    assert np.sqrt(cov[0, 0]) == pytest.approx(fit.bse[1], rel=1e-6)
    assert expected == pytest.approx(fit.mu, rel=1e-7)


def test_merging_slices_changes_nothing_when_ways_are_kept():
    h = np.arange(400) / 4
    ways = 1 + h / 50
    p = ways * np.exp(-0.03 * h)
    for size in (1, 10, 40, 100):
        member = np.arange(400) // size
        assert price(np.bincount(member, p) * 1e4, ways, h, member)[0][0] == pytest.approx(0.03, abs=1e-8)


def test_dial_recovers_ways_and_cost():
    ways, cost = np.array([1.0, 4, 2, 8]), np.array([0.0, 1, -1, 2])
    chance = lambda s: (lambda w: w / w.sum())(ways * np.exp(-s * cost))  # noqa: E731
    d = Dial([1e9 * chance(0.5), 1e9 * chance(1.0)], [0.5, 1.0])
    assert np.exp(d.log_ways) == pytest.approx(ways, rel=1e-6)
    assert d.cost == pytest.approx(cost, abs=1e-6)
    assert d.predict(1.5) == pytest.approx(chance(1.5), rel=1e-6)
    with pytest.raises(ValueError):
        Dial([chance(1), chance(1)], [1.0, 1.0])


def test_wells():
    r = np.random.default_rng(1)
    assert wells(r.normal(size=500)) == 1
    assert wells(np.r_[r.normal(0, 1, 300), r.normal(8, 1, 300)]) == 2
    assert wells(np.r_[r.normal(0, 1, 300), r.normal(8, 1, 300), r.normal(16, 1, 300)]) == 3
    assert wells(np.full(50, 3.0)) == 1
    assert wells(r.integers(0, 10, 1000)) == 1  # rounded flat numbers are still one state


def test_dip_matches_a_linear_program():
    """Smallest distance to a curve that bends up and then down, with the free gap tried everywhere."""
    from scipy.optimize import linprog

    r = np.random.default_rng(5)
    for n in (6, 9, 12, 25, 40):
        x = np.sort(r.normal(size=n) + 3 * (r.random(n) < 0.5))
        best = 1.0
        for m in range(n - 1):
            A, b = [], []
            for i in range(n):  # G stays within t of the step function on both sides of each jump
                e = np.eye(n + 1)[i]
                A += [e - np.eye(n + 1)[n], -e - np.eye(n + 1)[n]]
                b += [i / n, -(i + 1) / n]
            slope = [(np.eye(n + 1)[i + 1] - np.eye(n + 1)[i]) / (x[i + 1] - x[i]) for i in range(n - 1)]
            A += [-s for s in slope]
            b += [0] * len(slope)
            # slopes rise before gap m and fall after it
            A += [slope[i] - slope[i + 1] for i in range(m - 1)] + [slope[i + 1] - slope[i] for i in range(m + 1, n - 2)]
            b += [0] * (len(A) - len(b))
            fit = linprog(np.eye(n + 1)[n], A_ub=np.array(A), b_ub=b, bounds=[(0, 1)] * (n + 1))
            best = min(best, fit.fun)
        assert dip(x) == pytest.approx(best, rel=2e-4)


def test_links_find_a_line_and_a_bend():
    r = np.random.default_rng(2)
    X = r.normal(size=(400, 4))
    X[:, 1] += X[:, 0]
    X[:, 3] = X[:, 2] ** 2 + 0.3 * r.normal(size=400)
    found = {f[:2] for f in links(X)[0]}
    assert found == {(0, 1), (2, 3)}


def test_links_with_groups():
    r = np.random.default_rng(3)
    g = np.repeat(np.arange(60), 5)
    X = r.normal(size=(60, 3))[g] + 0.3 * r.normal(size=(300, 3))
    X[:, 2] += X[:, 0]
    mixed = r.permutation(300)  # the rows of a group need not stand together
    for order in (np.arange(300), mixed):
        found, warnings = links(X[order], groups=g[order])
        assert (0, 2) in {f[:2] for f in found} and not warnings
    odd = np.repeat(np.arange(24), np.arange(1, 25))
    assert links(X, groups=odd)[1]  # every group has its own size: the approximate way, with a warning


# ---------------------------------------------------------------- the system


def test_plain_system_is_ols():
    d = line_world()[["a", "b", "c", "pay"]]
    s = build(d, last="pay", plain=True)
    fit = sm.OLS(d.pay, sm.add_constant(d[["a", "b", "c"]])).fit()
    m = s.models["pay"]
    slope = m.b[1:] / [s.columns[c].spread for c in "abc"]
    assert slope == pytest.approx(fit.params.to_numpy()[1:], rel=1e-8)
    assert m.s**2 == pytest.approx(fit.ssr / len(d), rel=1e-8)
    X, _ = s._inputs("pay", {c: d[c].to_numpy() for c in d})
    assert m.log_density(d.pay, X).sum() == pytest.approx(fit.llf, rel=1e-4)
    assert m.mean(X) == pytest.approx(fit.fittedvalues.to_numpy(), abs=1e-8)


def test_a_straight_world_keeps_its_line():
    """The version without a line must not win just because its misses are wider."""
    d = line_world(400, seed=8)[["a", "b", "c", "pay"]]
    s = build(d, last="pay", only_last=True, draws=2)
    assert s.report["pay"]["line"] == "line"


def test_plain_system_is_logit():
    d = line_world()[["a", "b", "c", "work"]]
    s = build(d, last="work", plain=True)
    fit = sm.Logit(d.work, sm.add_constant(d[["a", "b", "c"]])).fit(disp=0, tol=1e-12)
    slope = s.models["work"].B[1:, 0] / [s.columns[c].spread for c in "abc"]
    assert slope == pytest.approx(fit.params.to_numpy()[1:], abs=1e-6)


def test_logit_gradient_is_zero_with_a_ridge():
    r = np.random.default_rng(3)
    X = np.c_[np.ones(300), r.normal(size=(300, 4))]
    k = r.integers(0, 4, 300)
    B = fit_logit(X, k, 4, 5.0)
    G = X.T @ (chances(X, B)[:, 1:] - np.eye(4)[k][:, 1:])
    G[1:] += 5.0 * (B[1:] - B[1:].sum(1, keepdims=True) / 4)
    assert np.abs(G).max() < 1e-3


def test_inputs_that_do_not_matter_give_back_the_shares():
    r = np.random.default_rng(6)
    n = 1500
    k = r.choice(8, n, p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.03, 0.015, 0.005])
    d = pd.DataFrame(dict(a=r.normal(size=n) ** 3, b=r.integers(0, 15, n), c=r.choice(list("xyz"), n), k=k))
    s = build(d, last="k", draws=5)
    share = np.bincount(k) / n
    assert s.report["k"]["ridge"] == np.inf
    assert np.abs(s.ask("k", d[["a", "b", "c"]].iloc[:50]).P - share).max() < 1e-9
    assert np.abs(s.ask("k", d[["a", "b", "c"]].iloc[:50], draw=0).P - share).max() < 0.05


@pytest.mark.parametrize("ridge", [0.1, 10.0, 1000.0])
def test_logit_reaches_the_bottom_for_every_ridge(ridge):
    """Overlapping inputs of very different sizes, checked by the size of the slope that is left."""
    r = np.random.default_rng(7)
    x = r.normal(size=600)
    X = np.c_[np.ones(600), x, np.maximum(x, 0), np.maximum(x - 1, 0), 100 * r.random((600, 2))]
    k = np.minimum(r.poisson(np.exp(0.5 * x)), 5)
    B = fit_logit(X, k, 6, ridge)
    G = X.T @ (chances(X, B)[:, 1:] - np.eye(6)[k][:, 1:])
    G[1:] += ridge * (B[1:] - B[1:].sum(1, keepdims=True) / 6)
    assert np.abs(G / np.sqrt((X**2).sum(0))[:, None]).max() < 0.01


def test_chances_add_to_one_and_agree_with_brute_force():
    d = mixed_world()
    s = build(d, last="pay")
    ask = d.iloc[:5]
    direct = s.ask("pay", ask[["job", "school", "age"]])
    assert direct.P.sum(1) == pytest.approx(1)
    back = s.ask("school", ask[["job", "age", "pay"]])
    assert back.P.sum(1) == pytest.approx(1)
    # Bayes by hand for the first case
    row = ask.iloc[[0]]
    parts = []
    for v in s.columns["school"].levels:
        f = {c: row[c].to_numpy() for c in row}
        f["school"] = np.array([v])
        parts.append(sum(s._log_chance(c, f)[0] for c in ("school", "age", "pay")))
    q = np.exp(np.array(parts) - max(parts))
    assert back.P[0] == pytest.approx(q / q.sum(), rel=1e-9)


def test_hidden_cells_are_summed_over():
    d = mixed_world()
    s = build(d, last="pay")
    ask = d.iloc[:4][["job", "school", "age"]].copy()
    ask.loc[ask.index[0], "job"] = None
    got = s.ask("pay", ask).P[0]
    ages = ask.iloc[[0, 0]].copy()
    ages["job"] = s.columns["job"].levels
    prior = s.ask("job", ask.iloc[[0]][["school", "age"]]).P[0]
    assert got == pytest.approx(prior @ s.ask("pay", ages).P, abs=1e-9)


def test_drawing_unknown_cells_agrees_with_summing_them():
    d = mixed_world()
    s = build(d, last="pay")
    for column, told in (("pay", ["school"]), ("school", ["pay"])):
        ask = d.iloc[:5][told]
        exact = s._sum_over(column, ask, told, None, 60)[0]
        drawn = s._sum_over(column, ask, told, None, 60, most=100)[0]
        assert np.abs(exact - drawn).sum(1).max() < 0.15


def test_save_delete_load(tmp_path):
    d = mixed_world()
    s = build(d, last="pay")
    ask = d.iloc[:20][["job", "age", "pay"]].copy()
    first = s.ask("school", ask).P, s.effect({"pay": (20, 60)}, "school", 12, 16, rows=200)
    s.save(tmp_path / "s.npz")
    del s, d
    t = load(tmp_path / "s.npz")
    assert np.array_equal(first[0], t.ask("school", ask).P)
    assert first[1] == t.effect({"pay": (20, 60)}, "school", 12, 16, rows=200)


def test_sample_follows_the_table():
    d = mixed_world(4000)
    m = build(d, last="pay").sample(20000)
    assert m.school.astype(float).mean() == pytest.approx(d.school.mean(), abs=0.15)
    assert np.log(m.pay.astype(float)).std() == pytest.approx(np.log(d.pay).std(), rel=0.06)


def test_room_counts_equal_states():
    assert room(np.repeat(np.arange(8), 500)) == pytest.approx(8, rel=0.01)
    assert room(np.zeros(10)) == pytest.approx(1)


def test_inside():
    d = pd.DataFrame(dict(pay=[1.0, 5, 9], job=["x", "y", "x"]))
    assert list(inside(d, {"pay": (1, 9), "job": "x"})) == [False, False, True]


def test_changing_only_the_totals_moves_the_ratio_and_not_the_odds():
    r = np.random.default_rng(4)
    a = r.uniform(50, 100, (4, 4)) + 400 * np.eye(4)
    b = a * np.array([1, 2, 5, 1])[:, None] * np.array([3, 1, 1, 4])
    out = compare(a, b, draws=50)
    assert max(abs(o["odds"]) for o in out) < 1e-9
    assert max(abs(o["ratio"]) for o in out) > 0.1
    assert max(abs(o["from_pull"]) for o in out) < 1e-9


def test_visits_to_an_impossible_state_are_refused():
    with pytest.raises(ValueError):
        split((5, 10), (0, 10))
    with pytest.raises(ValueError):
        price([5, 10, 3], [1, 0, 1], [0.0, 1, 2])


def test_fitting_only_the_last_column_gives_the_same_fit():
    d = mixed_world(600)
    a, b = build(d, last="pay").models["pay"], build(d, last="pay", only_last=True).models["pay"]
    assert np.array_equal(a.b, b.b) and np.array_equal(a.R_draws, b.R_draws)


def test_page():
    d = mixed_world(800)
    s = build(d, last="pay")
    p = page(
        s,
        {"rich": {"pay": (40, np.inf)}, "rich y": {"pay": (40, np.inf), "job": "y"}},
        moves=[("school", 12, 16)],
        ways={"rich": (1, 1)},
        table=d,
    )
    assert p.rows[0] == (d.pay > 40).sum() and list(p.cause == "not settled") == [False, True]
    assert (
        (p["school low"] <= p["school 12->16"]).all()
        and (p.room <= 1.05 * p.room_all).all()
        and (p.share - p.share_seen).abs().max() < 0.03
    )
