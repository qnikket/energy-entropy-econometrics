"""One check for every fault that the review of the first version found. Each failed before its repair."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "states"))
from counting import Dial, compare, links, split, wells  # noqa: E402
from system import Valley, _better, _win_again, build, load, page  # noqa: E402


@pytest.fixture(scope="module")
def bell():
    r = np.random.default_rng(0)
    x = r.normal(size=20_000)
    d = pd.DataFrame(dict(x=x, y=x + r.normal(size=20_000)))
    return build(d, last="y", draws=5)


def test_a_hidden_number_is_summed_over_rightly(bell):
    """y is a bell curve with variance 2 when x is unknown."""
    a = bell.ask("y", pd.DataFrame(index=[0]))
    for at in (1, 2, 3):
        assert a.chance((at, np.inf))[0] == pytest.approx(stats.norm.sf(at / np.sqrt(2)), rel=0.15, abs=0.002)
    assert a.chance((4, np.inf))[0] < 0.006
    assert a.mean()[0] == pytest.approx(0, abs=0.03)


def test_backwards_in_the_tail_is_bayes(bell):
    a = bell.ask("x", pd.DataFrame(dict(y=[0.0, 2.0, 4.0])))  # x given y is a bell curve around y/2 with variance 1/2
    truth = stats.norm.sf((np.array([1.0, 1.0, 2.0]) - np.array([0.0, 1.0, 2.0])) / np.sqrt(0.5))
    got = [a.chance((1, np.inf))[0], a.chance((1, np.inf))[1], a.chance((2, np.inf))[2]]
    assert got == pytest.approx(truth, abs=0.04)
    assert a.mean() == pytest.approx([0, 1, 2], abs=0.08)


def test_zero_one_states_are_found_however_they_are_written():
    r = np.random.default_rng(1)
    kids = r.integers(0, 5, 3000)
    d = pd.DataFrame(dict(kids=kids, work=(r.random(3000) < 0.72 - 0.16 * kids).astype(int)))
    s = build(d, last="work", draws=5)
    a = s.ask("work", pd.DataFrame(dict(kids=[0])))
    assert a.chance(1)[0] == a.chance(1.0)[0] == a.chance(np.int64(1))[0] > 0.6
    assert s.effect({"work": 1}, "kids", 0, 4)[0] < -0.5
    p = page(s, {"one": {"work": 1}, "same": {"work": 1.0}}, moves=[("kids", 0, 4)], table=d)
    assert p.share[0] == p.share[1] == pytest.approx(d.work.mean(), abs=0.02)
    with pytest.raises(ValueError):
        a.chance(7)
    with pytest.raises(ValueError):
        s.effect({"work": "yes"}, "kids", 0, 4)


def test_a_pile_can_be_asked_for():
    r = np.random.default_rng(2)
    d = pd.DataFrame(dict(x=r.normal(size=3000)))
    d["hours"] = np.where(r.random(3000) < 0.4, 0.0, r.gamma(4, 10, 3000))
    s = build(d, last="hours", draws=5)
    assert s.ask("hours", pd.DataFrame(index=[0])).chance(0)[0] == pytest.approx(0.4, abs=0.03)
    with pytest.raises(ValueError):
        s.ask("hours", pd.DataFrame(index=[0])).chance(17.123)


@pytest.mark.parametrize("kind", ["number", "label"])
def test_being_empty_can_mean_something(kind):
    r = np.random.default_rng(3)
    gap = r.random(4000) < 0.4
    x = r.normal(size=4000) if kind == "number" else r.choice(["a", "b"], 4000).astype(object)
    d = pd.DataFrame(dict(x=pd.Series(x).where(~gap), y=3.0 * gap + r.normal(size=4000)))
    s = build(d, last="y", draws=5)
    share = (d.y > 1.5).mean()
    assert s.ask("y", pd.DataFrame(index=[0])).chance((1.5, np.inf))[0] == pytest.approx(share, abs=0.03)
    m = s.sample(8000)
    assert m.x.isna().mean() == pytest.approx(0.4, abs=0.03) and (m.y > 1.5).mean() == pytest.approx(share, abs=0.03)
    back = s.ask("x", pd.DataFrame(dict(y=[4.0, -1.0])))
    assert back.empty[0] > 0.9 and back.empty[1] < 0.1 and np.isfinite(back.P).all()


def test_empty_cells_in_a_later_number_do_not_break_earlier_questions():
    r = np.random.default_rng(4)
    d = pd.DataFrame(dict(a=r.choice(["u", "v"], 1000), b=r.normal(size=1000)))
    d.loc[r.random(1000) < 0.2, "b"] = np.nan
    s = build(d, last="b", draws=5)
    assert np.isfinite(s.ask("a", pd.DataFrame(dict(b=[np.nan, 0.5]))).P).all()


def test_split_says_so_when_it_cannot_tell():
    r = np.random.default_rng(5)
    # the pull grew by half and the count by one percent
    says = [split([(r.poisson(100), 100_000), (r.poisson(151), 100_000)], [(100, 1e6), (101, 1e6)]).cause for _ in range(300)]
    assert says.count("ways") < 10
    says = [split([(r.poisson(200), 1e6), (r.poisson(202), 1e6)], [(100, 1e6), (101, 1e6)]).cause for _ in range(300)]
    assert says.count("ways") < 10 and says.count("cannot tell") > 270
    says = [split([(r.poisson(400), 1e6), (r.poisson(1600), 1e6)], [(100, 1e6), (400, 1e6)]).cause for _ in range(300)]
    assert says.count("ways") > 280


def test_useless_columns_are_dropped_with_a_note():
    r = np.random.default_rng(6)
    d = pd.DataFrame(dict(same=1.0, word="x", none=np.nan, nothing=None, x=r.normal(size=200)))
    d["y"] = d.x + r.normal(size=200)
    s = build(d, last="y", draws=5)
    assert s.order == ["x", "y"] and set(s.dropped) == {"same", "word", "none", "nothing"}
    assert np.isfinite(s.ask("y", d[["same", "x"]]).P).all()
    with pytest.raises(ValueError):
        build(d.assign(x=d.x.where(d.x < 2, np.inf)), draws=5)


def test_an_unseen_label_is_not_read_as_a_common_one():
    r = np.random.default_rng(7)
    d = pd.DataFrame(dict(g=r.choice(["a", "b", "c"], 3000, p=[0.6, 0.2, 0.2])))
    d["y"] = d.g.map(dict(a=0.0, b=2.0, c=4.0)) + r.normal(size=3000)
    s = build(d, last="y", draws=5)
    with pytest.warns(UserWarning):
        odd = s.ask("y", pd.DataFrame(dict(g=["A"]))).P
    assert odd == pytest.approx(s.ask("y", pd.DataFrame(dict(g=[None]))).P)
    with pytest.raises(ValueError):
        s.effect({"y": (1, np.inf)}, "g", "a", "C ")


def test_the_page_needs_only_the_file(tmp_path):
    r = np.random.default_rng(8)
    d = pd.DataFrame(dict(x=r.normal(size=2000), g=r.choice(["a", "b"], 2000)))
    d["y"] = d.x + r.normal(size=2000)
    s = build(d, last="y", draws=20)
    s.save(tmp_path / "s")
    p = page(load(tmp_path / "s"), {"high": {"y": (1, np.inf)}, "high a": {"y": (1, np.inf), "g": "a"}}, moves=[("x", 0, 1)])
    assert p.share[0] == pytest.approx((d.y > 1).mean(), abs=0.02)
    assert p.share[1] == pytest.approx(((d.y > 1) & (d.g == "a")).mean(), abs=0.02)
    assert (p.share_low < p.share).all() and (p.share < p.share_high).all()


def test_shares_respect_groups():
    """60 firms with 25 rows each: the interval must be as wide as firms make it, not as rows would."""
    r = np.random.default_rng(9)
    hit = 0
    for w in range(40):
        g = np.repeat(np.arange(60), 25)
        d = pd.DataFrame(dict(x=r.normal(size=1500), y=r.normal(size=60)[g] + 0.5 * r.normal(size=1500)))
        s = build(d, last="y", groups=g, draws=60)
        p = page(s, {"high": {"y": (0.5, np.inf)}}, room_draws=0)
        hit += p.share_low[0] <= stats.norm.sf(0.5 / np.sqrt(1.25)) <= p.share_high[0]
    assert hit >= 34


def test_rounding_does_not_make_states():
    r = np.random.default_rng(10)
    flat = r.integers(1, 30, 2000)
    assert wells(flat) == 1 and wells(np.log(flat)) == 1
    bell = np.round(r.normal(50, 10, 3000))
    assert wells(np.log(bell[bell > 0])) == 1
    k = r.integers(0, 40, 2000)
    assert wells(np.where(r.random(2000) < 0.5, k * 0.1, k / 10)) == 1
    pay = np.exp(r.normal(6, 0.5, 15_000))
    pay = np.where(r.random(15_000) < 0.4, np.round(pay / 50) * 50, pay)  # heaps at round pay
    assert wells(np.log(pay)) == 1
    assert wells(np.r_[r.normal(0, 1, 300), r.normal(5, 1, 300)]) == 2


def test_two_trends_are_not_a_link():
    alarms = warned = 0
    for w in range(60):
        r = np.random.default_rng(100 + w)
        X = r.normal(size=(300, 4))
        X[:, :2] += np.linspace(0, 3, 300)[:, None]
        found, notes = links(X, time=True, draws=99, seed=w)
        alarms, warned = alarms + bool(found), warned + bool(notes)
    assert alarms <= 7 and warned >= 57


def test_dial_check_holds_for_many_settings_in_any_order():
    r = np.random.default_rng(11)
    ways, cost = np.array([1.0, 4, 2, 8]), np.array([0.0, 1, -1, 2])
    chance = lambda s: (lambda w: w / w.sum())(ways * np.exp(-s * cost))  # noqa: E731
    for settings in ((0.5, 1.0), (0.2, 0.4, 0.6, 0.8, 1.0), (0.8, 0.2, 1.0, 0.4, 0.6), (1.0, 0.5, 1.0)):
        p = [
            Dial([r.multinomial(3000, chance(s)) for s in settings], settings).check(r.multinomial(3000, chance(1.4)), 1.4)
            for _ in range(600)
        ]
        assert 0.02 < np.mean(np.array(p) < 0.05) < 0.085


def test_new_totals_alone_never_move_the_odds_even_with_an_empty_cell():
    a = 100 * np.eye(4) + np.arange(16).reshape(4, 4)
    a[0, 1] = 0
    b = a * np.array([1, 2, 5, 1])[:, None] * np.array([3, 1, 1, 4])
    assert max(abs(o["odds"]) for o in compare(a, b, draws=20)) < 1e-9


def test_links_names_the_problem_with_empty_cells():
    X = np.random.default_rng(12).normal(size=(100, 3))
    X[3, 1] = np.nan
    with pytest.raises(ValueError, match="empty"):
        links(X)


def test_twenty_plain_numbers_are_not_twenty_steps():
    r = np.random.default_rng(13)
    x = r.normal(size=20)
    s = build(pd.DataFrame(dict(x=x, y=x + 0.1 * r.normal(size=20))), last="y", draws=5)
    assert s.columns["x"].kind == s.columns["y"].kind == "number"


def test_a_zero_on_a_log_column_does_not_explode():
    r = np.random.default_rng(14)
    x = np.exp(r.normal(size=2000))
    s = build(pd.DataFrame(dict(x=x, y=np.log(x) + r.normal(size=2000))), last="y", draws=5)
    assert s.columns["x"].log and abs(s.ask("y", pd.DataFrame(dict(x=[0.0]))).mean()[0]) < 10


def test_many_unknown_columns_give_one_answer_per_question():
    r = np.random.default_rng(15)
    X = r.normal(size=(3000, 5))
    d = pd.DataFrame(X, columns=list("abcde"))
    d["y"] = X.sum(1) + r.normal(size=3000)
    s = build(d, last="y", draws=5)
    with pytest.warns(UserWarning):
        p = s.ask("a", pd.DataFrame(dict(y=[3.0, 3.0, 0.0, 3.0]))).chance((1, np.inf))
    assert p[0] == p[1] == p[3]
    assert p[0] == pytest.approx(stats.norm.sf((1 - 0.5) / np.sqrt(5 / 6)), abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("world", ["straight", "bent"])
def test_error_bars_cover_the_truth(world):
    """The change in the chance of a high y when x moves from 0 to 1.5. Bars that are too wide are wrong too."""
    hits, answers, bars = [], [], []
    curve = (lambda x: 0.6 * x) if world == "straight" else (lambda x: 0.5 * x**2)
    for w in range(60):
        r = np.random.default_rng(1000 + w)
        x, g = r.normal(size=1000), r.choice(["a", "b", "c"], 1000)
        y = curve(x) + 0.5 * (g == "b") + r.normal(size=1000)
        s = build(pd.DataFrame(dict(x=x, g=g, y=y)), last="y", only_last=False)
        up = lambda v: (stats.norm.sf(1.5 - curve(v)) * 2 + stats.norm.sf(1.0 - curve(v))) / 3  # noqa: E731, B023
        m, low, high = s.effect({"y": (1.5, np.inf)}, "x", 0, 1.5, rows=1000)
        hits.append(low <= up(1.5) - up(0) <= high)
        answers.append(m)
        bars.append((high - low) / 3.92)
    assert np.mean(hits) >= 0.88
    # not knowing the shape makes the bars about a quarter too wide when the truth is straight
    assert np.mean(bars) < 1.5 * np.std(answers)


def test_a_resample_chooses_its_shape_by_the_rule_of_the_reported_fit():
    """A freer shape is taken only when it is clearly better, in the table and in every resample of it."""
    r = np.random.default_rng(0)
    n = 1000
    line = r.normal(size=n)
    tried = {"line": (1.0, line), "bends": (1.0, line + 0.05 + r.normal(size=n)), "curves": (1.0, line - 0.3 + r.normal(size=n))}
    same = np.zeros((n, 3))  # resamples that repeat the table itself
    chosen = "bends" if _better(tried["bends"][1], line) else "line"
    rivals, again = _win_again((chosen, *tried[chosen]), tried, same)
    assert (again == 0).all() and [name for name, *_ in rivals] == [name for name in tried if name != chosen]
    weights = r.poisson(1, size=(n, 400)) - 1.0
    _, again = _win_again(("line", *tried["line"]), tried, weights)
    direct = [_better(np.repeat(tried["bends"][1], w), np.repeat(line, w)) for w in (weights.T + 1).astype(int)]
    assert abs(np.mean(again == 1) - np.mean(direct)) < 0.02


@pytest.mark.parametrize("step", [1.0, 2.5])
def test_evenly_spaced_values_are_a_ruler_and_not_piles(step):
    """Exam scores and grade averages: order must not be lost, and no grade is a state of its own."""
    r = np.random.default_rng(3)
    x, z = r.normal(size=(2, 1600))
    y = np.round((20 + 3 * x + 4 * z) / step) * step
    d = pd.DataFrame(dict(x=x, y=y))
    s = build(d[:800], last="y", draws=5)
    assert isinstance(s.models["y"], Valley) and not s.models["y"].piles
    a = s.ask("y", d[["x"]][800:])
    levels = np.array(a.values)
    from scipy import stats

    truth = stats.norm(20 + 3 * x[800:, None], 4)
    true = truth.cdf(levels + step / 2) - truth.cdf(levels - step / 2)
    at = np.abs(y[800:, None] - levels).argmin(1)
    rows = np.arange(800)
    assert np.log(true[rows, at]).mean() - np.log(a.P[rows, at]).mean() < 0.03
    assert np.corrcoef(a.mean(), x[800:])[0, 1] > 0.99


def test_a_real_pile_among_steps_is_still_found():
    r = np.random.default_rng(4)
    y = np.where(r.random(1500) < 0.5, 0, r.integers(1, 25, 1500)).astype(float)
    s = build(pd.DataFrame(dict(y=y)), draws=5)
    assert list(s.models["y"].piles) == [0.0]
    assert abs(s.share({"y": 0}) - (y == 0).mean()) < 0.01


def test_a_column_with_many_labels_works():
    """28 neighbourhoods in a table of house prices stopped the engine: labels past the twentieth had no fit."""
    r = np.random.default_rng(0)
    place = r.integers(0, 28, 900)
    d = pd.DataFrame(dict(place=[f"p{i:02d}" for i in place], price=100 + 5.0 * place + r.normal(0, 10, 900)))
    s = build(d, last="price", draws=2)
    high = s.ask("price", pd.DataFrame(dict(place=["p27", "p00"]))).mean()
    assert high[0] - high[1] > 80
    back = s.ask("place", pd.DataFrame(dict(price=[235.0])))
    assert back.P.shape[1] == 28 and back.P[0, [i for i, v in enumerate(back.values) if v >= "p20"]].sum() > 0.8


def _wide_table(n, labels, kinds):
    r = np.random.default_rng(16)
    d = pd.DataFrame({f"g{i}": r.choice(list("abcdefghij")[:kinds], n) for i in range(labels)})
    d[["x0", "x1", "x2"]] = r.normal(size=(n, 3))
    d["y"] = d.x0 + (d.g0 == "a") * d.x1 + r.normal(size=n)
    return d


def test_big_questions_are_answered_in_blocks_with_the_same_numbers(monkeypatch):
    import system

    d = _wide_table(800, 2, 3)
    s = build(d, last="y", draws=2, order="table")
    given = d[["y", "x1"]].iloc[:3]
    whole = s.ask("x0", given)
    monkeypatch.setattr(system, "CELLS", 50_000)
    blocks = s.ask("x0", given)
    assert np.allclose(whole.P, blocks.P, atol=1e-12) and np.allclose(whole.mean(), blocks.mean(), atol=1e-10)


def test_a_big_design_is_not_held_in_memory():
    import tracemalloc

    d, name = _wide_table(500, 6, 10), "y"
    s = build(d, last=name, draws=2, only_last=True)
    s.models[name].rich = ["line+pairs"] * 3
    n = 120_000
    frame = {c: d[c].to_numpy()[np.arange(n) % len(d)] for c in s.names if c != name}
    width = s._design({c: v[:1] for c, v in frame.items()}, s._earlier(name), "line+pairs").shape[1]
    tracemalloc.start()
    X, _ = s._inputs(name, frame)
    assert len(X[0]) == n and (X[0] @ np.ones((width, 2))).shape == (n, 2)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert width > 800 and peak < 0.5e9 < n * width * 8  # the whole design would need more
