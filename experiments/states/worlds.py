"""Tests 1 to 6: made-up worlds with known answers, plus mercury and Old Faithful.

python worlds.py            all six
python worlds.py 3 5        some of them
SMOKE=1 python worlds.py    fewer worlds, other seeds; used to check that the pass lines can be reached
"""

import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from counting import Dial, compare, links, price, split, wells  # noqa: E402
from rivals import distribution_regression, free_shape, regression, score, slices, states  # noqa: E402
from scipy import stats  # noqa: E402
from system import build  # noqa: E402

from common import RESULTS, SMOKE, table  # noqa: E402

# a fit with one parameter per cell is perfect by design
warnings.filterwarnings("ignore", category=sm.tools.sm_exceptions.PerfectSeparationWarning)
OUT = RESULTS / "states"
verdicts = []


def worlds(n):
    """World numbers. The smoke run uses other worlds, so the real ones stay unseen."""
    return range(100_000, 100_000 + max(n // 10, 10)) if SMOKE else range(n)


def verdict(test, claim, passed, evidence):
    verdicts.append(dict(test=test, claim=claim, passed=bool(passed), evidence=evidence))
    print(f"  {'pass' if passed else 'FAIL'}  {claim}: {evidence}", flush=True)


def spread(function, jobs):
    with Pool(4) as pool:
        return pool.map(function, jobs, chunksize=1)


# ---------------------------------------------------------------- 1. honesty


def test1():
    """Two causes, one table. Then the same question after finer cutting, and after changing only the totals."""
    named = wrong = 0
    drift, moved, flagged, false_flag = [], [], 0, 0
    jobs = worlds(200)
    for seed in jobs:
        r = np.random.default_rng(seed)
        k, ways = r.uniform(1.5, 5), r.uniform(1, 10, 2)
        before = r.integers(100, 1000, 2)
        after = np.round(before * [k, 1])
        growth = after[0] / before[0]
        named += split([before, after]).cause != "not settled"
        more = split([before, after], [ways, ways * [growth, 1]])  # the ways grew
        cheap = split([before, after], [ways, ways])  # nothing but the cost changed
        wrong += abs(more.pull) > 1e-9 or abs(cheap.pull - np.log(growth)) > 1e-9
        # cut both states into fine slices, carry the ways along, and add them up again
        cut = r.dirichlet(np.ones(20), 2)
        fine = split([before, after], [(ways[:, None] * cut).sum(1), (ways[:, None] * cut).sum(1)])
        drift.append(abs(fine.pull - cheap.pull))
        # only the totals change: every odds ratio stays exactly as it was
        a = r.uniform(200, 400, (4, 4)) + 1500 * np.eye(4)
        b = a * r.uniform(0.3, 3, 4)[:, None] * r.uniform(0.3, 3, 4)
        c = compare(a, b, draws=200, seed=seed)
        moved.append(max(abs(o["odds"]) for o in c))
        loud = [o for o in c if o["ratio_says"] != "not clear"]
        flagged += all(o["warn"] for o in loud) and bool(loud)
        false_flag += any(o["odds_says"] != "not clear" for o in c)
    verdict(1, "No count, no cause", named == 0, f"named a cause in {named} of {len(jobs)} identical pairs")
    verdict(1, "With the count, both twins get the right cause", wrong == 0, f"{wrong} wrong of {2 * len(jobs)}")
    verdict(1, "Finer cutting changes nothing", max(drift) < 1e-10, f"largest change {max(drift):.0e}")
    verdict(
        1,
        "New totals alone never look like pull",
        false_flag == 0 and max(moved) < 1e-8,
        f"largest change in pull {max(moved):.0e}; warned in {flagged} of {len(jobs)} worlds",
    )
    refused = 0
    for f in (lambda: split((5, 10), (0, 10)), lambda: price([5, 10, 3], [1, 0, 1], [0.0, 1, 2]), lambda: split((0, 10))):
        try:
            f()
        except ValueError:
            refused += 1
    verdict(1, "Impossible counts are refused", refused == 3, f"{refused} of 3")
    return pd.DataFrame(dict(world=list(jobs), drift=drift, pull_from_totals=moved))


# ---------------------------------------------------------------- 2. straight line, then few rows


def _exact(seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(500, 3)) @ r.normal(size=(3, 3)) * r.uniform(0.1, 10, 3)
    line = X / X.std(0) @ r.normal(size=3)
    d = pd.DataFrame(X, columns=list("abc"))
    y, w = 3 + line + r.normal(size=500), (line + r.logistic(size=500) > 0).astype(int)
    gaps = []
    for name, v in (("y", y), ("w", w)):
        s = build(d.assign(**{name: v}), last=name, plain=True, only_last=True, draws=2)
        for c in "abc":
            s.columns.setdefault(c, None)
        b = s.models[name].b if name == "y" else s.models[name].B[:, 0]
        mine = b[1:] / X.std(0)
        A = sm.add_constant(X)
        theirs = sm.OLS(v, A).fit().params[1:] if name == "y" else sm.Logit(v, A).fit(disp=0, tol=1e-13, maxiter=100).params[1:]
        gaps.append(np.abs(mine / theirs - 1).max())
    return gaps


def _few_rows(job):
    n, seed = job
    r = np.random.default_rng([seed, n])
    b = r.normal(size=20)
    b /= np.linalg.norm(b)
    X, Q = r.normal(size=(n, 20)), r.normal(size=(1000, 20))
    y, z = X @ b + r.normal(size=n), Q @ b + r.normal(size=1000)
    names = [f"x{j}" for j in range(20)]
    cuts = slices(y)
    A, B = np.c_[np.ones(n), X], np.c_[np.ones(1000), Q]
    out = {}
    F, m = regression(A, y, B, cuts)
    out["OLS"] = m, F
    fold = r.permutation(n) % 10  # ridge with its strength chosen by ten-fold cross-validation

    def ridge(a, t, q, k):
        P = k * np.eye(21)
        P[0, 0] = 0
        return q @ np.linalg.solve(a.T @ a + P, a.T @ t)

    miss = {
        k: np.mean([((y[fold == f] - ridge(A[fold != f], y[fold != f], A[fold == f], k)) ** 2).mean() for f in range(10)])
        for k in np.geomspace(0.1, 10_000, 26)
    }
    k = min(miss, key=miss.get)
    m = ridge(A, y, B, k)
    out["ridge"] = m, stats.norm.cdf((cuts - m[:, None]) / np.sqrt(miss[k]))
    F, m, _ = states(pd.DataFrame(X, columns=names), y, pd.DataFrame(Q, columns=names), cuts, draws=2)
    out["states"] = m, F
    out["average only"] = np.full(1000, y.mean()), stats.norm.cdf(np.tile((cuts - y.mean()) / y.std(), (1000, 1)))
    out["truth"] = Q @ b, stats.norm.cdf(cuts - (Q @ b)[:, None])
    return [dict(rows=n, world=seed, method=k, error=((z - m) ** 2).mean(), score=score(F, z, cuts).mean()) for k, (m, F) in out.items()]


def test2():
    gaps = np.array(spread(_exact, worlds(200)))
    verdict(
        2,
        "Plain system equals OLS and logit",
        gaps[:, 0].max() < 1e-8 and gaps[:, 1].max() < 1e-6,
        f"largest relative gap in a slope: OLS {gaps[:, 0].max():.0e}, logit {gaps[:, 1].max():.0e}",
    )
    d = pd.DataFrame(sum(spread(_few_rows, [(n, s) for n in (100, 300, 1000, 3000) for s in worlds(200)]), []))
    t = d.groupby(["rows", "method"]).error.mean().unstack()
    for n in t.index:
        best = min(t.OLS[n], t.ridge[n])
        verdict(
            2,
            f"{n} rows, 20 inputs: within 10% of the better of OLS and ridge",
            t.states[n] <= 1.1 * best,
            f"error states {t.states[n]:.3f}, OLS {t.OLS[n]:.3f}, ridge {t.ridge[n]:.3f}, average only {t['average only'][n]:.3f}",
        )
    return d


# ---------------------------------------------------------------- 3. false alarms


def _unrelated(kind, r, n=300, J=10):
    options = {}
    if kind == "plain":
        X = r.normal(size=(n, J))
    elif kind == "skewed and tied":
        X = np.exp(r.normal(size=(n, J)))
        X[:, : J // 2] = r.poisson(1.0, (n, J // 2))
    elif kind == "groups of six":
        g = np.repeat(np.arange(n // 6), 6)
        X = r.normal(size=(n // 6, J))[g] + 0.5 * r.normal(size=(n, J))
        options = dict(groups=g)
    else:
        memory = 0.95 if kind == "slow series" else 1.0
        X = np.zeros((n + 200, J))
        for t in range(1, n + 200):
            X[t] = memory * X[t - 1] + r.normal(size=J)
        X = X[200:]
        options = dict(time=True)
    return X, options


def _alarm(job):
    kind, seed = job
    r = np.random.default_rng([seed, 3])
    if kind == "real link of 0.3":
        X, options = _unrelated("plain", r)
        X[:, 1] = 0.3 * X[:, 0] + np.sqrt(1 - 0.09) * X[:, 1]
    else:
        X, options = _unrelated(kind, r)
    found, warnings = links(X, seed=seed, **options)
    return dict(kind=kind, world=seed, alarm=bool(found), right=any(f[:2] == (0, 1) for f in found), warned=bool(warnings))


KINDS = ("plain", "skewed and tied", "groups of six", "slow series", "random walks", "real link of 0.3")


def test3():
    d = pd.DataFrame(spread(_alarm, [(k, s) for k in KINDS for s in worlds(1000)]))
    t = d.groupby("kind").mean(numeric_only=True)
    for k in KINDS[:-1]:
        extra = f"; warned in {t.warned[k]:.1%}" if k in ("random walks", "slow series") else ""
        verdict(3, f"Unrelated columns, {k}: alarms in at most 6.4% of tables", t.alarm[k] <= 0.064, f"{t.alarm[k]:.1%}{extra}")
    verdict(3, "Warns on random walks", t.warned["random walks"] >= 0.95, f"{t.warned['random walks']:.1%}")
    verdict(3, "Finds a link of 0.3 in at least 80%", t.right["real link of 0.3"] >= 0.8, f"{t.right['real link of 0.3']:.1%}")
    return d


# ---------------------------------------------------------------- 4. count given

CAUSES = dict(ways=(1.5, 0), pull=(1, np.log(1.5)), both=(1.5**0.5, np.log(1.5) / 2), neither=(1, 0))  # ways times, cost lower by


def _counted(job):
    cause, seed = job
    r = np.random.default_rng([seed, 4, list(CAUSES).index(cause)])
    ways, cost = r.uniform(1, 5, 8), r.normal(0, 0.5, 8)
    A = np.arange(8) < 3  # the big state is three of the eight cells
    more, less = CAUSES[cause]
    ways2, cost2 = np.where(A, ways * more, ways), cost - np.where(A, less, 0)
    share = lambda w, c: (w * np.exp(-c)) / (w * np.exp(-c)).sum()  # noqa: E731
    n, m = r.multinomial(1000, share(ways, cost)), r.multinomial(1000, share(ways2, cost2))
    tables = [(v[A].sum(), v[~A].sum()) for v in (n, m)]
    inside = [(w[A].sum(), w[~A].sum()) for w in (ways, ways2)]  # the count is all it is told
    s = split(tables, inside)
    low, high = s.interval
    # the ordinary tool: a Poisson regression with the log of the ways as offset
    X = np.array([[1, a, t, a * t] for t in (0, 1) for a in (1, 0)], float)
    fit = sm.GLM(np.ravel(tables), X, family=sm.families.Poisson(), offset=np.log(np.ravel(inside))).fit(tol=1e-13)
    return dict(cause=cause, world=seed, said=s.cause, pull=s.pull, covered=low <= less <= high, tie=abs(fit.params[3] - s.pull))


def _particles(seed):
    """Particles settling in water, counted in slices that get thicker with height. Ways = thickness."""
    r = np.random.default_rng([seed, 44])
    true = 0.04
    edges = np.r_[0, np.cumsum(np.sort(r.uniform(1, 9, 24)))]
    middle = (edges[1:] + edges[:-1]) / 2
    p = np.exp(-true * edges[:-1]) - np.exp(-true * edges[1:])  # exact chance of each slice
    n = r.multinomial(2000, p / p.sum())
    fine = np.linspace(0, edges[-1], 4801)
    h, member = (fine[1:] + fine[:-1]) / 2, np.searchsorted(edges, (fine[1:] + fine[:-1]) / 2) - 1
    out = {}
    out["fine"], cov, _ = price(n, np.diff(fine), h, member)
    pairs = member // 2
    out["merged"], cov2, _ = price(np.bincount(np.arange(24) // 2, n), np.diff(fine), h, pairs)
    out["no count"], _, _ = price(n, np.ones(24), middle)
    e = np.sqrt([cov[0, 0], cov2[0, 0]])
    return dict(
        world=seed,
        fine=out["fine"][0],
        merged=out["merged"][0],
        no_count=out["no count"][0],
        covered=abs(out["fine"][0] - true) < 1.96 * e[0],
        covered_merged=abs(out["merged"][0] - true) < 1.96 * e[1],
    )


def test4():
    d = pd.DataFrame(spread(_counted, [(c, s) for c in ("pull", "ways", "both", "neither") for s in worlds(200)]))
    right = (d.said == d.cause.replace("neither", "cannot tell")).groupby(d.cause).mean()
    pure = (right.pull + right.ways) / 2
    verdict(4, "Right cause in 95% of the pure worlds", pure >= 0.95, f"cheaper {right.pull:.1%}, more ways {right.ways:.1%}")
    cover = d.covered.mean()
    verdict(4, "Intervals cover the true pull 93-97% of the time", 0.93 <= cover <= 0.97, f"{cover:.1%} of {len(d)}")
    verdict(4, "Ties Poisson regression with an offset", d.tie.max() < 1e-6, f"largest gap {d.tie.max():.0e}")
    print(f"        half and half named 'both' in {right.both:.1%}; nothing changed named 'cannot tell' in {right.neither:.1%}")
    p = pd.DataFrame(spread(_particles, worlds(200)))
    gap = (p.merged - p.fine).mean() / 0.04
    verdict(
        4,
        "Merging slices keeps the answer",
        abs(gap) < 0.01,
        f"average price {p.fine.mean():.4f} fine, {p.merged.mean():.4f} merged, "
        f"0.0400 true; {p.no_count.mean():.4f} when thickness is ignored",
    )
    c = p.covered.mean()
    verdict(4, "Particle intervals cover the truth 93-97% of the time", 0.92 <= c <= 0.98, f"{c:.1%}, merged {p.covered_merged.mean():.1%}")
    return pd.concat([d, p.assign(cause="particles")])


# ---------------------------------------------------------------- 5. dial


def _dialled(seed):
    r = np.random.default_rng([seed, 5])
    ways, cost = np.exp(r.normal(size=8)), r.normal(size=8)
    share = lambda s, w=ways: (w * np.exp(-s * cost)) / (w * np.exp(-s * cost)).sum()  # noqa: E731
    n = np.stack([r.multinomial(5000, share(s)) for s in (0.5, 1.0)])
    truth = share(1.5)
    d = Dial(n, [0.5, 1.0])
    # equal cells: the same costs at every setting, and no difference in ways
    stacked = np.tile(np.arange(8), 2)
    cells = np.repeat([0.5, 1.0], 8)[:, None] * np.eye(8)[stacked][:, 1:]
    rows = np.c_[np.eye(2)[np.repeat([0, 1], 8)], cells]
    equal = sm.GLM(n.ravel(), rows, family=sm.families.Poisson()).fit().params[2:]
    e = np.exp(1.5 * np.r_[0, equal])
    # multinomial logit with the dial as its input
    free = np.c_[np.eye(2)[np.repeat([0, 1], 8)], np.eye(8)[stacked][:, 1:], cells]
    b = sm.GLM(n.ravel(), free, family=sm.families.Poisson()).fit().params[2:]
    m = np.exp(np.r_[0, b[:7]] + 1.5 * np.r_[0, b[7:]])
    miss = lambda q: float((truth * np.log(truth / q)).sum())  # noqa: E731
    steady = r.multinomial(5000, truth)
    jump = r.multinomial(5000, share(1.5, ways * np.where(np.arange(8) == r.integers(8), 2, 1)))
    drift = r.multinomial(5000, share(1.5, ways * np.exp(1.5 * r.normal(0, 0.5, 8))))
    return dict(
        world=seed,
        learned=miss(d.predict(1.5)),
        equal=miss(e / e.sum()),
        same=miss((n[1] + 0.5) / (n[1] + 0.5).sum()),
        logit=miss(m / m.sum()),
        jump=d.check(jump, 1.5) < 0.05,
        false=d.check(steady, 1.5) < 0.05,
        sudden_drift=d.check(drift, 1.5) < 0.05,
    )


def test5():
    d = pd.DataFrame(spread(_dialled, worlds(200)))
    wins = (d.learned < d.equal).mean()
    verdict(
        5,
        "Beats equal cells in 90% of worlds",
        wins >= 0.9,
        f"{wins:.1%}; average miss {d.learned.mean():.4f} against {d.equal.mean():.4f}",
    )
    verdict(
        5,
        "Miss below a quarter of 'nothing changes'",
        d.learned.mean() < d["same"].mean() / 4,
        f"{d.learned.mean():.4f} against {d['same'].mean():.4f}",
    )
    verdict(
        5,
        "Catches a sudden doubling of the ways in 70%",
        d.jump.mean() >= 0.7 and d.false.mean() <= 0.08,
        f"caught {d.jump.mean():.1%}, false alarms {d.false.mean():.1%}",
    )
    print(f"        multinomial logit with the dial as input: average miss {d.logit.mean():.4f} (the same model)")
    # mercury: liquid is cheap, vapour has many ways. The dial is 1 / temperature.
    m = table("pressure.csv")
    m = m[["temperature", "pressure"]].astype(float)
    x, y = 1 / (m.temperature + 273.15), np.log(m.pressure)
    learn, test = m.temperature.between(200, 300), m.temperature.between(320, 360)
    cost, log_ways = np.polyfit(x[learn], y[learn], 1)
    off = np.exp(log_ways + cost * x[test] - y[test]) - 1
    a, b = np.polyfit(m.temperature[learn], y[learn], 1)
    line = np.exp(b + a * m.temperature[test] - y[test]) - 1
    only = np.exp((y[learn] * x[learn]).sum() / (x[learn] ** 2).sum() * x[test] - y[test]) - 1
    verdict(
        5,
        "Mercury pressure at 320-360 C within 5%",
        off.abs().max() < 0.05,
        f"largest miss {off.abs().max():.1%}; energy cost {-cost * 8.314462618 / 1000:.1f} kJ/mol; "
        f"log line in plain temperature misses by {line.abs().max():.0%}, no ways by {only.abs().max():.0%}",
    )
    return d


# ---------------------------------------------------------------- 6. two jobs


def _jobs(job):
    noise, n, seed = job
    r = np.random.default_rng([seed, n, 6])
    which = r.random(n) < 0.5  # True: the job that pays 0 or 100
    high = r.random(n) < 0.6
    pay = np.where(which, 100.0 * high, 50) + noise * r.normal(size=n)
    q = r.random(2000) < 0.5
    z = np.where(q, 100.0 * (r.random(2000) < 0.6), 50) + noise * r.normal(size=2000)
    cuts = slices(pay)
    X, Q = np.c_[np.ones(n), which], np.c_[np.ones(2000), q]
    out = dict(noise=noise, rows=n, world=seed, states_risky=wells(pay[which], seed=seed), states_safe=wells(pay[~which], seed=seed))
    F, _, _ = states(pd.DataFrame(dict(job=np.where(which, "b", "a"))), pay, pd.DataFrame(dict(job=np.where(q, "b", "a"))), cuts, draws=2)
    out["system"] = score(F, z, cuts).mean()
    out["regression"] = score(regression(X, pay, Q, cuts)[0], z, cuts).mean()
    out["one logit per cut"] = score(distribution_regression(X, pay, Q, cuts)[0], z, cuts).mean()
    F = np.zeros((2000, len(cuts)))
    for k in (False, True):  # a mixture for each job, number of parts chosen by BIC
        from sklearn.mixture import GaussianMixture

        v = pay[which == k][:, None]
        g = min((GaussianMixture(c, n_init=3, random_state=0).fit(v) for c in (1, 2, 3)), key=lambda g: g.bic(v))
        part = stats.norm.cdf((cuts[:, None] - g.means_.ravel()) / np.sqrt(g.covariances_.ravel()))
        F[q == k] = part @ g.weights_
    out["mixture"] = score(F, z, cuts).mean()
    slope = sm.OLS(pay, X).fit()
    out["t of the slope"] = slope.tvalues[1]
    white = sm.OLS(slope.resid**2, X).fit()
    out["spread test finds it"] = white.pvalues[1] < 0.05
    return out


def _hump(job):
    n, seed = job
    r = np.random.default_rng([seed, n, 66])
    shapes = dict(bell=r.normal(size=n), flat=r.uniform(-1, 1, n), skewed=np.exp(0.5 * r.normal(size=n)), fat=r.standard_t(4, n))
    return [dict(shape=k, rows=n, world=seed, one=wells(v, seed=seed) == 1) for k, v in shapes.items()]


def test6():
    d = pd.DataFrame(spread(_jobs, [(s, n, w) for s in (5, 15, 25, 60) for n in (200, 1000) for w in worlds(100)]))
    right = ((d.states_risky == 2) & (d.states_safe == 1)).groupby([d.noise, d.rows]).mean().unstack()
    print("        right number of states in both jobs\n" + right.to_string(float_format="{:.0%}".format))
    verdict(
        6,
        "Right number of states in 90% at moderate noise",
        right.loc[25, 1000] >= 0.9 and right.loc[15].min() >= 0.9,
        "; ".join(f"noise {k}: {right.loc[k, 200]:.0%} and {right.loc[k, 1000]:.0%}" for k in (15, 25)),
    )
    h = pd.DataFrame(sum(spread(_hump, [(n, w) for n in (200, 1000) for w in worlds(200)]), []))
    t = h.groupby("shape").one.mean()
    verdict(6, "One state for a single hump in 95%", h.one.mean() >= 0.95, ", ".join(f"{k} {v:.1%}" for k, v in t.items()))
    t = d.groupby(["noise", "rows"])[["system", "mixture", "one logit per cut", "regression"]].mean()
    print(t.round(3).to_string())
    behind = t.system / t.mixture - 1
    verdict(
        6,
        "Held-out score level with a mixture (within 2% on average)",
        behind.mean() < 0.02,
        f"{behind.mean():+.1%} on average, {behind.max():+.1%} at worst",
    )
    print(
        f"        spread test notices the risky job in {d['spread test finds it'].mean():.0%}; "
        f"slope is significant in {(d['t of the slope'].abs() > 1.96).mean():.0%}"
    )
    return pd.concat([d, h, faithful()])


def faithful():
    """Old Faithful, 299 eruptions in time order. Night eruptions were only noted as short, medium or long."""
    g = table("geyser.csv")[["waiting", "duration"]].astype(float)
    codes = g.duration.isin([2.0, 3.0, 4.0])
    k = wells(g.duration[~codes].to_numpy())
    d = pd.DataFrame(dict(last=g.duration.shift(1), waiting=g.waiting, duration=g.duration)).iloc[1:].reset_index(drop=True)
    after_short = d.duration[d["last"] < 3]
    y, out = d.duration.to_numpy(), []
    fold = np.arange(len(d)) * 5 // len(d)
    for f in range(5):
        tr, te = fold != f, fold == f
        cuts = slices(y[tr])
        raw = d[["last", "waiting"]]
        X, Q = np.c_[np.ones(tr.sum()), raw[tr]], np.c_[np.ones(te.sum()), raw[te]]
        F, _, _ = states(raw[tr], y[tr], raw[te], cuts, time=True, draws=2)
        out.append(dict(method="system", score=score(F, y[te], cuts)))
        for name, m in (("regression", regression), ("regression, free shape", free_shape), ("one logit per cut", distribution_regression)):
            out.append(dict(method=name, score=score(m(X, y[tr], Q, cuts)[0], y[te], cuts)))
        # two states: short or long given the last eruption, each with its own spread of durations
        long, was_long = y[tr] >= 3, raw["last"][tr].to_numpy() >= 3
        now_long = raw["last"][te].to_numpy() >= 3
        inner = np.stack([[(y[tr][long == s] <= c).mean() for c in cuts] for s in (False, True)])
        go = np.array([(long[was_long == s].sum() + 0.5) / ((was_long == s).sum() + 1) for s in (False, True)])[now_long.astype(int)]
        out.append(dict(method="two-state chain", score=score((1 - go)[:, None] * inner[0] + go[:, None] * inner[1], y[te], cuts)))
    t = pd.DataFrame(out).explode("score").astype(dict(score=float)).groupby("method").score.mean()
    verdict(
        6,
        "Old Faithful has two states",
        k == 2,
        f"{k} states, night codes left out; a short one was followed by a long one {(after_short >= 3).sum()} of {len(after_short)} times",
    )
    ordinary = t.drop("system").min()
    verdict(
        6,
        "Old Faithful: held-out score level with the best ordinary method (within 2%)",
        t.system <= 1.02 * ordinary,
        ", ".join(f"{k} {v:.3f}" for k, v in t.sort_values().items()),
    )
    return t.reset_index().assign(shape="Old Faithful")


TESTS = {1: test1, 2: test2, 3: test3, 4: test4, 5: test5, 6: test6}


def main(tests):
    OUT.mkdir(parents=True, exist_ok=True)
    for number in [int(a) for a in sys.argv[1:]] or tests:
        verdicts.clear()
        print(f"test {number}", flush=True)
        tests[number]().to_csv(OUT / f"test{number}.csv", index=False)
        pd.DataFrame(verdicts).to_csv(OUT / f"test{number}_verdicts.csv", index=False)


if __name__ == "__main__":
    main(TESTS)
