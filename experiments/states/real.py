"""Tests 7 to 12: real data. Predictions are in PREDICTIONS.md, committed before the first real run.

python real.py              all six
python real.py 7 9          some of them
SMOKE=1 python real.py      the same code on shuffled or made-up outcomes, so nothing real is seen
"""

import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import worlds  # noqa: E402
from counting import compare, price  # noqa: E402
from rivals import (  # noqa: E402
    bent,
    bent_distribution_regression,
    boosted_average,
    boosting,
    changing_width,
    distribution_regression,
    free_shape,
    matrix,
    regression,
    score,
    slices,
    states,
    tuned_trees,
)
from scipy import optimize, stats  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from statsmodels.regression.quantile_regression import IterationLimitWarning  # noqa: E402
from system import build, load, page, room  # noqa: E402
from worlds import spread, verdict  # noqa: E402

from common import SMOKE, fetch, shuffled, table  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=IterationLimitWarning)


# ---------------------------------------------------------------- 7. batting averages


def seasons():
    """One row per player and year: at-bats and hits, added up over teams."""
    import pyreadr

    with tempfile.NamedTemporaryFile(suffix=".RData") as f:
        f.write(fetch("Batting.RData"))
        f.flush()
        b = next(iter(pyreadr.read_r(f.name).values()))
    b = b.groupby(["playerID", "yearID"], observed=True)[["AB", "H"]].sum().reset_index()
    b = b[b.AB >= 10].astype(dict(AB=int, H=int, yearID=int))
    if SMOKE:  # made-up hitters who do not care about round numbers
        r = np.random.default_rng(0)
        b["H"] = r.binomial(b.AB, np.clip(r.normal(0.26, 0.03, len(b)), 0.05, 0.45))
    return b


def _shown(hits, at_bats):
    """The average as printed, in thousandths, rounded half up in whole numbers."""
    return (2000 * hits + at_bats) // (2 * at_bats)


def expected_visits(b, target, near=2, reach=30, bends=2):
    """Seasons expected at `target` (in thousandths) from the ways alone.

    A small state is one pair (at-bats, hits). A printed average is a big state: every pair that rounds to it.
    A season with n at-bats has n + 1 possible hit totals, 1 / n apart, so each pair counts players(n) / n ways.
    On top lies a smooth cost in the average and in log at-bats, because short seasons scatter more. It is
    fitted within `reach` of the target, leaving out every pair that prints within `near` of it.
    """
    n, players = np.unique(b.AB, return_counts=True)
    pairs = pd.DataFrame(dict(n=np.repeat(n, n + 1), h=np.concatenate([np.arange(k + 1) for k in n])))
    pairs["ways"] = np.repeat(players, n + 1) / pairs.n
    pairs["shown"] = _shown(pairs.h, pairs.n)
    pairs = pairs[(pairs.shown - target).abs() <= reach]
    seen = b.groupby(["AB", "H"]).size().reindex(pd.MultiIndex.from_frame(pairs[["n", "h"]]), fill_value=0).to_numpy(float)
    x = (pairs.h / pairs.n * 1000 - target).to_numpy() / reach
    u = np.log(pairs.n.to_numpy())
    u = (u - u.mean()) / u.std()
    F = np.stack([x, u, x * u, x**2, u**2] + ([x**3, x**2 * u] if bends > 2 else []), 1)
    ways, used, at = pairs.ways.to_numpy(), (pairs.shown - target).abs().to_numpy() > near, (pairs.shown == target).to_numpy()
    share = ways[at].sum() / (ways.sum() / (2 * reach + 1))  # ways into this average, against the usual one nearby
    if not at.any():
        return 0.0, 0.0, 1.0, 0.0
    cost, cov, _ = price(seen[used], ways[used], F[used])
    a = ways * np.exp(-F @ cost)
    a *= seen[used].sum() / a[used].sum()
    e = a[at].sum()
    tilt = a[at] @ (F[at] - (a[used] @ F[used]) / a[used].sum())
    return seen[at].sum(), e, np.sqrt(e + tilt @ cov @ tilt + e**2 / seen[used].sum()), share


def test7():
    b = seasons()
    fresh = b.yearID >= 1963
    groups = {
        "10-66": b.AB.between(10, 66) & fresh,
        "67-199": b.AB.between(67, 199) & fresh,
        "200+ (1963-74, 2009-25)": (b.AB >= 200) & (b.yearID.between(1963, 1974) | (b.yearID >= 2009)),
        "200+ (1975-2008, published before)": (b.AB >= 200) & b.yearID.between(1975, 2008),
    }
    rows = []
    for g, keep in groups.items():
        for target in (240, 250, 260, 275, 280, 298, 299, 300, 301, 310, 320, 325, 333):
            for bends in (2, 3):
                seen, e, error, ways = expected_visits(b[keep], target, bends=bends)
                plain = np.nan
                if bends == 2:  # the same smooth curve without counting the ways
                    v = np.arange(target - 30, target + 31)
                    n = np.bincount(_shown(b[keep].H.to_numpy(), b[keep].AB.to_numpy()), minlength=1001)[v].astype(float)
                    plain = np.exp(
                        np.polyval(np.polyfit(v[np.abs(v - target) > 2] - target, np.log(n[np.abs(v - target) > 2] + 0.5), 2), 0)
                    )
                rows.append(
                    dict(
                        group=g,
                        average=target / 1000,
                        curve="usual" if bends == 2 else "one more bend",
                        seasons=int(keep.sum()),
                        seen=seen,
                        expected=e,
                        z=(seen - e) / error,
                        ways=ways,
                        expected_without_ways=plain,
                    )
                )
    d = pd.DataFrame(rows)
    at = d[d.curve == "usual"].set_index(["group", "average"])
    print(
        at.loc[(slice(None), [0.298, 0.299, 0.3, 0.301]), ["seasons", "seen", "expected", "z", "ways", "expected_without_ways"]]
        .round(2)
        .to_string()
    )
    low, mid, top = at.loc[("10-66", 0.3)], at.loc[("67-199", 0.299)], at.loc[("200+ (1963-74, 2009-25)", 0.3)]
    verdict(
        7,
        ".300 at 10-66 at-bats is explained by the ways",
        abs(low.z) < 1.96,
        f"{low.seen:.0f} seasons, {low.expected:.0f} expected from {low.ways:.1f} times the usual ways, "
        f"{low.expected_without_ways:.0f} if the ways are ignored",
    )
    verdict(
        7,
        ".299 at 67-199 at-bats is explained by the ways",
        abs(mid.z) < 1.96,
        f"{mid.seen:.0f} seasons, {mid.expected:.0f} expected from {mid.ways:.2f} times the usual ways",
    )
    rest = d[(d.curve == "usual") & d.group.isin(["10-66", "67-199"])]
    ok = (rest.z.abs() < 1.96).mean()
    verdict(
        7,
        "The ways fit at least 85% of the other averages checked in the two lower groups",
        ok >= 0.85,
        f"{ok:.0%} of {len(rest)} within 95% error",
    )
    both = d[(d.group == "200+ (1963-74, 2009-25)") & (d.average == 0.3)]
    agree = (both.z > 1.96).nunique() == 1
    verdict(
        7,
        "At 200+ the verdict at .300 does not depend on the curve",
        agree,
        "; ".join(f"{r.curve}: {r.seen:.0f} seen, {r.expected:.0f} expected, z {r.z:.1f}" for r in both.itertuples()),
    )
    print(f"        200+: {'push or selection beyond the ways' if top.z > 1.96 else 'no clear extra beyond the ways'}")
    return d


# ---------------------------------------------------------------- 8. fathers and sons


def test8():
    y = table("Yamaguchi87.csv")
    jobs = list(dict.fromkeys(y.Son))
    if SMOKE:  # sons who pick jobs without looking at their fathers
        shares = y.groupby("Country").Freq.transform("sum") / 25
        y["Freq"] = np.random.default_rng(0).poisson(shares)
    T = {
        c: y[y.Country == c].pivot_table(index="Father", columns="Son", values="Freq", sort=False).loc[jobs, jobs].to_numpy(float)
        for c in y.Country.unique()
    }
    rows = []
    for a, b in (("US", "UK"), ("US", "Japan"), ("UK", "Japan")):
        names = {k[:2]: k for k in T}  # the file may spell the countries out
        a, b = (next((t for t in T if t == x or t.startswith(x)), names.get(x[:2], x)) for x in (a, b))
        # the expert's tool: a log-linear model with a separate staying term for every class in each country
        n = np.r_[T[a].ravel(), T[b].ravel()]
        f, s, c = np.repeat(np.tile(np.arange(5), 2), 5), np.tile(np.arange(5), 10), np.repeat([0, 1], 25)
        cols = (
            [np.ones(50), c]
            + [(f == i) * (c == k) for i in range(1, 5) for k in (0, 1)]
            + [(s == i) * (c == k) for i in range(1, 5) for k in (0, 1)]
        )
        cols += [(f == i) & (s == j) for i in range(1, 5) for j in range(1, 5)] + [(f == i) & (s == i) & (c == 1) for i in range(5)]
        fit = sm.GLM(n, np.stack(cols, 1).astype(float), family=sm.families.Poisson()).fit()
        for o in compare(T[a], T[b]):
            i = o["state"]
            z = fit.params[-5 + i] / fit.bse[-5 + i]
            says = "rose" if z > 1.96 else "fell" if z < -1.96 else "not clear"
            rows.append(
                dict(
                    pair=f"{a} to {b}",
                    stays_in=jobs[i],
                    **{k: v for k, v in o.items() if k != "state"},
                    loglinear=fit.params[-5 + i],
                    loglinear_says=says,
                )
            )
    d = pd.DataFrame(rows)
    show = ["pair", "stays_in", "total", "from_totals", "from_pull", "ratio", "ratio_says", "odds", "odds_says", "loglinear_says", "warn"]
    print(d[show].round(2).to_string(index=False))
    verdict(
        8,
        "The two usual measures clearly disagree in at least 3 of 15 comparisons, and the page warns",
        d.warn.sum() >= 3,
        f"{d.warn.sum()} of 15",
    )
    same = (d.odds_says == d.loglinear_says).sum()
    verdict(8, "The pull at equal totals agrees with a log-linear model in at least 12 of 15", same >= 12, f"{same} of 15")
    flips = (np.sign(d.total) != np.sign(d.from_pull)).sum()
    print(f"        in {flips} of 15 staying became more common while the pull went the other way, or the reverse")
    return d


# ---------------------------------------------------------------- 9. pay and schooling


def wages():
    d = table("CPS1988.csv").drop(columns="rownames")
    d["age"] = d.experience + d.education + 6
    d = d[["age", "education", "ethnicity", "smsa", "region", "parttime", "wage"]]
    for j, c in enumerate(d.columns if SMOKE else ()):
        d[c] = shuffled(d[c], seed=j)
    i = np.random.default_rng(1988).permutation(len(d))
    cut = int(0.6 * len(d))
    return d.iloc[i[:cut]].reset_index(drop=True), d.iloc[i[cut:]].reset_index(drop=True)


def _textbook(d):
    """The usual wage equation: schooling, experience and its square, and the labels."""
    x = d.drop(columns=["wage", "age"]).assign(experience=d.age - d.education - 6)
    return x.assign(experience2=x.experience**2)


def _quantiles(X, y, Xq, cuts):
    """Nineteen quantile regressions, sorted, joined by straight lines in between."""
    q = np.arange(1, 20) / 20
    V = np.sort(np.stack([Xq @ sm.QuantReg(y, X).fit(q=k, max_iter=5000).params for k in q], 1), 1)
    gap = V[:, [1]] - V[:, [0]] + 1e-9, V[:, [-1]] - V[:, [-2]] + 1e-9
    V = np.c_[V[:, [0]] - 2 * gap[0], V, V[:, [-1]] + 2 * gap[1]]
    P = np.r_[0, q, 1]
    return np.stack([np.interp(cuts, v, P) for v in V]), None


def _pay_rival(job):
    name, train, test, cuts = job
    X, Q = matrix(_textbook(train), _textbook(test))
    y, z = np.log(train.wage.to_numpy()), test.wage
    # every method is scored on the same slices of pay itself; only the fitting is done on logs
    if name == "system":
        F, _, _ = states(train.drop(columns="wage"), train.wage, test.drop(columns="wage"), cuts, name="wage", draws=2)
        return name, score(F, z, cuts)
    if name == "shares only":
        n = np.bincount(np.searchsorted(cuts, train.wage), minlength=len(cuts) + 1)
        return name, score(np.tile(np.cumsum(n)[:-1] / n.sum(), (len(z), 1)), z, cuts)
    if name.endswith("trees"):
        X, Q = matrix(train.drop(columns="wage"), test.drop(columns="wage"))
        return name, score(dict([("boosted trees", boosting), ("tuned trees", tuned_trees)])[name](X, y, Q, np.log(cuts))[0], z, cuts)
    m = {"regression": regression, "quantile": _quantiles, "one logit per cut, bent": bent_distribution_regression}
    m |= {"changing-width regression": changing_width, "one logit per cut": distribution_regression, "regression, free shape": free_shape}
    return name, score(m[name](X, y, Q, np.log(cuts))[0], z, cuts)


def _sentences(d, high, low):
    """The three sentences written in PREDICTIONS.md, measured directly on a table. Each returns (gap, its error)."""
    top, bottom = d.wage > high, d.wage <= low
    share = lambda k: (k.mean(), k.var() / len(k))  # noqa: E731
    out = {}
    # 1. finishing college goes with a bigger rise of the top state than fall of the bottom state
    hs, ba = d.education == 12, d.education == 16
    a, b, c, e = share(top[ba]), share(top[hs]), share(bottom[hs]), share(bottom[ba])
    out[1] = (a[0] - b[0]) - (c[0] - e[0]), np.sqrt(a[1] + b[1] + c[1] + e[1])
    # 2. men well paid without college fill fewer kinds of life than men low paid without college
    none = d.education <= 12
    kinds = (
        pd.cut(d.age, [0, 25, 35, 45, 55, 100], labels=False) * 100 + d.groupby(["ethnicity", "smsa", "region", "parttime"]).ngroup()
    ).to_numpy()
    r = np.random.default_rng(0)
    A, B = kinds[(none & top).to_numpy()], kinds[(none & bottom).to_numpy()]
    m = min(len(A), len(B))  # room grows with the number of rows, so both groups get the same number
    draws = [np.log(room(r.choice(B, m)) / room(r.choice(A, m))) for _ in range(200)]
    out[2] = np.mean(draws), np.std(draws)
    # 3. backwards: among the well paid, no college is more common for men over 50 than for men under 35
    old, young = share(none[top & (d.age > 50)]), share(none[top & (d.age < 35)])
    out[3] = old[0] - young[0], np.sqrt(old[1] + young[1])
    return out


def test9():
    train, test = wages()
    n, keep = len(train), 15 if SMOKE else None
    high, low = train.wage.quantile(0.8), train.wage.quantile(0.2)
    s = build(train, last="wage")
    named = {
        "top fifth of pay": {"wage": (high, np.inf)},
        "bottom fifth of pay": {"wage": (0, low)},
        "part-time": {"parttime": "yes"},
        "well paid without college": {"wage": (high, np.inf), "education": (-1, 12)},
        "low paid with college": {"wage": (0, low), "education": (15, 99)},
    }
    p = page(s, named, moves=[("education", 12, 16), ("age", 30, 50), ("smsa", "no", "yes")], table=train)
    print(p.round(3).T.to_string())
    x = _textbook(train)
    X, _ = matrix(x, x.iloc[:1])
    fit = sm.OLS(np.log(train.wage), X).fit(cov_type="HC1")
    print(f"        usual regression: {fit.params.iloc[1]:.4f} per year of schooling, R2 {fit.rsquared:.3f}")
    # what the page says about schooling on fresh rows, against what happened there
    told = _sentences(s.sample(50_000, seed=9).astype(dict(age=float, education=float, wage=float)), high, low)
    real = _sentences(test, high, low)
    text = {
        1: "College goes with a bigger rise in the top fifth than fall in the bottom fifth",
        2: "Well paid without college fills fewer kinds of life than low paid without college",
        3: "Among the well paid, no college is more common over 50 than under 35",
    }
    held = 0
    for k in text:
        gap, error = real[k]
        held += gap > 1.96 * error
        print(
            f"        {'holds' if gap > 1.96 * error else 'does not hold'}: {text[k]}: {gap:+.3f} (error {error:.3f}); "
            f"the system says {told[k][0]:+.3f}"
        )
    verdict(9, "Three sentences written beforehand hold on fresh rows", held == 3, f"{held} of 3")
    cuts = slices(train.wage)
    names = [
        "system",
        "regression",
        "changing-width regression",
        "regression, free shape",
        "quantile",
        "one logit per cut",
        "one logit per cut, bent",
        "boosted trees",
        "tuned trees",
        "shares only",
    ]
    small = train.iloc[: n // keep] if keep else train
    out = dict(spread(_pay_rival, [(k, small, test, cuts) for k in names]))
    t = pd.Series({k: v.mean() for k, v in out.items()}).sort_values()
    gap = out["system"] - out["one logit per cut"]
    verdict(
        9,
        "Held-out score at least level with one logit per cut",
        gap.mean() < 1.96 * gap.std() / np.sqrt(len(gap)),
        ", ".join(f"{k} {v:.4f}" for k, v in t.items()),
    )
    best = t.drop(["system", "shares only"]).idxmin()
    gap = out["system"] - out[best]
    print(
        f"        against the best of eight ({best}): {gap.mean():+.4f} (error {gap.std() / np.sqrt(len(gap)):.4f}); "
        f"share of its gain over plain shares: {(t['shares only'] - t.system) / (t['shares only'] - t[best]):.1%}"
    )
    p.to_csv(worlds.OUT / "test9_page.csv", index=False)
    return pd.concat(
        [
            t.rename("value").rename_axis("what").reset_index(),
            pd.DataFrame([dict(what=text[k], value=real[k][0], error=real[k][1], system_says=told[k][0]) for k in text]),
        ]
    )


# ---------------------------------------------------------------- 10. one saved file, many questions

QUESTIONS = {  # what is asked, what is told
    "pay from everything": ("wage", ["age", "education", "ethnicity", "smsa", "region", "parttime"]),
    "schooling from everything": ("education", ["age", "ethnicity", "smsa", "region", "parttime", "wage"]),
    "part-time from everything": ("parttime", ["age", "education", "ethnicity", "smsa", "region", "wage"]),
    "region from everything": ("region", ["age", "education", "ethnicity", "smsa", "parttime", "wage"]),
    "ethnicity from everything": ("ethnicity", ["age", "education", "smsa", "region", "parttime", "wage"]),
    "pay from age and schooling": ("wage", ["age", "education"]),
    "schooling from age and pay": ("education", ["age", "wage"]),
    "pay, cells empty at random": ("wage", ["age", "education", "ethnicity", "smsa", "region", "parttime"]),
    "pay, schooling hidden for the young": ("wage", ["age", "education", "ethnicity", "smsa", "region", "parttime"]),
}


def _hide(q, x, r):
    x = x.copy()
    if q.endswith("at random"):
        for c in x:
            x.loc[r.random(len(x)) < 0.3, c] = np.nan if pd.api.types.is_numeric_dtype(x[c]) else None
    if q.endswith("for the young"):
        x["education"] = x.education.astype(float).where(r.random(len(x)) > np.where(x.age < 35, 0.8, 0.1))
    return x


def _answer_score(P, k):
    P = np.clip(P, 0, None)
    P = 0.999 * P / P.sum(1, keepdims=True) + 0.001 / P.shape[1]
    return -np.log(P[np.arange(len(k)), k])


def _from_system(path, q, x, cuts):
    s = load(path)
    column = QUESTIONS[q][0]
    a = s.ask(column, x)
    if column == "wage":
        F = np.stack([a.chance((-np.inf, c)) for c in cuts], 1)
        return np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1)
    if column == "education":
        return np.stack(
            [a.P[:, [i for i, v in enumerate(a.values) if lo < v <= hi]].sum(1) for lo, hi in zip([-np.inf, *cuts], [*cuts, np.inf])], 1
        )
    return a.P[:, [list(a.values).index(v) for v in cuts]]


def _question(job):
    """The system against a model trained for this one question, and against a joint normal."""
    q, path, train, test = job
    column, told = QUESTIONS[q]
    r = np.random.default_rng(list(QUESTIONS).index(q))
    if column in ("wage", "education"):
        cuts = slices(train[column])
        code = lambda d: np.searchsorted(cuts, d[column].to_numpy(float))  # noqa: E731
    else:
        cuts = sorted(train[column].unique())
        code = lambda d: np.array([cuts.index(v) for v in d[column]])  # noqa: E731
    x, z = _hide(q, train[told], r), _hide(q, test[told], r)
    k, truth = code(train), code(test)
    out_rows = r.permutation(len(x)) % 10 == 0  # the trees stop on these; both copies of a row stay on one side
    if q.startswith("pay, "):  # cells are empty when the question is asked, so rivals learn from full and from emptied rows
        out_rows = np.r_[out_rows, out_rows]
        x, k = pd.concat([train[told], x], ignore_index=True), np.r_[k, k]
    out = {"system": _answer_score(_from_system(path, q, z, cuts), truth)}
    prep = lambda a: a.assign(wage=np.log(a.wage)) if "wage" in a else a  # noqa: E731
    X, Z = matrix(prep(x), prep(z))
    X, Z = bent(X, Z)  # so that the rival is not handicapped by straight lines
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300)).fit(X[:, 1:], k)
    P = np.zeros((len(Z), len(cuts) + (column in ("wage", "education"))))
    P[:, m.classes_] = m.predict_proba(Z[:, 1:])
    out["logit for this question"] = _answer_score(P, truth)
    both = pd.concat([prep(x), prep(z)])
    for c in both:
        if not pd.api.types.is_numeric_dtype(both[c]):
            both[c] = both[c].astype("category")
    t = HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=8, early_stopping=True, categorical_features="from_dtype", random_state=0
    )
    known = both.iloc[: len(x)]
    t.fit(known[~out_rows], k[~out_rows], X_val=known[out_rows], y_val=k[out_rows])
    P = np.zeros_like(P)
    P[:, t.classes_] = t.predict_proba(both.iloc[len(x) :])
    out["trees for this question"] = _answer_score(P, truth)
    out["shares only"] = _answer_score(np.tile(np.bincount(k, minlength=P.shape[1]) + 0.5, (len(Z), 1)), truth)
    if column in ("wage", "education"):  # one joint normal for everything, answered by its own rule
        full = pd.get_dummies(prep(train), drop_first=True, dtype=float)
        mu, C = full.mean().to_numpy(), np.cov(full.to_numpy().T)
        W = z.copy()
        W[column] = 1.0
        for c in train.columns.difference(W.columns):
            W[c] = None if train[c].dtype == object or not pd.api.types.is_numeric_dtype(train[c]) else np.nan
        gaps = W.isna()
        G = np.full((len(W), full.shape[1]), np.nan)
        for j, name in enumerate(full.columns):
            source = next(c for c in train.columns if name == c or name.startswith(c + "_"))
            v = prep(W)[source] if name == source else (W[source] == name[len(source) + 1 :]).astype(float)
            G[:, j] = np.where(gaps[source], np.nan, v.astype(float))
        i = list(full.columns).index(column)
        edge = np.log(cuts) if column == "wage" else cuts
        F = np.empty((len(W), len(cuts)))
        known = ~np.isnan(G)
        known[:, i] = False
        for pattern in np.unique(known, axis=0):
            rows, h = (known == pattern).all(1), np.flatnonzero(pattern)
            w = np.linalg.lstsq(C[np.ix_(h, h)], C[h, i], rcond=None)[0] if len(h) else np.zeros(0)
            m = mu[i] + (G[rows][:, h] - mu[h]) @ w
            F[rows] = stats.norm.cdf((edge - m[:, None]) / np.sqrt(max(C[i, i] - w @ C[h, i], 1e-9)))
        out["joint normal"] = _answer_score(np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1), truth)
    return [dict(question=q, method=n, score=v.mean(), error=v.std() / np.sqrt(len(v))) for n, v in out.items()]


def test10():
    train, test = wages()
    train, test = train.iloc[: 2000 if SMOKE else 10_000], test.iloc[: 500 if SMOKE else 3000]
    with tempfile.TemporaryDirectory() as folder:
        s = build(train, last="wage")
        s.save(f"{folder}/system.npz")
        build(train[["wage", "parttime", "region", "smsa", "ethnicity", "education", "age"]]).save(f"{folder}/reversed.npz")
        ask = test.iloc[:200]
        ask.to_csv(f"{folder}/ask.csv", index=False)
        first = np.hstack(
            [s.ask(c, ask[told]).P for c, told in QUESTIONS.values()]
            + [np.tile(s.effect({"wage": (500, np.inf)}, "education", 12, 16), (200, 1))]
        )
        # a new process that has only the saved file
        code = f"""
import sys; sys.path[:0] = [{str(HERE)!r}, {str(HERE.parent)!r}]
import numpy as np, pandas as pd
from system import load
from real import QUESTIONS
s, ask = load({folder + "/system.npz"!r}), pd.read_csv({folder + "/ask.csv"!r})
out = [s.ask(c, ask[told]).P for c, told in QUESTIONS.values()]
np.save({folder + "/again.npy"!r}, np.hstack(out + [np.tile(s.effect(dict(wage=(500, np.inf)), "education", 12, 16), (200, 1))]))
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True)
        gap = np.abs(np.load(f"{folder}/again.npy") - first).max()
        size = Path(f"{folder}/system.npz").stat().st_size
        table_size = len(train.to_csv(index=False).encode())
        verdict(
            10,
            "Same answers and same error bars after the data are gone",
            gap < 1e-9,
            f"largest change {gap:.0e}; file {size / 1000:.0f} kB, table {table_size / 1000:.0f} kB",
        )
        d = pd.DataFrame(sum(spread(_question, [(q, f"{folder}/system.npz", train, test) for q in QUESTIONS]), []))
        other = pd.DataFrame(sum(spread(_question, [(q, f"{folder}/reversed.npz", train, test) for q in QUESTIONS]), []))
    t = d.pivot(index="question", columns="method", values="score").loc[list(QUESTIONS)]
    t["system, columns reversed"] = other[other.method == "system"].set_index("question").score
    print(t.round(4).to_string())
    best = t[["logit for this question", "trees for this question", "joint normal", "shares only"]].min(axis=1)
    behind = t.system / best - 1
    gain = (t["shares only"] - t.system) / (t["shares only"] - best)
    print(
        f"        gain over plain shares, against the best rival: {gain.mean():.1%} on average, {gain.min():.1%} at worst ({gain.idxmin()})"
    )
    t["share of the best rival's gain"] = gain
    verdict(
        10,
        "Within 2% of the best rival on average",
        behind.mean() < 0.02,
        f"{behind.mean():+.2%} on average, {behind.max():+.2%} at worst ({behind.idxmax()})",
    )
    turn = (t["system, columns reversed"] / t.system - 1).abs()
    verdict(10, "The order of the columns hardly matters (within 2%)", turn.max() < 0.02, f"{turn.max():.2%} at worst ({turn.idxmax()})")
    return t.reset_index()


# ---------------------------------------------------------------- 11. ten textbook tables

BOOK = {  # outcome, the textbook's inputs, the same inputs without transformations
    "gpa1": ("colGPA", ["hsGPA", "ACT"], ["hsGPA", "ACT"]),
    "hprice2": ("lprice", ["lnox", "ldist", "rooms", "stratio"], ["nox", "dist", "rooms", "stratio"]),
    "bwght": ("bwght", ["cigs", "faminc"], ["cigs", "faminc"]),
    "mroz": (
        "inlf",
        ["nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"],
        ["nwifeinc", "educ", "exper", "age", "kidslt6", "kidsge6"],
    ),
    "crime1": ("narr86", ["pcnv", "ptime86", "qemp86"], ["pcnv", "ptime86", "qemp86"]),
    "k401k": ("prate", ["mrate", "age"], ["mrate", "age"]),
    "smoke": ("cigs", ["lincome", "lcigpric", "educ", "age", "agesq", "restaurn"], ["income", "cigpric", "educ", "age", "restaurn"]),
    "attend": ("stndfnl", ["atndrte", "priGPA", "ACT", "priGPA2", "ACT2", "priGPA_atndrte"], ["atndrte", "priGPA", "ACT"]),
    "sleep75": ("sleep", ["totwrk", "educ", "age"], ["totwrk", "educ", "age"]),
    "twoyear": ("lwage", ["jc", "univ", "exper"], ["jc", "univ", "exper"]),
}
LARGER = ["bwght", "crime1", "k401k", "twoyear", "smoke", "mroz"]


def _book(job):
    name, repeat = job
    d = table(f"{name}.csv")
    if name == "hprice2":
        d = d.assign(ldist=np.log(d.dist))
    if name == "attend":
        d = d.assign(priGPA2=d.priGPA**2, ACT2=d.ACT**2, priGPA_atndrte=d.priGPA * d.atndrte)
    outcome, usual, raw = BOOK[name]
    d = d[list(dict.fromkeys([outcome, *usual, *raw]))].dropna().astype(float).reset_index(drop=True)
    d[outcome] = shuffled(d[outcome])
    fold = np.random.default_rng([repeat, 11]).permutation(len(d)) % 5
    out = []
    for f in range(2 if SMOKE else 5):
        tr, te = d[fold != f], d[fold == f]
        y, z = tr[outcome].to_numpy(), te[outcome].to_numpy()
        cuts = slices(y)
        X, Q = matrix(tr[usual], te[usual])
        Xr, Qr = matrix(tr[raw], te[raw])
        methods = {
            "textbook regression": (regression, X, Q),
            "changing-width regression": (changing_width, X, Q),
            "regression, free shape": (free_shape, X, Q),
            "one logit per cut": (distribution_regression, X, Q),
            "boosted trees": (boosting, Xr, Qr),
            "boosted average": (boosted_average, Xr, Qr),
        }
        for k, (m, a, b) in methods.items():
            F, mean = m(a, y, b, cuts)
            miss = (mean - z) ** 2 if mean is not None else np.full(len(z), np.nan)
            out.append(pd.DataFrame(dict(table=name, repeat=repeat, row=te.index, method=k, score=score(F, z, cuts), miss=miss)))
        F, mean, _ = states(tr[raw], y, te[raw], cuts, draws=2)
        out.append(
            pd.DataFrame(dict(table=name, repeat=repeat, row=te.index, method="system", score=score(F, z, cuts), miss=(mean - z) ** 2))
        )
    return pd.concat(out)


def test11():
    jobs = [(k, r) for r in range(1 if SMOKE else 3) for k in sorted(BOOK, key=lambda k: k not in LARGER)]
    d = pd.concat(spread(_book, jobs))
    rows = d.groupby(["table", "row", "method"], sort=False)[["score", "miss"]].mean()  # one number per row of data
    t = rows.score.groupby(["table", "method"]).mean().unstack().loc[list(BOOK)]
    m = np.sqrt(rows.miss.groupby(["table", "method"]).mean()).unstack().loc[list(BOOK)]
    print("        held-out score, lower is better\n" + t.round(3).to_string())
    good = [k for k in LARGER if t.system[k] <= t["changing-width regression"][k] + 0.005]
    verdict(11, "Runs on all ten tables with no hand setting", len(t) == 10 and t.system.notna().all(), f"{t.system.notna().sum()} of 10")
    verdict(
        11,
        "Level or better than a changing-width regression on 4 of the 6 larger tables",
        len(good) >= 4,
        f"{len(good)} of 6: {', '.join(good)}",
    )
    best = t.drop(columns="system").min(axis=1)
    near = [k for k in LARGER if t.system[k] <= 1.01 * best[k]]
    verdict(11, "Within 1% of the best of six rivals on 4 of the 6 larger tables", len(near) >= 4, f"{len(near)} of 6: {', '.join(near)}")
    ratio = (m.system / m["textbook regression"]).groupby(level=0).mean() - 1
    verdict(
        11,
        "Error of the average within 3% of the textbook regression",
        ratio.mean() < 0.03,
        f"{ratio.mean():+.1%} on average, {ratio.max():+.1%} at worst ({ratio.idxmax()})",
    )
    best = t.drop(columns="system").idxmin(axis=1)
    behind = t.system - t.drop(columns="system").min(axis=1)
    print("        against the best of six rivals: " + ", ".join(f"{k} {behind[k]:+.3f} ({best[k]})" for k in t.index))
    return t.join(m, rsuffix=" rmse").reset_index()


# ---------------------------------------------------------------- 12. next month's market


def _garch(r):
    """Monthly GARCH(1,1) with fat tails, by maximum likelihood. Returns mean, next spread and tail."""

    def path(p):
        mu, w, a, b = p[0], np.exp(p[1]), 1 / (1 + np.exp(-p[2])), 1 / (1 + np.exp(-p[3]))
        a, b = a * (1 - b) * 0.999, b
        h = np.empty(len(r) + 1)
        h[0] = r.var()
        for t in range(len(r)):
            h[t + 1] = w + a * (r[t] - mu) ** 2 + b * h[t]
        return mu, h

    def loss(p):
        mu, h = path(p)
        nu = 2.1 + np.exp(p[4])
        s = np.sqrt(h[:-1] * (nu - 2) / nu)
        return -(stats.t.logpdf((r - mu) / s, nu) - np.log(s)).sum()

    p = optimize.minimize(
        loss, [r.mean(), np.log(0.1 * r.var()), -1.0, 1.4, 1.5], method="Nelder-Mead", options=dict(maxiter=3000, fatol=1e-6)
    ).x
    mu, h = path(p)
    nu = 2.1 + np.exp(p[4])
    return mu, np.sqrt(h[-1] * (nu - 2) / nu), nu, p, path


def months():
    d = table("sp500_1950_2018.csv")
    d["Date"] = pd.to_datetime(d.Date)
    d = d.sort_values("Date")
    r = np.log(d["Adj.Close"]).diff().fillna(0).to_numpy()
    d["r"] = shuffled(r)
    g = d.groupby(d.Date.dt.to_period("M")).r
    m = pd.DataFrame(dict(ret=100 * g.sum(), swing=100 * np.sqrt(g.apply(lambda v: (v**2).sum()))))
    m = m.iloc[:-1] if d.Date.max().day < 20 else m
    x = pd.DataFrame(dict(last=m.ret, swing=m.swing, quarter=m.swing.rolling(3).mean(), year=m.ret.rolling(12).sum(), next=m.ret.shift(-1)))
    return x.dropna()


def _market(job):
    """Learn on everything up to `start`, then score the next five years month by month."""
    start, x = job
    tr, te = x[x.index.year < start], x[(x.index.year >= start) & (x.index.year < start + 5)]
    y, z = tr.next.to_numpy(), te.next.to_numpy()
    cuts = np.quantile(y, np.arange(1, 20) / 20)
    inputs = ["last", "swing", "quarter", "year"]
    F, mean, s = states(tr[inputs], y, te[inputs], cuts, time=True, draws=2)
    out = {"system": F}
    P = np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1)
    use = np.exp(-(P * np.log(np.maximum(P, 1e-12))).sum(1))
    # last month's daily swings: spread follows them on a log scale, shape from past misses
    a = lambda d: np.c_[np.ones(len(d)), np.log(d.swing), np.log(d.quarter)]  # noqa: E731
    b = np.linalg.lstsq(a(tr), np.log(np.abs(y - y.mean()) + 0.1), rcond=None)[0]
    e = np.sort((y - y.mean()) / np.exp(a(tr) @ b))
    width = 0.9 * e.std() * len(e) ** -0.2
    out["last month's swings"] = stats.norm.cdf((((cuts - y.mean()) / np.exp(a(te) @ b)[:, None])[:, :, None] - e) / width).mean(2)
    r = np.r_[tr["last"].to_numpy(), te["last"].to_numpy()]
    _, _, nu, p, path = _garch(tr["last"].to_numpy())
    mu, h = path(p) if len(r) == len(tr) else (p[0], None)
    a1, b1 = 1 / (1 + np.exp(-p[2])), 1 / (1 + np.exp(-p[3]))
    a1 = a1 * (1 - b1) * 0.999
    h = np.empty(len(r) + 1)
    h[0] = tr["last"].var(ddof=0)
    for t in range(len(r)):
        h[t + 1] = np.exp(p[1]) + a1 * (r[t] - mu) ** 2 + b1 * h[t]
    now = h[len(tr) + 1 : len(r) + 1]  # variance for the month after each test row
    out["GARCH, fat tails"] = stats.t.cdf((cuts - mu) / np.sqrt(now * (nu - 2) / nu)[:, None], nu)
    X, Q = np.c_[np.ones(len(tr)), tr[["swing", "quarter"]]], np.c_[np.ones(len(te)), te[["swing", "quarter"]]]
    out["quantile regression"] = _quantiles(X, y, Q, cuts)[0]
    out["always the same"] = np.tile(np.arange(1, 20) / 20, (len(te), 1))
    d = pd.concat([pd.DataFrame(dict(month=te.index.astype(str), method=k, score=score(F, z, cuts))) for k, F in out.items()])
    extra = pd.DataFrame(dict(month=te.index.astype(str), mean=mean, plain=y.mean(), next=z, room=use))
    return d.merge(extra, on="month"), str(s.report["y"])


def test12():
    x = months()
    starts = [1980, 2000] if SMOKE else range(1980, 2018, 5)
    parts = spread(_market, [(s, x) for s in starts])
    d = pd.concat([p for p, _ in parts])
    d["period"] = np.where(d.month < "2000", "1980-1999", "2000-2018")
    t = d.groupby(["period", "method"]).score.mean().unstack()
    print(t.round(4).to_string())
    for name in ("last month's swings", "GARCH, fat tails", "always the same"):
        w = d.pivot(index="month", columns="method", values="score")
        g = w["system"] - w[name]
        both = all(t.system[k] < t[name][k] for k in t.index)
        verdict(
            12,
            f"Beats {name} in both periods",
            both,
            "; ".join(f"{k}: {t.system[k]:.3f} against {t[name][k]:.3f}" for k in t.index)
            + f"; gap {g.mean():+.4f}, error {g.std() / np.sqrt(len(g)):.4f}",
        )
    one = d[d.method == "system"]
    a, b = ((one["mean"] - one.next) ** 2).mean() ** 0.5, ((one.plain - one.next) ** 2).mean() ** 0.5
    print(
        f"        the average: error {a:.3f} with the system, {b:.3f} with the past average. "
        f"The room: between {one.room.quantile(0.05):.1f} and {one.room.quantile(0.95):.1f} of 20 equal slices in use"
    )
    print("        last fit: " + parts[-1][1])
    return d


TESTS = {7: test7, 8: test8, 9: test9, 10: test10, 11: test11, 12: test12}

if __name__ == "__main__":
    worlds.main(TESTS)
