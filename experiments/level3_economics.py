"""Level 3. Economic data, from no known law to a true constraint.

    wages, houses  no known energy: do the weights help on ordinary data?
    growth         next year's growth of GDP in current dollars from the last three years, no known energy
    visits         average earnings by age and schooling: do visit counts matter, and does entropy?
    budgets        household budget shares. True constraint: doubling all prices and spending
                   changes nothing (homogeneity). Wrong constraint: only relative prices matter,
                   nominal spending stays in.
"""
from common import (OLS, SMOKE, Forest, Mean, Smoother, boosting, check, cluster_ratio, eepm, excess_ratio, gaussian_process, nearest,
                    np, pd, ratio_interval, rmse, save, shuffled, table)

import multiprocessing as mp
import sys
import warnings

warnings.filterwarnings("ignore")
SPLITS = 2 if SMOKE else 20


def wages():
    d = table("wage1.csv")
    X = d[["educ", "exper", "tenure", "female", "nonwhite", "married"]].astype(float).values
    return X, shuffled(np.log(d.wage.values))


def houses():
    d = table("HousePrices.csv")
    yes = [(d[c] == "yes").astype(float) for c in ("driveway", "recreation", "fullbase", "gasheat", "aircon", "prefer")]
    X = np.column_stack([np.log(d.lotsize), d.bedrooms, d.bathrooms, d.stories, d.garage] + yes).astype(float)
    return X, shuffled(np.log(d.price.values))


def plain(p):
    """Every method that uses no outside knowledge."""
    return {"Equal weights on all": Mean(), "Linear regression": OLS(), "Nearest neighbours": nearest(),
            "Kernel": Smoother(False), "Local linear": Smoother(True), "Gaussian process": gaussian_process(p),
            "Random forest": Forest(), "Boosting": boosting(), "EEPM": eepm()}


def ordinary(job):
    name, split = job
    X, y = {"wages": wages, "houses": houses}[name]()
    o = np.random.default_rng(split).permutation(len(y))
    a, b = o[: int(0.7 * len(y))], o[int(0.7 * len(y)):]
    return [dict(test=name, split=split, method=k, error=rmse(m.fit(X[a], y[a]).predict(X[b]), y[b]))
            for k, m in plain(X.shape[1]).items()]


def growth_data():
    d = table("gdp.csv")
    codes = table("country-codes.csv")["ISO3166-1-Alpha-3"].dropna()
    g = d[d["Country Code"].isin(codes)].pivot_table(index="Country Code", columns="Year", values="Value")
    g = np.log(g).diff(axis=1)
    rows = []
    for t in range(g.columns.min() + 4, g.columns.max() + 1):
        block = g[[t - 3, t - 2, t - 1, t]].dropna()
        rows.append(np.column_stack([np.full(len(block), t), block.values]))
    M = np.vstack(rows)
    return M[:, 0], M[:, 1:4], shuffled(M[:, 4])


def growth(name):
    year, X, y = growth_data()
    early = np.flatnonzero(year <= 2000)
    a = np.random.default_rng(0).choice(early, 1500, replace=False)  # the same rows for every method
    b = year > 2000
    p = plain(3)[name].fit(X[a], y[a]).predict(X[b])
    return [dict(test="growth", method=name, cluster=int(t), sq=e) for t, e in zip(year[b], (p - y[b]) ** 2)]


def states(d):
    g = d.groupby(["age", "educ"]).y
    s = g.agg(["mean", "count", "var"]).reset_index()
    return s[["age", "educ"]].values.astype(float), s["mean"].values, s["count"].values.astype(float), s["var"].values


def visits(split):
    """Learn average earnings per state from 1,500 people, score on the state averages of everyone else.

    The score removes the noise left in the held-out averages, so zero means a perfect answer.
    """
    d = table("cps_mixtape.dta")[["age", "educ", "re78"]].rename(columns={"re78": "y"})
    d["y"] = shuffled(d.y) / 1000
    o = np.random.default_rng(split).permutation(len(d))
    X, y, c, _ = states(d.iloc[o[:1500]])
    Q, target, m, var = states(d.iloc[o[1500:]])
    keep = m >= 10
    Q, target, m, var = Q[keep], target[keep], m[keep], var[keep]
    local = lambda linear, use: Smoother(linear).fit(X, y, c, use).predict(Q)  # noqa: E731
    out = {
        "Equal weight on every state": np.full(len(Q), y.mean()),
        "Equal weight on every person": np.full(len(Q), np.average(y, weights=c)),
        "Kernel, ignores counts": local(False, False), "Kernel, uses counts": local(False, True),
        "Local linear, ignores counts": local(True, False), "Local linear, uses counts": local(True, True),
        "EEPM, ignores counts": eepm().fit(X, y, c, use_visits=False).predict(Q),
        "EEPM, ignores counts, entropy toward counts":
            eepm(entropy=True).fit(X, y, c, use_visits=False, reference=c).predict(Q),
        "EEPM, uses counts": eepm().fit(X, y, c).predict(Q),
        "EEPM, uses counts, entropy toward equal": eepm(entropy=True).fit(X, y, c).predict(Q),
    }
    return [dict(test="visits", split=split, method=k,
                 excess=np.sum(m * (p - target) ** 2 - var) / m.sum()) for k, p in out.items()]


KNOW = {
    "none": lambda p, x: np.column_stack([p, x]),
    "true": lambda p, x: np.column_stack([p[:, :2] - p[:, 2:], x - p[:, 2]]),
    "wrong": lambda p, x: np.column_stack([p[:, :2] - p[:, 2:], x]),
}


def budget_data():
    d = table("BudgetItaly.csv")
    P = np.log(d[["pfood", "phouse", "pmisc"]].values.astype(float))
    # Each row is a group of households. The columns documented as shares are stored divided by
    # sqrt(pct / 100). Undoing that makes every row add to one, which is checked here.
    S = d[["wfood", "whouse", "wmisc"]].values.astype(float) * np.sqrt(d.pct.values / 100)[:, None]
    if abs(S.sum(axis=1) - 1).max() > 1e-4:
        raise ValueError("decoded budget shares do not add to one")
    if SMOKE:
        S = np.random.default_rng(0).permutation(S)
    return d.year.values, P, np.log(d.totexp.values.astype(float)), d["size"].values.astype(float), S


def budgets(job):
    where, split, know = job
    year, P, x, size, S = budget_data()
    if where == "beyond":
        a, b = np.flatnonzero(year <= 84), np.flatnonzero(year > 84)
    else:
        o = np.random.default_rng(split).permutation(len(year))
        a, b = o[: int(0.7 * len(o))], o[int(0.7 * len(o)):]
    X = np.column_stack([KNOW[know](P, x), size])
    rows = []
    for k, m in {"Linear regression": OLS(), "Kernel": Smoother(False), "Local linear": Smoother(True),
                 "Random forest": Forest(), "EEPM": eepm()}.items():
        sq = np.sum((m.fit(X[a], S[a]).predict(X[b]) - S[b]) ** 2, axis=1)
        if where == "beyond":
            rows += [dict(test="budgets, later years", method=k, knowledge=know, cluster=int(t), sq=e) for t, e in zip(year[b], sq)]
        else:
            rows.append(dict(test="budgets, same years", split=split, method=k, knowledge=know, error=np.sqrt(sq.mean())))
    return rows


PARTS = {
    "ordinary": (ordinary, [(n, s) for s in range(SPLITS) for n in ("wages", "houses")]),
    "growth": (growth, list(plain(3))),
    "visits": (visits, list(range(SPLITS))),
    "budgets": (budgets, [("beyond", 0, k) for k in KNOW] + [("inside", s, k) for s in range(SPLITS // 2) for k in KNOW]),
}


def judge_ordinary(f):
    wide = f.pivot_table(index="method", columns="test", values="error", sort=False)
    print(wide.round(4).to_string())
    get = lambda t, m: f[(f.test == t) & (f.method == m)].sort_values("split").error.values  # noqa: E731
    for t, code in (("wages", "3a"), ("houses", "3b")):
        r = ratio_interval(get(t, "EEPM"), get(t, "Local linear"))
        check(code, f"{t}: with no known energy EEPM ties local linear (within 5%)", 0.95 <= r[0] <= 1.05,
              f"error ratio {r[0]:.3f}")


def judge_growth(f):
    print(np.sqrt(f.groupby("method", sort=False).sq.mean()).round(4).to_string())
    get = lambda m: f[f.method == m].sq.values  # noqa: E731
    c = f[f.method == "EEPM"].cluster.values
    names = [m for m in f.method.unique() if m not in ("Linear regression", "Equal weights on all")]
    r = {m: cluster_ratio(get(m), get("Linear regression"), c) for m in names}
    k = min(r, key=lambda m: r[m][0])
    check("3c", "growth: no pattern method beats linear regression by 5%", r[k][0] > 0.95,
          f"best is {k}, error ratio {r[k][0]:.3f}, 95% interval {r[k][1]:.3f} to {r[k][2]:.3f}")


def judge_visits(f):
    print(np.sqrt(f.groupby("method", sort=False).excess.mean().clip(lower=0)).round(3).to_string())
    get = lambda m: f[f.method == m].sort_values("split").excess.values  # noqa: E731

    def say(code, text, a, b, rule):
        r = excess_ratio(get(a), get(b))
        check(code, text, rule(r), f"error ratio {r[0]:.3f}, 95% interval {r[1]:.3f} to {r[2]:.3f}")

    say("3d", "Using visit counts beats treating states equally by at least 10%",
        "EEPM, uses counts", "EEPM, ignores counts", lambda r: r[2] < 1 and r[0] <= 0.9)
    say("3e", "Given the counts, EEPM ties local linear (within 5%)",
        "EEPM, uses counts", "Local linear, uses counts", lambda r: 0.95 <= r[0] <= 1.05)
    say("3f", "Once counts are used, adding entropy toward equal weights gains less than 1%",
        "EEPM, uses counts, entropy toward equal", "EEPM, uses counts", lambda r: r[0] > 0.99)
    say("3g", "When counts are missing from the noise term, entropy toward the counts helps by at least 2%",
        "EEPM, ignores counts, entropy toward counts", "EEPM, ignores counts", lambda r: r[2] < 1 and r[0] <= 0.98)


def judge_budgets(f):
    late = f[f.test == "budgets, later years"]
    same = f[f.test == "budgets, same years"]
    print("same years\n" + same.pivot_table(index="method", columns="knowledge", values="error", sort=False).round(4).to_string())
    print("later years\n" + np.sqrt(late.pivot_table(index="method", columns="knowledge", values="sq", sort=False)).round(4).to_string())
    sq = lambda m, k: late[(late.method == m) & (late.knowledge == k)].sq.values  # noqa: E731
    c = late[(late.method == "EEPM") & (late.knowledge == "none")].cluster.values
    methods = list(late.method.unique())
    gain = {m: cluster_ratio(sq(m, "true"), sq(m, "none"), c) for m in methods}
    local = ["Kernel", "Local linear", "Random forest", "EEPM"]
    show = lambda r, ms: ", ".join(f"{m} {r[m][0]:.2f} ({r[m][1]:.2f} to {r[m][2]:.2f})" for m in ms)  # noqa: E731
    check("3h", "Later years: the true constraint cuts error by at least 10% for the kernel, forest and EEPM",
          all(gain[m][0] <= 0.9 and gain[m][2] < 1 for m in ("Kernel", "Random forest", "EEPM")), show(gain, methods))
    best = min((m for m in methods if m != "EEPM"), key=lambda m: sq(m, "true").mean())
    r = cluster_ratio(sq("EEPM", "true"), sq(best, "true"), c)
    check("3i", "Later years: with the constraint, EEPM is within 5% of the best numeric method given it",
          0.95 <= r[0] <= 1.05, f"against {best}: {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f})")
    bad = {m: cluster_ratio(sq(m, "wrong"), sq(m, "true"), c) for m in methods}
    check("3j", "Later years: the wrong constraint is at least 10% worse than the true one for the kernel, forest and EEPM",
          all(bad[m][0] >= 1.1 and bad[m][1] > 1 for m in ("Kernel", "Random forest", "EEPM")), show(bad, methods))
    get = lambda m, k: same[(same.method == m) & (same.knowledge == k)].sort_values("split").error.values  # noqa: E731
    inside = {m: ratio_interval(get(m, "true"), get(m, "none")) for m in local}
    check("3k", "Same years: the constraint changes error by less than 5% for every local method",
          all(0.95 <= inside[m][0] <= 1.05 for m in local), show(inside, local))


def main():
    for part in sys.argv[1:] or PARTS:
        run, jobs = PARTS[part]
        with mp.get_context("spawn").Pool(4) as pool:
            frame = pd.DataFrame(sum(pool.map(run, jobs, chunksize=1), []))
        from common import VERDICTS
        VERDICTS.clear()
        globals()[f"judge_{part}"](frame)
        if "sq" in frame:  # keep files small: store cluster means
            keys = [c for c in ("test", "method", "knowledge", "split", "cluster") if c in frame]
            sums = frame.groupby(keys, dropna=False, sort=False).agg(mean_sq=("sq", "mean"), n=("sq", "count"),
                                                                    **({"error": ("error", "first")} if "error" in frame else {}))
            frame = sums.reset_index()
        save(f"level3_{part}", frame)


if __name__ == "__main__":
    main()
