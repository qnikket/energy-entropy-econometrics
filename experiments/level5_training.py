"""Level 5. Cause and effect: can the method find a treatment effect whose answer is known?

The National Supported Work experiment assigned job training at random. Its participants are
compared with ordinary people from the Current Population Survey (CPS), who differ from them a lot.

    zero effect   experimental controls against CPS. Nobody was trained, so the truth is exactly 0.
    training      the trained against CPS. The truth is estimated by the experiment itself.
    past earnings the trained against CPS on 1975 earnings, before training. The truth is 0.

There is no energy here. This level asks whether optimized weights stay honest under stress.
"""
from common import OLS, SMOKE, check, np, pd, save, table

import multiprocessing as mp
import warnings

from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

import eepm as core

warnings.filterwarnings("ignore")
BASE = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74"]
DRAWS, FOREST_DRAWS = (2, 1) if SMOKE else (24, 8)  # resamples, and how many of them also run the slow forest


def data():
    n, c = table("nsw_mixtape.dta"), table("cps_mixtape.dta")
    if SMOKE:
        rng = np.random.default_rng(0)
        pool = rng.permutation(np.concatenate([n.re78, c.re78, n.re75, c.re75]))
        for d in (n, c):
            d["re78"] = pool[: len(d)]
            d["re75"] = pool[-len(d):]
    return n[n.treat == 1], n[n.treat == 0], c


def entropy_balance(X, Q):
    """Weights nearest to equal (in entropy) whose covariate averages match the treated averages."""
    mean, sd = X.mean(0), X.std(0) + 1e-12
    Z, t = (X - mean) / sd, ((Q - mean) / sd).mean(0)
    f = lambda b: np.log(np.mean(np.exp(np.clip((Z - t) @ b, -500, 500))))  # noqa: E731
    b = minimize(f, np.zeros(X.shape[1]), method="BFGS").x
    w = np.exp(np.clip((Z - t) @ b, -500, 500))
    return w / w.sum()


def forest_effect(X, y, Q, yq):
    """Cross-fitted effect on the treated, forest for both the outcome and the propensity."""
    A = np.vstack([Q, X])
    d = np.r_[np.ones(len(Q)), np.zeros(len(X))]
    v = np.r_[yq, y]
    psi = np.zeros(len(d))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(A, d):
        ca = a[d[a] == 0]
        g = RandomForestRegressor(100, min_samples_leaf=5, max_features=0.4, random_state=0).fit(A[ca], v[ca]).predict(A[b])
        e = RandomForestClassifier(100, min_samples_leaf=5, random_state=0).fit(A[a], d[a]).predict_proba(A[b])[:, 1]
        e = np.clip(e, 0, 0.99)
        psi[b] = (d[b] - (1 - d[b]) * e / (1 - e)) * (v[b] - g)
    return psi.sum() / d.sum()


def effects(X, y, Q, yq, full):
    """Effect on the group Q: its average outcome minus the average predicted from the comparison group."""
    top = yq.mean()
    sd = np.vstack([X, Q]).std(0) + 1e-12
    near = NearestNeighbors(n_neighbors=1).fit(X / sd).kneighbors(Q / sd)[1][:, 0]
    out = {
        "No adjustment": top - y.mean(),
        "Linear regression": top - OLS().fit(X, y).predict(Q).mean(),
        "Nearest neighbour": top - y[near].mean(),
        "Entropy balancing": top - entropy_balance(X, Q) @ y,
    }
    # G/sigma and M/sigma do not depend on the sample size, so they are tuned on 3,000 people
    some = np.random.default_rng(0).choice(len(X), 3000, replace=False)
    chosen = core.EEPM(tune_on=200 if SMOKE else 1500, near=300).fit(X[some], y[some]).best_
    fit = core.EEPM(near=600).fit(X, y, fixed=chosen)
    out["EEPM"] = top - fit.predict(Q).mean()
    if full:
        out["Forest, doubly robust"] = forest_effect(X, y, Q, yq)
    return out


def one(job):
    """draw 0 is the data; later draws keep a random half of each group to measure noise.

    Halves are drawn without replacement, because repeated people would mislead tuning and
    matching. The spread of half-sample answers estimates the standard error of the full answer.
    It is approximate, and about a fifth too large for nearest neighbour.
    """
    test, draw = job
    treated, control, cps = data()
    group = control if test == "zero effect" else treated
    outcome = "re75" if test == "past earnings" else "re78"
    names = BASE if test == "past earnings" else BASE + ["re75"]
    if draw:
        rng = np.random.default_rng(draw)
        group = group.iloc[rng.permutation(len(group))[: len(group) // 2]]
        cps = cps.iloc[rng.permutation(len(cps))[: len(cps) // 2]]
        control = control.iloc[rng.permutation(len(control))[: len(control) // 2]]
    # In the training test the truth is an estimate too, so it is resampled along with the rest.
    # When the controls are the group studied, the truth is zero and this draw of them is not used.
    truth = treated.re78.mean() - control.re78.mean() if test == "training" else 0.0
    if draw and test == "training":
        truth = group.re78.mean() - control.re78.mean()
    e = effects(cps[names].values.astype(float), cps[outcome].values.astype(float),
                group[names].values.astype(float), group[outcome].values.astype(float), full=draw <= FOREST_DRAWS)
    return [dict(test=test, draw=draw, method=k, effect=v, miss=v - truth) for k, v in e.items()]


def main():
    jobs = [(t, d) for d in range(DRAWS + 1) for t in ("zero effect", "training", "past earnings")]
    with mp.get_context("spawn").Pool(4) as pool:
        frame = pd.DataFrame(sum(pool.map(one, jobs, chunksize=1), []))
    point = frame[frame.draw == 0].set_index(["test", "method"])
    noise = frame[frame.draw > 0].groupby(["test", "method"]).miss.std()
    out = pd.DataFrame({"effect": point.effect, "truth": point.effect - point.miss, "miss": point.miss,
                        "std_error_of_miss": noise}).reset_index()
    save("level5_training", out)
    print(out.pivot_table(index="method", columns="test", values=["miss", "std_error_of_miss"], sort=False).round(0).to_string())
    miss = lambda m, t="zero effect": abs(out[(out.method == m) & (out.test == t)].miss.iloc[0])  # noqa: E731
    adjusted = ["Linear regression", "Nearest neighbour", "Entropy balancing", "EEPM", "Forest, doubly robust"]
    check("5a", "Zero-effect test: no adjustment misses by more than $5,000", miss("No adjustment") > 5000,
          f"${miss('No adjustment'):,.0f}")
    check("5b", "Zero-effect test: EEPM misses by less than $1,000", miss("EEPM") < 1000, f"${miss('EEPM'):,.0f}")
    best = min(adjusted, key=miss)
    check("5c", "Zero-effect test: EEPM is not clearly the best (some other adjusted method is as close or closer)",
          best != "EEPM", ", ".join(f"{m} ${miss(m):,.0f}" for m in adjusted))
    k = [m for m in adjusted if miss(m, "past earnings") > 1000]
    check("5d", "Past-earnings test: at least one adjusted method misses by more than $1,000", len(k) > 0, ", ".join(k) or "none")
    save("level5_training", out)


if __name__ == "__main__":
    main()
