"""Checks made AFTER the results were known. They explain results; they do not change any verdict.

    digits    is the energy or the simple vote the weak part? does energy win with 50 images?
    physics   do the wins over methods without knowledge survive better-chosen rivals?
    visits    new random splits, and an ordinary regression on the individual people
    budgets   why did a constraint that theory calls true raise the error within the same years?
    options   other references, distances, windows and grids
    training  how much does the EEPM answer move with its tuning, and with two extra variables?

Usage: python followups.py [part ...]
"""
from common import OLS, RESULTS, Smoother, eepm, fetch, io, np, pd, table

import multiprocessing as mp
import sys
import warnings

from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import eepm as core
import level1_digits as one_
import level2_physics as two
import level3_economics as three
import level4_options as four
import level5_training as five

warnings.filterwarnings("ignore")


def row(part, check, case, method, value, unit):
    return dict(part=part, check=check, case=case, method=method, value=float(value), unit=unit)


# ---------------------------------------------------------------- digits

def features(D, g, unit):
    """Coordinates whose inner products are exp(-g D / unit), after dropping negative directions."""
    w, U = np.linalg.eigh(np.exp(-g * D / unit))
    keep = w > 1e-8
    w, U = w[keep], U[:, keep]
    return U * np.sqrt(w), lambda Q: np.exp(-g * Q / unit) @ U / np.sqrt(w)


def machine_on_energy(D, tests, y):
    """The same energy, used by a support vector machine instead of a simple vote. Tuned inside the training set."""
    S = (D + D.T) / 2
    unit = np.median((S + np.diag(np.full(len(S), np.inf))).min(axis=1))
    parts = list(StratifiedKFold(3, shuffle=True, random_state=0).split(S, y))
    best = None
    for g in (0.2, 0.35, 0.6, 1.0, 1.7):
        Z, to = features(S, g, unit)
        K = Z @ Z.T
        for C in (1, 3, 10):
            bad = sum(np.sum(SVC(C=C, kernel="precomputed").fit(K[np.ix_(a, a)], y[a]).predict(K[np.ix_(b, a)]) != y[b])
                      for a, b in parts)
            if best is None or bad < best[0]:
                best = (bad, C, Z, to)
    _, C, Z, to = best
    fit = SVC(C=C, kernel="linear").fit(Z, y)
    return [fit.predict(to(T)) for T in tests]


def digits(job):
    kind, repeat = job
    with np.load(io.BytesIO(fetch("mnist.npz")), allow_pickle=False) as f:
        X, y, Xt, yt = (f[k] for k in ("x_train", "y_train", "x_test", "y_test"))
    order = np.random.default_rng(100).permutation(len(X))
    if kind == "same repeats":
        n, block = 1000, order[repeat * 1000:(repeat + 1) * 1000]
        take = np.random.default_rng(200).permutation(len(Xt))[repeat * 1000:(repeat + 1) * 1000]
        Q, q, rng = Xt[take], yt[take].astype(int), np.random.default_rng(300 + repeat)
    else:  # training and test images that no earlier run used
        n, block = 50, order[8000 + 50 * repeat:8050 + 50 * repeat]
        take = order[20000 + 400 * repeat:20400 + 400 * repeat]
        Q, q, rng = X[take], y[take].astype(int), np.random.default_rng(5000 + repeat)
    A, a, Q = X[block].astype(np.float32) / 255, y[block].astype(int), Q.astype(np.float32) / 255
    moved = np.stack([one_.move(z[None], rng.uniform(-15, 15), int(rng.choice([-2, 2])), int(rng.choice([-2, 2])))[0] for z in Q])
    near = lambda B: np.min([one_.squared(B, one_.move(A, *t)) for t in one_.FULL], axis=0)  # noqa: E731
    D, tests = near(A), [near(Q), near(moved)]
    out = []
    for place, T, B in zip(("upright", "moved"), tests, (Q, moved)):
        out.append(row("digits", f"{n} images, {kind}", place, "Deformation energy, simple vote",
                       100 * one_.tuned("gibbs", D, T, a, q), "% misread"))
    if n == 1000:
        for place, p in zip(("upright", "moved"), machine_on_energy(D.astype(float), [t.astype(float) for t in tests], a)):
            out.append(row("digits", f"{n} images, {kind}", place, "Deformation energy inside an SVM", 100 * np.mean(p != q), "% misread"))
    else:
        big = np.concatenate([one_.move(A, *t) for t in one_.SMALL]).reshape(-1, 784)
        fit = SVC(C=10, gamma=1 / (784 * A.var())).fit(big, np.tile(a, len(one_.SMALL)))
        for place, B in (("upright", Q), ("moved", moved)):
            out.append(row("digits", f"{n} images, {kind}", place, "SVM, moved copies, default settings",
                           100 * np.mean(fit.predict(B.reshape(len(B), -1)) != q), "% misread"))
    return [dict(r, repeat=repeat) for r in out]


# ---------------------------------------------------------------- physics

def physics(_):
    out = []
    for name, x, y, k in two.datasets():
        cut = x <= x[k - 1]
        a, ya, b, yb = x[cut], y[cut], x[~cut], y[~cut]
        unit = 1.0 if name in two.HEAT else y.mean()
        add = lambda m, p: out.append(row("physics", "beyond the data", name, m, 100 * np.sqrt(np.mean((p - yb) ** 2)) / unit, "%"))  # noqa: E731,B023
        add("Straight line, no law", OLS().fit(a[:, None], ya).predict(b[:, None]))
        if name.startswith("enzyme"):
            add("Local linear in log concentration, no law", two.smooth(Smoother(True), np.log(a), ya, np.log(b)))
        if name in two.HEAT:
            add("Least squares on the law's input", OLS().fit(1 / a[:, None], ya).predict(1 / b[:, None]))
    return out


# ---------------------------------------------------------------- visits

def people(split):
    """Ordinary regression on the 1,500 individuals, scored exactly like the methods in level 3."""
    d = table("cps_mixtape.dta")[["age", "educ", "re78"]].rename(columns={"re78": "y"})
    d["y"] = d.y / 1000
    o = np.random.default_rng(split).permutation(len(d))
    Q, target, m, var = three.states(d.iloc[o[1500:]])
    keep = m >= 10
    Q, target, m, var = Q[keep], target[keep], m[keep], var[keep]
    form = lambda t, s: np.column_stack([(t / 40) ** i * (s / 12) ** j for i in range(4) for j in range(3)])  # noqa: E731
    a = d.iloc[o[:1500]]
    p = OLS().fit(form(a.age.values, a.educ.values), a.y.values).predict(form(*Q.T))
    return dict(split=split, method="Regression on individuals, cubic in age, quadratic in schooling",
                excess=np.sum(m * (p - target) ** 2 - var) / m.sum())


def visits(job):
    kind, split = job
    return [people(split)] if kind == "people" else three.visits(split)


# ---------------------------------------------------------------- budgets

ODD_GROUP = 17  # single people in the highest spending class of 1973, half a percent of that year's one-person households


def budgets(job):
    span, split = job
    year, P, x, size, S = three.budget_data()
    late = (year >= 79).astype(float)
    keep = {"1973 to 1992": year > 0, "1973 to 1978": year < 79, "1979 to 1992": year >= 79}[span]
    rows = np.flatnonzero(keep)
    rows = np.random.default_rng(split).permutation(rows)
    a, b = rows[: int(0.7 * len(rows))], rows[int(0.7 * len(rows)):]
    inputs = {"no knowledge": three.KNOW["none"](P, x), "constraint": three.KNOW["true"](P, x)}
    if span == "1973 to 1992":
        inputs["constraint + 1979 marker"] = np.column_stack([inputs["constraint"], late])
    out = []
    for know, Z in inputs.items():
        Z = np.column_stack([Z, size])
        for k, m in {"Linear regression": OLS(), "Kernel": Smoother(False), "Local linear": Smoother(True),
                     "Random forest": three.Forest(), "EEPM": eepm()}.items():
            miss = np.sum((m.fit(Z[a], S[a]).predict(Z[b]) - S[b]) ** 2, axis=1)
            out.append(dict(row("budgets", span, know, k, 100 * np.sqrt(miss.mean()), "points of the budget"), repeat=split))
            if span == "1973 to 1978":  # one small group makes up half the kernel's error whenever it is in the test set
                rest = np.sqrt(miss[b != ODD_GROUP].mean())
                out.append(dict(row("budgets", span + ", one household group not scored", know, k, 100 * rest,
                                    "points of the budget"), repeat=split))
    return out


def food_jump():
    """Change in the food share between neighbouring years at equal real spending and household size."""
    year, P, x, size, S = three.budget_data()
    out = []
    for t in range(73, 92):
        k = (year == t) | (year == t + 1)
        real = (x - P @ [0.4, 0.2, 0.4])[k]
        Z = np.column_stack([real, real**2, size[k], (year[k] == t + 1)])
        out.append(row("budgets", "change in food share", f"19{t} to 19{t + 1}", "at equal real spending and size",
                       100 * OLS().fit(Z, S[k, 0]).b_[-1], "points of the budget"))
    return out


# ---------------------------------------------------------------- options

def options(job):
    check, width, lo, hi = job
    four.X = np.linspace(lo, hi, int(round((hi - lo) / 0.0025)) + 1)
    out = []
    for raw in four.surfaces():
        name, F, D, K, call, price, half, history = four.prepare(raw)
        a = abs(np.log(K / F)) <= width
        A, Aq = four.payoff(F, D, K[a], call[a]), four.payoff(F, D, K[~a], call[~a])
        past = four.gaussian_kde(history)(four.X) + 1e-9
        flat = np.full(len(four.X), 1.0)
        for ref, m in (("equal weights", flat), ("past returns", past)):
            for kind in ("entropy", "quadratic"):
                p = Aq @ four.constrained(kind, m / m.sum(), F, A, price[a], half[a])
                out.append(row("options", check, name, f"{kind}, {ref}", 100 * np.mean(abs(p - price[~a]) / price[~a]), "% of price"))
        side = four.smooth_by_side(lambda: Smoother(True), np.log(K / F)[a], price[a], np.log(K / F)[~a], call[a], call[~a], True)
        out.append(row("options", check, name, "local linear on log prices",
                       100 * np.mean(abs(side - price[~a]) / price[~a]), "% of price"))
    return out


# ---------------------------------------------------------------- training

def training(job):
    kind, seed = job
    _, control, cps = five.data()
    names = five.BASE + ["re75"]
    if kind == "zero-earnings markers":
        for d in (control, cps):
            d["none74"], d["none75"] = (d.re74 == 0).astype(float), (d.re75 == 0).astype(float)
        names = names + ["none74", "none75"]
    X, y = cps[names].values.astype(float), cps.re78.values.astype(float)
    Q, top = control[names].values.astype(float), control.re78.mean()
    some = np.random.default_rng(seed).choice(len(X), 3000, replace=False)
    fit = core.EEPM(near=600).fit(X, y, fixed=core.EEPM(tune_on=1500, near=300).fit(X[some], y[some]).best_)
    out = [row("training", kind, f"tuning seed {seed}", "EEPM", top - fit.predict(Q).mean(), "dollars from zero")]
    if seed == 0:
        out += [row("training", kind, "", "Linear regression", top - OLS().fit(X, y).predict(Q).mean(), "dollars from zero"),
                row("training", kind, "", "Entropy balancing", top - five.entropy_balance(X, Q) @ y, "dollars from zero")]
    return out


PARTS = {
    "digits": (digits, [("same repeats", r) for r in range(8)] + [("new images", r) for r in range(56)]),
    "physics": (physics, [0]),
    "visits": (visits, [("new", s) for s in range(100, 112)] + [("people", s) for s in [*range(20), *range(100, 112)]]),
    "budgets": (budgets, [(p, s) for p in ("1973 to 1992", "1973 to 1978", "1979 to 1992") for s in range(200, 205)]),
    "options": (options, [("as registered", 0.05, -1.2, 1.2), ("window 4%", 0.04, -1.2, 1.2), ("window 7.5%", 0.075, -1.2, 1.2),
                          ("window 10%", 0.10, -1.2, 1.2), ("grid -0.6 to 0.4", 0.05, -0.6, 0.4), ("grid -2 to 2", 0.05, -2.0, 2.0)]),
    "training": (training, [("as registered", s) for s in range(4)] + [("zero-earnings markers", 0)]),
}


def summarize(part, rows):
    d = pd.DataFrame(rows)
    if part == "visits":
        old = pd.read_csv(RESULTS / "level3_visits.csv")
        d["check"] = np.where(d.split >= 100, "12 new splits", "20 registered splits")
        old["check"] = "20 registered splits"
        d = pd.concat([old, d])
        s = d.groupby(["check", "method"], sort=False).excess.mean().clip(lower=0) ** 0.5 * 1000
        return [row("visits", c, "", m, v, "dollars") for (c, m), v in s.items()]
    if "repeat" in d:
        s = d.groupby(["part", "check", "case", "method", "unit"], sort=False).value.mean().reset_index()
        return s.to_dict("records") + (food_jump() if part == "budgets" else [])
    return rows


def main():
    for part in sys.argv[1:] or PARTS:
        run, jobs = PARTS[part]
        with mp.get_context("spawn").Pool(4) as pool:
            rows = sum(pool.map(run, jobs, chunksize=1), [])
        if part == "digits":
            d = pd.DataFrame(rows)
            for (check, case), g in d.groupby(["check", "case"], sort=False):
                w = g.pivot(index="repeat", columns="method", values="value")
                diff = w.iloc[:, 0] - w.iloc[:, 1]
                half = 1.96 * diff.std() / len(diff) ** 0.5
                print(f"{check}, {case}: {w.columns[0]} minus {w.columns[1]}, points: "
                      f"{diff.mean():+.2f} ({diff.mean() - half:+.2f} to {diff.mean() + half:+.2f})")
        out = pd.DataFrame(summarize(part, rows)).drop(columns="repeat", errors="ignore")
        out.to_csv(RESULTS / f"followups_{part}.csv", index=False, float_format="%.5g")
        print(out.pivot_table(index=["check", "method"], columns="case", values="value", sort=False).round(2).to_string(), "\n", flush=True)


if __name__ == "__main__":
    main()
