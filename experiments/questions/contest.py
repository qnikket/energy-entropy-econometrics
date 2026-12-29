"""Question 4: ten fresh finance and economics tables against the strongest models we could run.

    python contest.py run METHOD TABLE REPEAT      one job; writes the held-out scores
    python contest.py read                         the comparison

Each table gets three questions: its usual outcome from everything else, one question backwards, and the usual
outcome when 30% of the told cells are empty. The states system and NRGBoost build ONE model per table and answer
all three. Every other method is trained again for every question, on the same rows.
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "states"), str(HERE.parent)]
warnings.filterwarnings("ignore")
STORE = Path(os.environ.get("CONTEST_STORE", HERE.parent / "results" / "contest_rows"))
TABLES_AT = Path(os.environ.get("CONTEST_TABLES", "tables"))
WEIGHTS = os.environ.get("TABPFN_WEIGHTS", "")
SMOKE = bool(os.environ.get("SMOKE"))
MOST, ASK = 2000, 1000  # training and test rows
COPIES = 5  # when cells are empty, a rival that is trained again sees every row full and emptied in five ways

# file, columns, the usual outcome, the column asked backwards
TABLES = {
    "mortgages": (
        "HMDA",
        "deny pirat hirat lvrat chist mhist phist unemp selfemp insurance condomin afam single hschool",
        "deny",
        "lvrat",
    ),
    "consumer credit": (
        "credit_data",
        "Status Seniority Home Time Age Marital Records Job Expenses Income Assets Debt Amount Price",
        "Status",
        "Income",
    ),
    "loan prices": (
        "loans_full_schema",
        "interest_rate loan_amount term annual_income debt_to_income homeownership verified_income total_credit_limit "
        "total_credit_utilized inquiries_last_12m accounts_opened_24m loan_purpose account_never_delinq_percent",
        "interest_rate",
        "debt_to_income",
    ),
    "injury claims": ("AutoBi", "LOSS ATTORNEY CLMSEX MARITAL CLMINSUR SEATBELT CLMAGE", "LOSS", "ATTORNEY"),
    "earnings": ("CPSSW8", "earnings gender age region education", "earnings", "education"),
    "health insurance": (
        "HealthInsurance",
        "insurance health age limit gender married selfemp family region ethnicity education",
        "insurance",
        "age",
    ),
    "medical spending": (
        "randhealth",
        "meddol coins income xage female black educdec physlm disea child num",
        "meddol",
        "income",
    ),
    "computer prices": ("Computers", "price speed hd ram screen cd multi premium ads trend", "price", "ram"),
    "school scores": (
        "CASchools",
        "math grades students teachers calworks lunch computer expenditure income english",
        "math",
        "income",
    ),
    "house prices": (
        "ames",
        "Sale_Price Gr_Liv_Area Lot_Area Year_Built Overall_Cond Total_Bsmt_SF Garage_Cars Full_Bath Bldg_Type Fireplaces "
        "Central_Air Neighborhood",
        "Sale_Price",
        "Year_Built",
    ),
}
LABELS = {"injury claims": ["ATTORNEY", "CLMSEX", "MARITAL", "CLMINSUR", "SEATBELT"]}  # codes, not amounts
QUESTIONS = ("forward", "backward", "cells empty")
METHODS = ("system", "tabpfn", "catboost", "trees", "logit with bends", "nrgboost", "joint normal", "regression", "shares only")
REPEATS = 3


def read_table(name):
    file, columns, *_ = TABLES[name]
    d = pd.read_csv(TABLES_AT / f"{file}.csv")
    if name == "medical spending":
        d = d[d.year == 1].round({"meddol": 2})  # one row per person, amounts to the cent
    d = d[columns.split()].copy()
    for c in d:
        if c in LABELS.get(name, []) or not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda v: None if pd.isna(v) else f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v)).astype(object)
        else:
            d[c] = d[c].astype(float)
    outcomes = list(TABLES[name][2:])
    d = d.dropna(subset=outcomes).reset_index(drop=True)
    if SMOKE:  # a dry run sees shuffled outcomes only
        rng = np.random.default_rng(123)
        for c in outcomes:
            d[c] = rng.permutation(d[c].to_numpy())
    return d


def split(name, repeat, numbers=False):
    """Training and test rows of one random split, or the row numbers of the test rows."""
    d = read_table(name)
    order = np.random.default_rng([repeat, list(TABLES).index(name), 77 + SMOKE]).permutation(len(d))
    n = min(MOST, int(0.7 * len(d)))
    if numbers:
        return order[n : n + ASK]
    return d.iloc[order[:n]].reset_index(drop=True), d.iloc[order[n : n + ASK]].reset_index(drop=True)


def hide(x, rng):
    x = x.copy()
    for c in x:
        x.loc[rng.random(len(x)) < 0.3, c] = np.nan if pd.api.types.is_numeric_dtype(x[c]) else None
    return x


def slices(y, most=20):
    """Cut points with equal shares of the training rows, each half-way between two values that were seen.

    So a method that answers with a smooth curve never has to put its chance into a slice of no width.
    """
    from rivals import merged

    v = np.unique(y)
    if len(v) <= most:
        at = np.arange(len(v) - 1)
    else:
        at = np.unique(np.searchsorted(v, np.quantile(y, np.arange(1, most) / most, method="lower")))
        at = at[at < len(v) - 1]
    return merged(y, (v[at] + v[at + 1]) / 2)


class Target:
    """The slices that are scored, the same for every method."""

    def __init__(self, train, column):
        self.column, self.text = column, not pd.api.types.is_numeric_dtype(train[column])
        self.values = sorted(train[column].unique()) if self.text else None
        self.cuts = None if self.text else slices(train[column].to_numpy(float))
        self.many = len(self.values) if self.text else len(self.cuts) + 1

    def code(self, d):
        if self.text:
            return np.array([self.values.index(v) if v in self.values else 0 for v in d[self.column]])
        return np.searchsorted(self.cuts, d[self.column].to_numpy(float))

    def loss(self, P, k):
        P = np.clip(np.nan_to_num(P), 0, None)
        P = 0.999 * P / np.maximum(P.sum(1, keepdims=True), 1e-300) + 0.001 / self.many
        return -np.log(P[np.arange(len(k)), k])


def job(name, repeat, question):
    """Training rows, the slices, training inputs, their emptied copies if any, test inputs and test rows."""
    train, test = split(name, repeat)
    column = TABLES[name][3] if question == "backward" else TABLES[name][2]
    t = Target(train, column)
    x, z = train.drop(columns=column), test.drop(columns=column)
    if question == "cells empty":
        rng = np.random.default_rng([repeat, 5])
        z = hide(z, rng)
        return train, t, x, [hide(x, rng) for _ in range(COPIES)], z, test
    return train, t, x, [], z, test


def _by_cut(F):
    F = np.sort(np.clip(F, 0, 1), 1)
    return np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1)


def _place(P, classes, many):
    out = np.zeros((len(P), many))
    out[:, np.asarray(classes, int)] = P
    return out


# ---------------------------------------------------------------- the methods


def from_answer(a, t):
    if t.text:
        v = [str(u) for u in a.values]
        return a.P[:, [v.index(u) for u in t.values]]
    if a.edges is None:
        return np.stack([a.chance((lo, hi)) for lo, hi in zip([-np.inf, *t.cuts], [*t.cuts, np.inf])], 1)
    return _by_cut(np.stack([a.chance((-np.inf, c)) for c in t.cuts], 1))


def system(name, repeat):
    from system import build, load

    train, _ = split(name, repeat)
    s = build(train, last=TABLES[name][2], draws=2)
    path = STORE / f"system_{name}_{repeat}.npz".replace(" ", "_")
    s.save(path)
    s = load(path)
    path.unlink()
    for q in QUESTIONS:
        _, t, _, _, z, test = job(name, repeat, q)
        yield q, t, from_answer(s.ask(t.column, z), t), test


def _learn(x, hidden, k):
    """When cells are empty at the question, a rival learns from the full rows and from the emptied copies."""
    return pd.concat([x, *hidden], ignore_index=True), np.tile(k, 1 + len(hidden)), 1 + len(hidden)


def long_tail(y):
    """Amounts with a long tail are read in logs, by the same rule for TabPFN and the usual regression."""
    return np.log1p if y.min() >= 0 and pd.Series(y).skew() > 1 else np.asarray


def amounts(y):
    """How TabPFN may read an outcome: a function for the values and one for the cuts."""
    return long_tail(y), long_tail(y)


def ranks(y):
    """The same outcome as normal scores of its ranks."""
    from scipy.stats import norm

    a = np.sort(y)
    middle = lambda v: (np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right") + 1) / 2  # noqa: E731
    after = lambda c: np.searchsorted(a, c, "right") + 0.5  # noqa: E731
    return lambda v: norm.ppf(middle(v) / (len(a) + 1)), lambda c: norm.ppf(after(c) / (len(a) + 1))


def tabpfn(name, repeat):
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    torch.set_num_threads(1)
    for q in QUESTIONS:
        train, t, x, hidden, z, test = job(name, repeat, q)
        x = hidden[0] if hidden else x  # it learns from its context, so it is shown rows like the ones it will meet
        both = pd.concat([x, z], ignore_index=True)
        text = [i for i, c in enumerate(both) if not pd.api.types.is_numeric_dtype(both[c])]
        for i in text:
            code = pd.factorize(both.iloc[:, i], sort=True)[0].astype(float)
            both[both.columns[i]] = np.where(code < 0, np.nan, code)
        A, B = both.iloc[: len(x)].to_numpy(float), both.iloc[len(x) :].to_numpy(float)
        same = dict(device="cpu", ignore_pretraining_limits=True, categorical_features_indices=text or None, random_state=0)
        labels = lambda: TabPFNClassifier(model_path=f"{WEIGHTS}/tabpfn-v2-classifier.ckpt", n_estimators=4, **same)  # noqa: E731
        if t.many <= 10:
            m = labels().fit(A, t.code(train))
            P = _place(m.predict_proba(B), m.classes_, t.many)
        elif t.text:
            raise ValueError("more than ten labels")
        else:
            y, k = train[t.column].to_numpy(float), t.code(train)

            def curve(X, v, Q, read):
                value, n = np.unique(v, return_counts=True)
                if n.max() >= 0.1 * len(v):  # a large pile-up, such as no spending: first whether, then how much
                    pile = value[n.argmax()]
                    p = labels().fit(X, v == pile).predict_proba(Q)[:, [1]]
                    P = (1 - p) * curve(X[v != pile], v[v != pile], Q, read)
                    P[:, np.searchsorted(t.cuts, pile)] += p[:, 0]
                    return P
                f, at = read(v)
                m = TabPFNRegressor(model_path=f"{WEIGHTS}/tabpfn-v2-regressor.ckpt", n_estimators=4, **same)
                o = m.fit(X, f(v)).predict(Q, output_type="full")
                cuts = torch.tensor(np.tile(at(t.cuts), (len(Q), 1)), dtype=o["logits"].dtype)
                return _by_cut(np.asarray(o["criterion"].cdf(o["logits"], cuts), float))

            # it answers with a smooth curve, which pile-ups spoil, so it may read ranks instead of amounts
            out = np.random.default_rng(0).permutation(len(y)) % 5 == 0
            tried = [(t.loss(curve(A[~out], y[~out], A[out], read), k[out]).mean(), i) for i, read in enumerate((amounts, ranks))]
            print("TabPFN reads", ("amounts", "ranks")[min(tried)[1]])
            P = curve(A, y, B, (amounts, ranks)[min(tried)[1]])
        yield q, t, P, test


def catboost(name, repeat):
    from catboost import CatBoostClassifier

    for q in QUESTIONS:
        train, t, x, hidden, z, test = job(name, repeat, q)
        X, K, copies = _learn(x, hidden, t.code(train))
        text = [c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
        X, Z = X.copy(), z.copy()
        for c in text:
            X[c], Z[c] = X[c].fillna("empty").astype(str), Z[c].fillna("empty").astype(str)
        out = np.tile(np.random.default_rng(0).permutation(len(x)) % 5 == 0, copies)
        best = None
        for depth in (3, 5, 7):
            for leaf in (1, 20):
                m = CatBoostClassifier(
                    loss_function="MultiClass",
                    depth=depth,
                    l2_leaf_reg=3 if leaf == 1 else 20,
                    learning_rate=0.06,
                    iterations=600,
                    od_type="Iter",
                    od_wait=40,
                    random_seed=0,
                    thread_count=1,
                    verbose=False,
                    allow_writing_files=False,
                    cat_features=text,
                    classes_count=t.many,
                )
                m.fit(X[~out], K[~out], eval_set=(X[out], K[out]))
                loss = m.get_best_score()["validation"]["MultiClass"]
                if best is None or loss < best[0]:
                    best = loss, m.get_best_iteration() + 1, m.get_params()
        params = best[2] | dict(iterations=max(best[1], 5))
        for gone in ("od_type", "od_wait"):
            params.pop(gone, None)
        m = CatBoostClassifier(**params).fit(X, K)
        yield q, t, m.predict_proba(Z), test


def _tuned_logits(A, K, B, t, copies=1):
    """One logit per cut (or per label), with a penalty chosen on a held-out fifth of the rows."""
    from system import chances, fit_logit

    sd = A.std(0)
    sd[sd == 0] = 1
    sd[0], mean = 1, np.r_[0, A[:, 1:].mean(0)]
    A, B = (A - mean) / sd, (B - mean) / sd

    def fit(X, k, Q, ridge):
        if t.text:
            return chances(Q, fit_logit(X, k, t.many, ridge))
        F = np.empty((len(Q), t.many - 1))
        for j in range(t.many - 1):
            low = (k <= j).astype(int)
            F[:, j] = chances(Q, fit_logit(X, low, 2, ridge))[:, 1] if 0 < low.sum() < len(low) else low.mean()
        return _by_cut(F)

    n = len(A) // copies
    out = np.tile(np.random.default_rng(0).permutation(n) % 5 == 0, copies)
    best = min((t.loss(fit(A[~out], K[~out], A[out], g), K[out]).mean(), g) for g in (1.0, 10.0, 100.0, 1000.0))[1]
    return fit(A, K, B, best)


def _plain(name, repeat, method):
    import rivals as r

    for q in QUESTIONS:
        train, t, x, hidden, z, test = job(name, repeat, q)
        k = t.code(train)
        X, K, copies = _learn(x, hidden, k)
        if method == "shares only":
            yield q, t, np.tile(np.bincount(k, minlength=t.many) + 0.5, (len(z), 1)), test
            continue
        prep = X.copy(), z.copy()
        if method != "trees":  # amounts with a long tail are read in logs, chosen on the training rows only
            for c in X:
                v = train[c]
                if pd.api.types.is_numeric_dtype(v) and v.min() >= 0 and v.max() > 0 and v.skew() > 2:
                    for a in prep:
                        a[c] = np.log1p(a[c])
        A, B = r.matrix(*prep)
        if method == "trees":
            P = r.tuned_trees(A, K.astype(float), B, np.arange(t.many - 1) + 0.5, copies)[0]
            yield q, t, _by_cut(P), test
        elif method == "logit with bends":
            A, B = r.bent(A, B)
            P = _tuned_logits(A, K, B, t, copies)
            yield q, t, P, test
        else:  # the usual regression: a bell curve for numbers (in logs when the tail is long), a logit for labels
            if t.text:
                from sklearn.linear_model import LogisticRegression
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler

                m = make_pipeline(StandardScaler(), LogisticRegression(C=1e4, max_iter=400)).fit(A[:, 1:], K)
                P = _place(m.predict_proba(B[:, 1:]), m.classes_, t.many)
            else:
                y = np.tile(train[t.column].to_numpy(float), copies)
                f = long_tail(train[t.column].to_numpy(float))
                P = _by_cut(r.regression(A, f(y), B, f(t.cuts))[0])
            yield q, t, P, test


def nrgboost(name, repeat):
    """One energy-based model of the whole table (Bravo 2025). Size chosen on held-out rows, as its authors advise."""
    from nrgboost import Dataset, NRGBooster

    train, _ = split(name, repeat)
    fill = {}

    def ready(d):
        d = d.copy()
        for c in train.columns:
            if c not in d:
                d[c] = fill[c]
        d = d[list(train.columns)]
        for c in train.columns:
            if isinstance(fill[c], str):
                d[c] = pd.Categorical(d[c].fillna("empty" if train[c].isna().any() else fill[c]), categories=levels[c])
            else:
                d[c] = d[c].astype(float).fillna(fill[c])
        return d

    levels = {}
    for c in train:
        if pd.api.types.is_numeric_dtype(train[c]):
            fill[c] = float(train[c].median())
        else:
            fill[c] = str(train[c].mode()[0])
            levels[c] = sorted(set(train[c].dropna())) + (["empty"] if train[c].isna().any() else [])
    full = ready(train)
    out = np.random.default_rng(0).permutation(len(full)) % 5 == 0
    column = TABLES[name][2]
    t = Target(train, column)
    fixed = dict(shrinkage=0.15, num_threads=1, num_model_samples=20_000)
    best = None
    for leaves in (16, 64, 256):
        size = dict(max_leaves=leaves, max_ratio_in_leaf=2)
        for most, steps in ((60, (5, 10, 20, 40, 60)), (200, (80, 100, 120, 150, 200))):
            if most == 200 and best[1:] != (60, size):
                break  # more trees are tried only where the last ones still helped
            m = NRGBooster.fit(Dataset(full[~out], num_bins=64), fixed | size | dict(num_trees=most), seed=0)
            for rounds in steps:
                loss = t.loss(_bins(m, full[out], column, t, rounds), t.code(train[out])).mean()
                if best is None or loss < best[0]:
                    best = loss, rounds, size
    print("NRGBoost size:", *best[1:])
    m = NRGBooster.fit(Dataset(full, num_bins=64), fixed | best[2] | dict(num_trees=best[1]), seed=0)
    for q in QUESTIONS:
        _, t, _, _, z, test = job(name, repeat, q)
        if q != "cells empty":
            yield q, t, _bins(m, ready(z), t.column, t), test
            continue
        # empty cells: ten starts from other rows, then five rounds of drawing each empty cell from the model itself
        rng = np.random.default_rng([repeat, 9])
        P = 0
        for _ in range(10):
            pool = {c: full[c].astype(object).to_numpy() for c in full}
            gaps = {c: np.flatnonzero(z[c].isna()) for c in z}
            d = {}
            for c in train.columns:
                v = z[c].astype(object).to_numpy().copy() if c in z else np.empty(len(z), object)
                at = gaps.get(c, np.arange(len(z)))
                v[at] = pool[c][rng.integers(0, len(full), len(at))]
                d[c] = v
            d = pd.DataFrame(d)
            d = ready(d)
            for _ in range(5):
                for c, at in [*gaps.items(), (t.column, np.arange(len(d)))]:
                    if len(at):
                        d = _redraw(m, d, c, at, rng, levels)
            P = P + _bins(m, d, t.column, t)
        yield q, t, P / 10, test


def _raw(m, d, column, rounds=None):
    j = m.transform.col_number(column)
    p = np.exp(m.booster.predict(m.transform(d), slice_dims=[j], stop=rounds, normalize=True))
    return p / p.sum(1, keepdims=True)


def _borders(m, column):
    """Borders of the model's bins, in the units of the table."""
    b = np.asarray(m.transform.transforms["num"][column], float)
    kind = m.transform.discretization_types
    if column in kind["discrete_numerical"] or column in kind["discrete_quantized"]:
        b = b - 0.5
    return b / 10 ** m.transform.fixed_point_digits.get(column, 0)


def _bins(m, d, column, t, rounds=None):
    p = _raw(m, d, column, rounds)
    if t.text:
        names = list(d[column].cat.categories)
        return p[:, [names.index(v) for v in t.values]]
    b = _borders(m, column)
    F = np.c_[np.zeros(len(p)), np.cumsum(p, 1)]
    return _by_cut(np.stack([_at(c, b, F) for c in t.cuts], 1))


def _at(c, b, F):
    i = int(np.clip(np.searchsorted(b, c, side="right") - 1, 0, len(b) - 2))
    w = np.clip((c - b[i]) / max(b[i + 1] - b[i], 1e-300), 0, 1)
    return F[:, i] + w * (F[:, i + 1] - F[:, i])


def _redraw(m, d, column, at, rng, levels):
    p = _raw(m, d.iloc[at], column)
    k = (np.cumsum(p, 1) < rng.random((len(at), 1))).sum(1).clip(0, p.shape[1] - 1)
    if column in levels:
        v = d[column].astype(object).to_numpy().copy()
        v[at] = np.array(levels[column], object)[k]
        d[column] = pd.Categorical(v, categories=levels[column])
    else:
        b = _borders(m, column)
        v = d[column].to_numpy(float).copy()
        kind = m.transform.discretization_types
        v[at] = (b[k] + b[k + 1]) / 2
        if column in kind["discrete_numerical"] or column in kind["discrete_quantized"]:
            unit = 10 ** m.transform.fixed_point_digits.get(column, 0)
            v[at] = np.ceil(b[k] * unit) / unit
        d[column] = v
    return d


def joint_normal(name, repeat):
    """One bell curve for the whole table after turning every number into its normal score (a Gaussian copula)."""
    from scipy import stats

    train, _ = split(name, repeat)
    numbers = [c for c in train if pd.api.types.is_numeric_dtype(train[c])]
    ladder = {c: np.sort(train[c].dropna().to_numpy()) for c in numbers}

    def score(c, v):
        a = ladder[c]
        u = (np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right") + 1) / 2 / (len(a) + 1)
        return np.where(np.isnan(v), np.nan, stats.norm.ppf(np.clip(u, 1e-4, 1 - 1e-4)))

    levels = {c: sorted(set(train[c].dropna())) for c in train if c not in numbers}

    def ready(d):
        cols = []
        for c in train.columns:
            if c in numbers:
                cols.append(score(c, d[c].to_numpy(float)) if c in d else np.full(len(d), np.nan))
            else:
                for v in levels[c][1:]:
                    cols.append(np.where(d[c].isna(), np.nan, (d[c] == v).astype(float)) if c in d else np.full(len(d), np.nan))
        return np.stack(cols, 1)

    names = [n for c in train.columns for n in ([c] if c in numbers else [(c, v) for v in levels[c][1:]])]
    A = pd.DataFrame(ready(train))
    mu, C = A.mean().to_numpy(), np.nan_to_num(A.cov().to_numpy())
    w, V = np.linalg.eigh(C)
    C = (V * np.maximum(w, 1e-6)) @ V.T
    for q in QUESTIONS:
        _, t, _, _, z, test = job(name, repeat, q)
        G = ready(z)
        mine = [i for i, n in enumerate(names) if n == t.column or (isinstance(n, tuple) and n[0] == t.column)]
        known = ~np.isnan(G)
        known[:, mine] = False
        P = np.empty((len(G), t.many))
        for pattern in np.unique(known, axis=0):
            rows, h = (known == pattern).all(1), np.flatnonzero(pattern)
            B = np.linalg.solve(C[np.ix_(h, h)], C[np.ix_(h, mine)]) if len(h) else np.zeros((0, len(mine)))
            m = mu[mine] + (G[rows][:, h] - mu[h]) @ B
            if t.text:
                m = np.clip(m, 0.001, 0.999)
                P[rows] = np.c_[np.clip(1 - m.sum(1), 0.001, 1), m]
            else:
                sd = np.sqrt(max(C[mine[0], mine[0]] - B[:, 0] @ C[h, mine[0]], 1e-6))
                a = ladder[t.column]
                edge = stats.norm.ppf(np.clip(np.searchsorted(a, t.cuts, "right") / len(a), 1e-4, 1 - 1e-4))
                P[rows] = _by_cut(stats.norm.cdf((edge - m) / sd))
        yield q, t, P, test


def run(method, name, repeat):
    makers = {"system": system, "tabpfn": tabpfn, "catboost": catboost, "nrgboost": nrgboost, "joint normal": joint_normal}
    make = makers.get(method) or (lambda a, b: _plain(a, b, method))
    STORE.mkdir(parents=True, exist_ok=True)
    out, rows = [], split(name, repeat, numbers=True)
    start = time.time()  # a method that builds one model per table spends that time before its first answer
    for q, t, P, test in make(name, repeat):
        out.append(
            pd.DataFrame(
                dict(
                    method=method,
                    table=name,
                    repeat=repeat,
                    question=q,
                    row=rows,
                    loss=t.loss(P, t.code(test)),
                    seconds=time.time() - start,
                )
            )
        )
        start = time.time()
    pd.concat(out).to_csv(STORE / f"{method}__{name}__{repeat}.csv.gz".replace(" ", "_"), index=False)


def read(store=STORE):
    """Averages, share of the possible gain, paired gaps with errors, and the four pass lines."""
    d = pd.concat([pd.read_csv(f) for f in sorted(Path(store).glob("*.csv.gz"))])
    jobs = d.groupby(["method", "table", "repeat"]).ngroups
    if jobs != len(METHODS) * len(TABLES) * REPEATS:
        raise SystemExit(f"{jobs} of {len(METHODS) * len(TABLES) * REPEATS} jobs are in. Averages over different rows would mislead.")
    wide = d.pivot(index=["table", "question", "repeat", "row"], columns="method", values="loss")[list(METHODS)]
    if wide.isna().any().any():
        raise SystemExit("some methods did not score some rows")
    each = wide.groupby(level=[0, 1, 2]).mean()
    mean = each.groupby(level=[0, 1]).mean().loc[[(t, q) for t in TABLES for q in QUESTIONS]]
    print("\nScore, lower is better")
    print(mean.round(4).to_string())
    print("average".ljust(13), mean.mean().round(4).to_dict())
    others = [m for m in METHODS if m not in ("system", "shares only")]
    best, who = mean[others].min(axis=1), mean[others].idxmin(axis=1)
    # the best rival is picked after the fact, on the same rows, which flatters it a little
    gain = mean[["system", *others]].rsub(mean["shares only"], axis=0)
    room = mean["shares only"] - best
    share = gain.div(room, axis=0)
    gaps = []
    for (t, q), g in wide.groupby(level=[0, 1]):
        for m in others:
            v = g["system"] - g[m]
            by = (v - v.mean()).groupby(level="row").sum()  # a row can be in the test set of more than one split
            splits = v.groupby(level="repeat").mean()
            gaps.append(
                dict(table=t, question=q, rival=m, gap=v.mean(), error=np.sqrt((by**2).sum()) / len(v), agree=splits.gt(0).nunique() == 1)
            )
    gaps = pd.DataFrame(gaps)
    # the error covers the luck of the test rows only, so a win or a loss must also show in all three splits
    gaps["verdict"] = np.select(
        [gaps.agree & (gaps.gap < -1.96 * gaps.error), gaps.agree & (gaps.gap > 1.96 * gaps.error)], ["win", "loss"], "tie"
    )
    count = (
        gaps.groupby(["rival", "verdict"]).size().unstack(fill_value=0).reindex(index=others, columns=["win", "tie", "loss"], fill_value=0)
    )
    print("\nThe system against each rival, 30 questions")
    print(count.to_string())
    known = room > 0.01  # little to gain where even the best rival cannot beat plain shares
    print("\nShare of the possible gain (plain shares = 0, best rival = 1)")
    print(share[known].groupby(level=1).mean().loc[lambda v: [q for q in QUESTIONS if q in v.index]].round(3).to_string())
    print("all".ljust(13), share[known].mean().round(3).to_dict(), f"({known.sum()} questions with something to gain)")
    print("left out:", {k: dict(gain[["system"]].assign(best=room).loc[k].round(4)) for k in known.index[~known]})
    pooled = gain.sum() / room.sum()
    print("all gains added up, all 30:", pooled.round(3).to_dict())
    print("\nThe system against the best rival, picked afterwards")
    behind = (mean["system"] / best - 1).map("{:+.1%}".format)
    print(pd.DataFrame(dict(best=who, behind=behind, share=share["system"].round(2))).to_string())
    either = mean[["catboost", "trees"]].min(axis=1)
    apart = (mean["system"] / either - 1).mean()
    lines = [
        ("4a runs on all ten", d[d.method == "system"].table.nunique() == len(TABLES), "see the README for the first try"),
        (
            "4b share of the possible gain 85% or more",
            share.loc[known, "system"].mean() >= 0.85,
            f"{share.loc[known, 'system'].mean():.1%}",
        ),
        (
            "   TabPFN is the best rival on",
            "",
            f"{(who == 'tabpfn').sum()} of 30, clearly ahead of the system on {count.loc['tabpfn', 'loss']}",
        ),
        (
            "4c better on average than NRGBoost and the joint normal",
            bool(mean["system"].mean() < min(mean["nrgboost"].mean(), mean["joint normal"].mean())),
            f"{mean['system'].mean():.4f} against {mean['nrgboost'].mean():.4f} and {mean['joint normal'].mean():.4f}",
        ),
        (
            "4d within 1% of the better of CatBoost and tuned trees",
            bool(apart <= 0.01),
            f"{apart:+.2%}, {(either - mean['system']).sum() / (mean['shares only'] - either).sum():+.1%} of their gain",
        ),
    ]
    print("\nPass lines")
    for name, passed, note in lines:
        print(name.ljust(60), str(passed).ljust(6), note)
    time_ = d.groupby(["method", "table", "repeat", "question"]).seconds.first().groupby(level=[0, 1, 2]).sum().groupby(level=0).median()
    print("\nmedian seconds per table, building and answering, on a shared machine:", time_.reindex(METHODS).round().astype(int).to_dict())
    return mean, gaps, share


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        mean, gaps, share = read()
        if len(sys.argv) > 2:
            mean.reset_index().to_csv(f"{sys.argv[2]}_scores.csv", index=False)
            gaps.to_csv(f"{sys.argv[2]}_gaps.csv", index=False)
