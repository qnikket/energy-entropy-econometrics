"""Ordinary methods that answer the same questions, and one score for everybody.

Every method returns the chance of being at or below each cut point. The score is minus the log of the
chance it gave to the slice that happened, so lower is better. All methods get the same 0.1% mixed in
evenly, so that no single surprise decides a comparison.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from system import build, fit_logit


def slices(y, most=20):
    """Cut points for scoring, fixed on training rows. Few values: one slice each. Pile-ups get their own.

    Neighbouring slices are merged until each holds at least 0.5% of the rows and five rows.
    """
    y = np.asarray(y, float)
    v, n = np.unique(y, return_counts=True)
    if len(v) <= most:
        cuts = (v[1:] + v[:-1]) / 2
    else:
        cuts = np.unique(np.quantile(y, np.arange(1, most) / most))
        gap = np.diff(v).min() / 2
        for at in v[n >= max(0.05 * len(y), 10)]:
            cuts = np.r_[cuts[np.abs(cuts - at) > gap / 10], at - gap, at + gap]
        cuts = np.unique(cuts)
        cuts = cuts[(cuts > v[0]) & (cuts < v[-1])]
    return merged(y, cuts)


def merged(y, cuts):
    """Merge neighbouring slices until each holds at least 0.5% of the rows and five rows."""
    while len(cuts) > 1:
        held = np.bincount(np.searchsorted(cuts, y), minlength=len(cuts) + 1)
        i = int(held.argmin())
        if held[i] >= max(5, 0.005 * len(y)):
            break
        left, right = held[i - 1] if i else np.inf, held[i + 1] if i < len(cuts) else np.inf
        cuts = np.delete(cuts, i - 1 if left < right else i)
    return cuts


def to_chances(F):
    P = np.diff(np.c_[np.zeros(len(F)), np.clip(F, 0, 1), np.ones(len(F))], axis=1)
    P = np.maximum(P, 0)
    P = P / P.sum(1, keepdims=True)
    return 0.999 * P + 0.001 / P.shape[1]


def score(F, y, cuts):
    k = np.searchsorted(cuts, np.asarray(y, float))
    return -np.log(to_chances(F)[np.arange(len(k)), k])


def matrix(train, test):
    """Plain inputs: numbers as they are, dummies for labels, a marker for empty cells."""
    both = pd.concat([train, test])
    text = [c for c in both if not pd.api.types.is_numeric_dtype(both[c])]
    for c in text:
        both[c] = both[c].astype(object).where(both[c].notna(), "(empty)")
    both = pd.get_dummies(both, columns=text, drop_first=True, dtype=float)
    for c in list(both):
        if both[c].isna().any():
            both[c + "_empty"] = both[c].isna().astype(float)
            both[c] = both[c].fillna(0)
    X = sm.add_constant(both.to_numpy(float), has_constant="add")
    return X[: len(train)], X[len(train) :]


def regression(X, y, Xq, cuts):
    """The usual regression with one bell curve around the line."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s = np.sqrt(((y - X @ b) ** 2).sum() / (len(y) - X.shape[1]))
    return stats.norm.cdf((cuts - (Xq @ b)[:, None]) / s), Xq @ b


def _held_out(X, y, fit):
    """Predictions for rows the fit did not see, in five parts."""
    fold = np.random.default_rng(0).permutation(len(y)) % 5
    out = np.empty(len(y))
    for f in range(5):
        out[fold == f] = fit(X[fold != f], y[fold != f], X[fold == f])
    return out


def _with_own_shape(m, e, cuts):
    """Chances from an average plus the smoothed shape of the held-out misses."""
    width = 0.9 * min(e.std(), np.subtract(*np.percentile(e, [75, 25])) / 1.34 or e.std()) * len(e) ** -0.2
    e = np.sort(e)[:: max(1, len(e) // 2000)]
    return np.stack([stats.norm.cdf((c - m[:, None] - e) / width).mean(1) for c in cuts], 1), m


def average_and_shape(fit, X, y, Xq, cuts, copies=1):
    """An average from any method, with the shape of its held-out misses around it.

    Returns the chances of being at or below each cut, for the rows asked and for a held-out fifth (fold 0, the same
    rows that `tuned_trees` holds out). With stacked copies, all copies of a row share a fold, and only the misses of
    the emptied copies count, because those are the rows to come.
    """
    n = len(y) // copies
    fold = np.tile(np.random.default_rng(0).permutation(n) % 5, copies)
    m = np.empty(len(y))
    for f in range(5):
        m[fold == f] = fit(X[fold != f], y[fold != f], X[fold == f])
    e, alike = y - m, np.arange(len(y)) >= (n if copies > 1 else 0)
    held_out = _with_own_shape(m[fold == 0], e[alike & (fold != 0)], cuts)[0]
    return _with_own_shape(fit(X, y, Xq), e[alike], cuts)[0], held_out


def free_shape(X, y, Xq, cuts):
    """The usual regression, with the shape of the misses taken from the data instead of a bell curve."""
    line = lambda a, b, c: c @ np.linalg.lstsq(a, b, rcond=None)[0]  # noqa: E731
    return _with_own_shape(line(X, y, Xq), y - _held_out(X, y, line), cuts)


def boosted_average(X, y, Xq, cuts):
    """Boosted trees for the average, with the shape of their held-out misses around it."""
    small = dict(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=max(5, min(20, len(y) // 20)), random_state=0)
    small |= dict(early_stopping=True) if len(y) >= 1000 else dict(early_stopping=False, max_iter=60)
    tree = lambda a, b, c: HistGradientBoostingRegressor(**small).fit(a[:, 1:], b).predict(c[:, 1:])  # noqa: E731
    return _with_own_shape(tree(X, y, Xq), y - _held_out(X, y, tree), cuts)


def changing_width(X, y, Xq, cuts):
    """The same regression with a spread that depends on the inputs (weighted, as in the textbook)."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(3):
        u = np.log(np.maximum((y - X @ b) ** 2, 1e-10 * y.var()))
        g = np.linalg.lstsq(X, u, rcond=None)[0]
        w = np.exp(-(X @ g) / 2)
        b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    scale = np.sqrt(((y - X @ b) ** 2 * w**2).mean())
    s = scale * np.exp(np.clip(Xq @ g, (X @ g).min(), (X @ g).max()) / 2)
    return stats.norm.cdf((cuts - (Xq @ b)[:, None]) / s[:, None]), Xq @ b


def distribution_regression(X, y, Xq, cuts):
    """One logit for every cut point, then sorted so that the chances rise (Chernozhukov and others 2013)."""
    sd = X[:, 1:].std(0)
    sd[sd == 0] = 1
    Z, Zq = np.c_[X[:, :1], (X[:, 1:] - X[:, 1:].mean(0)) / sd], np.c_[Xq[:, :1], (Xq[:, 1:] - X[:, 1:].mean(0)) / sd]
    F = np.empty((len(Xq), len(cuts)))
    for j, c in enumerate(cuts):
        k = (y <= c).astype(int)
        F[:, j] = 1 / (1 + np.exp(-Zq @ fit_logit(Z, k, 2, 1.0)[:, 0])) if 0 < k.sum() < len(k) else k.mean()
    return np.sort(F, 1), None


def bent(X, Xq):
    """Add bends at the quarters of every input with more than ten values."""
    numbers = [j for j in range(1, X.shape[1]) if len(np.unique(X[:, j])) > 10]
    knots = [(j, at) for j in numbers for at in np.unique(np.quantile(X[:, j], (0.25, 0.5, 0.75)))]
    return tuple(np.hstack([A] + [np.maximum(A[:, [j]] - at, 0) for j, at in knots]) for A in (X, Xq))


def bent_distribution_regression(X, y, Xq, cuts):
    """One logit for every cut point, with bends."""
    return distribution_regression(*(lambda a: (a[0], y, a[1]))(bent(X, Xq)), cuts)


def tuned_trees(X, y, Xq, cuts, copies=1):
    """Boosted trees on the slices. Size, speed and number of rounds are chosen on held-out training rows.

    When the rows are stacked in several copies, all copies of a row stay on the same side of the split.
    Returns the chances of being at or below each cut, for the rows asked and for the held-out fifth.
    """
    k = np.searchsorted(cuts, y)
    fold = np.tile(np.random.default_rng(0).permutation(len(y) // copies) % 5 == 0, copies)
    best, low = None, np.inf
    for leaves in (4, 8, 16, 31):
        for leaf in (20, 80):
            m = HistGradientBoostingClassifier(
                learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=leaf, max_iter=200, early_stopping=False
            )
            m.fit(X[~fold, 1:], k[~fold])
            at = np.minimum(np.searchsorted(m.classes_, k[fold]), len(m.classes_) - 1)
            for rounds, P in enumerate(m.staged_predict_proba(X[fold, 1:]), 1):
                loss = -np.log(np.maximum(P[np.arange(len(at)), at], 1e-4)).mean()
                if loss < low:
                    low, best = loss, dict(max_leaf_nodes=leaves, min_samples_leaf=leaf, max_iter=rounds)
                    held_out = np.zeros((len(at), len(cuts) + 1))
                    held_out[:, m.classes_] = P
    m = HistGradientBoostingClassifier(learning_rate=0.05, early_stopping=False, **best).fit(X[:, 1:], k)
    P = np.zeros((len(Xq), len(cuts) + 1))
    P[:, m.classes_] = m.predict_proba(Xq[:, 1:])
    return np.cumsum(P, 1)[:, :-1], np.cumsum(held_out, 1)[:, :-1]


def tuned_average(X, y, Xq, cuts, copies=1):
    """Boosted trees for the average, tuned on the same held-out fifth, with the shape of their held-out misses."""
    fold = np.tile(np.random.default_rng(0).permutation(len(y) // copies) % 5 == 0, copies)
    best, low = None, np.inf
    for leaves in (4, 8, 16, 31):
        for leaf in (20, 80):
            size = dict(learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=leaf, early_stopping=False)
            m = HistGradientBoostingRegressor(max_iter=200, **size).fit(X[~fold, 1:], y[~fold])
            for rounds, v in enumerate(m.staged_predict(X[fold, 1:]), 1):
                loss = ((y[fold] - v) ** 2).mean()
                if loss < low:
                    low, best = loss, size | dict(max_iter=rounds)
    fit = lambda a, b, c: HistGradientBoostingRegressor(**best).fit(a[:, 1:], b).predict(c[:, 1:])  # noqa: E731
    return average_and_shape(fit, X, y, Xq, cuts, copies)


def boosting(X, y, Xq, cuts):
    """Boosted trees on the slices, and a second set for the average."""
    k = np.searchsorted(cuts, y)
    small = dict(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=max(5, min(20, len(y) // 20)), random_state=0)
    small |= dict(early_stopping=True) if len(y) >= 1000 else dict(early_stopping=False, max_iter=60)
    m = HistGradientBoostingClassifier(**small).fit(X[:, 1:], k)
    P = np.zeros((len(Xq), len(cuts) + 1))
    P[:, m.classes_] = m.predict_proba(Xq[:, 1:])
    return np.cumsum(P, 1)[:, :-1], HistGradientBoostingRegressor(**small).fit(X[:, 1:], y).predict(Xq[:, 1:])


def states(train, y, test, cuts, name="y", **options):
    """The states system. `train` and `test` hold the raw inputs as a table."""
    s = build(train.assign(**{name: np.asarray(y)}), last=name, only_last=True, **options)
    frame = {c: test[c].to_numpy() for c in test}
    s._rows = len(test)
    X, earlier = s._inputs(name, frame)
    m = s.models[name]
    if s.columns[name].kind == "number":
        return m.cdf(cuts, X), m.mean(X), s
    P = m.chances(X, s._place(frame, earlier))
    v = np.array(s.columns[name].levels, float)
    order = np.argsort(v)
    F = np.stack([P[:, v <= c].sum(1) for c in cuts], 1)
    return F, P[:, order] @ v[order], s
