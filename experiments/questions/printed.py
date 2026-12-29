"""How much of the pile of t-statistics just above 1.96 is rounding, and how much is something else?

A paper prints a coefficient and a standard error. Counted in units of their last digit they are two whole
numbers, c and s, and a reader's t is c/s. With s = 2 the only value near 1.96 is 4/2 = 2.00, so every such
test lands above the line whatever the authors did. The number of ways to print each value is known exactly,
because it follows from the rule of rounding alone.

The model has three parts:
    chance of printing c, given s  =  sum over true t of  ways(c, s, t) * exp(-energy(t))
    ways(c, s, t)   share of the true standard errors that would print s for which this t prints c
    energy(t)       a smooth curve, plus a step at each significance line (the pull)

Statisticians know this as a composite link model (Thompson and Baker 1981; Eilers 2007).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

LINES = (1.645, 1.96, 2.576)  # the usual 10%, 5% and 1% lines
STEP = 0.005  # width of a bin of true t; every line sits on an edge
TOP = 12.0  # true t beyond this is one bin
EDGES = np.r_[np.arange(0, round(TOP / STEP) + 1) * STEP]
MIDDLE = (EDGES[1:] + EDGES[:-1]) / 2
WINDOW = (0.4, 5.0)  # printed t used in the fit
KNOTS = {3: (0.8, 1.8, 3.2), 5: (0.7, 1.2, 1.9, 2.8, 4.0), 8: (0.6, 0.9, 1.3, 1.7, 2.2, 2.8, 3.5, 4.4)}


# ---------------------------------------------------------------- the ways


def ways(c, s, r):
    """Ways to print (c, s) from every bin of true t. One row per printed pair, as a sparse matrix.

    r is the unit of the coefficient divided by the unit of the standard error, usually 1.
    A true standard error is taken to be equally likely anywhere in the room that prints as s.
    """
    c, s, r = (np.asarray(a, float) for a in (c, s, r))
    rows = []
    order = np.arange(len(c))
    for points, pick in ((61, s < 10), (21, (s >= 10) & (s < 100)), (5, s >= 100)):
        u = (np.arange(points) + 0.5) / points - 0.5
        for part in np.array_split(order[pick], max(1, pick.sum() // 400)):
            if not len(part):
                continue
            wide = s[part, None] + u  # possible true standard errors
            low = np.minimum(np.maximum(c[part, None] - 0.5, 0) * r[part, None] / wide, TOP)
            high = np.minimum((c[part, None] + 0.5) * r[part, None] / wide, TOP)
            first = max(int(low.min() / STEP) - 1, 0)
            final = min(int(high.max() / STEP) + 2, len(EDGES) - 1)
            e = EDGES[first : final + 1]
            inside = np.clip(e, low[:, :, None], high[:, :, None]).mean(1)
            M = sparse.csr_matrix(np.diff(inside, axis=1) / STEP)
            M.resize(len(part), final - first)
            pad = sparse.csr_matrix((len(part), first)), sparse.csr_matrix((len(part), len(MIDDLE) - final))
            rows.append((part, sparse.hstack([pad[0], M, pad[1]], format="csr")))
    back = np.argsort(np.concatenate([p for p, _ in rows]))
    return sparse.vstack([m for _, m in rows], format="csr")[back]


def in_window(c, s, r, window=WINDOW):
    t = c * r / s
    return (t > window[0] + 1e-9) & (t <= window[1] + 1e-9)


def all_ways(s, r, window=WINDOW):
    """Ways to print anything inside the window, given s: the sum of `ways` over every c that would be kept."""
    s, r = np.asarray(s, float), np.asarray(r, float)
    first, final = np.floor(window[0] * s / r + 1e-9) + 1, np.floor(window[1] * s / r + 1e-9)
    # neighbouring c share a border, so the sum is one long box from the first to the last
    n = len(MIDDLE)
    out = np.zeros((len(s), n))
    for i in range(len(s)):
        points = 61 if s[i] < 10 else 21 if s[i] < 100 else 5
        wide = s[i] + (np.arange(points) + 0.5) / points - 0.5
        low, high = (first[i] - 0.5) * r[i] / wide, (final[i] + 0.5) * r[i] / wide
        out[i] = np.diff(np.clip(EDGES, low[:, None], high[:, None]).mean(0)) / STEP
    return out


# ---------------------------------------------------------------- the energy


def curve(t, knots):
    """Natural cubic spline in t, without the constant (it cancels)."""
    k = np.r_[0.3, KNOTS[knots], 6.0]
    x = np.minimum(t, 8.0)
    d = lambda j: (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j])  # noqa: E731
    B = np.stack([x] + [d(j) - d(len(k) - 2) for j in range(len(k) - 2)], 1)
    return (B - B.mean(0)) / B.std(0)


def facts(knots=5, lines=LINES):
    """What the energy may depend on: a smooth curve and one step per line."""
    return np.c_[curve(MIDDLE, knots), MIDDLE[:, None] > np.array(lines)]


class Fit:
    """Prices of the facts, their covariance (rows of one article move together), and the curve."""

    def __init__(self, b, cov, F, loss, by_article):
        self.b, self.cov, self.F, self.loss = b, cov, F, loss
        self.by_article = by_article  # how far each article moves the prices

    def density(self, without=None):
        b = self.b.copy()
        if without is not None:
            b[without] = 0
        e = self.F @ b
        return np.exp(e - e.max())

    def step(self, j=-1):
        return float(self.b[j]), float(np.sqrt(self.cov[j, j]))

    def share_above(self, line, h=0.2):
        """Share of true t above a line, among those within h of it, with its standard error."""
        f = self.density()
        up, low = (MIDDLE > line) & (MIDDLE < line + h), (MIDDLE < line) & (MIDDLE > line - h)
        a, b = f[up].sum(), f[low].sum()
        p = a / (a + b)
        slope = p * (1 - p) * (f[up] @ self.F[up] / a - f[low] @ self.F[low] / b)
        return float(p), float(np.sqrt(slope @ self.cov @ slope))


def _moments(K, f, F):
    total = K @ f
    return total, (K @ (f[:, None] * F)) / total[:, None]


def fit(K, W, group, n, F, article, start=None, tol=1e-9, ridge=1e-6):
    """Most likely prices.

    K:       ways of each printed kind of row; W: ways to print anything, one row per kind of s
    group:   which row of W each printed kind belongs to
    n:       table of counts, printed kinds by article (sparse)
    """
    if (np.asarray(K.sum(1)).ravel() <= 0).any():
        raise ValueError("a printed row has no ways: check its digits")
    count = np.asarray(n.sum(1)).ravel()
    per = np.bincount(group, count, W.shape[0])
    b = np.zeros(F.shape[1]) if start is None else start.copy()
    pairs = np.stack([F[:, i] * F[:, j] for i in range(F.shape[1]) for j in range(i + 1)], 1)
    at = [(i, j) for i in range(F.shape[1]) for j in range(i + 1)]

    def value(b):
        e = F @ b
        f = np.exp(e - e.max())
        return count @ np.log(K @ f) - per @ np.log(W @ f) - ridge * b @ b / 2, f

    old, f = value(b)
    for _ in range(100):
        a, A = _moments(K, f, F)
        w, B = _moments(W, f, F)
        g = count @ A - per @ B - ridge * b
        weight = -(count / a) @ (K @ (f[:, None] * pairs)) + (per / w) @ (W @ (f[:, None] * pairs))
        H = np.empty((len(b), len(b)))
        for (i, j), v in zip(at, weight):
            H[i, j] = H[j, i] = v
        H += (A * count[:, None]).T @ A - (B * per[:, None]).T @ B + ridge * np.eye(len(b))
        try:
            move = np.linalg.solve(H, g)
            if move @ g <= 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            C = (B * per[:, None]).T @ B * 0 + np.eye(len(b)) * np.abs(np.diag(H)).max()
            move = np.linalg.solve(C, g)
        size = 1.0
        while size > 1e-6:
            new, f_new = value(b + size * move)
            if new >= old - 1e-10:
                break
            size /= 2
        b, f, gain, old = b + size * move, f_new, new - old, new
        if abs(gain) < tol * max(1, abs(old)) and np.abs(size * move).max() < 1e-4:
            break
    a, A = _moments(K, f, F)
    w, B = _moments(W, f, F)
    score = n.T @ (A - B[group])  # one row per article
    m = score.shape[0]
    bread = np.linalg.pinv(H)
    return Fit(b, bread @ (score.T @ score) @ bread * m / max(m - 1, 1), F, -old, score @ bread)


def compact(d, window=WINDOW):
    """Printed rows inside the window, grouped into different (c, s, r), with counts by article."""
    d = d[in_window(d.c, d.s, d.r, window)]
    kinds = d[["c", "s", "r"]].to_numpy(float).copy()
    huge = kinds[:, 1] > 1e6  # more than six digits: as good as exact, and safe for computer arithmetic
    kinds[huge] = np.c_[np.round(kinds[huge, 0] * kinds[huge, 2] / kinds[huge, 1] * 1e6), np.full((huge.sum(), 2), (1e6, 1.0))]
    kinds, which = np.unique(kinds, axis=0, return_inverse=True)
    which = np.ravel(which)
    article = pd.factorize(d.article)[0]
    n = sparse.csr_matrix((d["n"].to_numpy(float) if "n" in d else np.ones(len(d)), (which, article)))
    sizes, group = np.unique(kinds[:, 1:], axis=0, return_inverse=True)
    return kinds, sizes, np.ravel(group), n


def one_say(d, window=WINDOW):
    """Give every article the same total weight, however many tests it prints in the window."""
    d = d[in_window(d.c, d.s, d.r, window)]
    tests = d.article.map(d.article.value_counts()).to_numpy(float)
    return d.assign(n=len(d) / d.article.nunique() / tests)


CLASSES = (10, 37)  # rows with few, some and many digits may follow different smooth curves


def digit_class(s):
    return np.searchsorted(CLASSES, np.asarray(s, float), side="right")


def _facts(knots, lines, classes):
    """Facts for every bin of true t in every digit class: one curve, one set of steps, and a smooth tilt per class."""
    F = facts(knots, lines)
    t = curve(MIDDLE, 3)[:, :2]
    blocks = []
    for k in range(classes):
        tilt = np.zeros((len(F), 2 * (classes - 1)))
        if k:
            tilt[:, 2 * (k - 1) : 2 * k] = t
        blocks.append(np.c_[tilt, F])
    return np.vstack(blocks)


def _into_class(M, k, classes):
    """Place the ways of every row in the block of its digit class."""
    M = sparse.csr_matrix(M)
    n = M.shape[1]
    return sparse.csr_matrix((M.data, M.indices + n * np.repeat(k, np.diff(M.indptr)), M.indptr), (M.shape[0], n * classes))


class Reading:
    """What one method says about a line: the step, and the share of true t just above it."""

    def __init__(self, step, step_error, share, share_error, fit=None):
        self.step, self.step_error, self.share, self.share_error, self.fit = step, step_error, share, share_error, fit


def prepare(d, window=WINDOW, classes=3):
    """The ways of a table, which do not depend on the question. Reused for every line."""
    kinds, sizes, group, n = compact(d, window)
    k, g = digit_class(kinds[:, 1]) * (classes > 1), digit_class(sizes[:, 0]) * (classes > 1)
    K = _into_class(ways(*kinds.T), k, classes)
    W = _into_class(all_ways(*sizes.T, window), g, classes)
    return K, W, group, n, k, classes


def counting(ready, line, knots=5, h=0.2, extra=()):
    """The method. Every row is kept. `line` is asked about; the usual lines always have a step of their own."""
    K, W, group, n, k, classes = ready
    lines = [*[a for a in LINES if abs(a - line) > 0.05], *extra, line]
    F = _facts(knots, lines, classes)
    m = fit(K, W, group, n, F, None)
    f = np.exp(F @ m.b - (F @ m.b).max())
    # share of true t above the line: classes weigh in by their rows
    T = len(MIDDLE)
    per = np.bincount(k, np.asarray(n.sum(1)).ravel(), classes)
    up, low = (MIDDLE > line) & (MIDDLE < line + h), (MIDDLE < line) & (MIDDLE > line - h)
    a, da, b, db = 0.0, 0.0, 0.0, 0.0
    for c in range(classes):
        fc, Fc = f[c * T : (c + 1) * T], F[c * T : (c + 1) * T]
        inside = (MIDDLE > WINDOW[0]) & (MIDDLE < WINDOW[1])
        z = fc[inside].sum()
        dz = fc[inside] @ Fc[inside] / z
        for part, which in ((0, up), (1, low)):
            v = per[c] * fc[which].sum() / z
            dv = v * (fc[which] @ Fc[which] / fc[which].sum() - dz)
            if part == 0:
                a, da = a + v, da + dv
            else:
                b, db = b + v, db + dv
    p = a / (a + b)
    slope = p * (1 - p) * (da / a - db / b)
    return Reading(*m.step(), p, float(np.sqrt(slope @ m.cov @ slope)), m)


# ---------------------------------------------------------------- the published ways of undoing the rounding


def _uniform(c, s, r, rng):
    """Any unrounded pair that prints as (c, s) is taken to be equally likely."""
    return np.abs((c + rng.uniform(-0.5, 0.5, len(c))) * r / (s + rng.uniform(-0.5, 0.5, len(c))))


def from_t(t, article, line, knots=5, h=0.2, window=WINDOW, weight=None):
    """The same step model for t-values that are taken as exact, and the usual share just above the line."""
    keep = (t > window[0]) & (t <= window[1])
    weight = np.ones(keep.sum()) if weight is None else np.asarray(weight, float)[keep]
    t, article = t[keep], pd.factorize(article[keep])[0]
    at = np.minimum((t / STEP).astype(int), len(MIDDLE) - 1)
    bins, which = np.unique(at, return_inverse=True)
    n = sparse.csr_matrix((weight, (which, article)), (len(bins), article.max() + 1))
    K = sparse.csr_matrix((np.ones(len(bins)), (np.arange(len(bins)), bins)), (len(bins), len(MIDDLE)))
    W = sparse.csr_matrix(((MIDDLE > window[0]) & (MIDDLE < window[1])).astype(float)[None])
    m = fit(K, W, np.zeros(len(bins), int), n, facts(knots, [*[a for a in LINES if abs(a - line) > 0.05], line]), None)
    near = np.abs(t - line) <= h
    above = (t[near] > line).astype(float)
    v = weight[near]
    p = float(v @ above / v.sum())
    e = np.bincount(article[near], v * (above - p))
    return Reading(*m.step(), p, float(np.sqrt((e**2).sum()) / v.sum()), m)


def _median(readings):
    """Median of estimates and of errors over draws, as Kranz and Putz do."""
    return Reading(*(float(np.median([getattr(x, k) for x in readings])) for k in ("step", "step_error", "share", "share_error")))


def draws_of(method, d, rng, times=20):
    """Unrounded t-values drawn by a published method. Rows with a standard error of three digits or more are drawn evenly."""
    c, s, r = (d[k].to_numpy(float) for k in "csr")
    fine = s >= 100
    if method == "uniform":
        return [_uniform(c, s, r, rng) for _ in range(times)]
    pool = _uniform(c[fine], s[fine], r[fine], rng)
    if method == "zda":  # draw evenly, then keep a draw with a chance that follows the smoothed curve of the fine rows
        grid = np.arange(0, 12.001, 0.01)
        near = np.histogram(pool, np.r_[grid - 0.005, 12.006])[0].astype(float)
        bell = np.exp(-0.5 * (np.arange(-30, 31) * 0.01 / 0.05) ** 2)
        both = np.r_[near[1:31][::-1], near, np.zeros(30)]  # t has no sign, so the curve is mirrored at zero
        curve_ = np.convolve(both, bell, "valid")
        curve_ = np.maximum(curve_ / curve_.max(), 1e-4)
        out = []
        for _ in range(times):
            t = _uniform(c, s, r, rng)
            left = np.flatnonzero(~fine)
            for _ in range(200):
                left = left[rng.random(len(left)) > np.interp(t[left], grid, curve_, right=1e-4)]
                if not len(left):
                    break
                t[left] = _uniform(c[left], s[left], r[left], rng)
            out.append(t)
        return out
    if method == "dsr":  # take t of fine rows, round it with the digits of this row, keep those that print the same
        coarse = np.flatnonzero(~fine)
        kinds, which = np.unique(np.c_[c, s, r][coarse], axis=0, return_inverse=True)
        which = np.ravel(which)
        K = ways(*kinds.T)
        f = np.histogram(np.minimum(pool, TOP - 1e-9), EDGES)[0] + 1e-9
        P = K.multiply(f[None]).tocsr()
        total = np.cumsum(P.data)
        start = np.r_[0.0, total][P.indptr[:-1]]
        size = np.r_[0.0, total][P.indptr[1:]] - start
        out = []
        for _ in range(times):
            t = _uniform(c, s, r, rng)
            u = start[which] + rng.random(len(which)) * size[which]
            at = P.indices[np.clip(np.searchsorted(total, u), 0, len(total) - 1)]
            t[coarse] = np.where(size[which] > 0, (at + rng.random(len(at))) * STEP, t[coarse])
            out.append(t)
        return out
    raise ValueError(method)


def published(method, d, line, knots=5, rng=None, ready=None):
    """The answer of a published method about one line."""
    c, s, r, article = d.c.to_numpy(float), d.s.to_numpy(float), d.r.to_numpy(float), d.article.to_numpy()
    w = d["n"].to_numpy(float) if "n" in d else np.ones(len(d))
    if method == "no fix":
        return from_t(c * r / s, article, line, knots, weight=w)
    if method == "drop s<37":
        keep = s >= 37
        return from_t((c * r / s)[keep], article[keep], line, knots, weight=w[keep])
    if method == "smallest error":  # Faridani: the smallest standard error that would print the same
        return from_t(c * r / (s - 0.5), article, line, knots, weight=w)
    return _median([from_t(t, article, line, knots, weight=w) for t in ready])
