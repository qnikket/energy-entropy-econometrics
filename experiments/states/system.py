"""One system built from a table: save it, delete the table, and ask it questions.

The energy of a row is added up one column at a time. Each column's cost depends on the columns
before it, through single and pair terms. The sum over what could happen in that column is exact, so
the chances always add to one, and every question is answered from the same energy.

Numbers start from the cheapest energy that could work: one straight valley of equal width, which is
ordinary regression. Bends, uneven widths and extra valleys are added only when held-out rows ask for
them. Two things follow fixed rules instead: a value that holds 5% of the rows and is three times as common as
the values next to it is a state of its own, and a very skewed positive number is read in logs.

An empty cell can mean something. Where a column has gaps, being empty is one more state, with its own cost.
"""

import json
import warnings

import numpy as np
import pandas as pd
from counting import split, wells
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

RIDGES = (1000.0, 100.0, 10.0, 1.0, 0.1)  # tried from the simplest to the freest
FEW = 40  # a number with at most this many different values is treated as steps
FREE = 20  # with more steps than this, every step having a cost of its own is not tried
PILE = 0.05  # a value holding this share of the rows, and three times as common as its neighbours, is a state of its own
KNOTS = {"bends": (0.25, 0.5, 0.75), "curves": (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95)}  # where a line may bend
CELLS = 20_000_000  # no array of inputs is made larger than this: bigger ones are made in blocks of rows


# ---------------------------------------------------------------- small solvers


def _softmax(A):
    A = A - A.max(1, keepdims=True)
    P = np.exp(A)
    return P / P.sum(1, keepdims=True)


def fit_line(X, y, ridge=0.0):
    """Least squares, with an optional pull of every slope toward zero. Column 0 is the constant."""
    A = X.T @ X
    A[np.diag_indices_from(A)] += ridge * (np.arange(len(A)) > 0) + 1e-10 * np.trace(A) / len(A) * (ridge > 0)
    return np.linalg.solve(A, X.T @ y) if ridge else np.linalg.lstsq(X, y, rcond=None)[0]


def fit_logit(X, k, K, ridge=0.0, start=None, rough=False):
    """Chance of each of K states, proportional to exp(-cost), with cost linear in X. State 0 costs nothing.

    The inputs are rotated first so that they no longer overlap. The answer is the same and comes much faster.
    `rough` stops early. It is used while comparing settings on held-out rows, never for the final fit.
    """
    n, p = X.shape
    if np.isinf(ridge):  # the inputs do not matter: plain shares
        B = np.zeros((p, K - 1))
        share = np.bincount(k, minlength=K) + 0.0
        share += 0.5 * (share == 0).any()
        B[0] = np.log(share[1:] / share[0])
        return B
    A = X.T @ X / n
    A[np.diag_indices_from(A)] += 1e-9 * np.trace(A) / p
    turn = np.linalg.inv(np.linalg.cholesky(A)).T  # columns of X @ turn are uncorrelated with size one
    Z = X @ turn
    Y = np.zeros((n, K))
    Y[np.arange(n), k] = 1
    target = Z.T @ Y[:, 1:] / n
    keep = turn[1:]  # slopes in the original inputs, without the constant

    def loss(g):
        G = g.reshape(p, K - 1)
        P = np.empty((n, K))
        P[:, 0] = 0
        P[:, 1:] = Z @ G
        P -= P.max(1, keepdims=True)
        np.exp(P, out=P)
        total = P.sum(1)
        P /= total[:, None]
        value = -np.log(np.maximum(P[np.arange(n), k], 1e-300)).mean()
        D = Z.T @ P[:, 1:] / n - target
        if ridge:  # the penalty does not depend on which state is called state 0
            B = keep @ G
            C = B - B.sum(1, keepdims=True) / K
            value += ridge / (2 * n) * (B * C).sum()
            D += ridge / n * keep.T @ C
        return value, D.ravel()

    first = np.zeros(p * (K - 1)) if start is None else np.linalg.solve(turn, start).ravel()
    how = dict(maxiter=60, ftol=1e-7, gtol=1e-5) if rough else dict(maxiter=1000, ftol=1e-14, gtol=1e-8)
    B = turn @ minimize(loss, first, jac=True, method="L-BFGS-B", options=how).x.reshape(p, K - 1)
    if B.size <= 60 and not ridge:  # polish to full accuracy
        for _ in range(30):
            g = X.T @ (chances(X, B) - Y)[:, 1:]
            step = np.linalg.lstsq(curvature(X, B, 0.0), g.ravel(), rcond=None)[0]
            B = B - step.reshape(B.shape)
            if np.abs(step).max() < 1e-11:
                break
    return B


def curvature(X, B, ridge):
    """Second derivative of the summed loss in `fit_logit`."""
    p, m = B.shape
    P = _softmax(np.c_[np.zeros(len(X)), X @ B])[:, 1:]
    H = np.empty((p, m, p, m))
    for a in range(m):
        for c in range(a, m):
            block = X.T @ (X * (P[:, a] * ((a == c) - P[:, c]))[:, None])
            H[:, a, :, c] = H[:, c, :, a] = block
    if ridge:
        i = np.arange(1, p)
        C = np.eye(m) - 1 / (m + 1)
        H[i, :, i, :] += ridge * C
    return H.reshape(p * m, p * m)


def chances(X, B):
    return _softmax(np.c_[np.zeros(len(X)), X @ B])


def _blocks(rows, width):
    size = max(1, CELLS // max(1, width))
    return [slice(i, i + size) for i in range(0, rows, size)]


class _Rows:
    """Inputs that are too big to hold: each block of rows is made when it is needed, and then dropped."""

    def __init__(self, make, rows, width):
        self.make, self.rows, self.width = make, rows, width

    def __len__(self):
        return self.rows

    def __matmul__(self, B):
        return np.concatenate([self.make(part) @ B for part in _blocks(self.rows, self.width)])


# ---------------------------------------------------------------- columns


def _text(v):
    return v.dtype == bool or not pd.api.types.is_numeric_dtype(v)


class Column:
    """How one column of the table is read: labels, steps (a few values in order) or numbers."""

    def __init__(self, name, values, plain=False):
        self.name = name
        v = pd.Series(values)
        self.has_gaps = bool(v.isna().any())
        whole = v.dropna()
        self.text = bool(_text(whole.infer_objects()))
        self.log = False
        if self.text:
            counts = whole.astype(str).value_counts()
            self.kind = "label"
            self.levels = list(counts.index[counts >= 5]) or list(counts.index)
            if len(self.levels) < len(counts):
                self.levels.append("(rare)")
            return
        x = whole.to_numpy(float)
        different = np.unique(x)
        few = len(different) <= (2 if plain else min(FEW, max(len(x) / 5, 2)))
        self.kind = "label" if len(different) == 2 else "steps" if few else "number"
        if self.kind != "number":
            self.levels = [float(d) for d in different]
        elif not plain and x.min() > 0:
            self.log = bool(stats.skew(x) > 1 and abs(stats.skew(np.log(x))) < abs(stats.skew(x)) / 2)
        t = np.log(x) if self.log else x
        self.centre, self.spread = float(t.mean()), float(t.std())
        self.knots = {k: [float(q) for q in np.unique(np.quantile(t, at))] for k, at in KNOTS.items()}
        # the ends are averages of five rows, so that the file does not show the largest and smallest value
        x = np.sort(x)
        few = min(5, len(x))
        self.quantiles = np.clip(np.quantile(x, np.linspace(0, 1, 101)), x[:few].mean(), x[-few:].mean())
        reach = 3 * x.std()
        first, final = self.quantiles[[0, -1]]
        self.low, self.high = float(first * 0.2 if self.log else first - reach), float(final * 5 if self.log else final + reach)

    def find(self, value):
        """Position of a named value in `levels`. Numbers are compared as numbers. Raises when there is none."""
        if self.text:
            if str(value) in self.levels:
                return self.levels.index(str(value))
        else:
            try:
                near = np.flatnonzero(np.isclose(self.levels, float(value), rtol=1e-9, atol=1e-12))
            except (TypeError, ValueError):
                near = []
            if len(near):
                return int(near[0])
        raise ValueError(f"{value!r} is not a value of {self.name}; it has {self.levels[:12]}")

    def codes(self, values):
        """Position in `levels`, -1 when missing or never seen. Rare labels share one level, steps go to the nearest."""
        v = pd.Series(values)
        gap = v.isna().to_numpy()
        if self.text:
            spot = {name: i for i, name in enumerate(self.levels)}
            which, seen = pd.factorize(np.asarray(v, dtype=object))  # each different label is looked up once
            out = np.array([*(spot.get(str(u), spot.get("(rare)", -1)) for u in seen), -1], int)[which]
        else:
            L = np.array(self.levels)
            x = np.where(gap, L[0], pd.to_numeric(v, errors="coerce").to_numpy(float))
            out = np.abs(x[:, None] - L).argmin(1)
        return np.where(gap, -1, out)

    def scale(self, values):
        """Numbers on the scale used inside the energy."""
        x = pd.Series(values).to_numpy(float)
        return np.log(np.maximum(x, self.low)) if self.log else x

    def features(self, values, bends=None):
        """Inputs for the columns that come later. Missing cells get their own marker."""
        if self.kind == "label":
            k = self.codes(values)
            F = (k[:, None] == np.arange(1, len(self.levels))).astype(float)
            gap = k == -1
        else:
            t = self.scale(values)
            gap = np.isnan(t)
            spread = self.spread or 1.0
            parts = [np.where(gap, 0.0, (t - self.centre) / spread)]
            if bends:
                parts += [np.where(gap, 0.0, np.maximum(t - q, 0) / spread) for q in self.knots[bends]]
            F = np.stack(parts, 1)
        return np.c_[F, gap.astype(float)] if self.has_gaps else F


# ---------------------------------------------------------------- the cost of one column, given earlier ones


class _Fitted:
    """What labels and numbers share: resamples in which another richness of the inputs won."""

    swap, others = (), ()

    def _other(self, draw):
        """The richness and costs of a resample, when they are not those of the chosen model."""
        if draw is None or not len(self.swap) or self.swap[draw] == 0:
            return None
        rich, own = self.others[self.swap[draw] - 1]
        at = int((self.swap[:draw] == self.swap[draw]).sum())
        return rich, {name: v[at] for name, v in own.items()}

    def terms(self, draw=None):
        """Richness of the inputs, for each part of the model."""
        other = self._other(draw)
        return self.rich if other is None else [other[0], *self.rich[1:]]

    def _get(self, name, draw):
        if draw is None:
            return getattr(self, name)
        other = self._other(draw)
        return other[1][name] if other and name in other[1] else getattr(self, name + "_draws")[draw]


class Steps(_Fitted):
    """Cost of a column with a few possible values: labels or steps.

    chance = (visits here + a * chance from the energy) / (all visits here + a)

    `here` means rows with exactly the same earlier columns. The more often a place was visited, the
    more its own visits count. `a` is chosen on held-out rows, and is infinite when visits do not help.
    """

    def __init__(self, column, **parts):
        self.column = column
        self.__dict__.update(parts)

    def chances(self, X, place=None, draw=None):
        P = chances(X[0], self._get("B", draw))
        if np.isfinite(self.a) and place is not None:
            spot = np.minimum(np.searchsorted(self.places, place), len(self.places) - 1)
            known = self.places[spot] == place
            n = self.visits if draw is None else np.random.default_rng(draw).gamma(np.maximum(self.visits, 1e-9))
            here = np.where(known[:, None], n[spot], 0.0)
            P = (here + self.a * P) / (here.sum(1, keepdims=True) + self.a)
        return P


class Valley(_Fitted):
    """Cost of a number: a straight valley, plus whatever the straight valley misses.

    line:   where the bottom of the valley is.
    base:   the shape of the valley, one curve for every row.
    ratio:  how the shape changes with the inputs, in cells of the residual.
    piles:  single values where many rows sit, each a state of its own.
    """

    GRID = np.linspace(-12, 12, 2401)

    def __init__(self, column, **parts):
        self.column = column
        self.__dict__.update(parts)

    def _parts(self, X, draw):
        pick = lambda name: self._get(name, draw)  # noqa: E731
        line = X[0] @ pick("b")
        ratio = chances(X[1], pick("R")) if len(self.edges) else np.ones((len(line), 1))
        pile = chances(X[2], pick("P")) if len(self.piles) else np.ones((len(line), 1))
        return line, pick("s"), ratio, pile

    def cdf(self, points, X, draw=None, made=None):
        """Chance of being at or below each point, one row per case. `points` may be (m,) or (rows, m)."""
        line, scale, ratio, pile = made or self._parts(X, draw)
        points = np.atleast_2d(np.asarray(points, float))
        parts = _blocks(len(line), points.shape[1])
        if len(parts) < 2:
            return self._cdf(points, line, scale, ratio, pile)
        return np.concatenate([self._cdf(points if len(points) == 1 else points[i], line[i], scale, ratio[i], pile[i]) for i in parts])

    def _cdf(self, points, line, scale, ratio, pile):
        t = self.column.scale(points.ravel()).reshape(points.shape)
        t = np.where(points <= 0, -np.inf, t) if self.column.log else t
        r = (t - line[:, None]) / scale
        F = np.interp(r, self.GRID, self.base_cdf, 0, 1)
        if len(self.edges):
            cut = np.r_[0.0, np.interp(self.edges, self.GRID, self.base_cdf), 1.0]
            size = np.diff(cut)
            density = ratio / size
            before = np.c_[np.zeros(len(line)), np.cumsum(ratio, 1)[:, :-1]]
            k = np.searchsorted(self.edges, r, side="left")
            row = np.arange(len(line))[:, None]
            F = before[row, k] + (F - cut[k]) * density[row, k]
        F = pile[:, :1] * F
        for i, at in enumerate(self.piles):
            F = F + pile[:, i + 1 : i + 2] * (points >= at - 1e-9 * max(1.0, abs(at)))
        return np.clip(F, 0, 1)

    def chances(self, X, place=None, draw=None):
        """Chance of every step, for a column with a few ordered values: the share of the valley nearest to it."""
        L = np.array(self.column.levels)
        F = self.cdf((L[1:] + L[:-1]) / 2, X, draw)
        return np.maximum(np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1), 0)

    def log_density(self, y, X, draw=None):
        """Log chance of the value itself: a density for ordinary values, a chance for a pile."""
        line, scale, ratio, pile = self._parts(X, draw)
        y = np.asarray(y, float)
        t = self.column.scale(y)
        r = (t - line) / scale
        f = np.log(np.maximum(np.interp(r, self.GRID, self.base, 1e-12, 1e-12), 1e-12)) - np.log(scale) - (t if self.column.log else 0)
        if len(self.edges):
            size = np.diff(np.r_[0.0, np.interp(self.edges, self.GRID, self.base_cdf), 1.0])
            k = np.searchsorted(self.edges, r, side="left")
            f = f + np.log(ratio[np.arange(len(r)), k] / size[k])
        f = f + np.log(pile[:, 0])
        for i, at in enumerate(self.piles):
            f = np.where(np.isclose(y, at, rtol=1e-9), np.log(pile[:, i + 1]), f)
        return f

    def mean(self, X, draw=None):
        """Average outcome. Under a plain line this is the regression prediction."""
        line, scale, ratio, pile = self._parts(X, draw)
        mid = self.GRID
        mass = np.gradient(self.base_cdf)
        mass = mass / mass.sum()
        if self.column.log or len(self.edges):
            parts = _blocks(len(line), len(mid))
            inner = np.concatenate([self._inner(line[i], scale, ratio[i], mid, mass) for i in parts])
        else:
            inner = line + scale * (mass @ mid)
        return pile[:, 0] * inner + pile[:, 1:] @ np.asarray(self.piles, float)

    def _inner(self, line, scale, ratio, mid, mass):
        """Average of the values that are not in a pile."""
        W = np.broadcast_to(mass, (len(line), len(mid)))
        if len(self.edges):
            k = np.searchsorted(self.edges, mid, side="left")
            size = np.bincount(k, mass, ratio.shape[1])
            W = ratio[:, k] / size[k] * mass
        value = line[:, None] + scale * mid
        return (W * np.exp(np.minimum(value, 700))).sum(1) if self.column.log else (W * value).sum(1)

    def quantile(self, u, X, draw=None):
        """The value below which a share u of the chance lies, one per row."""
        made = self._parts(X, draw)
        line, scale, _, _ = made
        back = np.exp if self.column.log else np.asarray
        low, high = np.full(len(line), -12.0), np.full(len(line), 12.0)
        for _ in range(42):
            middle = (low + high) / 2
            below = self.cdf(back(line + scale * middle)[:, None], X, draw, made)[:, 0] < u
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        y = back(line + scale * high)
        for at in self.piles:
            y = np.where(np.isclose(y, at, rtol=1e-6, atol=1e-6 * self.column.spread), at, y)
        return y

    def draw_values(self, X, rng, draw=None):
        """One made-up value per row."""
        line, scale, ratio, pile = self._parts(X, draw)
        n = len(line)
        u, cell, which = rng.uniform(size=n), rng.uniform(size=n), rng.uniform(size=n)
        if len(self.edges):
            cut = np.r_[0.0, np.interp(self.edges, self.GRID, self.base_cdf), 1.0]
            k = np.minimum((np.cumsum(ratio, 1) < cell[:, None]).sum(1), ratio.shape[1] - 1)
            u = cut[k] + u * (cut[k + 1] - cut[k])
        t = line + scale * np.interp(u, self.base_cdf, self.GRID)
        y = np.exp(t) if self.column.log else t
        k = np.minimum((np.cumsum(pile, 1) < which[:, None]).sum(1), pile.shape[1] - 1)
        return np.where(k > 0, np.r_[0.0, self.piles][k], y)


# ---------------------------------------------------------------- answers


class Answer:
    """Chances for one column, one row per case, given that its cell is not empty.

    values: possible values (labels, steps, or the middle row of each slice of a number).
    edges:  slice borders for a number, otherwise None.
    empty:  chance that the cell is empty, when the column had gaps.
    """

    def __init__(self, column, P, values, edges=None, average=None, empty=None):
        self.column, self.P, self.values, self.edges = column, P, values, edges
        self._average, self.empty = average, np.zeros(len(P)) if empty is None else empty

    def mean(self):
        return self._average if self._average is not None else self.P @ np.asarray(self.values, float)

    def chance(self, state):
        """Chance of a state: a (low, high] range, a value, or a list of values."""
        if isinstance(state, tuple) and self.edges is None:
            low, high = state
            v = np.asarray(self.values, float)
            return self.P[:, (v > low) & (v <= high)].sum(1)
        if isinstance(state, tuple):
            F = np.c_[np.zeros(len(self.P)), np.cumsum(self.P, 1)]
            spot = np.interp(np.clip(state, self.edges[0], self.edges[-1]), self.edges, np.arange(len(self.edges)))
            at = lambda x: F[:, int(x)] + (x - int(x)) * (F[:, min(int(x) + 1, F.shape[1] - 1)] - F[:, int(x)])  # noqa: E731
            return at(spot[1]) - at(spot[0])
        wanted = _as_list(state)
        if self.edges is None:
            return self.P[:, sorted({self.column.find(w) for w in wanted})].sum(1)
        return self.P[:, sorted({_pile(self.column, self.piles, w)[1] for w in wanted})].sum(1)

    @property
    def piles(self):
        """Values of a number that hold a slice of their own: {value: slice}."""
        width = np.diff(self.edges)
        return {float(self.edges[i + 1]): i for i in np.flatnonzero(width <= 2e-7 * np.maximum(1, np.abs(self.edges[1:])))}


def _as_list(want):
    return list(want) if isinstance(want, (list, set, np.ndarray)) else [want]


def _pile(column, piles, value):
    for at, i in piles.items():
        if np.isclose(at, float(value), rtol=1e-6):
            return at, i
    raise ValueError(f"{column.name} is a number and {value!r} holds no pile of rows; ask for a range (low, high]")


def inside(frame, state):
    """Which rows are in a big state. A state is {column: (low, high] or value or list of values}."""
    ok = np.ones(len(frame), bool)
    for name, want in state.items():
        v = pd.Series(np.asarray(frame[name]))
        if isinstance(want, tuple):
            ok &= ((v > want[0]) & (v <= want[1])).to_numpy()
        elif _text(v.dropna().infer_objects()):
            ok &= v.astype(str).isin([str(w) for w in _as_list(want)]).to_numpy() & v.notna().to_numpy()
        else:
            x = pd.to_numeric(v).to_numpy(float)
            ok &= np.any([np.isclose(x, float(w), rtol=1e-9, atol=1e-12) for w in _as_list(want)], axis=0)
    return ok


def room(cells):
    """How many small states are in use: exp(entropy of the visits), corrected for unseen ones (Chao and Shen 2003)."""
    n = np.unique(cells, return_counts=True)[1].astype(float)
    N = n.sum()
    if N == 0:
        return 0.0
    cover = 1 - min((n == 1).sum(), N - 1) / N
    p = cover * n / N
    return float(np.exp(-(p * np.log(p) / (1 - (1 - p) ** N)).sum()))


def _miss(again, value):
    """Typical distance of the resamples from the reported answer."""
    return float(np.sqrt(((np.asarray(again) - value) ** 2).sum() / (len(again) - 1))) if len(again) > 1 else np.nan


def _pick(P, u):
    """Which column of P each row falls in, for even random numbers u."""
    total = np.maximum(P.sum(1), 1e-300)
    return np.minimum((np.cumsum(P, 1) < (u * total)[:, None]).sum(1), P.shape[1] - 1)


# ---------------------------------------------------------------- the system


class _Same:
    """Random numbers that repeat for every case, so that equal questions get equal answers."""

    def __init__(self, seed, block):
        self.rng, self.block = np.random.default_rng(seed), block

    def uniform(self, size):
        return np.tile(self.rng.uniform(size=self.block), size // self.block)


class System:
    """The saved object. Use `build` to make one and `load` to read one back.

    models: the cost of each column given the earlier ones.
    gaps:   for a column that has empty cells, the cost of being empty.
    """

    # ---- inputs for one column

    def _earlier(self, name):
        """The columns before this one in the energy, listed in the order of the table."""
        before = self.order[: self.order.index(name)]
        return [c for c in self.names if c in before]

    def _design(self, frame, names, rich):
        """Constant, then the earlier columns, with bends if asked, then products of pairs if asked."""
        n = len(next(iter(frame.values()))) if frame else self._rows
        base, _, pairs = rich.partition("+")
        parts = [np.ones((n, 1))]
        if base == "level":
            return parts[0]
        parts += [self.columns[c].features(frame[c], base if base in KNOTS else None) for c in names]
        if pairs:
            plain = [self.columns[c].features(frame[c]) for c in names]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    parts.append((plain[i][:, :, None] * plain[j][:, None, :]).reshape(n, -1))
        return np.hstack(parts)

    def _place(self, frame, names):
        """One number for each combination of earlier columns, or None when one of them is a number."""
        code = np.zeros(len(next(iter(frame.values()))) if names else self._rows, np.int64)
        for c in names:
            if self.columns[c].kind == "number":
                return None
            code = code * (len(self.columns[c].levels) + 1) + self.columns[c].codes(frame[c]) + 1
        return code

    def _inputs(self, name, frame, model=None, draw=None):
        m = model or self.models[name]
        rich = m.terms(draw)
        earlier = self._earlier(name)
        made = {r: self._make(frame, earlier, r) for r in dict.fromkeys(rich)}
        return [made[r] for r in rich], earlier

    def _make(self, frame, names, rich):
        """The inputs, or a recipe for them when they would be too big to hold."""
        used = {c: frame[c] for c in names}
        n = len(next(iter(used.values()))) if used else self._rows
        if n * len(names) and rich != "level":
            width = self._design({c: v[:1] for c, v in used.items()}, names, rich).shape[1]
            if n * width > CELLS:
                return _Rows(lambda part: self._design({c: v[part] for c, v in used.items()}, names, rich), n, width)
        return self._design(frame, names, rich)

    def _steps(self, name, frame, draw=None):
        X, earlier = self._inputs(name, frame, draw=draw)
        return self.models[name].chances(X, self._place(frame, earlier), draw)

    def _empty(self, name, frame, n, draw=None):
        """Chance that the cell is empty, given the earlier columns."""
        if name not in self.gaps:
            return np.zeros(n)
        X, _ = self._inputs(name, frame, self.gaps[name], draw)
        return self.gaps[name].chances(X, None, draw)[:, 1]

    def _log_chance(self, name, frame, draw=None):
        """Log chance of the values in `frame[name]` given the earlier columns, empty cells included."""
        v = frame[name]
        gap = np.asarray(pd.isna(v))
        out = np.zeros(len(v))
        if name in self.gaps:
            e = np.clip(self._empty(name, frame, len(v), draw), 1e-300, 1 - 1e-16)
            out = np.where(gap, np.log(e), np.log1p(-e))
        if gap.all():
            return out
        if self.columns[name].kind == "number":
            X, _ = self._inputs(name, frame, draw=draw)
            seen = self.models[name].log_density(np.where(gap, self.columns[name].quantiles[50], np.asarray(v, float)), X, draw)
        else:
            k = self.columns[name].codes(v)
            seen = np.log(np.maximum(self._steps(name, frame, draw)[np.arange(len(k)), k], 1e-300))
        return out + np.where(gap, 0.0, seen)

    # ---- questions

    def ask(self, name, given, draw=None, fine=60):
        """Chances for one column given any others. Unknown columns and unknown cells are summed over.

        An empty cell counts as unknown, unless the column had empty cells when the system was built: then
        being empty is itself a fact. A label that was never seen counts as unknown, with a warning.
        """
        given = given.reset_index(drop=True)
        known = [c for c in self.order if c in given.columns and c != name]
        support, edges = self._support(name, fine, 12)
        P, average, gone = np.zeros((len(given), len(support))), np.zeros(len(given)), np.zeros(len(given))
        empty = np.zeros((len(given), len(known)), bool)
        for i, c in enumerate(known):
            gap = given[c].isna().to_numpy()
            empty[:, i] = gap & (c not in self.gaps)
            if self.columns[c].text:
                strange = (self.columns[c].codes(given[c]) < 0) & ~gap
                if strange.any():
                    warnings.warn(f"{c} has values that were never seen, read as unknown: {sorted(set(given[c][strange].astype(str)))[:5]}")
                    empty[:, i] |= strange
        for pattern in np.unique(empty, axis=0):
            rows = np.flatnonzero((empty == pattern).all(1))
            have = [c for c, e in zip(known, pattern) if not e]
            P[rows], average[rows], gone[rows] = self._sum_over(name, given.iloc[rows], have, draw, fine)
        return Answer(self.columns[name], P, support, edges, None if self.columns[name].text else average, gone)

    def _support(self, name, slices, tails=0):
        """Possible values of a column. A number is cut into slices, each read at its middle row.

        `tails` cuts each end slice further, for the column that is asked about.
        """
        col = self.columns[name]
        if col.kind != "number":
            return col.levels, None
        q = np.linspace(0, 1, 101)
        inner = np.unique(np.interp(np.arange(1, slices) / slices, q, col.quantiles))
        inner = inner[(inner > col.low) & (inner < col.high)]
        piles = self.models[name].piles
        for at in piles:  # a pile gets a slice of its own
            inner = np.unique(np.r_[inner[np.abs(inner - at) > 1e-7 * max(1, abs(at))], at - 1e-7 * max(1, abs(at)), at])
        x, first = np.unique(col.quantiles, return_index=True)
        share = np.interp(np.r_[x[0], inner, x[-1]], x, (q[first] + q[np.r_[first[1:] - 1, 100]]) / 2)
        value = np.interp((share[1:] + share[:-1]) / 2, q, col.quantiles)
        edges = np.r_[col.low, inner, col.high]
        value = np.clip(value, np.r_[x[0], inner], np.r_[inner, max(x[-1], inner[-1])])
        if tails:
            back = col.scale if col.log else np.asarray
            forth = np.exp if col.log else np.asarray
            left, right = (forth(np.linspace(*back(np.array(ends)), tails + 1)) for ends in (edges[:2], edges[-2:]))
            edges = np.r_[left[:-1], edges[1:-1], right[1:]]
            value = np.r_[(left[1:] + left[:-1]) / 2, value[1:-1], (right[1:] + right[:-1]) / 2]
        for at in piles:
            value[np.flatnonzero(edges[1:] == at)] = at
        return list(value), edges

    def _slice_chances(self, name, frame, edges, draw):
        X, _ = self._inputs(name, frame, draw=draw)
        F = self.models[name].cdf(edges, X, draw)
        F[:, 0], F[:, -1] = 0.0, 1.0
        return np.maximum(np.diff(F, axis=1), 1e-300)

    def _draw(self, c, frame, rng, draw=None):
        """One made-up value per row for a column, given the earlier ones. Empty cells are made up too."""
        X, earlier = self._inputs(c, frame, draw=draw)
        m, col = self.models[c], self.columns[c]
        if col.kind == "number":
            y = m.draw_values(X, rng, draw)
        else:
            P = m.chances(X, self._place(frame, earlier), draw)
            k = np.minimum((np.cumsum(P, 1) < rng.uniform(size=len(P))[:, None]).sum(1), P.shape[1] - 1)
            y = np.array(col.levels, dtype=object if col.text else float)[k]
        if c in self.gaps:
            gone = rng.uniform(size=len(y)) < self._empty(c, frame, len(y), draw)
            y = np.where(gone, None if col.text else np.nan, y)
        return y

    def _sum_over(self, name, given, have, draw, fine, most=200_000, work=4_000_000):
        """Chances for `name`, summed over every value of the unknown columns, and its average.

        The sum is exact for labels and steps. Numbers are cut into slices, as many as the work allows. With
        more than `most` combinations per row the unknown columns are drawn from the system instead, with the
        same random numbers for every row, and a warning says so.
        """
        used = self.order[: max(self.order.index(c) for c in [name, *have]) + 1]
        hidden = [c for c in used if c != name and c not in have]
        support, slices = self._support(name, fine, 12)
        K, last = len(support), used[-1] == name  # nothing known comes after the target
        for coarse in (40, 25, 15):
            grid = {} if last else {name: (support, slices)}
            grid |= {c: self._support(c, coarse) for c in hidden}
            shape = [len(v) + (c in self.gaps) for c, (v, _) in grid.items()]  # being empty is one more value
            S = int(np.prod(shape, dtype=float))
            if len(given) * S <= work:
                break
        rng = None
        if S > most:
            warnings.warn(f"too many combinations of unknown columns to sum over for {name}: the answer comes from made-up rows")
            grid = {} if last else {name: (support, slices)}
            shape = [K + (name in self.gaps)] * (not last)
            D = 4000 if last else 1000
            S, rng, shape = D * int(np.prod(shape, dtype=int)), _Same, [*shape, D]
        spots = dict(zip(grid, np.unravel_index(np.arange(S), shape or [1])))
        n = len(given)
        out, average, gone = np.zeros((n, K)), np.zeros(n), np.zeros(n)
        size = max(1, most // S)
        for start in range(0, n, size):
            part = given.iloc[start : start + size]
            m = len(part)
            N = m * S
            frame, total = {}, np.zeros(N)
            same = rng and rng(0, D)
            self._rows = N
            for c in used:
                if c in grid:
                    values, edges = grid[c]
                    k = np.tile(spots[c], m)
                    full = k < len(values)
                    P = self._steps(c, frame, draw) if edges is None else self._slice_chances(c, frame, edges, draw)
                    e = self._empty(c, frame, N, draw)
                    chance = np.where(full, P[np.arange(N), np.minimum(k, len(values) - 1)] * (1 - e), e)
                    total += np.log(np.maximum(chance, 1e-300))
                    text = self.columns[c].text
                    frame[c] = np.array([*values, None if text else np.nan], dtype=object if text else float)[k]
                elif c in hidden:
                    frame[c] = self._draw(c, frame, same, draw)
                elif c != name:
                    frame[c] = np.repeat(part[c].to_numpy(), S)
                    total += self._log_chance(c, frame, draw)
            W = total.reshape(m, S)
            W = np.exp(W - W.max(1, keepdims=True))
            W /= W.sum(1, keepdims=True)
            here = slice(start, start + size)
            if last:
                e = self._empty(name, frame, N, draw).reshape(m, S)
                gone[here] = (W * e).sum(1)
                W = W * (1 - e)
                P = self._steps(name, frame, draw) if slices is None else self._slice_chances(name, frame, slices, draw)
                T = np.einsum("ij,ijk->ik", W, P.reshape(m, S, K))
                if slices is not None:
                    X, _ = self._inputs(name, frame, draw=draw)
                    average[here] = (W * self.models[name].mean(X, draw).reshape(m, S)).sum(1) / W.sum(1)
            else:
                T = W.reshape(m, K + (name in self.gaps), -1).sum(2)
                gone[here], T = T[:, K:].sum(1), T[:, :K]
            out[here] = T / T.sum(1, keepdims=True)
            if not self.columns[name].text and not (last and slices is not None):
                average[here] = out[here] @ np.asarray(support, float)
        return out, average, gone

    # ---- big states

    def _meet(self, c, want, frame, n, draw):
        """Chance that column c is in the wanted range or values, given the earlier columns, and how to draw it there."""
        m, col = self.models[c], self.columns[c]
        filled = 1 - self._empty(c, frame, n, draw)
        if col.kind == "number":
            X, _ = self._inputs(c, frame, draw=draw)
            if not isinstance(want, tuple):
                piles = {at: i for i, at in enumerate(m.piles)}
                which = [_pile(col, piles, w) for w in _as_list(want)]
                P = m._parts(X, draw)[3][:, [i + 1 for _, i in which]]
                values = np.array([at for at, _ in which])
                return filled * P.sum(1), lambda u: values[_pick(P, u)]
            low, high = (m.cdf(np.array([w]), X, draw)[:, 0] if np.isfinite(w) else np.full(n, float(w > 0)) for w in want)
            return filled * np.maximum(high - low, 0), lambda u: m.quantile(low + u * (high - low), X, draw)
        P = self._steps(c, frame, draw)
        if isinstance(want, tuple):
            v = np.asarray(col.levels, float)
            keep = np.flatnonzero((v > want[0]) & (v <= want[1]))
        else:
            keep = np.array(sorted({col.find(w) for w in _as_list(want)}))
        values = np.array(col.levels, dtype=object if col.text else float)[keep]
        P = P[:, keep]
        return filled * P.sum(1), lambda u: values[_pick(P, u)]

    def _walk(self, state, n, until=None, draw=None, seed=0):
        """Made-up rows that all meet a state, and a weight for each: how likely such a row was to meet it.

        The average weight is the share of the state. With `until`, only the columns before that one are made.
        """
        stop = len(self.order) if until is None else self.order.index(until)
        rng = np.random.default_rng(seed)
        frame, weight = {}, np.ones(n)
        self._rows = n
        for c in self.order[:stop]:
            if c in state:
                chance, place = self._meet(c, state[c], frame, n, draw)
                weight = weight * chance
                frame[c] = place(rng.uniform(size=n))
            else:
                frame[c] = self._draw(c, frame, rng, draw)
        return frame, weight

    def share(self, state, draw=None, rows=4000):
        """Share of a big state, from the system alone."""
        last = max(state, key=self.order.index)
        frame, weight = self._walk({c: w for c, w in state.items() if c != last}, rows, until=last, draw=draw)
        self._rows = rows
        return float((weight * self._meet(last, state[last], frame, rows, draw)[0]).mean())

    def sample(self, n, seed=0):
        """Made-up rows from the system."""
        return pd.DataFrame(self._walk({}, n, seed=seed)[0])

    def effect(self, state, name, before, after, rows=2000):
        """How the share of a state moves when one input goes from `before` to `after`, the others held fixed.

        The share is that of the state's last column (in the order of the energy) among rows that meet its
        other conditions. This describes the table. It does not prove cause. Returns the change and a 95%
        interval. Each resample picks the shape of the energy again.
        """
        target = max(state, key=self.order.index)
        if self.order.index(name) > self.order.index(target):
            raise ValueError(f"{name} comes after {target} in the energy; build with {target} last to ask this")
        for value in (before, after):
            if self.columns[name].text:
                self.columns[name].find(value)
        others = {c: want for c, want in state.items() if c != target and c != name}
        frame, weight = self._walk(others, rows, until=target, seed=1)
        weight = weight / weight.sum()
        self._rows = rows

        def change(d):
            at = lambda v: self._meet(target, state[target], frame | {name: np.full(rows, v)}, rows, d)[0]  # noqa: E731
            return float(weight @ (at(after) - at(before)))

        m = change(None)
        error = _miss([change(d) for d in range(self.draws)], m)
        return m, m - 1.96 * error, m + 1.96 * error

    def kinds(self, frame, names, cells=4):
        """One number for each kind of row: labels and steps as they are, numbers cut into equal groups."""
        code = np.zeros(len(next(iter(frame.values()))), np.int64)
        for c in names:
            col = self.columns[c]
            if col.kind == "number":
                v = np.asarray(frame[c], float)
                cuts = np.unique(np.interp(np.arange(1, cells) / cells, np.linspace(0, 1, 101), col.quantiles))
                k, size = np.where(np.isnan(v), -1, np.searchsorted(cuts, v)), len(cuts) + 2
            else:
                k, size = col.codes(frame[c]), len(col.levels) + 1
            code = code * size + k + 1
        return code

    def room(self, state, names, cells=4, draw=None, rows=20_000):
        """How many different kinds of row the system puts inside a state, always from the same number of rows."""
        frame, weight = self._walk(state, rows, draw=draw)
        if weight.sum() == 0:
            return 0.0
        spot = (np.arange(rows) + 0.5) / rows
        pick = np.minimum(np.searchsorted(np.cumsum(weight) / weight.sum(), spot), rows - 1)
        return room(self.kinds({c: np.asarray(frame[c])[pick] for c in names}, names, cells))

    # ---- saving

    def save(self, path):
        """Write one file. It holds no rows, but it is not anonymous: where every column is a label or a step it can
        hold the number of rows at every place, and numbers leave 101 of their quantiles."""
        arrays = {}

        def pack(value, key):
            if isinstance(value, np.ndarray):
                arrays[key] = value
                return {"array": key}
            if isinstance(value, (np.floating, np.integer, np.bool_)):
                return value.item()
            if isinstance(value, dict):
                return {"dict": [[k, pack(v, f"{key}/{k}")] for k, v in value.items()]}
            if isinstance(value, (list, tuple)):
                return {"tuple" if isinstance(value, tuple) else "list": [pack(v, f"{key}/{i}") for i, v in enumerate(value)]}
            if isinstance(value, (Column, Steps, Valley)):
                inner = {k: v for k, v in value.__dict__.items() if k != "column"}
                of = None if isinstance(value, Column) else value.column.name
                return {"kind": type(value).__name__, "parts": pack(inner, key), "column": of}
            return value

        path = str(path) if str(path).endswith(".npz") else f"{path}.npz"
        meta = pack({k: v for k, v in self.__dict__.items() if not k.startswith("_")}, "s")
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load(path):
    """Read a saved system. Nothing in the file is executed."""
    path = path if str(path).endswith(".npz") else f"{path}.npz"
    with np.load(path, allow_pickle=False) as f:
        meta, arrays = json.loads(str(f["meta"])), {k: f[k] for k in f.files if k != "meta"}
    columns = {}

    def unpack(v):
        if not isinstance(v, dict):
            return v
        if "array" in v:
            return arrays[v["array"]]
        if "dict" in v:
            return {k: unpack(x) for k, x in v["dict"]}
        if "list" in v:
            return [unpack(x) for x in v["list"]]
        if "tuple" in v:
            return tuple(unpack(x) for x in v["tuple"])
        made = object.__new__({"Column": Column, "Steps": Steps, "Valley": Valley}[v["kind"]])
        made.__dict__.update(unpack(v["parts"]))
        if v["kind"] == "Column":
            columns[made.name] = made
        else:
            made.column = columns[v["column"]]
        return made

    s = object.__new__(System)
    s.__dict__.update(unpack(meta))
    return s


# ---------------------------------------------------------------- building


def _folds(n, groups, time, seed):
    """Held-out rows. Groups stay together, and rows in time order are left out in blocks."""
    k = 5 if n < 5000 else 3
    if time:
        return np.arange(n) * k // n
    g = np.arange(n) if groups is None else np.unique(groups, return_inverse=True)[1]
    return np.random.default_rng(seed).permutation(np.arange(g.max() + 1) % k)[g]


def _better(new, old):
    """Take the freer version only when its held-out gain is larger than its own noise."""
    d = new - old
    return d.mean() > d.std() / np.sqrt(len(d))


def build(table, last=None, groups=None, time=False, plain=False, logs=True, draws=100, seed=0, only_last=False, order="best"):
    """Build a system from a table, with no settings to choose.

    last:   the column (or columns) to put last in the energy, for questions about how it moves.
    groups: labels of rows that belong together, such as people in one firm.
    time:   True when rows are in time order.
    plain:  only the straight valley, which reproduces ordinary regression and logit exactly.
    only_last: fit the last column alone. Each column is fitted separately, so its fit is the same.
    order:  "best" tries a few orders of the other columns and keeps the one that does best on held-out rows.
            "table" keeps the order of the table. The order changes what the energy can express.

    Columns with a single value, or with nothing in them, are left out and listed in `dropped`.
    """
    s = System()
    table = table.reset_index(drop=True)
    for c in table.columns:
        if pd.api.types.is_numeric_dtype(table[c]) and np.isinf(table[c].to_numpy(float, na_value=np.nan)).any():
            raise ValueError(f"{c} holds an infinite value")
    s.dropped = [c for c in table.columns if table[c].nunique() < 2]
    table = table.drop(columns=s.dropped)
    s.n, s.draws, s.plain = len(table), draws, plain
    s.columns, s.models, s.gaps, s.report = {}, {}, {}, {}
    tail = [c for c in ([last] if isinstance(last, str) else list(last or [])) if c not in s.dropped]
    s.names = list(table.columns)
    front = [c for c in s.names if c not in tail]
    s.order = front + tail
    if not s.order:
        raise ValueError("no column has two different values")
    rng = np.random.default_rng(seed)
    fold = _folds(s.n, groups, time, seed)
    if time:
        unit = np.arange(s.n) // max(1, round(s.n ** (1 / 3)))
    else:
        unit = np.arange(s.n) if groups is None else np.unique(groups, return_inverse=True)[1]
    weights = rng.exponential(size=(unit.max() + 1, draws))[unit] - 1  # Bayesian bootstrap of rows, groups or blocks
    s._rows = s.n
    frame = {c: table[c].to_numpy() for c in s.names}
    s.columns = {c: Column(c, table[c], plain or not logs) for c in s.names}
    done = {}

    def fit(c, before):
        """Choices for one column given a set of earlier ones: held-out log chances, and a way to finish the fit."""
        earlier = [e for e in s.names if e in before]
        if (c, tuple(earlier)) in done:
            return done[c, tuple(earlier)]
        designs = {}

        def design(rich):
            if rich not in designs:
                designs[rich] = s._design(frame, earlier, rich)
            return designs[rich]

        def allowed(rich):
            return rich in ("line", "level") or (not plain and bool(earlier) and design(rich).shape[1] <= min(s.n / 5, 400))

        have = ~pd.isna(table[c]).to_numpy()
        held, ends = np.zeros(s.n), []
        if not have.all():
            chance, end = _fit_steps(s, None, (~have).astype(int), 2, design, allowed, fold, weights, plain, None)
            held += chance
            ends.append(lambda: s.gaps.__setitem__(c, Steps(s.columns[c], **end()[0])))
        pick = lambda rich: design(rich)[have]  # noqa: E731
        col = s.columns[c]
        if col.kind == "number":
            chance, last_step = _fit_number(
                col, np.asarray(frame[c], float)[have], pick, allowed, fold[have], weights[have], bool(earlier), plain
            )
            kind = Valley
        else:
            place = None if plain or not earlier else s._place(frame, earlier)
            k = col.codes(frame[c])[have]
            place = None if place is None else place[have]
            K, kind, chance = len(col.levels), Steps, None
            if K <= FREE or col.text:  # labels have no order, so there is no valley to fall back on
                chance, last_step = _fit_steps(s, col, k, K, pick, allowed, fold[have], weights[have], plain, place)
            if col.kind == "steps" and K >= 8:  # many ordered values: one valley over all of them comes first
                y = np.asarray(frame[c], float)[have]
                new, end = _fit_number(col, y, pick, allowed, fold[have], weights[have], bool(earlier), plain, rng)
                if chance is None or not _better(chance, new):
                    kind, chance, last_step = Valley, new, end
        held[have] += chance

        def finish():
            for end in ends:
                end()
            parts, s.report[c] = last_step()
            s.models[c] = kind(col, **parts)

        done[c, tuple(earlier)] = held, finish
        return done[c, tuple(earlier)]

    def total(order):
        return sum(fit(c, order[:j])[0] for j, c in enumerate(order))

    if order == "best" and not only_last and not plain and len(front) > 1:
        size = lambda c: s.columns[c].kind == "number"  # noqa: E731
        best = total(s.order)
        for other in (front[::-1], sorted(front, key=size), sorted(front, key=size, reverse=True)):
            new = total(other + tail)
            if _better(new, best):
                s.order, best = other + tail, new
    for j, c in enumerate(s.order):
        if not only_last or j == len(s.order) - 1:
            fit(c, s.order[:j])[1]()
    return s


def _win_again(chosen, tried, weights):
    """The shape every resample would have chosen, by the rule of the reported fit: a freer one must be clearly better.

    chosen:  name, ridge and held-out scores of the reported fit
    tried:   ridge and held-out scores by name, in the order they were tried
    Returns the shapes that were not chosen, and for every resample 0 (the chosen one) or the number of another.
    """
    path = [(name, *(chosen[1:] if name == chosen[0] and np.isfinite(chosen[1]) else own)) for name, own in tried.items()]
    if not path:
        return [], np.zeros(0, int)
    if not np.isfinite(chosen[1]):  # no link at all is where the search starts
        path.insert(0, chosen)
    at = next(i for i, p in enumerate(path) if p[2] is chosen[2])
    now = np.zeros(weights.shape[1], int)
    for j, (name, _, new) in enumerate(path[1:], 1):
        for i in np.unique(now):
            if name.endswith("+pairs") and path[i][0] != name[: -len("+pairs")]:
                continue
            draws = np.flatnonzero(now == i)
            gain, W = new - path[i][2], 1 + weights[:, draws]
            mean, square = gain @ W / W.sum(0), gain**2 @ W / W.sum(0)
            now[draws[mean > np.sqrt(np.maximum(square - mean**2, 0) / len(gain))]] = j
    return path[:at] + path[at + 1 :], np.where(now == at, 0, now + (now < at))


def _draw_logit(X, B, k, ridge, weights):
    """Error bars in one step: reweight the visits, move the costs once toward the new balance."""
    if np.isinf(ridge) and X.shape[1] > 1:  # only the constant can move
        still = np.zeros((weights.shape[1], *B.shape))
        still[:, :1] = _draw_logit(X[:, :1], B[:1], k, 0.0, weights)
        return still
    P = chances(X, B)
    res = np.eye(P.shape[1])[k][:, 1:] - P[:, 1:]
    H = curvature(X, B, 0.0 if np.isinf(ridge) else ridge)
    H[np.diag_indices_from(H)] += 1e-8 * np.trace(H) / len(H)
    push = np.stack([(X * res[:, c : c + 1]).T @ weights for c in range(res.shape[1])], 1)  # inputs, states, draws
    move = np.linalg.solve(H, push.reshape(-1, weights.shape[1]))
    return B[None] + move.T.reshape(weights.shape[1], *B.shape)


def _draw_line(X, b, t, ridge, weights, scale):
    """The same one step for a line and for the width around it."""
    e = t - X @ b
    A = X.T @ X
    A[np.diag_indices_from(A)] += ridge * (np.arange(len(A)) > 0) + 1e-10 * np.trace(A) / len(A)
    wider = np.maximum(1 + (weights * (e**2)[:, None]).mean(0) / (e**2).mean(), 1e-6)
    return b + np.linalg.solve(A, X.T @ (weights * e[:, None])).T, scale * np.sqrt(wider)


def _choose_logit(design, allowed, k, K, fold, plain, pairs=True):
    """Richness and ridge by held-out log chance. Returns the choice with its held-out chances, and the best of
    every richness that was tried."""
    n = len(k)
    rows = np.arange(n)
    shares = np.empty((n, K))
    for f in np.unique(fold):
        shares[fold == f] = (np.bincount(k[fold != f], minlength=K) + 0.5) / ((fold != f).sum() + 0.5 * K)
    best, score = ("line", np.inf, shares), np.log(shares[rows, k])
    tried = {}
    if plain:
        return ("line", 0.0, shares), tried

    def attempt(rich):
        nonlocal best, score
        X = design(rich)
        if X.shape[1] == 1:
            return
        previous, start = None, {}
        for ridge in RIDGES:
            P = np.empty((n, K))
            for f in np.unique(fold):
                out = fold != f
                start[f] = fit_logit(X[out], k[out], K, ridge, start.get(f), rough=True)
                P[~out] = chances(X[~out], start[f])
            new = np.log(np.maximum(P[rows, k], 1e-300))
            if _better(new, score) or (best[0] == rich and new.mean() > score.mean()):
                best, score = (rich, ridge, P), new
            if rich not in tried or new.mean() > tried[rich][1].mean():
                tried[rich] = ridge, new
            if previous is not None and new.mean() < previous:
                break
            previous = new.mean()

    for rich in ("line", "bends", "curves"):
        if allowed(rich):
            attempt(rich)
    if pairs and allowed(best[0] + "+pairs"):
        attempt(best[0] + "+pairs")
    return best, tried


def _fit_steps(s, col, k, K, design, allowed, fold, weights, plain, place):
    """Cost of a label or step. Returns held-out log chances and a function that finishes the fit."""
    (rich, ridge, P), tried = _choose_logit(design, allowed, k, K, fold, plain)
    rows = np.arange(len(k))
    score, a = np.log(np.maximum(P[rows, k], 1e-300)), np.inf
    others, again = _win_again((rich, ridge, score), tried, weights)
    if place is not None:
        held = np.zeros((len(k), K))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            u, i = np.unique(place[tr], return_inverse=True)
            n = np.zeros((len(u), K))
            np.add.at(n, (i, k[tr]), 1)
            at = np.minimum(np.searchsorted(u, place[te]), len(u) - 1)
            held[te] = np.where((u[at] == place[te])[:, None], n[at], 0)
        for worth in (300.0, 100.0, 30.0, 10.0, 3.0):
            new = np.log(np.maximum(((held + worth * P) / (held.sum(1, keepdims=True) + worth))[rows, k], 1e-300))
            if _better(new, score):
                a, score = worth, new

    def finish():
        X = design(rich)
        B = fit_logit(X, k, K, ridge)
        parts = dict(B=B, B_draws=_draw_logit(X, B, k, ridge, weights), rich=[rich], a=a)
        parts |= dict(places=np.zeros(0, np.int64), visits=np.zeros((0, K)), swap=again, others=[])
        for i, (r, g, _) in enumerate(others):
            own = np.zeros((0, 0, 0))
            if (again == i + 1).any():
                X = design(r)
                own = _draw_logit(X, fit_logit(X, k, K, g), k, g, weights[:, again == i + 1])
            parts["others"].append((r, dict(B=own)))
        if np.isfinite(a):
            u, i = np.unique(place, return_inverse=True)
            parts["visits"] = np.zeros((len(u), K))
            np.add.at(parts["visits"], (i, k), 1)
            parts["places"] = u
        return parts, dict(terms=rich, ridge=ridge) | ({} if place is None else {"visits worth": a})

    return score, finish


def _curve(r, blend, narrow=1.0):
    """Shape of the valley: a bell curve, or a blend of a bell curve and the smoothed misses."""
    g = Valley.GRID
    f = np.exp(-(g**2) / 2)
    f /= f.sum()
    if blend:
        step = g[1] - g[0]
        width = narrow * 0.9 * min(r.std(), np.subtract(*np.percentile(r, [75, 25])) / 1.34 or r.std()) * len(r) ** -0.2
        h = np.bincount(np.clip(np.round((r - g[0]) / step).astype(int), 0, len(g) - 1), minlength=len(g)).astype(float)
        h = gaussian_filter1d(h, max(width / step, 1), mode="constant")
        f = (1 - blend) * f + blend * h / h.sum()
    F = np.cumsum(f) - f / 2
    return f / (g[1] - g[0]), (F - F[0]) / (F[-1] - F[0])


def _piles(y):
    """Values that hold 5% of the rows and are three times as common as the two values on either side."""
    value, count = np.unique(y, return_counts=True)
    near = np.array([np.r_[count[max(i - 2, 0) : i], count[i + 1 : i + 3]].mean() if len(count) > 1 else 0 for i in range(len(count))])
    return [float(v) for v in value[(count >= max(PILE * len(y), 10)) & (count >= 3 * near)]]


def _fit_number(col, y, pick, allowed, fold, weights, given, plain, rng=None):
    """Cost of a number, or of ordered steps. Returns held-out log chances (densities) and a way to finish the fit.

    Steps are first spread evenly over the room between them. The valley is fitted to the spread values, and the
    chance of a step is the share of the valley above its room, so gaps between steps are not taken for states.
    """
    piles = [] if plain else _piles(y)
    pile = np.zeros(len(y), int)
    for i, at in enumerate(piles):
        pile[y == at] = i + 1
    rich_p, ridge_p, P_held = (
        _choose_logit(pick, allowed, pile, len(piles) + 1, fold, plain)[0] if piles else ("line", 0.0, np.ones((len(y), 1)))
    )
    held = np.log(np.maximum(P_held[np.arange(len(y)), pile], 1e-300))
    free = pile == 0
    t, f, w = col.scale(y[free]), fold[free], weights[free]
    if col.kind == "steps":
        L = np.array(col.levels)
        middle = (L[1:] + L[:-1]) / 2
        ends = np.r_[2 * L[0] - middle[0], middle, 2 * L[-1] - middle[-1]]
        at = np.abs(t[:, None] - L).argmin(1)
        t = ends[at] + rng.uniform(size=len(t)) * np.diff(ends)[at]
        held[free] += np.log(np.diff(ends)[at])
    n = len(t)
    inner = lambda rich: pick(rich)[free]  # noqa: E731

    # where the bottom of the valley is
    best, resid, tried = None, None, {}

    def attempt(rich):
        nonlocal best, resid
        X = inner(rich)
        for ridge in (0.0,) if plain else (*RIDGES, 0.0):
            if ridge == 0 and not plain and n < 3 * X.shape[1]:
                continue
            e = np.empty(n)
            for k in np.unique(f):
                e[f == k] = t[f == k] - X[f == k] @ fit_line(X[f != k], t[f != k], ridge)
            if best is None or (rich == best[0] and (e**2).mean() < (resid**2).mean()) or _better(-(e**2), -(resid**2)):
                best, resid = (rich, ridge), e
            if rich not in tried or (e**2).mean() < (tried[rich][1] ** 2).mean():
                tried[rich] = ridge, e

    for rich in ("line", "bends", "curves"):
        if allowed(rich):
            attempt(rich)
    if given and allowed(best[0] + "+pairs"):
        attempt(best[0] + "+pairs")

    # its shape, measured around the line, or in place when the states sit at fixed values
    shape, score, shape_note, end = _fit_shape(inner, allowed, resid, f, w, given, plain)
    if not plain and given:
        level = np.empty(n)
        for k in np.unique(f):
            level[f == k] = t[f == k] - t[f != k].mean()
        other, new, other_note, other_end = _fit_shape(inner, allowed, level, f, w, given, plain)
        if len(other["edges"]) and _better(new, score):
            tried = {}
            best, resid, shape, score, shape_note, end = ("level", 0.0), level, other, new, other_note, other_end
    held[free] += score - (t if col.log else 0)
    squares = {} if plain else {name: (ridge, -(e**2)) for name, (ridge, e) in tried.items()}
    others, again = _win_again((*best, -(resid**2)), squares, w)

    def finish():
        parts, note = dict(piles=piles, P=np.zeros((1, 0)), P_draws=np.zeros((weights.shape[1], 1, 0))), {}
        if piles:
            X = pick(rich_p)
            parts["P"] = fit_logit(X, pile, len(piles) + 1, ridge_p)
            parts["P_draws"] = _draw_logit(X, parts["P"], pile, ridge_p, weights)
            note["piles at"] = piles
        parts.update(shape | end())
        rich_b, ridge_b = best
        X = inner(rich_b)
        b = fit_line(X, t, ridge_b)
        parts["b"] = b
        if plain:
            parts["s"] = float(np.sqrt(((t - X @ b) ** 2).mean()))
        parts["b_draws"], parts["s_draws"] = _draw_line(X, b, t, ridge_b, w, parts["s"])
        parts |= dict(swap=again, others=[])
        for i, (r, g, e) in enumerate(others):
            own = np.zeros((0, 0)), np.zeros(0)
            if (again == i + 1).any():
                X = inner(r)
                scale = parts["s"] * np.sqrt(e.mean() / -(resid**2).mean())
                own = _draw_line(X, fit_line(X, t, g), t, g, w[:, again == i + 1], scale)
            parts["others"].append((r, dict(b=own[0], s=own[1])))
        parts["rich"] = [rich_b, parts.pop("rich_r"), rich_p]
        return parts, note | dict(line=rich_b, ridge=ridge_b) | shape_note

    return held, finish


def _fit_shape(pick, allowed, resid, f, w, given, plain):
    """Shape of the valley from held-out misses, then how that shape changes with the inputs."""
    n, g = len(resid), Valley.GRID
    s = float(np.sqrt((resid**2).mean()))
    r = resid / s

    def held_out(blend, narrow):
        out = np.empty(n)
        for k in np.unique(f):
            out[f == k] = np.log(np.maximum(np.interp(r[f == k], g, _curve(r[f != k], blend, narrow)[0]), 1e-12))
        return out

    best, score = (0.0, 1.0), held_out(0.0, 1.0)
    if not plain:
        for blend in (0.25, 0.5, 0.75, 0.95):
            for narrow in (1.0, 0.5, 0.25):
                new = held_out(blend, narrow)
                if new.mean() > score.mean():
                    best, score = (blend, narrow), new
    parts = dict(s=s, edges=np.zeros(0))
    parts["base"], parts["base_cdf"] = _curve(r, *best)
    note = dict(base=f"{best[0]:.0%} smoothed visits")
    score = score - np.log(s)  # back to the scale of the column, so that two versions can be compared
    same = lambda: dict(R=np.zeros((1, 0)), R_draws=np.zeros((w.shape[1], 1, 0)), rich_r="line")  # noqa: E731
    if plain or not given or n < 100:
        return parts, score, note, same

    # cells of equal numbers of rows, with cuts moved onto the ridges between valleys
    m = int(np.clip(np.sqrt(n) / 2, 8, 16))
    ridges = np.array(wells(r, where=True)[1])
    level = np.arange(1, m) / m
    at = np.searchsorted(np.sort(r), ridges) / n
    level = level[(np.abs(level[:, None] - at) > 0.5 / m).all(1)]
    edges = np.sort(np.r_[np.quantile(r, level), ridges])
    cell = np.searchsorted(edges, r, side="left")
    m = len(edges) + 1
    (rich, ridge, P), _ = _choose_logit(pick, allowed, cell, m, f, plain, pairs=False)
    base = np.empty((n, m))
    for k in np.unique(f):
        F = np.interp(edges, g, _curve(r[f != k], *best)[1])
        base[f == k] = np.diff(np.r_[0.0, F, 1.0])
    rows = np.arange(n)
    gain = np.log(np.maximum(P[rows, cell], 1e-300)) - np.log(np.maximum(base[rows, cell], 1e-12))
    if not (np.isfinite(ridge) and _better(score + gain, score)):
        return parts, score, note, same
    parts["edges"] = edges
    note["shape"] = f"{m} cells, {len(ridges)} ridges, {rich}, ridge {ridge:g}"

    def finish():
        X = pick(rich)
        R = fit_logit(X, cell, m, ridge)
        return dict(R=R, R_draws=_draw_logit(X, R, cell, ridge, w), rich_r=rich)

    return parts, score + gain, note, finish


# ---------------------------------------------------------------- the page that replaces the regression table


def page(system, states, moves=(), ways=None, table=None, kinds=None, cells=4, room_draws=20):
    """One line per named state. Everything comes from the saved system; the table is not needed.

    states: {name: {column: value, list of values, or (low, high]}}
    moves:  [(column, before, after)], how the share of each state moves with that input.
    ways:   {name: (ways into the state, ways into everything else)} when somebody knows them.
    table:  if given, the page also shows how many rows are in each state and their share, to check the system.
    kinds:  the columns that make a kind of row. The default leaves out every column that names a state,
            because a state cut out of a column cannot spread over it.

    share:  from the system, with a 95% interval that respects groups or time blocks.
    room:   how many kinds of row are in use inside the state, always from equally many made-up rows.
    pull:   log odds beyond the ways. Without a count the cause is "not settled".
    """
    if kinds is None:
        kinds = [c for c in system.names if not any(c in state for state in states.values())] or list(system.names)

    def with_error(value, n, rows, fewer):
        """The answer, the same answer from fewer made-up rows, and the resamples from equally few."""
        return value(None, rows), value(None, fewer), np.array([value(d, fewer) for d in range(min(n, system.draws))])

    def rooms(state):
        m, near, again = with_error(lambda d, rows: system.room(state, kinds, cells, d, rows), room_draws, 20_000, 8_000)
        error = 1.96 * _miss(np.log(again), np.log(near)) if m > 0 else np.nan
        return m, m * np.exp(-error), m * np.exp(error)

    everything = rooms({})
    lines = []
    for name, state in states.items():
        share, near, again = with_error(lambda d, rows, state=state: system.share(state, d, rows), system.draws, 4000, 1500)
        odds = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12)) - np.log1p(-np.clip(p, 1e-12, 1 - 1e-12))  # noqa: E731
        error = _miss(odds(again), odds(near))
        s = split((share, 1 - share), None if ways is None or name not in ways else ways[name], error)
        line = dict(state=name)
        if table is not None:
            here = inside(table, state)
            line |= dict(rows=int(here.sum()), share_seen=float(here.mean()))
        line |= dict(share=share, share_low=1 / (1 + np.exp(1.96 * error - s.total)), share_high=1 / (1 + np.exp(-1.96 * error - s.total)))
        line |= dict(cause=s.cause, ways=s.ways, pull=s.pull, break_even=s.break_even)
        line |= dict(zip(("room", "room_low", "room_high"), rooms(state)), room_all=everything[0])
        for column, before, after in moves:
            if column in state or system.order.index(column) > max(system.order.index(c) for c in state):
                continue
            m, lo, hi = system.effect(state, column, before, after)
            line |= {f"{column} {before}->{after}": m, f"{column} low": lo, f"{column} high": hi}
        lines.append(line)
    return pd.DataFrame(lines)
