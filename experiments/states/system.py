"""One system built from a table: save it, delete the table, and ask it questions.

The energy of a row is added up one column at a time. Each column's cost depends on the columns
before it, through single and pair terms. The sum over what could happen in that column is exact, so
the chances always add to one, and every question is answered from the same energy.

Numbers start from the cheapest energy that could work: one straight valley of equal width, which is
ordinary regression. Bends, uneven widths, extra valleys and pile-ups are added only when held-out
rows ask for them.
"""

import json

import numpy as np
import pandas as pd
from counting import split, wells
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

RIDGES = (1000.0, 100.0, 10.0, 1.0, 0.1)  # tried from the simplest to the freest
FEW = 20  # a number with at most this many different values is treated as steps
PILE = 0.05  # a single value holding this share of the rows is a state of its own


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


# ---------------------------------------------------------------- columns


class Column:
    """How one column of the table is read: labels, steps (a few values in order) or numbers."""

    def __init__(self, name, values, logs=True):
        self.name = name
        v = pd.Series(values)
        self.has_gaps = bool(v.isna().any())
        whole = v.dropna()
        if v.dtype == bool or not pd.api.types.is_numeric_dtype(v):
            counts = whole.astype(str).value_counts()
            self.kind = "label"
            self.levels = list(counts.index[counts >= 5]) or list(counts.index)
            if len(self.levels) < len(counts):
                self.levels.append("(rare)")
        else:
            x = whole.to_numpy(float)
            different = np.unique(x)
            self.kind = "label" if len(different) == 2 else "steps" if len(different) <= FEW else "number"
            if self.kind != "number":
                self.levels = [float(d) for d in different]
            self.log = False
            if logs and self.kind == "number" and x.min() > 0:
                self.log = bool(stats.skew(x) > 1 and abs(stats.skew(np.log(x))) < abs(stats.skew(x)) / 2)
            t = np.log(x) if self.log else x
            self.centre, self.spread = float(t.mean()), float(t.std())
            self.knots = [float(q) for q in np.unique(np.quantile(t, (0.25, 0.5, 0.75)))]
        if self.kind == "label" and pd.api.types.is_numeric_dtype(v) and v.dtype != bool:
            self.numeric_label = True
        else:
            self.numeric_label = False

    def codes(self, values):
        """Position in `levels`, -1 when missing. Unseen labels count as rare, unseen steps as the nearest one."""
        v = pd.Series(values)
        gap = v.isna().to_numpy()
        if self.kind == "label" and not self.numeric_label:
            spot = {name: i for i, name in enumerate(self.levels)}
            other = spot.get("(rare)", 0)
            out = np.array([spot.get(s, other) for s in v.astype(str)])
        else:
            L = np.array(self.levels)
            x = np.where(gap, L[0], v.to_numpy(float))
            out = np.abs(x[:, None] - L).argmin(1)
        return np.where(gap, -1, out)

    def scale(self, values):
        """Numbers on the scale used inside the energy."""
        x = pd.Series(values).to_numpy(float)
        return np.log(np.maximum(x, 1e-300)) if self.log else x

    def features(self, values, bends):
        """Inputs for the columns that come later. Missing cells get their own marker."""
        if self.kind == "label":
            k = self.codes(values)
            F = np.stack([(k == i).astype(float) for i in range(1, len(self.levels))], 1) if len(self.levels) > 1 else np.zeros((len(k), 0))
            gap = k == -1
        else:
            t = self.scale(values)
            gap = np.isnan(t)
            spread = self.spread or 1.0
            parts = [np.where(gap, 0.0, (t - self.centre) / spread)]
            if bends:
                parts += [np.where(gap, 0.0, np.maximum(t - q, 0) / spread) for q in self.knots]
            F = np.stack(parts, 1)
        return np.c_[F, gap.astype(float)] if self.has_gaps else F


# ---------------------------------------------------------------- the cost of one column, given earlier ones


class Steps:
    """Cost of a column with a few possible values: labels or steps.

    chance = (visits here + a * chance from the energy) / (all visits here + a)

    `here` means rows with exactly the same earlier columns. The more often a place was visited, the
    more its own visits count. `a` is chosen on held-out rows, and is infinite when visits do not help.
    """

    def __init__(self, column, **parts):
        self.column = column
        self.__dict__.update(parts)

    def chances(self, X, place=None, draw=None):
        P = chances(X[0], self.B if draw is None else self.B_draws[draw])
        if np.isfinite(self.a) and place is not None:
            spot = np.minimum(np.searchsorted(self.places, place), len(self.places) - 1)
            known = self.places[spot] == place
            n = self.visits if draw is None else np.random.default_rng(draw).gamma(np.maximum(self.visits, 1e-9))
            here = np.where(known[:, None], n[spot], 0.0)
            P = (here + self.a * P) / (here.sum(1, keepdims=True) + self.a)
        return P


class Valley:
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
        pick = lambda name: getattr(self, name) if draw is None else getattr(self, name + "_draws")[draw]  # noqa: E731
        line = X[0] @ pick("b")
        ratio = chances(X[1], pick("R")) if len(self.edges) else np.ones((len(line), 1))
        pile = chances(X[2], pick("P")) if len(self.piles) else np.ones((len(line), 1))
        return line, pick("s"), ratio, pile

    def cdf(self, points, X, draw=None):
        """Chance of being at or below each point, one row per case. `points` may be (m,) or (rows, m)."""
        line, scale, ratio, pile = self._parts(X, draw)
        points = np.atleast_2d(np.asarray(points, float))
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
            if len(self.edges):
                k = np.searchsorted(self.edges, mid, side="left")
                size = np.bincount(k, mass, ratio.shape[1])
                W = ratio[:, k] / size[k] * mass
            else:
                W = np.broadcast_to(mass, (len(line), len(mid)))
            value = line[:, None] + scale * mid
            inner = (W * np.exp(np.minimum(value, 700))).sum(1) if self.column.log else (W * value).sum(1)
        else:
            inner = line + scale * (mass @ mid)
        return pile[:, 0] * inner + pile[:, 1:] @ np.asarray(self.piles, float)

    def draw_values(self, X, rng):
        """One made-up value per row."""
        line, scale, ratio, pile = self._parts(X, None)
        n = len(line)
        u = rng.uniform(size=n)
        if len(self.edges):
            cut = np.r_[0.0, np.interp(self.edges, self.GRID, self.base_cdf), 1.0]
            k = np.minimum((np.cumsum(ratio, 1) < rng.uniform(size=n)[:, None]).sum(1), ratio.shape[1] - 1)
            u = cut[k] + u * (cut[k + 1] - cut[k])
        t = line + scale * np.interp(u, self.base_cdf, self.GRID)
        y = np.exp(t) if self.column.log else t
        k = np.minimum((np.cumsum(pile, 1) < rng.uniform(size=n)[:, None]).sum(1), pile.shape[1] - 1)
        return np.where(k > 0, np.r_[0.0, self.piles][k], y)


# ---------------------------------------------------------------- answers


class Answer:
    """Chances for one column, one row per case.

    values: possible values (labels, steps, or the middle of each slice of a number).
    edges:  slice borders for a number, otherwise None.
    """

    def __init__(self, column, P, values, edges=None):
        self.column, self.P, self.values, self.edges = column, P, values, edges

    def mean(self):
        return self.P @ np.asarray(self.values, float)

    def chance(self, state):
        """Chance of a state: a (low, high] range for numbers, a value or list of values otherwise."""
        if isinstance(state, tuple) and self.edges is None:
            low, high = state
            v = np.asarray(self.values, float)
            return self.P[:, (v > low) & (v <= high)].sum(1)
        if isinstance(state, tuple):
            F = np.c_[np.zeros(len(self.P)), np.cumsum(self.P, 1)]
            spot = np.interp(np.clip(state, self.edges[0], self.edges[-1]), self.edges, np.arange(len(self.edges)))
            at = lambda x: F[:, int(x)] + (x - int(x)) * (F[:, min(int(x) + 1, F.shape[1] - 1)] - F[:, int(x)])  # noqa: E731
            return at(spot[1]) - at(spot[0])
        want = {str(s) for s in (state if isinstance(state, (list, set)) else [state])}
        return self.P[:, [str(v) in want for v in self.values]].sum(1)


def inside(frame, state):
    """Which rows are in a big state. A state is {column: (low, high] or value or list of values}."""
    ok = np.ones(len(frame), bool)
    for name, want in state.items():
        v = pd.Series(np.asarray(frame[name]))
        if isinstance(want, tuple):
            ok &= ((v > want[0]) & (v <= want[1])).to_numpy()
        else:
            ok &= v.astype(str).isin([str(w) for w in (want if isinstance(want, (list, set)) else [want])]).to_numpy()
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


# ---------------------------------------------------------------- the system


class System:
    """The saved object. Use `build` to make one and `load` to read one back."""

    # ---- inputs for one column

    def _columns(self, names, bends):
        return [(self.columns[c], bends) for c in names]

    def _design(self, frame, names, rich):
        """Constant, then single terms of the earlier columns, then bends, then products of pairs."""
        n = len(next(iter(frame.values()))) if frame else self._rows
        parts = [np.ones((n, 1))]
        if rich == "level":
            return parts[0]
        plain = [self.columns[c].features(frame[c], False) for c in names]
        parts += [self.columns[c].features(frame[c], True) for c in names] if rich != "line" else plain
        if rich == "crosses":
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

    def _inputs(self, name, frame):
        m = self.models[name]
        earlier = self.order[: self.order.index(name)]
        made = {}
        out = [made.setdefault(r, self._design(frame, earlier, r)) if r not in made else made[r] for r in m.rich]
        return out, earlier

    def _log_chance(self, name, frame, draw=None):
        """Log chance of the values in `frame[name]` given the earlier columns."""
        m = self.models[name]
        X, earlier = self._inputs(name, frame)
        if isinstance(m, Steps):
            P = m.chances(X, self._place(frame, earlier), draw)
            k = self.columns[name].codes(frame[name])
            return np.where(k < 0, 0.0, np.log(np.maximum(P[np.arange(len(k)), k], 1e-300)))
        return m.log_density(frame[name], X, draw)

    # ---- questions

    def ask(self, name, given, draw=None, fine=60, coarse=15):
        """Chances for one column given any others. Unknown columns and empty cells are summed over.

        An empty cell counts as unknown unless the column already had empty cells when the system was built.
        """
        given = given.reset_index(drop=True)
        known = [c for c in self.order if c in given.columns and c != name]
        col = self.columns[name]
        support, edges = self._support(name, fine)
        P = np.zeros((len(given), len(support)))
        empty = np.zeros((len(given), len(known)), bool)
        for i, c in enumerate(known):
            empty[:, i] = given[c].isna().to_numpy() & (not self.columns[c].has_gaps)
        for pattern in np.unique(empty, axis=0):
            rows = np.flatnonzero((empty == pattern).all(1))
            have = [c for c, e in zip(known, pattern) if not e]
            P[rows] = self._sum_over(name, given.iloc[rows], have, draw, fine, coarse)
        return Answer(col, P, support, edges)

    def _support(self, name, slices):
        col = self.columns[name]
        if col.kind != "number":
            return col.levels, None
        q = np.linspace(0, 1, slices + 1)
        e = np.unique(np.interp(q, np.linspace(0, 1, len(col.quantiles)), col.quantiles))
        e = np.r_[col.low, e[1:-1], col.high]
        for at in self.models[name].piles:  # a pile gets a slice of its own
            e = np.unique(np.r_[e, at - 1e-7 * max(1, abs(at)), at])
        return list((e[1:] + e[:-1]) / 2), e

    def _slice_chances(self, name, frame, edges, draw):
        X, _ = self._inputs(name, frame)
        F = self.models[name].cdf(edges, X, draw)
        F[:, 0], F[:, -1] = 0.0, 1.0
        return np.maximum(np.diff(F, axis=1), 1e-300)

    def _draw(self, c, frame, rng):
        """One made-up value per row for a column, given the earlier ones."""
        X, earlier = self._inputs(c, frame)
        m = self.models[c]
        if isinstance(m, Valley):
            return m.draw_values(X, rng)
        P = m.chances(X, self._place(frame, earlier))
        k = np.minimum((np.cumsum(P, 1) < rng.uniform(size=len(P))[:, None]).sum(1), P.shape[1] - 1)
        return np.array(self.columns[c].levels, dtype=object if self.columns[c].kind == "label" else float)[k]

    def _sum_over(self, name, given, have, draw, fine, coarse, most=200_000):
        """Chances for `name`, summed over every value of the unknown columns.

        The sum is exact, with numbers cut into slices. With more than `most` combinations per row, the
        unknown columns are drawn from the system instead, always with the same random numbers.
        """
        used = self.order[: max(self.order.index(c) for c in [name, *have]) + 1]
        hidden = [c for c in used if c != name and c not in have]
        support, slices = self._support(name, fine)
        K, last = len(support), used[-1] == name  # nothing known comes after the target
        grid = {} if last else {name: (support, slices)}
        grid |= {c: self._support(c, coarse) for c in hidden}
        S = int(np.prod([len(v) for v, _ in grid.values()]))
        rng = None
        if S > most:
            grid, rng = {} if last else {name: (support, slices)}, np.random.default_rng(0)
            S = 2000 if last else K * 300
        shape = [len(v) for v, _ in grid.values()] + ([S // (1 if last else K)] if rng else [])
        spots = dict(zip(grid, np.unravel_index(np.arange(S), shape or [1])))
        n, out = len(given), np.zeros((len(given), K))
        size = max(1, most // S)
        for start in range(0, n, size):
            part = given.iloc[start : start + size]
            m = len(part)
            frame, total = {}, np.zeros(m * S)
            self._rows = m * S
            for c in used:
                if c in grid:
                    values, edges = grid[c]
                    k = np.tile(spots[c], m)
                    if edges is None:
                        X, earlier = self._inputs(c, frame)
                        P = self.models[c].chances(X, self._place(frame, earlier), draw)
                    else:
                        P = self._slice_chances(c, frame, edges, draw)
                    total += np.log(np.maximum(P[np.arange(m * S), k], 1e-300))
                    frame[c] = np.asarray(values)[k]
                elif c in hidden:
                    frame[c] = self._draw(c, frame, rng)
                elif c != name:
                    frame[c] = np.repeat(part[c].to_numpy(), S)
                    total += self._log_chance(c, frame, draw)
            W = total.reshape(m, S)
            W = np.exp(W - W.max(1, keepdims=True))
            if last:
                if slices is None:
                    X, earlier = self._inputs(name, frame)
                    P = self.models[name].chances(X, self._place(frame, earlier), draw)
                else:
                    P = self._slice_chances(name, frame, slices, draw)
                T = np.einsum("ij,ijk->ik", W, P.reshape(m, S, K))
            else:
                T = W.reshape(m, K, -1).sum(2)
            out[start : start + size] = T / T.sum(1, keepdims=True)
        return out

    def sample(self, n, seed=0):
        """Made-up rows from the system. No real row is stored, so none is copied."""
        rng = np.random.default_rng(seed)
        frame = {}
        self._rows = n
        for c in self.order:
            frame[c] = self._draw(c, frame, rng)
        return pd.DataFrame(frame)

    def effect(self, state, name, before, after, rows=2000, level=0.95):
        """How the share of a state moves when one input goes from `before` to `after`, the others held fixed.

        The share is that of the state's last column (in the order of the energy) among rows that meet its
        other conditions. This describes the table. It does not prove cause.
        """
        target = max(state, key=self.order.index)
        if self.order.index(name) > self.order.index(target):
            raise ValueError(f"{name} comes after {target} in the energy; build with {target} last to ask this")
        others = {c: want for c, want in state.items() if c != target and c != name}
        base, seed = pd.DataFrame(), 1
        while len(base) < rows and seed < 50:
            more = self.sample(rows, seed=seed)
            base, seed = pd.concat([base, more[inside(more, others)]]), seed + 1
        base = base.iloc[:rows][self.order[: self.order.index(target)]]

        def change(d):
            now, then = (self.ask(target, base.assign(**{name: v}), d).chance(state[target]) for v in (after, before))
            return float(np.mean(now - then))

        draws = [change(d) for d in range(self.draws)]
        a = (1 - level) / 2
        return change(None), *np.quantile(draws, [a, 1 - a])

    # ---- saving

    def save(self, path):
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

        meta = pack({k: v for k, v in self.__dict__.items() if not k.startswith("_")}, "s")
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load(path):
    """Read a saved system. Nothing in the file is executed."""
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


def build(table, last=None, groups=None, time=False, plain=False, logs=True, draws=100, seed=0, only_last=False):
    """Build a system from a table, with no settings to choose.

    last:   the column (or columns) to put last in the energy. The default keeps the table's order.
    groups: labels of rows that belong together, such as people in one firm.
    time:   True when rows are in time order.
    plain:  only the straight valley, which reproduces ordinary regression and logit exactly.
    only_last: fit the last column alone. Each column is fitted separately, so its fit is the same.
    """
    s = System()
    s.n, s.draws, s.plain = len(table), draws, plain
    s.columns, s.models, s.report = {}, {}, {}
    table = table.reset_index(drop=True)
    tail = [last] if isinstance(last, str) else list(last or [])
    s.order = [c for c in table.columns if c not in tail] + tail
    rng = np.random.default_rng(seed)
    fold = _folds(s.n, groups, time, seed)
    if time:
        unit = np.arange(s.n) // max(1, round(s.n ** (1 / 3)))
    else:
        unit = np.arange(s.n) if groups is None else np.unique(groups, return_inverse=True)[1]
    weights = rng.exponential(size=(unit.max() + 1, draws))[unit] - 1  # Bayesian bootstrap of rows, groups or blocks
    frame = {}
    s._rows = s.n
    for j, c in enumerate(s.order):
        col = s.columns[c] = Column(c, table[c], logs and not plain)
        frame[c] = table[c].to_numpy()
        if col.kind == "number":
            x = pd.Series(frame[c]).dropna().to_numpy(float)
            col.quantiles = np.quantile(x, np.linspace(0, 1, 101))
            reach = 3 * x.std()
            col.low, col.high = float(x.min() * 0.2 if col.log else x.min() - reach), float(x.max() * 5 if col.log else x.max() + reach)
        earlier = s.order[:j]
        if only_last and j < len(s.order) - 1:
            continue
        designs = {}

        def design(rich, earlier=earlier, designs=designs):
            if rich not in designs:
                designs[rich] = s._design(frame, earlier, rich)
            return designs[rich]

        richness = ["line"] if plain or not earlier else ["line", "bends", "crosses"]
        richness = [r for r in richness if r == "line" or design(r).shape[1] <= min(s.n / 5, 400)]
        have = ~pd.isna(table[c]).to_numpy()
        fit = _fit_steps if col.kind != "number" else _fit_number
        s.models[c], s.report[c] = fit(s, col, frame, earlier, design, richness, fold, have, weights, plain)
    return s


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


def _choose_logit(design, richness, k, K, fold, plain):
    """Richness and ridge by held-out log chance. Returns the choice and its held-out chances."""
    n = len(k)
    rows = np.arange(n)
    shares = np.empty((n, K))
    for f in np.unique(fold):
        shares[fold == f] = (np.bincount(k[fold != f], minlength=K) + 0.5) / ((fold != f).sum() + 0.5 * K)
    best = ("line", np.inf, shares)
    if plain:
        return "line", 0.0, shares
    score = np.log(shares[rows, k])
    for rich in richness:
        X = design(rich)
        if X.shape[1] == 1:
            continue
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
            if previous is not None and new.mean() < previous:
                break
            previous = new.mean()
    return best


def _fit_steps(s, col, frame, earlier, design, richness, fold, have, weights, plain):
    k = col.codes(frame[col.name])[have]
    K = len(col.levels)
    pick = lambda rich: design(rich)[have]  # noqa: E731
    rich, ridge, P = _choose_logit(pick, richness, k, K, fold[have], plain)
    X = pick(rich)
    B = fit_logit(X, k, K, ridge)
    parts = dict(B=B, B_draws=_draw_logit(X, B, k, ridge, weights[have]), rich=[rich])
    parts |= dict(a=np.inf, places=np.zeros(0, np.int64), visits=np.zeros((0, K)))
    place = None if plain or not earlier else s._place(frame, earlier)
    note = dict(terms=rich, ridge=ridge)
    if place is not None:
        place = place[have]
        rows = np.arange(len(k))
        held = np.zeros((len(k), K))
        for f in np.unique(fold[have]):
            tr, te = fold[have] != f, fold[have] == f
            u, i = np.unique(place[tr], return_inverse=True)
            n = np.zeros((len(u), K))
            np.add.at(n, (i, k[tr]), 1)
            at = np.minimum(np.searchsorted(u, place[te]), len(u) - 1)
            held[te] = np.where((u[at] == place[te])[:, None], n[at], 0)
        score = np.log(np.maximum(P[rows, k], 1e-300))
        for a in (300.0, 100.0, 30.0, 10.0, 3.0):
            new = np.log(np.maximum(((held + a * P) / (held.sum(1, keepdims=True) + a))[rows, k], 1e-300))
            if _better(new, score):
                parts["a"], score = a, new
        if np.isfinite(parts["a"]):
            u, i = np.unique(place, return_inverse=True)
            parts["visits"] = np.zeros((len(u), K))
            np.add.at(parts["visits"], (i, k), 1)
            parts["places"] = u
        note["visits worth"] = parts["a"]
    return Steps(col, **parts), note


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


def _fit_number(s, col, frame, earlier, design, richness, fold, have, weights, plain):
    y = np.asarray(frame[col.name], float)[have]
    fold, weights = fold[have], weights[have]
    pick = lambda rich: design(rich)[have]  # noqa: E731
    value, count = np.unique(y, return_counts=True)
    piles = [] if plain else [float(v) for v in value[count >= max(PILE * len(y), 10)]]
    pile = np.zeros(len(y), int)
    for i, at in enumerate(piles):
        pile[y == at] = i + 1
    parts = dict(piles=piles)
    note = {}
    if piles:
        rich_p, ridge_p, _ = _choose_logit(pick, richness, pile, len(piles) + 1, fold, plain)
        X = pick(rich_p)
        parts["P"] = fit_logit(X, pile, len(piles) + 1, ridge_p)
        parts["P_draws"] = _draw_logit(X, parts["P"], pile, ridge_p, weights)
        note["piles at"] = piles
    else:
        rich_p = "line"
        parts["P"], parts["P_draws"] = np.zeros((1, 0)), np.zeros((weights.shape[1], 1, 0))
    free = pile == 0
    t, f, w = col.scale(y[free]), fold[free], weights[free]
    n = len(t)

    # where the bottom of the valley is
    best, resid = None, None
    for rich in richness:
        X = pick(rich)[free]
        for ridge in (0.0,) if plain else (*RIDGES, 0.0):
            if ridge == 0 and not plain and n < 3 * X.shape[1]:
                continue
            e = np.empty(n)
            for k in np.unique(f):
                e[f == k] = t[f == k] - X[f == k] @ fit_line(X[f != k], t[f != k], ridge)
            if best is None or (rich == best[0] and (e**2).mean() < (resid**2).mean()) or _better(-(e**2), -(resid**2)):
                best, resid = (rich, ridge), e

    # its shape, measured around the line, or in place when the states sit at fixed values
    shape, score, shape_note = _fit_shape(lambda q: pick(q)[free], resid, f, w, richness, earlier, plain)
    if not plain and earlier:
        level = np.empty(n)
        for k in np.unique(f):
            level[f == k] = t[f == k] - t[f != k].mean()
        other, new, other_note = _fit_shape(lambda q: pick(q)[free], level, f, w, richness, earlier, plain)
        if len(other["edges"]) and _better(new, score):
            best, resid, shape, shape_note = ("level", 0.0), level, other, other_note
    parts |= shape
    rich_b, ridge_b = best
    X = pick(rich_b)[free]
    b = fit_line(X, t, ridge_b)
    e = t - X @ b
    parts["b"] = b
    if plain:
        parts["s"] = float(np.sqrt((e**2).mean()))
    A = X.T @ X
    A[np.diag_indices_from(A)] += ridge_b * (np.arange(len(A)) > 0) + 1e-10 * np.trace(A) / len(A)
    parts["b_draws"] = b + np.linalg.solve(A, X.T @ (w * e[:, None])).T
    parts["s_draws"] = parts["s"] * np.sqrt(np.maximum(1 + (w * (e**2)[:, None]).mean(0) / (e**2).mean(), 1e-6))
    parts["rich"] = [rich_b, parts.pop("rich_r"), rich_p]
    return Valley(col, **parts), note | dict(line=rich_b, ridge=ridge_b) | shape_note


def _fit_shape(pick, resid, f, w, richness, earlier, plain):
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
    parts = dict(s=s, edges=np.zeros(0), R=np.zeros((1, 0)), R_draws=np.zeros((w.shape[1], 1, 0)), rich_r="line")
    parts["base"], parts["base_cdf"] = _curve(r, *best)
    note = dict(base=f"{best[0]:.0%} smoothed visits")
    score = score - np.log(s)  # back to the scale of the column, so that two versions can be compared
    if plain or not earlier or n < 100:
        return parts, score, note

    # cells of equal numbers of rows, with cuts moved onto the ridges between valleys
    m = int(np.clip(np.sqrt(n) / 2, 8, 16))
    ridges = np.array(wells(r, where=True)[1])
    level = np.arange(1, m) / m
    at = np.searchsorted(np.sort(r), ridges) / n
    level = level[(np.abs(level[:, None] - at) > 0.5 / m).all(1)]
    edges = np.sort(np.r_[np.quantile(r, level), ridges])
    cell = np.searchsorted(edges, r, side="left")
    m = len(edges) + 1
    rich, ridge, P = _choose_logit(pick, [q for q in richness if q != "crosses"], cell, m, f, plain)
    base = np.empty((n, m))
    for k in np.unique(f):
        F = np.interp(edges, g, _curve(r[f != k], *best)[1])
        base[f == k] = np.diff(np.r_[0.0, F, 1.0])
    rows = np.arange(n)
    gain = np.log(P[rows, cell]) - np.log(np.maximum(base[rows, cell], 1e-12))
    if np.isfinite(ridge) and _better(score + gain, score):
        X = pick(rich)
        parts |= dict(edges=edges, R=fit_logit(X, cell, m, ridge), rich_r=rich)
        parts["R_draws"] = _draw_logit(X, parts["R"], cell, ridge, w)
        note["shape"] = f"{m} cells, {len(ridges)} ridges, {rich}, ridge {ridge:g}"
        score = score + gain
    return parts, score, note


# ---------------------------------------------------------------- the page that replaces the regression table


def page(system, table, states, moves=(), ways=None, cells=4):
    """One line per named state.

    states: {name: {column: value, list of values, or (low, high]}}
    moves:  [(column, before, after)], how the share of each state moves with that input.
    ways:   {name: (ways into the state, ways into everything else)} when somebody knows them.

    room:   how many different kinds of row are really seen inside, out of those seen in the whole table.
            Numbers are cut into `cells` equal groups to make the kinds.
    pull:   log odds beyond the ways. Without a count the cause is "not settled".
    """
    kinds = np.zeros(len(table), np.int64)
    for c in system.order:
        col, v = system.columns[c], table[c]
        k = pd.qcut(v, cells, labels=False, duplicates="drop").fillna(-1).to_numpy() if col.kind == "number" else col.codes(v)
        kinds = kinds * (int(k.max()) + 2) + (k + 1).astype(np.int64)
    everything = room(kinds)
    lines = []
    for name, state in states.items():
        here = inside(table, state)
        n, N = int(here.sum()), len(table)
        s = split((n, N - n), None if ways is None or name not in ways else ways[name])
        low, high = 1 / (1 + np.exp(-(s.total + np.array([-1.96, 1.96]) * s.error)))
        line = dict(
            state=name,
            rows=n,
            share=n / N,
            share_low=low,
            share_high=high,
            cause=s.cause,
            ways=s.ways,
            pull=s.pull,
            break_even=s.break_even,
            room=room(kinds[here]),
            room_all=everything,
        )
        for column, before, after in moves:
            if column in state or system.order.index(column) > max(system.order.index(c) for c in state):
                continue
            m, lo, hi = system.effect(state, column, before, after)
            line |= {f"{column} {before}->{after}": m, f"{column} low": lo, f"{column} high": hi}
        lines.append(line)
    return pd.DataFrame(lines)
