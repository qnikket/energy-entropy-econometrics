"""Counting tools: how much of a state is ways, how much is pull, and what goes together.

    log odds of A against B = log(ways into A / ways into B) + pull

The number of ways always comes from the caller. Without it nothing here names a cause.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats
from scipy.ndimage import gaussian_filter1d

# ---------------------------------------------------------------- ways or pull


@dataclass
class Split:
    total: float  # log odds, or the change in log odds between two situations
    error: float  # its standard error
    ways: float | None  # the part the count explains
    pull: float | None  # the rest
    cause: str  # "ways", "pull", "both", "cannot tell" or "not settled"
    break_even: float  # how many times the ways would have to grow to explain everything

    @property
    def interval(self):
        """95% interval for the pull. A supplied count is taken as exact, so all error is in the pull."""
        return None if self.pull is None else (self.pull - 1.96 * self.error, self.pull + 1.96 * self.error)


def split(visits, ways=None, error=None):
    """Split the log odds of A against B, or their change between two situations.

    visits: (in A, in B), or two such rows for before and after.
    ways:   the number of ways in the same layout, or None when nobody knows it.
    error:  standard error of the log odds. The default assumes independent visits.

    The verdict looks at the whole 95% interval of the pull:
      ways:        every pull in it is smaller than the part the count explains
      pull:        every pull in it is larger than that part
      both:        the pull is clear, but neither part is clearly the larger one
      cannot tell: the pull may be zero, and it may also be larger than the ways
      not settled: nobody supplied a count
    """
    v = np.atleast_2d(np.asarray(visits, float))
    sign = np.array([1.0]) if len(v) == 1 else np.array([-1.0, 1.0])
    if (v <= 0).any():
        raise ValueError("a state with no visits has no log odds; merge it with a neighbour")
    contrast = lambda t: float(sign @ (np.log(t[:, 0]) - np.log(t[:, 1])))  # noqa: E731
    total = contrast(v)
    error = float(np.sqrt((1 / v).sum())) if error is None else float(error)
    if ways is None:
        return Split(total, error, None, None, "not settled", float(np.exp(total)))
    ways = np.atleast_2d(np.asarray(ways, float))
    if (ways <= 0).any():
        raise ValueError("rows were seen in a state that has no ways into it: the count is wrong")
    w = contrast(ways)
    pull = total - w
    largest = abs(pull) + 1.96 * error
    smallest = max(abs(pull) - 1.96 * error, 0.0)
    cause = "ways" if largest < abs(w) else "pull" if smallest > abs(w) else "both" if smallest > 0 else "cannot tell"
    return Split(total, error, w, pull, cause, float(np.exp(total)))


def price(visits, ways, facts, member=None, tol=1e-12):
    """The price of each fact when chance is proportional to ways * exp(-price * fact).

    visits: visits to each big state.
    ways:   ways into each small state.
    facts:  one row per small state, one column per fact.
    member: which big state each small state belongs to. The default is one each.

    Returns prices, their covariance and the expected visits. With one small state per big state
    this is Poisson regression with log(ways) as the offset.
    """
    n = np.asarray(visits, float)
    ways = np.asarray(ways, float)
    F = np.asarray(facts, float).reshape(len(ways), -1)
    centre, spread = F.mean(0), F.std(0)
    G = (F - centre) / spread
    member = np.arange(len(ways)) if member is None else np.asarray(member)
    N, k = n.sum(), len(n)
    if (n[np.bincount(member, ways, k) == 0] > 0).any():
        raise ValueError("rows were seen in a state that has no ways into it: the count is wrong")

    def state(t):
        a = np.where(ways > 0, np.log(np.where(ways > 0, ways, 1.0)), -np.inf) + G @ t
        p = np.exp(a - a.max())
        p /= p.sum()
        P = np.bincount(member, p, k)
        inside = np.stack([np.bincount(member, p * g, k) for g in G.T], 1) / np.where(P > 0, P, 1)[:, None]
        value = float((n[n > 0] * np.log(P[n > 0])).sum())
        return p, P, inside, value

    t = np.zeros(G.shape[1])
    p, P, inside, value = state(t)
    for _ in range(200):
        gradient = n @ inside - N * (p @ G)
        between = inside - p @ G
        H = N * (between * P[:, None]).T @ between  # expected information
        if gradient @ np.linalg.solve(H, gradient) < tol:
            break
        step = np.linalg.solve(H, gradient)
        for _ in range(60):
            trial = state(t + step)
            if trial[3] >= value - 1e-12 * abs(value):
                break
            step = step / 2
        t, (p, P, inside, value) = t + step, trial
    else:
        raise RuntimeError("the price did not converge")
    return -t / spread, np.linalg.inv(H) / np.outer(spread, spread), N * P


def same_totals(table, rows, columns):
    """The table with new row and column totals and every odds ratio left alone (Deming and Stephan 1940)."""
    t = np.asarray(table, float)
    rows, columns = np.asarray(rows, float) / np.sum(rows), np.asarray(columns, float) / np.sum(columns)
    for _ in range(2_000):
        t = t * (rows / t.sum(1))[:, None]
        t = t * (columns / t.sum(0))
        if np.abs(t.sum(1) - rows).max() < 1e-13:
            return t
    raise RuntimeError("the totals did not settle")


def compare(first, second, draws=2000, seed=0):
    """Why is the state "stays in class i" more common in the second square table than in the first?

    Its log odds change by `total`, which splits exactly into two parts:
      from_totals: the classes grew or shrank, with every odds ratio left alone
      from_pull:   the odds ratios changed, with the totals left alone
    each averaged over the two orders of making the changes. The first table is the user's baseline.

    Two usual measures of pull are given beside it, as changes in logs:
      ratio: observed over expected, n_ii N / (row total * column total)
      odds:  odds of staying after both tables are given equal totals, which only odds ratios can move
    The ratio also moves when only the totals move. `warn` is True when the two give a different
    verdict (rose, fell, not clear) and the gap between them is itself clear.
    """
    rng = np.random.default_rng(seed)
    first, second = np.asarray(first, float), np.asarray(second, float)
    k = len(first)
    logit = lambda t: np.log(t.diagonal() / (t.sum() - t.diagonal()))  # noqa: E731

    def measures(a, b):
        try:  # empty cells do no harm unless they are on the diagonal or make the totals impossible
            return exact(*(t + 0.5 * (t.diagonal() == 0).any() for t in (a, b)))
        except RuntimeError:
            return exact(a + 0.5, b + 0.5)

    def exact(a, b):
        ratio = [np.log(t.diagonal() * t.sum() / (t.sum(1) * t.sum(0))) for t in (a, b)]
        p, q = (same_totals(t, np.ones(k), np.ones(k)).diagonal() * k for t in (a, b))
        a_as_b, b_as_a = same_totals(a, b.sum(1), b.sum(0)), same_totals(b, a.sum(1), a.sum(0))
        totals = (logit(a_as_b) - logit(a) + logit(b) - logit(b_as_a)) / 2
        total = logit(b) - logit(a)
        odds = np.log(q / (1 - q)) - np.log(p / (1 - p))
        return np.array([ratio[1] - ratio[0], odds, total, totals, total - totals])

    seen = measures(first, second)
    again = np.array([measures(rng.poisson(first), rng.poisson(second)) for _ in range(draws)])
    error = again.std(0)
    verdict = lambda x, e: "rose" if x > 1.96 * e else "fell" if x < -1.96 * e else "not clear"  # noqa: E731
    names = ("ratio", "odds", "total", "from_totals", "from_pull")
    out = []
    for i in range(k):
        gap = (again[:, 0, i] - again[:, 1, i]).std()
        line = dict(state=i)
        for j, name in enumerate(names):
            line |= {name: seen[j, i], name + "_error": error[j, i], name + "_says": verdict(seen[j, i], error[j, i])}
        out.append(line | dict(warn=line["ratio_says"] != line["odds_says"] and abs(seen[0, i] - seen[1, i]) > 1.96 * gap))
    return out


class Dial:
    """Learn ways and costs from the same system seen at two or more known settings.

    Chance is proportional to ways * exp(-setting * cost). One setting can never separate the two.
    The ways are assumed not to change with the dial. A sudden change can be caught by `check`.
    A steady change looks exactly like a change in cost and cannot.
    """

    def __init__(self, visits, settings):
        self.n = np.asarray(visits, float)
        self.s = np.asarray(settings, float)
        if len(np.unique(self.s)) < 2:
            raise ValueError("a dial needs at least two different settings")
        L = np.log((self.n + 0.5) / (self.n + 0.5).sum(1, keepdims=True))
        w = np.sqrt(self.n + 0.5)  # each log share is about this precise
        A = np.c_[np.ones(len(self.s)), -self.s]
        k = self.n.shape[1]
        self.solve = np.zeros((k, 2, len(self.s)))  # turns the log shares of one state into its ways and cost
        for j in range(1, k):  # everything is measured against the first state
            weight = np.minimum(w[:, j], w[:, 0])
            self.solve[j] = np.linalg.pinv(A * weight[:, None]) * weight
        self.log_ways, self.cost = np.einsum("jas,sj->aj", self.solve, L - L[:, :1])

    def predict(self, setting):
        a = self.log_ways - setting * self.cost
        p = np.exp(a - a.max())
        return p / p.sum()

    def check(self, visits, setting):
        """P-value for a new setting, allowing for the error in all the learned ones."""
        new = np.asarray(visits, float)
        L = np.log((new + 0.5) / (new + 0.5).sum())
        q = np.log(self.predict(setting))
        gap = (L - L[0]) - (q - q[0])
        c = np.einsum("a,jas->js", np.array([1.0, -setting]), self.solve)  # how each learned setting enters the forecast
        noise = 1 / (self.n + 0.5)
        V = np.diag(1 / (new + 0.5) + (c**2 * noise.T).sum(1)) + 1 / (new[0] + 0.5) + (c * noise[:, 0]) @ c.T
        return float(stats.chi2.sf(gap[1:] @ np.linalg.solve(V[1:, 1:], gap[1:]), len(new) - 1))


# ---------------------------------------------------------------- how many states


@njit(cache=True)
def _bends_up(x, floor, roof):
    """Can a convex curve run between floor and roof? The highest one under the roof is the best try."""
    n = len(x)
    keep = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        while m >= 2:
            a, b = keep[m - 2], keep[m - 1]
            if (roof[b] - roof[a]) * (x[i] - x[b]) < (roof[i] - roof[b]) * (x[b] - x[a]):
                break
            m -= 1
        keep[m] = i
        m += 1
    for j in range(m - 1):
        a, b = keep[j], keep[j + 1]
        for i in range(a, b + 1):
            here = roof[a] + (roof[b] - roof[a]) * (x[i] - x[a]) / max(x[b] - x[a], 1e-300)
            if here < floor[i] - 1e-12:
                return False
    return True


@njit(cache=True)
def dip(x):
    """How far the visits are from any landscape with a single valley. A close relative of the dip
    statistic of Hartigan and Hartigan (1985).

    A single valley means a cumulative curve that bends up until the valley floor and down after it.
    For a distance t, find how far from the left a curve that bends up can stay within t of the visits,
    and how far from the right one that bends down can. The answer is the smallest t at which they meet.
    The one gap where they meet is left free, which their dip does not allow, so this is slightly smaller.
    """
    x = np.sort(x)
    n = len(x)
    if x[0] == x[-1]:
        return 0.5 / n
    mirror = -x[::-1]
    low, high = 0.5 / n, 0.5
    while high - low > 1e-4 * high:
        t = (low + high) / 2
        roof, floor = np.arange(n) / n + t, np.arange(1, n + 1) / n - t
        reach = np.zeros(2, np.int64)
        for side in range(2):  # the falling half is the rising half seen in a mirror
            z = x if side == 0 else mirror
            good, bad = 1, n + 1
            while bad - good > 1:
                mid = (good + bad) // 2
                if _bends_up(z[:mid], floor[:mid], roof[:mid]):
                    good = mid
                else:
                    bad = mid
            reach[side] = good
        if reach[0] + reach[1] >= n:
            high = t
        else:
            low = t
    return high


SIZES = (20, 30, 50, 100, 200, 500, 1000)


@lru_cache(maxsize=None)
def _dips_of_flat(n, draws):
    """Dips of flat samples, the hardest single valley to tell from two."""
    rng = np.random.default_rng(n)
    return np.sort([dip(rng.uniform(size=n)) for _ in range(draws)]) * np.sqrt(n)


def _similar(count):
    """For every value, how far to the left (in positions) the nearest value with at least half as many rows is."""
    out = np.full(len(count), -1)
    stack = []
    for i, c in enumerate(count):
        while stack and count[stack[-1]] < c / 2:
            stack.pop()  # too small for this one, and for any later one that is as large
        out[i] = next((j for j in reversed(stack) if count[j] >= c / 2), -1)
        stack.append(i)
    return out


def spread_out(y, seed=0, log=False):
    """Undo rounding: spread every value over the room between it and its neighbours, then blur it a little.

    Rounded numbers and heaps at round values look like many tiny valleys, and none of them is a state.
    A neighbour is the nearest value with at least half as many rows, so a heap at 500 looks to the heaps at
    450 and 550, not to 501. Neither side gets more than twice the room of the other, so that the edge of a
    state does not fill the ridge beside it. A value with 5% of all rows or more keeps to its plain neighbours.
    The blur is half of the usual kernel width: it shrinks as rows are added and leaves real valleys alone.
    With log=True the spreading is done on the values themselves and the blur on their logs.
    """
    r = np.random.default_rng(seed)
    y = np.sort(np.asarray(y, float))
    v, at, count = np.unique(y, return_inverse=True, return_counts=True)
    if 1 < len(v) < len(y):
        count = np.where(count >= 0.05 * len(y), 1, count)
        left = _similar(count)
        right = len(v) - 1 - _similar(count[::-1])[::-1]
        a = np.where(left >= 0, v - v[left], np.inf) / 2
        b = np.where(right < len(v), v[np.minimum(right, len(v) - 1)] - v, np.inf) / 2
        a, b = np.minimum(a, 2 * np.where(np.isinf(b), a / 2, b)), np.minimum(b, 2 * np.where(np.isinf(a), b / 2, a))
        a, b = np.where(np.isinf(a), 0, a), np.where(np.isinf(b), 0, b)
        if log:
            a = np.minimum(a, v / 2)
        y = y - a[at] + (a + b)[at] * r.uniform(size=len(y))
    y = np.log(y) if log else y
    middle_half = np.subtract(*np.percentile(y, [75, 25])) / 1.34
    return np.sort(y + 0.45 * min(y.std(), middle_half or y.std()) * len(y) ** -0.2 * r.normal(size=len(y)))


def wells(y, level=0.05, draws=1000, seed=0, where=False, log=False):
    """How many separate states a column of numbers has.

    The energy landscape is -log(density), and a state is a valley in it. If a landscape with one valley
    cannot explain the visits, cut at the ridge between the two deepest valleys and look at each side again.
    The count depends on the scale: a column can have two valleys in logs and one in dollars.
    With where=True the ridges are returned too, and with log=True they are in logs.
    """
    y = spread_out(y, seed, log)
    cuts = []

    def look(part, level):
        n = len(part)
        if n < 20 or part[0] == part[-1]:
            return
        flat = _dips_of_flat(max(k for k in SIZES if k <= n), draws)  # sqrt(n) * dip hardly depends on n
        if (1 + (flat >= dip(part) * np.sqrt(n)).sum()) / (draws + 1) > level:
            return
        cut = _ridge(part)
        left, right = part[part <= cut], part[part > cut]
        if min(len(left), len(right)) == 0:
            return
        cuts.append(float(cut))
        look(left, level / 2)
        look(right, level / 2)

    look(y, level)
    return (len(cuts) + 1, sorted(cuts)) if where else len(cuts) + 1


def _ridge(y, grid=512):
    """The lowest point between two peaks, after the least blur that leaves only two."""
    sd = y.std()
    low, high = y[0] - sd, y[-1] + sd
    step = (high - low) / grid
    h = np.bincount(((y - low) / step).astype(int), minlength=grid).astype(float)

    def peaks(blur):
        f = gaussian_filter1d(h, blur, mode="constant", truncate=5)
        d = np.sign(np.diff(f))
        at = np.flatnonzero(d)
        turn = np.flatnonzero((d[at][:-1] > 0) & (d[at][1:] < 0))
        return f, at[turn + 1]

    small, big = 0.5, grid / 2
    for _ in range(18):
        mid = np.sqrt(small * big)
        small, big = (small, mid) if len(peaks(mid)[1]) <= 2 else (mid, big)
    f, top = peaks(big)
    if len(top) < 2:
        return np.median(y)
    between = f[top[0] : top[1] + 1]
    flat = np.flatnonzero(between <= between.min() * (1 + 1e-9))
    return low + (top[0] + flat.mean() + 0.5) * step


# ---------------------------------------------------------------- what goes together


def trending(x):
    """True when a series in time order wanders like a random walk (augmented Dickey-Fuller at 5%)."""
    from statsmodels.tsa.stattools import adfuller

    x = np.asarray(x, float)
    return np.ptp(x) > 0 and adfuller(x, maxlag=4, autolag=None, result_object=False)[1] > 0.05


def _steady_trend(x):
    """True when a straight line in time is clear, allowing for neighbours that resemble each other."""
    n = len(x)
    t = np.linspace(-1, 1, n)
    slope = (t @ x) / (t @ t)
    u = t * (x - x.mean() - slope * t)
    lags = int(4 * (n / 100) ** 0.25) + 1
    spread = u @ u + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k]) for k in range(1, lags + 1))
    return spread > 0 and abs(slope) * (t @ t) > 2.6 * np.sqrt(spread)


def links(X, time=False, groups=None, draws=199, cells=4, level=0.05, seed=0):
    """Which columns go together, with at most `level` chance that an unrelated table raises any alarm.

    Shuffling the columns against each other is a real count of re-pairings, and it answers this
    question only. It does not say whether a state is common through ways or through pull.

    Two measures per pair: a rank correlation, which uses order, and a cell table, which finds bends.
    Rows in time order are shifted in time instead of shuffled. Rows in groups are shuffled as whole
    groups, among groups of the same size, which is exact. When few groups share a size, the signs of
    whole groups are flipped instead, which is close but gives slightly too many alarms, with a warning.
    A wandering series is replaced by its changes, and a series with a steady trend loses it, with a warning.
    """
    X = np.asarray(X, float)
    if np.isnan(X).any():
        raise ValueError("some cells are empty; fill them or drop those rows first")
    rng = np.random.default_rng(seed)
    warnings = []
    if time:
        wander = [j for j in range(X.shape[1]) if trending(X[:, j])]
        if wander:
            warnings.append(f"columns {wander} wander like prices, so every column was replaced by its changes")
            X = np.diff(X, axis=0)
        steady = [j for j in range(X.shape[1]) if _steady_trend(X[:, j])]
        if steady:
            warnings.append(f"columns {steady} have a steady trend, so a straight line in time was taken out of every column")
            T = np.c_[np.ones(len(X)), np.linspace(-1, 1, len(X))]
            X = X - T @ np.linalg.lstsq(T, X, rcond=None)[0]
    n, J = X.shape
    a, b = np.triu_indices(J, 1)
    ranks = np.apply_along_axis(stats.rankdata, 0, X)
    Z = ranks - ranks.mean(0)
    Z /= np.sqrt((Z**2).sum(0))
    basis = []  # orthonormal cell indicators for every column
    for j in range(J):
        edges = np.unique(np.quantile(X[:, j], np.arange(1, cells) / cells))
        D = np.eye(len(edges) + 1)[np.searchsorted(edges, X[:, j], side="left")]
        D = D[:, D.sum(0) > 0][:, 1:]
        q, r = np.linalg.qr(D - D.mean(0)) if D.shape[1] else (np.zeros((n, 0)), None)
        basis.append(q)
    width = [q.shape[1] for q in basis]
    start = np.r_[0, np.cumsum(width)]
    B = np.hstack(basis)
    df = np.array([max(width[i] * width[j], 1) for i, j in zip(a, b)])

    def measure(Z, B):
        rho = (Z.T @ Z)[a, b]
        S = np.add.reduceat(np.add.reduceat((B.T @ B) ** 2, start[:-1], 0), start[:-1], 1)[a, b]
        p = np.minimum(stats.chi2.sf(n * rho**2, 1), stats.chi2.sf(n * S, df))
        return -np.log(np.maximum(p, 1e-300)), rho

    if any(w == 0 for w in width):
        raise ValueError("a column has only one value")
    by_size = {}  # groups of the same size, each as its row numbers
    if groups is not None:
        for rows in pd.Series(np.arange(n)).groupby(np.asarray(groups)).indices.values():
            by_size.setdefault(len(rows), []).append(rows)
    blocks = [np.array(rows) for rows in by_size.values() if len(rows) >= 5]
    if groups is None or 2 * sum(b.size for b in blocks) >= n:

        def new_order():
            if time:
                return np.roll(np.arange(n), rng.integers(n // 10, n - n // 10))
            if groups is None:
                return rng.permutation(n)
            order = np.arange(n)
            for b in blocks:
                order[b] = b[rng.permutation(len(b))]
            return order

        seen, rho = measure(Z, B)
        top = np.empty(draws)
        for d in range(draws):
            order = [new_order() for _ in range(J)]
            shuffled = np.stack([Z[order[j], j] for j in range(J)], 1), np.hstack([basis[j][order[j]] for j in range(J)])
            top[d] = measure(*shuffled)[0].max()
    else:  # flip the sign of whole groups
        warnings.append("few groups share a size, so the false alarm rate is nearer 6-7% than 5%")
        g = np.unique(groups, return_inverse=True)[1]
        m = g.max() + 1
        sums = lambda P: np.stack([np.bincount(g, c, m) for c in P.T], 1)  # noqa: E731
        rank_scores = sums(Z[:, a] * Z[:, b])
        pairs = [sums((basis[i][:, :, None] * basis[j][:, None, :]).reshape(n, -1)) for i, j in zip(a, b)]
        rank_sd = np.sqrt((rank_scores**2).sum(0))
        pair_sd = [np.sqrt((p**2).sum(0)) for p in pairs]

        def flipped(e):
            t = (e @ rank_scores / rank_sd) ** 2
            c = np.array([((e @ p / s) ** 2).sum() for p, s in zip(pairs, pair_sd)])
            q = np.minimum(stats.chi2.sf(t, 1), stats.chi2.sf(c, df))
            return -np.log(np.maximum(q, 1e-300))

        seen, rho = flipped(np.ones(m)), (Z.T @ Z)[a, b]
        top = np.array([flipped(rng.choice([-1.0, 1.0], m)).max() for _ in range(draws)])
    p = (1 + (top[:, None] >= seen).sum(0)) / (draws + 1)
    found = [(int(i), int(j), float(r), float(q)) for i, j, r, q in zip(a, b, rho, p) if q <= level]
    return sorted(found, key=lambda t: t[3]), warnings
