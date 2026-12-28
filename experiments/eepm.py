"""Research prototype of the EEPM weights (section 4.3 of the research plan).

For a query x the weights solve

    min over w >= 0, sum(w) = 1 of
        ( G * ||sum_i w_i (X_i - x)|| + sum_i w_i * delta_i )**2
        + sum_i v_i * w_i**2  +  eta * sum_i w_i * log(w_i / m_i)

with delta_i = M/2 * ||X_i - x||^2 by default and v_i = 1 / visits_i. Everything
is in units of the noise standard deviation, so G and M mean G/sigma and M/sigma.
The entropy term is off unless eta > 0.

This is experiment code, not the planned library.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _exact_kappa(s, v):
    """Root of sum((kappa - s)_+ / v) = 1, by monotone Newton steps from above."""
    kappa = np.min(s + v)
    for _ in range(200):
        a = b = 0.0
        for i in range(len(s)):
            if s[i] < kappa:
                a += 1 / v[i]
                b += s[i] / v[i]
        new = (1 + b) / a
        if new >= kappa - 1e-15 * (1 + abs(kappa)):
            return new
        kappa = new
    return kappa


@njit(cache=True)
def _entropy_weight(t, v, eta, logm):
    """Solve 2 v w + eta (log(w/m) + 1) = 2 t for w, through u = log w."""
    c = 2 * t / eta - 1 + logm
    a = 2 * v / eta
    u = min(c, np.log(max(c, 1e-300) / a) if c > 1 else c)
    for _ in range(60):
        e = a * np.exp(u)
        step = (u + e - c) / (1 + e)
        u -= step
        if abs(step) < 1e-13 * (1 + abs(u)):
            break
    return np.exp(u)


@njit(cache=True)
def _certificate(y, C, h, v, G, p, eta, logm, s):
    """Feasible weights from a dual point, with their relative duality gap."""
    n, lam = C.shape[0], y[p]
    w, dual = np.empty(n), -lam * lam
    if eta > 0:
        kappa = y[p + 1]
        dual += 2 * kappa
        for i in range(n):
            t = kappa - s[i]
            w[i] = _entropy_weight(t, v[i], eta, logm[i])
            dual += v[i] * w[i] ** 2 - 2 * t * w[i]
            if w[i] > 0:
                dual += eta * w[i] * (np.log(w[i]) - logm[i])
    else:
        kappa = _exact_kappa(s, v)
        for i in range(n):
            w[i] = max(kappa - s[i], 0.0) / v[i]
            dual += w[i] * (2 * s[i] + v[i] * w[i])
    w = w / np.sum(w)
    imbalance = primal = bias = 0.0
    for j in range(p):
        r = 0.0
        for i in range(n):
            r += w[i] * C[i, j]
        imbalance += r * r
    for i in range(n):
        bias += w[i] * h[i]
        primal += v[i] * w[i] ** 2
        if eta > 0 and w[i] > 0:
            primal += eta * w[i] * (np.log(w[i]) - logm[i])
    primal += (G * np.sqrt(imbalance) + bias) ** 2
    return w, primal, dual, kappa


@njit(cache=True)
def solve(A, h, v, G, eta, logm, tol):
    """Return (weights, relative duality gap, kappa, dual point).

    A is X - x with one row per observation, h is the mismatch delta.

    Primal-dual interior point method. The slacks s_i keep the weights positive, and the
    vector u with |u| < 1 stands for the direction of the imbalance r = A'w, so nothing
    breaks when the weights balance exactly. Each step solves p + 2 linear equations.
    """
    n = A.shape[0]
    p = A.shape[1] if G > 0 else 0
    C = np.empty((n, p + 1))
    unit = np.inf
    for i in range(n):
        r2 = 0.0
        for j in range(p):
            C[i, j] = A[i, j]
            r2 += A[i, j] ** 2
        C[i, p] = h[i]
        unit = min(unit, (G * np.sqrt(r2) + h[i]) ** 2 + v[i])

    # start from weights that already prefer rows with little mismatch
    w = np.empty(n)
    for i in range(n):
        r2 = 0.0
        for j in range(p):
            r2 += C[i, j] ** 2
        w[i] = 1 / (v[i] * (1 + ((G * np.sqrt(r2) + h[i]) ** 2 + v[i]) / unit))
    w /= np.sum(w)
    u, r = np.zeros(p), np.zeros(p)
    slack, grad, b, dw = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    mu, kappa, B, step = 0.0, 0.0, 0.0, 1.0
    best_w, best_gap, best_kappa, best_y = w.copy(), np.inf, 0.0, np.zeros(p + 1)
    score = np.empty(n)
    for iteration in range(80):
        r[:] = 0.0
        bias = 0.0
        for i in range(n):
            for j in range(p):
                r[j] += w[i] * C[i, j]
            bias += w[i] * h[i]
        eps = 0.0
        size = np.sqrt(np.sum(r * r))
        if p > 0:
            if iteration == 0:
                eps = size + 1e-12
            else:
                eps = max(n * mu / (2 * G * B), 1e-14 * (1 + size))
        rho = np.sqrt(size * size + eps * eps)
        if iteration == 0 and p > 0:
            u[:] = 0.5 * r / rho
        B = G * rho + bias if p > 0 else bias
        gamma, beta = np.ones(p + 1), np.ones(p + 1)
        gamma[:p] = G * u
        if p > 0:
            beta[:p] = G * r / rho
        for i in range(n):
            t = 0.0
            for j in range(p + 1):
                t += C[i, j] * gamma[j]
            grad[i] = 2 * B * t + 2 * v[i] * w[i]
            if eta > 0:
                grad[i] += eta * (np.log(w[i]) - logm[i] + 1)
            score[i] = B * t
        if iteration == 0:
            low, spread = np.min(grad), 0.0
            for i in range(n):
                spread += w[i] * (grad[i] - low)
            kappa = (low - max(spread, 1e-3 * (abs(low) + unit))) / 2
            slack[:] = grad - 2 * kappa
        mu = np.dot(w, slack) / n

        # certificate at the dual point (lambda, z) = (B, B G u)
        y = np.empty(p + 1)
        y[:p], y[p] = B * G * u, B
        if eta > 0:
            y2 = np.empty(p + 2)
            y2[: p + 1], y2[p + 1] = y, kappa
            cw, primal, dual, ck = _certificate(y2, C, h, v, G, p, eta, logm, score)
        else:
            cw, primal, dual, ck = _certificate(y, C, h, v, G, p, eta, logm, score)
        gap = (primal - dual) / max(abs(primal), 1e-300)
        if gap < best_gap:
            best_w, best_gap, best_kappa, best_y = cw, gap, ck, y
        if best_gap <= tol:
            break

        target = mu * (0.1 if step > 0.8 else 0.4)
        lag = r / rho - u if p > 0 else r
        M = 2 * np.outer(gamma, beta)
        for a in range(p):
            M[a, a] += 2 * B * G / rho
            for c in range(p):
                M[a, c] -= 2 * B * G * u[a] * r[c] / rho**2
        m = p + 1
        K, k1, kb = np.zeros((m, m)), np.zeros(m), np.zeros(m)
        s11 = s1b = 0.0
        short = 1 - np.sum(w)
        for i in range(n):
            d = 1 / (2 * v[i] + (slack[i] + eta) / w[i])
            t = 0.0
            for j in range(p):
                t += C[i, j] * lag[j]
            b[i] = 2 * kappa - grad[i] + target / w[i] - 2 * B * G * t
            s11 += d
            s1b += d * b[i]
            for a in range(m):
                ca = d * C[i, a]
                k1[a] += ca
                kb[a] += ca * b[i]
                for c in range(a + 1):
                    K[a, c] += ca * C[i, c]
        for a in range(m):
            for c in range(a):
                K[c, a] = K[a, c]
        S, rhs = np.eye(m + 1), np.empty(m + 1)
        S[:m, :m] += K @ M
        S[:m, m] = -2 * k1
        S[m, :m] = -(k1 @ M)
        S[m, m] = 2 * s11
        rhs[:m], rhs[m] = kb, short - s1b
        # equilibrate, because covariate gaps and mismatches can differ by many orders
        for a in range(m + 1):
            top = np.max(np.abs(S[a]))
            S[a] /= top
            rhs[a] /= top
        if not np.all(np.isfinite(S)) or not np.all(np.isfinite(rhs)):
            break
        sol = np.linalg.solve(S, rhs)
        q, dk = sol[:m], sol[m]
        push = M @ q
        limit = 1.0 / 0.995
        for i in range(n):
            d = 1 / (2 * v[i] + (slack[i] + eta) / w[i])
            t = 0.0
            for a in range(m):
                t += C[i, a] * push[a]
            dw[i] = d * (b[i] + 2 * dk - t)
            ds = target / w[i] - slack[i] - slack[i] / w[i] * dw[i]
            if dw[i] < 0:
                limit = min(limit, -w[i] / dw[i])
            if ds < 0:
                limit = min(limit, -slack[i] / ds)
        du = np.zeros(p)
        if p > 0:
            inner = np.dot(r, q[:p]) / rho
            du = lag + (q[:p] - u * inner) / rho
        step = min(1.0, 0.995 * limit)
        for i in range(n):
            ds = target / w[i] - slack[i] - slack[i] / w[i] * dw[i]
            w[i] += step * dw[i]
            slack[i] += step * ds
        kappa += step * dk
        # if u would leave the unit ball, pull back u alone rather than shorten every step
        room = 1 - np.sqrt(np.sum(u * u))
        u += step * du
        length = np.sqrt(np.sum(u * u))
        if length >= 1 - 0.1 * room:
            u *= (1 - 0.1 * room) / length
    return best_w, best_gap, best_kappa, best_y


@njit(cache=True)
def predict(X, Y, c, Q, own, G, M, eta, logm, near, tol):
    """Predict Y (n x k) at each row of Q. own[q] is a row to leave out, or -1.

    Solves on the `near` closest rows first. That answer is exact when no excluded
    row would enter (its score is at least kappa); otherwise the rows that would are added.
    """
    n, p = X.shape
    out, gaps, ess = np.empty((len(Q), Y.shape[1])), np.empty(len(Q)), np.empty(len(Q))
    for q in range(len(Q)):
        d2 = np.zeros(n)
        for j in range(p):
            d2 += (X[:, j] - Q[q, j]) ** 2
        keep = np.arange(n)
        if own[q] >= 0:
            keep = keep[keep != own[q]]
        screened = eta == 0 and len(keep) > near
        if screened:
            cut = np.partition(d2[keep], near)[near]
            use = keep[d2[keep] <= cut]
        else:
            use = keep
        while True:
            A = X[use] - Q[q]
            w, gap, kappa, y = solve(A, M / 2 * d2[use], 1 / c[use], G, eta, logm[use], tol)
            if not screened or len(use) == len(keep):
                break
            score = y[len(y) - 1] * M / 2 * d2
            for j in range(len(y) - 1):
                score += y[j] * (X[:, j] - Q[q, j])
            inside = np.zeros(n, np.bool_)
            inside[use] = True
            enters = np.zeros(n, np.bool_)
            for i in keep:
                enters[i] = not inside[i] and score[i] < kappa
            if not np.any(enters):
                break
            use = np.flatnonzero(inside | enters)
        gaps[q] = gap
        ess[q] = 1 / np.sum(w * w / c[use]) if len(use) else np.nan
        for k in range(Y.shape[1]):
            out[q, k] = np.dot(w, Y[use, k])
    return out, gaps, ess


GAP_LIMIT = 1e-3


def predict_checked(*args):
    """predict(), refusing to return any answer whose optimality gap is not small."""
    f, gap, ess = predict(*args)
    if not np.all(gap <= GAP_LIMIT):
        raise RuntimeError(f"{np.sum(~(gap <= GAP_LIMIT))} of {len(gap)} solves missed the gap limit, worst {np.nanmax(gap):.1e}")
    return f, gap, ess


GRID_G = 2.0 ** np.arange(-5, 6)
GRID_M = 2.0 ** np.arange(-5, 8)
STARTS = ((1.0, 1.0), (1 / 32, 4.0), (32.0, 128.0))  # together these found the best pair in 30 of 30 synthetic tests


class EEPM:
    """EEPM regression with leave-one-out tuning of G/sigma and M/sigma.

    visits: number of independent visits each row stands for (default 1).
    entropy: tune the strength of a pull toward the reference m as well.
    reference: m, one value per row (default uniform over rows).
    """

    def __init__(self, entropy=False, tune_on=1000, near=400, seed=0, tol=1e-6):
        self.entropy, self.tune_on, self.near, self.seed, self.tol = entropy, tune_on, near, seed, tol

    def _scale(self, X):
        return (np.asarray(X, float) - self.mean_) / self.sd_

    def _loss(self, G, M, eta):
        key = (G, M, eta)
        if key not in self.path_:
            f, _, _ = predict_checked(self.X, self.Y, self.c, self.X[self.q], self.q, G, M, eta, self.logm, self.near, 1e-5)
            w = self.score_weight[self.q]
            self.path_[key] = float(np.sum(w[:, None] * (self.Y[self.q] - f) ** 2 / self.vy) / np.sum(w))
        return self.path_[key]

    def _search(self, best):
        """Search over G and M with the entropy strength held fixed.

        G and M are moved one at a time. When neither move helps, both are moved together, because
        a larger G often pays only with a larger M. The search ends when that does not help either.
        """
        for _ in range(12):
            before = best
            for k, grid in ((1, GRID_M), (0, GRID_G)):
                cand = [tuple(g if j == k else best[j] for j in range(3)) for g in _neighbours(grid, best[k])]
                best = min(cand + [best], key=lambda a: self._loss(*a))
            if best == before:
                both = [(g, m, best[2]) for g in _neighbours(GRID_G, best[0]) for m in _neighbours(GRID_M, best[1])]
                best = min(both + [best], key=lambda a: self._loss(*a))
                if best == before:
                    break
        return best

    def fit(self, X, y, visits=None, use_visits=True, reference=None, fixed=None):
        """fixed: (G/sigma, M/sigma, eta) chosen elsewhere, which skips the tuning."""
        X = np.asarray(X, float)
        n = len(X)
        count = np.ones(n) if visits is None else np.asarray(visits, float)
        self.mean_ = np.average(X, axis=0, weights=count)
        sd = np.sqrt(np.average((X - self.mean_) ** 2, axis=0, weights=count))
        self.sd_ = np.where(sd > 0, sd, 1)
        self.X = self._scale(X)
        self.Y = np.asarray(y, float).reshape(n, -1)
        self.vy = self.Y.var(axis=0) + 1e-300
        self.c = count if use_visits else np.ones(n)
        self.score_weight = count if use_visits else np.ones(n)
        m = np.ones(n) if reference is None else np.asarray(reference, float)
        self.logm = np.log(m / m.sum())
        rng = np.random.default_rng(self.seed)
        self.q = np.arange(n) if n <= self.tune_on else np.sort(rng.choice(n, self.tune_on, replace=False))
        self.path_ = {}
        if fixed is not None:
            self.best_ = tuple(fixed)
            return self
        best = start = min((self._search((*s, 0.0)) for s in STARTS), key=lambda a: self._loss(*a))
        if self.entropy:  # entropy flattens the weights, so G and M are tuned again for each strength
            for eta in (1e-3, 1e-2, 1e-1, 1.0):
                start = self._search((start[0], start[1], eta))
                best = min(best, start, key=lambda a: self._loss(*a))
        self.best_ = best
        return self

    def predict(self, Xq):
        Q = self._scale(Xq)
        f, self.gap_, self.ess_ = predict_checked(
            self.X, self.Y, self.c, Q, -np.ones(len(Q), np.int64), *self.best_, self.logm, self.near, self.tol)
        return f[:, 0] if f.shape[1] == 1 else f


def _neighbours(grid, at):
    """Three steps either way on the grid. The search moves on if the best is at an end."""
    k = int(np.argmin(abs(grid - at)))
    return grid[max(k - 3, 0): k + 4]


@njit(cache=True)
def mismatch_only(D, strength, tol=1e-12):
    """EEPM weights when only mismatch counts (G = 0), one row of D per query.

    delta = strength * D and every row is one visit. Solves for lambda = sum(w * delta).
    """
    W = np.zeros_like(D)
    one = np.ones(D.shape[1])
    for q in range(D.shape[0]):
        h = strength * (D[q] - D[q].min())  # a common shift is added back below
        base = strength * D[q].min()
        lo, hi = base, base + h.max()
        for _ in range(100):
            lam = (lo + hi) / 2
            s = lam * h
            kappa = _exact_kappa(s, one)
            w = np.maximum(kappa - s, 0.0)
            b = base + np.sum(w * h)
            if b > lam:
                lo = lam
            else:
                hi = lam
            if hi - lo <= tol * (1 + hi):
                break
        W[q] = w / w.sum()
    return W
