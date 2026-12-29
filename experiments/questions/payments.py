"""Question 2: do borrowers aim at a round monthly payment, or do round payments fall out of round loan sizes?

A payment is an exact formula of the loan size, the rate and the term. Loan sizes are round (1,000, 5,000) and rates
come from a short list, so payments pile up in odd places with nobody aiming at anything.

Counting: inside a cell (same term, rating and quarter) every loan size could have met every rate. The ways to get a
payment are the pairs of size and rate that give it, weighted by how popular each size and each rate is. The pull is
what is left:
    chance of (size, rate) in a cell  =  popularity of the size * popularity of the rate * exp(pull if on target)
This is a Poisson regression with one effect per size and one per rate in every cell. A payment is on target when it
is at most $2 below a multiple of $100, or exactly on it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
WIDTH = 2.0


def payment(size, rate, months):
    m = rate / 12
    return size * m / (1 - (1 + m) ** -months)


def prosper(path):
    """Fixed-price loans (from 20 December 2010), fully funded. The recorded payment is not read."""
    d = pd.read_csv(
        path,
        usecols=[
            "ListingKey",
            "ListingCreationDate",
            "Term",
            "BorrowerRate",
            "LoanOriginalAmount",
            "ProsperRating (Alpha)",
            "PercentFunded",
        ],
        low_memory=False,
    ).drop_duplicates("ListingKey")
    when = pd.to_datetime(d.ListingCreationDate, format="mixed")
    d = d[(when >= "2010-12-20") & (d.PercentFunded >= 1) & (d.BorrowerRate > 0)]
    cell = d.Term.astype(str) + "|" + d["ProsperRating (Alpha)"].fillna("none") + "|" + when[d.index].dt.to_period("Q").astype(str)
    return pd.DataFrame(dict(size=d.LoanOriginalAmount.astype(float), rate=d.BorrowerRate, months=d.Term, cell=cell)).reset_index(drop=True)


def lending_club(path):
    """36-month loans. No date is given, so a cell is a band of one point of interest."""
    d = pd.read_csv(path, usecols=["loan_amnt", "term", "int_rate"]).dropna()
    d = d[d.term.str.contains("36")]
    return pd.DataFrame(
        dict(size=d.loan_amnt.astype(float), rate=d.int_rate / 100, months=36, cell=np.floor(d.int_rate).astype(str))
    ).reset_index(drop=True)


class Cells:
    """All pairs of size and rate that could have met, cell by cell."""

    def __init__(self, d):
        parts, at = [], 0
        self.size, self.rate = np.empty(len(d), int), np.empty(len(d), int)
        self.row_pair = np.empty(len(d), int)
        sizes = rates = 0
        for _, g in d.groupby("cell", sort=False):
            a, i = np.unique(g["size"], return_inverse=True)
            r, j = np.unique(g.rate, return_inverse=True)
            pay = payment(a[:, None], r[None, :], g.months.iloc[0])
            self.row_pair[g.index] = at + i * len(r) + j
            self.size[g.index], self.rate[g.index] = sizes + i, rates + j
            I, J = np.meshgrid(np.arange(len(a)), np.arange(len(r)), indexing="ij")
            parts.append((sizes + I.ravel(), rates + J.ravel(), pay.ravel()))
            sizes, rates, at = sizes + len(a), rates + len(r), at + pay.size
        self.i, self.j, self.pay = (np.concatenate(x) for x in zip(*parts))
        self.sizes, self.rates = sizes, rates
        cell = pd.factorize(d.cell)[0]
        self.start = np.bincount(self.size, minlength=sizes)[self.i] * np.bincount(self.rate, minlength=rates)[self.j]
        first = np.zeros(sizes)
        first[self.size] = np.bincount(cell)[cell]
        self.start = self.start / first[self.i]
        self.n = np.bincount(self.row_pair, minlength=len(self.i)).astype(float)

    def expected(self, on, pull, n=None, rounds=200):
        """Pairs expected when sizes and rates are as popular as they are, and targets pull by `pull`."""
        n = self.n if n is None else n
        a, b = np.bincount(self.i, n, self.sizes), np.bincount(self.j, n, self.rates)
        m = self.start * np.exp(pull * on)
        for _ in range(rounds):
            m *= (a / np.maximum(np.bincount(self.i, m, self.sizes), 1e-300))[self.i]
            now = np.bincount(self.j, m, self.rates)
            m *= (b / np.maximum(now, 1e-300))[self.j]
            if np.abs(now - b).max() < 1e-6 * max(1, b.max()):
                break
        return m

    def split(self, on, n=None):
        """Seen on target, expected from the ways alone, the pull, and its standard error."""
        n = self.n if n is None else n
        seen, ways = n[on].sum(), self.expected(on, 0.0, n)
        low, high = -3.0, 3.0
        if seen == 0:
            return seen, ways[on].sum(), -np.inf, np.inf
        g = np.log(seen / ways[on].sum())
        for _ in range(12):
            m = self.expected(on, g, n)
            v = self._spread(m, on)
            move = np.clip((seen - m[on].sum()) / max(v, 1e-9), -0.5, 0.5)
            g = np.clip(g + move, low, high)
            if abs(move) < 1e-5:
                break
        return seen, ways[on].sum(), g, 1 / np.sqrt(self._spread(m, on))

    def _spread(self, m, on):
        """Information about the pull after the popularity of every size and rate is taken out."""
        x = on.astype(float)
        a, b = np.bincount(self.i, m, self.sizes), np.bincount(self.j, m, self.rates)
        for _ in range(30):
            x = x - (np.bincount(self.i, m * x, self.sizes) / np.maximum(a, 1e-300))[self.i]
            x = x - (np.bincount(self.j, m * x, self.rates) / np.maximum(b, 1e-300))[self.j]
        return (m * x * x).sum()


def on_target(pay, offset=0.0, step=100.0, width=WIDTH):
    """At most `width` below a multiple of $100 (moved by `offset` for a false target), to the cent."""
    gap = np.round((-(pay - offset)) % step, 2)
    return ((gap <= width) | (gap >= step - 0.005)) & (pay > 60) & (pay < 1000)


# ---------------------------------------------------------------- what is done today


def bunching(pay, offset=0.0, step=100.0, reach=25, width=2, degree=5, rng=None, times=100):
    """Bunching estimate: a polynomial through the counts near the target, leaving the target out.

    Payments are pooled around every multiple. The excess is (seen - polynomial) / polynomial, in logs, with
    errors from redrawing the misses of the polynomial, as is usual (Chetty and others 2011; Kleven 2016).
    """
    pay = pay[(pay > 60) & (pay < 1000)]
    x = (np.ceil(pay - offset - 1e-6) + step / 2) % step - step / 2  # whole dollars from the target, rounded up
    bins = np.arange(-reach, reach + 1)
    n = np.array([(x == b).sum() for b in bins], float)
    out = (bins <= 0) & (bins > -width)
    Z = np.vander(bins / reach, degree + 1)

    def excess(c):
        fit = Z @ np.linalg.lstsq(Z[~out], c[~out], rcond=None)[0]
        return np.log(max(c[out].sum(), 0.5) / max(fit[out].sum(), 0.5)), fit

    g, fit = excess(n)
    miss = (n - fit)[~out]
    rng = rng or np.random.default_rng(0)
    again = [excess(np.maximum(np.where(out, n, fit + rng.choice(miss, len(n))), 0))[0] for _ in range(times)]
    # the misses move the polynomial and the target alike
    spread = np.std(again) if len(again) else np.nan
    noise = np.std(miss) * np.sqrt(out.sum()) / max(fit[out].sum(), 1)
    return g, float(np.hypot(spread, noise))


def jump(pay, offset=0.0, step=100.0, reach=20):
    """Density jump at the target (McCrary 2008): lines through the counts on both sides, log of the ratio at the edge."""
    pay = pay[(pay > 60) & (pay < 1000)]
    x = (pay - offset - 0.005 + step / 2) % step - step / 2
    n, e = np.histogram(x, np.arange(-reach, reach + 1.0))
    mid, w = (e[1:] + e[:-1]) / 2, None
    ends = []
    for side in (mid < 0, mid > 0):
        w = 1 - np.abs(mid[side]) / reach
        Z = np.c_[np.ones(side.sum()), mid[side]]
        A = np.linalg.inv(Z.T @ (Z * w[:, None]))
        b = A @ Z.T @ (w * n[side])
        var = (A @ (Z.T @ (Z * (w**2 * np.maximum(Z @ b, 0.5))[:, None])) @ A)[0, 0]  # counts vary like Poisson counts
        ends.append((max(b[0], 0.5), var))
    (left, vl), (right, vr) = ends
    return float(np.log(left / right)), float(np.sqrt(vl / left**2 + vr / right**2))


# ---------------------------------------------------------------- invented borrowers


def shuffled(d, rng):
    """Rates dealt again inside every cell: nobody can be aiming at a payment."""
    out = d.copy()
    for _, i in d.groupby("cell", sort=False).indices.items():
        out.loc[out.index[i], "rate"] = d.rate.to_numpy()[rng.permutation(i)]
    return out


def aiming(d, share, rng):
    """A share of borrowers move to the largest loan (in steps of $25) that keeps the payment at the next multiple of 100 below."""
    out = d.copy()
    who = np.flatnonzero(rng.random(len(d)) < share)
    pay = payment(d["size"].to_numpy(), d.rate.to_numpy(), d.months.to_numpy())
    goal = np.floor(pay[who] / 100) * 100
    keep = goal >= 100
    who, goal = who[keep], goal[keep]
    size = np.floor(goal / payment(1.0, d.rate.to_numpy()[who], d.months.to_numpy()[who]) / 25) * 25
    out.loc[out.index[who], "size"] = size
    return out


# ---------------------------------------------------------------- runs

FALSE = [k for k in range(3, 98) if k not in (50,)]  # false targets: so many dollars above a multiple of 100


def readings(d, offsets=(0,), rng=None):
    """Every method's answer about a target: a log excess and its error."""
    C = Cells(d.reset_index(drop=True))
    pay = payment(d["size"].to_numpy(), d.rate.to_numpy(), d.months.to_numpy())
    out = []
    for k in offsets:
        seen, ways, g, e = C.split(on_target(C.pay, k))
        out.append(dict(target=k, method="counting", seen=seen, ways=ways, excess=g, error=e))
        for name, f in (("bunching polynomial", bunching), ("density jump", jump)):
            g, e = f(pay, k)
            out.append(dict(target=k, method=name, seen=seen, ways=ways, excess=g, error=e))
    return pd.DataFrame(out)


def by_false_targets(t):
    """How unusual is the true target among the false ones? The spread of the false ones is the honest error."""
    out = []
    for m, g in t.groupby("method", sort=False):
        true, false = g[g.target == 0].iloc[0], g[g.target != 0]
        middle, spread = false.excess.median(), 1.4826 * (false.excess - false.excess.median()).abs().median()
        out.append(
            dict(
                method=m,
                seen=true.seen,
                expected_from_ways=true.ways,
                excess=true.excess,
                own_error=true.error,
                alarms_at_false_targets=(false.excess.abs() > 1.96 * false.error).mean(),
                spread_of_false_targets=spread,
                standard_scores_out=(true.excess - middle) / spread,
                rank_among_false=(false.excess >= true.excess).mean(),
            )
        )
    return pd.DataFrame(out).set_index("method")


def one_rate(d, top=5):
    """Which interest rates make the pile, and what the bunching polynomial says without each. Asked for by a reviewer."""
    pay = payment(d["size"].to_numpy(), d.rate.to_numpy(), d.months.to_numpy())
    on, rate = on_target(pay), d.rate.to_numpy()
    out = [dict(left_out="nothing", loans=len(d), on_target=on.sum(), share_of_pile=np.nan, polynomial=bunching(pay)[0])]
    count = pd.Series(rate[on]).value_counts()
    groups = [(f"{r:.2%}", rate == r) for r in count.index[:top]] + [(f"the first {top}", np.isin(rate, count.index[:top]))]
    for name, k in groups:
        out.append(
            dict(
                left_out=name,
                loans=k.sum(),
                on_target=(on & k).sum(),
                share_of_pile=(on & k).sum() / on.sum(),
                polynomial=bunching(pay[~k])[0],
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":  # python payments.py worlds|real|one_rate prosper|lending_club FILE [seeds or output]
    what, which, path = sys.argv[1:4]
    d = (prosper if which == "prosper" else lending_club)(path)
    if what == "one_rate":
        t = one_rate(d)
        print(f"{which}: loans at each rate, their part of the pile, and the polynomial's excess once they are left out")
        print(t.round(3).to_string(index=False))
        t.to_csv(sys.argv[4], index=False)
    elif what == "real":
        t = readings(d, [0, *FALSE])
        print(f"{which}: {len(d)} loans, {d.cell.nunique()} cells")
        print(by_false_targets(t).round(3).to_string())
        t.to_csv(sys.argv[4], index=False)
    else:
        rows = []
        for seed in range(int(sys.argv[4])):
            rng = np.random.default_rng([seed, 3])
            base = shuffled(d, rng)
            for share in (0, 0.0025, 0.005, 0.01):
                q = aiming(base, share, rng) if share else base
                t = readings(q, [0, *rng.choice(FALSE, 12, replace=False)] if share else [0, *FALSE[::4]])
                b = by_false_targets(t)
                rows.append(
                    b.assign(
                        share=share, seed=seed, found=b.excess.abs() > 1.96 * np.hypot(b.own_error, b.spread_of_false_targets)
                    ).reset_index()
                )
        r = pd.concat(rows)
        r["alarm"] = r.excess.abs() > 1.96 * r.own_error
        print(
            r.groupby(["method", "share"], sort=False)[
                ["excess", "own_error", "alarm", "alarms_at_false_targets", "spread_of_false_targets", "found"]
            ]
            .mean()
            .round(3)
            .to_string()
        )
