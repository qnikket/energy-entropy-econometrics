"""Question 3: when a share ends the day at yesterday's price, is that a quiet market or a coarse price list?

India's National Stock Exchange cut the price step of shares below 250 rupees from 5 paise to 1 on 10 June 2024, and
changed the steps of dearer shares on 15 April 2025. The forecast is made from the weeks before each change.

Counting: a move is seen in whole steps. If the true move is x steps and yesterday's rounding is equally likely to
be anywhere, the chance of seeing k steps is max(0, 1 - |k - x|). The energy of a true move is that of a bell curve
with fatter tails (Student t), with a swing size of its own for every share. A finer price list changes the ways and
leaves the energy alone.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, stdtr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "states")]

WINDOWS = {  # weeks before (known when the forecast is made) and after
    "no change (early 2024)": (("2024-01-01", "2024-02-06"), ("2024-02-07", "2024-03-14")),
    "June 2024": (("2024-04-22", "2024-05-31"), ("2024-06-10", "2024-07-15")),  # election week left out
    "April 2025": (("2025-02-24", "2025-04-04"), ("2025-04-15", "2025-05-20")),  # tariff week left out
}
SWINGS = np.exp(np.linspace(np.log(0.002), np.log(0.12), 60))  # possible daily swing sizes, as a share of the price
TAILS = (2.5, 3, 4, 5, 7, 10, 30)


def prices(folder, start, end):
    """Last traded prices of ordinary shares, day by day. Funds (ISIN not starting with INE) are left out."""
    out = []
    for f in sorted(Path(folder).rglob("BhavCopy*.zip")):
        day = f.name.split("_")[6]
        if start.replace("-", "") <= day <= end.replace("-", ""):
            x = pd.read_csv(
                f,
                usecols=[
                    "TckrSymb",
                    "ISIN",
                    "SctySrs",
                    "OpnPric",
                    "HghPric",
                    "LwPric",
                    "ClsPric",
                    "LastPric",
                    "PrvsClsgPric",
                    "TtlNbOfTxsExctd",
                ],
            )
            out.append(x[(x.SctySrs == "EQ") & x.ISIN.astype(str).str.startswith("INE")].assign(day=day))
    x = pd.concat(out).rename(columns=dict(TckrSymb="share", LastPric="last", TtlNbOfTxsExctd="trades"))
    return x.sort_values(["share", "day"]).reset_index(drop=True)


def on_grid(x, step):
    """Whether open, high, low and last all sit on a grid with this step."""
    v = x[["OpnPric", "HghPric", "LwPric", "last"]].to_numpy() / step
    return (np.abs(v - np.round(v)) < 1e-4).all(1)


def price_step(x):
    """The coarsest price list that fits every price of a share in a month. The exchange sets the list month by month."""
    key = month(x)
    step = pd.Series(0.01, index=key.unique())
    for s in (0.05, 0.10, 0.50, 1.0, 5.0):
        ok = pd.Series(on_grid(x, s), index=x.index).groupby(key).mean() >= 0.999
        step[ok[ok].index] = s
    return step


def month(x):
    return x.share + "|" + x.day.str[:6]


def moves(x, step):
    """Moves between neighbouring trading days, in steps. The files do not mark splits, so those days stay in: none is an unchanged day."""
    days = {d: i for i, d in enumerate(sorted(x.day.unique()))}
    x = x.assign(t=x.day.map(days), before=x.groupby("share")["last"].shift(), close_before=x.groupby("share").ClsPric.shift())
    ok = (x.t - x.groupby("share").t.shift() == 1) & (np.abs(x.PrvsClsgPric / x.close_before - 1) < 0.001) & (x.before > 0)
    x = x[ok]
    s = month(x).map(step)
    return pd.DataFrame(
        dict(share=x.share, day=x.t, price=x.before, step=s, k=np.abs(np.round((x["last"] - x.before) / s)), trades=x.trades)
    )


# ---------------------------------------------------------------- the method


class Ways:
    """Chance of seeing k steps when a step is `a` swings wide, for one shape of the energy."""

    def __init__(self, tail):
        self.tail = tail

    def table(self, a, k):
        """P(|move| is k steps): the ways (a triangle) added up over all true moves, exactly."""
        G = lambda x: self._twice(x * a) / a  # second integral of the density, in units of steps  # noqa: E731
        p = G(k + 1) - 2 * G(k) + G(k - 1)
        return np.maximum(np.where(k == 0, p, 2 * p), 1e-12)

    def _twice(self, x):
        """Integral of the distribution function of Student t: x F(x) + f(x) (tail + x^2) / (tail - 1)."""
        n = self.tail
        top = np.exp(gammaln((n + 1) / 2) - gammaln(n / 2)) / np.sqrt(n * np.pi)
        return x * stdtr(n, x) + top * (1 + x**2 / n) ** (-(n + 1) / 2) * (n + x**2) / (n - 1)


class Counting:
    """One tail for all shares, one swing size per share, and the spread of swing sizes across shares."""

    def fit(self, m):
        share, names = pd.factorize(m.share)
        best = None
        for tail in TAILS:
            w = Ways(tail)
            a = (m.step / m.price).to_numpy()[:, None] / SWINGS
            L = np.log(w.table(a, m.k.to_numpy()[:, None]))
            per = np.zeros((len(names), len(SWINGS)))
            np.add.at(per, share, L)
            prior = np.full(len(SWINGS), 1 / len(SWINGS))
            for _ in range(200):
                post = per + np.log(prior)
                top = post.max(1, keepdims=True)
                P = np.exp(post - top)
                total = np.log(P.sum(1)) + top[:, 0]
                P /= P.sum(1, keepdims=True)
                new = P.mean(0) + 1e-6
                new /= new.sum()
                if np.abs(new - prior).max() < 1e-6:
                    break
                prior = new
            if best is None or total.sum() > best[0]:
                best = total.sum(), tail, P, prior
        _, self.tail, P, self.prior = best
        self.P = pd.DataFrame(P, index=names)
        return self

    def zero(self, m, swing=1.0):
        """Chance of an unchanged price, averaged over what is still unsure about each share's swing."""
        w = Ways(self.tail)
        a = (m.step / m.price).to_numpy()[:, None] / (SWINGS * swing)
        P = self.P.reindex(m.share).to_numpy()
        P = np.where(np.isnan(P), self.prior, P)
        return (P * w.table(a, np.zeros((len(m), 1)))).sum(1)

    def zero_used(self, m, used, swing=1.0):
        """The same, when traders use rounder prices. Yesterday on list g and today on list h meet like list min(g, h)."""
        out, band = np.empty(len(m)), np.searchsorted(BANDS, m.price.to_numpy(), side="right")
        step = m.step.to_numpy()
        for key in np.unique(np.c_[step, band], axis=0):
            at = (step == key[0]) & (band == key[1])
            lists, w = used.get((key[0], int(key[1])), (np.array([key[0]]), np.ones(1)))
            tail = np.cumsum(w[::-1])[::-1]
            meet = tail**2 - np.r_[tail[1:] ** 2, 0]  # chance that the finer of two lists is this one
            out[at] = sum(p * self.zero(m[at].assign(step=g), swing) for g, p in zip(lists, meet) if p > 1e-6)
        return out


LISTS = (0.01, 0.05, 0.10, 0.50, 1.0, 5.0, 10.0)  # price lists inside each other
BANDS = (50, 250, 1000)


def lists_used(x, step):
    """How often traders use only the rounder prices: weights on price lists, from last digits alone.

    If a trader who uses list h lands anywhere on it, the chance of also being on a rounder list g is h/g.
    The shares of prices on every list then give the weights, one set per price band. Unchanged days are not looked at.
    """
    from scipy.optimize import nnls

    s, band = month(x).map(step).to_numpy(), np.searchsorted(BANDS, x["last"].to_numpy(), side="right")
    out = {}
    for own in np.unique(s):
        lists = [g for g in LISTS if g >= own - 1e-9 and abs(g / own - round(g / own)) < 1e-6]
        for b in range(len(BANDS) + 1):
            v = x["last"].to_numpy()[(s == own) & (band == b)]
            if len(v) < 200:
                continue
            on = np.array([(np.abs(v / g - np.round(v / g)) < 1e-4).mean() for g in lists])
            A = np.array([[min(1.0, h / g) for h in lists] for g in lists])
            w = nnls(np.vstack([A, 100 * np.ones(len(lists))]), np.r_[on, 100])[0]
            out[own, b] = np.array(lists), w / w.sum()
    return out


def move_to(used, new, stay=0.0):
    """The same habits on a finer price list: users of the old finest list move to the new one, except a share `stay`."""
    out = dict(used)
    for (own, b), (lists, w) in used.items():
        if new < own:
            out[new, b] = np.r_[new, lists], np.r_[w[0] * (1 - stay), w[0] * stay, w[1:]]
        elif new > own:
            keep = lists >= new - 1e-9
            out[new, b] = lists[keep], np.r_[w[~keep].sum() + w[keep][0], w[keep][1:]]
    return out


# ---------------------------------------------------------------- rivals


def _swing(m):
    """The usual swing size: standard deviation of the seen moves, pulled a little to the middle share."""
    r = m.k * m.step / m.price
    v = (r**2).groupby(m.share).agg(["sum", "size"])
    middle = (v["sum"] / v["size"]).median()
    return np.sqrt((v["sum"] + 2 * middle) / (v["size"] + 2)), float(np.sqrt(middle))


def _inputs(m, swing, middle, scale=1.0):
    s = m.share.map(swing).fillna(middle).to_numpy() * scale
    return np.log((m.step / m.price).to_numpy()), np.log(s)


def rivals(old, new, scale=1.0):
    """Forecast chances of an unchanged price in the new window from the old one."""
    import statsmodels.api as sm
    from sklearn.ensemble import HistGradientBoostingClassifier

    zero = (old.k == 0).astype(float)
    out = {}
    # a quiet share stays as quiet as it was
    c = zero.groupby(old.share).agg(["sum", "size"])
    p = zero.mean()
    many = 20.0
    rate = (c["sum"] + many * p) / (c["size"] + many)
    out["as quiet as before"] = new.share.map(rate).fillna(p).to_numpy()
    swing, middle = _swing(old)
    a, s = _inputs(old, swing, middle)
    b, z = _inputs(new, swing, middle, scale)
    # the textbook formula: a bell curve rounded to the price list
    w = Ways(1e4)
    out["rounded bell curve"] = w.table(np.exp(b - z), np.zeros(len(new)))
    # step over price, as in Onnela, Toyli and Kaski (2009)
    f = sm.GLM(zero.to_numpy(), sm.add_constant(a), family=sm.families.Binomial()).fit()
    out["logit on step/price"] = f.predict(sm.add_constant(b))
    # step over price and swing, with bends: what a careful statistician would do
    X = lambda u, v: np.c_[np.ones(len(u)), u - v, np.minimum(u - v, -3) + 3, np.maximum(u - v, -1.5) + 1.5, v]  # noqa: E731
    f = sm.GLM(zero.to_numpy(), X(a, s), family=sm.families.Binomial()).fit()
    out["logit on step/price and swing"] = expit(X(b, z) @ f.params)
    t = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8, early_stopping=True, random_state=0)
    t.fit(np.c_[a, s, a - s, np.log(old.trades)], zero)
    trades = np.log(old.trades).groupby(old.share).mean()
    out["boosted trees"] = t.predict_proba(np.c_[b, z, b - z, new.share.map(trades).fillna(trades.mean())])[:, 1]
    return out


def two_windows(folder, window, price="last"):
    """Prices and price lists before and after, the moves of shares seen in both, and which days have a new list.

    price: "last" is the last trade of the day, "ClsPric" the official closing price of the exchange.
    """
    (a, b), (c, d) = WINDOWS[window]
    x, y = prices(folder, a, b), prices(folder, c, d)
    s, t = price_step(x), price_step(y)
    x, y = x.assign(last=x[price]), y.assign(last=y[price])
    old, new = moves(x, s), moves(y, t)
    enough = old.groupby("share").size()
    keep = enough.index[enough >= 10].intersection(new.share.unique())
    old, new = old[old.share.isin(keep)].reset_index(drop=True), new[new.share.isin(keep)].reset_index(drop=True)
    before = old.groupby("share").step.last()
    was = new.share.map(before)
    changed = (was != new.step).to_numpy()
    return x, y, s, t, old, new, was, keep, changed


def forecast(folder, window, price="last"):
    """Everything but the outcome: old moves, the new days with their prices and price lists, and all forecasts."""
    x, y, s, t, old, new, was, keep, changed = two_windows(folder, window, price)
    # how much livelier the whole market was, read from shares whose price list never changed
    moved = new.share[changed].unique()
    r = lambda m: (m.k * m.step / m.price)[~m.share.isin(moved)].groupby(m.share).mean()  # noqa: E731
    swing = float((r(new) / r(old)).median())
    model = Counting().fit(old)
    used = lists_used(x[x.share.isin(keep)], s)
    after = lists_used(y[y.share.isin(keep)], t)
    for step in sorted(set(new.step)):
        for band in range(len(BANDS) + 1):
            if (step, band) not in used and (0.05, band) in used:
                used |= move_to({(0.05, band): used[0.05, band]}, step)
    out = {
        "counting, prices in use": model.zero_used(new, used, swing),
        "counting the ways": model.zero(new, swing),
        "counting, digits seen after": model.zero_used(new, after, swing),
        "counting, old price list": model.zero_used(new.assign(step=was), used, swing),
    }
    out |= rivals(old, new, swing)
    return old, new, changed, swing, (model, used, after), pd.DataFrame(out)


def score(P, zero):
    P = np.clip(P, 1e-4, 1 - 1e-4)
    return -np.where(zero, np.log(P), np.log(1 - P))


def compare(new, P, pick):
    """Unchanged days seen and forecast, and the log score, with errors that let days move together."""
    zero, day = (new.k == 0).to_numpy()[pick], new.day.to_numpy()[pick]
    base = score(P["counting, prices in use"].to_numpy()[pick], zero)
    rows = []
    for m in P:
        v = score(P[m].to_numpy()[pick], zero)
        gap = np.bincount(day, v - base)[np.bincount(day) > 0]
        n = np.bincount(day)[np.bincount(day) > 0]
        lost = gap.sum() / len(v)
        rows.append(
            dict(
                method=m,
                seen=zero.sum(),
                forecast=P[m].to_numpy()[pick].sum(),
                score=v.mean(),
                behind=lost,
                error=np.sqrt(((gap - n * lost) ** 2).sum() * len(n) / (len(n) - 1)) / len(v),
            )
        )
    return pd.DataFrame(rows).set_index("method")


def by_price_kind(folder, window):
    """Unchanged days by last trade and by the exchange's official close, before and after. Asked for by a reviewer."""
    x, y, s, t, _, new, _, _, changed = two_windows(folder, window)
    before = x.groupby("share")["last"].last()  # shares are sorted by their price before the change
    names = {"changed list": set(new.share[changed]), "same list": set(new.share[~changed]) - set(new.share[changed])}
    rows = []
    for kind in ("last", "ClsPric"):
        for when, z, steps in (("before", x, s), ("after", y, t)):
            m = moves(z.assign(last=z[kind]), steps)
            for name, shares in names.items():
                g = m[m.share.isin(shares)]
                for band, low, high in (("below 50", 0, 50), ("50 to 250", 50, 250), ("250 and above", 250, np.inf)):
                    p = g.share.map(before)
                    q = g[(p >= low) & (p < high)]
                    if len(q) >= 200:
                        rows.append(dict(price=kind, shares=name, band=band, when=when, days=len(q), unchanged=int((q.k == 0).sum())))
    t = pd.DataFrame(rows).replace({"price": {"last": "last trade", "ClsPric": "official close"}})
    t["percent"] = 100 * t.unchanged / t.days
    return t.pivot(index=["price", "shares", "band"], columns="when", values=["days", "unchanged", "percent"])


GROUPS = {
    "price list changed": lambda n, c: c,
    "changed, below 50": lambda n, c: c & (n.price < 50),
    "changed, 50 to 250": lambda n, c: c & (n.price >= 50) & (n.price < 250),
    "changed, above 1000": lambda n, c: c & (n.price >= 1000),
    "price list unchanged": lambda n, c: ~c,
}

if __name__ == "__main__":  # python shares.py FOLDER WINDOW [open|kinds] [official]   Without "open" the outcome is not shown.
    folder, window = sys.argv[1:3]
    if "kinds" in sys.argv:
        print(by_price_kind(folder, window).round(2).to_string())
        sys.exit()
    price = "ClsPric" if "official" in sys.argv else "last"
    old, new, changed, swing, (model, used, after), P = forecast(folder, window, price)
    print(f"{window}: {new.share.nunique()} shares, {len(old)} days before, {len(new)} after, {changed.sum()} on a changed price list")
    print(f"market swing after / before {swing:.2f} (unchanged lists); tail {model.tail}")
    print("price lists after:", new[changed].groupby("step").size().to_dict())
    for name, pick in GROUPS.items():
        q = np.asarray(pick(new, changed))
        if q.sum() < 200:
            continue
        print(f"\n{name} ({q.sum()} share days)")
        t = compare(new, P, q)
        print((t if "open" in sys.argv else t[["forecast"]]).round(4).to_string())
