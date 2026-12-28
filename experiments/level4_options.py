"""Level 4. Option prices: a real constraint in finance.

No-arbitrage says one probability distribution must price every option, with the forward price
as its mean. Methods see only options struck within 5% of the forward and must price the rest.

    no knowledge      smooth the prices across strikes
    lognormal         Black-Scholes with one volatility: a strong and probably wrong law
    constrained       a distribution that fits the observed prices, and is otherwise closest to
                      a reference. The reference and the notion of "closest" are varied.
"""
from common import EEPM, SMOKE, Smoother, check, gaussian_process, np, pd, rda, save, table

import warnings

import cvxpy as cp
from scipy.optimize import brentq
from scipy.stats import gaussian_kde, norm

warnings.filterwarnings("ignore")
X = np.linspace(-1.2, 1.2, 961)  # log of final price over forward
NEAR = 0.05


def black(F, K, sd, D, call):
    d1 = np.log(F / K) / sd + sd / 2
    value = F * norm.cdf(d1) - K * norm.cdf(d1 - sd)
    return D * np.where(call, value, value - F + K)


def implied(price, F, K, D, call):
    try:
        return brentq(lambda s: black(F, K, s, D, call) - price, 1e-4, 3)
    except ValueError:
        return np.nan


def forward(K, call, put, S):
    """Forward price and discount factor from put-call parity near the money."""
    ok = (abs(K / S - 1) < NEAR) & np.isfinite(call) & np.isfinite(put)
    b, a = np.polyfit(K[ok], (call - put)[ok], 1)
    F, D = a / -b, -b
    if not (0.97 < D < 1.03 and abs(F / S - 1) < 0.05):
        raise ValueError(f"implausible forward {F:.2f} or discount factor {D:.4f}, check the units")
    return F, D


def surfaces():
    weekly = np.log1p(table("Weekly.csv").Today.values / 100)
    oil = table("wti-daily.csv")
    oil = oil[(oil.Date < "2012-10-01") & (oil.Price > 0)].Price.values
    for name, member, spot, weeks in (("S&P 500, April 2013", "sp500.2013.04.19", 1555.25, 9),
                                      ("S&P 500, June 2013", "sp500.2013.06.24", 1573.09, 8)):
        d = rda(member).sort_values("strike").reset_index(drop=True)
        history = np.convolve(weekly, np.ones(weeks), "valid")
        c, p = (d["bid.c"] + d["ask.c"]) / 2, (d["bid.p"] + d["ask.p"]) / 2
        yield (name, d.strike.values.astype(float), c.values, p.values, (d["ask.c"] - d["bid.c"]).values / 2,
               (d["ask.p"] - d["bid.p"]).values / 2, d["bid.c"].values, d["bid.p"].values, spot, history)
    d = rda("oil.2012.10.01")
    w = d.pivot_table(index="strike", columns="type", values="settlement", observed=True)
    c, p = w["C"].values, w["P"].values
    history = np.log(oil[30:] / oil[:-30])  # 43 calendar days is about 30 trading days
    # settlement prices carry no spread, so allow one cent plus half a percent; strikes are in cents
    yield ("Crude oil, October 2012", w.index.values / 100, c, p, 0.01 + 0.005 * c, 0.01 + 0.005 * p, c, p, 92.44, history)


def prepare(raw):
    """Out-of-the-money options with a live bid, as arrays."""
    name, K, c, p, hc, hp, bc, bp, S, history = raw
    F, D = forward(K, c, p, S)
    call = K >= F
    price, half, bid = np.where(call, c, p), np.where(call, hc, hp), np.where(call, bc, bp)
    ok = np.isfinite(price) & (bid >= 0.10) & np.isfinite(half)
    K, call, price, half = K[ok], call[ok], price[ok], np.maximum(half[ok], 0.01)
    if SMOKE:  # a made-up market with the same strikes and a random skew
        rng = np.random.default_rng(len(name))
        price = black(F, K, 0.08 * np.exp(-rng.uniform(-2, 2) * np.log(K / F)), D, call) + 0.05
        history = rng.normal(0, 0.09, 1000)
    return name, F, D, K, call, price, half, history


def payoff(F, D, K, call):
    ends = F * np.exp(X)[None]
    return D * np.where(call[:, None], np.maximum(ends - K[:, None], 0), np.maximum(K[:, None] - ends, 0))


def constrained(kind, m, F, A, price, half):
    """The distribution nearest to m that prices the forward exactly and the options within half the spread."""
    q = cp.Variable(len(X), nonneg=True)
    if kind == "entropy":
        goal = cp.sum(cp.rel_entr(q, m))
    elif kind == "quadratic":
        goal = cp.sum_squares(cp.multiply(q - m, 1 / np.sqrt(m)))
    else:
        goal = cp.sum_squares(1e3 * cp.diff(q, 2))
    miss = cp.Variable(len(price), nonneg=True)
    rules = [cp.sum(q) == 1, np.exp(X) @ q == 1, cp.abs(cp.multiply(1 / half, A @ q - price)) <= 1 + miss]
    problem = cp.Problem(cp.Minimize(goal + 100 * cp.sum(miss)), rules)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != "optimal":
        print(f"note: solver status {problem.status} for {kind}")
    return np.maximum(q.value, 0)


def smooth_by_side(model, x, y, xq, side, sideq, log):
    out = np.empty(len(xq))
    for s in (True, False):
        a, b = side == s, sideq == s
        if b.any():
            f = np.ravel(model().fit(x[a][:, None], np.log(y[a]) if log else y[a]).predict(xq[b][:, None]))
            out[b] = np.exp(f) if log else f
    return out


def price_all(F, D, K, call, price, half, history, a, b):
    """Learn from options a, price options b."""
    x = np.log(K / F)
    iv = np.array([implied(*t) for t in zip(price[a], [F] * a.sum(), K[a], [D] * a.sum(), call[a])])
    good = np.isfinite(iv)
    atm = np.interp(0, x[a][good], iv[good])
    A, Aq = payoff(F, D, K[a], call[a]), payoff(F, D, K[b], call[b])
    ref = gaussian_kde(history)(X) + 1e-9
    ref /= ref.sum()
    flat = np.full(len(X), 1 / len(X))
    bell = norm.pdf(X, -atm**2 / 2, atm) + 1e-12
    bell /= bell.sum()
    known = lambda kind, m: Aq @ constrained(kind, m, F, A, price[a], half[a])  # noqa: E731
    side = lambda model, log: smooth_by_side(model, x[a], price[a], x[b], call[a], call[b], log)  # noqa: E731
    vol = lambda f: black(F, K[b], np.maximum(f, 0.005), D, call[b])  # noqa: E731
    quad = np.polyfit(x[a][good], iv[good], 2)
    return {
        "Kernel on prices": side(lambda: Smoother(False), False),
        "EEPM on prices, no energy": side(EEPM, False),
        "Local linear on log prices": side(lambda: Smoother(True), True),
        "Gaussian process on log prices": side(lambda: gaussian_process(1), True),
        "Lognormal law, one volatility": vol(np.full(b.sum(), atm)),
        "Volatility curve, quadratic": vol(np.polyval(quad, x[b])),
        "Volatility curve, flat beyond the data": vol(np.polyval(quad, np.clip(x[b], x[a].min(), x[a].max()))),
        "Volatility curve, straight line": vol(np.polyval(np.polyfit(x[a][good], iv[good], 1), x[b])),
        "Constraint + entropy, equal-weight reference": known("entropy", flat),
        "Constraint + entropy, lognormal reference": known("entropy", bell),
        "Constraint + entropy, history as reference": known("entropy", ref),
        "Constraint + quadratic, history as reference": known("quadratic", ref),
        "Constraint + smoothest curve, no reference": known("smooth", flat),
    }


def main():
    rows = []
    for raw in surfaces():
        name, F, D, K, call, price, half, history = prepare(raw)
        near = abs(np.log(K / F)) <= NEAR
        every = np.arange(len(K)) % 2 == 0
        for where, a, b in (("beyond", near, ~near), ("inside", every, ~every)):
            print(name, where, "learn from", a.sum(), "price", b.sum())
            for m, p in price_all(F, D, K, call, price, half, history, a, b).items():
                e = abs(p - price[b])
                rows.append(dict(surface=name, where=where, method=m, percent=100 * np.mean(e / price[b]), dollars=np.mean(e),
                                 median_percent=100 * np.median(e / price[b]),
                                 log_error=np.mean(abs(np.log(np.maximum(p, 0.001) / price[b]))),
                                 in_spread=np.mean(e <= half[b]), options=int(b.sum())))
    frame = pd.DataFrame(rows)
    save("level4_options", frame)
    wide = frame.pivot_table(index="method", columns=["where", "surface"], values="percent", sort=False)
    print("mean absolute error, percent of the price\n" + wide.round(1).to_string())
    names = list(dict.fromkeys(frame.surface))
    at = lambda m, d, w="beyond": wide.loc[m, (w, d)]  # noqa: E731
    blind = ["Kernel on prices", "EEPM on prices, no energy", "Local linear on log prices", "Gaussian process on log prices"]
    main_, quad = "Constraint + entropy, history as reference", "Constraint + quadratic, history as reference"

    def say(code, text, ratio, rule):
        r = [ratio(d) for d in names]
        check(code, text, all(rule(v) for v in r), "ratios " + ", ".join(f"{v:.2f}" for v in r))

    curves = [m for m in wide.index if m.startswith("Volatility curve")]
    say("4a", "Beyond the observed strikes, the constraint at least halves the error of the best method that smooths prices, on all three",
        lambda d: at(main_, d) / min(at(m, d) for m in blind), lambda v: v <= 0.5)
    say("4b", "With the same constraint and reference, entropy and quadratic distance agree within 20% on all three",
        lambda d: at(main_, d) / at(quad, d), lambda v: 0.8 <= v <= 1.25)
    say("4c", "Entropy with an equal-weight reference is at least 25% worse than with history as reference, on all three",
        lambda d: at("Constraint + entropy, equal-weight reference", d) / at(main_, d), lambda v: v >= 1.25)
    say("4d", "The one-volatility lognormal law is at least 25% worse than the constraint with history, on all three",
        lambda d: at("Lognormal law, one volatility", d) / at(main_, d), lambda v: v >= 1.25)
    say("4e", "Between observed strikes, the best method that smooths prices is within 5% of the price, on all three",
        lambda d: min(at(m, d, "inside") for m in blind) / 100, lambda v: v <= 0.05)
    r = [min(at(m, d) for m in curves) / at(main_, d) for d in names]
    check("4f", "Beyond the observed strikes, the best of three volatility curves comes within 25% of the constraint or beats it, "
          "on at least two of three", sum(v <= 1.25 for v in r) >= 2, "ratios " + ", ".join(f"{v:.2f}" for v in r))
    r = [at("Constraint + entropy, equal-weight reference", d) / min(at(m, d) for m in blind) for d in names]
    print("4a without past returns (equal-weight reference): ratios " + ", ".join(f"{v:.2f}" for v in r))
    for other in ("median_percent", "log_error"):
        w = frame[frame["where"] == "beyond"].pivot_table(index="method", columns="surface", values=other, sort=False)
        print(f"beyond, {other}\n" + w.round(2).to_string())
    save("level4_options", frame)


if __name__ == "__main__":
    main()
