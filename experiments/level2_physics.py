"""Level 2. Small physical experiments where the energy law is textbook knowledge.

    mercury, water   vapour pressure:   ln P = a - L / (R T)         (Clausius-Clapeyron)
    cars             stopping distance: d = a v + b v^2               (reaction + kinetic energy)
    enzyme           reaction rate:     r = V c / (K + c)             (two-state binding)

"Inside" leaves out one point at a time. "Beyond" learns from the lower part of the range
and predicts the upper part.
"""
from common import EEPM, Forest, Smoother, check, gaussian_process, np, pd, save, shuffled, table

import multiprocessing as mp
import warnings

from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
R = 8.314
HEAT = {"mercury": 59110.0, "water": 40660.0}  # J/mol at the normal boiling point


def datasets():
    d = table("pressure.csv")
    f = table("forbes.csv")
    c = table("cars.csv")
    e = table("Puromycin.csv")
    out = [("mercury", d.temperature.values + 273.15, np.log(shuffled(d.pressure)), 10),
           ("water", (f.bp.values - 32) / 1.8 + 273.15, np.log(shuffled(f.pres)), 9),
           ("cars", c.speed.values.astype(float), shuffled(c.dist).astype(float), 25)]
    for s in ("treated", "untreated"):
        g = e[e.state == s]
        out.append((f"enzyme, {s}", g.conc.values, shuffled(g.rate).astype(float), 6))
    for name, x, y, k in out:
        o = np.argsort(x, kind="stable")
        yield name, x[o], y[o], k


def line(z, y, zq, slope=None):
    """Least squares line; the slope can be supplied from outside."""
    if slope is None:
        slope = np.cov(z, y)[0, 1] / z.var(ddof=1)
    return y.mean() + slope * (zq - z.mean())


def saturating(x, y, xq):
    f = lambda p, c: np.exp(p[0]) * c / (np.exp(p[1]) + c)  # noqa: E731
    fit = least_squares(lambda p: f(p, x) - y, [np.log(y.max()), np.log(np.median(x))])
    return f(fit.x, xq)


def smooth(model, x, y, xq):
    return np.ravel(model.fit(x[:, None], y).predict(np.atleast_1d(xq)[:, None]))


def predictions(name, x, y, xq):
    """Every method sees the same x and y. Pressures are modelled in logs for everyone."""
    out = {
        "Kernel": smooth(Smoother(False), x, y, xq),
        "Local linear": smooth(Smoother(True), x, y, xq),
        "Gaussian process": smooth(gaussian_process(1), x, y, xq),
        "Forest": smooth(Forest(), x, y, xq),
        "EEPM, no energy": smooth(EEPM(), x, y, xq),
    }
    if name in HEAT:
        other = "water" if name == "mercury" else "mercury"
        z, zq = 1 / x, 1 / xq
        out["Energy, form known"] = line(z, y, zq)
        out["Energy, fully known"] = line(z, y, zq, -HEAT[name] / R)
        out["Wrong energy"] = line(z, y, zq, -HEAT[other] / R)
        out["Local linear, same knowledge"] = smooth(Smoother(True), z, y, zq)
        out["Gaussian process, same knowledge"] = smooth(gaussian_process(1), z, y, zq)
    elif name == "cars":
        both = lambda v: np.column_stack([v, v**2])  # noqa: E731
        out["Energy, form known"] = both(xq) @ np.linalg.lstsq(both(x), y, rcond=None)[0]
        out["Wrong energy"] = xq * (x @ y) / (x @ x)
        # the square alone: of three ways to pass this law to a smoother, it did best in simulations
        out["Local linear, same knowledge"] = smooth(Smoother(True), x**2, y, xq**2)
        out["Gaussian process, same knowledge"] = smooth(gaussian_process(1), x**2, y, xq**2)
    else:
        out["Energy, form known"] = saturating(x, y, xq)
        out["Wrong energy"] = xq * (x @ y) / (x @ x)
        with np.errstate(all="ignore"):
            # c / r is a straight line in c, and does not magnify the noise in slow rates as 1 / r would
            out["Local linear, same knowledge"] = xq / smooth(Smoother(True), x, x / y, xq)
            # a Gaussian process returns to its mean far from the data, so it models departures from the line
            z = x / y
            out["Gaussian process, same knowledge"] = xq / (line(x, z, xq) + smooth(gaussian_process(1), x, z - line(x, z, x), xq))
    return out


def score(pool):
    rows = []
    for name, x, y, k in datasets():
        unit = 1.0 if name in HEAT else y.mean()  # log error for pressures, else share of the mean
        held = pool.starmap(predictions, [(name, np.delete(x, i), np.delete(y, i), x[i:i + 1]) for i in range(len(x))])
        for m in held[0]:
            e = np.array([h[m][0] for h in held]) - y
            rows.append(dict(data=name, where="inside", method=m, error=np.sqrt(np.mean(e**2)) / unit))
        cut = x <= x[k - 1]
        for m, p in predictions(name, x[cut], y[cut], x[~cut]).items():
            rows.append(dict(data=name, where="beyond", method=m, error=np.sqrt(np.mean((p - y[~cut]) ** 2)) / unit))
    return pd.DataFrame(rows)


def main():
    with mp.get_context("spawn").Pool(4) as pool:
        frame = score(pool)
    wide = frame.pivot_table(index="method", columns=["where", "data"], values="error", sort=False)
    print((100 * wide).round(1).to_string())
    blind = ["Kernel", "Local linear", "Gaussian process", "Forest", "EEPM, no energy"]
    names = list(dict.fromkeys(frame.data))
    at = lambda m, w, d: wide.loc[m, (w, d)]  # noqa: E731
    best = lambda w, d: min(at(m, w, d) for m in blind)  # noqa: E731
    form = "Energy, form known"

    def count(test):
        return sum(bool(test(d)) for d in names)

    k = count(lambda d: at(form, "beyond", d) < 0.5 * at("Kernel", "beyond", d))
    check("2a", "Beyond the data, a known form halves the kernel's error in all five datasets", k == 5, f"{k} of 5")
    k = count(lambda d: at(form, "beyond", d) < best("beyond", d))
    check("2b", "Beyond the data, a known form beats every method without it in at least four of five", k >= 4, f"{k} of 5")
    k = count(lambda d: at("Local linear, same knowledge", "beyond", d) < 1.25 * at(form, "beyond", d))
    check("2c", "Local linear given the same knowledge comes within 25% in at least four of five", k >= 4, f"{k} of 5")
    k = count(lambda d: at("Wrong energy", "beyond", d) > at(form, "beyond", d))
    check("2d", "The wrong energy is worse than the right one beyond the data in all five", k == 5, f"{k} of 5")
    k = count(lambda d: at(form, "inside", d) > 0.5 * best("inside", d))
    check("2e", "Inside the data the advantage is modest: under a factor of two in at least three of five", k >= 3, f"{k} of 5")
    save("level2_physics", frame)


if __name__ == "__main__":
    main()
