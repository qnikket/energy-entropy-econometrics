"""Where the energy advantage comes from, and where it breaks.

Same setup as energy_ladder.py. Three questions:

    control    Is a wrong energy a better first guess than an ordinary regression?
    rough      How bad can a guided estimate get, and does held-out choice limit it?
    transfer   Who can predict at conditions that never appeared in the data?

Run:  python docs/checks/energy_limits.py         (under a minute on 4 cores)
"""
import csv
import os
from multiprocessing import Pool
from pathlib import Path

# one math thread per worker process, or the workers fight over the processor
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from energy_ladder import (BANDWIDTHS, BETA, GRID, QUERIES, STEP, energy_true, energy_wrong,
                           fit_beta, gibbs_cdf, kernel_weights)

HERE = Path(__file__).resolve().parent
DESIGNS = {50: 400, 200: 240, 800: 60}  # n: replications
RIPPLE, FREQUENCY = 1.0, 12.0           # size and speed of the false term in the rough energy
TRANSFER_N = 200
OUTSIDE = (1.5, 2.5)                    # training data use x between -1 and 1


def energy_rough(y, x):
    """The true energy plus a false term that oscillates quickly in x."""
    return energy_true(y, x) - RIPPLE * y * np.sin(FREQUENCY * x)


def draw_sample(rng, n):
    x = rng.uniform(-1, 1, n)
    y = GRID[(gibbs_cdf(energy_true, BETA, x) < rng.random((n, 1))).sum(1)]
    return x, y


def error(F, truth):
    return 1000 * ((F - truth) ** 2).sum(1).mean() * STEP


def regression_cdf(x, y):
    """Ordinary least squares with normal errors: a first guess with no energy in it."""
    slope, intercept = np.polyfit(x, y, 1)
    sd = np.std(y - intercept - slope * x, ddof=2)

    def cdf(at):
        p = np.exp(-0.5 * ((GRID[None] - intercept - slope * at[:, None]) / sd) ** 2)
        c = np.cumsum(p, axis=1)
        return c / c[:, -1:]
    return cdf


def fit_form(x, y, steps=60):
    """Maximum likelihood for an energy whose form is known but whose five numbers are not:
    exponent = a1 y + a2 y^2 + a3 y^3 + a4 y^4 + b x y."""
    powers = np.stack([GRID, GRID**2, GRID**3, GRID**4])

    def features(at):
        return np.concatenate([np.broadcast_to(powers[:, None], (4, len(at), len(GRID))),
                               (at[:, None] * GRID[None])[None]])

    def law(theta, at):
        e = np.tensordot(theta, features(at), 1)
        top = e.max(1, keepdims=True)
        p = np.exp(e - top)
        total = p.sum(1, keepdims=True)
        return p / total, (top + np.log(total))[:, 0]

    data = np.stack([y, y**2, y**3, y**4, x * y])
    T, theta = features(x), np.array([0.0, 0.0, 0.0, -0.1, 0.0])

    def objective(t):
        return t @ data.mean(1) - law(t, x)[1].mean()

    value = objective(theta)
    for _ in range(steps):
        p, _ = law(theta, x)
        m = (T * p).sum(2)
        gradient = data.mean(1) - m.mean(1)
        hessian = np.einsum("aij,bij,ij->ab", T, T, p, optimize=True) / len(x) - m @ m.T / len(x)
        step = np.linalg.solve(hessian + 1e-9 * np.eye(5), gradient)
        size = 1.0
        while objective(theta + size * step) < value and size > 1e-6:
            size /= 2
        theta = theta + size * step
        new = objective(theta)
        if new - value < 1e-10:
            break
        value = new
    return lambda at, cooling=1.0: np.cumsum(law(cooling * theta, at)[0], axis=1)


def select_bandwidth(x, y, at, base_data, base_query):
    seen = (y[:, None] <= GRID[None]).astype(float)
    to_query, to_data = (x[None] - at[:, None]) ** 2, (x[None] - x[:, None]) ** 2
    best = np.inf, None
    for h in BANDWIDTHS:
        residual = seen - base_data
        fit = base_data + kernel_weights(to_data, h, leave_out=True) @ residual
        crps = np.mean((fit - seen) ** 2)
        if crps < best[0]:
            best = crps, np.clip(base_query + kernel_weights(to_query, h) @ residual, 0, 1)
    return best


def guided_job(job):
    n, seed = job
    x, y = draw_sample(np.random.default_rng([7, n, seed]), n)
    truth = gibbs_cdf(energy_true, BETA, QUERIES)
    zero_data, zero_query = np.zeros((n, len(GRID))), np.zeros_like(truth)
    score, plain = select_bandwidth(x, y, QUERIES, zero_data, zero_query)
    out = {"kernel": error(plain, truth)}
    guides = {"regression": regression_cdf(x, y)}
    for name, energy in (("wrong", energy_wrong), ("rough", energy_rough)):
        beta = fit_beta(energy, x, y)
        guides[name] = lambda at, e=energy, b=beta: gibbs_cdf(e, b, at)
    for name, cdf in guides.items():
        s, fit = select_bandwidth(x, y, QUERIES, cdf(x), cdf(QUERIES))
        out["guided_" + name] = error(fit, truth)
        out["choice_" + name] = error(fit if s < score else plain, truth)
    return "guided", n, out


def transfer_job(job):
    n, seed = job
    x, y = draw_sample(np.random.default_rng([11, n, seed]), n)
    beta, beta_wrong = fit_beta(energy_true, x, y), fit_beta(energy_wrong, x, y)
    form = fit_form(x, y)
    places = {"inside": (QUERIES, 1.0), "colder": (QUERIES, 2.0),
              **{f"x={v}": (np.array([v]), 1.0) for v in OUTSIDE}}
    out = {}
    for place, (at, cooling) in places.items():
        truth = gibbs_cdf(energy_true, cooling * BETA, at)
        zeros = np.zeros((n, len(GRID))), np.zeros((len(at), len(GRID)))
        out[place, "kernel"] = error(select_bandwidth(x, y, at, *zeros)[1], truth)
        out[place, "energy_true"] = error(gibbs_cdf(energy_true, cooling * beta, at), truth)
        out[place, "energy_form"] = error(form(at, cooling), truth)
        out[place, "energy_wrong"] = error(gibbs_cdf(energy_wrong, cooling * beta_wrong, at), truth)
    return "transfer", n, out


def run(job):
    kind, *rest = job
    return (guided_job if kind == "guided" else transfer_job)(rest)


if __name__ == "__main__":
    jobs = [("guided", n, r) for n in sorted(DESIGNS, reverse=True) for r in range(DESIGNS[n])]
    jobs += [("transfer", TRANSFER_N, r) for r in range(200)]
    guided, transfer = {n: {} for n in DESIGNS}, {}
    with Pool() as pool:
        for kind, n, out in pool.imap_unordered(run, jobs, chunksize=2):
            for k, v in out.items():
                (guided[n] if kind == "guided" else transfer).setdefault(k, []).append(v)

    rows = []

    def summarize(block, n, condition, method, values):
        v = np.sort(values)
        rows.append({"block": block, "n": n, "condition": condition, "method": method,
                     "mean": round(v.mean(), 3), "std_error": round(v.std(ddof=1) / len(v) ** 0.5, 3),
                     "replications": len(v)})
        return f"{method}={v.mean():.2f} ({v.std(ddof=1) / len(v) ** 0.5:.2f})"

    for n in DESIGNS:
        print(f"n={n}: " + "  ".join(summarize("guided", n, "inside", m, v)
                                     for m, v in sorted(guided[n].items())))
    print(f"Transfer, n={TRANSFER_N}")
    for place in ("inside", "x=1.5", "x=2.5", "colder"):
        print(f"  {place:7s} " + "  ".join(summarize("transfer", TRANSFER_N, place, m, v)
                                           for (p, m), v in transfer.items() if p == place))
    with open(HERE / "energy_limits.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
