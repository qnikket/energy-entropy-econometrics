"""When does knowing the energy help?  The numbers and figure in the plan and README.

Outcomes are drawn from a Gibbs law with a double-well energy
    V(y; x) = y^4/4 - y^2/2 - x y,      density proportional to exp(-2 V).
Five estimates of the conditional CDF are compared with the truth:

    kernel          Gaussian kernel weights, no energy
    energy_true     the right energy, one fitted parameter
    energy_wrong    a single-well energy, one fitted parameter
    guided_true     right energy plus a kernel correction of its errors
    guided_wrong    wrong energy plus the same correction

Bandwidths are chosen by leave-one-out CRPS. This is a check of an idea with a
plain kernel. It is not the proposed estimator and not a benchmark.

Run:  python docs/checks/energy_ladder.py         (under a minute on 4 cores)
"""
import csv
import os
from multiprocessing import Pool
from pathlib import Path

# one math thread per worker process, or the workers fight over the processor
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
DESIGNS = {25: 1000, 50: 1000, 100: 800, 200: 600, 400: 400, 800: 200}  # n: replications

GRID = np.linspace(-4, 4, 201)
STEP = GRID[1] - GRID[0]
BETA = 2.0
QUERIES = np.linspace(-0.8, 0.8, 9)
BANDWIDTHS = np.r_[np.geomspace(0.04, 1.5, 11), 1e3]
METHODS = ("kernel", "energy_true", "energy_wrong", "guided_true", "guided_wrong")


def energy_true(y, x):
    return y**4 / 4 - y**2 / 2 - x * y


def energy_wrong(y, x):
    return y**2 / 2 - x * y


def gibbs_cdf(energy, beta, x):
    e = -beta * energy(GRID[None], x[:, None])
    c = np.cumsum(np.exp(e - e.max(1, keepdims=True)), axis=1)
    return c / c[:, -1:]


def fit_beta(energy, x, y):
    on_grid, at_y = -energy(GRID[None], x[:, None]), energy(y, x)

    def negative_log_likelihood(beta):
        e = beta * on_grid
        top = e.max(1)
        return np.mean(beta * at_y + top + np.log(np.exp(e - top[:, None]).sum(1) * STEP))

    return minimize_scalar(negative_log_likelihood, bounds=(0.01, 20), method="bounded",
                           options={"xatol": 1e-3}).x


def kernel_weights(sq_dist, h, leave_out=False):
    w = np.exp(-sq_dist / (2 * h * h)) + 1e-300
    if leave_out:
        np.fill_diagonal(w, 0)
    return w / w.sum(1, keepdims=True)


TRUTH = gibbs_cdf(energy_true, BETA, QUERIES)


def loss(F):
    """Integrated squared CDF error, averaged over query points, times 1000."""
    return 1000 * ((F - TRUTH) ** 2).sum(1).mean() * STEP


def one_replication(job):
    n, seed = job
    rng = np.random.default_rng([n, seed])
    x = rng.uniform(-1, 1, n)
    y = GRID[(gibbs_cdf(energy_true, BETA, x) < rng.random((n, 1))).sum(1)]
    seen = (y[:, None] <= GRID[None]).astype(float)
    to_query, to_data = (x[None] - QUERIES[:, None]) ** 2, (x[None] - x[:, None]) ** 2

    result, base = {}, {"kernel": (0 * seen, 0 * TRUTH)}
    for name, energy in (("true", energy_true), ("wrong", energy_wrong)):
        beta = fit_beta(energy, x, y)
        base["guided_" + name] = gibbs_cdf(energy, beta, x), gibbs_cdf(energy, beta, QUERIES)
        result["energy_" + name] = loss(base["guided_" + name][1])

    best = {k: (np.inf, None) for k in base}
    for h in BANDWIDTHS:
        W, L = kernel_weights(to_query, h), kernel_weights(to_data, h, leave_out=True)
        for k, (at_data, at_query) in base.items():
            error = seen - at_data
            crps = np.mean((at_data + L @ error - seen) ** 2)
            if crps < best[k][0]:
                best[k] = crps, loss(np.clip(at_query + W @ error, 0, 1))
    result.update({k: v[1] for k, v in best.items()})
    return n, result


def simulate():
    # large samples first, so no worker is left with a long job at the end
    jobs = [(n, r) for n in sorted(DESIGNS, reverse=True) for r in range(DESIGNS[n])]
    draws = {n: {m: [] for m in METHODS} for n in DESIGNS}
    with Pool() as pool:
        for n, result in pool.imap_unordered(one_replication, jobs, chunksize=2):
            for m in METHODS:
                draws[n][m].append(result[m])
    rows = []
    for n in DESIGNS:
        for m in METHODS:
            v = np.sort(draws[n][m])  # sorted so the sum does not depend on worker order
            rows.append({"n": n, "method": m, "mean": round(v.mean(), 3),
                         "std_error": round(v.std(ddof=1) / len(v) ** 0.5, 3),
                         "replications": len(v)})
    return rows


def draw(rows, path, dark):
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    surface, ink, muted, line = (("#0d1117", "#efefef", "#9c9c9c", "#2b3036") if dark
                                 else ("#ffffff", "#191919", "#666666", "#e4e4e4"))
    colors = ("#338ced", "#e76624", "#00a888") if dark else ("#257de0", "#f47230", "#00b894")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.fonttype": "none",
                         "svg.hashsalt": "energy-ladder"})
    mean = {(r["n"], r["method"]): r["mean"] for r in rows}
    sizes = list(DESIGNS)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True, facecolor=surface)
    for ax, kind, title in zip(axes, ("true", "wrong"),
                               ("The energy is right", "The energy is wrong")):
        ax.set_facecolor(surface)
        series = (("kernel", "Pattern matching only"), ("energy_" + kind, "Energy only"),
                  ("guided_" + kind, "Energy, corrected by data"))
        for (m, label), color in zip(series, colors):
            ax.plot(sizes, [mean[n, m] for n in sizes], color=color, lw=2, marker="o", ms=7.5,
                    mec=surface, mew=1.5, label=label, solid_capstyle="round", clip_on=False)
        ax.set(xscale="log", yscale="log", ylim=(0.08, 120))
        ax.set_xticks(sizes, [f"{n}" for n in sizes])
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.grid(axis="y", color=line, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, loc="left", color=ink, fontsize=12.5, fontweight="bold", pad=10)
        ax.set_xlabel("Observations", color=muted)
    axes[0].set_ylabel("Error, log scale (lower is better)", color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.065, 1.0), ncols=3,
               frameon=False, labelcolor=ink, handlelength=1.6, columnspacing=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.5)
    fig.savefig(path, facecolor=surface, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    rows = simulate()
    with open(HERE / "energy_ladder.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'n':>5}" + "".join(f"{m:>15}" for m in METHODS))
    for n in DESIGNS:
        print(f"{n:5d}" + "".join(f"{r['mean']:9.2f} ({r['std_error']:.2f})"
                                  for r in rows if r["n"] == n))
    ASSETS.mkdir(exist_ok=True)
    draw(rows, ASSETS / "energy-ladder-light.svg", dark=False)
    draw(rows, ASSETS / "energy-ladder-dark.svg", dark=True)
