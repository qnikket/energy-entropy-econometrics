"""Draw the summary figure from the result files: what true and wrong knowledge did in each test."""
import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

from common import HERE, RESULTS, np, pd

ASSETS = HERE.parent / "docs" / "assets"


def tests():
    """One row per test: name, error with an energy or entropy method, with a numeric method given the same
    knowledge, and with wrong knowledge, all divided by the best error reached without knowledge."""
    read = lambda n: pd.read_csv(RESULTS / f"{n}.csv")  # noqa: E731
    out = []

    def add(name, e, blind, energy, numeric, wrong):
        best = min(e[m] for m in blind)
        out.append((name, e[energy] / best, e[numeric] / best, e[wrong] / best))

    d = read("level1_digits")
    d = d[d.n == 1000].groupby(["images", "method"]).error.mean()
    for place, name in (("upright", "Digits"), ("moved", "Digits, shifted and tilted")):
        add(name, d[place], ["Nearest neighbours", "Pixel energy, Gibbs weights", "Pixel energy, EEPM weights",
                             "Multiscale pixel energy", "SVM", "Random forest"],
            "Deformation energy, Gibbs weights", "SVM, moved copies added", "Wrong energy (turned or mirrored)")

    d = read("level2_physics")
    d = d[d["where"] == "beyond"].set_index(["data", "method"]).error
    for data, name in (("mercury", "Mercury vapour"), ("water", "Water vapour"), ("cars", "Stopping distance"),
                       ("enzyme, treated", "Enzyme, treated"), ("enzyme, untreated", "Enzyme, untreated")):
        add(name, d[data], ["Kernel", "Local linear", "Gaussian process", "Forest", "EEPM, no energy"],
            "Energy, form known", "Local linear, same knowledge", "Wrong energy")

    d = read("level3_budgets")
    d = d[d.test == "budgets, later years"]
    e = np.sqrt((d.mean_sq * d.n).groupby([d.method, d.knowledge]).sum() / d.n.groupby([d.method, d.knowledge]).sum())
    names = ["Linear regression", "Kernel", "Local linear", "Random forest", "EEPM"]
    best = min(e[m, "none"] for m in names)
    out.append(("Household budgets", e["EEPM", "true"] / best, min(e[m, "true"] for m in names if m != "EEPM") / best,
                e["EEPM", "wrong"] / best))

    d = read("level4_options")
    d = d[d["where"] == "beyond"].set_index(["surface", "method"]).percent
    for surface, name in (("S&P 500, April 2013", "S&P options, April"), ("S&P 500, June 2013", "S&P options, June"),
                          ("Crude oil, October 2012", "Crude oil options")):
        blind = [m for m in d[surface].index if "on" in m.split() or m.startswith("Volatility")]
        add(name, d[surface], blind, "Constraint + entropy, history as reference",
            "Constraint + quadratic, history as reference", "Lognormal law, one volatility")
    return out


def draw(rows, path, dark):
    surface, ink, muted, line = (("#0d1117", "#efefef", "#9c9c9c", "#2b3036") if dark else ("#ffffff", "#191919", "#666666", "#e4e4e4"))
    blue, orange = ("#338ced", "#e76624") if dark else ("#257de0", "#f47230")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "real-data"})
    fig, ax = plt.subplots(figsize=(9.2, 5.6), facecolor=surface)
    ax.set_facecolor(surface)
    y = np.arange(len(rows))[::-1]
    v = np.array([r[1:] for r in rows])
    ax.hlines(y, v.min(axis=1), v.max(axis=1), color=line, lw=2, zorder=1)
    ax.axvline(1, color=muted, lw=1.2, zorder=1)
    for k, (label, color, marker, size) in enumerate((("Energy or entropy method", orange, "o", 9.5),
                                                      ("Numeric method, same knowledge", blue, "s", 8),
                                                      ("Wrong knowledge", muted, "X", 8.5))):
        ax.plot(v[:, k], y, ls="", marker=marker, ms=size, color=color, mec=surface, mew=1.4, label=label, zorder=4 - k)
    ax.set(xscale="log", xlim=(0.085, 25), ylim=(-0.7, len(rows) + 0.5))
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10, 20], ["0.1", "0.25", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(length=0, colors=muted)
    for t in ax.get_yticklabels():
        t.set_color(ink)
    ax.grid(axis="x", color=line, lw=1)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0.94, len(rows) - 0.05, "knowledge helped", ha="right", va="center", color=muted, fontsize=10.5)
    ax.text(1.07, len(rows) - 0.05, "knowledge hurt", ha="left", va="center", color=muted, fontsize=10.5)
    ax.set_xlabel("Error divided by the error of the best method without knowledge, log scale", color=muted)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncols=3, frameon=False, labelcolor=ink,
               handletextpad=0.3, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, facecolor=surface, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    rows = tests()
    for r in rows:
        print(f"{r[0]:28s}" + "".join(f"{v:9.2f}" for v in r[1:]))
    draw(rows, ASSETS / "real-data-light.svg", dark=False)
    draw(rows, ASSETS / "real-data-dark.svg", dark=True)
