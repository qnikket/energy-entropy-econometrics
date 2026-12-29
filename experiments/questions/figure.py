"""Draw the jump in t-statistics at 1.96, before and after rounding is counted, from the result files.

python experiments/questions/figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "questions"
ASSETS = HERE.parents[1] / "docs" / "assets"
ROWS = (
    ("earlier", "all", "All papers, 2005–2011"),
    ("recent", "all", "All papers, 2015 and 2018"),
    ("recent", "DID", "\u00a0\u00a0\u00a0\u00a0\u00a0Difference-in-differences"),
    ("recent", "IV", "\u00a0\u00a0\u00a0\u00a0\u00a0Instrumental variables"),
    ("recent", "RCT", "\u00a0\u00a0\u00a0\u00a0\u00a0Randomized experiments"),
    ("recent", "RDD", "\u00a0\u00a0\u00a0\u00a0\u00a0Regression discontinuity"),
)


def rows():
    out = []
    for which, group, name in ROWS:
        d = pd.read_csv(RESULTS / f"answer_{which}.csv")
        d = d[(d.group == group) & (d.line == 1.96)].set_index("method")
        out.append((name, *(100 * d.loc[m, ["excess", "low", "high"]].to_numpy(float) for m in ("no fix", "counting the ways"))))
    return out


def draw(data, path, dark):
    surface, ink, muted, line = ("#0d1117", "#efefef", "#9c9c9c", "#2b3036") if dark else ("#ffffff", "#191919", "#666666", "#e4e4e4")
    blue, orange = ("#338ced", "#e76624") if dark else ("#257de0", "#f47230")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "questions"})
    fig, ax = plt.subplots(figsize=(9.2, 4.6), facecolor=surface)
    ax.set_facecolor(surface)
    y = np.arange(len(data))[::-1] * 1.0
    for k, (label, color, marker, up) in enumerate(
        (("Taken as printed", blue, "s", 0.15), ("Rounding counted", orange, "o", -0.15)), start=1
    ):
        v = np.array([r[k] for r in data])
        ax.hlines(y + up, v[:, 1], v[:, 2], color=color, lw=2, zorder=2)
        ax.plot(v[:, 0], y + up, ls="", marker=marker, ms=9, color=color, mec=surface, mew=1.6, label=label, zorder=3)
    ax.axvline(0, color=muted, lw=1.2, zorder=1)
    ax.set(xlim=(-45, 125), ylim=(-0.6, len(data) - 0.4))
    ticks = range(-40, 121, 20)
    ax.set_xticks(list(ticks), [f"{t:+d}%" if t else "no jump" for t in ticks])
    ax.set_yticks(y, [r[0] for r in data])
    ax.tick_params(length=0, colors=muted)
    for t in ax.get_yticklabels():
        t.set_color(ink)
        t.set_horizontalalignment("left")
    ax.tick_params(axis="y", pad=185)
    ax.grid(axis="x", color=line, lw=1)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Extra tests just above 1.96 compared with just below, with 95% interval", color=muted)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncols=2, frameon=False, labelcolor=ink, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor=surface, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    data = rows()
    for name, a, b in data:
        print(f"{name:32s} as printed {a.round(0)}   counted {b.round(0)}")
    draw(data, ASSETS / "rounding-light.svg", dark=False)
    draw(data, ASSETS / "rounding-dark.svg", dark=True)
