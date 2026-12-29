"""Question 1, part A: invented t-statistics with a known truth, printed with the digits that real papers use.

    python rounding_worlds.py WORLD SEEDS [first seed]

Only the digits of real standard errors are used here. No real coefficient or t-value is read.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import printed as p  # noqa: E402

# step at 1.96, line asked about, tilt of coarse rows, rows kept, spread between articles
WORLDS = {
    "nothing": (0.0, 1.96, 0.0, 1.0, 0.0),
    "small step": (0.1, 1.96, 0.0, 1.0, 0.0),
    "step": (0.25, 1.96, 0.0, 1.0, 0.0),
    "large step": (0.5, 1.96, 0.0, 1.0, 0.0),
    "a quarter of the rows": (0.25, 1.96, 0.0, 0.25, 0.0),
    "coarse rows differ": (0.0, 1.96, 0.35, 1.0, 0.0),
    "coarse rows differ, step": (0.25, 1.96, 0.35, 1.0, 0.0),
    "articles differ": (0.0, 1.96, 0.0, 1.0, 0.5),
    "false line at 3": (0.25, 3.0, 0.0, 1.0, 0.0),
    "false line at 3.5": (0.25, 3.5, 0.0, 1.0, 0.0),
    "false line at 1.5": (0.25, 1.5, 0.0, 1.0, 0.0),
}
METHODS = ("no fix", "drop s<37", "smallest error", "uniform", "zda", "dsr")


def world(name, seed, digits):
    """One invented literature. The density of t is a smooth hump; tests just above 1.96 are kept more often."""
    step, line, tilt, share, spread = WORLDS[name]
    rng = np.random.default_rng([seed, list(WORLDS).index(name)])
    s, r, article = digits
    if share < 1:
        kept = rng.choice(np.unique(article), int(share * len(np.unique(article))), False)
        k = np.isin(article, kept)
        s, r, article = s[k], r[k], article[k]
    scale = np.exp(spread * rng.normal(size=article.max() + 1))[article]
    t = np.empty(len(s))
    left = np.arange(len(s))
    while len(left):
        q = rng.gamma(1.5, 1.6 * scale[left])
        keep = np.where(q > 1.96, 1, 1 / (1 + step)) * np.where(s[left] < 37, np.exp(-tilt * np.minimum(q, 8)), 1)
        good = rng.random(len(left)) < keep
        t[left[good]] = q[good]
        left = left[~good]
    c = np.floor(t * (s + rng.uniform(-0.5, 0.5, len(s))) / r + 0.5)
    return pd.DataFrame(dict(c=c, s=s, r=r, article=article)), t


def truth(name, digits, h=0.2, times=40):
    """The step asked about, and the true share above the line in a very large literature."""
    step, line, *_ = WORLDS[name]
    up = both = 0
    for i in range(times):
        _, t = world(name, 10_000 + i, digits)
        up += ((t > line) & (t < line + h)).sum()
        both += (np.abs(t - line) < h).sum()
    return (np.log1p(step) if line == 1.96 else 0.0), up / both


def one(name, seed, digits):
    line = WORLDS[name][1]
    d, t = world(name, seed, digits)
    rng = np.random.default_rng([7, seed])
    out = {"every digit known": p.from_t(t, d.article.to_numpy(), line), "counting the ways": p.counting(p.prepare(d), line)}
    out["counting, one curve"] = p.counting(p.prepare(d, classes=1), line)
    for m in METHODS:
        drawn = p.draws_of(m, d, rng) if m in ("uniform", "zda", "dsr") else None
        out[m] = p.published(m, d, line, ready=drawn)
    return [
        dict(world=name, seed=seed, method=k, step=v.step, step_error=v.step_error, share=v.share, share_error=v.share_error)
        for k, v in out.items()
    ]


def summary(rows, true_step, true_share):
    R = pd.DataFrame(rows)
    out = []
    for m, g in R.groupby("method", sort=False):
        a, b = g.step - true_step, g.share - true_share
        out.append(
            dict(
                method=m,
                step_bias=a.mean(),
                step_miss=np.sqrt((a**2).mean()),
                step_covered=(a.abs() < 1.96 * g.step_error).mean(),
                alarm=(g.step.abs() > 1.96 * g.step_error).mean(),
                share_bias=b.mean(),
                share_miss=np.sqrt((b**2).mean()),
                share_covered=(b.abs() < 1.96 * g.share_error).mean(),
            )
        )
    return pd.DataFrame(out).set_index("method")


if __name__ == "__main__":
    name, times, first = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
    z = np.load(sys.argv[4])
    k = (z["s"] > 0) & (z["r"] <= 100) & (z["r"] >= 0.01)
    digits = z["s"][k], z["r"][k], z["article"][k]
    true = truth(name, digits)
    rows = [x for i in range(first, first + times) for x in one(name, i, digits)]
    print(f"\n{name}: true step {true[0]:.3f}, true share above {true[1]:.4f}, {times} literatures")
    print(summary(rows, *true).round(4).to_string())
