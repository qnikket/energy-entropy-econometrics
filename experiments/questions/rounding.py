"""Question 1, parts B and C: real t-statistics.

    python rounding.py false FOLDER SET     steps at twelve lines that nobody cares about (should all be zero)
    python rounding.py coarse FOLDER SET    precise tests, printed again with fewer digits: who gets the answer back?
    python rounding.py piles FOLDER SET     piles at simple fractions, forecast for articles that were not used
    python rounding.py answer FOLDER SET    the three usual lines, by method, journal and period (run once, last)

    python rounding.py after FOLDER SET     checks that reviewers asked for once the answer was known

SET is recent (2015 and 2018) or earlier (2005 to 2011). Set SMOKE=1 for a dry run on invented t-statistics that
keep only the digits of the real standard errors.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import papers  # noqa: E402
import printed as p  # noqa: E402
from rounding_worlds import METHODS  # noqa: E402

SMOKE = bool(os.environ.get("SMOKE"))
FALSE_LINES = (1.0, 1.25, 4 / 3, 1.5, 1.75, 2.25, 7 / 3, 3.0, 3.25, 3.5, 3.75, 4.0)
FRACTIONS = ((1, 1), (4, 3), (3, 2), (2, 1), (5, 2), (3, 1), (7, 2), (4, 1))
DRAWN = ("uniform", "zda", "dsr")


def load(folder, which):
    d = getattr(papers, which)(folder, coefficient_too=not SMOKE)
    if SMOKE:  # invented literature with a step of 25% at 1.96 and real digits
        rng = np.random.default_rng(3)
        t = np.empty(len(d))
        left = np.arange(len(d))
        while len(left):
            q = rng.gamma(1.5, 1.6, len(left))
            good = rng.random(len(left)) < np.where(q > 1.96, 1, 0.8)
            t[left[good]] = q[good]
            left = left[~good]
        d["c"] = np.floor(t * (d.s + rng.uniform(-0.5, 0.5, len(d))) / d.r + 0.5)
    return d.dropna(subset=["c"]).reset_index(drop=True)


def everyone(d, line, ready=None, drawn=None, seed=0):
    """All methods on one line."""
    rng = np.random.default_rng([seed, 1])
    out = {"counting the ways": p.counting(ready or p.prepare(d), line)}
    for m in METHODS:
        given = (drawn or {}).get(m) if m in DRAWN else None
        out[m] = p.published(m, d, line, ready=given or (p.draws_of(m, d, rng) if m in DRAWN else None))
    return pd.DataFrame(
        [dict(line=line, method=k, step=v.step, error=v.step_error, share=v.share, share_error=v.share_error) for k, v in out.items()]
    )


def _one_line(job):
    folder, which, line = job
    return everyone(load(folder, which), line)


def false_lines(folder, which, workers=3):
    with ProcessPoolExecutor(workers) as pool:
        t = pd.concat(pool.map(_one_line, [(folder, which, a) for a in FALSE_LINES]))
    t["alarm"] = t.step.abs() > 1.96 * t.error
    print(t.assign(line=t.line.round(2)).pivot(index="line", columns="method", values="step").round(2).to_string())
    s = t.groupby("method", sort=False).agg(alarms=("alarm", "sum"), typical_step=("step", lambda v: v.abs().mean()))
    s["alarms, corrected for 12 looks"] = (t.step.abs() > 2.87 * t.error).groupby(t.method).sum()
    print(s.round(3).to_string())
    return t


def _coarse(job):
    folder, which, seed = job
    d = load(folder, which)
    rng = np.random.default_rng([seed, 2])
    fine = d[d.s >= 370].reset_index(drop=True)
    t = (fine.c * fine.r / fine.s).to_numpy()
    s = rng.choice(d.s.to_numpy(), len(fine))  # digits of any paper
    c = np.floor(t * (s + rng.uniform(-0.5, 0.5, len(s))) + 0.5)
    again = pd.DataFrame(dict(c=c, s=s, r=1.0, article=fine.article))
    out = []
    for line in (1.645, 1.96, 2.576):
        true = p.from_t(t, fine.article.to_numpy(), line)
        out.append(everyone(again, line, seed=seed).assign(seed=seed, true_step=true.step, true_share=true.share))
    return pd.concat(out)


def coarse(folder, which, times=30, workers=3):
    with ProcessPoolExecutor(workers) as pool:
        t = pd.concat(pool.map(_coarse, [(folder, which, i) for i in range(times)]))
    t["a"], t["b"] = t.step - t.true_step, t.share - t.true_share
    g = t.groupby(["line", "method"], sort=False)
    s = g.agg(
        true_step=("true_step", "first"),
        step_bias=("a", "mean"),
        step_miss=("a", lambda v: np.sqrt((v**2).mean())),
        true_share=("true_share", "first"),
        share_bias=("b", "mean"),
        share_miss=("b", lambda v: np.sqrt((v**2).mean())),
    )
    print(s.round(4).to_string())
    return t


def piles(folder, which):
    """Fit on half of the articles, then forecast how many tests of the other half print each simple fraction."""
    d = load(folder, which)
    d = d[p.in_window(d.c, d.s, d.r)]
    names = np.random.default_rng(4).permutation(d.article.unique())
    half = d.article.isin(names[: len(names) // 2])
    a, b = d[half], d[~half]
    m = p.counting(p.prepare(a), 1.96).fit
    T = len(p.MIDDLE)
    f = np.exp(m.F @ m.b - (m.F @ m.b).max())
    sizes, n = np.unique(b[["s", "r"]].to_numpy(float), axis=0, return_counts=True)
    group = p.digit_class(sizes[:, 0])
    all_of = p.all_ways(*sizes.T)
    total = np.array([w @ f[g * T : (g + 1) * T] for w, g in zip(all_of, group)])
    t = b.c * b.r / b.s
    out = []
    for x, y in FRACTIONS:
        c = x / y * sizes[:, 0] / sizes[:, 1]
        can = np.abs(c - np.round(c)) < 1e-9
        K = p.ways(np.round(c[can]), *sizes[can].T)
        chance = np.array([(K[i] @ f[g * T : (g + 1) * T])[0] for i, g in enumerate(group[can])]) / total[can]
        ways = (n[can] * chance).sum()
        # a smooth curve without the ways: tests spread evenly in t around this value
        smooth = ((np.abs(t - x / y) < 0.1) & (np.abs(t - x / y) > 1e-9)).sum() / 0.2 * 0.01
        hit = np.abs(t - x / y) < 1e-9
        per = hit.groupby(b.article).sum() - pd.Series(
            np.bincount(pd.factorize(b.article)[0]) * hit.mean(), index=b.article.unique()
        ).reindex(hit.groupby(b.article).sum().index)
        out.append(dict(fraction=f"{x}/{y}", seen=hit.sum(), ways=ways, smooth_curve=smooth, error=np.sqrt((per**2).sum())))
    s = pd.DataFrame(out).set_index("fraction")
    s["standard scores off"] = (s.seen - s.ways) / s.error
    print(s.round(1).to_string())
    return s.reset_index()


def _answer(job):
    folder, which, name, line = job
    d = load(folder, which)
    pick = groups(d, which)[name]
    return everyone(d[pick].reset_index(drop=True), line).assign(group=name, rows=int(pick.sum()))


def groups(d, which):
    out = {"all": np.ones(len(d), bool)}
    if which == "recent":
        out |= {m: (d.method == m).to_numpy() for m in ("DID", "IV", "RCT", "RDD")}
        out |= {"finance journals": (d.FINANCE == 1).to_numpy(), "2015": (d.year == 2015).to_numpy(), "2018": (d.year == 2018).to_numpy()}
    else:
        out |= {
            "main tests": d.main.astype(str).str.lower().isin(["1", "1.0", "yes"]).to_numpy(),
            "2005-2007": (d.year <= 2007).to_numpy(),
            "2008-2011": (d.year > 2007).to_numpy(),
        }
    return out


def answer(folder, which, workers=3):
    d = load(folder, which)
    jobs = [(folder, which, g, line) for g in groups(d, which) for line in ((1.645, 1.96, 2.576) if g == "all" else (1.96,))]
    with ProcessPoolExecutor(workers) as pool:
        t = pd.concat(pool.map(_answer, jobs))
    t["excess"] = np.expm1(t.step)
    t["low"], t["high"] = np.expm1(t.step - 1.96 * t.error), np.expm1(t.step + 1.96 * t.error)
    show = t[t.method.isin(["counting the ways", "no fix", "drop s<37", "zda", "dsr"])]
    show = show.assign(text=[f"{a:+.0%} ({b:+.0%} to {c:+.0%})" for a, b, c in zip(show.excess, show.low, show.high)])
    print(show.pivot(index=["line", "group", "rows"], columns="method", values="text").to_string())
    return t


def _after(job):
    """The jump as printed, counted, and the difference between the two, which share the same articles."""
    folder, which, name, say, bends = job
    d = load(folder, which)
    d = d[groups(d, which)[name]]
    d = p.one_say(d) if say == "every article" else d[p.in_window(d.c, d.s, d.r)]
    if say == "weights in the file":  # one over all tests of the article, also those that do not enter here
        d = d.assign(n=d.weight_article * len(d) / d.weight_article.sum())
    d = d.reset_index(drop=True)
    a, b = p.published("no fix", d, 1.96, knots=bends), p.counting(p.prepare(d), 1.96, knots=bends)
    t = (d.c * d.r / d.s).to_numpy()
    seen = (pd.unique(d.article[(t > p.WINDOW[0]) & (t <= p.WINDOW[1])]), pd.unique(d.article))  # the order of articles in each fit
    apart = [pd.Series(v.fit.by_article[:, -1], names) for v, names in zip((a, b), seen)]
    fall, error = a.step - b.step, float(np.sqrt((apart[0].sub(apart[1], fill_value=0) ** 2).sum()))
    out = dict(group=name, counts_once=say, bends=bends, tests=len(d), articles=d.article.nunique())
    for k, v in (("printed", a), ("counted", b)):
        out |= {
            k: np.expm1(v.step),
            f"{k}_low": np.expm1(v.step - 1.96 * v.step_error),
            f"{k}_high": np.expm1(v.step + 1.96 * v.step_error),
        }
    return out | dict(fall=fall, fall_error=error, share_gone=fall / a.step)


def after(folder, which, workers=3):
    names = ("all", "main tests") if which == "earlier" else ("all", "DID", "IV", "RCT", "RDD")
    ways = ("every test", "every article", *(["weights in the file"] if which == "earlier" else []))
    jobs = [(folder, which, g, say, bends) for g in names for say in ways for bends in p.KNOTS]
    with ProcessPoolExecutor(workers) as pool:
        t = pd.DataFrame(pool.map(_after, jobs))
    show = t.copy()
    for k in ("printed", "counted"):
        show[k] = [f"{a:+.0%} ({b:+.0%} to {c:+.0%})" for a, b, c in zip(t[k], t[f"{k}_low"], t[f"{k}_high"])]
    print(show.drop(columns=[c for c in show if c.endswith(("_low", "_high"))]).round(3).to_string(index=False))
    return t


if __name__ == "__main__":
    what, folder, which = sys.argv[1:4]
    t = dict(false=false_lines, coarse=coarse, piles=piles, answer=answer, after=after)[what](folder, which)
    if len(sys.argv) > 4:
        t.to_csv(sys.argv[4], index=False)
