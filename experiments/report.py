"""Turn the result files into RESULTS.md, so that no number is copied by hand."""
import re

from common import HERE, RESULTS, np, pd


def md(frame, digits):
    """A pandas table as Markdown. The best (smallest) number in each column is bold."""
    head = [str(c) for c in frame.columns]
    out = ["| Method | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    best = frame.min()
    for name, row in frame.iterrows():
        cells = ["" if pd.isna(v) else (f"**{v:,.{digits}f}**" if v == best[c] else f"{v:,.{digits}f}") for c, v in row.items()]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def wide(frame, column, value, scale=1.0):
    return frame.pivot_table(index="method", columns=column, values=value, sort=False) * scale


def scoreboard():
    v = pd.concat([pd.read_csv(f) for f in RESULTS.glob("level*_verdicts.csv")]).sort_values("prediction")
    v.to_csv(RESULTS / "scoreboard.csv", index=False)
    lines = [f"{(v.held == 'yes').sum()} of {len(v)} predictions held.", "",
             "| | Prediction | Held? | Evidence |", "|---|---|---|---|"]
    lines += [f"| {r.prediction} | {r.statement} | {'yes' if r.held == 'yes' else '**no**'} | {r.evidence} |" for r in v.itertuples()]
    return "\n".join(lines)


def afterwards():
    """Checks chosen after the results were known. Kept apart because they cannot count as tests."""
    files = [RESULTS / f"followups_{p}.csv" for p in ("digits", "physics", "visits", "budgets", "options", "training")]
    if not all(f.exists() for f in files):
        return []
    d = pd.concat([pd.read_csv(f) for f in files])
    out = ["\n## Checks made afterwards\n\nThese were chosen **after** the results above were known, to find out what explains them. "
           "They change no verdict, and each needs a fresh test before anyone relies on it.\n"]
    for part, title in (("digits", "Digits, percent misread"), ("physics", "Physics beyond the data, percent"),
                        ("visits", "Average earnings, dollars"), ("budgets", "Household budgets, percentage points"),
                        ("options", "Options beyond the observed strikes, percent"), ("training", "Job training, dollars from zero")):
        out.append(f"\n### {title}\n")
        g = d[d.part == part]
        jump = g[g.check == "change in food share"]
        for check, t in g[g.check != "change in food share"].groupby("check", sort=False):
            t = t.assign(case=t.case.fillna("error"))
            digits = {"visits": 0, "training": 0, "budgets": 2}.get(part, 1)
            if part == "training":
                names = [r.method if r.case == "error" else f"{r.method}, {r.case}" for r in t.itertuples()]
                rows = "\n".join(f"| {n} | {v:+,.0f} |" for n, v in zip(names, t.value))
                out.append(f"\n**{check}**\n\n| Method | miss |\n|---|---|\n{rows}\n")
            else:
                out.append(f"\n**{check}**\n\n{md(t.pivot_table(index='method', columns='case', values='value', sort=False), digits)}\n")
        if len(jump):
            top = jump.set_index("case").value
            rest = top.drop("1978 to 1979")
            out.append(f"\nChange in the food share between neighbouring years, at equal real spending and household size: "
                       f"{top['1978 to 1979']:+.1f} points from 1978 to 1979, and between {rest.min():+.1f} and {rest.max():+.1f} "
                       "in every other pair of years.\n")
    return out


def main():
    parts = ["# Results\n\nWritten by `report.py` from the files in `results/`. "
             "Lower is better in every table, and the best number in each column is bold. "
             "[What the numbers mean](README.md#results).\n\n## Predictions\n", scoreboard()]

    d = read("level1_digits")
    for place in ("upright", "moved"):
        t = wide(d[d.images == place], "n", "error", 100)
        parts += [f"\n## Level 1. Digits, {place} test images\n\nPercent misread, by number of training images.\n", md(t, 1)]

    d = read("level2_physics")
    for where, text in (("inside", "inside the data"), ("beyond", "beyond the data")):
        t = wide(d[d["where"] == where], "data", "error", 100)
        parts += [f"\n## Level 2. Physics, {text}\n\nError in percent. For mercury and water it is the error in logs times 100, "
                  "which is close to percent when small. When large it is not: 243 means pressures 82 to 95 percent too low.\n", md(t, 1)]

    t = wide(read("level3_ordinary"), "test", "error")
    g = read("level3_growth")
    g["sq"] = g.mean_sq * g.n
    g = g.groupby("method", sort=False)[["sq", "n"]].sum()
    t["growth"] = np.sqrt(g.sq / g.n)
    parts += ["\n## Level 3. Wages, houses and growth\n\nRoot mean squared error, in logs.\n", md(t, 4)]

    v = read("level3_visits").groupby("method", sort=False).excess.mean().clip(lower=0) ** 0.5 * 1000
    parts += ["\n## Level 3. Visit counts\n\nError in dollars, after removing the noise left in the held-out averages.\n",
              md(v.to_frame("average earnings by age and schooling"), 0)]

    b = read("level3_budgets")
    late, same = b[b.test == "budgets, later years"].copy(), b[b.test == "budgets, same years"]
    late["sq"] = late.mean_sq * late.n
    s = late.groupby(["method", "knowledge"], sort=False)[["sq", "n"]].sum()
    late = np.sqrt(s.sq / s.n).unstack("knowledge")[["none", "true", "wrong"]]
    same = same.pivot_table(index="method", columns="knowledge", values="error", sort=False)[["none", "true", "wrong"]]
    for text, t in (("later years", late), ("same years", same)):
        t.columns = ["no knowledge", "true constraint", "wrong constraint"]
        parts += [f"\n## Level 3. Household budgets, {text}\n\nError in percentage points of the budget.\n", md(100 * t, 2)]

    d = read("level4_options")
    for where, text in (("beyond", "beyond the observed strikes"), ("inside", "between observed strikes")):
        t = wide(d[d["where"] == where], "surface", "percent")
        parts += [f"\n## Level 4. Options, {text}\n\nMean absolute error in percent of the price.\n", md(t, 1)]
    t = wide(d[d["where"] == "beyond"], "surface", "median_percent")
    parts += ["\nThe same with the median in place of the mean, which cheap options cannot dominate:\n", md(t, 1)]

    d = read("level5_training")
    d["show"] = [f"{m:+,.0f} ({s:,.0f})" for m, s in zip(d.miss, d.std_error_of_miss)]
    t = d.pivot(index="method", columns="test", values="show")[["zero effect", "training", "past earnings"]]
    order = d[d.test == "zero effect"].set_index("method").miss.abs().sort_values().index
    parts += ["\n## Level 5. Job training\n\nDistance from the truth in dollars, with an approximate standard error. "
              f"The experiment's own answer for training is ${d[d.test == 'training'].truth.iloc[0]:,.0f}.\n",
              "| Method | " + " | ".join(t.columns) + " |\n|---|---|---|---|\n"
              + "\n".join(f"| {m} | " + " | ".join(t.loc[m]) + " |" for m in order)]
    parts += ["\nThe forest's standard error rests on 8 half samples, the others on 24. Its answer also depends on its random seed.\n"]
    parts += afterwards()
    (HERE / "RESULTS.md").write_text(re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).rstrip() + "\n")
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
