"""Every pass line of the twelve tests, first and second run side by side, read from the result files.

python experiments/states/report.py      writes experiments/states/RESULTS.md
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "states"
NAMES = {
    1: "Honesty: no count, no cause",
    2: "Straight lines",
    3: "False alarms",
    4: "A count is given",
    5: "A dial",
    6: "Two jobs, one average",
    7: "Batting averages",
    8: "Fathers and sons",
    9: "Pay and schooling",
    10: "One saved file, nine questions",
    11: "Ten textbook tables",
    12: "Next month's market",
}


def lines(folder, test):
    f = folder / f"test{test}_first_run_verdicts.csv"  # test 3 was repaired and run again at once: the first try counts
    f = f if f.exists() else folder / f"test{test}_verdicts.csv"
    return {r["claim"]: r for r in csv.DictReader(f.open())} if f.exists() else {}


def main():
    out = [
        "# All pass lines of the twelve tests",
        "",
        "Built by `report.py` from the files in `experiments/results/states`. The [short version is here](README.md).",
        "",
    ]
    held = [0, 0]
    total = [0, 0]
    for t, name in NAMES.items():
        first, second = lines(RESULTS / "first_engine", t), lines(RESULTS, t)
        out += [f"## {t}. {name}", "", "| Pass line | First run | Second run | Evidence, second run |", "|---|---|---|---|"]
        for claim in [*first, *[c for c in second if c not in first]]:
            say = []
            for i, run in enumerate((first, second)):
                r = run.get(claim)
                if r is None:
                    say.append("not run")
                    continue
                total[i] += 1
                held[i] += r["passed"] == "True"
                say.append("held" if r["passed"] == "True" else "**failed**")
            seen = (second.get(claim) or first[claim])["evidence"].replace("|", "/")
            out.append(f"| {claim.replace('|', '/')} | {say[0]} | {say[1]} | {seen} |")
        out.append("")
    out[3:3] = ["", f"First try: {held[0]} of {total[0]} held. Second run, after repairs and so not a fresh test: {held[1]} of {total[1]}."]
    (HERE / "RESULTS.md").write_text("\n".join(out).rstrip() + "\n")
    print(out[4])


if __name__ == "__main__":
    main()
