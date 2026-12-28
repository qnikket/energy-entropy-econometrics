"""Run every level, then write the scoreboard, the tables and the figure. SMOKE=1 runs on shuffled outcomes."""
import subprocess
import sys
import time

from common import RESULTS, SMOKE, pd

STEPS = ["level1_digits.py", "level2_physics.py", "level3_economics.py", "level4_options.py", "level5_training.py"]


def main():
    here = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
    for step in STEPS:
        start = time.time()
        subprocess.run([sys.executable, f"{here}/{step}"], check=True)
        print(f"-- {step} finished in {time.time() - start:.0f} s\n", flush=True)
    board = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("*_verdicts.csv"))])
    board = board.sort_values("prediction")
    board.to_csv(RESULTS / "scoreboard.csv", index=False)
    print(f"{(board.held == 'yes').sum()} of {len(board)} predictions held")
    if not SMOKE:
        for step in ("followups.py", "report.py", "figure.py"):
            subprocess.run([sys.executable, f"{here}/{step}"], check=True)


if __name__ == "__main__":
    main()
