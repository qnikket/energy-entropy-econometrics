# Experiments on real data

Five levels, from simple to complex. Each asks the same question: **does knowing something true about the system beat learning patterns from the data, and does it matter whether that knowledge is written as an energy?**

| Level | Data | Outside knowledge |
|---|---|---|
| 1. Digits | MNIST images | A shifted or tilted digit is the same digit |
| 2. Physics | Vapour pressure, stopping distance, enzyme rates | The textbook energy law |
| 3. Economics | Wages, houses, GDP growth, earnings, household budgets | None, except budgets: only real prices and spending matter |
| 4. Finance | S&P 500 and crude oil options | No-arbitrage |
| 5. Cause and effect | Job-training experiment | None: a stress test with a known answer |

Where there is outside knowledge, the competitors include numeric methods without it, numeric methods given the *same* knowledge, and usually a method given *wrong* knowledge.

<!-- results -->

## Rules

- The [predictions](PREDICTIONS.md) were committed before any method saw a real outcome. Code was debugged on shuffled or simulated outcomes.
- Failed predictions stay in the table.
- Every download is pinned to an exact version and verified by checksum. No dataset is stored here.
- This is a development round, not the confirmatory benchmark in the [research plan](../docs/research-plan.md#8-experiments).

## Run it

Python 3.11 or later, on four cores.

```bash
pip install -r experiments/requirements.txt

pytest experiments/tests              # the solver against an independent one, and the competitors
SMOKE=1 python experiments/run_all.py # quick run on made-up outcomes
python experiments/run_all.py         # the real thing
```

## Files

| File | Purpose |
|---|---|
| `eepm.py` | Prototype of the estimator. Every solve reports how far it can be from optimal |
| `common.py` | Data access, competing methods, scoring |
| `level1_digits.py` to `level5_training.py` | One script per level |
| `results/` | Errors for every method, and whether each prediction held |

## Data sources

| Data | Source |
|---|---|
| Digits | MNIST (LeCun, Cortes and Burges) |
| Vapour pressure of mercury | *Handbook of Chemistry and Physics*, 1973, through R |
| Vapour pressure of water | Forbes's 1857 measurements, through R package MASS |
| Stopping distances | Ezekiel, 1930, through R |
| Enzyme rates | Treloar, 1974, through R |
| Wages | Wooldridge, *Introductory Econometrics*, `wage1` |
| Houses | Anglin and Gençay, 1996, through R package AER |
| GDP | World Bank, through [datasets/gdp](https://github.com/datasets/gdp) |
| Household budgets | Bollino, Perali and Rossi, 2000, through R package Ecdat |
| Options | R package RND. S&P 500 history from James et al., *An Introduction to Statistical Learning*; oil prices from the US Energy Information Administration through [datasets/oil-prices](https://github.com/datasets/oil-prices) |
| Job training | LaLonde, 1986, and Dehejia and Wahba, 1999, through Cunningham, *Causal Inference: The Mixtape* |

The household budget file stores each share divided by the square root of `pct / 100`, which its documentation does not mention. The code undoes this and checks that the shares then add to one in every row.
