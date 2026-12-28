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

## Results

**Knowing something true about a system sometimes helped a lot. We saw no sign that writing it as a fixed distance or a known energy formula adds anything, and being wrong could be very costly.**

These tests use "energy" in a narrow sense: a distance fixed in advance, or a formula from a textbook. Only level 4 learns an energy over whole outcomes. Whether a learned energy helps elsewhere was [not tested](../docs/research-plan.md#88-correction-what-energy-and-entropy-mean).

22 of 33 [predictions](PREDICTIONS.md) held and 11 failed. The count flatters the project. Twelve of the 22 also held in smaller runs on made-up outcomes, where there is nothing to find, mostly because they predict a tie. The evidence is in the other ten (1c, 1d, 1f, 1g, 2b, 2c, 3d, 3e, 4d, 5a), two of which were marked easy in advance, and in the eleven that failed. [Every table is in RESULTS.md](RESULTS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/assets/real-data-dark.svg">
  <img alt="Dot chart of eleven tests. Each dot is an error divided by the error of the best method without knowledge. Energy or entropy methods given true knowledge beat that method in seven tests and lose in four. Numeric methods given the same knowledge do better than the energy methods in seven and worse in four. Wrong knowledge is worse than the best method without knowledge in all eleven, by up to 22 times." src="../docs/assets/real-data-light.svg">
</picture>

Digits are scored at 1,000 training images. All other rows predict beyond the observed data. The best method without knowledge is picked after seeing the errors, which makes it a hard rival. On water vapour the numeric method was tuned badly on nine readings, and with a wider bandwidth it matches the energy exactly. On stopping distance the wrong law ties the right one and hides behind it.

### Level by level

**1. Digits.** Calling pixel distance an energy changed nothing. Telling the method that a shifted or tilted digit is the same digit cut its errors by a third, from 11.3 to 7.2%. An ordinary support vector machine without that knowledge already reaches 7.4%, and given moved copies of the digits it reaches 3.5%.

**2. Physics.** For mercury, knowing the law cut the error beyond the data from 37 to 8%, and no method without the law came close. The other wins are weaker than they look. On water a plain straight line does nearly as well (1.3 against 1.2%). On both enzymes a line in log concentration, tried afterwards, beats the law. On stopping distance the law lost. The physics "energies" are ordinary curve fits to a known formula, so this level tests the value of the formula and not EEPM.

**3. Economics.** On wages and houses EEPM came within 3% of the best method and was never the best. Using how many people stand behind each average cut the error in average earnings from $1,380 to $1,040, and local linear regression gained even more. An ordinary regression on the individual people, tried afterwards, did better than both ($873). The survey behind these earnings caps them: 26% of people sit exactly at the 1978 maximum of $25,565. We missed this at first, and have not measured what it does to the answers here or in level 5. For household budgets, theory says that doubling all prices and total spending changes nothing. Using that rule helped three of five methods in later years and made one 2.6 times worse, and it hurt all five within the same years. The lowest error in later years came from plain linear regression without it.

**4. Options.** No method won on all three price lists. As the starting point for entropy, equal weights beat past returns on both S&P 500 lists and lost slightly on crude oil, against our prediction. The two S&P 500 lists are two months apart, so this is closer to one win than two.

**5. Job training.** Every adjustment removed about 90% or more of a $10,292 error. EEPM missed the truth by $947 and came fourth of five. That was inside our $1,000 limit, but two of three other tuning seeds would have missed it. On earnings *before* training, where the truth is also zero, every adjusted method missed by $1,300 to $1,750, which is a warning about all of these answers.

### Predictions that failed

| | Predicted | What happened |
|---|---|---|
| 2a | A known form halves the kernel's error in all five datasets | It did in three |
| 3f | Once counts are used, entropy toward equal weights gains less than 1% | It gained 2%, all of it from one split of twenty |
| 3g | With counts missing, entropy toward the counts clearly helps by at least 2% | It helped by 5%, but the interval includes no gain |
| 3h | In later years the constraint cuts error by at least 10% for the kernel, the forest and EEPM | 7, 42 and 14% |
| 3i | Given the constraint, EEPM is within 5% of the best numeric method | 16% worse than the forest |
| 3j | The wrong constraint is clearly worse than the true one for the same three methods | Not clear for the kernel |
| 3k | Within the same years the constraint hardly matters | It raised error by 8 to 27% for every local method |
| 4a | Constraint plus entropy halves the error of the best price smoother on all three lists | 30% better, 6.5 times worse, 32% worse |
| 4b | Entropy and quadratic distance agree within 20% | Each was clearly better once |
| 4c | Equal weights are a much worse starting point than past returns | Better on two lists, 12% worse on one |
| 4f | A volatility curve is a strong rival on at least two lists | On one |

### What explains them

Five separate AI reviewers recomputed the main numbers and tried to break our reading of them. No outside person has reviewed this yet. The checks below came **after** the results, so they are leads and not findings. [`followups.py`](followups.py) reruns the main ones.

- **On upright digits the weak part is the simple vote, not the energy.** The same deformation energy inside a support vector machine misreads 3.5%, level with moved copies. On moved digits the better learner barely helped, and the copies stay well ahead.
- **Small samples do not favour the energy.** The tables show it ahead on moved digits with 50 images. That came from a badly tuned competitor. On 56 new training sets, a support vector machine with default settings is ahead on upright digits and level on moved ones.
- **The budget data break in 1979.** The recorded food share drops by more than 6 points in one year at equal real spending, and no other year comes close. Raw prices reveal the year and the rule hides it. From 1979 on the harm disappears. Before 1979 it does too, once a single small household group that misleads the kernel and EEPM is left out of the score. We suspect that the survey changed, but found no document that says so.
- **Entropy of the weights added nothing once visit counts were used**, on twelve new splits as well. With the counts missing it helped again, by 8% on the new splits, but simply using the counts helps far more.
- **Entropy mattered in option pricing when the starting point was equal weights.** It then beat quadratic distance on all three lists, by factors of 1.6 to 5. The constraint without entropy or a starting point failed badly, by 403 and 578% on the S&P 500 lists.
- **EEPM trails entropy balancing on the job-training data** by about $430, because its comparison group still earned too much before the study.

### Where this leaves the hypotheses

| | Verdict so far |
|---|---|
| **Value.** Correct knowledge lowers error | Supported on digits and mercury. Mixed elsewhere |
| **Source.** The gain is the knowledge, not the energy form | No sign that a fixed distance or a known formula adds anything (1e and 2c held). Learned energies were not tested outside option pricing. The physics rows cannot separate the two, because both are curve fits to the same formula |
| **Transfer.** The advantage is largest beyond the data | Clear for mercury only |
| Optimized weights beat simpler ones | No. They usually tie, never clearly win, and sometimes lose |
| Entropy | Entropy of the row weights adds nothing beyond visit counts in regression. Entropy over outcomes was tried only in option pricing, where it gave the one lead, with equal starting weights |

These are small tests: five physical datasets that share three laws, two option markets, one training programme. Intervals over repeated splits reuse the same people and are too narrow as statements about new data.

### Corrected after the first run

The first run of level 4 used a general solver that stopped early on some entropy problems, usually while reporting success. It was replaced by one that proves each answer optimal. Seven errors changed, five of them for the lognormal starting point, and no verdict did.

## Rules

- The [predictions](PREDICTIONS.md) were committed before any method saw a real outcome. Code was debugged on shuffled or simulated outcomes.
- Failed predictions stay in the table. Checks made afterwards are kept apart from them.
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
| `followups.py` | Checks chosen after the results were known |
| `run_all.py`, `report.py`, `figure.py` | Run everything, then write the tables and the figure from the result files |
| [`PREDICTIONS.md`](PREDICTIONS.md) | The 33 predictions, as committed before the results |
| [`RESULTS.md`](RESULTS.md) | Every table |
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
