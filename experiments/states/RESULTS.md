# All pass lines of the twelve tests

Built by `report.py` from the files in `experiments/results/states`. The [short version is here](README.md).

First try: 44 of 49 held. Second run, after repairs and so not a fresh test: 46 of 49.

## 1. Honesty: no count, no cause

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| No count, no cause | held | held | named a cause in 0 of 200 identical pairs |
| With the count, both twins get the right cause | held | held | 0 wrong of 400 |
| Finer cutting changes nothing | held | held | largest change 0e+00 |
| New totals alone never look like pull | held | held | largest change in pull 1e-12; warned in 157 of 200 worlds |
| Impossible counts are refused | held | held | 3 of 3 |

## 2. Straight lines

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Plain system equals OLS and logit | held | held | largest relative gap in a slope: OLS 3e-12, logit 4e-11 |
| 100 rows, 20 inputs: within 10% of the better of OLS and ridge | held | held | error states 1.246, OLS 1.282, ridge 1.228, average only 2.020 |
| 300 rows, 20 inputs: within 10% of the better of OLS and ridge | held | held | error states 1.071, OLS 1.075, ridge 1.071, average only 2.003 |
| 1000 rows, 20 inputs: within 10% of the better of OLS and ridge | held | held | error states 1.020, OLS 1.020, ridge 1.020, average only 1.991 |
| 3000 rows, 20 inputs: within 10% of the better of OLS and ridge | held | held | error states 1.010, OLS 1.010, ridge 1.010, average only 1.999 |

## 3. False alarms

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Unrelated columns, plain: alarms in at most 6.4% of tables | held | held | 5.8% |
| Unrelated columns, skewed and tied: alarms in at most 6.4% of tables | held | held | 6.0% |
| Unrelated columns, groups of six: alarms in at most 6.4% of tables | **failed** | held | 5.0% |
| Unrelated columns, slow series: alarms in at most 6.4% of tables | held | held | 5.3%; warned in 100.0% |
| Unrelated columns, random walks: alarms in at most 6.4% of tables | held | held | 5.1%; warned in 100.0% |
| Warns on random walks | held | held | 100.0% |
| Finds a link of 0.3 in at least 80% | held | held | 93.5% |

## 4. A count is given

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Right cause in 95% of the pure worlds | held | held | cheaper 98.5%, more ways 98.0% |
| Intervals cover the true pull 93-97% of the time | held | held | 95.6% of 800 |
| Ties Poisson regression with an offset | held | held | largest gap 8e-15 |
| Merging slices keeps the answer | held | held | average price 0.0401 fine, 0.0401 merged, 0.0400 true; 0.0217 when thickness is ignored |
| Particle intervals cover the truth 93-97% of the time | held | held | 96.5%, merged 97.0% |

## 5. A dial

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Beats equal cells in 90% of worlds | held | held | 100.0%; average miss 0.0025 against 0.1591 |
| Miss below a quarter of 'nothing changes' | held | held | 0.0025 against 0.0527 |
| Catches a sudden doubling of the ways in 70% | held | held | caught 83.5%, false alarms 4.5% |
| Mercury pressure at 320-360 C within 5% | held | held | largest miss 1.0%; energy cost 59.9 kJ/mol; log line in plain temperature misses by 61%, no ways by 96% |

## 6. Two jobs, one average

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Right number of states in 90% at moderate noise | held | held | noise 15: 97% and 100%; noise 25: 37% and 98% |
| One state for a single hump in 95% | held | held | bell 100.0%, fat 100.0%, flat 97.5%, skewed 100.0% |
| Held-out score level with a mixture (within 2% on average) | held | held | +0.9% on average, +2.3% at worst |
| Old Faithful has two states | held | held | 2 states, night codes left out; a short one was followed by a long one 104 of 104 times |
| Old Faithful: held-out score level with the best ordinary method (within 2%) | held | held | system 2.405, one logit per cut 2.485, two-state chain 2.578, regression, free shape 3.459, regression 3.533 |

## 7. Batting averages

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| .300 at 10-66 at-bats is explained by the ways | held | held | 128 seasons, 111 expected from 6.3 times the usual ways, 10 if the ways are ignored |
| .299 at 67-199 at-bats is explained by the ways | held | held | 24 seasons, 27 expected from 1.30 times the usual ways |
| The ways fit at least 85% of the other averages checked in the two lower groups | held | held | 92% of 26 within 95% error |
| At 200+ the verdict at .300 does not depend on the curve | held | held | usual: 62 seen, 40 expected, z 3.5; one more bend: 62 seen, 41 expected, z 3.3 |

## 8. Fathers and sons

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| The two usual measures clearly disagree in at least 3 of 15 comparisons, and the page warns | held | held | 3 of 15 |
| The pull at equal totals agrees with a log-linear model in at least 12 of 15 | **failed** | **failed** | 10 of 15 |

## 9. Pay and schooling

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Three sentences written beforehand hold on fresh rows | held | held | 3 of 3 |
| Held-out score at least level with one logit per cut | held | held | system 2.6793, tuned trees 2.6824, one logit per cut, bent 2.6829, one logit per cut 2.6865, boosted trees 2.6875, regression, free shape 2.7001, changing-width regression 2.7087, regression 2.7185, quantile 2.7332, shares only 2.9888 |

## 10. One saved file, nine questions

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Same answers and same error bars after the data are gone | held | held | largest change 0e+00; file 510 kB, table 319 kB |
| Within 2% of the best rival on average | held | held | +0.01% on average, +1.48% at worst (part-time from everything) |
| The order of the columns hardly matters (within 2%) | **failed** | held | 0.00% at worst (pay, schooling hidden for the young) |

## 11. Ten textbook tables

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Runs on all ten tables with no hand setting | held | held | 10 of 10 |
| Level or better than a changing-width regression on 4 of the 6 larger tables | held | held | 6 of 6: bwght, crime1, k401k, twoyear, smoke, mroz |
| Within 1% of the best of six rivals on 4 of the 6 larger tables | held | held | 5 of 6: bwght, k401k, twoyear, smoke, mroz |
| Error of the average within 3% of the textbook regression | held | held | -1.2% on average, +1.6% at worst (gpa1) |

## 12. Next month's market

| Pass line | First run | Second run | Evidence, second run |
|---|---|---|---|
| Beats last month's swings in both periods | **failed** | **failed** | 1980-1999: 2.945 against 2.950; 2000-2018: 2.945 against 2.911; gap +0.0142, error 0.0118 |
| Beats GARCH, fat tails in both periods | **failed** | **failed** | 1980-1999: 2.945 against 2.954; 2000-2018: 2.945 against 2.926; gap +0.0049, error 0.0110 |
| Beats always the same in both periods | held | held | 1980-1999: 2.945 against 2.996; 2000-2018: 2.945 against 2.996; gap -0.0505, error 0.0125 |
