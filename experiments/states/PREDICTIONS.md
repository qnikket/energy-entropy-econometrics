# Predictions for the states tests

Written before any test was run for real. The code in this folder was committed at the same time. It had only been run with `SMOKE=1`, which uses other made-up worlds, and real tables with every column shuffled.

The idea is in [docs/states.md](../../docs/states.md).

## What was already seen

| Test | Seen before |
|---|---|
| 1–6, made-up worlds | A short run on other worlds, used to repair the code and to check that the pass lines can be reached |
| 5, mercury | Yes, many times. Weak evidence |
| 6, Old Faithful | Yes, and used to improve the engine. Weak evidence |
| 7, baseball | 1901–1962 only. There, .300 at 10–66 at-bats was seen 167 times with 165–172 expected. For 200+ at-bats in 1975–2008 the extra at .300 is published (Pope and Simonsohn 2011) |
| 8, fathers and sons | The table is famous, but I have not opened it |
| 9 and 10, pay | The usual regression (0.086 per year of schooling, R² 0.335), and that 37.5% have 12 years. An early smoke run shuffled pay and schooling only, so it also showed that part-time work is about 2 points rarer at age 50 than at 30 |
| 11, textbook tables | Their published slopes. `ceosal1`, `vote1`, `meap93` and `wage1` were used to develop the engine and are not among the ten |
| 12, the market | Months next to each other are nearly unrelated in their average |

Four faults were found and fixed in the smoke runs: the counter of states saw two in one flat hump, two versions of a fit were compared on different scales, a solver got stuck when no input mattered, and the baseball count ignored that short seasons scatter more. Each now has a check.

## Rules

- **Score:** minus the log of the chance given to what happened, on held-out rows, over about 20 slices. Every method gets the same 0.1% mixed in evenly. Lower is better.
- **No settings by hand.** The engine is the same in every test.
- **Every line below is reported**, passed or failed.
- "Chance" is my own guess that the line passes.

## Part 1. Does it work?

| Test | Pass line | Chance |
|---|---|---|
| 1 | 200 pairs of identical tables with different causes: never names a cause without a count | 99% |
| 1 | Finer cutting changes the pull by less than 1e-10. New totals alone never look like pull. Impossible counts are refused | 97% |
| 2 | The plain system equals least squares (1e-8) and logit (1e-6) | 98% |
| 2 | With 20 inputs and 100, 300, 1,000 or 3,000 rows: error within 10% of the better of least squares and ridge | 95% |
| 3 | Unrelated columns raise an alarm in at most 6.4% of 1,000 tables, for each of five kinds of data | 70% for all five |
| 3 | Warns on 95% of random walks. Finds a link of 0.3 in 80% | 97% |
| 4 | Names the right cause in 95% of the worlds with one cause. Intervals cover the truth 93–97% of the time. Ties Poisson regression with an offset | 85% |
| 4 | Merging slices of a column of particles keeps the answer within 1% | 95% |
| 5 | Beats equal cells in 90% of worlds, with a miss below a quarter of "nothing changes" | 97% |
| 5 | Catches a sudden doubling of the ways in 70% (the smoke run showed that 80% cannot be reached with 5,000 rows) | 85% |
| 5 | Mercury pressure at 320–360 °C within 5%, learned at 200–300 °C | 99%, seen |
| 6 | Right number of states in 90%. One state for a single hump in 95% | 80% |
| 6 | Held-out score within 2% of a mixture, on average | 85% |
| 6 | Old Faithful: two states, and a score within 2% of the best ordinary method | 95%, seen |

**If tests 1–4 fail, they are repaired before the real data are opened.**

## Part 2. Does it tell us anything on real data?

**Test 7. Batting averages.** A small state is a pair (at-bats, hits). The ways into a printed average are the pairs that round to it. Seasons after 1962 only.

| Pass line | Chance |
|---|---|
| .300 at 10–66 at-bats is explained by the ways (within 95% error) | 85% |
| .299 at 67–199 at-bats is explained by the ways | 85% |
| The ways fit at least 85% of 26 checks at thirteen averages in the two lower groups | 75% |
| At 200+ at-bats (1963–74 and 2009–25), the verdict at .300 is the same with one more bend in the curve | 80% |

I expect more .300 seasons at 200+ than the ways explain (65%). If so, it will be called "push or selection": a manager can also sit a player who has just reached .300.

**Test 8. Fathers and sons** in the United States, Britain and Japan. The state is "the son stays in his father's class", five classes, three pairs of countries.

| Pass line | Chance |
|---|---|
| Observed over expected and the odds at equal totals clearly disagree in at least 3 of 15, and the page warns | 65% |
| The odds at equal totals agree with a log-linear model in at least 12 of 15 | 75% |

I expect the disagreements mostly among farmers, whose share differs most between these countries. If the log-linear model agrees everywhere, then an expert already had this answer, and the page only adds the warning.

**Test 9. Pay on schooling**, 28,155 men in 1988. 60% to build, 40% held out. The states: top fifth of pay, bottom fifth, part-time, top fifth with at most 12 years of schooling, bottom fifth with at least 16. Three sentences must hold on the held-out rows, each with its 95% interval clear of zero:

| | Sentence | Chance |
|---|---|---|
| 1 | From 12 to 16 years of schooling, the share in the top fifth rises by more points than the share in the bottom fifth falls | 75% |
| 2 | Men who are well paid without college fill fewer kinds of life than men who are low paid without college. A kind is age in five groups, ethnicity, city, region and part-time | 80% |
| 3 | Among well-paid men, having no college is more common over 50 than under 35 | 85% |

Sentences 2 and 3 cannot be read off a regression, quantile or distribution page. A careful person with the table in hand could still work them out with a cross-table.

| Pass line | Chance |
|---|---|
| The held-out score is at least level with one logit per cut point | 85% |

**Test 10. One saved file, nine questions**, on 10,000 of the same rows.

| Pass line | Chance |
|---|---|
| Same answers and same error bars after the table is deleted | 98% |
| Within 2% of the best rival on average. The rivals are a logit and boosted trees trained for each question, one joint normal, and plain shares | 85% |
| Reversing the order of the columns moves no score by more than 2% | 75% |

**Test 11. Ten textbook tables, no hand settings.** Outcomes and inputs come from the textbook. The larger tables are `bwght`, `crime1`, `k401k`, `twoyear`, `smoke` and `mroz`.

| Pass line | Chance |
|---|---|
| Runs on all ten with no hand setting | 95% |
| Level or better than a changing-width regression on 4 of the 6 larger tables. This is a weak line: on shuffled data the engine passes it too, because it handles pile-ups | 95% |
| Within 1% of the best of six rivals on 4 of the 6 | 65% |
| Error of the average within 3% of the textbook regression | 90% |

I expect it to lose on the small tables `gpa1` and `attend`.

**Test 12. Next month's market**, 1980–1999 and 2000–2018, learning only from the past.

| Pass line | Chance |
|---|---|
| Beats last month's swings in both periods | 20% |
| Beats a fat-tailed GARCH in both periods | 20% |
| Beats "always the same" in both periods | 70% |

On shuffled returns the engine passes all three lines, because its smooth shape beats rougher rivals. So a pass alone would not show that it predicts anything. The size of the gap to "always the same" is what matters.

I expect a tie or a loss here. "The room moves" is only another name for volatility that moves, and gets no credit.

## What would make me drop the idea

| Result | What follows |
|---|---|
| Tests 9, 10 and 11 near the best rivals | Build the general system |
| Tests 7 and 8 pass too | "Pull or more ways" becomes the headline |
| Test 8 fails | The split stays as a feature, not the headline |
| Tests 9–11 lose clearly on the larger tables | Drop "any dataset" and keep a small describing tool |
