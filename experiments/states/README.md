# One system from a whole table: twelve tests

**The question.** Can a table be turned into one saved system of states, which is then asked questions, instead of running a regression for each question? And can it say *why* a state is common: because something pulls people in, or because there are many ways to end up there?

The idea is explained in [`docs/states.md`](../../docs/states.md). The [pass lines](PREDICTIONS.md) were committed before the real data were opened.

## The short answer

**It works as a careful general tool, about level with good ordinary models. It is not better than them.** Counting the ways gave a clear answer in the one case where the ways are known exactly, batting averages. Where nobody can count, the system says "not settled".

On the first try 44 of 49 lines held. Five AI reviewers and a referee then found faults in the code and in our reading, and the engine was repaired. 46 lines held in the second run, and the same 46 in a third after the error bars and one rival were repaired. All runs use the same data, so they show what the repairs changed and are not fresh tests. No outside person has reviewed this yet. [Every line, first and latest run](RESULTS.md).

## Do the parts work? (made-up data, true answer known)

| Test | Result |
|---|---|
| 1. Honesty | Never names a cause without a count. This cannot fail, so it checks the code and not the idea |
| 2. Straight lines | The plain system equals least squares and logit to ten digits or more. With few rows it is level with ridge regression |
| 3. False alarms | Alarms in 5.0 to 6.0% of tables with nothing to find. Finds a link of 0.3 in 94% |
| 4. A count is given | Right cause in 98%. Identical to a Poisson regression with an offset, as it must be |
| 5. A dial | Learns at two settings and predicts a third. Mercury pressure 100 degrees further on within 1%, on data we had seen before |
| 6. Two jobs, one average | One job pays 50, the other 0 or 100. Finds both states in 97% at moderate noise and 37% at high noise |

## Does it say anything about real data?

**7. Batting averages.** Among players with 10 to 66 at-bats, .300 appeared in 128 seasons. A smooth curve through the neighbours expects about 17. Counting the pairs of hits and at-bats that print as .300 gives about 95 to 115, depending on the curve. So most of that pile is arithmetic: 3/10, 6/20 and 9/30 all print the same. With 200 or more at-bats the ways explain about 40 of 62, and the rest is real. That part [was known](https://doi.org/10.1177/0956797610391098).

**8. Fathers and sons.** Do sons stay in their father's class because that class is large, or because something holds them there? Two usual measures disagree clearly in 3 of 15 comparisons, but never point in opposite directions. The clean case is farming: 2.3% of British sons and 13.9% of Japanese sons are farmers with farmer fathers, yet the pull into farming is *stronger* in Britain (odds of 36 against 11). Japan simply had more farms.

**9. Pay and schooling.** The system is level with the best of eight ordinary models of the whole spread of pay (2.679 against 2.682 to 2.989, lower is better), and well ahead of the usual wage regression (by 0.039, error 0.003). A stronger logit built by a reviewer beat it by 0.005 (error 0.002). Call it a tie. The page says nothing about *why* people are well paid, because nobody can count the ways.

**10. One saved file, nine questions.** One system answered nine questions about as well as models trained for each one. It was 0.2% behind on average and 2.3% at worst, and 0.3% behind the stronger rivals of the reviewers. An earlier 0.01% was too kind to us: on two questions the boosted trees had tuned themselves on copies of their own rows.

**11. Ten textbook tables, no settings by hand.** It runs on all ten. Against the best of six rivals on each table, with proper error bars from the first run, it wins clearly once, loses clearly twice and ties seven times.

**12. Next month's market.** A tie with last month's swings before 2000, and probably behind them after. Two lines failed, as expected.

## What failed

| Line | Why |
|---|---|
| 3. False alarms in grouped data (first try) | 6.5% against a limit of 6.4%. The shuffling was made exact and the test was run again at once: 5.0% |
| 8. Agrees with a log-linear model in 12 of 15 (got 10) | Our own mistake: the line compared two different quantities. On the same quantity they agree in all 15, which means an expert with a log-linear model already had this answer |
| 10. The order of the columns hardly matters (first run) | It moved one score by 2.3%. The engine now tries several orders |
| 12. Beats last month's swings, and GARCH, in both periods | Swings are hard to beat. We gave these lines a 20% chance |

## What we no longer claim

- That energy or entropy is the *reason* for the good scores in tests 8 to 12. A careful model of the whole table is.
- That well-paid people without college "fill twice as many kinds of life". Most of that was part-time work.
- That the first error bars were right. They took the chosen shape of the model as given, and covered a curved truth in 84% of cases instead of 95%. A check that runs slowly had not been run on them. Each resample now chooses the shape again: 92 to 95% on curves, and 97.5% on straight lines, where the bars are about a quarter too wide.

## Run it

```bash
pip install -r experiments/requirements.txt
python experiments/states/worlds.py     # tests 1 to 6
python experiments/states/real.py       # tests 7 to 12, downloads public data
python experiments/states/report.py     # RESULTS.md
pytest experiments/tests
```

`SMOKE=1` runs everything on shuffled outcomes. The next step, [four questions from finance and economics against stronger rivals](../questions), uses fresh data.
