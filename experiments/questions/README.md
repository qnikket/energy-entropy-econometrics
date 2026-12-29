# Four questions from finance and economics

**The question.** Does counting the ways change an answer that people in finance and economics care about, and how does it do against the methods they use today?

By *the ways* we mean how many true values, or how many pairs of loan size and rate, could have produced the number we see.

The [forecasts and pass lines](PREDICTIONS.md) were committed before the outcomes below were opened. Question 1 is only partly blind, because published papers had already plotted these tests. Three AI reviewers then rebuilt the numbers with their own code and tried to break them, a fourth settled the disputes, and a fifth checked this page. No outside person has reviewed it yet. Ranges in brackets are 95% intervals.

## The short answer

**Counting changes part of the usual answer in each of the three questions opened so far. It does not beat good existing models.** For t-statistics and share prices, methods that already exist do as well or slightly better. For loan payments the count is itself a known model. That is what the maths allows: once the ways are known, our method *is* a Poisson regression with an offset, or a composite link model.

| Question | Without the ways | With the ways counted | Against the strongest rival |
|---|---|---|---|
| 1. Do tests pile up just above t = 1.96? (2005–2011 papers) | 17% more than just below. 27% with the data's own article weights | 3% (−6 to +14). 15% (just below 0 to 34) with those weights | Level on the jump, worse on the share just above |
| 2. Do borrowers aim at a round monthly payment? | LendingClub: 37% more loans than expected. Prosper: nothing clear | LendingClub: 4.5%, and a quarter of the false targets show more. Prosper: nothing clear | About half the noise of the bunching method |
| 3. Does an unchanged share price mean a quiet market? | If it only meant that, a finer price list would change nothing: 373 unchanged days | 174 forecast, 213 seen | Two rivals are slightly ahead |
| 4. Can one saved model of a whole table keep up with the strongest models? | | | Running |

## 1. The pile of t-statistics above 1.96

Papers print two rounded numbers. If the printed error is 0.02, the only t near 1.96 is 0.04/0.02 = 2.00, which sits above the line whatever the authors did. So we counted, for every printed pair, which true values of t could have produced it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/rounding-dark.svg">
  <img alt="Interval chart of the jump in the number of tests at t = 1.96 for six groups of papers, as printed and with rounding counted. All papers from 2005 to 2011 fall from 17% to 3%. All papers from 2015 and 2018 fall from 33% to 15%. Difference-in-differences falls from 62% to 18%, and its interval then includes no jump. Instrumental variables stays near 30%." src="../../docs/assets/rounding-light.svg">
</picture>

- **2005–2011 papers.** The jump falls from 17% (7 to 28) to 3% (−6 to +14). A stiffer curve under the count leaves 13% (4 to 23).
- **2015 and 2018 papers.** It falls from 33% to 15%, and the interval just touches zero. Other reasonable curves leave 3 to 17%.
- **Difference-in-differences.** It falls from 62% to 18% (−13 to +59). The data no longer show a clear jump, and cannot rule out a large one.
- **Instrumental variables.** Rounding explains almost nothing: 31% before, 30% after (3 to 64). This does not show that the two methods differ. The gap between them is half its own standard error.

**It matters who gets a vote.** The numbers above and the chart count every test once, so a paper with 300 tests weighs 300 times as much as a paper with one.

| Every article counts the same | As printed | Counted |
|---|---:|---:|
| 2005–2011, all tests, weights in the data | 27% | 15% (just below 0 to 34) |
| 2005–2011, main tests, weights in the data | 32% | 20% (1 to 43) |
| 2015 and 2018, all tests, our weights | 35% | 27% (4 to 57) |

So a jump is probably left. What is well supported for 2005–2011 is the *fall*: rounding inflates the jump under every weighting and curve we tried. For 2015 and 2018 the fall is clear when every test counts once, and with only one of three curves when every article does.

**What this does not say.** A jump exactly at 1.96 is a narrower thing than the valley and hump of [Brodeur, Lé, Sangnier and Zylberberg (2016)](https://doi.org/10.1257/app.20150044). Both are still there in 2005–2011 after counting: true values near 2.1 are 1.11 times as common as those near 1.35 (1.03 to 1.20).

**Against the rivals.** [Kranz and Pütz (2022)](https://doi.org/10.1257/aer.20210121) asked this question first, for the 2015 and 2018 papers. Their two fixes, written again by us, give nearly the same answers here.

| | Counting | Kranz and Pütz, ZDA | Kranz and Pütz, DSR | Lost digits redrawn evenly | No fix |
|---|---:|---:|---:|---:|---:|
| False alarms at 24 lines nobody cares about | 1 | 3 | 5 | 2 | 10 |
| Precise tests printed again: miss on the jump, in logs | **0.060** | 0.062 | 0.072 | 0.071 | 0.115 |
| The same: miss on the share just above the line | 0.018 | **0.012** | 0.015 | 0.014 | 0.024 |
| Invented papers with a known answer: miss on the jump | 0.069 | 0.065 | 0.071 | **0.063** | 0.224 |

The count reads the share from a smooth curve, and that is where it loses. In the invented papers the miss is 0.062 even when every digit is known, so there is little left for any method to win.

## 2. Round monthly payments

A payment follows exactly from the loan size, the rate and the term. Loan sizes are round and rates come from a short list, so payments pile up in odd places with nobody aiming.

On LendingClub's 36-month loans, 3,520 payments sit at or up to $2 below a multiple of $100. A standard bunching polynomial, without controls for round loan sizes, reads this as strong aiming: 37% more than it expects, larger than at any of 94 false targets (placebos). Pairing the same sizes and rates at random within a one-point range of interest already gives 3,444.

**The excess comes from one interest rate.** At 12.12%, every $3,000 borrowed costs $99.81 a month. That rate has 4% of the loans and a third of those on target. Leave it out and the polynomial's excess is gone (−0.10 in logs).

| In logs | Loans on target | From the ways alone | Left after counting | Spread at false targets | Bunching polynomial | Its spread |
|---|---:|---:|---:|---:|---:|---:|
| Prosper, 75,602 loans | 1,357 | 1,316 | 0.047 | 0.059 | 0.035 | 0.159 |
| LendingClub, 129,950 loans | 3,520 | 3,444 | 0.044 | 0.064 | 0.314 | 0.118 |

On Prosper the polynomial finds nothing either, so there counting only narrows the answer. What is left after counting is larger than the plain gap between the first two columns, because the expected number keeps the popularity of each size and rate and so soaks up part of any aim.

**This is a limit, not a zero.** If borrowers took any odd amount to hit a payment, up to about 0.3% of them on Prosper and 0.5% on LendingClub could be doing it unseen. If they insisted on a popular round amount, about 3% could. The term is fixed in every comparison, so we say nothing about people who reach a payment by choosing a *longer* loan, which matters for car loans ([Argyle, Nadauld and Palmer 2020](https://doi.org/10.1093/rfs/hhaa004)).

**Faults of all three methods.** The count's own error bar is too small: it raises a false alarm at 26 to 31% of false targets, so we judge it by their spread instead. The polynomial's own error bar is honest, with alarms at 1 to 7%. Its trouble is that it cannot see one interest rate making the pile, and its finding vanishes when the target is $5 wide. The [density jump test](https://doi.org/10.1016/j.jeconom.2007.05.005) raises an alarm at about three quarters of the false targets.

## 3. Unchanged share prices

The share of days on which a price does not move is a common measure of trading costs ([Lesmond, Ogden and Trzcinka 1999](https://doi.org/10.1093/rfs/12.5.1113)). On 10 June 2024 India's National Stock Exchange cut the price step (tick) for shares below 250 rupees from 5 paise to 1. We forecast how many share-days ended at the previous day's *last traded price*.

The forecast was fixed before we opened the outcome, not before the rule changed. It uses the weeks before the change plus three things from after it: the new price list, each day's starting price, and how lively the market was, read from shares whose list did not change.

| 15,876 share-days on the new list | Unchanged days | Score (lower is better) |
|---|---:|---:|
| Seen | **213** | |
| Boosted trees | 227 | **0.0697** |
| Logit on step over price and usual swing, with bends | 198 | 0.0699 |
| Logit on step over price alone | 197 | 0.0708 |
| **Our forecast: the prices people really use** | **174** | 0.0711 |
| As quiet as before | 373 | 0.0767 |
| Counting the allowed prices only | 85 | 0.0792 |
| Our model, had nothing changed | 477 | 0.0802 |
| Rounded bell curve | 67 | 0.0813 |

- **The price list matters a lot for cheap shares.** Below 50 rupees, unchanged days fell from 6.8% to 1.8% of share-days, while shares with the same list went from 0.96% to 0.86%. Our 477 is a model figure. A comparison with the shares whose list did not change gives about 410 (290 to 570). For cheap shares that comparison also moves when no rule changes, by a factor of 0.7 to 1.9, but the fall seen here is larger, to 0.28.
- **Between 50 and 250 rupees we were wrong.** We forecast 91 and saw 141, and by last trade the finer list made no difference we can detect (a fall of up to a third is possible). Of the 141, 134 were at prices already on the old list. People kept using the old prices.
- **Simpler or more flexible models do as well or better.** The logit with swing and the boosted trees are ahead by about two standard errors on these shares, and the logit is clearly ahead over all shares.
- **April 2025** tells us little. We forecast 52 and saw 49, but the forecast without any change was 47.

We do not claim to refute the measure. A finer list can also make trading cheaper, and these files hold no bid and ask prices to tell the two apart. The model also assumes that true moves are spread smoothly, so it cannot find a truly quiet market. The evidence comes from the rule change.

**Which closing price?** The exchange's *official* close was not a trade. It was the [average price of the last half hour](https://www.indiainfoline.com/knowledge-center/share-market/what-is-the-closing-price), so nobody's liking for round prices enters it. By that price, unchanged days between 50 and 250 rupees fell from 0.9% to 0.2%.

**A lead, found after the results were known.** On the official close the simplest count, with only the allowed price list, gives 87 against 97 seen in June 2024 and 12 against 13 in April 2025. "As quiet as before" gives 282 and 17. The logit on step over price does as well as the count (86 and 10). In August 2026 the exchange [began to set this price in an auction](https://newsonair.gov.in/nse-to-introduce-new-method-for-closing-price-discovery-through-closing-auction-session-from-tomorrow/) for some shares. That is a rule change nobody here has looked at.

## Every line

| Line | Result | |
|---|---|---|
| 1a. Few alarms at false lines | Held | 2 of 24 as first run, 1 after a repair. Limit 4 |
| 1b. Forecasts the piles in unused papers | Held | 16 of 16. Limit 12. This tests the arithmetic of rounding, not the jump |
| 1c. Within 10% of the best rival on reprinted tests | **Half held** | Yes for the jump, no for the share (48% worse) |
| 1d. Difference-in-differences: interval contains zero | Held | −13 to +59. Already reported by Kranz and Pütz |
| 1d. Instrumental variables: clearly above zero | **Half held** | Above zero, but not under every curve |
| 1d. 2005–2011: above zero, a third smaller | **Half held** | Much smaller, but not clearly above zero |
| 2a. Spread at most half the polynomial's | Held | 0.059 against 0.159 on Prosper. On LendingClub it is just over half |
| 2b. Prosper: no clear pull | As expected | No pass line |
| 2c. LendingClub: the count is less safe there | Not borne out | No pass line. The spread beyond chance is the same on both |
| 3a. June 2024 within 25% | Held | 18% too low, which is more than chance |
| 3b. Beats two rivals, not clearly behind any | Held by a hair | The logit with swing is ahead by 1.9 to 2.4 standard errors, the trees by 1.9 |
| 3c. More unchanged days than forecast | As expected | No pass line |
| 3d. April 2025 within 25% | Held | A weak test |
| 4a to 4d | Running | |

## What the review changed

- **Article numbers.** In the 2015 and 2018 file they start again in every journal, so 606 papers had been merged into 151 groups. Repaired. The interval for all recent papers now touches zero.
- **The jump at 1.645** in recent papers (33%) survives every fix for rounding but shrinks to between 10 and 27% with a freer curve. We do not rely on it.
- **Credit.** Dropping errors below 37 units is the rule of Kranz and Pütz's files. `PREDICTIONS.md` credits it to others and stays as it was written.
- **This page** first showed the more favourable cuts only. The article weights, the trees and the Prosper polynomial were added after the check.
- **The contest of question 4 was stopped twice, and no score had been read either time.** Two audits of its code found faults, and nearly all helped our own system. Boosted trees tuned themselves on copies of their own rows. Two pile-ups had slices too thin for a smooth curve to hit. CatBoost and the trees were not told that the slices have an order. TabPFN could not read ranks and saw one example of emptied rows instead of five. NRGBoost could stop growing too early. All methods concerned were run again. Most of these faults are now [tests](../tests/test_contest.py).
- **Memory.** On the first try our system ran out of memory on four of the ten tables. The repair changes its answers by less than 0.00001.
- **Not checked.** The cited papers could not be opened from here. What is said about them comes from abstracts and replication files.

## Prior art

- Counting how rounded data arise: coarse data ([Heitjan and Rubin 1991](https://doi.org/10.1214/aos/1176348396)), and rounded counts with a smooth curve underneath ([Eilers 2007](https://doi.org/10.1177/1471082x0700700302); [Camarda, Eilers and Gampe 2008](https://doi.org/10.1177/1471082x0800800404)).
- Unchanged prices and step over price: [Onnela, Töyli and Kaski (2009)](https://doi.org/10.1016/j.physa.2008.10.014). [La Spada, Farmer and Lillo (2011)](https://arxiv.org/abs/1009.2329) compare five stocks around the American tick changes.
- Bunching: [Chetty and others (2011)](https://doi.org/10.1093/qje/qjr013).

What we add is small: one rule used on all three questions, the same false-target check for every method, and forecasts fixed before the outcome was opened.

## Run it

Nothing is stored here but results. Download the files first.

| Data | Where |
|---|---|
| Printed tests | [Replication files of Kranz and Pütz](https://github.com/peterpuetz2020/replication_repo_methods_matter_comment), folder `Data` |
| Prosper loans | [One CSV file](https://s3.amazonaws.com/udacity-hosted-downloads/ud651/prosperLoanData.csv) |
| LendingClub loans | [One CSV file](https://raw.githubusercontent.com/h2oai/app-consumer-loan/master/data/loan.csv) |
| Daily share prices | [Archive of the exchange's daily files](https://github.com/Harikrish0406/nse-equity-bhavcopy-archive), folder `raw/udiff` |

```bash
pip install -r experiments/requirements.txt
cd experiments/questions
python rounding.py answer DATA earlier out.csv            # question 1; also: false, piles, coarse, after
python payments.py real lending_club loan.csv out.csv     # question 2; also: one_rate
python shares.py FOLDER "June 2024" open                  # question 3; add "official" for the official close
python figure.py                                          # the chart
```

Results are in [`experiments/results/questions`](../results/questions).
