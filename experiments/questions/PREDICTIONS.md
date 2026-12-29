# Four questions, the strongest rivals, and what we expect

Written and pushed before the outcomes below were opened. Nothing in this file is edited afterwards; later notes go in `README.md`.

**The mindset.** The system does not have to beat everything. Where the number of ways is known, our method *is* a known statistical model (a Poisson regression with an offset, or a composite link model), so a tie with that model is the best possible result. The claim under test is smaller: in these places people usually leave the count out, and putting it in changes the answer.

## What has been seen so far

| | Seen | Not opened |
|---|---|---|
| 1. t-statistics | The digits of every printed standard error. Published papers plot these t-statistics, so this test is only partly blind. | Every coefficient and every t. The published comment's results folder. |
| 2. Loan payments | Loan sizes, rates, terms, and how the two are linked | Every payment. Payments were only computed after dealing the rates again at random. |
| 3. Share prices | January to mid-March 2024, a calm window used to build the method, in full. For the two rule changes: prices, digits and moves *before* the change, and price levels, digits and the price list after it | How many shares ended a day unchanged after a rule change |
| 4. Ten tables | Column names. Every method was run on shuffled outcomes. | Every score |

## 1. How much of the pile of t-statistics just above 1.96 is rounding?

**Why it matters.** The pile above 1.96 is the main evidence that authors or journals favour significant results. But papers print two rounded numbers. With an error of 0.02 the only printed t near 1.96 is 0.04/0.02 = 2.00, which lands above the line whatever the authors did.

**Count.** The chance that a true t prints as (coefficient, error) follows from the rule of rounding. One assumption is ours: a true standard error is equally likely anywhere in the room that prints the same.

**Rivals.** No fix; dropping coarse rows (error below 37 units, Brodeur, Cook and Heyes 2020); the smallest error that prints the same (Faridani 2025); redrawing the lost digits evenly (Brodeur and others 2016); and the two fixes of Kranz and Pütz (2022), here called ZDA and DSR and written again from their paper. All of them feed the same step model, so only the treatment of rounding differs.

**Already known.** Kranz and Pütz asked this question of the 2015 and 2018 papers and found that the pile for difference-in-differences disappears and the one for instrumental variables stays. New here: twelve false lines, the 2005–2011 papers with both of their fixes beside a count, and error bars that keep every row.

| Line | We expect | Passes if |
|---|---|---|
| 1a. Twelve false lines (1, 1.25, 4/3, 1.5, 1.75, 2.25, 7/3, 3, 3.25, 3.5, 3.75, 4), both sets of papers, 24 checks | No fix: alarms at 10 or more. Counting: 1 to 3 | Counting raises 4 alarms or fewer, and no more than the best rival plus 2 |
| 1b. Piles at 1, 4/3, 3/2, 2, 5/2, 3, 7/2 and 4 in articles not used | The count forecasts them; a smooth curve misses by a factor of 2 to 10 | At least 12 of 16 within 1.96 standard errors |
| 1c. Precise tests printed again with other papers' digits | A tie with ZDA and DSR. Better than dropping rows by about 10 to 20% | Miss no more than 10% above the best rival, averaged over three lines and two sets |
| 1d. The answer at 1.96, opened last | Difference-in-differences: interval contains zero. Instrumental variables: clearly above zero. 2005–2011: above zero, but at least a third smaller than without a fix | No pass line. This is the finding, whatever it is |

## 2. Do borrowers aim at a round monthly payment?

**Why it matters.** Borrowers who shop by monthly payment take longer and dearer loans (Argyle, Nadauld and Palmer 2020, on car loans). The usual evidence is a pile of loans at or just below multiples of $100.

**Count.** A payment is an exact formula of loan size, rate and term. Loan sizes are round and rates come from a short list, so piles appear with nobody aiming at anything. Inside a cell (term, rating, quarter) the ways are all pairs of a size and a rate, weighted by how popular each is. This is a Poisson regression with an effect for every size and every rate, and it is the strongest rival as well as our method.

**Rivals.** The bunching polynomial (Chetty and others 2011) and a density jump test (McCrary 2008).

**Honest error bar.** 94 false targets, $3 to $97 above a multiple of $100. Their spread is the yardstick, because size and rate are not quite unrelated inside a cell.

**What can be seen at all.** With rates dealt again at random and a small share of borrowers made to aim (two runs each), counting finds 0.5% of borrowers aiming every time and 0.25% half the time. The polynomial finds 1% half the time. The density jump raises an alarm at 77% of false targets when nobody aims.

| Line | We expect | Passes if |
|---|---|---|
| 2a. Spread of the answers at the 94 false targets, Prosper loans | Counting about 0.05 to 0.08, polynomial about 0.15, density jump about 0.18 | Counting's spread is at most half of the polynomial's |
| 2b. The true target, Prosper | No clear pull: borrowers there choose an amount, not a payment. The excess is inside the spread of the false targets | No pass line. This is the finding |
| 2c. The same for LendingClub, 36 months | The link between size and rate is stronger, so the count is less safe here | Said as it is |

## 3. When a share ends the day where it ended yesterday, is that a quiet market or a coarse price list?

**Why it matters.** The share of unchanged days is a common measure of trading costs (Lesmond, Ogden and Trzcinka 1999). If it mostly measures the price list, it jumps when an exchange changes the list and nothing else.

**Count.** A move is seen in whole steps, and the chance of seeing zero steps follows from the step and the size of the true swing. Two versions: the list that is *allowed*, and the list that is *in use*, read from last digits (many people trade only at whole rupees). Neither looks at unchanged days.

**The rule changes.** India's National Stock Exchange cut the step below 250 rupees from 5 paise to 1 on 10 June 2024, and widened the steps of dearer shares on 15 April 2025.

**Already known.** Onnela, Töyli and Kaski (2009) relate unchanged days to step over price. La Spada, Farmer and Lillo (2011) compare five large stocks around the American changes of 1997 and 2001.

**The forecasts are already made** (`results/questions/forecasts/`), from the weeks before each change plus the general swing of the market, read from shares whose list did not change:

| Unchanged share days | June 2024, new list, 15,876 share days | April 2025, new list, 8,768 share days |
|---|---|---|
| **Counting, prices in use (our forecast)** | **174** | **52** |
| Counting, allowed list only | 85 | 12 |
| Counting, if nothing had changed | 477 | 47 |
| As quiet as before | 373 | 60 |
| Rounded bell curve | 67 | 11 |
| Logit on step/price | 197 | 57 |
| Logit on step/price and swing, with bends | 198 | 71 |
| Boosted trees | 227 | 69 |

| Line | We expect | Passes if |
|---|---|---|
| 3a. June 2024 | Seen between 140 and 220 | Our forecast is within 25% of the number seen |
| 3b. June 2024, score per share day | Better than "as quiet as before" and the rounded bell curve. A tie with the logit with bends | Clearly better than those two, and not clearly worse than any rival |
| 3c. Traders move slowly to new prices | More unchanged days than forecast, because some stay on the old 5-paise prices | No pass line |
| 3d. April 2025 | Little to see: dear shares already traded at round prices, so a wider list changes little | Within 25% of the number seen, which may be too few days to tell |

## 4. Ten fresh finance and economics tables against the strongest models

**Tables.** Mortgage applications, consumer credit, loan prices, injury claims, earnings, health insurance, medical spending, computer prices, school scores and house prices. At most 2,000 rows to learn from and 1,000 to be scored on, three random splits.

**Questions.** The usual outcome from everything else; one question backwards; and the usual outcome with 30% of the told cells empty.

**Rivals.** TabPFN v2, a network pre-trained on millions of made-up tables; CatBoost, tuned; boosted trees, tuned; logits with bends and a tuned penalty; the usual regression; and two models of the whole table, NRGBoost (energy-based trees, our closest relative) and a joint normal after ranking. The states system, NRGBoost and the joint normal build one model per table. The others are trained again for every question.

**Not run.** TabPFN 2.5 and later, TabICL v2, LimiX and TabMosaic need licences, hardware or hosts we do not have. They may well do better than TabPFN v2.

**Score.** Minus the log of the chance given to the slice that happened (20 slices for a number), with the same 0.1% floor for everybody. "Share of the possible gain" is how much of the distance from plain shares to the best rival is covered.

| Line | We expect | Passes if |
|---|---|---|
| 4a. No hand settings | Runs on all ten | 10 of 10 |
| 4b. Share of the possible gain | About 90% on average. TabPFN v2 is the best rival on most questions and beats the system clearly on at least 8 of 30 | 85% or more on average |
| 4c. Against the other two whole-table models | Better than both on average | Better than both on average |
| 4d. Against methods trained for each question, other than TabPFN | Level with CatBoost and tuned trees | Average gap within 1% of the better of the two |

## If they fail

A failed 1a or 1c means the counting model has no use for this question beyond the published fixes. A failed 3a means digits do not tell how prices are used. A failed 4b means the whole-table engine is not good enough yet, and it should be offered as a describing tool, not a forecasting one.
