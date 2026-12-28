# Predictions, written before the results

This file and all code it refers to were committed **before any method was run on real outcomes**. The code was debugged with shuffled outcomes (`SMOKE=1`), which destroys the relationship being tested. For options it was debugged with simulated prices at the real strikes; only the forward price and the discount factor came from real quotes. The commit history shows the order.

Two limits on how blind these predictions are:

- Several datasets are famous. General facts about them, such as how well a support vector machine reads MNIST digits or how large the unadjusted gap is in the job-training data, were known to the authors in advance.
- This is a development round. The method can still change because of what is learned here, so none of this is the confirmatory test described in section 8 of the [research plan](../docs/research-plan.md).

Three rounds of independent review of the code, before any real run, found problems that could have decided verdicts. All were fixed before this file was committed. Three examples: local linear regression, a competitor, could not extrapolate; entropy was tuned with the other settings frozen, so it could hardly win; and the only volatility curve among the option methods was one that explodes far from the data.

Each prediction is checked by code. The script prints whether it held, whatever the answer. Some predictions are easy, and holding them proves little. They are marked *easy*.

**Rule.** Predictions are judged on the point estimate. For 1c, 1d, 1f, 1g, 3d, 3g, 3h and 3j the 95% interval must also exclude no difference. Where the same data are split again and again (3a, 3b, 3d to 3g, and 3k), an interval only describes how much the answer depends on the split.

## Level 1. Handwritten digits

MNIST images. Eight repeats with separate training and test images, 50 to 1,000 training images. Predictions refer to 1,000.

*Knowledge:* a digit that is shifted by up to two pixels or tilted by up to 15 degrees is still the same digit. *Wrong knowledge:* so is one that is turned by a quarter turn or mirrored.

| | Prediction |
|---|---|
| 1a | Calling pixel distance an energy changes nothing: within 5% of nearest neighbours |
| 1b | Optimized weights tie Gibbs weights on the same energy, within 5% |
| 1c | Without knowledge, a numeric method (SVM) beats the pixel energy by at least 20% |
| 1d | The deformation energy cuts error by at least 25% against the pixel energy |
| 1e | An SVM given the same knowledge does at least as well, no more than 5% worse |
| 1f | Wrong knowledge raises error by at least 10% |
| 1g | On moved digits, the deformation energy makes less than half the errors of the pixel energy. *Easy: the digits are moved by the kind of change the energy knows about* |

## Level 2. Small physical experiments

Vapour pressure of mercury and of water, car stopping distances, and enzyme reaction rates (two sets). The energy laws come from textbooks. *Beyond the data* means learning from the lower part of the range and predicting the upper part.

2a and 2c are strict. The samples are so small (6 to 26 rows to learn from) that they can fail even if the law is exact.

| | Prediction |
|---|---|
| 2a | Beyond the data, a known form halves the kernel's error in all five datasets |
| 2b | Beyond the data, a known form beats every method without it in at least four of five, including methods that can extrapolate |
| 2c | Local linear regression given the same knowledge, as transformed data, comes within 25% of it in at least four of five. For the enzymes the outcome is transformed too, and for stopping distance only the squared speed is passed on |
| 2d | The wrong energy is worse than the right one beyond the data in all five |
| 2e | Inside the data the advantage is modest: less than a factor of two in at least three of five |

## Level 3. Economic data

**No known energy.** Wages (526 workers), house prices (546 houses), and next year's growth of GDP in current dollars from the last three years (learned from 1,500 country-years up to 2000, tested on all later ones). Current dollars mean that inflation and exchange rates are part of this growth.

| | Prediction |
|---|---|
| 3a, 3b | EEPM ties local linear regression on wages and on houses, within 5% |
| 3c | No pattern-matching method beats linear regression on growth by 5%. *Easy: most of the error is noise that no method can remove* |

**Visit counts.** Average 1978 earnings by age and schooling, learned from 1,500 people and scored on the roughly 13,400 others who share an age and schooling with at least ten people.

| | Prediction |
|---|---|
| 3d | Using visit counts beats treating all states equally by at least 10% |
| 3e | Given the counts, EEPM ties local linear, within 5% |
| 3f | Once counts are used, adding entropy toward equal weights gains less than 1% |
| 3g | When counts are missing from the noise term, entropy toward the counts helps by at least 2% |

**A true constraint.** Budgets of 1,729 groups of Italian households, 1973 to 1992, a period of high inflation. Doubling every price and total spending should not change how a budget is split. *Later years* means learning up to 1984 and predicting 1985 to 1992. *Wrong knowledge:* only relative prices matter, but nominal spending is left as it is.

| | Prediction |
|---|---|
| 3h | Later years: the constraint cuts error by at least 10% for the kernel, the forest and EEPM |
| 3i | Later years: given the constraint, EEPM is within 5% of the best numeric method given it |
| 3j | Later years: the wrong constraint is at least 10% worse than the true one for the same three methods |
| 3k | Same years: the constraint changes error by less than 5% for every local method |

## Level 4. Option prices

S&P 500 options on two dates in 2013 and crude oil options in 2012. Methods see options struck within 5% of the forward price and must price the rest. *Knowledge:* no-arbitrage, meaning one probability distribution prices everything. Error is the mean absolute error in percent of the price.

Three price lists are three data points, however many options each contains.

| | Prediction |
|---|---|
| 4a | Beyond the observed strikes, constraint plus entropy at least halves the error of the best method that smooths prices, on all three |
| 4b | With the same constraint and reference, entropy and a quadratic distance agree within 20%, on all three |
| 4c | Entropy with an equal-weight reference is at least 25% worse than with past returns as reference, on all three |
| 4d | A lognormal law with one volatility is at least 25% worse than the constraint with past returns, on all three |
| 4e | Between observed strikes, the best method that smooths prices is within 5% of the price, on all three. *Easy* |
| 4f | The practitioners' approach is a strong rival: beyond the observed strikes, the best of three volatility curves comes within 25% of constraint plus entropy, or beats it, on at least two of three |

## Level 5. Cause and effect

A randomized job-training experiment compared with ordinary people from a population survey. In the main test nobody was trained, so the true effect is exactly zero.

| | Prediction |
|---|---|
| 5a | With no adjustment the error exceeds $5,000. *Easy: the gap is published* |
| 5b | EEPM misses zero by less than $1,000 |
| 5c | EEPM is not clearly the best: some other adjusted method is at least as close. *Easy: any one of four is enough* |
| 5d | On earnings *before* training, where the truth is also zero, at least one adjusted method misses by more than $1,000. *Easy: any one of five is enough* |

## What would change our minds

- **Writing knowledge as an energy adds something** if 1e or 2c fail because the numeric method given the same knowledge is worse.
- **The optimized weights add something** if 1b, 3a, 3b, 3e or 3i fail in EEPM's favour.
- **Entropy as the measure of distance adds something** if 4b fails in its favour.
- **Knowledge does not pay** if 1d, 3h or 4a fail, or if the known form is no better than the kernel in most of the five datasets of level 2.
- **The credit in level 4 belongs elsewhere** if 4a holds only with past returns as the reference (then to past returns), or if 4a and 4f both hold (then partly to working with volatilities).
- **Equal weights were harmless** if 3d and 4c fail.
