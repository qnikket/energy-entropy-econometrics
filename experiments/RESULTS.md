# Results

Written by `report.py` from the files in `results/`. Lower is better in every table, and the best number in each column is bold. [What the numbers mean](README.md#results).

## Predictions

22 of 33 predictions held.

| | Prediction | Held? | Evidence |
|---|---|---|---|
| 1a | Renaming pixel distance an energy changes nothing (within 5% of nearest neighbours) | yes | error ratio 0.96, 95% interval 0.93 to 1.00 |
| 1b | Optimized weights tie Gibbs weights on the same energy (within 5%) | yes | error ratio 0.98, 95% interval 0.95 to 1.02 |
| 1c | Without knowledge, the numeric SVM beats the pixel energy by at least 20% | yes | error ratio 0.65, 95% interval 0.61 to 0.70 |
| 1d | The deformation energy cuts error by at least 25% against the pixel energy | yes | error ratio 0.64, 95% interval 0.60 to 0.68 |
| 1e | An SVM given the same knowledge does at least as well (no more than 5% worse) | yes | error ratio 0.49, 95% interval 0.45 to 0.52 |
| 1f | Wrong knowledge hurts by at least 10% | yes | error ratio 1.56, 95% interval 1.48 to 1.64 |
| 1g | On moved digits the deformation energy makes less than half the errors of the pixel energy | yes | error ratio 0.16, 95% interval 0.14 to 0.17 |
| 2a | Beyond the data, a known form halves the kernel's error in all five datasets | **no** | 3 of 5 |
| 2b | Beyond the data, a known form beats every method without it in at least four of five | yes | 4 of 5 |
| 2c | Local linear given the same knowledge comes within 25% in at least four of five | yes | 4 of 5 |
| 2d | The wrong energy is worse than the right one beyond the data in all five | yes | 5 of 5 |
| 2e | Inside the data the advantage is modest: under a factor of two in at least three of five | yes | 5 of 5 |
| 3a | wages: with no known energy EEPM ties local linear (within 5%) | yes | error ratio 1.008 |
| 3b | houses: with no known energy EEPM ties local linear (within 5%) | yes | error ratio 1.021 |
| 3c | growth: no pattern method beats linear regression by 5% | yes | best is EEPM, error ratio 0.990, 95% interval 0.979 to 1.001 |
| 3d | Using visit counts beats treating states equally by at least 10% | yes | error ratio 0.754, 95% interval 0.667 to 0.855 |
| 3e | Given the counts, EEPM ties local linear (within 5%) | yes | error ratio 0.996, 95% interval 0.935 to 1.061 |
| 3f | Once counts are used, adding entropy toward equal weights gains less than 1% | **no** | error ratio 0.979, 95% interval 0.936 to 1.005 |
| 3g | When counts are missing from the noise term, entropy toward the counts helps by at least 2% | **no** | error ratio 0.954, 95% interval 0.897 to 1.012 |
| 3h | Later years: the true constraint cuts error by at least 10% for the kernel, forest and EEPM | **no** | Linear regression 1.12 (1.03 to 1.21), Kernel 0.93 (0.90 to 0.95), Local linear 2.62 (1.93 to 3.68), Random forest 0.58 (0.56 to 0.62), EEPM 0.86 (0.81 to 0.89) |
| 3i | Later years: with the constraint, EEPM is within 5% of the best numeric method given it | **no** | against Random forest: 1.161 (1.022 to 1.257) |
| 3j | Later years: the wrong constraint is at least 10% worse than the true one for the kernel, forest and EEPM | **no** | Linear regression 0.99 (0.96 to 1.03), Kernel 1.10 (0.96 to 1.32), Local linear 0.59 (0.52 to 0.69), Random forest 1.70 (1.63 to 1.78), EEPM 1.17 (1.05 to 1.39) |
| 3k | Same years: the constraint changes error by less than 5% for every local method | **no** | Kernel 1.13 (1.11 to 1.16), Local linear 1.27 (1.23 to 1.32), Random forest 1.08 (1.06 to 1.10), EEPM 1.18 (1.14 to 1.21) |
| 4a | Beyond the observed strikes, the constraint at least halves the error of the best method that smooths prices, on all three | **no** | ratios 0.70, 6.46, 1.32 |
| 4b | With the same constraint and reference, entropy and quadratic distance agree within 20% on all three | **no** | ratios 0.92, 1.52, 0.79 |
| 4c | Entropy with an equal-weight reference is at least 25% worse than with history as reference, on all three | **no** | ratios 0.84, 0.53, 1.12 |
| 4d | The one-volatility lognormal law is at least 25% worse than the constraint with history, on all three | yes | ratios 6.95, 3.36, 1.47 |
| 4e | Between observed strikes, the best method that smooths prices is within 5% of the price, on all three | yes | ratios 0.03, 0.02, 0.01 |
| 4f | Beyond the observed strikes, the best of three volatility curves comes within 25% of the constraint or beats it, on at least two of three | **no** | ratios 2.05, 0.50, 1.38 |
| 5a | Zero-effect test: no adjustment misses by more than $5,000 | yes | $10,292 |
| 5b | Zero-effect test: EEPM misses by less than $1,000 | yes | $947 |
| 5c | Zero-effect test: EEPM is not clearly the best (some other adjusted method is as close or closer) | yes | Linear regression $1,072, Nearest neighbour $246, Entropy balancing $513, EEPM $947, Forest, doubly robust $211 |
| 5d | Past-earnings test: at least one adjusted method misses by more than $1,000 | yes | Linear regression, Nearest neighbour, Entropy balancing, EEPM, Forest, doubly robust |

## Level 1. Digits, upright test images

Percent misread, by number of training images.

| Method | 50 | 200 | 1000 |
|---|---|---|---|
| Equal weights on all | 90.0 | 89.3 | 89.2 |
| Nearest neighbours | 39.4 | 23.2 | 11.8 |
| Pixel energy, Gibbs weights | 38.8 | 22.5 | 11.3 |
| Pixel energy, EEPM weights | 41.9 | 22.2 | 11.2 |
| Multiscale pixel energy | 35.6 | 19.5 | 9.9 |
| Deformation energy, Gibbs weights | 29.7 | 15.1 | 7.2 |
| Deformation energy, EEPM weights | 31.2 | 15.8 | 6.9 |
| Wrong energy (turned or mirrored) | 47.7 | 30.9 | 17.6 |
| SVM | 39.2 | 17.0 | 7.4 |
| SVM, moved copies added | **28.7** | **9.7** | **3.5** |
| Random forest | 42.9 | 20.0 | 9.3 |

## Level 1. Digits, moved test images

Percent misread, by number of training images.

| Method | 50 | 200 | 1000 |
|---|---|---|---|
| Equal weights on all | 90.0 | 89.3 | 89.2 |
| Nearest neighbours | 75.0 | 68.5 | 61.9 |
| Pixel energy, Gibbs weights | 74.8 | 69.2 | 63.4 |
| Pixel energy, EEPM weights | 75.7 | 69.2 | 62.0 |
| Multiscale pixel energy | 67.4 | 60.5 | 55.4 |
| Deformation energy, Gibbs weights | **33.9** | 18.5 | 10.0 |
| Deformation energy, EEPM weights | 35.7 | 19.6 | 9.6 |
| Wrong energy (turned or mirrored) | 76.5 | 71.4 | 66.6 |
| SVM | 74.5 | 67.7 | 60.2 |
| SVM, moved copies added | 38.6 | **15.3** | **5.8** |
| Random forest | 75.9 | 67.5 | 60.9 |

## Level 2. Physics, inside the data

Error in percent. For mercury and water it is the error in logs times 100, which is close to percent when small. When large it is not: 243 means pressures 82 to 95 percent too low.

| Method | mercury | water | cars | enzyme, treated | enzyme, untreated |
|---|---|---|---|---|---|
| Kernel | 43.0 | 2.2 | 38.4 | 10.6 | 11.3 |
| Local linear | 8.0 | 0.9 | 38.5 | 11.1 | 10.6 |
| Gaussian process | 5.5 | 0.9 | 36.7 | 10.8 | 18.4 |
| Forest | 78.0 | 2.4 | 38.6 | 12.2 | 12.0 |
| EEPM, no energy | 42.5 | 0.9 | 38.7 | 9.3 | 9.9 |
| Energy, form known | 5.4 | **0.9** | 35.9 | 8.2 | 9.8 |
| Energy, fully known | 13.7 | 0.9 |  |  |  |
| Wrong energy | 156.5 | 5.1 | 38.4 | 63.5 | 83.3 |
| Local linear, same knowledge | 5.3 | 0.9 | **35.8** | 8.1 | 10.1 |
| Gaussian process, same knowledge | **4.8** | 1.1 | 37.9 | **8.0** | **9.8** |

## Level 2. Physics, beyond the data

Error in percent. For mercury and water it is the error in logs times 100, which is close to percent when small. When large it is not: 243 means pressures 82 to 95 percent too low.

| Method | mercury | water | cars | enzyme, treated | enzyme, untreated |
|---|---|---|---|---|---|
| Kernel | 302.7 | 15.7 | 78.2 | 41.0 | 35.7 |
| Local linear | 115.9 | 7.0 | **40.1** | 303.6 | 219.1 |
| Gaussian process | 37.4 | 9.8 | 77.7 | 62.9 | 55.2 |
| Forest | 334.5 | 15.8 | 68.7 | 42.3 | 36.8 |
| EEPM, no energy | 302.7 | 15.7 | 80.5 | 41.0 | 35.7 |
| Energy, form known | 8.1 | **1.2** | 47.6 | 20.0 | 24.0 |
| Energy, fully known | 17.9 | 1.3 |  |  |  |
| Wrong energy | 243.4 | 8.4 | 47.9 | 574.0 | 514.5 |
| Local linear, same knowledge | **6.3** | 7.1 | 52.8 | **16.8** | **21.7** |
| Gaussian process, same knowledge | 8.9 | 9.6 | 91.4 | 16.9 | 21.7 |

## Level 3. Wages, houses and growth

Root mean squared error, in logs.

| Method | wages | houses | growth |
|---|---|---|---|
| Equal weights on all | 0.5244 | 0.3719 | 0.1251 |
| Linear regression | 0.4118 | **0.2135** | 0.1236 |
| Nearest neighbours | 0.4179 | 0.2314 | 0.1245 |
| Kernel | 0.4223 | 0.2286 | 0.1235 |
| Local linear | 0.4012 | 0.2149 | 0.1224 |
| Gaussian process | 0.3998 | 0.2169 | 0.1269 |
| Random forest | **0.3965** | 0.2260 | 0.1231 |
| Boosting | 0.3995 | 0.2184 | 0.1233 |
| EEPM | 0.4043 | 0.2192 | **0.1224** |

## Level 3. Visit counts

Error in dollars, after removing the noise left in the held-out averages.

| Method | average earnings by age and schooling |
|---|---|
| Equal weight on every state | 3,052 |
| Equal weight on every person | 3,031 |
| Kernel, ignores counts | 1,453 |
| Kernel, uses counts | 1,163 |
| Local linear, ignores counts | 1,479 |
| Local linear, uses counts | 1,044 |
| EEPM, ignores counts | 1,380 |
| EEPM, ignores counts, entropy toward counts | 1,317 |
| EEPM, uses counts | 1,040 |
| EEPM, uses counts, entropy toward equal | **1,018** |

## Level 3. Household budgets, later years

Error in percentage points of the budget.

| Method | no knowledge | true constraint | wrong constraint |
|---|---|---|---|
| Linear regression | **5.63** | 6.27 | **6.24** |
| Kernel | 7.62 | 7.04 | 7.77 |
| Local linear | 7.39 | 19.36 | 11.46 |
| Random forest | 10.13 | **5.91** | 10.08 |
| EEPM | 7.96 | 6.86 | 8.06 |

## Level 3. Household budgets, same years

Error in percentage points of the budget.

| Method | no knowledge | true constraint | wrong constraint |
|---|---|---|---|
| Linear regression | 5.45 | 6.03 | 6.38 |
| Kernel | 4.30 | 4.87 | 5.30 |
| Local linear | **3.83** | 4.87 | 4.90 |
| Random forest | 4.18 | **4.52** | 4.92 |
| EEPM | 3.92 | 4.61 | **4.72** |

## Level 4. Options, beyond the observed strikes

Mean absolute error in percent of the price.

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| Kernel on prices | 1,403.0 | 1,003.7 | 692.0 |
| EEPM on prices, no energy | 1,403.0 | 1,003.7 | 692.0 |
| Local linear on log prices | 24.9 | 25.6 | 28.8 |
| Gaussian process on log prices | 922.7 | **6.4** | **26.9** |
| Lognormal law, one volatility | 120.6 | 139.2 | 52.2 |
| Volatility curve, quadratic | 201.4 | 20.7 | 49.0 |
| Volatility curve, flat beyond the data | 66.8 | 74.1 | 50.2 |
| Volatility curve, straight line | 35.7 | 45.1 | 50.3 |
| Constraint + entropy, equal-weight reference | **14.5** | 22.0 | 39.7 |
| Constraint + entropy, lognormal reference | 66.7 | 66.0 | 50.8 |
| Constraint + entropy, history as reference | 17.4 | 41.4 | 35.5 |
| Constraint + quadratic, history as reference | 18.8 | 27.2 | 44.7 |
| Constraint + smoothest curve, no reference | 577.5 | 403.0 | 65.6 |

## Level 4. Options, between observed strikes

Mean absolute error in percent of the price.

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| Kernel on prices | 4.2 | 3.0 | 1.2 |
| EEPM on prices, no energy | 4.3 | 2.8 | 1.2 |
| Local linear on log prices | 4.1 | **2.3** | **1.0** |
| Gaussian process on log prices | **3.4** | 2.5 | 1.0 |
| Lognormal law, one volatility | 98.2 | 113.4 | 44.1 |
| Volatility curve, quadratic | 22.5 | 6.3 | 8.8 |
| Volatility curve, flat beyond the data | 22.5 | 6.2 | 8.8 |
| Volatility curve, straight line | 19.5 | 8.5 | 37.0 |
| Constraint + entropy, equal-weight reference | 8.3 | 7.2 | 2.7 |
| Constraint + entropy, lognormal reference | 11.0 | 11.1 | 2.2 |
| Constraint + entropy, history as reference | 8.5 | 10.6 | 2.0 |
| Constraint + quadratic, history as reference | 11.8 | 9.9 | 1.9 |
| Constraint + smoothest curve, no reference | 11.4 | 9.0 | 2.2 |

The same with the median in place of the mean, which cheap options cannot dominate:

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| Kernel on prices | 651.0 | 585.7 | 546.1 |
| EEPM on prices, no energy | 651.0 | 585.7 | 546.1 |
| Local linear on log prices | 22.3 | 16.9 | 23.8 |
| Gaussian process on log prices | 74.3 | **3.1** | **13.4** |
| Lognormal law, one volatility | 100.0 | 99.4 | 54.6 |
| Volatility curve, quadratic | 70.6 | 16.6 | 45.6 |
| Volatility curve, flat beyond the data | 83.9 | 86.1 | 51.9 |
| Volatility curve, straight line | 12.4 | 32.6 | 41.4 |
| Constraint + entropy, equal-weight reference | 10.7 | 8.6 | 34.5 |
| Constraint + entropy, lognormal reference | 83.2 | 76.9 | 51.4 |
| Constraint + entropy, history as reference | 14.4 | 38.5 | 31.5 |
| Constraint + quadratic, history as reference | **10.2** | 22.3 | 39.3 |
| Constraint + smoothest curve, no reference | 169.6 | 167.9 | 78.4 |

## Level 5. Job training

Distance from the truth in dollars, with an approximate standard error. The experiment's own answer for training is $1,794.

| Method | zero effect | training | past earnings |
|---|---|---|---|
| Forest, doubly robust | -211 (560) | -233 (524) | -1,360 (273) |
| Nearest neighbour | -246 (901) | +466 (713) | -1,397 (467) |
| Entropy balancing | -513 (584) | -524 (410) | -1,314 (179) |
| EEPM | -947 (565) | -881 (425) | -1,752 (224) |
| Linear regression | -1,072 (385) | -1,104 (378) | -1,370 (194) |
| No adjustment | -10,292 (277) | -10,292 (369) | -12,119 (280) |

The forest's standard error rests on 8 half samples, the others on 24. Its answer also depends on its random seed.

## Checks made afterwards

These were chosen **after** the results above were known, to find out what explains them. They change no verdict, and each needs a fresh test before anyone relies on it.

### Digits, percent misread

**1000 images, same repeats**

| Method | upright | moved |
|---|---|---|
| Deformation energy, simple vote | 7.2 | 9.9 |
| Deformation energy inside an SVM | **3.5** | **9.4** |

**50 images, new images**

| Method | upright | moved |
|---|---|---|
| Deformation energy, simple vote | 31.8 | **36.1** |
| SVM, moved copies, default settings | **27.1** | 36.7 |

### Physics beyond the data, percent

**beyond the data**

| Method | mercury | water | cars | enzyme, treated | enzyme, untreated |
|---|---|---|---|---|---|
| Straight line, no law | 419.6 | 1.3 | **40.1** | 303.9 | 219.3 |
| Least squares on the law's input | **8.1** | **1.2** |  |  |  |
| Local linear in log concentration, no law |  |  |  | **8.1** | **6.0** |

### Average earnings, dollars

**20 registered splits**

| Method | error |
|---|---|
| Equal weight on every state | 3,052 |
| Equal weight on every person | 3,031 |
| Kernel, ignores counts | 1,452 |
| Kernel, uses counts | 1,163 |
| Local linear, ignores counts | 1,479 |
| Local linear, uses counts | 1,044 |
| EEPM, ignores counts | 1,380 |
| EEPM, ignores counts, entropy toward counts | 1,317 |
| EEPM, uses counts | 1,040 |
| EEPM, uses counts, entropy toward equal | 1,018 |
| Regression on individuals, cubic in age, quadratic in schooling | **873** |

**12 new splits**

| Method | error |
|---|---|
| Equal weight on every state | 3,047 |
| Equal weight on every person | 3,029 |
| Kernel, ignores counts | 1,399 |
| Kernel, uses counts | 1,099 |
| Local linear, ignores counts | 1,381 |
| Local linear, uses counts | 994 |
| EEPM, ignores counts | 1,320 |
| EEPM, ignores counts, entropy toward counts | 1,209 |
| EEPM, uses counts | 954 |
| EEPM, uses counts, entropy toward equal | 969 |
| Regression on individuals, cubic in age, quadratic in schooling | **836** |

### Household budgets, percentage points

**1973 to 1992**

| Method | no knowledge | constraint | constraint + 1979 marker |
|---|---|---|---|
| Linear regression | 5.21 | 5.82 | 5.08 |
| Kernel | 4.17 | 4.73 | 4.04 |
| Local linear | **3.69** | 4.78 | 3.90 |
| Random forest | 4.05 | **4.33** | 3.88 |
| EEPM | 3.78 | 4.42 | **3.79** |

**1973 to 1978**

| Method | no knowledge | constraint |
|---|---|---|
| Linear regression | 4.77 | 4.78 |
| Kernel | 4.66 | 5.75 |
| Local linear | 4.52 | 4.54 |
| Random forest | 4.33 | **4.00** |
| EEPM | **4.02** | 4.82 |

**1973 to 1978, one household group not scored**

| Method | no knowledge | constraint |
|---|---|---|
| Linear regression | 4.56 | 4.57 |
| Kernel | 4.56 | 4.43 |
| Local linear | 3.99 | 3.90 |
| Random forest | 4.26 | **3.87** |
| EEPM | **3.94** | 3.96 |

**1979 to 1992**

| Method | no knowledge | constraint |
|---|---|---|
| Linear regression | 4.70 | 4.70 |
| Kernel | 4.07 | 3.90 |
| Local linear | 3.57 | 3.63 |
| Random forest | 3.89 | 3.63 |
| EEPM | **3.54** | **3.62** |

Change in the food share between neighbouring years, at equal real spending and household size: -6.4 points from 1978 to 1979, and between -2.3 and +0.7 in every other pair of years.

### Options beyond the observed strikes, percent

**as registered**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | **14.5** | **22.0** | 39.7 |
| quadratic, equal weights | 73.9 | 61.2 | 62.6 |
| entropy, past returns | 17.4 | 41.4 | 35.5 |
| quadratic, past returns | 18.8 | 27.2 | 44.7 |
| local linear on log prices | 24.9 | 25.6 | **28.8** |

**window 4%**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | 19.4 | 34.5 | 38.6 |
| quadratic, equal weights | 73.0 | 59.9 | 61.7 |
| entropy, past returns | 20.4 | 44.7 | 33.2 |
| quadratic, past returns | **17.1** | 32.5 | 43.1 |
| local linear on log prices | 32.3 | **31.2** | **24.1** |

**window 7.5%**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | **15.6** | **8.5** | 42.9 |
| quadratic, equal weights | 74.0 | 65.2 | 63.6 |
| entropy, past returns | 18.2 | 35.9 | **39.2** |
| quadratic, past returns | 23.4 | 22.7 | 48.2 |
| local linear on log prices | 23.2 | 23.8 | 40.9 |

**window 10%**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | **14.9** | **5.1** | 42.4 |
| quadratic, equal weights | 68.0 | 66.2 | 63.9 |
| entropy, past returns | 19.4 | 31.7 | 43.3 |
| quadratic, past returns | 19.8 | 25.3 | 48.6 |
| local linear on log prices | 28.0 | 16.4 | **31.8** |

**grid -0.6 to 0.4**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | 18.9 | **20.7** | 39.5 |
| quadratic, equal weights | 73.9 | 61.2 | 62.6 |
| entropy, past returns | **17.4** | 41.4 | 38.3 |
| quadratic, past returns | 18.8 | 27.2 | 43.0 |
| local linear on log prices | 24.9 | 25.6 | **28.8** |

**grid -2 to 2**

| Method | S&P 500, April 2013 | S&P 500, June 2013 | Crude oil, October 2012 |
|---|---|---|---|
| entropy, equal weights | **14.4** | **22.5** | 40.0 |
| quadratic, equal weights | 73.9 | 61.2 | 62.6 |
| entropy, past returns | 17.4 | 41.4 | 35.5 |
| quadratic, past returns | 18.8 | 27.2 | 44.7 |
| local linear on log prices | 24.9 | 25.6 | **28.8** |

### Job training, dollars from zero

**as registered**

| Method | miss |
|---|---|
| EEPM, tuning seed 0 | -947 |
| Linear regression | -1,072 |
| Entropy balancing | -513 |
| EEPM, tuning seed 1 | -1,085 |
| EEPM, tuning seed 2 | -1,085 |
| EEPM, tuning seed 3 | -947 |

**zero-earnings markers**

| Method | miss |
|---|---|
| EEPM, tuning seed 0 | -478 |
| Linear regression | -487 |
| Entropy balancing | -376 |
