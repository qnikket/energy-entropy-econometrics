# Research plan

**Energy, Entropy and Statistical Estimation**
Aniket Singh, PhD candidate in Finance, University of Utah

**Status.** A prototype has been through a [first round of tests on real data](../experiments/README.md#results), summarized in [section 8.7](#87-what-the-first-round-changed). All other numbers here come from small checks of the mathematics that anyone can rerun ([`docs/checks`](checks)). None of them are benchmark results.

**Contents:** [1 Thesis](#1-the-thesis) · [2 What follows from what](#2-what-follows-from-what) · [3 Hidden equal weights](#3-where-equal-weights-were-hiding) · [4 Estimator](#4-the-estimator) · [5 Testing equal weights](#5-testing-the-equal-weight-assumption) · [6 Theory](#6-theory) · [7 Three estimators](#7-the-three-estimators) · [8 Experiments](#8-experiments) · [9 Software](#9-software) · [10 Sequence](#10-sequence) · [11 Changes](#11-changes-from-the-original-brief) · [12 Open questions](#12-open-questions) · [Proofs](#appendix-a-short-proofs) · [References](#references)

---

## 1. The thesis

The motivating belief is that a description built on energy and entropy ought to beat a method that only matches numeric patterns. The plan takes that seriously, which means finding a version of it that could turn out to be false.

**The strongest case for it.** Energy says which configurations are costly. Entropy counts how many ways each can happen. Together they fix the equilibrium behaviour of a huge range of systems, and once the energy function is known there is little left to estimate. The same function then predicts what happens at temperatures and under constraints that were never observed. A pattern matcher has nothing to say there.

**The strongest case against it.** Take any positive weights $w_i$ and define $d_i=-\log w_i$. Those weights are now Gibbs weights with energy $d_i$. Gaussian kernel regression is the Gibbs formula with squared distance as the energy. At a single condition, nearly any averaging method can be called an energy method, so "energy beats numeric patterns" says nothing there.

**The empirical case is stronger still.** With enough data, learned models can beat physical ones inside physics itself, as they now do for some weather forecasts. That is a reason to expect the value of an energy to be largest when data are scarce or the conditions are new, which is what this plan tests.

**What settles it.** The word gains content when *one* energy function has to explain several conditions at once. With $n$ states, $K$ known temperatures and a known configuration count for each state, a single energy imposes $(n-1)(K-1)$ restrictions. If the counts are unknown too, two temperatures only separate them from the energy, and a third is needed for a test. That is zero when $K=1$ and positive as soon as $K=2$. Economics has the same structure: a single budget choice can always be rationalized, while choices across crossing budgets can contradict every utility function.

The project therefore tests three statements.

> **H1. Value.** Correct outside knowledge, written as an energy, lowers estimation error by an amount that can be ranked before outcomes are seen.
>
> **H2. Source.** The gain comes from the knowledge and not from the energy form. A numeric method given the same knowledge gains as much.
>
> **H3. Transfer.** The advantage is largest at conditions absent from the data, where a well-specified energy still predicts and a local method cannot.

H1 fails if predicted and realized gains are not positively ranked, or if a true energy brings no material gain (section 8.5). H2 fails if the energy version clearly beats a numeric method given the same information, which would be the most interesting outcome of all. For H2 to be able to fail, "the same information" must not mean the same model under another name. The numeric method receives the knowledge as transformed inputs, as moved or simulated copies of the data, or as a constraint. H3 fails if the advantage disappears outside the training range.

### The ladder

| Rung | What the energy supplies | Prediction |
|---|---|---|
| 0. Label | A generic distance, renamed | Ties a kernel using the same distance |
| 1. Constraint | A true restriction, such as homogeneity or no-arbitrage | Homogeneity removes a dimension and helps every method that uses it. Inequalities help where they bind |
| 2. Form | Which terms the energy contains; the data set the coefficients | Beats a kernel when the form is close to right |
| 3. Equilibrium energy | The energy itself, up to a few numbers | Wins at the parametric rate |
| 4. Dynamics | The law of motion, in or out of equilibrium | Also predicts transitions, waiting times and unvisited states |
| Wrong | A plausible but false energy | May win in small samples, then loses for good |

### What the checks show so far

Outcomes were drawn independently from a known double-well energy. The tables show integrated squared error of the estimated conditional CDF, times 1,000. Lower is better, and simulation standard errors are in the linked files.

**Inside the data** ([`energy_ladder.csv`](checks/energy_ladder.csv))

| $n$ | Kernel | True energy | Wrong energy | True energy + data | Wrong energy + data |
|---:|---:|---:|---:|---:|---:|
| 25 | 55.3 | 4.4 | 45.6 | 25.6 | 38.7 |
| 50 | 28.7 | 2.1 | 44.6 | 12.7 | 22.3 |
| 200 | 8.1 | 0.5 | 44.0 | 3.1 | 6.5 |
| 800 | 2.3 | 0.1 | 43.9 | 0.7 | 2.0 |

The true energy wins by a factor of ten or more. The wrong one wins at 25 observations and then stops improving.

**Outside the data** ([`energy_limits.csv`](checks/energy_limits.csv), trained on 200 observations with $x$ between −1 and 1)

| Predicting at | Kernel | Form known | True energy | Wrong energy |
|---|---:|---:|---:|---:|
| Inside the range | 8.1 | 2.9 | 0.5 | 43.9 |
| $x=1.5$ | 53.2 | 2.3 | 0.2 | 58.4 |
| $x=2.5$ | 178.1 | 4.2 | 0.1 | 436.5 |
| Half the temperature | 44.4 | 5.4 | 0.4 | 146.0 |

This is where the motivating belief is strongest. Knowing only the *form* of the energy, with five coefficients estimated, gives about 40 times less error than the kernel at $x=2.5$. The same table shows the price of being wrong.

**What this does not support** is the stronger claim that energy and entropy beat numeric methods as such. Two results count against it:

- The "wrong energy + data" column beats the kernel, but an ordinary least-squares line used as the first guess does equally well (24.9 against 24.0 at $n=50$, 6.9 against 6.7 at $n=200$). That gain comes from having any reasonable first guess.
- The "form known" column is an exponential-family model fitted by maximum likelihood. A statistician given the same terms would do exactly as well.

**On an earlier loss.** If a numeric method beat the energy–entropy version on the GDP or digit examples, that does not by itself indicate a mistake. If the energy there was a generic distance, both sit on rung 0, where a tie is the best expected result. The notes are needed to confirm that. Digits can be moved up a rung, because a small shift does not change which digit it is. The original objective did have real faults (section 3), and those are fixed on principle. Adjusting the method until it wins would not be, which is why section 8 fixes the protocol first.

---

## 2. What follows from what

Every quantity carries one of three labels, and the software will print the label beside the result.

| | Structure alone | Visit counts | Needs an assumption |
|---|---|---|---|
| **Input** | Which states were observed and their covariates, on the scale supplied | How often each state was seen | Something not in the data |
| **Gives** | Covariate differences, whether the query is inside the data, maximum weight under exact balance, exact ties | Relative frequencies in the sample. If visits are independent, also the total frequency of unseen states | A distance, a tolerance and the capacities it implies, a point estimate, a probability |
| **Does not give** | Any probability, or any bound on $f(x)$ | The frequency of a particular unseen state, or a causal effect | Certainty |

**Structure alone cannot recover a probability.** Let $Y\in\lbrace 0,1\rbrace$ with $P(Y=1)=p$. A method that ignores repetition sees only the set of distinct outcomes. Once both have appeared, it returns the same answer for every $p$. For discrete data, counts are necessary.

**Low energy does not mean frequent, even in physics.** An isolated one-dimensional oscillator spends the most time at its turning points, where potential energy is *highest*. This is energy reasoning working correctly, not failing. For a system at fixed total energy $E$ with $f$ quadratic momentum terms and equal weight on the energy shell, the frequency of position $q$ is proportional to $(E-V(q))^{f/2-1}$. It rises with potential energy for $f=1$, is flat for $f=2$, falls for $f\ge3$, and approaches the Gibbs rule as $f$ grows. "Low energy means high frequency" is a large-reservoir result, and a data set has to earn it.

**Equally likely configurations do not mean equally visited states.** Roll two fair dice. All 36 configurations are equally likely, yet a sum of 7 appears six times as often as a sum of 2, because more configurations produce it. That count is what entropy measures. So unequal visits do not refute equal likelihood, and equal likelihood does not justify equal weights on states.

### Assumptions tracked by name

| | Assumption | Can data test it? |
|---|---|---|
| A1 | Rows are independent visits, not copies | Not settled by the values alone. Repeats of a finely recorded variable are suspicious, but rounded ones, such as reported income, produce genuine repeats |
| A2 | Accessible configurations are equally likely | Only jointly with a count of configurations per state |
| A3 | Time averages equal ensemble averages | Partly, from long or repeated trajectories |
| A4 | Close covariates mean close outcomes, at a stated rate | A stated rate can be rejected as too small. No upper limit can be learned from data alone |
| A5 | The exchange rate between covariates, such as a year of schooling against a year of age | Through predictive fit |
| A6 | Outcome noise is independent across visits, with a stated variance pattern | Partly. A shock common to all visits is undetectable |
| A7 | No unobserved confounding | Never confirmed. Placebo outcomes can reveal a violation |
| A8 | Visits come from the population the result is about | Only against outside data |
| A9 | Transitions balance in both directions, so frequencies can be read as energies | Yes, from transitions among three or more states |
| A10 | The supplied energy or constraint is correct, including its configuration counts, and stays the same at the conditions being predicted | Inside the data, by held-out loss. Outside it, only with data from a new condition |
| A11 | One relationship holds for every row, with no structural change | Partly, by comparing periods or groups |

---

## 3. Where equal weights were hiding

The original objective was

```math
\lambda_1\Big(\sum_i w_i d_i\Big)^2+\lambda_2\Big\Vert\sum_i w_i(X_i-x)\Big\Vert^2+\lambda_3\sum_i w_i^2+\lambda_4 D_{\mathrm{KL}}(w\Vert m).
```

The concern was that maximizing Shannon entropy quietly favours equal weights. It does, and this objective does it twice.

1. **The concentration term pulls to equal weights.** For weights that sum to one, $\sum_i w_i^2=\Vert w-\mathbf 1/n\Vert^2+1/n$. Minimizing it is minimizing the distance to equal weights.
2. **So does the entropy term when $m$ is uniform.** Then $D_{\mathrm{KL}}(w\Vert m)=\log n-H(w)$, so minimizing it is maximizing Shannon entropy.

Near equal weights the two are the same penalty. Further away they differ in one respect that matters: the entropy term never lets a weight reach zero.

**There is a third place, inside the energy model.** A Gibbs prediction is proportional to $m(y)e^{-\beta V(y;x)}$. Leaving $m$ out treats equal intervals of $y$ as equally likely, so the answer changes if income is measured in logs. At a single temperature the data cannot reveal this, because $\log m$ and $\beta V$ trade off. Any energy supplied to the software must therefore name its $m$.

Removing both pulls from the objective is not an option. With nothing spreading the weight, the fit rests on at most $p+1$ observations however large the sample, and noise never averages out. The question is **what earns the right to spread the weight**:

- *Noise in the outcomes.* Averaging reduces variance. This is a fact about $Y$ that can be estimated.
- *Visit counts.* A state seen 50 times is better evidence than a state seen once.
- *Ignorance.* "I have no reason to prefer one, so treat them equally."

The best defence of the third is consistency. Jaynes (1957) argues that maximum entropy adds the least unstated information, and Shore and Johnson (1980) derive it from axioms. Two limits remain. The answer depends on the reference $m$, and Uffink (1995) shows that the axioms allow a whole family of entropies.

**The pull has not been removed. It has been given a source.** The new estimator's variance term is still a pull, toward weights proportional to evidence, meaning visits divided by noise variance (proof in the appendix). With one visit per row and equal noise, that target is equal weights again. The difference is that equal weighting now follows from two stated facts, equal visits and equal noise, and disappears when either is false.

Two further faults. Only the ratios of the four $\lambda$'s matter, so one was redundant. And the right balance between $\lambda_1$ and $\lambda_2$ changes from query to query, so no single tuned pair is right everywhere.

These ingredients have precedents. Average squared distance plus negative entropy under exact balance is the local maximum-entropy scheme of Arroyo and Ortiz (2006). Imbalance plus entropy is due to Gupta, Gray and Olshen (2006). Imbalance plus pairwise mismatch is penalized synthetic control (Abadie and L'Hour 2021).

---

## 4. The estimator

The method is called EEPM, for energy–entropy pattern matching.

### 4.1 Mismatch

For a query $x$ and observation $i$, let $\delta_i(x)\ge0$ be the most that the expected outcome at $X_i$ can differ from the expected outcome at $x$, beyond a linear trend:

```math
\big|f(X_i)-f(x)-g^\top(X_i-x)\big|\le\delta_i(x),\qquad \Vert g\Vert\le G .
```

With curvature bounded by $M$, this is $\delta_i=\tfrac M2\Vert X_i-x\Vert^2$. A categorical mismatch adds a penalty. A user-defined distance can be used once it is scaled to the units of $Y$. This mismatch now has units and a meaning: the distortion an observation can cause. It is a narrower thing than the energy of section 1, which is a cost on a whole configuration ([section 8.8](#88-correction-what-energy-and-entropy-mean)).

The covariate differences $X_i-x$ are structural. Combining them into one distance uses A5. Converting that distance to $\delta_i$ uses A4.

This is not the "energy" of energy statistics (Székely and Rizzo 2013), nor of energy balancing weights (Huling and Mak 2024). Both are based on a distance between distributions.

### 4.2 How much weight an observation can carry

The capacity of observation $i$ at tolerance $\tau$ is the largest weight it could receive without the fit being distorted by more than $\tau$:

```math
\mathrm{cap}_i(x;\tau)=\max\Big\{w_i:\ w\in\Delta_n,\ G\Big\Vert\sum_j w_j(X_j-x)\Big\Vert+\sum_j w_j\delta_j(x)\le\tau\Big\}.
```

No probability enters. Two cases have closed forms:

- **Mismatch only** ($G=0$, $\tau\ge\delta_{\min}$). Capacity is 1 if $\delta_i\le\tau$, and $(\tau-\delta_{\min})/(\delta_i-\delta_{\min})$ otherwise. Below $\delta_{\min}$ no weighting is feasible.
- **Exact balance only**, for $x$ inside the convex hull. Capacity is 1 if $X_i=x$, and $t_i/(1+t_i)$ otherwise, where $t_i$ is the largest $t$ for which $x-t(X_i-x)$ lies in the convex hull of the other points.

The second version needs no assumption and does not change under affine changes of the covariates. Its weakness is that it ignores distance, so a remote outlier raises the capacity of everything on the other side of the query. It measures leverage. The tolerance version is the one that answers the question of distortion, and it needs A4 and A5.

Capacity is a diagnostic, reported before outcomes are used. It connects to the fit through $\widehat w_i\le\mathrm{cap}_i(x;B(\widehat w))$, where $B$ is defined below, so comparing the two shows how much of its possible weight each observation used. The smallest feasible $\tau$ is the smallest worst-case bias any weighting can achieve at $x$. It is large when the query is outside the data or when the data nearby are sparse.

### 4.3 Weights

For nonnegative weights that sum to one, the worst-case bias is exactly

```math
B(w)=G\Big\Vert\sum_i w_i(X_i-x)\Big\Vert+\sum_i w_i\delta_i(x).
```

If observation $i$ summarizes $c_i$ independent visits with noise variance $\sigma_i^2$, the estimator minimizes worst-case mean squared error:

```math
\widehat w(x)=\arg\min_{w\in\Delta_n}\ B(w)^2+\sum_i\frac{\sigma_i^2}{c_i}\,w_i^2 .
```

The solution satisfies

```math
\widehat w_i(x)=\frac{c_i}{\sigma_i^2}\,\big(\kappa-B\,s_i\big)_+,\qquad s_i=G\,u^\top(X_i-x)+\delta_i(x).
```

In words, **weight equals evidence times the room left after distortion.** If some imbalance remains, $u$ is its direction. If the weights balance exactly, which is the usual case inside the data, $u$ is a vector of length at most one that makes them do so. The cutoff $\kappa$ makes the weights sum to one, and it equals the minimized worst-case mean squared error. An observation is used only if its distortion score is below $\kappa/B$.

**Ties.** Indistinguishable observations always receive equal weight, because the minimizer is unique. Two other ties occur and will be reported separately: every observation beyond the cutoff gets zero, and different observations tie when they share the same evidence and the same $s_i$.

**Noise variances** are constant by default. With `variance(local)` they come from a variance model fitted on separate folds, and experiments report both. Using the sample variance of the same visits is a trap. With skewed outcomes such as income, states that happened to draw low values also look precise, and the estimate is pulled down however many states there are.

**This is a kernel on rung 0.** With squared distance, the weights are exactly an Epanechnikov kernel whose bandwidth and centre are chosen by the optimization at each query. Any gain there comes from using the visit counts, the noise levels and the local sample, not from energy.

### 4.4 Visit counts

"Equal weights" is ambiguous until the unit is named. Equal weight on *rows* is visit-proportional weight on *states*.

Three separate questions get three separate options:

| Option | Question | Effect on $c_i$ |
|---|---|---|
| `visits(varname)` | How many visits does each row stand for? | The supplied count. Default is 1 per row |
| `repeats(independent)` or `repeats(copies)` | Are identical rows new visits or copies? | Default keeps them. `copies` drops exact duplicates of a full row first |
| `dependence(#)` | Is outcome noise dependent over time? | Replaces the variance term by $\sum_{i,j}w_iw_j\gamma(t_i-t_j)$, with $\gamma$ the autocovariance of the outcome residuals. Rows that are close in $X$ are usually far apart in time, so dividing every count by one number would overstate the noise |

When every column is discrete, no program can tell a copied row from an independent repeat, so this is the user's decision. The software will count exact repeats and warn when there are more than chance would produce.

Two cautions. Persistence in the *path of states* does not reduce $c_i$ when outcome noise is independent, though it does reduce the information in visit frequencies. And a trajectory that rarely crosses between regions gives a misleading effective count, so the software will report crossings and refuse below a minimum.

**Optional reference.** A term $\eta D_{\mathrm{KL}}(w\Vert m)$ is available with $\eta=0$ by default. Using it requires naming $m$: visit counts, configuration counts from a model, or uniform. Uniform on states assumes A2 and prints a notice. Uniform on rows is a visit-count reference and is labelled as one. Any $\eta\gt 0$ gives every observation with positive reference mass a positive weight, however far away, so the exact zeros of section 4.3 are lost.

### 4.5 Energy leads, data correct

When a genuine energy model exists, it supplies a first prediction $F_E(y\mid x)$ and the weights act on what it missed:

```math
\widehat F(y\mid x)=F_E(y\mid x)+\sum_i\widehat w_i(x)\big[\mathbf 1(Y_i\le y)-F_E(y\mid X_i)\big].
```

This is parametrically guided estimation (Hjort and Glad 1995; Glad 1998; Martins-Filho, Mishra and Ullah 2008) with an energy model as the guide. With minimax weights on the residuals it has the form studied by Hirshberg and Wager (2021), and Kennedy and O'Hagan (2001) is the Bayesian counterpart.

It is not free insurance. The correction has to learn the energy model's *error*. If that error is smoother than the truth, guiding helps. If it is rougher, guiding hurts, and the harm does not fade with sample size:

| $n$ | Kernel | Guided by a rough false energy | Held-out choice between them |
|---:|---:|---:|---:|
| 50 | 29.9 | 89.7 | 31.0 |
| 200 | 8.3 | 27.3 | 8.3 |
| 800 | 2.4 | 9.1 | 2.4 |

So the estimator always chooses among no energy, guided and energy alone by held-out loss. That protects only inside the range of the data. Held-out loss says nothing about conditions nobody has observed, so a wrong energy can still win the choice and then extrapolate badly. Outside the range, the output will say that it rests on A10. The guided CDF can leave $[0,1]$ or fail to rise, which clipping and then rearranging repairs (Chernozhukov, Fernández-Val and Galichon 2010).

### 4.6 Approaches considered

| Approach | For | Against |
|---|---|---|
| **A.** Original objective, tune four $\lambda$'s | Matches the first draft | Hidden equal-weight pulls, a redundant parameter, no units |
| **B.** Layered estimator, energy as an optional guide (**recommended**) | Every term is derived, assumptions are visible, energy can win, held-out choice limits the damage when it is wrong *inside the range of the data* | The weighting core is known; the contribution has to come from elsewhere |
| **C.** Energy model alone | Best when the energy is true, and strongest at new conditions | Permanently wrong when it is not. Most economic data have no known energy |

---

## 5. Testing the equal-weight assumption

| Test | Null | Statistic | Decision |
|---|---|---|---|
| T0. Hidden pull | With no mismatch and uniform $m$, the entropy term alone returns $1/n$ | Largest deviation of $w_i$ from $1/n$ | Exact property. Holding confirms that Shannon entropy favours equal weights |
| T1. Pull index | Diagnostic, not a test | Share of the distance to equal weights closed by each term, for the variance and entropy terms separately | Flag when the entropy term's share exceeds 0.10 |
| T2. Reference | Long-run visit shares equal $m$, on a list of states fixed in advance | Likelihood ratio, with the long-run covariance of the visit indicators | Reject at 5%. Run separately for equal shares and for shares proportional to configuration counts |
| T3. Swap | The estimate does not depend on the reference | Range of $\widehat f(x)$ over the named references | Flag when the range exceeds one standard error |
| T4. Grain | Splitting a state into identical parts, with visits unchanged, changes nothing | Change in $\widehat f(x)$ | Exact property. Uniform $m$ on states fails it |
| T5a. Helps | The entropy term improves held-out loss by 1% or less | Paired loss ratio against $\eta=0$ | If rejected at 5%, keep the term |
| T5b. No effect | The entropy term changes held-out loss by 1% or more | Same ratio | If rejected at 5%, report that it makes no material difference. If neither test rejects, say so |
| T6. Circulation | Transitions between states balance in both directions | Forward against backward counts around cycles of three or more states | If rejected, frequencies cannot be read as energies and the model must describe paths |

T2 needs care with dependent visits. In a check on a chain whose true long-run law *is* uniform, the textbook 5% test rejected 5% of the time with independent visits, 61% at persistence 0.5 and 99% at persistence 0.9. Corrections are known (Gleser and Moore 1983; Tavaré and Altham 1983).

**Prediction on record.** Once the variance term uses the visit counts, the entropy term adds nothing for $f(x)$ or $F(y\mid x)$, whether $m$ is uniform or external. How often $X$ falls somewhere says nothing by itself about $Y$ given $X$. The term should help in two cases: when rows are state averages whose counts are unknown, and when the target is an average over a population that $m$ describes. If it fails T5a in both, it leaves the package and the paper says so.

---

## 6. Theory

**Labels.** *Proved*: short proof in the appendix. *Known*: published, cited. *Conditional*: holds under the stated conditions, with the full proof due in phase 2. Sources were located and matched by abstract. Theorem-level details will be checked against the full papers in phase 1.

### A. Emergence of probability

| | Statement | Label |
|---|---|---|
| A.1 | For variables with finitely many values, an estimator that uses only the set of distinct rows cannot be consistent for a probability | Proved |
| A.2 | At fixed total energy with $f$ quadratic momenta, position frequency is proportional to $(E-V)^{f/2-1}$ | Proved; textbook |
| A.3 | Two uncoupled oscillators of equal frequency and equal energies trace a line or a circle depending on phase, so energy does not fix joint visit frequencies | Proved; textbook |
| A.4 | Energies do not determine frequencies unless transition rates are tied to them by detailed balance. Three states can even share equal energies and equal frequencies while carrying a steady circulating current | Proved |
| A.5 | A small part of a large system shows Gibbs statistics. Equal weight on the joint shell is sufficient for Gibbs *probabilities*. For large quantum systems it is not necessary, since almost every joint state gives the same answer | Known (Goldstein, Lebowitz, Tumulka and Zanghì 2006). Needs a large reservoir, which a few hundred survey rows are not |
| A.6 | For a fixed number of states $k$, the log-probability of seeing frequencies $w$ in $N$ independent draws from $m$ is $-N D_{\mathrm{KL}}(w\Vert m)+O(k\log N)$ | Known (method of types). Supports an entropy term on states, not on one weight per row |

### B. Pattern matching

| | Statement | Label |
|---|---|---|
| B.1 | Any strictly positive weights are Gibbs weights for some energy | Proved; well known |
| B.2 | Exact-balance capacity is invariant to invertible affine changes of the covariates | Proved |
| B.3 | For finitely many states, ignoring repeats and using repeats efficiently are incompatible | Proved, from A.1 |
| B.4 | With $n$ states, $K$ known temperatures and known configuration counts, one energy imposes $(n-1)(K-1)$ restrictions. With unknown counts, $(n-1)(K-2)$ | Proved |
| B.5 | Multiscale energy as a sum over scales, tested by removing scales one at a time | To develop |
| B.6 | Directed transitions: one-way flow that no energy function can represent, and the path-entropy version that can (Pressé, Ghosh, Lee and Dill 2013) | To develop |
| B.7 | The earlier temperature-independent matching results | To restate once the notes are added here |

### C. Estimation

| | Statement | Label |
|---|---|---|
| C.1 | The minimizer exists, is unique and is continuous in its inputs, for finite $G$ and positive $\sigma_i^2/c_i$ | Proved |
| C.2 | $B(w)$ is the exact worst-case bias, for weights that do not depend on the outcomes | Known (Sacks and Ylvisaker 1978); proof included |
| C.3 | The solution has the form in 4.3, and $\kappa$ equals the minimized error | Known form; proof included |
| C.4 | Pointwise error rate $n^{-2/(4+p)}$ for interior $x$. At an edge, nonnegative weights cannot balance and the rate falls to $n^{-2/(4+p+k)}$, where $k$ is the number of directions in which $x$ sits at the edge | Interior known (Stone 1980); edge conditional |
| C.5 | $\widehat f(x)$ is asymptotically normal around its mean, not around $f(x)$, when no single observation dominates the variance | Conditional |
| C.6 | Intervals that add the worst-case bias are valid for stated $M$ and $G$ | Known (Armstrong and Kolesár 2018, 2020) |
| C.7 | Under smoothness alone, $M$ cannot be learned while keeping both honest coverage and adaptive width. Shape restrictions can lift this, which is another way a true constraint pays | Known (Low 1997; Cai and Low 2004; Cai, Low and Xia 2013) |
| C.8 | In average loss, an energy family that excludes the truth eventually loses to a consistent local estimator. A slightly wrong energy can win at every realistic $n$ | Conditional on C.4 |
| C.9 | Sensitivity: how far weights and estimate move when $Y$, $X$, $\delta$, $M$ or one observation changes | To develop |
| C.10 | Measurement error in $X$ shifts $\delta$ and biases the fit; at least a bound | To develop |
| C.11 | Each query is a problem in $p+2$ dual variables, with $O(np^2)$ work per Newton step | Conditional. Prototype timings in section 9 |

**Special cases.** Squared distance gives the recentred Epanechnikov kernel. $G=0$ with plain distance and equal evidence gives the weight family of $k^*$-nearest neighbours (Anava and Levy 2016), with a different cutoff. Large $G$ inside the hull gives minimax local linear weights restricted to be nonnegative. Replacing the variance term with $D_{\mathrm{KL}}$ gives exponential tilting when average mismatch is fixed, and entropy balancing (Hainmueller 2012) when group moments are balanced.

### What is new

The weighting core is **not** new. The function class is the approximately linear model of Sacks and Ylvisaker (1978). Minimizing worst-case error over such weights is generalized optimal matching (Kallus 2020) aimed at one query, with general theory from Donoho (1994) and computation from Imbens and Wager (2019). Nonnegative balanced weights that keep the CDF valid go back to Hall, Wolff and Yao (1999). That correct physics speeds up learning in proportion to its error is known too (Doumèche, Bach, Biau and Boyer 2024), as is shrinking toward economic theory (Del Negro and Schorfheide 2004; Fessler and Kasy 2019). Entropy methods have a long record in econometrics (Golan, Judge and Miller 1996; Kitamura and Stutzer 1997).

The candidates for a contribution are:

1. A factorial test that separates the value of outside knowledge from the value of the energy form and of the weights, with a rung where no gain is expected.
2. Transfer to unseen conditions as the criterion for whether an energy has content, including where in economics and finance such conditions exist.
3. Conditions on the energy model's error under which guiding helps a full conditional distribution, and a rule that limits the damage inside the data when they fail.
4. Capacity as a per-observation diagnostic before outcomes are seen. The quantity itself is known elsewhere, as the bound on a barycentric coordinate (Floater, Hormann and Kós 2006) and in mixing models (Phillips and Gregg 2003).

---

## 7. The three estimators

**EEPM Distribution** returns $\widehat F(y\mid x)$, its mean and quantiles. Unguided, nonnegative weights that are the same for every $y$ guarantee a valid CDF. They cannot be optimal at every $y$ at once, so they target the average over $y$. Prediction intervals use conformal calibration, which guarantees average coverage when observations are exchangeable. For continuous $x$, coverage at each individual $x$ is impossible without assumptions (Lei and Wasserman 2014; Barber, Candès, Ramdas and Tibshirani 2021). At a state with enough repeat visits, 39 for a two-sided 95% interval, calibrating within the state does guarantee it. That is one of the clearest things visit counts buy.

**EEPM Regression** returns $\widehat f(x)$ with effective sample size, worst-case bias and an interval that includes that bias. Capacities are computed on request, because each one is its own optimization. Near the edge of the data nonnegative weights balance poorly, and beyond it they cannot. An optional local linear correction allows negative weights, uses $\sum_i\lvert w_i\rvert\delta_i$ in the bias, and is flagged as extrapolation.

**EEPM Effect** estimates $\theta$ in $Y=\theta D+g(X)+\varepsilon$ by five-fold cross-fitting and residual regression (Robinson 1988; Chernozhukov et al. 2018), with heteroskedasticity- and cluster-robust standard errors, overlap diagnostics and a warning for weak residual variation in $D$. Three limits go into the documentation:

- The guarantee needs the treatment-model error, times the sum of the two nuisance errors, to shrink faster than $n^{-1/2}$. If both nuisances use the rate in C.4, that allows **at most three continuous controls**. More are possible when the treatment model is simple or known, or when a true constraint lowers the dimension.
- When effects differ across people, $\theta$ is a variance-weighted average and not the average treatment effect.
- A causal reading needs A7. No weighting scheme supplies it.

Potential experience is usually computed as age minus schooling minus six, which makes `education age experience` collinear. Examples use actual experience or drop one.

---

## 8. Experiments

### 8.1 The ladder

Three factors are crossed, and every method receives the same knowledge and the same visit counts:

| Factor | Levels |
|---|---|
| Knowledge | none, learned from the same data, true, wrong (from a list fixed in advance) |
| How it enters | not used, alone, as a guide corrected by weights |
| Weights | none, kernel, local linear, forest, EEPM |

A least-squares first guess is a required control, so that a gain from *any* guide is not credited to energy. Inside EEPM, components are switched on one at a time and then in reverse order. The number of covariates (1, 3, 5) is a design factor.

- **Rung 1, economics.** Demand systems with homogeneity and Slutsky symmetry. Adding-up is only a check, since any method using common weights across equations satisfies it.
- **Rung 1, finance.** Option pricing from historical returns under no-arbitrage, following Stutzer (1996). The constraint is held fixed and only the divergence changes, which isolates what entropy adds.
- **Rung 2.** Energy with known terms and fitted coefficients, including a design where the truth lies outside the assumed form.
- **Rung 3.** Equilibrium draws from a known potential.
- **Rung 4.** One dependent trajectory, including a high-barrier design that may never leave one well, and a random order-flow model of a limit order book.
- **Wrong energies.** Wrong temperature, missing well, wrong coupling, rough coupling.

**Transfer test.** Every rung is also scored at conditions absent from training: $x$ outside the range, a new temperature, new prices or budgets.

### 8.2 Benchmarks

Designs: linear, nonlinear interactions, heteroskedastic, heavy-tailed, multimodal, irrelevant predictors, poor overlap, measurement error, structural change, dependent observations. Primary designs use three covariates, with 1,000 replications at $n=250$ and $n=1{,}000$ and 200 at $n=5{,}000$. Coverage is judged only where there are at least 1,000.

| Target | Competitors | Primary loss |
|---|---|---|
| Mean | OLS, ridge, kernel, local linear with fixed and adaptive bandwidth, minimax linear, $k^*$-nearest neighbours, local maximum entropy, Gaussian process, forest, boosting, TabPFN | RMSE against the true $f$ |
| Distribution | Empirical CDF, kernel, adjusted Nadaraya–Watson, nearest neighbours, quantile forest, distributional forest, distributional boosting, guided kernel | Excess CRPS |
| Effect | OLS with controls, partially linear, Lasso-, forest- and boosting-DML, entropy balancing, energy balancing, augmented minimax linear | RMSE of $\widehat\theta$, coverage, interval length |
| Matching | Nearest neighbour, Mahalanobis, learned metric, fixed and adaptive Gibbs kernels | Accuracy and log loss |

Simulations score *excess* loss, meaning error beyond the noise no method can remove. In the double-well check at $n=200$, the true energy cuts excess error by 94% but total CRPS by only about 2%, so a rule based on total loss would hide the result it is meant to detect.

**Tuning.** Leave-one-out error over $G/\sigma$ and $M/\sigma$, by a coordinate search of about 9 settings, using every observation up to $n=1{,}000$ and a random 1,000 at $n=5{,}000$. Smaller tuning samples are ruled out: in a pilot at $n=1{,}000$, tuning on 200 queries raised error by 7 to 12%, more than the margin that defines success. Every method is tuned on the same queries. Nested cross-validation is needed only on real data, because simulations draw a fresh test sample.

**Folds follow the data.** Rows that share a state, a cluster or a declared copy are left out together, and trajectories leave out blocks of neighbouring times. Otherwise tuning rewards memorizing.

**Tuning and intervals are kept apart.** Cross-validation chooses $M$ and $G$ for point estimates only. It finds typical curvature and not the largest, so intervals built on it can miss badly where the function bends most. Intervals use values the user states, and the output shows the estimate over a range of $M$ and the smallest $M$ at which the conclusion changes.

### 8.3 Predictions

Four rows (rung 3, both wrong energies, and transfer) repeat what the small double-well checks already showed, so their confirmatory test uses other potentials and dimensions. All rows use excess loss at $n=1{,}000$. Thresholds can be revised until the protocol is tagged, and not after.

| Comparison | Prediction |
|---|---|
| Rung 0 | Within 5% of a kernel with the same distance, visits and noise weights |
| Irregular $X$, unequal visits, sharp heteroskedasticity | At least 25% better than local linear that ignores visits and noise. Within 5% of local linear given both |
| 20 irrelevant predictors | Forest or boosting at least 20% better than EEPM |
| Correct linear model | OLS at least 20% better than EEPM |
| Rung 1 | The constraint cuts loss by at least 15% for every method. EEPM adds under 5% to local linear with the same constraint |
| Rung 3, true energy | Energy alone at least 5 times better than the kernel, guided at least 1.5 times |
| Wrong energy, smooth error | Guided within 5% of the kernel or better |
| Wrong energy, rough error | Guided at least 50% worse. With held-out choice, within 5% |
| Transfer | True or correctly specified energy at least 5 times better than the kernel outside the range. Wrong energy worse than the kernel |

### 8.4 Success

- **Gain.** At least 5% lower excess loss than the strongest validation-selected competitor given the same information, with the whole paired 95% interval below 0.95. An interval below 1 but not below 0.95 is reported as a small gain.
- **Coverage.** For intervals that include worst-case bias, no lower than 93.6% at 1,000 replications for every function in the stated class. Over-coverage is expected and is judged by length. For $\theta$ and conformal intervals, 93.6–96.4%.
- **Error control.** The rows of 8.3 are the confirmatory family, with Holm's correction at 5%. Everything else is descriptive, and all of it is published.
- **Precision.** Start at 1,000 replications and increase by a fixed rule until the standard error is below a quarter of the margin tested.

### 8.5 What would count against the project

- If the true constraint or true energy fails to cut excess loss by 25% at $n=250$, H1 is rejected.
- If a numeric method given the same knowledge does as well, the paper claims the value of the knowledge and not of energy.
- If a correct energy does not beat the kernel outside the training range, H3 is rejected.
- If EEPM weights do not beat local linear given the same visits and noise, the paper makes no claim for the weights.
- If the entropy term fails T5a in both of its cases, it leaves the package.
- The GDP and digit examples are development data and support no claim.

Before any final run, designs, metrics, seeds, competitors and tuning grids are committed and tagged. Later changes are listed in the paper.

### 8.6 Public data

| Role | Data | What it can show |
|---|---|---|
| Rung 0 | Wages, housing prices | Whether EEPM ties, as predicted |
| Rung 1, economics | Consumer expenditure | Whether homogeneity cuts held-out loss for every method |
| Rung 1, finance | Index option prices, if a shareable source is found | Whether no-arbitrage cuts pricing error |
| Rung 3 | One physical series with a known potential | Whether the simulation result survives real measurement |
| Effect | Randomized job training | A stress test. The experimental estimate is about 1,794 dollars with a standard error near 633 (Dehejia and Wahba 1999), so it exposes large failures but cannot rank good methods |

Each dataset gets a named source, licence, split rule, loss and margin before the tag.

### 8.7 What the first round changed

A development round on real data ran the prototype through [five levels](../experiments/README.md) with 33 predictions committed in advance. 22 held. It supports no confirmatory claim, and its datasets now count as development data. Section 8.6 therefore needs new datasets before the final run. The round changes the plan in seven ways.

1. **The claim is about knowledge.** Numeric methods given the same knowledge did better than the energy form in 7 of 11 tests and worse in 4. In the physics tests the two are nearly the same calculation. H2 becomes the working position for energies that are fixed in advance, and a paper that credits energy would need new evidence.
2. **No claim for the weights yet.** EEPM usually tied good methods, beat none of them clearly and sometimes lost. The designs of 8.3 with irregular data and unequal visits are where it could still earn one.
3. **Entropy of the weights is on probation in regression.** Given visit counts it added nothing. It mattered in option pricing when the reference was equal weights, where quadratic distance did much worse. That was found afterwards and needs its own registered test.
4. **Equal weights are not always the weak choice.** As a reference for option prices they beat past returns on both S&P 500 lists, which are too close in time to count as two tests. Section 5 already treats that as something to test, and this is the first result against the premise.
5. **A constraint can be true in theory and false in the file.** Homogeneity raised error in the Italian budget data at least partly because the recorded budgets jump in 1979. Every constraint now gets a check for breaks in the data before it is called true.
6. **Rivals need the same care as the estimator.** Two apparent wins for energy came from a badly tuned competitor. Benchmarks will include every competitor at its default settings as well as tuned, and simple transformations such as logs.
7. **Solvers must prove their answers.** A general convex solver reported success on a wrong entropy solution. The duality gap required in phase 3 now applies to every entropy problem as well.

### 8.8 Correction: what energy and entropy mean

The brief defines energy as the cost of a configuration or a transformation, and entropy as the logarithm of the number of accessible configurations. The prototype used narrower meanings, and the first round was read as if they were the same.

| | Brief | Prototype |
|---|---|---|
| State | A whole configuration, outcome included | One row of covariates, without the outcome |
| Energy | Cost of the configuration | Distance between two rows |
| Prediction | The configuration with the lowest cost, or the set of cheap ones | A weighted average of past outcomes |
| Entropy | Log of the number of accessible configurations | Spread of the weights over rows |

Three parts of the first round are closer to the brief: the deformation energy for digits, which searches over hidden moves of the image; the option prices, where an energy over final prices is learned; and the simulations in section 1. The prototype is one special case, in which the hidden question is which past row this case resembles.

So the first round says little about the main idea. It shows that a *fixed* distance does not beat numeric methods given the same knowledge. It does not show whether a *learned* energy over outcomes would, and it used entropy over outcomes only in option pricing. This is no promise that the wider idea wins. With one outcome on a grid, a learned energy is a conditional density model, which statistics already has. Section 8.9 gives the change of plan.

### 8.9 Change of plan: states, not regressions

The project now builds one system of states from a whole table and asks it questions, where today a regression is run for each question. [`docs/states.md`](states.md) sets out the idea. Three things follow for this plan.

1. **The central question is new.** Is a state common because something pulls rows in, or because there are many ways to be in it? One table cannot answer that, so the count has to come from outside. Without a count the system says "not settled".
2. **The bar is a tie, not a win.** With a known count the split is a Poisson regression with an offset or a composite link model. A specialist who counts the ways will do as well. The gain is over the common practice of leaving the count out, and it has to be shown question by question.
3. **The estimator of section 4 is one part, not the whole.** Its weights usually tied good methods and never clearly beat them. It stays in the plan for irregular data and unequal visits.

Two rounds of tests followed: [twelve tests of the system](../experiments/states/README.md) and [four questions from finance and economics](../experiments/questions/README.md). Their data now count as development data too. Sections 9 and 10 will be rewritten once the direction is settled.

---

## 9. Software

**Python library `eepm`.** Solver, capacity, three estimators, diagnostics and the tests in section 5. Works without Stata.

**Stata commands**, version 17 and later, calling the Python core:

```stata
eepm regress income education age i.region if year == 2019, seed(42)
predict yhat, mean

eepm distribution income education age
predict median, quantile(.50)

eepm effect income training, controls(age education) folds(5) vce(cluster firm)

estat energy
estat entropy
estat balance
estat capacity
estat reference
estat sensitivity
```

Weights follow Stata's own meanings. `[fweight=visits]` is for rows that stand for several visits with the same outcome. `[aweight=visits]` is for rows that hold an average over several visits, with variance $\sigma^2/c$ as in section 4.3. The distribution command refuses `aweight`, because averages do not show the spread of single outcomes.

| Requirement | Handling |
|---|---|
| `if`, `in`, factor variables, `seed()` | First release |
| Missing values | Complete cases, with the number dropped printed. Anything else is an assumption |
| Dependency checker | `eepm check` reports the Python version and packages found |
| `predict` on new data | Each prediction solves a problem on the training rows, so the command keeps a copy in a named frame, or on disk with `saving()`. If the copy is missing, `predict` stops with an error and never uses whatever is in memory |
| Help files, example `.do` files | One of each per command |
| Provenance | Every result prints its label from section 2 |

**Cost.** A compiled prototype solved one query in about 0.03, 0.12 and 0.6 milliseconds at $n=250$, 1,000 and 5,000 with three covariates, and in 0.2, 1.3 and 9 milliseconds with ten. Plain NumPy was about six times slower and a general convex solver over a hundred times slower, so the core has to be compiled. Forest- and boosting-based competitors for the treatment effect will dominate the total, so they are tuned once per design on separate pilot draws. The measured budget is committed with the protocol.

Stata is not available in the development environment. Stata tests will be written and marked **unverified** until someone runs them under a licence.

---

## 10. Sequence

| Phase | Output | Moves on when |
|---|---|---|
| 1 | Foundations: sections 2, 3, 6A and 6B in full | Every result has a proof or a citation checked against the paper |
| 2 | Estimator theory: section 6C | Special cases reproduce known estimators on paper |
| 3 | Python reference implementation. A [prototype](../experiments/eepm.py) exists | Every solve reports a duality gap below $10^{-6}$ of the objective, objectives agree with an independent convex solver, and special cases match published formulas |
| 4 | Ladder, reference tests, then benchmarks | Timing pilot done and protocol tagged before final runs |
| 5 | Stata commands, help files, examples | Python tests pass. Stata tests carry their verification status |
| 6 | Public data | Confirmation samples untouched until here |
| 7 | Referee-style critique, methods paper, replication package, and a separate paper for *The Stata Journal* | A clean checkout fetches the public files, verifies checksums and reproduces every table |

---

## 11. Changes from the original brief

| Original | Now | Why |
|---|---|---|
| Energy–entropy should beat numeric methods | Three hypotheses, each with a result that would reject it | Makes the claim testable |
| Uniform reference by default | Reference proportional to evidence, uniform only when visits and noise are equal | Equal weights must be earned |
| $\lambda_3$ as a tuning constant | Outcome variance divided by visits | Gives spreading a source |
| Separate squares for mismatch and balance | One squared worst-case bias | Has units, and is right at every query |
| Four tuning parameters without units | $G/\sigma$ and $M/\sigma$, plus covariate scales, categorical penalties and a variance model | One was redundant, one is off by default, and the scales were hidden |
| Invariance to duplication | Only when rows are declared copies | Conflicts with learning probabilities |
| Prediction interval calibration | Average coverage, plus state-level coverage where visits allow | Pointwise coverage is otherwise impossible |
| Coverage of 93–97% | One-sided for intervals that include worst-case bias | A valid interval would have failed the old rule |
| 5% gain in total loss | 5% gain in excess loss | Even a perfect method can miss the old target |

---

## 12. Open questions

1. **Earlier experiments.** The notes, code and results from the GDP and digit examples are not in this repository. Without them that loss cannot be diagnosed.
2. **Application.** Which finance or economics setting has a real constraint, known form or known law decides how high up the ladder the empirical section can reach. No-arbitrage in option pricing is the leading candidate. The [first round](#87-what-the-first-round-changed) covered two markets and found no method that won throughout.
3. **Choosing $M$ and $G$.** No data-driven rule is honest without a further assumption (C.7), so the paper must defend a default and label it.

---

## Appendix A. Short proofs

**A.1.** With finitely many values, the set of distinct rows equals the full support with probability tending to one. Two laws with the same support but different probabilities therefore give the same estimate in the limit.

**A.2.** Give the shell $\Vert p\Vert^2/2+V(q)=E$ equal weight. Integrating $\mathbf 1$ over momenta $p\in\mathbb R^f$ with $\Vert p\Vert^2=2(E-V(q))$ leaves a density proportional to $(E-V(q))^{f/2-1}$. For $f=1$ this is one over the speed.

**A.3.** Take $q_1=\cos t$ with $q_2=\cos t$ or $q_2=\sin t$. Each oscillator has the same energy in both cases. The first path is a segment and the second a circle, so their joint frequencies differ.

**A.4.** A two-state chain with flip probabilities $a$ and $b$ spends the share $b/(a+b)$ in state one, whatever energies are attached. For three states moving clockwise with probability $0.35$ and anticlockwise with $0.05$, each state is visited a third of the time and there is a net clockwise flow.

**B.1.** Set $d_i=-\log(w_i/m_i)$ with inverse temperature one.

**B.2.** For invertible $A$, $\sum_iw_iX_i=x$ holds exactly when $\sum_iw_i(AX_i+b)=Ax+b$. The feasible set is unchanged, so its maxima are too.

**B.4.** Log-odds against the first state form an $(n-1)\times K$ table. One energy with known temperatures and equal configuration counts leaves $n-1$ free numbers.

**C.1 and ties.** The objective is continuous and strictly convex on a compact convex set, so the minimizer exists and is unique, and continuity follows from the maximum theorem. If swapping $i$ and $j$ leaves the objective unchanged, the swapped solution is also a minimizer and must be the same one, so $\widehat w_i=\widehat w_j$.

**C.2.** Write $b=\sum_iw_i(X_i-x)$. The bias is $g^\top b+\sum_iw_ir_i$ with $\lvert r_i\rvert\le\delta_i$, which is at most $G\Vert b\Vert+\sum_iw_i\delta_i$. Equality holds at $g=Gb/\Vert b\Vert$ and $r_i=\delta_i$.

**C.3.** With $v_i=\sigma_i^2/c_i$, the first-order conditions are $v_iw_i+Bs_i=\kappa$ where $w_i\gt 0$ and $Bs_i\ge\kappa$ where $w_i=0$. Multiplying by $w_i$ and summing, with $\sum_iw_is_i=B$, gives $\kappa=B^2+\sum_iv_iw_i^2$.

**Epanechnikov form.** Put $z=X_i-x$, $\delta_i=\tfrac M2\Vert z\Vert^2$ and $a=Gu/M$. Completing the square, $\kappa-Bs_i=\tfrac{BM}2\big(h^2-\Vert z+a\Vert^2\big)$ with $h^2=2\kappa/(BM)+\Vert a\Vert^2$.

**The pull toward evidence.** Let $a_i=c_i/\sigma_i^2$, $S=\sum_ia_i$ and $m^{\ast}_i=a_i/S$. Then $\sum_iw_i^2/a_i=\tfrac1S\big(1+\sum_i(w_i-m^{\ast}_i)^2/m^{\ast}_i\big)$, which is smallest at $w=m^{\ast}$.

---

## References

- Abadie, A. and J. L'Hour (2021). A penalized synthetic control estimator for disaggregated data. *JASA* 116, 1817–1834.
- Anava, O. and K. Levy (2016). k\*-Nearest neighbors: From global to local. *NIPS* 29. [arXiv:1701.07266](https://arxiv.org/abs/1701.07266)
- Armstrong, T. and M. Kolesár (2018). Optimal inference in a class of regression models. *Econometrica* 86, 655–683. [arXiv:1511.06028](https://arxiv.org/abs/1511.06028)
- Armstrong, T. and M. Kolesár (2020). Simple and honest confidence intervals in nonparametric regression. *Quantitative Economics* 11, 1–39. [arXiv:1606.01200](https://arxiv.org/abs/1606.01200)
- Arroyo, M. and M. Ortiz (2006). Local maximum-entropy approximation schemes. *International Journal for Numerical Methods in Engineering* 65, 2167–2202.
- Barber, R. F., E. Candès, A. Ramdas and R. Tibshirani (2021). The limits of distribution-free conditional predictive inference. *Information and Inference* 10, 455–482. [arXiv:1903.04684](https://arxiv.org/abs/1903.04684)
- Cai, T. T. and M. Low (2004). An adaptation theory for nonparametric confidence intervals. *Annals of Statistics* 32, 1805–1840.
- Cai, T. T., M. Low and Y. Xia (2013). Adaptive confidence intervals for regression functions under shape constraints. *Annals of Statistics* 41. [arXiv:1305.5673](https://arxiv.org/abs/1305.5673)
- Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal* 21, C1–C68. [arXiv:1608.00060](https://arxiv.org/abs/1608.00060)
- Chernozhukov, V., I. Fernández-Val and A. Galichon (2010). Quantile and probability curves without crossing. *Econometrica* 78, 1093–1125.
- Dehejia, R. and S. Wahba (1999). Causal effects in nonexperimental studies: Reevaluating the evaluation of training programs. *JASA* 94, 1053–1062.
- Del Negro, M. and F. Schorfheide (2004). Priors from general equilibrium models for VARs. *International Economic Review* 45, 643–673.
- Donoho, D. (1994). Statistical estimation and optimal recovery. *Annals of Statistics* 22, 238–270.
- Doumèche, N., F. Bach, G. Biau and C. Boyer (2024). Physics-informed machine learning as a kernel method. *COLT*, PMLR 247. [Link](https://proceedings.mlr.press/v247/doumeche24a.html)
- Fessler, P. and M. Kasy (2019). How to use economic theory to improve estimators. *Review of Economics and Statistics* 101, 681–698.
- Floater, M., K. Hormann and G. Kós (2006). A general construction of barycentric coordinates over convex polygons. *Advances in Computational Mathematics* 24, 311–331.
- Glad, I. (1998). Parametrically guided non-parametric regression. *Scandinavian Journal of Statistics* 25.
- Gleser, L. and D. Moore (1983). The effect of dependence on chi-squared and empiric distribution tests of fit. *Annals of Statistics* 11, 1100–1108.
- Golan, A., G. Judge and D. Miller (1996). *Maximum Entropy Econometrics: Robust Estimation with Limited Data*. Wiley.
- Goldstein, S., J. Lebowitz, R. Tumulka and N. Zanghì (2006). Canonical typicality. *Physical Review Letters* 96, 050403. [arXiv:cond-mat/0511091](https://arxiv.org/abs/cond-mat/0511091)
- Gupta, M., R. Gray and R. Olshen (2006). Nonparametric supervised learning by linear interpolation with maximum entropy. *IEEE TPAMI* 28.
- Hainmueller, J. (2012). Entropy balancing for causal effects. *Political Analysis* 20, 25–46.
- Hall, P., R. Wolff and Q. Yao (1999). Methods for estimating a conditional distribution function. *JASA* 94, 154–163.
- Hirshberg, D. and S. Wager (2021). Augmented minimax linear estimation. *Annals of Statistics* 49, 3206–3227.
- Hjort, N. L. and I. Glad (1995). Nonparametric density estimation with a parametric start. *Annals of Statistics* 23, 882–904.
- Huling, J. and S. Mak (2024). Energy balancing of covariate distributions. *Journal of Causal Inference* 12. [arXiv:2004.13962](https://arxiv.org/abs/2004.13962)
- Imbens, G. and S. Wager (2019). Optimized regression discontinuity designs. *Review of Economics and Statistics* 101, 264–278. [arXiv:1705.01677](https://arxiv.org/abs/1705.01677)
- Jaynes, E. T. (1957). Information theory and statistical mechanics. *Physical Review* 106, 620–630.
- Kallus, N. (2020). Generalized optimal matching methods for causal inference. *JMLR* 21(62), 1–54. [Link](https://www.jmlr.org/papers/v21/19-120.html)
- Kennedy, M. and A. O'Hagan (2001). Bayesian calibration of computer models. *JRSS B* 63, 425–464.
- Kitamura, Y. and M. Stutzer (1997). An information-theoretic alternative to generalized method of moments estimation. *Econometrica* 65, 861–874.
- Lei, J. and L. Wasserman (2014). Distribution-free prediction bands for non-parametric regression. *JRSS B* 76, 71–96.
- Low, M. (1997). On nonparametric confidence intervals. *Annals of Statistics* 25, 2547–2554.
- Martins-Filho, C., S. Mishra and A. Ullah (2008). A class of improved parametrically guided nonparametric regression estimators. *Econometric Reviews* 27, 542–573.
- Phillips, D. and J. Gregg (2003). Source partitioning using stable isotopes: Coping with too many sources. *Oecologia* 136, 261–269.
- Pressé, S., K. Ghosh, J. Lee and K. Dill (2013). Principles of maximum entropy and maximum caliber in statistical physics. *Reviews of Modern Physics* 85, 1115.
- Robinson, P. (1988). Root-n-consistent semiparametric regression. *Econometrica* 56, 931–954.
- Sacks, J. and D. Ylvisaker (1978). Linear estimation for approximately linear models. *Annals of Statistics* 6, 1122–1137.
- Shore, J. and R. Johnson (1980). Axiomatic derivation of the principle of maximum entropy and the principle of minimum cross-entropy. *IEEE Transactions on Information Theory* 26, 26–37.
- Stone, C. (1980). Optimal rates of convergence for nonparametric estimators. *Annals of Statistics* 8, 1348–1360.
- Stutzer, M. (1996). A simple nonparametric approach to derivative security valuation. *Journal of Finance* 51, 1633–1652.
- Székely, G. and M. Rizzo (2013). Energy statistics: A class of statistics based on distances. *Journal of Statistical Planning and Inference* 143, 1249–1272.
- Tavaré, S. and P. Altham (1983). Serial dependence of observations leading to contingency tables, and corrections to chi-squared statistics. *Biometrika* 70, 139–144.
- Uffink, J. (1995). Can the maximum entropy principle be explained as a consistency requirement? *Studies in History and Philosophy of Modern Physics* 26, 223–261.
