# States, energy and room

*The idea behind [`experiments/states`](../experiments/states). Plain words first, then the maths.*

## The question

A regression takes a table, picks one column and draws a line through its average. This project asks for something else: **build one system from the whole table, name the states you care about, and ask it questions.** How common is this state? How many different ways are people in it? What goes with it? And why is it common: because something pulls people in, or because there are many ways to end up there?

| Word | Meaning | Example |
|---|---|---|
| Small state | One full row | 14 years of schooling, age 41, 610 a week |
| Big state | A group of rows with a name | "Well paid" |
| Ways, and entropy | How many small states a big state holds. Entropy is the log of that | Two dice show 7 in six ways, 12 in one |
| Room in use | How many of them are really visited, counting often-visited ones more | Well-paid people may all live the same life, or many |
| Energy, or pull | What draws rows in or keeps them out, beyond the number of ways | A loaded die |

Ways are about what *could* happen. Room in use is about what *does* happen. They answer different questions, and the page shows both.

## The main formula

Give every small state $s$ a number of ways $g_s$ and a cost $E_s$. Cheap states with many ways are common:

$$p_s = \frac{g_s e^{-E_s}}{Z}, \qquad Z = \sum_s g_s e^{-E_s}$$

For a big state $A$, let $W_A$ be the sum of $g_s$ over its small states. Then the odds of $A$ against $B$ split exactly:

$$\log\frac{P_A}{P_B} = \log\frac{W_A}{W_B} + \text{pull}, \qquad \text{pull} = \log\frac{\langle e^{-E}\rangle_A}{\langle e^{-E}\rangle_B}$$

where the brackets mean the average over the ways inside a state. Odds are used, not chances, because $Z$ cancels. If the cost is the same everywhere, the pull is zero and only the ways are left.

## What can be known, and what cannot

**1. One table never separates ways from pull.** Take any table with shares $p_s$ and any positive count $g_s$. Set $E_s = -\log(p_s / g_s)$. Then the formula gives back $p_s$ exactly. Every count fits every table, so the table cannot choose between them. The count has to come from outside. ∎

This gives the one rule of the project: **no count, no cause.** Without a count the page says "not settled". It also says how many times the ways would have to grow to explain everything, which is $P_A / P_B$ itself, or the odds ratio when two periods are compared.

**2. Two settings of a dial do separate them.** Suppose the same system is seen at settings $b$ that multiply the cost, as one over temperature does. Against a reference state $0$,

$$\log\frac{p_s(b)}{p_0(b)} = \log\frac{g_s}{g_0} - b(E_s - E_0)$$

This is a straight line in $b$. Two settings give its slope (the cost) and its start (the ways). A third setting tests it. ∎

There is a blind spot. If the ways themselves drift as $\log g_s(b) = \log g_s + c_s b$, the line stays straight and the drift is read as cost. A sudden change can be caught. A steady one cannot.

**3. The usual regressions are special cases.** (Known.)

| Model | Count over the outcome | Energy |
|---|---|---|
| Least squares | Even | $(y - x'b)^2 / 2\sigma^2$, one valley, same width everywhere |
| Logit | Even over the two outcomes | $-y x'b$ |
| Poisson with an offset | $e^{y \cdot \text{offset}} / y!$ | $-y x'b$ |

So a regression is not wrong. It is the cheapest energy that can work, and it is right about the average whenever the average is a straight line, whatever the shape around it.

**4. Cutting finer changes nothing, if the ways are cut too.** Split state $s$ into pieces with ways that add up to $g_s$ and the same cost. Then $W_A$, $Z$ and every $P_A$ are unchanged, and so is the pull. If someone cuts the cells but forgets to cut the ways, the answer moves. ∎

**5. Changing only the totals leaves the pull alone, if pull is measured by odds ratios.** (Known.) Multiply the rows and columns of a table by any positive numbers. In every odds ratio $n_{11} n_{22} / (n_{12} n_{21})$ these numbers cancel. In "observed over expected", $n_{11} N / (n_{1\cdot} n_{\cdot 1})$, they do not. Two common measures of pull can therefore disagree about the same change. ∎

**6. Honest error bars for room with few rows.** Open. Entropy from few visits is biased, because unseen states are missed. The code uses the correction of Chao and Shen (2003). It has no proof here that its errors are right.

## Where a count can come from

| Source | Example |
|---|---|
| It is known | At-bats, floor area, people exposed |
| A dial | The same system at two temperatures |
| A baseline the user names | Another country or period |
| Nothing | "Not settled" |

Shuffling the columns against each other looks like a natural count, but it only answers "do these columns go together?". It gives every one-column state a pull of zero, whatever the cause. It is used for that one question and nothing else.

## How the system is built

The energy of a row is added up one column at a time:

$$E(x_1, \dots, x_J) = \sum_j \big[ c_j(x_j; x_1, \dots, x_{j-1}) + \log Z_j(x_1, \dots, x_{j-1}) \big]$$

Each $c_j$ has single terms, bends and pair terms in the earlier columns. Each $Z_j$ sums over one column only, so it is exact and the chances always add to one. The same energy answers every question, forwards or backwards, with cells missing or not.

- **Numbers start as a straight valley**, which is ordinary regression. Bends, uneven widths, extra valleys and pile-ups are added only when held-out rows ask for them.
- **Visits count more the more there are.** Where rows repeat, the chance is $(n_s + a p_s) / (N + a)$. Here $p_s$ comes from the energy, and $a$ is picked on held-out rows.
- **No equal chances are assumed**, not at the start and not as a goal. Shannon entropy does favour equal weights, so room is reported and never maximized.
- **Error bars** come from reweighting rows, groups or blocks of time. They are saved with the system, so the table can be deleted.
- **The order of the columns** matters a little with finite data. Test 10 measures how much.

## What is not new

- With a known count, the split is a Poisson regression with an offset.
- Cells with pair energies are a log-linear model, called an Ising or Potts model in physics.
- Observed over expected is called lift, or mutual information.
- Energy landscapes are built from data in neuroscience, and counting ways explains species patterns in ecology.
- Whether marriage sorting rose or only the totals changed is a live dispute between those same two measures.
- Comparing what happened with what many ways predict is close to bunching estimators in public finance.

What may be new is putting this in one object, built from an ordinary table with no settings to choose, that answers many questions and refuses to name a cause when the count is missing. The tests are there to find out whether that is worth anything.

## What it cannot do

**Seeing is not doing.** An energy built from a table describes what goes together. It does not say what would happen if someone stepped in and changed a column.
