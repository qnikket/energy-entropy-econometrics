# Energy–Entropy Econometrics

**When does knowing the energy of a system beat learning its patterns from data?**

[![License: MIT](https://img.shields.io/badge/license-MIT-257de0.svg)](LICENSE)
[![Status: first tests on real data](https://img.shields.io/badge/status-first_tests_on_real_data-f2a600.svg)](experiments/README.md#results)

A research project on pattern matching and statistical estimation built from energy, entropy and constraints. It aims to produce a methods paper and an estimator package for Python and Stata.

> **Status.** The theory and evaluation plan are written, and a prototype has been through a [first round of tests on real data](#first-tests-on-real-data). The package is not built yet, so there is nothing to install.

## The idea in one picture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/energy-ladder-dark.svg">
  <img alt="Two line charts of estimation error against sample size. When the energy is right, energy alone has far lower error than pattern matching at every sample size, and energy corrected by data sits between them. When the energy is wrong, energy alone stops improving near 44 while pattern matching keeps improving and overtakes it by 50 observations." src="docs/assets/energy-ladder-light.svg">
</picture>

Outcomes come from a system whose energy function is known. With the right energy, a one-parameter model beats a pattern matcher by a factor of ten or more. With the wrong one, more data stop helping.

The gap is widest where there are no data at all. The models below learned from the same 200 observations with $x$ between −1 and 1:

| Error when predicting at | Pattern matching | Energy with known form | Wrong energy |
|---|---:|---:|---:|
| Inside the observed range | 8.1 | **2.9** | 43.9 |
| $x=1.5$ | 53.2 | **2.3** | 58.4 |
| $x=2.5$ | 178.1 | **4.2** | 436.5 |

These are small checks with a plain kernel, not benchmark results. The advantage comes from what the energy knows. A numeric method given the same knowledge should do as well, and testing that is a central part of the project.

## First tests on real data

Five levels, from handwritten digits to a job-training experiment. The [33 predictions](experiments/PREDICTIONS.md) were committed before any real result was seen. 22 held and 11 failed, and [the failures are listed](experiments/README.md#predictions-that-failed).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/real-data-dark.svg">
  <img alt="Dot chart of eleven tests. Each dot is an error divided by the error of the best method without knowledge. Energy or entropy methods given true knowledge beat that method in seven tests and lose in four. Numeric methods given the same knowledge do better than the energy methods in seven and worse in four. Wrong knowledge is worse than the best method without knowledge in all eleven, by up to 22 times." src="docs/assets/real-data-light.svg">
</picture>

- **Knowledge can pay a lot.** Knowing the law cut the error on mercury vapour pressure beyond the data from 37 to 8%.
- **We saw no sign that energy, in the narrow form tested, adds to it.** Numeric methods given the same knowledge did better in seven of the eleven tests above and worse in four. Energy here was a fixed distance or a known formula. An energy *learned* over whole outcomes was tried only in option pricing, so that question is [still open](docs/research-plan.md#88-correction-what-energy-and-entropy-mean).
- **Wrong knowledge is risky.** It lost to the best method without knowledge in all eleven, sometimes by a factor of ten or more.
- **The optimized weights never clearly beat a good method, and sometimes lost.** Visit counts mattered far more: using them cut the error in average earnings by 25% for EEPM and 29% for local linear regression.
- **Equal weights did better than expected.** As a starting point for pricing options they beat past returns on both S&P 500 lists, which are two months apart, and lost slightly on crude oil.

This is a development round on small datasets, checked by separate AI reviewers and not yet by outside ones. [What was tested, what failed and why](experiments/README.md#results).

## What the project tests

1. **Value.** Correct outside knowledge, written as an energy, lowers error by an amount that can be ranked in advance.
2. **Source.** The gain comes from the knowledge, not from the energy form.
3. **Transfer.** The advantage is largest at conditions absent from the data.

Each has a result that would reject it, [set out before the benchmarks are run](docs/research-plan.md#85-what-would-count-against-the-project).

## How the estimator works

For each prediction, every observation gets a weight. Most methods choose a formula for those weights. Here they come from an optimization, and nothing starts out equally likely.

- **Mismatch.** How far could this observation's outcome be from the one we want?
- **Evidence.** How many times was it seen, and how noisy is it?
- **Weight.** Evidence times the room left after distortion. Observations that distort too much get exactly zero, and indistinguishable ones tie.

In the finished package, every reported number will say whether it follows from structure alone, from actual visit counts, or from an assumption.

On its own this weighting is a careful version of known methods, and the [plan says so](docs/research-plan.md#what-is-new). The contribution being pursued is what happens when a real energy, constraint or law of motion is added.

## Contents

| | |
|---|---|
| [`docs/research-plan.md`](docs/research-plan.md) | Thesis, estimator, theory with short proofs, experiments, references |
| [`experiments/`](experiments) | Tests on real data: predictions, prototype, results |
| [`docs/checks/`](docs/checks) | Scripts behind the simulated example above |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to challenge a claim or suggest an application |
| [`CITATION.cff`](CITATION.cff) | Citation details |

## Run the checks

Python 3.10 or later. All three finish in about a minute on four cores.

```bash
git clone https://github.com/qnikket/energy-entropy-econometrics
cd energy-entropy-econometrics
pip install -r docs/checks/requirements.txt

python docs/checks/objective_checks.py   # identities and formulas in the plan
python docs/checks/energy_ladder.py      # the figure above
python docs/checks/energy_limits.py      # prediction outside the data
```

The tests on real data have [their own instructions](experiments/README.md#run-it).

## Roadmap

- [x] Research design, falsifiable hypotheses, reproducible checks
- [x] Prototype and a first round on real data
- [ ] Foundations: full proofs and literature
- [ ] Estimator theory
- [ ] Python library
- [ ] Simulations and benchmarks under a frozen protocol
- [ ] Stata commands
- [ ] Public data applications
- [ ] Papers and replication package

## Author

**Aniket Singh**, PhD candidate in Finance, University of Utah

To cite this work, use **Cite this repository** in the sidebar or [`CITATION.cff`](CITATION.cff). Released under the [MIT License](LICENSE).
