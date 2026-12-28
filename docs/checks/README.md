# Checks

Small scripts that verify statements in the [research plan](../research-plan.md). They are not the estimator and not benchmarks.

| Script | What it checks | Output |
|---|---|---|
| `objective_checks.py` | The equal-weight pulls, capacity formulas, worst-case bias, the form of the optimal weights, the Epanechnikov case, energy-shell frequencies, the equal-visits test under dependence | Pass or fail for each identity |
| `energy_ladder.py` | Error of a kernel, a true energy, a wrong energy, and both corrected by data | `energy_ladder.csv` and the README figure |
| `energy_limits.py` | A least-squares control, a rough false energy with held-out choice, and prediction outside the data | `energy_limits.csv` |

```bash
pip install -r docs/checks/requirements.txt
python docs/checks/objective_checks.py
```

Random seeds are fixed. The simulations use a plain Gaussian kernel with leave-one-out bandwidths, so they test the ideas behind the plan and not the proposed weights.

The simulations report integrated squared error of the estimated conditional CDF, averaged over query points and multiplied by 1,000. In `energy_limits.csv`, rows starting with `choice_` pick between the kernel and the guided estimate by leave-one-out error.

Compute times and tuning costs quoted in sections 8 and 9 of the plan come from throwaway prototypes that are not included. They will be replaced by measured budgets when the library exists.
