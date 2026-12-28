"""Numerical checks of the mathematics quoted in docs/research-plan.md.

These scripts verify statements in the plan. They are not the estimator.
Run:  python docs/checks/objective_checks.py      (a few seconds)
"""
import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.stats import chi2

rng = np.random.default_rng(20261228)


def random_weights(n):
    return rng.dirichlet(np.ones(n))


def check(name, error, tol):
    ok = error <= tol
    print(f"  [{'ok' if ok else 'FAILED'}] {name}: error {error:.1e}")
    if not ok:
        raise SystemExit(1)


def equal_weight_pull():
    """Section 3: both spreading terms of the original objective pull to 1/n."""
    print("Equal-weight pull")
    n = 40
    u = np.full(n, 1 / n)
    w = random_weights(n)
    check("sum w^2 = |w - 1/n|^2 + 1/n", abs(w @ w - ((w - u) @ (w - u) + 1 / n)), 1e-12)
    kl = np.sum(w * np.log(w / u))
    entropy = -np.sum(w * np.log(w))
    check("KL(w | uniform) = log n - H(w)", abs(kl - (np.log(n) - entropy)), 1e-12)
    e = rng.normal(size=n)
    e -= e.mean()
    v = u * (1 + 1e-3 * e / np.abs(e).max())
    ratio = np.sum(v * np.log(v / u)) / (n / 2 * ((v - u) @ (v - u)))
    check("near 1/n the two terms agree to second order", abs(ratio - 1), 1e-2)


def capacity_formulas():
    """Section 4.2: closed forms for the most weight one observation can carry."""
    print("Capacity")
    budget_err = hull_err = 0.0
    for _ in range(30):
        n = 12
        X = rng.normal(size=(n, 2))
        x = 0.3 * rng.normal(size=2)
        d = ((X - x) ** 2).sum(1)
        tau = d.min() + rng.uniform(0.05, 3)
        for i in range(n):
            c = np.zeros(n)
            c[i] = -1
            lp = linprog(c, A_ub=d[None], b_ub=[tau], A_eq=np.ones((1, n)), b_eq=[1])
            formula = 1.0 if d[i] <= tau else (tau - d.min()) / (d[i] - d.min())
            budget_err = max(budget_err, abs(-lp.fun - formula))

            lp = linprog(c, A_eq=np.vstack([np.ones(n), (X - x).T]), b_eq=[1, 0, 0])
            if lp.status != 0:
                continue  # x outside the convex hull: exact balance is infeasible
            # furthest t with x - t (X_i - x) still inside the hull of the other points
            others = np.delete(X, i, axis=0)
            c2 = np.zeros(n)
            c2[-1] = -1
            A = np.vstack([np.r_[np.ones(n - 1), 0], np.c_[others.T, X[i] - x]])
            ray = linprog(c2, A_eq=A, b_eq=[1, *x])
            t = -ray.fun
            hull_err = max(hull_err, abs(-lp.fun - t / (1 + t)))
    check("mismatch-budget capacity matches the linear program", budget_err, 1e-8)
    check("exact-balance capacity t/(1+t) matches the linear program", hull_err, 1e-8)


def worst_case_and_solution():
    """Section 4.3: exact worst-case bias and the form of the optimal weights."""
    print("Worst-case bias and solution form")
    n, p, G, M = 30, 3, 1.3, 0.8
    X = rng.normal(size=(n, p))
    x = np.full(p, 0.4)
    A = X - x
    delta = M / 2 * (A**2).sum(1)
    w = random_weights(n)
    b = A.T @ w
    g = G * b / np.linalg.norm(b)
    f_minus_fx = A @ g + delta
    check("bias bound is attained by a function in the class",
          abs(w @ f_minus_fx - (G * np.linalg.norm(b) + w @ delta)), 1e-12)

    # x outside the data so the remaining imbalance has a direction
    x = np.full(p, 1.5)
    A = X - x
    delta = M / 2 * (A**2).sum(1)
    noise = rng.uniform(20, 80, n)  # large enough that many observations share weight
    visits = rng.integers(1, 6, n).astype(float)
    v = cp.Variable(n, nonneg=True)
    B = G * cp.norm(A.T @ v) + delta @ v
    objective = cp.square(B) + cp.sum(cp.multiply(noise / visits, cp.square(v)))
    cp.Problem(cp.Minimize(objective), [cp.sum(v) == 1]).solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    w = v.value
    b = A.T @ w
    bias = G * np.linalg.norm(b) + w @ delta
    s = G * A @ (b / np.linalg.norm(b)) + delta
    active = w > 1e-6
    imbalance = np.linalg.norm(b)
    if active.sum() < 5 or active.all() or imbalance < 1e-3:
        raise SystemExit("  design is degenerate: this check would be trivial")
    kappa = np.median((w * noise / visits + bias * s)[active])
    formula = visits / noise * np.maximum(kappa - bias * s, 0)
    print(f"  {active.sum()} of {n} observations carry weight, imbalance {imbalance:.2f}")
    check("optimal weights = evidence x room left", np.abs(w - formula).max(), 1e-5)
    mse = bias**2 + np.sum(noise / visits * w**2)
    check("cutoff kappa equals the minimized worst-case error", abs(kappa - mse) / mse, 1e-4)

    shift = G * (b / np.linalg.norm(b)) / M
    h2 = 2 * kappa / (bias * M) + shift @ shift
    parabola = visits / noise * bias * M / 2 * np.maximum(h2 - ((A + shift) ** 2).sum(1), 0)
    check("squared distance gives a shifted Epanechnikov kernel", np.abs(w - parabola).max(), 1e-5)

    evidence = visits / noise
    m = evidence / evidence.sum()
    chi2_form = (1 + np.sum((w - m) ** 2 / m)) / evidence.sum()
    check("variance term is a pull toward evidence shares",
          abs(np.sum(w**2 / evidence) - chi2_form) / chi2_form, 1e-6)


def physics_counterexamples():
    """Sections 2 and 6A: energy alone does not fix observed frequencies."""
    print("Physics counterexamples")
    # isolated system, V = q^2/2, total energy 1: weight on q after f momenta are averaged out
    for f in (1, 2, 3, 6):
        z = rng.normal(size=(400_000, f + 1))
        root = np.abs(z[:, 0]) / np.sqrt((z**2).sum(1))
        low, high = np.mean(root < 0.1) / 0.1, np.mean((root > 0.8) & (root < 0.9)) / 0.1
        print(f"  {f} momenta: frequency at high potential / low potential = {high / low:.2f}")
    t = np.linspace(0, 2000, 1_000_001)
    q = np.cos(t)
    h, edges = np.histogram(np.abs(q), bins=5, range=(0, 1), density=True)
    print("  oscillator: potential", np.round(((edges[1:] + edges[:-1]) / 2) ** 2 / 2, 3))
    print("              frequency", np.round(h, 3), "(rises with potential energy)")
    for ratio, label in ((2.0, "2"), (np.sqrt(2), "sqrt(2)")):
        H, _, _ = np.histogram2d(np.cos(t), np.cos(ratio * t), bins=30)
        print(f"  frequency ratio {label}: {100 * (H > 0).mean():.0f}% of cells ever visited")


def equal_visit_test_size(reps=2000, K=6, N=600):
    """Section 5, T2: the textbook test misfires when visits are dependent."""
    print("Equal-visits test, true long-run law uniform, nominal level 5%")
    for rho in (0.0, 0.5, 0.9):
        rejections = 0
        for _ in range(reps):
            fresh = rng.random(N) >= rho
            fresh[0] = True
            source = np.maximum.accumulate(np.where(fresh, np.arange(N), 0))
            states = rng.integers(0, K, N)[source]
            c = np.bincount(states, minlength=K)
            c = c[c > 0]
            rejections += 2 * np.sum(c * np.log(c * K / N)) > chi2.ppf(0.95, K - 1)
        print(f"  persistence {rho}: rejects {100 * rejections / reps:.0f}% of the time")


if __name__ == "__main__":
    equal_weight_pull()
    capacity_formulas()
    worst_case_and_solution()
    physics_counterexamples()
    equal_visit_test_size()
    print("All checks passed.")
