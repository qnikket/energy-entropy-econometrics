"""Level 1. Handwritten digits: which digit is this image?

Knowledge tested: a digit moved or tilted slightly is still the same digit.
Wrong knowledge: a digit turned by a quarter turn or mirrored is still the same digit.
"""
from common import SMOKE, check, fetch, io, np, pd, ratio_interval, save

import multiprocessing as mp

from scipy.ndimage import affine_transform, gaussian_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from eepm import mismatch_only

REPEATS, TEST = (2, 200) if SMOKE else (8, 1000)
SIZES = (50, 200) if SMOKE else (50, 200, 1000)
SMALL = [(r, dx, dy) for r in (-15, 0, 15) for dx in (-2, 0, 2) for dy in (-2, 0, 2)]
TUNE = [(0, 0, 0), (-15, -2, 2), (15, 2, -2), (0, 2, 2), (0, -2, -2)]  # a few of SMALL, used only to tune
FULL = [(r, dx, dy) for r in (-15, 0, 15) for dx in range(-2, 3) for dy in range(-2, 3)]


def move(images, angle, dx, dy):
    """Rotate by angle (degrees) about the centre, then shift by whole pixels."""
    if angle == 0:
        return np.roll(images, (dy, dx), axis=(1, 2)) if (dx or dy) else images
    a = np.deg2rad(angle)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    centre = np.array([0, 13.5, 13.5])
    offset = centre - R @ (centre + [0, dy, dx])
    return affine_transform(images, R, offset, order=1)


def squared(A, B):
    A, B = A.reshape(len(A), -1), B.reshape(len(B), -1)
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)


def symmetric(images):
    return [np.rot90(z, k, axes=(1, 2)) for z in (images, images[:, :, ::-1]) for k in range(4)]


def vote(W, y):
    return W @ np.eye(10)[y]


def gibbs(D, temperature):
    E = (D - D.min(axis=1, keepdims=True)) / temperature
    W = np.exp(-E)
    return W / W.sum(axis=1, keepdims=True)


def logloss(P, y):
    P = 0.99 * P + 0.001
    return -np.mean(np.log(P[np.arange(len(y)), y] / P.sum(1)))


def error(P, y):
    return float(np.mean(P.argmax(1) != y))


def tuned(kind, D, Dq, y, yq):
    """Leave-one-out choice of one strength, then the test error."""
    L = D + np.diag(np.full(len(D), np.inf if kind != "eepm" else 1e6))
    unit = np.median(np.partition(L, 1, axis=1)[:, 1])
    if kind == "knn":
        order, oq = np.argsort(L, axis=1), np.argsort(Dq, axis=1)
        ks = [k for k in (1, 3, 5, 9, 15) if k < len(D) // 2]
        best = min(ks, key=lambda k: error(np.eye(10)[y[order[:, :k]]].sum(1) + 1e-6 * np.eye(10)[y[order[:, 0]]], y))
        return error(np.eye(10)[yq_labels(y, oq, best)].sum(1) + 1e-6 * np.eye(10)[y[oq[:, 0]]], yq)
    grid = np.geomspace(0.01, 1, 13) if kind == "gibbs" else np.geomspace(0.03, 100, 13)
    weights = (lambda Z, g: gibbs(Z, g * unit)) if kind == "gibbs" else (lambda Z, g: mismatch_only(Z, g / unit))
    best = min(grid, key=lambda g: logloss(vote(weights(L, g), y), y))
    return error(vote(weights(Dq, best), y), yq)


def yq_labels(y, order, k):
    return y[order[:, :k]]


def multiscale(X, Xq, y, yq):
    """Energy summed over three levels of blur, shares chosen by leave-one-out."""
    blur = [lambda Z, s=s: gaussian_filter(Z, (0, s, s)) if s else Z for s in (0, 1.0, 2.0)]
    own = [squared(b(X), b(X)) for b in blur]
    out = [squared(b(Xq), b(X)) for b in blur]
    unit = [np.median(D) for D in own]
    best = None
    for a in range(5):
        for b in range(5 - a):
            share = np.array([a, b, 4 - a - b]) / 4
            D = sum(s * d / u for s, d, u in zip(share, own, unit))
            L = D + np.diag(np.full(len(D), np.inf))
            near = np.median(L.min(axis=1))
            loss = min(logloss(vote(gibbs(L, g * near), y), y) for g in (0.03, 0.1, 0.3))
            if best is None or loss < best[0]:
                best = (loss, share)
    mix = lambda Ds: sum(s * d / u for s, d, u in zip(best[1], Ds, unit))  # noqa: E731
    return tuned("gibbs", mix(own), mix(out), y, yq)


def svm(X, y, copies):
    """Kernel SVM. If moved copies are given, tuning also adds copies, to the training folds only."""
    n, unit = len(X), 1 / (784 * X.var())
    some = TUNE if copies else TUNE[:1]
    grid = [(C, g * unit) for g in (0.25, 0.5, 1, 2, 4) for C in (3, 10)]
    folds = min(3, np.bincount(y, minlength=10)[np.unique(y)].min())
    best = (10, unit)
    if folds >= 2:
        D = squared(np.concatenate([move(X, *t) for t in some]), np.concatenate([move(X, *t) for t in some]))
        parts = list(StratifiedKFold(folds, shuffle=True, random_state=0).split(X, y))

        def wrong(setting):
            C, g = setting
            K, bad = np.exp(-g * D), 0
            for a, b in parts:
                rows = np.concatenate([a + n * k for k in range(len(some))])
                fit = SVC(C=C, kernel="precomputed").fit(K[np.ix_(rows, rows)], np.tile(y[a], len(some)))
                bad += np.sum(fit.predict(K[np.ix_(b, rows)]) != y[b])  # rows 0 to n - 1 are the originals
            return bad
        best = min(grid, key=wrong)
    big = np.concatenate([move(X, *t) for t in copies]) if copies else X
    return SVC(C=best[0], gamma=best[1], cache_size=1000).fit(big.reshape(len(big), -1), np.tile(y, max(len(copies), 1)))


def one(repeat):
    with np.load(io.BytesIO(fetch("mnist.npz")), allow_pickle=False) as f:
        X, y, Xt, yt = (f[k] for k in ("x_train", "y_train", "x_test", "y_test"))
    if SMOKE:
        y, yt = (np.random.default_rng(0).permutation(v) for v in (y, yt))
    order = np.random.default_rng(100).permutation(len(X))
    block = order[repeat * 1000:(repeat + 1) * 1000]            # disjoint training sets
    take = np.random.default_rng(200).permutation(len(Xt))[repeat * TEST:(repeat + 1) * TEST]
    Xt, yt = Xt[take].astype(np.float32) / 255, yt[take].astype(int)
    rng = np.random.default_rng(300 + repeat)
    moved = np.stack([move(z[None], rng.uniform(-15, 15), int(rng.choice([-2, 2])), int(rng.choice([-2, 2])))[0] for z in Xt])
    rows = []
    for n in SIZES:
        A, a = X[block[:n]].astype(np.float32) / 255, y[block[:n]].astype(int)
        raw = squared(A, A)
        soft = np.min([squared(A, move(A, *t)) for t in FULL], axis=0)
        turned = np.min([squared(A, z) for z in symmetric(A)], axis=0)
        machines = {"SVM": svm(A, a, []), "SVM, moved copies added": svm(A, a, SMALL),
                    "Random forest": RandomForestClassifier(500, random_state=0).fit(A.reshape(n, -1), a)}
        for place, Q in (("upright", Xt), ("moved", moved)):
            rq = squared(Q, A)
            sq = np.min([squared(Q, move(A, *t)) for t in FULL], axis=0)
            tq = np.min([squared(Q, z) for z in symmetric(A)], axis=0)
            out = {
                "Equal weights on all": error(np.tile(np.bincount(a, minlength=10), (len(Q), 1)), yt),
                "Nearest neighbours": tuned("knn", raw, rq, a, yt),
                "Pixel energy, Gibbs weights": tuned("gibbs", raw, rq, a, yt),
                "Pixel energy, EEPM weights": tuned("eepm", raw, rq, a, yt),
                "Multiscale pixel energy": multiscale(A, Q, a, yt),
                "Deformation energy, Gibbs weights": tuned("gibbs", soft, sq, a, yt),
                "Deformation energy, EEPM weights": tuned("eepm", soft, sq, a, yt),
                "Wrong energy (turned or mirrored)": tuned("gibbs", turned, tq, a, yt),
                **{k: float(np.mean(m.predict(Q.reshape(len(Q), -1)) != yt)) for k, m in machines.items()},
            }
            rows += [dict(repeat=repeat, n=n, images=place, method=k, error=v) for k, v in out.items()]
    return rows


def main():
    with mp.get_context("spawn").Pool(4) as pool:
        frame = pd.DataFrame(sum(pool.map(one, range(REPEATS), chunksize=1), []))
    save("level1_digits", frame)
    print((100 * frame.pivot_table(index="method", columns=["images", "n"], values="error")).round(1).to_string())
    n = max(SIZES)
    get = lambda m, where="upright": frame[(frame.method == m) & (frame.images == where) & (frame.n == n)].error.values + 1e-9  # noqa: E731
    pixel, soft = "Pixel energy, Gibbs weights", "Deformation energy, Gibbs weights"

    def say(code, text, a, b, rule, where="upright"):
        r = ratio_interval(get(a, where), get(b, where))
        check(code, text, rule(r), f"error ratio {r[0]:.2f}, 95% interval {r[1]:.2f} to {r[2]:.2f}")

    say("1a", "Renaming pixel distance an energy changes nothing (within 5% of nearest neighbours)",
        pixel, "Nearest neighbours", lambda r: 0.95 <= r[0] <= 1.05)
    say("1b", "Optimized weights tie Gibbs weights on the same energy (within 5%)",
        "Pixel energy, EEPM weights", pixel, lambda r: 0.95 <= r[0] <= 1.05)
    say("1c", "Without knowledge, the numeric SVM beats the pixel energy by at least 20%",
        "SVM", pixel, lambda r: r[2] < 1 and r[0] <= 0.8)
    say("1d", "The deformation energy cuts error by at least 25% against the pixel energy",
        soft, pixel, lambda r: r[2] < 1 and r[0] <= 0.75)
    say("1e", "An SVM given the same knowledge does at least as well (no more than 5% worse)",
        "SVM, moved copies added", soft, lambda r: r[0] <= 1.05)
    say("1f", "Wrong knowledge hurts by at least 10%",
        "Wrong energy (turned or mirrored)", pixel, lambda r: r[1] > 1 and r[0] >= 1.1)
    say("1g", "On moved digits the deformation energy makes less than half the errors of the pixel energy",
        soft, pixel, lambda r: r[2] < 1 and r[0] < 0.5, where="moved")
    save("level1_digits", frame)


if __name__ == "__main__":
    main()
