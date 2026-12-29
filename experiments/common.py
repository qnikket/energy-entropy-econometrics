"""Data access, competing methods and scoring shared by all levels."""
import hashlib
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

from eepm import EEPM  # noqa: E402

# SMOKE=1 destroys the link between inputs and outcomes in every dataset. All code was
# debugged in this mode, so no real result was seen before the predictions were committed.
SMOKE = os.environ.get("SMOKE") == "1"
CACHE = Path(os.environ.get("EEPM_DATA", HERE / "data"))
RESULTS = HERE / "results" / "smoke" if SMOKE else HERE / "results"

RAW = "https://raw.githubusercontent.com/"
RDATA = RAW + "vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/"
MIXTAPE = RAW + "scunning1975/mixtape/ca4279a87a6f0759f6b6f02841a53bdd68e27d3c/"
SOURCES = {
    "mnist.npz": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                  "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    "pressure.csv": (RDATA + "datasets/pressure.csv",
                  "5ef371dc3f05836aab2f46025c5cc7574a460afbc6d31d875d73194ac1f157b5"),
    "CPS1988.csv": (RDATA + "AER/CPS1988.csv",
                  "ef5ee9cbf3674f9cf242549517cf7801bffc5e98c1006055c9fdefebaf386251"),
    "Yamaguchi87.csv": (RDATA + "vcdExtra/Yamaguchi87.csv",
                  "5e23e7eb8320d15f452a9026d48ae3c653166c46d87253b79712f5416724fbab"),
    "sp500_1950_2018.csv": (RDATA + "openintro/sp500_1950_2018.csv",
                  "378e23e7bf9be617187bef953595756829099a841f58b202eca56e650659f788"),
    "Batting.RData": (RAW + "cran/Lahman/14.0-0/data/Batting.RData",
                  "e01f7f0c77a9a38c62cca3585fce9819c9ad9fa643a6a29f70087de02183dfdc"),
    "gpa1.csv": (RDATA + "wooldridge/gpa1.csv",
                  "f3c7c467bacafd100da39293ad15c55196c929759a15e37e5dbe8df6c52b05bf"),
    "hprice2.csv": (RDATA + "wooldridge/hprice2.csv",
                  "1af869fe66a67ad0d95dbbecf3ae524848b6d827a1c95ee748a3b7e00d5a2a2a"),
    "bwght.csv": (RDATA + "wooldridge/bwght.csv",
                  "5ea2599c8c7ec1152dc8d72f84069c205ac657f153b28fea6e3b98f9ab974270"),
    "mroz.csv": (RDATA + "wooldridge/mroz.csv",
                  "bcfc04b6a87746b185ed972f1149c459cc1af5a6ff44443ce5dd004eb8204a78"),
    "crime1.csv": (RDATA + "wooldridge/crime1.csv",
                  "f90eb0e8fa0b5fbd7c322f3c662863a1312dae90df85f1a8162bdb9fab8d6465"),
    "k401k.csv": (RDATA + "wooldridge/k401k.csv",
                  "620b7f78d158fffb0486ae134546350466a6fc46b7c14305f09ec96ba3f233ce"),
    "smoke.csv": (RDATA + "wooldridge/smoke.csv",
                  "683f7899c124e83f07d4e652af5c8d98054d959d14b14580d31145f48b3076ba"),
    "attend.csv": (RDATA + "wooldridge/attend.csv",
                  "3347ebdc1cddb3ceaaca22f8150c4cf0c53820fe185022eea97d4db97fba52c5"),
    "sleep75.csv": (RDATA + "wooldridge/sleep75.csv",
                  "883b53c589f1cc6971983b7b6defa76dc1df4acec641f3bda7317c09da5c118b"),
    "twoyear.csv": (RDATA + "wooldridge/twoyear.csv",
                  "db62766cbe58d940eb194ee054c62486a233b82cf2945ca267248448e4c9a4e8"),
    "geyser.csv": (RDATA + "MASS/geyser.csv",
                  "691381248e0418ccbfc23cc5093e71220313ddb7ffb70e817e27a6dfb900fbcc"),
    "forbes.csv": (RDATA + "MASS/forbes.csv",
                  "5e7b40d5b9dd96cd6cdaeb0ab9baf4d15037a0de31985c1d028b66b2e3ad0446"),
    "cars.csv": (RDATA + "datasets/cars.csv",
                  "08e75516e5fd1377db316a3ed790545c942dcf905c69f49d0c6f16873a4a6242"),
    "Puromycin.csv": (RDATA + "datasets/Puromycin.csv",
                  "389be46927d2217b13d48b5b9ec56374007a87ea607c8e6f004c17683c427c70"),
    "wage1.csv": (RDATA + "wooldridge/wage1.csv",
                  "3c60871a79f29417895a164ef7f9ef284065357b216e6b478aa71e2bfd86f38c"),
    "HousePrices.csv": (RDATA + "AER/HousePrices.csv",
                  "4c7f6df4c6264cf6f57ea6ec5157958c4033efe1f51b2855efb18e297274bfe3"),
    "BudgetItaly.csv": (RDATA + "Ecdat/BudgetItaly.csv",
                  "bb842be27d3366f31a24e3be104de56b228a77f3730e287e85fa077c32314b57"),
    "Weekly.csv": (RDATA + "ISLR/Weekly.csv",
                  "d6bb3279dbb8c8dcc90b0c2ca9a64ab29f8d383b2dc8cfb3d551333650d02ee6"),
    "gdp.csv": (RAW + "datasets/gdp/079bcf960f830accb133890ee90b33f6e9dba49f/data/gdp.csv",
                  "44a6bea0b15491552abbe08b502f007622e6be9e22fbb9122614cdee31a7074b"),
    "country-codes.csv": (
        RAW + "datasets/country-codes/bd4cd96cf4401ac5e3afe64f0b16d6b9e4c15b96/data/country-codes.csv",
                  "858015db5fcd0e48f0afcda3148a96eb9cd109530c2ff2bcd8cd295658d51b15"),
    "wti-daily.csv": (
        RAW + "datasets/oil-prices/b1858591a8334435753b62b47d3f45000c651628/data/wti-daily.csv",
                  "ed673088f577315da28ee0369ee14121778aeec8cd4802db9d40bacfbb5fa8a2"),
    "RND.tar.gz": ("https://codeload.github.com/cran/RND/tar.gz/f9287319b1b6c105c22b2f15ec0acd7e0268cc37",
                  "129221dafd501d0a010c387aec58341905bc34e00311d03417fe4bf603d73c5e"),
    "nsw_mixtape.dta": (MIXTAPE + "nsw_mixtape.dta",
                  "fc424cfc9d7861f4b95a6612f27c7e842671fea5a8612edcfe0273ee62e6f0a4"),
    "cps_mixtape.dta": (MIXTAPE + "cps_mixtape.dta",
                  "5cabe0546065d829f930c835526d2fc899df536ad49962eaf280cdf47177683f"),
}


def fetch(name):
    """Download once, verify the checksum, return the bytes."""
    url, digest = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if digest and found != digest:
        raise RuntimeError(f"{name}: checksum {found} does not match {digest}")
    return data


def table(name):
    raw = io.BytesIO(fetch(name))
    return pd.read_stata(raw) if name.endswith(".dta") else pd.read_csv(raw)


def rda(member):
    """One dataset out of the archived RND package."""
    import tempfile

    import pyreadr

    with tarfile.open(fileobj=io.BytesIO(fetch("RND.tar.gz"))) as tar:
        entry = next(m for m in tar.getmembers() if m.name.endswith(f"data/{member}.rda"))
        blob = tar.extractfile(entry).read()
    with tempfile.NamedTemporaryFile(suffix=".rda") as f:
        f.write(blob)
        f.flush()
        return next(iter(pyreadr.read_r(f.name).values()))


def shuffled(values, seed=0):
    """Outcomes as they are, or permuted in smoke mode."""
    values = np.array(values)
    return np.random.default_rng(seed).permutation(values) if SMOKE else values


# ---------------------------------------------------------------- local smoothers

@njit(cache=True)
def _smooth(X, Y, c, Q, own, width, linear):
    """Weighted average, or value at the query of a weighted straight-line fit.

    Weights are centred at the query. The one exception is a line at a query outside the range of
    the data: it is fitted around the nearest row and then extended. Otherwise all weight would
    fall on one row and the line would lose its slope. own[q] is a row to leave out, or -1.
    """
    n, p = X.shape
    centre = Q.copy()
    if linear:
        for q in range(len(Q)):
            d2, outside = np.zeros(n), False
            for j in range(p):
                lo, hi = np.inf, -np.inf
                for i in range(n):
                    if i != own[q]:
                        lo, hi = min(lo, X[i, j]), max(hi, X[i, j])
                    d2[i] += (X[i, j] - Q[q, j]) ** 2
                outside = outside or Q[q, j] < lo or Q[q, j] > hi
            if outside:
                if own[q] >= 0:
                    d2[own[q]] = np.inf
                centre[q] = X[np.argmin(d2)]
    k = Y.shape[1]
    out = np.empty((len(Q), k))
    m = p + 1 if linear else 1
    for q in range(len(Q)):
        d2 = np.zeros(n)
        for j in range(p):
            d2 += (X[:, j] - centre[q, j]) ** 2
        if own[q] >= 0:
            d2[own[q]] = np.inf
        w = c * np.exp(-0.5 * (d2 - d2.min()) / width**2)
        S, T = np.zeros((m, m)), np.zeros((m, k))
        z = np.ones(m)
        for i in range(n):
            if w[i] > 1e-14:
                for j in range(1, m):
                    z[j] = X[i, j - 1] - centre[q, j - 1]
                for a in range(m):
                    for b in range(m):
                        S[a, b] += w[i] * z[a] * z[b]
                    for b in range(k):
                        T[a, b] += w[i] * z[a] * Y[i, b]
        total = S[0, 0]
        for j in range(1, m):
            S[j, j] += 1e-6 * total * (width**2 + 1e-6)
        b = np.linalg.solve(S, T)
        out[q] = b[0]
        for j in range(1, m):
            out[q] += (Q[q, j - 1] - centre[q, j - 1]) * b[j]
    return out


WIDTHS = np.geomspace(0.05, 20, 25)


class Smoother:
    """Gaussian kernel average (linear=False) or local linear fit, one bandwidth, leave-one-out."""

    def __init__(self, linear, tune_on=1000, seed=0):
        self.linear, self.tune_on, self.seed = linear, tune_on, seed

    def fit(self, X, y, visits=None, use_visits=True):
        X = np.asarray(X, float)
        n = len(X)
        count = np.ones(n) if visits is None else np.asarray(visits, float)
        self.mean_ = np.average(X, axis=0, weights=count)
        sd = np.sqrt(np.average((X - self.mean_) ** 2, axis=0, weights=count))
        self.sd_ = np.where(sd > 0, sd, 1)
        self.X, self.Y = (X - self.mean_) / self.sd_, np.asarray(y, float).reshape(n, -1)
        self.c = count if use_visits else np.ones(n)
        rng = np.random.default_rng(self.seed)
        q = np.arange(n) if n <= self.tune_on else np.sort(rng.choice(n, self.tune_on, replace=False))
        vy = self.Y.var(axis=0) + 1e-300
        loss = [np.sum(self.c[q][:, None] * (self.Y[q] - _smooth(self.X, self.Y, self.c, self.X[q], q, h, self.linear)) ** 2 / vy)
                for h in WIDTHS]
        self.width_ = WIDTHS[int(np.argmin(loss))]
        return self

    def predict(self, Xq):
        Q = (np.asarray(Xq, float) - self.mean_) / self.sd_
        f = _smooth(self.X, self.Y, self.c, Q, -np.ones(len(Q), np.int64), self.width_, self.linear)
        return f[:, 0] if f.shape[1] == 1 else f


class OLS:
    def fit(self, X, y):
        X = np.asarray(X, float)
        self.b_ = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), np.asarray(y, float), rcond=None)[0]
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        return np.column_stack([np.ones(len(Xq)), Xq]) @ self.b_


class Mean:
    """Equal weight on every row."""

    def fit(self, X, y):
        self.m_ = np.mean(y, axis=0)
        return self

    def predict(self, Xq):
        return np.broadcast_to(self.m_, (len(Xq),) + np.shape(self.m_)).copy()


class Scaled:
    """Standardize inputs (and outputs) around a scikit-learn model."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        sd = X.std(axis=0)
        self.a_, self.b_ = X.mean(axis=0), np.where(sd > 0, sd, 1)
        self.c_, self.d_ = y.mean(axis=0), y.std(axis=0) + 1e-300
        self.model.fit((X - self.a_) / self.b_, (y - self.c_) / self.d_)
        return self

    def predict(self, Xq):
        return self.model.predict((np.asarray(Xq, float) - self.a_) / self.b_) * self.d_ + self.c_


def nearest():
    folds = KFold(5, shuffle=True, random_state=0)
    grid = {"n_neighbors": [1, 2, 3, 5, 8, 13, 20, 35, 60, 100]}
    return Scaled(GridSearchCV(KNeighborsRegressor(), grid, cv=folds, scoring="neg_mean_squared_error", error_score=-np.inf))


def gaussian_process(p):
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(p), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-6, 1e1))
    return Scaled(GaussianProcessRegressor(kernel, n_restarts_optimizer=1, random_state=0))


class Forest:
    def fit(self, X, y):
        best = None
        for leaf in (1, 5, 15, 50, 150):
            for share in (0.4, 1.0):
                f = RandomForestRegressor(300, min_samples_leaf=leaf, max_features=share, oob_score=True, random_state=0)
                f.fit(X, y)
                loss = np.mean((f.oob_prediction_ - y) ** 2)
                if best is None or loss < best[0]:
                    best = (loss, f)
        self.f_ = best[1]
        return self

    def predict(self, Xq):
        return self.f_.predict(Xq)


def boosting():
    grid = {"max_depth": [1, 2, 4], "n_estimators": [50, 150, 400]}
    model = GradientBoostingRegressor(learning_rate=0.05, subsample=0.7, random_state=0)
    return GridSearchCV(model, grid, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error")


# ---------------------------------------------------------------- scoring

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ratio_interval(a, b):
    """Geometric mean of a/b over independent repeats, with a paired 95% interval."""
    r = np.log(np.asarray(a, float)) - np.log(np.asarray(b, float))
    half = stats.t.ppf(0.975, len(r) - 1) * r.std(ddof=1) / np.sqrt(len(r))
    return tuple(np.exp([r.mean(), r.mean() - half, r.mean() + half]))


def cluster_ratio(sq_a, sq_b, cluster, draws=2000, seed=0):
    """RMSE ratio with a 95% bootstrap interval that resamples whole clusters."""
    ids, where = np.unique(cluster, return_inverse=True)
    A, B = np.bincount(where, sq_a), np.bincount(where, sq_b)
    pick = np.random.default_rng(seed).integers(0, len(ids), (draws, len(ids)))
    boot = np.sqrt(A[pick].sum(1) / B[pick].sum(1))
    return float(np.sqrt(A.sum() / B.sum())), *np.quantile(boot, [0.025, 0.975])


def excess_ratio(a, b, draws=2000, seed=0):
    """Root of the ratio of mean excess losses, with a bootstrap interval over repeats.

    The repeats split the same people again and again, so the interval describes how much the
    answer depends on the split. It is not a confidence interval for a new population.

    Excess losses can be slightly negative in one repeat, so ratios are taken after averaging.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pick = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    root = lambda x, y: np.sqrt(np.maximum(x, 0) / np.maximum(y, 1e-12))  # noqa: E731
    boot = root(a[pick].mean(1), b[pick].mean(1))
    return float(root(a.mean(), b.mean())), *np.quantile(boot, [0.025, 0.975])


VERDICTS = []


def check(code, text, passed, evidence):
    """Record whether a prediction from PREDICTIONS.md held."""
    VERDICTS.append({"prediction": code, "held": "yes" if passed else "no", "statement": text, "evidence": evidence})
    print(f"{code} {'HELD  ' if passed else 'FAILED'} {text} [{evidence}]")


def save(level, frame):
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f"{level}.csv", index=False, float_format="%.5g")
    pd.DataFrame(VERDICTS).to_csv(RESULTS / f"{level}_verdicts.csv", index=False)


def eepm(**kw):
    return EEPM(**{"tune_on": 500, **kw})
