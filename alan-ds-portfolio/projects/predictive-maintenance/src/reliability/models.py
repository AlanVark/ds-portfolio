"""Numpy models: L2 logistic regression (IRLS), ridge, histogram gradient boosting, baselines."""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def sigmoid(z):
    """Numerically stable logistic function."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _standardise_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    return mu, np.where(sd > 0, sd, 1.0)


class LogisticIRLS:
    """L2-penalised logistic regression fit by iteratively re-weighted least squares (Newton).

    Features are standardised internally; the intercept is not penalised. `l2` is the penalty on the
    sum of squared standardised coefficients (lambda / 2 * ||w||^2 in the log-likelihood).
    """

    def __init__(self, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-8):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol
        self.coef_: np.ndarray | None = None
        self.n_iter_ = 0

    def fit(self, X, y, sample_weight=None) -> LogisticIRLS:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.mu_, self.sd_ = _standardise_fit(X)
        Z = np.column_stack([np.ones(len(X)), (X - self.mu_) / self.sd_])
        pen = np.full(Z.shape[1], self.l2)
        pen[0] = 0.0
        w = np.zeros(Z.shape[1])
        p0 = np.clip(np.average(y, weights=sw), 1e-6, 1 - 1e-6)
        w[0] = np.log(p0 / (1 - p0))
        for it in range(self.max_iter):
            p = sigmoid(Z @ w)
            h = sw * p * (1 - p)
            grad = Z.T @ (sw * (y - p)) - pen * w
            hess = (Z * h[:, None]).T @ Z + np.diag(pen) + 1e-10 * np.eye(len(w))
            step = np.linalg.solve(hess, grad)
            w = w + step
            self.n_iter_ = it + 1
            if np.max(np.abs(step)) < self.tol:
                break
        self.coef_ = w
        return self

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        return self.coef_[0] + ((X - self.mu_) / self.sd_) @ self.coef_[1:]

    def predict_proba(self, X) -> np.ndarray:
        """P(y = 1 | x)."""
        return sigmoid(self.decision_function(X))

    def original_scale_coef(self) -> tuple[float, np.ndarray]:
        """(intercept, coefficients) on the unstandardised feature scale."""
        b = self.coef_[1:] / self.sd_
        return float(self.coef_[0] - np.sum(b * self.mu_)), b

    def to_dict(self) -> dict:
        return {"kind": "logistic", "l2": self.l2, "coef": self.coef_.tolist(), "mu": self.mu_.tolist(),
                "sd": self.sd_.tolist()}


class RidgeRegression:
    """Closed-form ridge on standardised features; unpenalised intercept."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y) -> RidgeRegression:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu_, self.sd_ = _standardise_fit(X)
        Z = (X - self.mu_) / self.sd_
        self.intercept_ = float(y.mean())
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.coef_ = np.linalg.solve(A, Z.T @ (y - self.intercept_))
        return self

    def predict(self, X) -> np.ndarray:
        return self.intercept_ + ((np.asarray(X, float) - self.mu_) / self.sd_) @ self.coef_


def _gbm_bin_edges(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    edges = []
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for j in range(X.shape[1]):
        e = np.unique(np.quantile(X[:, j], qs))
        edges.append(e)
    return edges


def _gbm_apply_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    B = np.empty(X.shape, dtype=np.int32)
    for j, e in enumerate(edges):
        B[:, j] = np.searchsorted(e, X[:, j], side="right")
    return B


class HistGBM:
    """Histogram gradient-boosted trees (level-wise, second-order, L2-regularised leaves).

    loss = "logistic" (binary classification, raw score = log-odds) or "squared" (regression).
    Split gain = GL^2/(HL+l2) + GR^2/(HR+l2) - G^2/(H+l2); leaf value = -G/(H+l2) * learning_rate.
    """

    def __init__(self, loss: str = "logistic", n_trees: int = 200, lr: float = 0.05, max_depth: int = 3,
                 min_leaf: int = 20, l2: float = 1.0, n_bins: int = 64):
        if loss not in ("logistic", "squared"):
            raise ValueError("loss must be 'logistic' or 'squared'")
        self.loss, self.n_trees, self.lr, self.max_depth = loss, n_trees, lr, max_depth
        self.min_leaf, self.l2, self.n_bins = min_leaf, l2, n_bins
        self.trees: list[dict] = []

    def _grad(self, F: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.loss == "logistic":
            p = sigmoid(F)
            return p - y, np.maximum(p * (1 - p), 1e-6)
        return F - y, np.ones_like(y)

    def _build(self, Bn: np.ndarray, g: np.ndarray, h: np.ndarray) -> dict:
        n, F = Bn.shape
        nb = self.n_bins
        feat, thr, left, right, val = [-1], [0], [-1], [-1], [0.0]
        node_of = np.zeros(n, dtype=np.int64)
        active = [0]
        offs = (np.arange(F) * nb)[None, :]
        for _depth in range(self.max_depth):
            if not active:
                break
            loc = -np.ones(len(feat), dtype=np.int64)
            loc[active] = np.arange(len(active))
            rows = np.flatnonzero(loc[node_of] >= 0)
            if rows.size == 0:
                break
            na = len(active)
            key = (loc[node_of[rows]][:, None] * (F * nb) + offs + Bn[rows]).ravel()
            size = na * F * nb
            Gh = np.bincount(key, np.repeat(g[rows], F), size).reshape(na, F, nb)
            Hh = np.bincount(key, np.repeat(h[rows], F), size).reshape(na, F, nb)
            Ch = np.bincount(key, None, size).reshape(na, F, nb)
            GL, HL, CL = Gh.cumsum(2), Hh.cumsum(2), Ch.cumsum(2)
            G, H, C = GL[:, :, -1:], HL[:, :, -1:], CL[:, :, -1:]
            GR, HR, CR = G - GL, H - HL, C - CL
            gain = GL ** 2 / (HL + self.l2) + GR ** 2 / (HR + self.l2) - G ** 2 / (H + self.l2)
            gain = np.where((CL >= self.min_leaf) & (CR >= self.min_leaf), gain, -np.inf)
            new_active = []
            for i, node in enumerate(active):
                flat = int(np.argmax(gain[i]))
                best = gain[i].ravel()[flat]
                if not np.isfinite(best) or best <= 1e-12:
                    continue
                f, b = divmod(flat, nb)
                lid, rid = len(feat), len(feat) + 1
                feat[node], thr[node], left[node], right[node] = f, b, lid, rid
                for _ in range(2):
                    feat.append(-1)
                    thr.append(0)
                    left.append(-1)
                    right.append(-1)
                    val.append(0.0)
                in_node = rows[node_of[rows] == node]
                go_left = Bn[in_node, f] <= b
                node_of[in_node[go_left]] = lid
                node_of[in_node[~go_left]] = rid
                new_active += [lid, rid]
            active = new_active
        Gs = np.bincount(node_of, g, len(feat))
        Hs = np.bincount(node_of, h, len(feat))
        values = np.where(np.array(feat) < 0, -Gs / (Hs + self.l2) * self.lr, 0.0)
        return {"feature": np.array(feat), "thr": np.array(thr), "left": np.array(left),
                "right": np.array(right), "value": values}

    def fit(self, X, y) -> HistGBM:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.edges_ = _gbm_bin_edges(X, self.n_bins)
        Bn = _gbm_apply_bins(X, self.edges_)
        if self.loss == "logistic":
            p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            self.init_ = float(np.log(p / (1 - p)))
        else:
            self.init_ = float(y.mean())
        Fx = np.full(len(y), self.init_)
        self.trees = []
        for _ in range(self.n_trees):
            g, h = self._grad(Fx, y)
            tree = self._build(Bn, g, h)
            self.trees.append(tree)
            Fx = Fx + _gbm_tree_predict(tree, Bn, self.max_depth)
        return self

    def raw_predict(self, X) -> np.ndarray:
        Bn = _gbm_apply_bins(np.asarray(X, float), self.edges_)
        out = np.full(len(Bn), self.init_)
        for t in self.trees:
            out += _gbm_tree_predict(t, Bn, self.max_depth)
        return out

    def predict_proba(self, X) -> np.ndarray:
        """P(y = 1 | x) for the logistic loss."""
        return sigmoid(self.raw_predict(X))

    def predict(self, X) -> np.ndarray:
        r = self.raw_predict(X)
        return sigmoid(r) if self.loss == "logistic" else r

    def feature_gain_counts(self, n_features: int) -> np.ndarray:
        """How often each feature is used for a split (a crude importance measure)."""
        counts = np.zeros(n_features)
        for t in self.trees:
            f = t["feature"]
            np.add.at(counts, f[f >= 0], 1)
        return counts

    def to_dict(self) -> dict:
        return {"kind": "hist_gbm", "loss": self.loss, "init": self.init_, "max_depth": self.max_depth,
                "edges": [e.tolist() for e in self.edges_],
                "trees": [{k: v.tolist() for k, v in t.items()} for t in self.trees]}


def _gbm_tree_predict(tree: dict, Bn: np.ndarray, depth: int) -> np.ndarray:
    node = np.zeros(len(Bn), dtype=np.int64)
    rows = np.arange(len(Bn))
    for _ in range(depth):
        f = tree["feature"][node]
        internal = f >= 0
        if not internal.any():
            break
        go_left = Bn[rows, np.maximum(f, 0)] <= tree["thr"][node]
        node = np.where(internal, np.where(go_left, tree["left"][node], tree["right"][node]), node)
    return tree["value"][node]


def gbm_from_dict(d: dict) -> HistGBM:
    """Rebuild a fitted HistGBM from `to_dict()` output (JSON-safe model registry)."""
    m = HistGBM(loss=d["loss"], n_trees=len(d["trees"]), max_depth=d["max_depth"])
    m.init_ = float(d["init"])
    m.edges_ = [np.asarray(e, float) for e in d["edges"]]
    m.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]
    return m


class RuleBaseline:
    """Transparent maintenance rules: flag tool wear above a limit and power outside a band.

    Score = number of rules triggered + tool_wear / 1000 (tie-breaker for ranking under a budget).
    """

    def __init__(self, wear_limit: float, power_band: tuple[float, float], feature_names: list[str]):
        self.wear_limit, self.power_band = wear_limit, power_band
        self.names = list(feature_names)

    def fit(self, X=None, y=None) -> RuleBaseline:
        return self

    def score(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        wear = X[:, self.names.index("tool_wear_min")]
        power = X[:, self.names.index("power_w")]
        lo, hi = self.power_band
        return (wear > self.wear_limit).astype(float) + ((power < lo) | (power > hi)) + wear / 1000.0

    def flags(self, X) -> np.ndarray:
        return self.score(X) >= 1.0


def mean_life_baseline(train_units_life: np.ndarray, cycles: np.ndarray, cap: int) -> np.ndarray:
    """RUL baseline: mean training life minus current cycle, floored at 0 and capped like the target."""
    return np.clip(float(np.mean(train_units_life)) - np.asarray(cycles, float), 0, cap)
