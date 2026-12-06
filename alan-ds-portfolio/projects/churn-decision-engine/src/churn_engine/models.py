"""Churn models in numpy: recency baseline, L2 logistic regression (IRLS), random forest and histogram
gradient boosting. All models share `fit(X, y, w)`, `predict_proba(X)` (P(churn), uncalibrated when
class weights are used) and `to_payload()/from_payload()` for the json+npz registry (no pickle)."""
from __future__ import annotations

import numpy as np

from .config import ForestConfig, GBMConfig, LogisticConfig


def class_weights(y: np.ndarray, mode: str = "balanced") -> np.ndarray:
    """Per-row weights. 'balanced' gives each class half of the total weight."""
    y = np.asarray(y, dtype=float)
    if mode == "none":
        return np.ones_like(y)
    p = y.mean()
    if p <= 0 or p >= 1:
        return np.ones_like(y)
    return np.where(y == 1, 0.5 / p, 0.5 / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Log-odds with clipping."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class RecencyBaseline:
    """Rule baseline: rank by days since last purchase. `rule_days` gives the hard rule (churn if recency >
    rule_days); probabilities come from a one-feature logistic fit so it can be scored like the others."""

    name = "recency_baseline"

    def __init__(self, recency_col: int = 0, rule_days: float = 90.0, a: float = 0.0, b: float = 1.0):
        self.recency_col, self.rule_days, self.a, self.b = recency_col, rule_days, a, b

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> RecencyBaseline:
        r = np.asarray(X, float)[:, [self.recency_col]] / 365.0
        lr = LogisticIRLS(LogisticConfig(l2=0.0)).fit(r, y, w)
        self.a = float(lr.intercept - lr.coef[0] * lr.mean[0] / lr.scale[0])
        self.b = float(lr.coef[0] / lr.scale[0])
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        return self.a + self.b * np.asarray(X, float)[:, self.recency_col] / 365.0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_margin(X))

    def predict_rule(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float)[:, self.recency_col] > self.rule_days).astype(int)

    def to_payload(self) -> tuple[dict, dict]:
        return ({"kind": self.name, "recency_col": self.recency_col, "rule_days": self.rule_days,
                 "a": self.a, "b": self.b}, {})

    @classmethod
    def from_payload(cls, meta: dict, arrays: dict) -> RecencyBaseline:
        return cls(meta["recency_col"], meta["rule_days"], meta["a"], meta["b"])


class LogisticIRLS:
    """L2-penalised logistic regression fitted by iteratively reweighted least squares (Newton).

    Features are standardised internally; the intercept is not penalised."""

    name = "logistic_irls"

    def __init__(self, cfg: LogisticConfig | None = None):
        self.cfg = cfg or LogisticConfig()
        self.coef = np.zeros(0)
        self.intercept = 0.0
        self.mean = np.zeros(0)
        self.scale = np.ones(0)
        self.n_iter = 0
        self.converged = False

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.mean) / self.scale

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> LogisticIRLS:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self.mean = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - self.mean) ** 2, axis=0, weights=w))
        self.scale = np.where(sd > 1e-12, sd, 1.0)
        Z = np.column_stack([np.ones(len(X)), self._z(X)])
        pen = np.full(Z.shape[1], self.cfg.l2)
        pen[0] = 0.0
        beta = np.zeros(Z.shape[1])

        def objective(b_: np.ndarray) -> float:
            m = Z @ b_
            return float(np.sum(w * (y * m - np.logaddexp(0.0, m))) - 0.5 * np.sum(pen * b_ ** 2))

        cur = objective(beta)
        for it in range(self.cfg.max_iter):
            p = sigmoid(Z @ beta)
            s = w * p * (1 - p) + 1e-12
            grad = Z.T @ (w * (y - p)) - pen * beta
            H = (Z * s[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(Z.shape[1])
            step = np.linalg.solve(H, grad)
            t = 1.0
            while t > 1e-8 and objective(beta + t * step) < cur - 1e-12:
                t *= 0.5  # step halving: IRLS can overshoot under (quasi-)separation
            beta = beta + t * step
            cur = objective(beta)
            self.n_iter = it + 1
            if np.max(np.abs(t * step)) < self.cfg.tol ** 0.5:
                self.converged = True
                break
        self.intercept, self.coef = float(beta[0]), beta[1:].copy()
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + self._z(X) @ self.coef

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_margin(X))

    def to_payload(self) -> tuple[dict, dict]:
        return ({"kind": self.name, "intercept": self.intercept, "l2": self.cfg.l2,
                 "n_iter": self.n_iter, "converged": self.converged},
                {"coef": self.coef, "mean": self.mean, "scale": self.scale})

    @classmethod
    def from_payload(cls, meta: dict, arrays: dict) -> LogisticIRLS:
        m = cls(LogisticConfig(l2=meta["l2"]))
        m.intercept, m.coef = meta["intercept"], np.asarray(arrays["coef"], float)
        m.mean, m.scale = np.asarray(arrays["mean"], float), np.asarray(arrays["scale"], float)
        m.n_iter, m.converged = meta["n_iter"], meta["converged"]
        return m


# ----------------------------------------------------------------------------------------------- trees
class QuantileBinner:
    """Per-feature quantile bin edges; values map to small integers for histogram split finding."""

    def __init__(self, n_bins: int = 64, edges: list[np.ndarray] | None = None):
        self.n_bins = n_bins
        self.edges = edges or []

    def fit(self, X: np.ndarray) -> QuantileBinner:
        X = np.asarray(X, float)
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        out = np.empty(X.shape, dtype=np.int32)
        for j, e in enumerate(self.edges):
            out[:, j] = np.searchsorted(e, X[:, j], side="right")
        return out

    def pack(self) -> tuple[np.ndarray, np.ndarray]:
        lens = np.array([len(e) for e in self.edges], dtype=np.int64)
        flat = np.concatenate(self.edges) if self.edges else np.zeros(0)
        return flat, lens

    @classmethod
    def unpack(cls, n_bins: int, flat: np.ndarray, lens: np.ndarray) -> QuantileBinner:
        cuts = np.cumsum(np.r_[0, lens])
        return cls(n_bins, [np.asarray(flat[cuts[i]:cuts[i + 1]], float) for i in range(len(lens))])


def grow_hist_tree(Xb: np.ndarray, g: np.ndarray, h: np.ndarray, n_bins: int, max_depth: int,
                   min_leaf: int, l2: float, rng: np.random.Generator | None = None,
                   feat_frac: float = 1.0) -> dict:
    """Level-wise histogram tree maximising the Newton gain G^2/(H+l2). Leaf value = G/(H+l2).

    With g = w*y and h = w (l2=0) this is a weighted least-squares regression tree; with logistic
    gradients/hessians it is one gradient-boosting step. Returns flat node arrays."""
    n, F = Xb.shape
    feature, thr, left, right, value = [-1], [0], [-1], [-1], [0.0]
    node = np.zeros(n, dtype=np.int64)  # current node id per row; -1 = settled
    active = [0]
    nb = n_bins + 1
    fidx = np.arange(F, dtype=np.int64)
    for depth in range(max_depth + 1):
        rows = node >= 0
        if not active or not rows.any():
            break
        local = {nid: i for i, nid in enumerate(active)}
        lid = np.full(len(feature), -1, dtype=np.int64)
        for nid, i in local.items():
            lid[nid] = i
        r = np.flatnonzero(rows)
        li = lid[node[r]]
        A = len(active)
        G_node = np.bincount(li, weights=g[r], minlength=A)
        H_node = np.bincount(li, weights=h[r], minlength=A)
        C_node = np.bincount(li, minlength=A)
        for nid, i in local.items():
            value[nid] = float(G_node[i] / (H_node[i] + l2)) if H_node[i] + l2 > 0 else 0.0
        if depth == max_depth:
            break
        key = ((li[:, None] * F + fidx[None, :]) * nb + Xb[r]).ravel()
        size = A * F * nb
        Gh = np.bincount(key, weights=np.repeat(g[r], F), minlength=size).reshape(A, F, nb)
        Hh = np.bincount(key, weights=np.repeat(h[r], F), minlength=size).reshape(A, F, nb)
        Ch = np.bincount(key, minlength=size).reshape(A, F, nb)
        GL, HL, CL = Gh.cumsum(2)[:, :, :-1], Hh.cumsum(2)[:, :, :-1], Ch.cumsum(2)[:, :, :-1]
        GT, HT, CT = G_node[:, None, None], H_node[:, None, None], C_node[:, None, None]
        GR, HR, CR = GT - GL, HT - HL, CT - CL
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = GL ** 2 / (HL + l2) + GR ** 2 / (HR + l2) - GT ** 2 / (HT + l2)
        ok = (CL >= min_leaf) & (CR >= min_leaf) & (HL > 0) & (HR > 0)
        if feat_frac < 1.0 and rng is not None:
            k = max(1, int(round(feat_frac * F)))
            fmask = np.zeros((A, F), dtype=bool)
            for i in range(A):
                fmask[i, rng.choice(F, k, replace=False)] = True
            ok &= fmask[:, :, None]
        gain = np.where(ok & np.isfinite(gain), gain, -np.inf)
        flat = gain.reshape(A, -1)
        best = flat.argmax(1)
        best_gain = flat[np.arange(A), best]
        new_active = []
        split_feat = np.full(A, -1, dtype=np.int64)
        split_bin = np.zeros(A, dtype=np.int64)
        child_l = np.full(A, -1, dtype=np.int64)
        child_r = np.full(A, -1, dtype=np.int64)
        for nid, i in local.items():
            if not best_gain[i] > 1e-12:
                continue
            f, b = divmod(int(best[i]), nb - 1)
            feature[nid], thr[nid] = f, b
            lc, rc = len(feature), len(feature) + 1
            left[nid], right[nid] = lc, rc
            feature += [-1, -1]
            thr += [0, 0]
            left += [-1, -1]
            right += [-1, -1]
            value += [0.0, 0.0]
            split_feat[i], split_bin[i], child_l[i], child_r[i] = f, b, lc, rc
            new_active += [lc, rc]
        sf = split_feat[li]
        has = sf >= 0
        go_left = np.zeros(len(r), dtype=bool)
        go_left[has] = Xb[r[has], sf[has]] <= split_bin[li[has]]
        new_node = np.where(has, np.where(go_left, child_l[li], child_r[li]), -1)
        node[r] = new_node
        active = new_active
    return {"feature": np.array(feature, dtype=np.int64), "thr": np.array(thr, dtype=np.int64),
            "left": np.array(left, dtype=np.int64), "right": np.array(right, dtype=np.int64),
            "value": np.array(value, dtype=float)}


def predict_hist_tree(tree: dict, Xb: np.ndarray, max_depth: int) -> np.ndarray:
    """Route binned rows through one tree."""
    node = np.zeros(len(Xb), dtype=np.int64)
    rows = np.arange(len(Xb))
    for _ in range(max_depth + 1):
        f = tree["feature"][node]
        internal = f >= 0
        if not internal.any():
            break
        fi = np.where(internal, f, 0)
        go_left = Xb[rows, fi] <= tree["thr"][node]
        node = np.where(internal, np.where(go_left, tree["left"][node], tree["right"][node]), node)
    return tree["value"][node]


def _pack_trees(trees: list[dict]) -> dict:
    sizes = np.array([len(t["feature"]) for t in trees], dtype=np.int64)
    out = {"tree_sizes": sizes}
    for k in ("feature", "thr", "left", "right", "value"):
        out[f"tree_{k}"] = np.concatenate([t[k] for t in trees]) if trees else np.zeros(0)
    return out


def _unpack_trees(arrays: dict) -> list[dict]:
    cuts = np.cumsum(np.r_[0, arrays["tree_sizes"]])
    trees = []
    for i in range(len(arrays["tree_sizes"])):
        sl = slice(int(cuts[i]), int(cuts[i + 1]))
        t = {k: np.asarray(arrays[f"tree_{k}"][sl]) for k in ("feature", "thr", "left", "right")}
        t = {k: v.astype(np.int64) for k, v in t.items()}
        t["value"] = np.asarray(arrays["tree_value"][sl], float)
        trees.append(t)
    return trees


class RandomForestNP:
    """Random forest of histogram regression trees on the 0/1 label (= Gini-equivalent splits), with
    bootstrap rows, per-node feature subsampling and class weights. Output = mean leaf churn share."""

    name = "random_forest"

    def __init__(self, cfg: ForestConfig | None = None, seed: int = 0):
        self.cfg = cfg or ForestConfig()
        self.seed = seed
        self.binner = QuantileBinner(self.cfg.n_bins)
        self.trees: list[dict] = []

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> RandomForestNP:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        rng = np.random.default_rng(self.seed)
        self.binner = QuantileBinner(self.cfg.n_bins).fit(X)
        Xb = self.binner.transform(X)
        n = len(y)
        m = max(1, int(self.cfg.sample_frac * n))
        self.trees = []
        for _ in range(self.cfg.n_trees):
            idx = rng.integers(0, n, m)
            cnt = np.bincount(idx, minlength=n).astype(float)
            ww = w * cnt
            sel = cnt > 0
            t = grow_hist_tree(Xb[sel], (ww * y)[sel], ww[sel], self.cfg.n_bins, self.cfg.max_depth,
                               self.cfg.min_leaf, 0.0, rng, self.cfg.max_features)
            self.trees.append(t)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xb = self.binner.transform(X)
        p = np.mean([predict_hist_tree(t, Xb, self.cfg.max_depth) for t in self.trees], axis=0)
        return np.clip(p, 0.0, 1.0)

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        return logit(self.predict_proba(X), 1e-4)

    def to_payload(self) -> tuple[dict, dict]:
        flat, lens = self.binner.pack()
        return ({"kind": self.name, "config": self.cfg.model_dump(), "seed": self.seed},
                {"bin_edges": flat, "bin_lens": lens, **_pack_trees(self.trees)})

    @classmethod
    def from_payload(cls, meta: dict, arrays: dict) -> RandomForestNP:
        m = cls(ForestConfig(**meta["config"]), meta["seed"])
        m.binner = QuantileBinner.unpack(m.cfg.n_bins, arrays["bin_edges"], arrays["bin_lens"])
        m.trees = _unpack_trees(arrays)
        return m


class HistGBM:
    """Histogram gradient boosting with Newton leaves. loss='logistic' (binary) or 'squared' (regression,
    used by the X-learner). Row subsampling per round; deterministic given the seed."""

    name = "hist_gbm"

    def __init__(self, cfg: GBMConfig | None = None, seed: int = 0, loss: str = "logistic"):
        if loss not in ("logistic", "squared"):
            raise ValueError("loss must be 'logistic' or 'squared'")
        self.cfg = cfg or GBMConfig()
        self.seed, self.loss = seed, loss
        self.binner = QuantileBinner(self.cfg.n_bins)
        self.trees: list[dict] = []
        self.init = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> HistGBM:
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        rng = np.random.default_rng(self.seed)
        self.binner = QuantileBinner(self.cfg.n_bins).fit(X)
        Xb = self.binner.transform(X)
        ybar = float(np.average(y, weights=w))
        self.init = float(logit(np.array([ybar]))[0]) if self.loss == "logistic" else ybar
        F = np.full(len(y), self.init)
        self.trees = []
        n = len(y)
        for _ in range(self.cfg.n_trees):
            if self.loss == "logistic":
                p = sigmoid(F)
                g, h = w * (y - p), w * p * (1 - p)
            else:
                g, h = w * (y - F), w.copy()
            if self.cfg.subsample < 1.0:
                sel = rng.random(n) < self.cfg.subsample
            else:
                sel = np.ones(n, dtype=bool)
            t = grow_hist_tree(Xb[sel], g[sel], h[sel], self.cfg.n_bins, self.cfg.max_depth,
                               self.cfg.min_leaf, self.cfg.l2)
            t["value"] = t["value"] * self.cfg.learning_rate
            self.trees.append(t)
            F = F + predict_hist_tree(t, Xb, self.cfg.max_depth)
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        Xb = self.binner.transform(X)
        out = np.full(len(Xb), self.init)
        for t in self.trees:
            out += predict_hist_tree(t, Xb, self.cfg.max_depth)
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        m = self.predict_margin(X)
        return sigmoid(m) if self.loss == "logistic" else m

    def to_payload(self) -> tuple[dict, dict]:
        flat, lens = self.binner.pack()
        return ({"kind": self.name, "config": self.cfg.model_dump(), "seed": self.seed, "loss": self.loss,
                 "init": self.init}, {"bin_edges": flat, "bin_lens": lens, **_pack_trees(self.trees)})

    @classmethod
    def from_payload(cls, meta: dict, arrays: dict) -> HistGBM:
        m = cls(GBMConfig(**meta["config"]), meta["seed"], meta["loss"])
        m.init = meta["init"]
        m.binner = QuantileBinner.unpack(m.cfg.n_bins, arrays["bin_edges"], arrays["bin_lens"])
        m.trees = _unpack_trees(arrays)
        return m


MODEL_KINDS = {"recency_baseline": RecencyBaseline, "logistic_irls": LogisticIRLS,
               "random_forest": RandomForestNP, "hist_gbm": HistGBM}
