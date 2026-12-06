"""Histogram-based gradient-boosted regression trees (squared loss) in numpy.

Each feature is binned into at most ``n_bins`` quantile bins once. Trees grow level-wise to
``max_depth``; for every node at a level one ``np.bincount`` builds the gradient and count histograms
of all features at once, and the best split maximises the L2-regularised gain
G_L^2/(n_L+l2) + G_R^2/(n_R+l2) - G^2/(n+l2). Trees are stored as flat arrays (complete binary layout,
node i -> children 2i+1, 2i+2), so a model is a handful of numeric arrays: no pickle needed.
"""
from __future__ import annotations

import numpy as np


def gbm_bin_edges(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Per-feature split candidates: unique interior quantiles."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]


def _gbm_apply_bins(B: np.ndarray, feat: np.ndarray, sbin: np.ndarray, depth: int) -> np.ndarray:
    pos = np.zeros(B.shape[0], dtype=np.int64)
    rows = np.arange(B.shape[0])
    for _ in range(depth):
        f = feat[pos]
        leaf = f < 0
        go_right = B[rows, np.maximum(f, 0)] > sbin[pos]
        pos = np.where(leaf, pos, 2 * pos + 1 + go_right)
    return pos


def gbm_fit(X: np.ndarray, y: np.ndarray, n_trees: int = 200, max_depth: int = 4, learning_rate: float = 0.08,
            min_leaf: int = 30, l2: float = 1.0, n_bins: int = 32, subsample: float = 0.8,
            seed: int = 0) -> dict[str, np.ndarray]:
    """Fit boosted trees on (X, y) with squared loss; return the model as numeric arrays."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, F = X.shape
    edges = gbm_bin_edges(X, n_bins)
    B = np.column_stack([np.searchsorted(edges[j], X[:, j], side="left") for j in range(F)]).astype(np.int64)
    nb = int(max(len(e) for e in edges) + 1)
    n_nodes = 2 ** (max_depth + 1) - 1
    feat = np.full((n_trees, n_nodes), -1, dtype=np.int64)
    sbin = np.zeros((n_trees, n_nodes), dtype=np.int64)
    thr = np.zeros((n_trees, n_nodes))
    val = np.zeros((n_trees, n_nodes))
    init = float(y.mean())
    pred = np.full(n, init)
    rng = np.random.default_rng(seed)
    foff = (np.arange(F) * nb)[None, :]
    for t in range(n_trees):
        g = y - pred
        idx = np.flatnonzero(rng.random(n) < subsample) if subsample < 1 else np.arange(n)
        if idx.size < 2 * min_leaf:
            idx = np.arange(n)
        pos = np.zeros(idx.size, dtype=np.int64)
        alive = np.ones(idx.size, dtype=bool)
        Bi, gi = B[idx], g[idx]
        for d in range(max_depth + 1):
            lo = 2 ** d - 1
            level_nodes = np.arange(lo, 2 * lo + 1)
            rel = pos - lo
            nl = level_nodes.size
            sel = alive
            gs = np.bincount(rel[sel], weights=gi[sel], minlength=nl)
            cs = np.bincount(rel[sel], minlength=nl).astype(float)
            val[t, level_nodes] = learning_rate * gs / (cs + l2)
            if d == max_depth:
                break
            keys = ((rel[sel][:, None] * F * nb) + foff + Bi[sel]).ravel()
            H = np.bincount(keys, weights=np.repeat(gi[sel], F), minlength=nl * F * nb).reshape(nl, F, nb)
            C = np.bincount(keys, minlength=nl * F * nb).reshape(nl, F, nb).astype(float)
            GL, NL = np.cumsum(H, axis=2)[:, :, :-1], np.cumsum(C, axis=2)[:, :, :-1]
            G, N = gs[:, None, None], cs[:, None, None]
            GR, NR = G - GL, N - NL
            gain = GL ** 2 / (NL + l2) + GR ** 2 / (NR + l2) - G ** 2 / (N + l2)
            gain = np.where((NL >= min_leaf) & (NR >= min_leaf), gain, -np.inf)
            flat = gain.reshape(nl, -1)
            best = flat.argmax(axis=1)
            bgain = flat[np.arange(nl), best]
            bf, bb = best // (nb - 1), best % (nb - 1)
            split = np.isfinite(bgain) & (bgain > 1e-12)
            for k in np.flatnonzero(split):
                node = lo + k
                feat[t, node] = bf[k]
                sbin[t, node] = bb[k]
                e = edges[bf[k]]
                thr[t, node] = e[bb[k]] if bb[k] < len(e) else np.inf
            node_split = np.zeros(idx.size, dtype=bool)
            node_split[alive] = split[rel[alive]]
            alive = node_split
            go_right = Bi[np.arange(idx.size), np.maximum(feat[t, pos], 0)] > sbin[t, pos]
            pos = np.where(alive, 2 * pos + 1 + go_right, pos)
        leaf = _gbm_apply_bins(B, feat[t], sbin[t], max_depth)
        pred = pred + val[t, leaf]
    return {"feature": feat, "threshold": thr, "value": val, "init": np.array([init]),
            "depth": np.array([max_depth])}


def gbm_predict(model: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Predict with raw (unbinned) features: x <= threshold goes left."""
    X = np.asarray(X, float)
    feat, thr, val = model["feature"], model["threshold"], model["value"]
    depth = int(model["depth"][0])
    rows = np.arange(X.shape[0])
    out = np.full(X.shape[0], float(model["init"][0]))
    for t in range(feat.shape[0]):
        pos = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(depth):
            f = feat[t, pos]
            leaf = f < 0
            right = X[rows, np.maximum(f, 0)] > thr[t, pos]
            pos = np.where(leaf, pos, 2 * pos + 1 + right)
        out += val[t, pos]
    return out
