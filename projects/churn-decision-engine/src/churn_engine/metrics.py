"""Evaluation metrics in numpy: ROC-AUC, PR-AUC (average precision), Brier, ECE, reliability, top-k
precision/lift, customer-cluster bootstrap and decision value curves."""
from __future__ import annotations

import numpy as np


def roc_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted Mann-Whitney AUC with ties counted as one half."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    uniq, start = np.unique(s, return_index=True)
    grp = np.searchsorted(uniq, s)
    wp = np.bincount(grp, weights=w * (y == 1), minlength=len(uniq))
    wn = np.bincount(grp, weights=w * (y == 0), minlength=len(uniq))
    P, N = wp.sum(), wn.sum()
    if P == 0 or N == 0:
        return float("nan")
    neg_below = np.cumsum(wn) - wn
    return float((wp * (neg_below + 0.5 * wn)).sum() / (P * N))


def average_precision(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    """PR-AUC as average precision (step-wise, ties grouped), as in sklearn."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(w * y)[last]
    fp = np.cumsum(w * (1 - y))[last]
    P = tp[-1] if len(tp) else 0.0
    if P == 0:
        return float("nan")
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of probabilities."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-width probability bins: mean prediction vs observed rate."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for i in range(n_bins):
        m = b == i
        if m.any():
            out.append({"bin": i, "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                        "observed": float(y[m].mean())})
    return out


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (count-weighted |observed - predicted| over equal-width bins)."""
    t = reliability_table(y, p, n_bins)
    n = sum(r["n"] for r in t)
    return float(sum(r["n"] * abs(r["observed"] - r["mean_pred"]) for r in t) / max(n, 1))


def top_k(y: np.ndarray, s: np.ndarray, frac: float) -> dict:
    """Precision and lift among the top `frac` of scores."""
    y = np.asarray(y, float)
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-np.asarray(s, float), kind="mergesort")[:k]
    prec = float(y[idx].mean())
    base = float(y.mean())
    return {"frac": frac, "k": k, "precision": prec, "lift": prec / base if base > 0 else float("nan"),
            "recall": float(y[idx].sum() / max(y.sum(), 1))}


def score_metrics(y: np.ndarray, p: np.ndarray, fracs: list[float], n_bins: int = 10) -> dict:
    """All headline metrics for one score vector."""
    return {"roc_auc": roc_auc(y, p), "pr_auc": average_precision(y, p), "brier": brier(y, p),
            "ece": ece(y, p, n_bins), "base_rate": float(np.mean(y)),
            "top_k": [top_k(y, p, f) for f in fracs]}


def cluster_bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], clusters: np.ndarray, n_boot: int,
                      seed: int, alpha: float = 0.05, frac: float = 0.1) -> dict:
    """Customer-cluster bootstrap (customers recur across test snapshots) of ROC-AUC, PR-AUC and top-k
    precision for each score, plus paired differences versus the first score (the baseline)."""
    y = np.asarray(y, int)
    _, cid = np.unique(np.asarray(clusters), return_inverse=True)
    n_c = cid.max() + 1
    rng = np.random.default_rng(seed)
    names = list(scores)
    draws = {k: {"roc_auc": [], "pr_auc": [], "top_k_precision": []} for k in names}
    k_rows = max(1, int(round(frac * len(y))))
    for _ in range(n_boot):
        cw = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c)).astype(float)
        w = cw[cid]
        for k in names:
            s = scores[k]
            draws[k]["roc_auc"].append(roc_auc(y, s, w))
            draws[k]["pr_auc"].append(average_precision(y, s, w))
            order = np.argsort(-s, kind="mergesort")
            ww = w[order]
            cut = np.searchsorted(np.cumsum(ww), k_rows * ww.sum() / len(y))
            sel = order[: max(cut, 1)]
            draws[k]["top_k_precision"].append(float(np.average(y[sel], weights=w[sel]))
                                               if w[sel].sum() > 0 else np.nan)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out: dict = {"n_boot": n_boot, "n_clusters": int(n_c), "frac": frac, "metrics": {}, "diff_vs_first": {}}
    for k in names:
        out["metrics"][k] = {m: {"ci_low": float(np.nanpercentile(v, lo)),
                                 "ci_high": float(np.nanpercentile(v, hi))}
                             for m, v in draws[k].items()}
    base = names[0]
    for k in names[1:]:
        out["diff_vs_first"][k] = {}
        for m in draws[k]:
            d = np.asarray(draws[k][m]) - np.asarray(draws[base][m])
            out["diff_vs_first"][k][m] = {"mean": float(np.nanmean(d)),
                                          "ci_low": float(np.nanpercentile(d, lo)),
                                          "ci_high": float(np.nanpercentile(d, hi))}
    return out


def value_curve(y: np.ndarray, s: np.ndarray, customer_value: np.ndarray, save_rate: float,
                cost: float, n_points: int = 50) -> list[dict]:
    """Illustrative net value of targeting the top-k by score: sum over targeted of
    churned * save_rate * customer_value - cost. Save rate and cost are ASSUMPTIONS, not measurements."""
    y = np.asarray(y, float)
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    gain = (y * save_rate * np.asarray(customer_value, float) - cost)[order]
    cum = np.r_[0.0, np.cumsum(gain)]
    ks = np.unique(np.linspace(0, len(y), n_points + 1).astype(int))
    return [{"k": int(k), "frac": float(k / len(y)), "net_value": float(cum[k])} for k in ks]
