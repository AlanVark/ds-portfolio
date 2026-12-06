"""Probability calibration: Platt scaling, isotonic regression (PAV), reliability table, Brier, ECE."""
from __future__ import annotations

import numpy as np

from .models import LogisticIRLS


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Logistic regression of the label on the model's log-odds (fit on a held-out calibration block)."""

    def fit(self, p, y) -> PlattCalibrator:
        self.lr_ = LogisticIRLS(l2=0.0).fit(_logit(p)[:, None], y)
        return self

    def transform(self, p) -> np.ndarray:
        return self.lr_.predict_proba(_logit(p)[:, None])

    def to_dict(self) -> dict:
        b0, b = self.lr_.original_scale_coef()
        return {"kind": "platt", "a": float(b[0]), "b": b0}


def pav(y, w=None) -> np.ndarray:
    """Pool-adjacent-violators: the non-decreasing least-squares fit to y (in the given order)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w, strict=True):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


class IsotonicCalibrator:
    """Isotonic regression of the label on the score; piecewise-linear interpolation between blocks."""

    def fit(self, p, y) -> IsotonicCalibrator:
        p = np.asarray(p, float)
        y = np.asarray(y, float)
        order = np.argsort(p, kind="stable")
        ps, ys = p[order], y[order]
        # Average ties in the score first so the fit is a function of p.
        ux, inv = np.unique(ps, return_inverse=True)
        sums = np.bincount(inv, ys)
        cnts = np.bincount(inv)
        fitted = pav(sums / cnts, cnts)
        self.x_, self.y_ = ux, fitted
        return self

    def transform(self, p) -> np.ndarray:
        return np.interp(np.asarray(p, float), self.x_, self.y_)

    def to_dict(self) -> dict:
        return {"kind": "isotonic", "x": self.x_.tolist(), "y": self.y_.tolist()}


def make_calibrator(kind: str):
    """Factory: 'platt' or 'isotonic'."""
    if kind == "platt":
        return PlattCalibrator()
    if kind == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"unknown calibrator {kind}")


def brier(p, y) -> float:
    """Mean squared error of probabilities."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def reliability_table(p, y, n_bins: int = 10, strategy: str = "quantile", edges=None) -> list[dict]:
    """Bins of predicted probability with mean prediction, observed rate and count.

    "quantile" = equal-count bins by rank (ties may straddle bins, so step-shaped calibrated scores
    still give `n_bins` bins); "uniform" = equal-width bins on [0, 1]; explicit `edges` override both.
    Each row also carries a Wilson 95% interval for the observed rate.
    """
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    if edges is not None:
        e = np.asarray(edges, float)
        n_bins = len(e) - 1
        idx = np.clip(np.searchsorted(e, p, side="right") - 1, 0, n_bins - 1)
    elif strategy == "quantile":
        order = np.argsort(p, kind="stable")
        idx = np.empty(len(p), int)
        idx[order] = np.minimum((np.arange(len(p)) * n_bins) // max(len(p), 1), n_bins - 1)
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            lo_w, hi_w = wilson(float(y[m].sum()), int(m.sum()))
            rows.append({"bin": b, "lo": float(p[m].min()), "hi": float(p[m].max()), "n": int(m.sum()),
                         "mean_pred": float(p[m].mean()), "obs_rate": float(y[m].mean()),
                         "obs_ci_low": lo_w, "obs_ci_high": hi_w})
    return rows


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))


def ece(p, y, n_bins: int = 10, strategy: str = "quantile") -> float:
    """Expected calibration error: count-weighted mean |observed - predicted| over bins."""
    rows = reliability_table(p, y, n_bins, strategy)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["obs_rate"] - r["mean_pred"]) for r in rows) / max(n, 1))
