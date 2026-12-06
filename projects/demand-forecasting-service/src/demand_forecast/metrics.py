"""Forecast accuracy metrics. All functions ignore NaN actuals."""
from __future__ import annotations

import numpy as np


def _ok(y, *arrs):
    y = np.asarray(y, float)
    m = np.isfinite(y)
    for a in arrs:
        m &= np.isfinite(np.asarray(a, float))
    return m


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: sum |y - yhat| / sum |y|."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = _ok(y, yhat)
    den = np.abs(y[m]).sum()
    return float(np.abs(y[m] - yhat[m]).sum() / den) if den > 0 else float("nan")


def bias(y, yhat) -> float:
    """Signed relative bias: sum(yhat - y) / sum(y). Negative = under-forecast."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = _ok(y, yhat)
    den = np.abs(y[m]).sum()
    return float((yhat[m] - y[m]).sum() / den) if den > 0 else float("nan")


def mase_scale(history, m: int = 7) -> float:
    """In-sample mean absolute seasonal-naive error of the training history (MASE denominator)."""
    h = np.asarray(history, float)
    h = h[np.isfinite(h)]
    if h.size <= m:
        return float("nan")
    s = float(np.mean(np.abs(h[m:] - h[:-m])))
    return s if s > 0 else 1.0


def pinball(y, q, tau: float) -> float:
    """Mean quantile (pinball) loss at level tau."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    m = _ok(y, q)
    d = y[m] - q[m]
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def pinball_array(y, q, tau: float) -> np.ndarray:
    """Element-wise pinball loss."""
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * d, (tau - 1) * d)


def coverage(y, lo, hi) -> float:
    """Share of actuals inside [lo, hi]."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    m = _ok(y, lo, hi)
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
