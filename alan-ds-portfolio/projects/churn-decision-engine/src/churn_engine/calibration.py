"""Probability calibration: Platt scaling and isotonic regression (pool-adjacent-violators)."""
from __future__ import annotations

import numpy as np

from .metrics import brier, ece, roc_auc
from .models import logit, sigmoid


def pav(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted pool-adjacent-violators. Returns (block upper x thresholds, non-decreasing block values)."""
    order = np.argsort(x, kind="mergesort")
    x = np.asarray(x, float)[order]
    y = np.asarray(y, float)[order]
    w = np.ones(len(y)) if w is None else np.asarray(w, float)[order]
    # collapse tied x first
    ux, inv = np.unique(x, return_inverse=True)
    sw = np.bincount(inv, weights=w)
    sy = np.bincount(inv, weights=w * y)
    vals, wts, hi = [], [], []
    for i in range(len(ux)):
        vals.append(sy[i] / sw[i])
        wts.append(sw[i])
        hi.append(ux[i])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wt = wts[-2] + wts[-1]
            vals[-2:], wts[-2:], hi[-2:] = [v], [wt], [hi[-1]]
    return np.asarray(hi), np.asarray(vals)


class Calibrator:
    """method='platt': p = sigmoid(a + b * logit(score)); method='isotonic': PAV step function on score."""

    def __init__(self, method: str = "platt"):
        if method not in ("platt", "isotonic"):
            raise ValueError("method must be 'platt' or 'isotonic'")
        self.method = method
        self.a, self.b = 0.0, 1.0
        self.x = np.zeros(0)
        self.v = np.zeros(0)

    def fit(self, score: np.ndarray, y: np.ndarray) -> Calibrator:
        y = np.asarray(y, float)
        if self.method == "isotonic":
            self.x, self.v = pav(np.asarray(score, float), y)
            return self
        z = logit(score)
        a, b = 0.0, 1.0

        def ll(a_: float, b_: float) -> float:
            m = a_ + b_ * z
            return float(np.sum(y * m - np.logaddexp(0.0, m)))

        cur = ll(a, b)
        for _ in range(100):
            p = sigmoid(a + b * z)
            s = p * (1 - p) + 1e-12
            g = np.array([np.sum(y - p), np.sum((y - p) * z)])
            H = np.array([[s.sum(), (s * z).sum()], [(s * z).sum(), (s * z * z).sum()]]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(H, g)
            t = 1.0
            while t > 1e-8 and ll(a + t * step[0], b + t * step[1]) < cur - 1e-12:
                t *= 0.5  # backtracking keeps Newton from overshooting on badly scaled scores
            a, b = a + t * step[0], b + t * step[1]
            cur = ll(a, b)
            if np.max(np.abs(t * step)) < 1e-10:
                break
        self.a, self.b = float(a), float(b)
        return self

    def transform(self, score: np.ndarray) -> np.ndarray:
        s = np.asarray(score, float)
        if self.method == "platt":
            return sigmoid(self.a + self.b * logit(s))
        idx = np.clip(np.searchsorted(self.x, s, side="left"), 0, len(self.v) - 1)
        return self.v[idx]

    def to_payload(self) -> tuple[dict, dict]:
        return {"kind": "calibrator", "method": self.method, "a": self.a, "b": self.b}, {"x": self.x,
                                                                                         "v": self.v}

    @classmethod
    def from_payload(cls, meta: dict, arrays: dict) -> Calibrator:
        c = cls(meta["method"])
        c.a, c.b = meta["a"], meta["b"]
        c.x, c.v = np.asarray(arrays["x"], float), np.asarray(arrays["v"], float)
        return c


def choose_calibrator(score: np.ndarray, y: np.ndarray, method: str, groups: np.ndarray,
                      n_bins: int = 10) -> tuple[Calibrator, dict]:
    """Fit the requested calibrator; for 'auto', pick Platt vs isotonic by 2-fold cross-fitted Brier
    (folds split by customer group so a customer never informs its own calibrated score)."""
    score, y = np.asarray(score, float), np.asarray(y, float)
    folds = np.asarray(groups)
    cv: dict = {}
    for m in ("platt", "isotonic"):
        pred = np.empty(len(y))
        for f in (False, True):
            tr, te = folds != f, folds == f
            if tr.sum() < 10 or te.sum() < 10:
                pred[te] = Calibrator(m).fit(score, y).transform(score[te])
            else:
                pred[te] = Calibrator(m).fit(score[tr], y[tr]).transform(score[te])
        cv[m] = {"brier": brier(y, pred), "ece": ece(y, pred, n_bins)}
    chosen = method if method != "auto" else min(cv, key=lambda k: cv[k]["brier"])
    return Calibrator(chosen).fit(score, y), {"chosen": chosen, "cross_fit": cv}


def calibration_by_cohort(y: np.ndarray, p: np.ndarray, cohorts: dict[str, np.ndarray],
                          n_bins: int = 10) -> list[dict]:
    """Calibration-in-the-large, Brier and ECE per cohort value (e.g. snapshot, country group, tenure)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = []
    for name, labels in cohorts.items():
        lab = np.asarray(labels).astype(str)
        for v in sorted(set(lab)):
            m = lab == v
            if m.sum() < 20:
                continue
            out.append({"cohort": name, "value": v, "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                        "observed": float(y[m].mean()), "brier": brier(y[m], p[m]),
                        "ece": ece(y[m], p[m], n_bins), "roc_auc": roc_auc(y[m], p[m])})
    return out
