"""Monitoring: population stability index (PSI) for features and scores, unknown-category rate,
data freshness and metric degradation, rolled up into alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MonitoringConfig


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """PSI = sum (a - e) * ln(a / e) over quantile bins of the reference (`expected`) distribution.
    Discrete features with few values get one bin per value."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    uniq = np.unique(e)
    if len(uniq) <= n_bins:
        cats = np.union1d(uniq, np.unique(a))
        pe = np.array([(e == c).mean() for c in cats])
        pa = np.array([(a == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, n_bins + 1)[1:-1]))
        pe = np.bincount(np.searchsorted(edges, e, side="right"), minlength=len(edges) + 1) / len(e)
        pa = np.bincount(np.searchsorted(edges, a, side="right"), minlength=len(edges) + 1) / len(a)
    pe, pa = np.maximum(pe, eps), np.maximum(pa, eps)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def _status(v: float, cfg: MonitoringConfig) -> str:
    if not np.isfinite(v):
        return "n/a"
    return "alert" if v >= cfg.psi_alert else ("warn" if v >= cfg.psi_warn else "ok")


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, cfg: MonitoringConfig) -> list[dict]:
    """PSI per shared numeric column, sorted by PSI."""
    rows = []
    for c in ref.columns:
        if c in cur.columns and pd.api.types.is_numeric_dtype(ref[c]):
            v = psi(ref[c].to_numpy(), cur[c].to_numpy(), cfg.psi_bins)
            rows.append({"feature": c, "psi": v, "status": _status(v, cfg)})
    return sorted(rows, key=lambda r: -r["psi"] if np.isfinite(r["psi"]) else 0)


def monitor(ref_X: pd.DataFrame, cur_X: pd.DataFrame, ref_score: np.ndarray, cur_score: np.ndarray,
            unknown_rate: float, staleness_days: float, cfg: MonitoringConfig,
            metric_now: float | None = None, metric_ref: float | None = None,
            max_metric_drop: float = 0.03) -> dict:
    """Full monitoring snapshot with alert list."""
    feats = drift_table(ref_X, cur_X, cfg)
    s = psi(ref_score, cur_score, cfg.psi_bins)
    alerts = [f"feature drift: {r['feature']} PSI={r['psi']:.3f}" for r in feats if r["status"] == "alert"]
    if _status(s, cfg) == "alert":
        alerts.append(f"score drift: PSI={s:.3f}")
    if unknown_rate > cfg.max_unknown_category_rate:
        alerts.append(f"unknown country rate {unknown_rate:.1%} > {cfg.max_unknown_category_rate:.0%}")
    if staleness_days > cfg.max_staleness_days:
        alerts.append(f"data is {staleness_days:.0f} days old (> {cfg.max_staleness_days})")
    degr = None
    if metric_now is not None and metric_ref is not None:
        degr = metric_ref - metric_now
        if degr > max_metric_drop:
            alerts.append(f"metric degradation {degr:.3f} > {max_metric_drop}")
    return {"features": feats, "score_psi": s, "score_status": _status(s, cfg),
            "n_feature_warn": sum(r["status"] == "warn" for r in feats),
            "n_feature_alert": sum(r["status"] == "alert" for r in feats),
            "unknown_category_rate": unknown_rate, "staleness_days": staleness_days,
            "metric_degradation": degr, "alerts": alerts}
