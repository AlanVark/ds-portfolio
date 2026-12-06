"""Monitoring: PSI drift, calibration drift, false-alarm rate, freshness and alert budget -> actions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import brier, ece
from .config import MonitoringConfig


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with bins at reference quantiles."""
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / len(cur)
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def _level(v: float | None, warn: float, alert: float) -> str:
    if v is None or not np.isfinite(v):
        return "insufficient_data"
    return "alert" if v >= alert else ("warn" if v >= warn else "ok")


def false_alarm_rate(alerts: pd.DataFrame, failures: pd.DataFrame, horizon: int, now: int) -> dict:
    """Share of resolved (deduplicated) alerts whose episode did NOT fail within `horizon` of the alert."""
    if alerts.empty:
        return {"rate": None, "resolved_alerts": 0}
    f = failures.rename(columns={"ts": "fail_ts"})[["device_id", "episode", "fail_ts"]]
    a = alerts.merge(f, on=["device_id", "episode"], how="left")
    resolved = ((a["ts"] + horizon) <= now) | (a["fail_ts"].notna() & (a["fail_ts"] <= now))
    a = a[resolved]
    if a.empty:
        return {"rate": None, "resolved_alerts": 0}
    hit = a["fail_ts"].notna() & ((a["fail_ts"] - a["ts"]) <= horizon)
    return {"rate": float(1 - hit.mean()), "resolved_alerts": int(len(a))}


def monitor(resolved: pd.DataFrame, ref_scores, ref_ece: float, alerts: pd.DataFrame, failures: pd.DataFrame,
            horizon: int, now: int, cfg: MonitoringConfig, feature_drift: dict | None = None,
            budget_used: float | None = None) -> dict:
    """Combine signals into a status per check and one recommended action.

    Action: `rollback` if calibration error or false-alarm rate breach their limits (the model is
    actively wrong); `retrain_review` on PSI alert only (inputs moved but outputs may still be fine);
    `none` otherwise. Requires `min_resolved` resolved scores before judging calibration.
    """
    checks: dict[str, dict] = {}
    enough = len(resolved) >= cfg.min_resolved
    if enough:
        cur_ece = ece(resolved["p"], resolved["label"], 10)
        checks["calibration_ece"] = {"value": cur_ece, "reference": ref_ece,
                                     "status": "alert" if cur_ece > cfg.ece_alert else "ok",
                                     "brier": brier(resolved["p"], resolved["label"]),
                                     "mean_p": float(resolved["p"].mean()),
                                     "observed_rate": float(resolved["label"].mean())}
    else:
        checks["calibration_ece"] = {"value": None, "status": "insufficient_data"}
    s_psi = psi(ref_scores, resolved["p"]) if len(resolved) else float("nan")
    checks["score_psi"] = {"value": s_psi, "status": _level(s_psi, cfg.psi_warn, cfg.psi_alert)}
    for name, v in (feature_drift or {}).items():
        checks[f"feature_psi:{name}"] = {"value": v, "status": _level(v, cfg.psi_warn, cfg.psi_alert)}
    far = false_alarm_rate(alerts, failures, horizon, now)
    st = "insufficient_data" if far["rate"] is None else (
        "alert" if far["rate"] > cfg.false_alarm_rate_max else "ok")
    checks["false_alarm_rate"] = {"value": far["rate"], "resolved_alerts": far["resolved_alerts"],
                                  "status": st}
    if budget_used is not None:
        checks["alert_budget_utilisation"] = {"value": budget_used,
                                              "status": "warn" if budget_used >= 1.0 else "ok"}
    if checks["calibration_ece"]["status"] == "alert" or checks["false_alarm_rate"]["status"] == "alert":
        action = "rollback"
    elif any(c["status"] == "alert" for k, c in checks.items() if "psi" in k):
        action = "retrain_review"
    else:
        action = "none"
    return {"checks": checks, "action": action, "n_resolved": int(len(resolved))}


def freshness(readings: pd.DataFrame, now: int, max_lag: int) -> dict:
    """Devices whose latest accepted reading is older than `max_lag` steps."""
    last = readings.groupby("device_id")["ts"].max()
    stale = last[(now - last) > max_lag]
    return {"devices": int(len(last)), "stale_devices": int(len(stale)), "max_lag": int((now - last).max())}
