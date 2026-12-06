"""Monitoring signals for the batch job: data freshness, input drift (PSI), rolling accuracy against the
release gate, and an alert budget so one bad day does not page the team twenty times."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MonitoringConfig
from .hierarchy import Panel


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with quantile bins of the reference sample."""
    r = np.asarray(reference, float)
    c = np.asarray(current, float)
    r, c = r[np.isfinite(r)], c[np.isfinite(c)]
    if r.size == 0 or c.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
    pr = np.bincount(np.searchsorted(edges, r, side="right"), minlength=edges.size + 1) / r.size
    pc = np.bincount(np.searchsorted(edges, c, side="right"), minlength=edges.size + 1) / c.size
    pr, pc = np.clip(pr, eps, None), np.clip(pc, eps, None)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def freshness(last_date: pd.Timestamp, as_of: pd.Timestamp, max_days: int) -> dict:
    """Days between the snapshot's last sales day and the run's as-of date."""
    lag = int((pd.Timestamp(as_of) - pd.Timestamp(last_date)).days)
    return {"last_sales_date": str(pd.Timestamp(last_date).date()), "as_of": str(pd.Timestamp(as_of).date()),
            "days_stale": lag, "max_staleness_days": max_days, "ok": 0 <= lag <= max_days}


def input_drift(panel: Panel, mon: MonitoringConfig) -> list[dict]:
    """PSI of model inputs, last ``current_days`` vs the preceding ``reference_days`` (bottom nodes, each
    demand series divided by its reference mean so nodes of different size can be pooled)."""
    n = panel.n_obs
    c0 = n - mon.current_days
    r0 = max(0, c0 - mon.reference_days)
    b = panel.bottom
    out = []
    yt = panel.y_train[b]
    ref_mean = np.maximum(np.nanmean(yt[:, r0:c0], axis=1, keepdims=True), 1e-9)
    series = {"demand_relative_to_node_mean": yt / ref_mean,
              "price_index": panel.exog["price_index"][b], "promo_share": panel.exog["promo_share"][b]}
    for name, x in series.items():
        v = psi(x[:, r0:c0].ravel(), x[:, c0:n].ravel(), mon.psi_bins)
        status = "alert" if v >= mon.psi_alert else ("warn" if v >= mon.psi_warn else "ok")
        out.append({"feature": name, "psi": v, "status": status})
    return out


def rolling_accuracy(per_origin: pd.DataFrame, champion: str, baseline: str) -> list[dict]:
    """Champion vs baseline MASE per evaluated origin; 'alert' where the champion is worse than the
    baseline (the release gate condition re-checked on each new window)."""
    rows = []
    for o, g in per_origin.groupby("origin_date", sort=True):
        c = g.loc[g["model"] == champion, "mase"]
        b = g.loc[g["model"] == baseline, "mase"]
        if c.empty or b.empty:
            continue
        cm, bm = float(c.iloc[0]), float(b.iloc[0])
        rows.append({"origin_date": str(pd.Timestamp(o).date()), "champion_mase": cm, "baseline_mase": bm,
                     "status": "alert" if cm > bm else "ok"})
    return rows


def collect_alerts(fresh: dict, drift: list[dict], acc: list[dict], max_alerts: int) -> dict:
    """Turn signals into at most ``max_alerts`` alerts (most severe first); the rest are summarised."""
    alerts = []
    if not fresh["ok"]:
        alerts.append({"severity": 3, "signal": "freshness",
                       "message": f"snapshot is {fresh['days_stale']} days old "
                                  f"(max {fresh['max_staleness_days']})"})
    for d in drift:
        if d["status"] != "ok":
            alerts.append({"severity": 2 if d["status"] == "alert" else 1, "signal": "input_drift",
                           "message": f"PSI {d['feature']} = {d['psi']:.3f} ({d['status']})"})
    for a in acc:
        if a["status"] == "alert":
            alerts.append({"severity": 2, "signal": "rolling_accuracy",
                           "message": f"origin {a['origin_date']}: champion MASE {a['champion_mase']:.3f} > "
                                      f"baseline {a['baseline_mase']:.3f}"})
    alerts.sort(key=lambda a: -a["severity"])
    return {"alerts": alerts[:max_alerts], "suppressed": max(0, len(alerts) - max_alerts),
            "budget": max_alerts}
