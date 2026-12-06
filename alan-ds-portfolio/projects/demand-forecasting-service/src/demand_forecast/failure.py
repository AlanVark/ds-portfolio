"""Failure cases: an unexpected (non-calendar) demand peak and a cold-start node, with the recovery used."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .forecasters import hierarchy_share_forecast
from .hierarchy import Panel
from .metrics import bias, wape
from .models import ets_fit, ets_forecast, seasonal_naive_forecast
from .probabilistic import qcol


def unexpected_peak_case(store_eval: pd.DataFrame, panel: Panel, ratio: float = 1.25) -> dict:
    """Store-days where actual demand exceeded the champion's P90 by ``ratio`` on a non-calendar-peak day."""
    d = store_eval[np.isfinite(store_eval["y"].to_numpy())]
    hit = (d["y"] > ratio * d[qcol(0.9)]) & ~d["peak"].astype(bool)
    flagged = d[hit]
    rest = d[~hit]
    days = [{"node": r.node, "date": str(pd.Timestamp(r.date).date()), "horizon": int(r.h),
             "actual": float(r.y), "p50": float(r.q50), "p90": float(r.q90),
             "over_p90": float(r.y / max(r.q90, 1e-9) - 1)}
            for r in flagged.itertuples()]
    capped = 0
    for r in flagged.itertuples():
        st = r.node
        rows = [i for i, nm in enumerate(panel.nodes)
                if nm.startswith(st + "_") and panel.levels[i] == "store_cat"]
        capped += int(panel.surge[rows, int(r.t)].sum())
    return {
        "n_flagged_store_days": int(hit.sum()),
        "days": days[:20],
        "wape_flagged_days": wape(flagged["y"], flagged["yhat"]) if len(flagged) else None,
        "wape_other_days": wape(rest["y"], rest["yhat"]),
        "bias_flagged_days": bias(flagged["y"], flagged["yhat"]) if len(flagged) else None,
        "bottom_cells_capped_in_training": capped,
        "recovery": ("Detected after the fact by the residual rule (actual > 1.25 x P90, no calendar event). "
                     "The node-level surge rule caps these days in the training series, so the next origin "
                     "does not learn a fake level shift; the rolling-accuracy monitor raises an alert; "
                     "planners handle the live day with the escalation playbook in RUNBOOK.md "
                     "(P90 staffing + flex pool). The model is not retrained on uncapped values."),
    }


def cold_start_case(panel: Panel, champion_bt: pd.DataFrame, cfg: Config) -> list[dict]:
    """Compare forecasting a new store from its own short history against the hierarchy-share fallback
    (share of its state's demand x the champion forecast for the state) at every origin where it has
    at least one week of history."""
    H, m = cfg.backtest.horizon, cfg.models.season
    out = []
    origins = sorted(champion_bt["origin"].unique())
    for store, info in panel.cold.items():
        if info["state"] not in panel.nodes:
            continue
        p = panel.nodes.index(info["state"])
        for o in origins:
            hist_days = o - info["first"] + 1
            if hist_days < m or o + H >= panel.n_obs:
                continue
            t = np.arange(o + 1, o + H + 1)
            actual = info["y"][t]
            par = champion_bt[(champion_bt["origin"] == o) & (champion_bt["node"] == info["state"])]
            parent_fc = par.sort_values("h")["yhat"].to_numpy()
            own = info["y_train"][info["first"]:o + 1]
            methods = {"seasonal_naive_own_history": seasonal_naive_forecast(own, H, m),
                       "hierarchy_share_fallback": hierarchy_share_forecast(info["y_train"], panel.y_train[p],
                                                                            parent_fc, o)}
            if own.size >= 2 * m:
                methods["ets_own_history"] = ets_forecast(ets_fit(own, m, cfg.models.ets.max_iter), H)
            for k, f in methods.items():
                out.append({"store": store, "origin_date": str(panel.dates[o].date()),
                            "history_days": int(hist_days), "method": k, "wape": wape(actual, f),
                            "bias": bias(actual, f)})
    return out
