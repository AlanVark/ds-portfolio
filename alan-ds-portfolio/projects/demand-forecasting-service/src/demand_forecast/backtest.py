"""Rolling-origin backtest: fit every model at each origin on data up to the origin only, forecast 1..H days,
reconcile, and return one long table of (model, reconciliation, origin, node, horizon) forecasts."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .features import node_scale
from .forecasters import BASELINE, fit_model, predict_model
from .hierarchy import Panel, backtest_origins, reconcile, shrink_covariance
from .metrics import mase_scale

log = logging.getLogger("demand_forecast")
RECON_METHODS = ("bottom_up", "ols", "wls_struct", "mint_shrink")


def peak_flags(panel: Panel) -> np.ndarray:
    """Known calendar peak days: an event, the day before an event, or the pre-Christmas season."""
    c = panel.cal
    return ((c["event_any"].to_numpy() + c["event_eve"].to_numpy() + c["peak_season"].to_numpy()) > 0)


def base_forecasts(panel: Panel, cfg: Config, origins: list[int]) -> dict[str, dict[int, np.ndarray]]:
    """{model: {origin: (n_nodes, H) forecast}} for the baseline and every candidate."""
    out: dict[str, dict[int, np.ndarray]] = {}
    for name in [BASELINE, *cfg.models.candidates]:
        out[name] = {}
        for o in origins:
            out[name][o] = predict_model(name, fit_model(name, panel, o, cfg), panel, o, cfg)
        log.info("backtest %s: %d origins", name, len(origins))
    return out


def mint_weights(panel: Panel, fc: dict[int, np.ndarray], origin: int, H: int) -> np.ndarray | None:
    """Shrunk covariance of base-forecast errors of earlier origins (actuals known at ``origin``)."""
    res = []
    for o, f in fc.items():
        if o < origin:
            t = np.arange(o + 1, o + H + 1)
            keep = t <= origin
            res.append((panel.y[:, t[keep]] - f[:, keep]).T)
    if not res:
        return None
    R = np.vstack(res)
    return shrink_covariance(R) if R.shape[0] >= 3 else None


def run_backtest(panel: Panel, cfg: Config) -> pd.DataFrame:
    """Long table with columns model, recon, origin, node, level, h, t, date, y, yhat, scale, mase_scale,
    peak."""
    H = cfg.backtest.horizon
    origins = backtest_origins(panel.n_obs, cfg.backtest)
    base = base_forecasts(panel, cfg, origins)
    n_nodes = len(panel.nodes)
    peak = peak_flags(panel)
    frames = []
    for o in origins:
        t = np.arange(o + 1, o + H + 1)
        scale = node_scale(panel, o)
        ms = np.array([mase_scale(panel.y[i, max(0, o - 364):o + 1], cfg.models.season)
                       for i in range(n_nodes)])
        common = pd.DataFrame({
            "origin": o, "origin_date": panel.dates[o], "node": np.repeat(panel.nodes, H),
            "level": np.repeat(panel.levels, H), "h": np.tile(np.arange(1, H + 1), n_nodes),
            "t": np.tile(t, n_nodes), "date": np.tile(panel.dates[t], n_nodes),
            "y": panel.y[:, t].ravel(), "scale": np.repeat(scale, H), "mase_scale": np.repeat(ms, H),
            "peak": np.tile(peak[t], n_nodes)})
        for name, fcs in base.items():
            variants = {"base": fcs[o]}
            if name != BASELINE:
                W = mint_weights(panel, fcs, o, H)
                for meth in RECON_METHODS:
                    variants[meth] = reconcile(fcs[o], panel.S, meth, W if meth == "mint_shrink" else None)
            for rec, f in variants.items():
                part = common.copy()
                part.insert(0, "recon", rec)
                part.insert(0, "model", name)
                part["yhat"] = f.ravel()
                frames.append(part)
    return pd.concat(frames, ignore_index=True)


def candidate_series(bt: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """The forecast series that compete at the release gate: baseline (as is) and each candidate with
    the configured reconciliation."""
    rec = cfg.hierarchy.reconciliation
    rec = "base" if rec == "none" else rec
    out = {BASELINE: bt[(bt["model"] == BASELINE) & (bt["recon"] == "base")]}
    for name in cfg.models.candidates:
        out[name] = bt[(bt["model"] == name) & (bt["recon"] == rec)]
    return out
