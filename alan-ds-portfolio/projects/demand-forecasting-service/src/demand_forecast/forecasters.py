"""Fit / predict every model on a node panel at a forecast origin. A fitted model is a dict of numpy arrays
(stacked over nodes), which is what the registry stores; ``predict_model`` needs only that state, the
panel's known-in-advance covariates and the origin."""
from __future__ import annotations

import numpy as np

from .config import Config
from .features import gbm_features, gbm_training_rows, node_scale
from .gbm import gbm_fit, gbm_predict
from .hierarchy import Panel
from .models import (
    dynreg_design,
    dynreg_fit,
    dynreg_forecast,
    ets_fit,
    ets_forecast,
    seasonal_naive_forecast,
)

BASELINE = "seasonal_naive"


def _events(panel: Panel) -> list[str]:
    return sorted(set(panel.cal["event_name"].to_numpy()) - {""})


def _dyn_X(panel: Panel, node: int, t: np.ndarray, cfg: Config) -> np.ndarray:
    c, ex, d = panel.cal, panel.exog, cfg.models.dynreg
    return dynreg_design(c["dow"].to_numpy()[t], c["doy"].to_numpy()[t], c["event_name"].to_numpy()[t],
                         c["event_eve"].to_numpy()[t], c["peak_season"].to_numpy()[t],
                         c["days_to_christmas"].to_numpy()[t], ex["snap"][node, t],
                         ex["price_index"][node, t], ex["promo_share"][node, t], t, _events(panel),
                         d.weekly_k, d.yearly_k)


def fit_model(name: str, panel: Panel, origin: int, cfg: Config) -> dict[str, np.ndarray]:
    """Fit ``name`` on training data up to and including ``origin``; return its state arrays."""
    m = cfg.models.season
    yt = panel.y_train[:, :origin + 1]
    n_nodes = yt.shape[0]
    if name == BASELINE:
        return {"last": np.stack([seasonal_naive_forecast(yt[i], m, m) for i in range(n_nodes)])}
    if name == "ets":
        w = cfg.models.ets.fit_window
        states = []
        for i in range(n_nodes):
            hist = yt[i, max(0, origin - w + 1):]
            states.append(ets_fit(hist, m, cfg.models.ets.max_iter))
        return {k: np.stack([s[k] for s in states]) for k in states[0]}
    if name == "dynreg":
        d = cfg.models.dynreg
        t = np.arange(max(0, origin - d.fit_window + 1), origin + 1)
        states = [dynreg_fit(yt[i, t], _dyn_X(panel, i, t, cfg), d.ar_order, d.ridge) for i in range(n_nodes)]
        return {k: np.stack([s[k] for s in states]) for k in states[0]}
    if name == "gbm":
        g = cfg.models.gbm
        scale = node_scale(panel, origin)
        nn, tt = gbm_training_rows(panel, origin, g.train_window, g.lags)
        X = gbm_features(panel, nn, tt, origin, scale, g.lags)
        y = panel.y_train[nn, tt] / scale[nn]
        model = gbm_fit(X, y, g.n_trees, g.max_depth, g.learning_rate, g.min_leaf, g.l2, g.n_bins,
                        g.subsample, g.seed + origin)
        model["scale"] = scale
        return model
    raise ValueError(f"unknown model {name}")


def predict_model(name: str, state: dict[str, np.ndarray], panel: Panel, origin: int,
                  cfg: Config) -> np.ndarray:
    """Forecast days origin+1 .. origin+H for every node (non-negative)."""
    H = cfg.backtest.horizon
    n_nodes = len(panel.nodes)
    if name == BASELINE:
        last = state["last"]
        reps = int(np.ceil(H / last.shape[1]))
        return np.tile(last, (1, reps))[:, :H]
    if name == "ets":
        keys = ("params", "level", "trend", "season")
        return np.stack([ets_forecast({k: state[k][i] for k in keys}, H) for i in range(n_nodes)])
    if name == "dynreg":
        t = np.arange(origin + 1, origin + H + 1)
        keys = ("beta", "ar", "last_resid")
        return np.stack([dynreg_forecast({k: state[k][i] for k in keys}, _dyn_X(panel, i, t, cfg))
                         for i in range(n_nodes)])
    if name == "gbm":
        g = cfg.models.gbm
        nn, hh = np.meshgrid(np.arange(n_nodes), np.arange(1, H + 1), indexing="ij")
        X = gbm_features(panel, nn.ravel(), origin + hh.ravel(), origin, state["scale"], g.lags)
        pred = gbm_predict(state, X).reshape(n_nodes, H) * state["scale"][:, None]
        return np.maximum(pred, 0.0)
    raise ValueError(f"unknown model {name}")


def hierarchy_share_forecast(y_new: np.ndarray, y_parent: np.ndarray, parent_fc: np.ndarray, origin: int,
                             window: int = 28, m: int = 7) -> np.ndarray:
    """Cold-start fallback: new node = (its share of the parent over the observed days, same weekdays
    balanced to whole weeks where possible) x the parent's forecast."""
    new = y_new[:origin + 1]
    obs = np.flatnonzero(np.isfinite(new))
    if obs.size == 0:
        raise ValueError("cold-start node has no observed days before the origin")
    k = min(window, obs.size)
    if k >= m:
        k = (k // m) * m  # whole weeks so the weekly pattern does not bias the share
    days = obs[-k:]
    den = np.nansum(y_parent[days])
    share = float(np.nansum(new[days]) / den) if den > 0 else 0.0
    return np.maximum(share * np.asarray(parent_fc, float), 0.0)
