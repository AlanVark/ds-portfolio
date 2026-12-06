"""Node hierarchy (total > state > store > store x category), node panel and forecast reconciliation."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cleaning import CleanData, _rolling_past
from .config import BacktestConfig, CleaningConfig
from .contracts import DataContractError

log = logging.getLogger("demand_forecast")
LEVELS = ("total", "state", "store", "store_cat")


@dataclass
class Panel:
    """Daily node-level series over the full calendar (sales days + known-future days)."""

    dates: pd.DatetimeIndex
    n_obs: int
    nodes: list[str]
    levels: np.ndarray
    node_cat: list[str]
    S: np.ndarray  # summing matrix (n_nodes, n_bottom)
    bottom: np.ndarray  # row indices of bottom nodes
    y: np.ndarray  # actual demand; NaN in the future
    y_train: np.ndarray  # model input (stockouts imputed, outliers capped)
    exog: dict[str, np.ndarray]  # known-in-advance node covariates
    cal: pd.DataFrame
    surge: np.ndarray  # bottom-level unexplained-surge flags (n_nodes, days)
    cold: dict[str, dict] = field(default_factory=dict)  # stores excluded as cold-start

    def level_idx(self, level: str) -> np.ndarray:
        return np.flatnonzero(self.levels == level)


def backtest_origins(n_obs: int, bt: BacktestConfig) -> list[int]:
    """Rolling origins (day index of the last observed day), oldest first; the last one leaves a full
    horizon of actuals."""
    last = n_obs - 1 - bt.horizon
    origins = [last - k * bt.step for k in reversed(range(bt.n_origins))]
    if origins[0] < max(bt.min_history_days, 2 * bt.horizon) + 56:
        raise DataContractError(f"history of {n_obs} days is too short for {bt.n_origins} origins "
                                f"of step {bt.step} and horizon {bt.horizon}")
    return origins


def _agg(M: np.ndarray, x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum of x over member series where mask, and the member count."""
    return M @ np.where(mask, x, 0.0), M @ mask.astype(float)


def build_panel(clean: CleanData, bt: BacktestConfig, cc: CleaningConfig) -> tuple[Panel, pd.DataFrame]:
    """Aggregate cleaned item series to hierarchy nodes; route stores without enough history at the first
    backtest origin to the cold-start set; apply the node-level unexplained-surge rule."""
    meta = clean.meta
    n_cal, n_obs = len(clean.dates), clean.n_obs
    origins = backtest_origins(n_obs, bt)
    fa = np.where(clean.active.any(axis=1), clean.active.argmax(axis=1), n_cal)
    first_active = pd.Series(fa).groupby(meta["store_id"].to_numpy()).min()
    cutoff = origins[0] - bt.min_history_days + 1
    stores = [s for s in pd.unique(meta["store_id"]) if first_active[s] <= cutoff]
    cold = [s for s in pd.unique(meta["store_id"]) if first_active[s] > cutoff]
    if not stores:
        raise DataContractError("no store has enough history before the first backtest origin")
    states = list(pd.unique(meta.loc[meta["store_id"].isin(stores), "state_id"]))
    cats = list(pd.unique(meta["cat_id"]))
    bottoms = [(s, c) for s in stores for c in cats
               if ((meta["store_id"] == s) & (meta["cat_id"] == c)).any()]
    nodes = ["TOTAL"] + states + stores + [f"{s}_{c}" for s, c in bottoms]
    levels = np.array(["total"] + ["state"] * len(states) + ["store"] * len(stores)
                      + ["store_cat"] * len(bottoms))
    node_cat = [""] * (1 + len(states) + len(stores)) + [c for _, c in bottoms]
    st_of, ca_of = meta["store_id"].to_numpy(), meta["cat_id"].to_numpy()
    sta_of = meta["state_id"].to_numpy()
    n_b = len(bottoms)
    Mb = np.array([(st_of == s) & (ca_of == c) for s, c in bottoms], dtype=float)
    S = np.vstack([np.ones((1, n_b)),
                   np.array([[float(s.rsplit("_", 1)[0] == stt) for s, _ in bottoms] for stt in states]),
                   np.array([[float(s == ss) for s, _ in bottoms] for ss in stores]),
                   np.eye(n_b)])
    M = S @ Mb  # node x series membership
    act = clean.active
    obs = np.arange(n_cal) < n_obs

    def node_sum(x: np.ndarray, mat: np.ndarray) -> np.ndarray:
        tot, cnt = _agg(mat, np.nan_to_num(x), act & np.isfinite(x))
        out = np.where(cnt > 0, tot, np.nan)
        return np.where(obs[None, :], out, np.nan)

    yb = node_sum(clean.actual, Mb)
    ytb = node_sum(clean.train, Mb)
    exempt = ((clean.cal["event_any"].to_numpy() | clean.cal["event_eve"].to_numpy()
               | clean.cal["peak_season"].to_numpy()) > 0)
    med = _rolling_past(ytb, cc.outlier_window, "median")
    sd = _rolling_past(ytb, cc.outlier_window, "std")
    cap = med + cc.node_outlier_k * np.fmax(np.fmax(sd, np.sqrt(np.fmax(med, 1.0))), 1.0)
    surge_b = np.isfinite(cap) & (ytb > cap) & ~exempt[None, :]
    ytb = np.where(surge_b, cap, ytb)

    def up(xb: np.ndarray) -> np.ndarray:
        has = np.isfinite(xb)
        tot = S @ np.where(has, xb, 0.0)
        cnt = S @ has.astype(float)
        return np.where(cnt > 0, tot, np.nan)

    y, y_train = up(yb), up(ytb)
    surge = np.zeros((len(nodes), n_cal), dtype=bool)
    surge[-n_b:] = surge_b

    ratio = np.where(act, clean.price / clean.regular_price, 0.0)
    snap_s = np.zeros_like(ratio)
    for stt in np.unique(sta_of):
        col = f"snap_{stt}"
        if col in clean.cal.columns:
            snap_s[sta_of == stt] = clean.cal[col].to_numpy()[None, :]
    n_active = M @ act.astype(float)
    safe = np.maximum(n_active, 1.0)
    exog = {
        "n_active": n_active,
        "price_index": np.where(n_active > 0, (M @ np.nan_to_num(ratio)) / safe, 1.0),
        "promo_share": (M @ (clean.promo & act).astype(float)) / safe,
        "snap": (M @ (snap_s * act)) / safe,
    }
    cold_sets = {}
    for s in cold:
        ms = (st_of == s).astype(float)[None, :]
        cold_sets[s] = {"state": str(meta.loc[meta["store_id"] == s, "state_id"].iloc[0]),
                        "first": int(first_active[s]), "y": node_sum(clean.actual, ms)[0],
                        "y_train": node_sum(clean.train, ms)[0]}
    rows = [{"rule": "node_unexplained_surge_cells", "count": int(surge_b[:, :n_obs].sum()),
            "action": "bottom-node training value capped at trailing median + "
                      f"{cc.node_outlier_k:g} x scale (events and holiday season exempt)"},
            {"rule": "cold_start_stores", "count": len(cold),
             "action": f"excluded from the hierarchy (< {bt.min_history_days} days history at first origin); "
                       f"hierarchy-share fallback: {', '.join(cold) or 'none'}"}]
    panel = Panel(dates=clean.dates, n_obs=n_obs, nodes=nodes, levels=levels, node_cat=node_cat, S=S,
                  bottom=np.arange(len(nodes) - n_b, len(nodes)), y=y, y_train=y_train, exog=exog,
                  cal=clean.cal, surge=surge, cold=cold_sets)
    log.info("panel: %d nodes (%d bottom), %d cold-start stores", len(nodes), n_b, len(cold))
    return panel, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- reconciliation
def shrink_covariance(resid: np.ndarray) -> np.ndarray:
    """Schafer-Strimmer shrinkage of the residual covariance toward its diagonal (MinT-shrink W)."""
    x = resid[np.isfinite(resid).all(axis=1)]
    n, k = x.shape
    if n < 3:
        return np.eye(k)
    xc = x - x.mean(axis=0)
    sd = np.maximum(xc.std(axis=0, ddof=1), 1e-9)
    z = xc / sd
    r = z.T @ z / (n - 1)
    w = z[:, :, None] * z[:, None, :]
    var_r = n / (n - 1) ** 3 * ((w - w.mean(axis=0)) ** 2).sum(axis=0)
    off = ~np.eye(k, dtype=bool)
    lam = float(np.clip(var_r[off].sum() / max((r[off] ** 2).sum(), 1e-12), 0, 1))
    rs = (1 - lam) * r + lam * np.eye(k)
    return rs * np.outer(sd, sd)


def reconcile(yhat: np.ndarray, S: np.ndarray, method: str, W: np.ndarray | None = None) -> np.ndarray:
    """Coherent, non-negative forecasts: bottom = max(G yhat, 0), all levels = S bottom."""
    n_b = S.shape[1]
    if method == "none":
        return yhat
    if method == "bottom_up":
        b = yhat[-n_b:]
    else:
        if method == "ols":
            Winv = np.eye(S.shape[0])
        elif method == "wls_struct":
            Winv = np.diag(1.0 / S.sum(axis=1))
        elif method == "mint_shrink":
            if W is None:
                Winv = np.diag(1.0 / S.sum(axis=1))
            else:
                Winv = np.linalg.pinv(W)
        else:
            raise ValueError(f"unknown reconciliation method {method}")
        G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
        b = G @ yhat
    return S @ np.maximum(b, 0.0)


def coherence_error(y: np.ndarray, S: np.ndarray) -> float:
    """Max absolute gap between every node and the sum of its bottom-level descendants."""
    n_b = S.shape[1]
    return float(np.nanmax(np.abs(y - S @ y[-n_b:])))
