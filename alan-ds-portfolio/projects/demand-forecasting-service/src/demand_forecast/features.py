"""Leakage-safe features for the global gradient-boosted model (direct multi-horizon strategy).

For a forecast made at origin T for target day t = T + h (1 <= h <= H), every sales-derived feature uses
only days <= t - min(lags) <= T, because the config guarantees min(lags) >= H. The feature builder
receives only the history up to T (``panel.y_train[:, :T + 1]``), so a future value cannot enter even by
mistake; calendar, assortment and planned price features are known in advance.
"""
from __future__ import annotations

import numpy as np

from .hierarchy import LEVELS, Panel


class LeakageError(ValueError):
    """A feature would need information after the forecast origin."""


def node_scale(panel: Panel, origin: int) -> np.ndarray:
    """Per-node level used to make the global model scale-free: mean of the last 364 training days."""
    w = panel.y_train[:, max(0, origin - 363):origin + 1]
    cnt = np.isfinite(w).sum(axis=1)
    s = np.divide(np.nansum(w, axis=1), cnt, out=np.ones(w.shape[0]), where=cnt > 0)
    return np.maximum(s, 1.0)


def gbm_feature_names(lags: list[int]) -> list[str]:
    return ([f"lag_{k}" for k in lags] + ["rmean_7", "rmean_28", "lag_364", "dow", "month", "doy_sin",
            "doy_cos", "event_code", "event_any", "event_eve", "peak_season", "days_to_christmas", "snap",
            "price_index", "promo_share", "active_ratio", "level", "category"])


def gbm_features(panel: Panel, node_idx: np.ndarray, t_idx: np.ndarray, origin: int, scale: np.ndarray,
                 lags: list[int]) -> np.ndarray:
    """Feature matrix for (node, target day) rows of a forecast made at ``origin``."""
    node_idx = np.asarray(node_idx, dtype=np.int64)
    t_idx = np.asarray(t_idx, dtype=np.int64)
    L = int(min(lags))
    if np.any(t_idx - L > origin):
        raise LeakageError(f"target day {int(t_idx.max())} needs sales after origin {origin} (min lag {L})")
    hist = panel.y_train[:, :origin + 1]  # nothing after the origin is visible below this line
    n_h = hist.shape[1]
    fin = np.isfinite(hist)
    cs = np.concatenate([np.zeros((hist.shape[0], 1)), np.cumsum(np.where(fin, hist, 0.0), axis=1)], axis=1)
    cc = np.concatenate([np.zeros((hist.shape[0], 1)), np.cumsum(fin, axis=1)], axis=1)
    sc = scale[node_idx]

    def lag(k: int) -> np.ndarray:
        j = t_idx - k
        ok = (j >= 0) & (j < n_h)
        out = np.full(t_idx.size, np.nan)
        out[ok] = hist[node_idx[ok], j[ok]]
        return out / sc

    def rmean(w: int) -> np.ndarray:
        b = np.clip(t_idx - L + 1, 0, n_h)
        a = np.clip(b - w, 0, n_h)
        s, c = cs[node_idx, b] - cs[node_idx, a], cc[node_idx, b] - cc[node_idx, a]
        return np.divide(s, c, out=np.full(t_idx.size, np.nan), where=c > 0) / sc

    cols = [lag(k) for k in lags]
    r7, r28 = rmean(7), rmean(28)
    l364 = lag(364)
    l364 = np.where(np.isfinite(l364), l364, r28)
    cols = [np.where(np.isfinite(c), c, r28) for c in cols]
    cal = panel.cal
    names = cal["event_name"].to_numpy()
    codes = {e: i + 1 for i, e in enumerate(sorted(set(names) - {""}))}
    ev_code = np.array([codes.get(e, 0) for e in names], dtype=float)
    doy = cal["doy"].to_numpy()
    ex = panel.exog
    n_act0 = np.maximum(ex["n_active"][node_idx, origin], 1.0)
    lvl = {v: i for i, v in enumerate(LEVELS)}
    level_code = np.array([lvl[v] for v in panel.levels], dtype=float)[node_idx]
    cats = sorted(set(panel.node_cat) - {""})
    cat_code = np.array([cats.index(c) + 1 if c else 0 for c in panel.node_cat], dtype=float)[node_idx]
    cols += [r7, r28, l364,
             cal["dow"].to_numpy()[t_idx], cal["month"].to_numpy()[t_idx],
             np.sin(2 * np.pi * doy[t_idx] / 365.25), np.cos(2 * np.pi * doy[t_idx] / 365.25),
             ev_code[t_idx], cal["event_any"].to_numpy()[t_idx], cal["event_eve"].to_numpy()[t_idx],
             cal["peak_season"].to_numpy()[t_idx], cal["days_to_christmas"].to_numpy()[t_idx],
             ex["snap"][node_idx, t_idx], ex["price_index"][node_idx, t_idx],
             ex["promo_share"][node_idx, t_idx],
             ex["n_active"][node_idx, t_idx] / n_act0, level_code, cat_code]
    X = np.column_stack([np.asarray(c, float) for c in cols])
    return np.where(np.isfinite(X), X, 0.0)


def gbm_training_rows(panel: Panel, origin: int, window: int,
                      lags: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(node, day) pairs with an observed training target in the window ending at the origin."""
    L = int(min(lags))
    t0 = max(origin - window + 1, L + 28)
    t = np.arange(t0, origin + 1)
    nn, tt = np.meshgrid(np.arange(len(panel.nodes)), t, indexing="ij")
    nn, tt = nn.ravel(), tt.ravel()
    ok = np.isfinite(panel.y_train[nn, tt])
    return nn[ok], tt[ok]
