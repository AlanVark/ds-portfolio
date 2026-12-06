"""Probabilistic forecasts from backtest residuals: split-conformal quantiles of scaled residuals per
(hierarchy level, horizon bucket), with an expanding calibration set so a quantile used at origin k is
calibrated only on forecasts whose actuals were known by origin k."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def qcol(tau: float) -> str:
    """Column name for a quantile level, e.g. 0.9 -> 'q90', 0.775 -> 'q77.5'."""
    return f"q{tau * 100:g}"


def _order_stat(r: np.ndarray, tau: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1)tau)-th (upper) or floor((n+1)tau)-th (lower)
    order statistic, clipped to the sample."""
    r = np.sort(r[np.isfinite(r)])
    n = r.size
    if n == 0:
        return 0.0
    k = math.ceil((n + 1) * tau) if tau >= 0.5 else math.floor((n + 1) * tau)
    return float(r[min(max(k, 1), n) - 1])


def residual_table(df: pd.DataFrame, taus: list[float], bucket_days: int) -> pd.DataFrame:
    """Scaled-residual quantiles r = (y - yhat) / scale per (level, bucket); plus a pooled row per bucket."""
    d = df[np.isfinite(df["y"].to_numpy())]
    r = ((d["y"] - d["yhat"]) / d["scale"]).to_numpy()
    b = ((d["h"].to_numpy() - 1) // bucket_days)
    lv = d["level"].to_numpy()
    out = []
    for key in sorted(set(zip(lv, b, strict=True))):
        m = (lv == key[0]) & (b == key[1])
        out.append({"level": key[0], "bucket": int(key[1]), "n": int(m.sum()),
                    **{qcol(t): _order_stat(r[m], t) for t in taus}})
    for bb in sorted(set(b)):
        m = b == bb
        out.append({"level": "*", "bucket": int(bb), "n": int(m.sum()),
                    **{qcol(t): _order_stat(r[m], t) for t in taus}})
    return pd.DataFrame(out)


def apply_quantiles(df: pd.DataFrame, table: pd.DataFrame, taus: list[float],
                    bucket_days: int) -> pd.DataFrame:
    """Attach quantile columns; enforce monotonicity across levels (sorting) and non-negativity."""
    out = df.copy()
    out["bucket"] = (out["h"] - 1) // bucket_days
    cols = [qcol(t) for t in taus]
    tab = table.set_index(["level", "bucket"])
    pooled = table[table["level"] == "*"].set_index("bucket")
    keys = list(zip(out["level"], out["bucket"], strict=True))
    R = np.zeros((len(out), len(taus)))
    for j, c in enumerate(cols):
        lookup = tab[c].to_dict()
        pool = pooled[c].to_dict()
        R[:, j] = [lookup.get(k, pool.get(k[1], 0.0)) for k in keys]
    Q = out["yhat"].to_numpy()[:, None] + out["scale"].to_numpy()[:, None] * R
    Q = np.maximum(np.sort(Q, axis=1), 0.0)
    for j, c in enumerate(cols):
        out[c] = Q[:, j]
    return out.drop(columns=["bucket"])


def expanding_conformal(df: pd.DataFrame, taus: list[float], bucket_days: int,
                        min_calib: int) -> pd.DataFrame:
    """Quantiles for every origin after the first ``min_calib`` ones, each calibrated on strictly earlier
    origins whose target days were already observed at the new origin (t <= origin)."""
    origins = sorted(df["origin"].unique())
    parts = []
    for k in range(min_calib, len(origins)):
        o = origins[k]
        calib = df[(df["origin"] < o) & (df["t"] <= o)]
        tab = residual_table(calib, taus, bucket_days)
        parts.append(apply_quantiles(df[df["origin"] == o], tab, taus, bucket_days))
    return pd.concat(parts, ignore_index=True)
