"""Daily anomaly detection on site metrics and zero-sum reclass detection across cost buckets.

Seasonal adjustment: trailing 7-day level + a weekday profile pooled across sites (past data only).
Simple seasonal baseline: the median of the same weekday over the previous k weeks.
Robust z: (residual - median of trailing residuals) / (1.4826 * MAD of trailing residuals).
Everything looks strictly backwards, so a score at day t never uses data after t.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import AnomalyConfig

MAD_TO_SD = 1.4826
MIN_SCALE = 1e-3   # floor on the robust scale (log units) so a flat history cannot create infinite z


def _nanmedian(x: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def seasonal_baseline(x: np.ndarray, weeks: int) -> np.ndarray:
    """x: [units, days]. Median of x[t-7], ..., x[t-7*weeks]; needs at least half of them present."""
    u, t = x.shape
    lags = np.full((weeks, u, t), np.nan)
    for j in range(1, weeks + 1):
        lags[j - 1, :, 7 * j:] = x[:, : t - 7 * j]
    med = _nanmedian(lags, axis=0)
    enough = np.isfinite(lags).sum(axis=0) >= int(np.ceil(weeks / 2))
    return np.where(enough, med, np.nan)


def seasonal_adjust(x: np.ndarray, weeks: int) -> tuple[np.ndarray, np.ndarray]:
    """Remove a trailing level and a pooled weekday profile; returns (residual, fitted baseline).

    level[t]   = median of x[t-7 .. t-1]            (one of each weekday, per unit)
    profile[t] = median over ALL units and the previous `weeks` same weekdays of (x - level)
    Pooling the weekday profile across sites makes it far less noisy than a per-site median of 4 values.
    """
    u, t = x.shape
    pad = np.concatenate([np.full((u, 7), np.nan), x], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(pad[:, :-1], 7, axis=1)[:, :t]
    level = np.where(np.isfinite(win).sum(axis=2) >= 4, _nanmedian(win, axis=2), np.nan)
    dev = x - level
    lags = np.full((weeks, u, t), np.nan)
    for j in range(1, weeks + 1):
        lags[j - 1, :, 7 * j:] = dev[:, : t - 7 * j]
    pooled = lags.reshape(weeks * u, t)
    enough = np.isfinite(pooled).sum(axis=0) >= max(3, (weeks * u) // 2)
    profile = np.where(enough, _nanmedian(pooled, axis=0), np.nan)[None, :]
    fitted = level + profile
    return x - fitted, fitted


def trailing_robust_z(resid: np.ndarray, window: int) -> np.ndarray:
    """Robust z of resid[:, t] against resid[:, t-window:t] (strictly past values)."""
    u, t = resid.shape
    pad = np.concatenate([np.full((u, window), np.nan), resid], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(pad[:, :-1], window, axis=1)[:, :t]
    med = _nanmedian(win, axis=2)
    mad = _nanmedian(np.abs(win - med[..., None]), axis=2)
    scale = np.maximum(MAD_TO_SD * mad, MIN_SCALE)
    enough = np.isfinite(win).sum(axis=2) >= window // 2
    z = (resid - med) / scale
    return np.where(enough & np.isfinite(resid), z, np.nan)


def _grid(daily_site: pd.DataFrame, col: str) -> pd.DataFrame:
    return daily_site.pivot_table(index="site_id", columns="business_date", values=col, aggfunc="sum",
                                  dropna=False).sort_index(axis=1)


def score_site_days(daily_site: pd.DataFrame, cfg: AnomalyConfig) -> pd.DataFrame:
    """Score every site-day with three detectors on log(cost per package):

    z                 robust z of the seasonally adjusted series (trailing level + pooled weekday profile)
    z_seasonal_naive  robust z of the deviation from a simple seasonal baseline (same-weekday median)
    z_unadjusted      robust z of the raw series (contrast: what ignoring seasonality does)
    """
    num = _grid(daily_site, "num")
    den = _grid(daily_site, "den")
    full = pd.date_range(num.columns.min(), num.columns.max(), freq="D")
    num, den = num.reindex(columns=full), den.reindex(columns=full)
    rate = np.where(den.to_numpy() > 0, num.to_numpy() / np.where(den.to_numpy() > 0, den.to_numpy(), 1),
                    np.nan)
    logr = np.log(np.where(rate > 0, rate, np.nan))
    resid, fitted = seasonal_adjust(logr, cfg.seasonal_weeks)
    z = trailing_robust_z(resid, cfg.window_days)
    naive_base = seasonal_baseline(logr, cfg.seasonal_weeks)
    z_naive = trailing_robust_z(logr - naive_base, cfg.window_days)
    z_raw = trailing_robust_z(logr, cfg.window_days)
    out = pd.DataFrame({
        "site_id": np.repeat(num.index.to_numpy(), len(full)),
        "business_date": np.tile(full.to_numpy(), len(num.index)),
        "value": rate.ravel(), "baseline": np.exp(fitted).ravel(), "z": z.ravel(),
        "z_seasonal_naive": z_naive.ravel(), "z_unadjusted": z_raw.ravel(),
    })
    out["alert"] = out["z"].abs() >= cfg.z_threshold
    out["alert_seasonal_naive"] = out["z_seasonal_naive"].abs() >= cfg.z_threshold
    out["alert_unadjusted"] = out["z_unadjusted"].abs() >= cfg.z_threshold
    return out


def false_alert_rate(scored: pd.DataFrame, col: str = "alert", zcol: str = "z") -> dict:
    """Alerts per scored site-day (rows with a finite score)."""
    m = scored[zcol].notna()
    n = int(m.sum())
    k = int(scored.loc[m, col].sum())
    rate = k / n if n else float("nan")
    se = float(np.sqrt(rate * (1 - rate) / n)) if n else float("nan")
    return {"scored_site_days": n, "alerts": k, "rate": rate, "se": se}


def injected_recall(daily_site: pd.DataFrame, cfg: AnomalyConfig, lift: float = 0.15, n: int = 60,
                    seed: int = 0) -> dict:
    """Recall of the detector for single-day cost spikes of +lift injected into scoreable site-days.

    Spikes are injected one site per day at least 7 days apart so they do not contaminate each other's
    baselines more than real incidents would.
    """
    base = score_site_days(daily_site, cfg)
    ok = base[base[["z", "z_seasonal_naive", "z_unadjusted"]].notna().all(axis=1)]   # fair comparison
    rng = np.random.default_rng(seed)
    dates = np.sort(ok["business_date"].unique())[::7]
    pick = []
    for d in dates[:n]:
        cand = ok[ok["business_date"] == d]
        pick.append(cand.iloc[int(rng.integers(0, len(cand)))][["site_id", "business_date"]].tolist())
    ds = daily_site.copy()
    for site, d in pick:
        m = (ds["site_id"] == site) & (ds["business_date"] == d)
        ds.loc[m, "num"] = ds.loc[m, "num"] * (1 + lift)
    sc = score_site_days(ds, cfg).set_index(["site_id", "business_date"])
    hits = [sc.loc[(site, d)] for site, d in pick]
    return {"lift": lift, "n_spikes": len(pick),
            "recall_adjusted": float(np.mean([bool(h["alert"]) for h in hits])) if hits else float("nan"),
            "recall_seasonal_naive": float(np.mean([bool(h["alert_seasonal_naive"]) for h in hits]))
            if hits else float("nan"),
            "recall_unadjusted": float(np.mean([bool(h["alert_unadjusted"]) for h in hits]))
            if hits else float("nan")}


def detect_reclass(daily_site: pd.DataFrame, buckets: list[str], cfg: AnomalyConfig) -> dict:
    """Find site-days where one bucket fell and another rose by about the same dollars (zero-sum).

    For each bucket, expected cost = seasonal baseline of the bucket rate x packages. A day is a reclass
    candidate when the lowest bucket z <= -k, the highest bucket z >= +k, and that pair offsets:
    |dev_from + dev_to| / (|dev_from| + |dev_to|) <= reclass_net_ratio_max (zero-sum between the two).
    """
    den = _grid(daily_site, "den")
    full = pd.date_range(den.columns.min(), den.columns.max(), freq="D")
    den = den.reindex(columns=full)
    d = den.to_numpy()
    ok = d > 0
    devs, zs = [], []
    for b in buckets:
        c = _grid(daily_site, f"comp_{b}").reindex(columns=full).to_numpy()
        r = np.where(ok, c / np.where(ok, d, 1), np.nan)
        base = seasonal_baseline(r, cfg.seasonal_weeks)
        exp_c = base * d
        dev = c - exp_c
        rel = np.where(exp_c > 0, dev / np.where(exp_c > 0, exp_c, 1), np.nan)
        devs.append(dev)
        zs.append(trailing_robust_z(rel, cfg.window_days))
    dev = np.stack(devs)          # [bucket, site, day]
    z = np.stack(zs)
    zf = np.where(np.isfinite(z), z, 0.0)
    src_i, dst_i = np.argmin(zf, axis=0), np.argmax(zf, axis=0)
    lo = np.take_along_axis(zf, src_i[None], axis=0)[0]
    hi = np.take_along_axis(zf, dst_i[None], axis=0)[0]
    d_src = np.take_along_axis(dev, src_i[None], axis=0)[0]
    d_dst = np.take_along_axis(dev, dst_i[None], axis=0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        pair_net = np.abs(d_src + d_dst) / (np.abs(d_src) + np.abs(d_dst))
    flag = (lo <= -cfg.reclass_z) & (hi >= cfg.reclass_z) & (pair_net <= cfg.reclass_net_ratio_max)
    sites = den.index.to_numpy()
    episodes: dict[tuple, dict] = {}
    for si, ti in zip(*np.nonzero(flag), strict=True):
        src, dst = buckets[int(src_i[si, ti])], buckets[int(dst_i[si, ti])]
        key = (sites[si], src, dst)
        e = episodes.setdefault(key, {"site_id": str(sites[si]), "from_bucket": src, "to_bucket": dst,
                                      "dates": [], "amount_usd": 0.0, "net_usd": 0.0, "gross_usd": 0.0})
        e["dates"].append(pd.Timestamp(full[ti]).date().isoformat())
        moved = (-dev[buckets.index(src), si, ti] + dev[buckets.index(dst), si, ti]) / 2
        e["amount_usd"] += float(moved)
        e["net_usd"] += float(d_src[si, ti] + d_dst[si, ti])
        e["gross_usd"] += float(abs(d_src[si, ti]) + abs(d_dst[si, ti]))
    eps = list(episodes.values())
    for e in eps:
        e["net_ratio"] = abs(e["net_usd"]) / e["gross_usd"] if e["gross_usd"] else float("nan")
        e["zero_sum"] = bool(e["net_ratio"] <= cfg.reclass_net_ratio_max)
    return {"episodes": eps, "n_flagged_site_days": int(flag.sum())}
