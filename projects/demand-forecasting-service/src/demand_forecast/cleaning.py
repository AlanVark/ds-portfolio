"""Explicit, counted cleaning of the item-day table. Every rule is causal (uses only data up to the
cell it changes, plus the known-in-advance price and event calendars), so cleaning a truncated history
gives the same values as cleaning the full history (tested).

Distinctions that matter for demand:
* missing (no record / NaN / negative)  -> imputed from the same weekday of earlier weeks
* true zero (item on sale, nobody bought) -> kept as 0
* structural zero (before launch / after discontinuation, i.e. no price row) -> NOT demand (NaN)
* censored zero (long zero run of a fast seller) -> stockout proxy flag; training value = pre-run rate
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CleaningConfig
from .contracts import SALES_KEYS

log = logging.getLogger("demand_forecast")


@dataclass
class CleanData:
    meta: pd.DataFrame  # one row per series (SALES_KEYS)
    dates: pd.DatetimeIndex  # full calendar, including known-future days
    n_obs: int  # days with sales observations (index of last sales day + 1)
    actual: np.ndarray  # (series, days) cleaned sales; NaN = not on sale or future
    train: np.ndarray  # actual with stockouts imputed and gross errors capped (model input)
    price: np.ndarray  # daily sell price, forward-filled inside the item's life; NaN outside
    regular_price: np.ndarray
    active: np.ndarray  # item on sale (known in advance from the price calendar)
    promo: np.ndarray
    cal: pd.DataFrame  # daily calendar features (prepare_calendar) over ``dates``
    flags: dict[str, np.ndarray] = field(default_factory=dict)

    def to_long(self) -> pd.DataFrame:
        """Observed-period long table with cleaned values and flags (one row per active item-day)."""
        r, c = np.nonzero(self.active[:, :self.n_obs])
        out = self.meta.iloc[r][SALES_KEYS].reset_index(drop=True)
        out["date"] = self.dates[c]
        out["sales"] = self.actual[r, c]
        out["sales_train"] = self.train[r, c]
        out["sell_price"] = self.price[r, c]
        for k, v in self.flags.items():
            out[k] = v[r, c]
        return out


def prepare_calendar(calendar: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Daily calendar features over a continuous date range; returns (frame, rows filled)."""
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.drop_duplicates("date").set_index("date").sort_index()
    full = pd.date_range(cal.index.min(), cal.index.max(), freq="D")
    filled = int(len(full) - len(cal))
    cal = cal.reindex(full)
    out = pd.DataFrame(index=full)
    out["dow"] = full.dayofweek
    out["month"] = full.month
    out["doy"] = full.dayofyear
    name = cal["event_name_1"].astype(object).where(cal["event_name_1"].notna(), "")
    out["event_name"] = name.astype(str).to_numpy()
    out["event_any"] = (out["event_name"] != "").astype(int)
    out["event_eve"] = np.r_[out["event_any"].to_numpy()[1:], 0]
    md = full.month * 100 + full.day
    out["peak_season"] = ((md >= 1120) & (md <= 1224)).astype(int)
    xmas = pd.to_datetime([f"{y}-12-25" for y in full.year])
    dd = (xmas - full).days.to_numpy()
    out["days_to_christmas"] = np.where((dd >= 0) & (dd <= 60), dd, 60)
    for c in [c for c in calendar.columns if c.startswith("snap_")]:
        out[c] = cal[c].fillna(0).astype(int).to_numpy()
    return out, filled


def _rolling_past(mat: np.ndarray, window: int, how: str) -> np.ndarray:
    """Trailing statistic over [t-window, t-1] per row (strictly past), NaN-aware."""
    df = pd.DataFrame(mat.T)
    r = df.rolling(window, min_periods=max(3, window // 4))
    stat = r.median() if how == "median" else r.std()
    return stat.shift(1).to_numpy().T


def _impute(raw: np.ndarray, need: np.ndarray, weeks: int) -> np.ndarray:
    """Same-weekday mean of up to ``weeks`` earlier observed values; fallback trailing-28 mean; then 0."""
    n_s, n_d = raw.shape
    tot = np.zeros_like(raw)
    cnt = np.zeros_like(raw)
    for k in range(1, weeks + 1):
        sh = np.full_like(raw, np.nan)
        sh[:, 7 * k:] = raw[:, :n_d - 7 * k]
        ok = np.isfinite(sh)
        tot += np.where(ok, sh, 0.0)
        cnt += ok
    est = np.divide(tot, cnt, out=np.full_like(raw, np.nan), where=cnt > 0)
    z = np.where(np.isfinite(raw), raw, 0.0)
    cs = np.concatenate([np.zeros((n_s, 1)), np.cumsum(z, axis=1)], axis=1)
    cc = np.concatenate([np.zeros((n_s, 1)), np.cumsum(np.isfinite(raw), axis=1)], axis=1)
    t = np.arange(n_d)
    lo = np.maximum(t - 28, 0)
    s28 = cs[:, t] - cs[:, lo]
    c28 = cc[:, t] - cc[:, lo]
    fb = np.divide(s28, c28, out=np.zeros_like(raw), where=c28 > 0)
    est = np.where(np.isfinite(est), est, fb)
    return np.where(need, est, raw)


def clean_m5(long: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame,
             cfg: CleaningConfig) -> tuple[CleanData, pd.DataFrame]:
    """Apply every cleaning rule and return (clean data, cleaning log with counts per rule)."""
    rows: list[dict] = []

    def note(rule: str, count: int, action: str) -> None:
        rows.append({"rule": rule, "count": int(count), "action": action})
        log.info("cleaning %s: %d (%s)", rule, count, action)

    cal, cal_filled = prepare_calendar(calendar)
    note("calendar_rows_filled", cal_filled, "missing calendar dates inserted (no events, SNAP=0)")
    dup = long.duplicated(["id", "date"])
    note("duplicate_item_days", int(dup.sum()), "dropped (first record kept)")
    lg = long.loc[~dup]
    meta = lg[SALES_KEYS].drop_duplicates("id").reset_index(drop=True)
    dates = cal.index
    n_s, n_cal = len(meta), len(dates)
    sid = pd.Index(meta["id"]).get_indexer(lg["id"])
    did = dates.get_indexer(pd.to_datetime(lg["date"]))
    n_obs = int(did.max()) + 1
    raw = np.full((n_s, n_cal), np.nan)
    present = np.zeros((n_s, n_cal), dtype=bool)
    raw[sid, did] = pd.to_numeric(lg["sales"], errors="coerce").to_numpy(dtype=float)
    present[sid, did] = True
    obs = np.zeros(n_cal, dtype=bool)
    obs[:n_obs] = True

    # weekly price calendar -> daily prices for the full calendar (known in advance)
    wk_of_day = calendar.assign(date=pd.to_datetime(calendar["date"])).set_index("date")["wm_yr_wk"]
    wk_of_day = wk_of_day[~wk_of_day.index.duplicated()].reindex(dates).ffill().to_numpy()
    key = meta["item_id"].astype(str) + "|" + meta["store_id"].astype(str)
    pk = prices["item_id"].astype(str) + "|" + prices["store_id"].astype(str)
    weeks = np.unique(wk_of_day[np.isfinite(wk_of_day)]).astype(np.int64)
    pr = pd.Index(key).get_indexer(pk)
    pw = np.searchsorted(weeks, prices["wm_yr_wk"].to_numpy())
    okp = pr >= 0
    wprice = np.full((n_s, weeks.size), np.nan)
    wprice[pr[okp], pw[okp]] = prices["sell_price"].to_numpy(dtype=float)[okp]
    day_week = np.searchsorted(weeks, wk_of_day.astype(np.int64))
    price = wprice[:, day_week]

    has_price = np.isfinite(price)
    any_price = has_price.any(axis=1)
    first = np.where(any_price, has_price.argmax(axis=1), n_cal)
    last = np.where(any_price, n_cal - 1 - has_price[:, ::-1].argmax(axis=1), -1)
    nz = np.isfinite(raw) & (raw > 0)
    first_sale = np.where(nz.any(axis=1), nz.argmax(axis=1), n_obs)
    first = np.where(any_price, first, first_sale)  # no price at all: fall back to first sale
    last = np.where(any_price, last, n_cal - 1)
    t = np.arange(n_cal)[None, :]
    active = (t >= first[:, None]) & (t <= last[:, None])

    gap_cells = obs[None, :] & ~present & active
    gap_days = int((~present[:, :n_obs]).all(axis=0).sum())
    note("calendar_gap_cells", int(gap_cells.sum()),
         f"{gap_days} dates absent from the sales file; filled as missing then imputed")
    neg = np.isfinite(raw) & (raw < 0) & active
    note("negative_sales_cells", int(neg.sum()), "set to missing then imputed (demand cannot be negative)")
    raw = np.where(raw < 0, np.nan, raw)
    miss = present & np.isnan(raw) & active & ~neg
    note("missing_sales_cells", int(miss.sum()), "imputed: mean of same weekday, previous weeks")
    pre = obs[None, :] & (t < first[:, None])
    pre_zero = int((pre & np.isfinite(raw) & (raw == 0)).sum())
    note("prelaunch_cells", int(pre.sum()),
         f"excluded from demand ({pre_zero} recorded zeros before the first price week are not demand)")
    post = obs[None, :] & (t > last[:, None])
    n_disc = int((post.any(axis=1)).sum())
    note("post_discontinuation_cells", int(post.sum()),
         f"excluded from demand ({n_disc} series discontinued: no price after their last week)")
    pgap = active & ~has_price & any_price[:, None]  # a series with no price rows has no gap to fill
    note("price_gap_cells", int(pgap.sum()), "forward-filled from the previous week and flagged")
    price = pd.DataFrame(price.T).ffill().to_numpy().T
    price = np.where(active, price, np.nan)

    need = (np.isnan(raw) & active & obs[None, :])
    raw_act = np.where(active & obs[None, :], raw, np.nan)
    actual = _impute(raw_act, need, cfg.impute_weeks)
    actual = np.where(active & obs[None, :], actual, np.nan)

    # stockout proxy: causal zero-run length ending at t, trailing rate before the run started
    z = (actual == 0) & active
    n_s_, n_d = z.shape
    idx = np.where(~z, np.arange(n_d)[None, :], -1)
    last_nz = np.maximum.accumulate(idx, axis=1)
    run = np.arange(n_d)[None, :] - last_nz
    run = np.where(z, run, 0)
    fin = np.where(np.isfinite(actual), actual, 0.0)
    cs = np.concatenate([np.zeros((n_s_, 1)), np.cumsum(fin, axis=1)], axis=1)
    cc = np.concatenate([np.zeros((n_s_, 1)), np.cumsum(np.isfinite(actual), axis=1)], axis=1)
    end = np.clip(np.arange(n_d)[None, :] - run + 1, 0, n_d)  # run start = exclusive end of window
    start = np.clip(end - 28, 0, n_d)
    rr = np.arange(n_s_)[:, None]
    s = cs[rr, end] - cs[rr, start]
    c = cc[rr, end] - cc[rr, start]
    rate = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
    stock = z & (run >= cfg.stockout_min_run) & (rate >= cfg.stockout_min_rate) & obs[None, :]
    note("stockout_proxy_cells", int(stock.sum()),
         f"flagged (>= {cfg.stockout_min_run} consecutive zeros of a >= {cfg.stockout_min_rate}/day item); "
         "training value = pre-run rate")
    train = np.where(stock, rate, actual)

    regular = pd.DataFrame(price.T).rolling(56, min_periods=1).max().to_numpy().T
    promo = np.isfinite(price) & (price < cfg.promo_threshold * regular)
    exempt = ((cal["event_any"].to_numpy() | cal["event_eve"].to_numpy() | cal["peak_season"].to_numpy()) > 0)
    med = _rolling_past(actual, cfg.outlier_window, "median")
    sd = _rolling_past(actual, cfg.outlier_window, "std")
    scale = np.fmax(np.fmax(sd, np.sqrt(np.fmax(med, 1.0))), 1.0)
    cap = med + cfg.item_outlier_k * scale
    gross = (np.isfinite(cap) & (actual > cap) & ~exempt[None, :] & ~promo & obs[None, :])
    note("item_gross_error_cells", int(gross.sum()),
         f"capped in the training series at trailing median + {cfg.item_outlier_k:g} x scale "
         "(events, holiday season and promotions exempt)")
    train = np.where(gross, cap, train)

    act_obs = active[:, :n_obs]
    zero_share = np.divide(((actual[:, :n_obs] == 0) & act_obs).sum(axis=1), act_obs.sum(axis=1),
                           out=np.zeros(n_s), where=act_obs.sum(axis=1) > 0)
    note("intermittent_series", int((zero_share > 0.5).sum()),
         "kept; > 50% zero days while on sale (true zeros, not missing)")
    flags = {"imputed": need, "stockout": stock, "price_ffilled": pgap, "capped": gross, "promo": promo}
    data = CleanData(meta=meta, dates=dates, n_obs=n_obs, actual=actual, train=train, price=price,
                     regular_price=regular, active=active, promo=promo, cal=cal, flags=flags)
    return data, pd.DataFrame(rows)
