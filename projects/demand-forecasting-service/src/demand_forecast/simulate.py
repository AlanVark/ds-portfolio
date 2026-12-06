"""Synthetic generator that writes the M5 file schema, with known structure and planted data issues.

Demand per item-store-day is gamma-Poisson around a mean built from: store/item scale, trend, a weekly
profile, yearly seasonality, calendar events and a pre-Christmas season, SNAP days (FOODS), price
(regular-price steps and temporary promotions, constant elasticity), launches (structural zeros before
the first price week), discontinuations, intermittent low-volume items, stockouts, an unexpected
store-wide peak and a cold-start store. ``truth`` records every planted issue so tests can check
that cleaning finds exactly what was planted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import SimulationConfig

WEEKLY_PROFILE = np.array([0.88, 0.85, 0.85, 0.90, 1.05, 1.27, 1.20])  # Mon..Sun
EVENT_LIFT = {  # event name -> (type, {category: lift}); multiplied by holiday_lift
    "NewYear": ("National", {"*": -0.3}),
    "SuperBowl": ("Sporting", {"FOODS": 0.5}),
    "ValentinesDay": ("Cultural", {"HOBBIES": 0.3, "FOODS": 0.1}),
    "Easter": ("Religious", {"FOODS": 0.3, "HOBBIES": 0.2}),
    "IndependenceDay": ("National", {"FOODS": 0.5}),
    "LaborDay": ("National", {"FOODS": 0.3}),
    "Halloween": ("Cultural", {"HOBBIES": 0.6, "FOODS": 0.2}),
    "Thanksgiving": ("National", {"FOODS": 1.0, "HOUSEHOLD": 0.3}),
    "Christmas": ("National", {"*": -0.8}),
}
SNAP_DAYS = {"CA": set(range(1, 11)), "TX": {1, 3, 5, 6, 7, 9, 11, 12, 13, 15},
             "WI": {2, 3, 5, 6, 8, 9, 11, 12, 14, 15}}


@dataclass
class SimulatedM5:
    sales: pd.DataFrame
    calendar: pd.DataFrame
    prices: pd.DataFrame
    truth: dict = field(default_factory=dict)


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(y, month, day)


def _nth_weekday(y: int, month: int, weekday: int, n: int) -> date:
    d = date(y, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def event_dates(year: int) -> dict[date, str]:
    """Calendar events for one year (fixed rules; used by the generator only)."""
    return {
        date(year, 1, 1): "NewYear", _nth_weekday(year, 2, 6, 1): "SuperBowl",
        date(year, 2, 14): "ValentinesDay", _easter(year): "Easter",
        date(year, 7, 4): "IndependenceDay", _nth_weekday(year, 9, 0, 1): "LaborDay",
        date(year, 10, 31): "Halloween", _nth_weekday(year, 11, 3, 4): "Thanksgiving",
        date(year, 12, 25): "Christmas",
    }


def make_calendar(start: str, n_days: int, states: list[str]) -> pd.DataFrame:
    """An M5-format calendar.csv frame (weeks start on Saturday, wday 1 = Saturday)."""
    dates = pd.date_range(start, periods=n_days, freq="D")
    dow = dates.dayofweek.to_numpy()
    ws = dates - pd.to_timedelta((dow - 5) % 7, unit="D")
    yr = (ws + pd.Timedelta(days=6)).year.to_numpy()
    wsn = ws.to_numpy()
    first = pd.Series(wsn).groupby(yr).transform("min").to_numpy()
    ww = ((wsn - first) // np.timedelta64(7, "D")).astype(int) + 1
    ev = {}
    for y in range(dates[0].year, dates[-1].year + 1):
        ev.update(event_dates(y))
    names = [ev.get(d.date()) for d in dates]
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": 10000 + (yr % 100) * 100 + ww,
        "weekday": dates.day_name(),
        "wday": ((dow - 5) % 7) + 1,
        "month": dates.month,
        "year": dates.year,
        "d": [f"d_{i + 1}" for i in range(n_days)],
        "event_name_1": names,
        "event_type_1": [EVENT_LIFT[n][0] if n else None for n in names],
        "event_name_2": None,
        "event_type_2": None,
    })
    for s in sorted(set(states)):
        days = SNAP_DAYS.get(s, set(range(1, 11)))
        cal[f"snap_{s}"] = np.isin(dates.day, sorted(days)).astype(int)
    return cal


def _week_start_index(cal: pd.DataFrame) -> np.ndarray:
    """Day indices on which a new wm_yr_wk starts."""
    wk = cal["wm_yr_wk"].to_numpy()
    return np.flatnonzero(np.r_[True, wk[1:] != wk[:-1]])


def simulate_m5(cfg: SimulationConfig) -> SimulatedM5:
    """Generate sales (wide, d_1..d_N), calendar and weekly sell prices in the M5 schema."""
    rng = np.random.default_rng(cfg.seed)
    n, n_cal = cfg.n_days, cfg.n_days + cfg.future_days
    stores = list(cfg.stores) + ([cfg.cold_start.store] if cfg.cold_start else [])
    states = [s.rsplit("_", 1)[0] for s in stores]
    cal = make_calendar(cfg.start_date, n_cal, states)
    dates = pd.to_datetime(cal["date"])
    dow, doy = dates.dt.dayofweek.to_numpy(), dates.dt.dayofyear.to_numpy()
    week_codes = cal["wm_yr_wk"].to_numpy()
    wstarts = _week_start_index(cal)
    week_of_day = np.searchsorted(wstarts, np.arange(n_cal), side="right") - 1
    n_weeks = wstarts.size

    items = [(cat, dept, f"{dept}_{k + 1:03d}") for cat, depts in cfg.departments.items()
             for dept in depts for k in range(cfg.items_per_dept)]
    n_items = len(items)
    intermittent = rng.random(n_items) < cfg.intermittent_share
    base = np.where(intermittent, rng.uniform(0.08, 0.5, n_items), rng.lognormal(np.log(3.0), 0.7, n_items))
    p0 = np.round(rng.lognormal(np.log(4.0), 0.6, n_items), 1) + 0.08
    # catalogue-level launches / discontinuations, aligned to week starts (prices start/stop there)
    eligible_w = wstarts[(wstarts > 60) & (wstarts < int(0.7 * n))]
    launch = np.zeros(n_items, dtype=int)
    is_launch = rng.random(n_items) < cfg.launch_share
    launch[is_launch] = rng.choice(eligible_w, is_launch.sum())
    stop = np.full(n_items, n_cal, dtype=int)
    late_w = wstarts[(wstarts > int(0.5 * n)) & (wstarts < n - 90)]
    is_disc = (rng.random(n_items) < cfg.discontinue_share) & ~is_launch
    stop[is_disc] = rng.choice(late_w, is_disc.sum())

    series = []
    for s, st in zip(stores, states, strict=True):
        for i, (cat, dept, item) in enumerate(items):
            series.append((i, cat, dept, item, s, st))
    n_s = len(series)
    item_ix = np.array([r[0] for r in series])
    cat_of = np.array([r[1] for r in series])
    store_of = np.array([r[4] for r in series])
    state_of = np.array([r[5] for r in series])
    store_scale = {s: rng.lognormal(0, 0.25) for s in stores}
    s_scale = np.array([store_scale[s] for s in store_of]) * rng.lognormal(0, 0.3, n_s)

    # weekly prices: regular steps + promotions
    reg = np.repeat(p0[:, None], n_weeks, axis=1)
    for i in range(n_items):
        for w in rng.choice(np.arange(8, n_weeks - 4), rng.integers(0, 3), replace=False):
            reg[i, w:] *= 1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
    wprice = reg[item_ix].copy()
    promo_w = rng.random((n_s, n_weeks)) < cfg.promo_rate
    wprice[promo_w] *= 1 - cfg.promo_discount
    wprice = np.round(wprice, 2)
    s_launch, s_stop = launch[item_ix].copy(), stop[item_ix].copy()
    cold_rows = np.zeros(n_s, dtype=bool)
    if cfg.cold_start:
        cold_rows = store_of == cfg.cold_start.store
        cs_day = int(wstarts[np.searchsorted(wstarts, n - cfg.cold_start.launch_days_before_end)])
        s_launch[cold_rows] = np.maximum(s_launch[cold_rows], cs_day)
    active = (np.arange(n_cal)[None, :] >= s_launch[:, None]) & (np.arange(n_cal)[None, :] < s_stop[:, None])
    price = wprice[:, week_of_day]

    # mean demand
    t = np.arange(n_cal)
    weekly = 1 + cfg.weekly_amplitude * (WEEKLY_PROFILE[dow] - 1)
    phase = {"FOODS": 0.0, "HOBBIES": 1.0, "HOUSEHOLD": 2.0}
    lam = s_scale[:, None] * base[item_ix][:, None] * (1 + cfg.trend_per_year) ** (t / 365.0)[None, :]
    lam = lam * weekly[None, :]
    ph = np.array([phase.get(c, 0.5) for c in cat_of])
    lam = lam * (1 + cfg.yearly_amplitude * np.sin(2 * np.pi * (doy[None, :] - 80) / 365.25 + ph[:, None]))
    ev_mult = np.ones((n_s, n_cal))
    names = cal["event_name_1"].to_numpy()
    for j in np.flatnonzero(pd.notna(names)):
        _typ, lifts = EVENT_LIFT[names[j]]
        for c in np.unique(cat_of):
            lift = lifts.get(c, lifts.get("*", 0.0))
            if names[j] in ("Christmas", "NewYear"):
                ev_mult[cat_of == c, j] *= 1 + lift
            else:
                ev_mult[cat_of == c, j] *= 1 + cfg.holiday_lift * lift
                if names[j] == "Thanksgiving" and j > 0:
                    ev_mult[cat_of == c, j - 1] *= 1 + 0.5 * cfg.holiday_lift * lift
    md = dates.dt.month.to_numpy() * 100 + dates.dt.day.to_numpy()
    season = (md >= 1120) & (md <= 1224)
    ramp = np.where(season, np.clip((dates.dt.dayofyear.to_numpy() - 324) / 33.0, 0, 1), 0.0)
    gift = np.where(cat_of == "FOODS", 0.15, 0.35)
    ev_mult *= 1 + gift[:, None] * ramp[None, :]
    lam = lam * ev_mult
    snap = np.stack([cal[f"snap_{st}"].to_numpy() for st in state_of])
    lam = lam * np.where((cat_of == "FOODS")[:, None] & (snap == 1), 1.12, 1.0)
    lam = lam * (price / p0[item_ix][:, None]) ** (-cfg.elasticity)
    if cfg.cold_start and cfg.cold_start.ramp_days > 0:
        since = (t[None, :] - s_launch[:, None]).astype(float)
        ramp_up = np.clip(0.5 + 0.5 * since / cfg.cold_start.ramp_days, 0.5, 1)
        lam = np.where(cold_rows[:, None], lam * ramp_up, lam)
    truth: dict = {"stores": stores, "cold_start_store": cfg.cold_start.store if cfg.cold_start else None}
    if cfg.unexpected_peak:
        p = cfg.unexpected_peak
        d0 = n - p.days_before_end
        lam[store_of == p.store, d0:d0 + p.length] *= p.multiplier
        truth["unexpected_peak"] = {"store": p.store, "start": str(dates.iloc[d0].date()),
                                    "days": [str(dates.iloc[d0 + k].date()) for k in range(p.length)]}
    lam = np.where(active, lam, 0.0)
    g = rng.gamma(cfg.dispersion, 1.0 / cfg.dispersion, size=lam.shape)
    sales = rng.poisson(lam * g)[:, :n].astype(float)

    issues: dict = {}
    if cfg.inject_issues:
        promo_day = promo_w[:, week_of_day][:, :n]
        prot = (season[:n] | pd.notna(names[:n]), wstarts, promo_day)
        issues = _inject(sales, lam[:, :n], active[:, :n], prot, cfg, rng)
    truth.update(issues)
    truth["launch_series"] = int(((s_launch > 0) & ~cold_rows).sum())
    truth["discontinued_series"] = int((s_stop < n).sum())
    truth["intermittent_items"] = int(intermittent.sum())

    ids = [f"{r[3]}_{r[4]}_evaluation" for r in series]
    dcols = [f"d_{i + 1}" for i in range(n)]
    wide = pd.DataFrame(sales, columns=dcols)
    meta = pd.DataFrame({"id": ids, "item_id": [r[3] for r in series], "dept_id": [r[2] for r in series],
                         "cat_id": cat_of, "store_id": store_of, "state_id": state_of})
    sales_df = pd.concat([meta, wide], axis=1)
    if cfg.inject_issues:
        drop = [f"d_{d + 1}" for d in issues["gap_days"]]
        sales_df = sales_df.drop(columns=drop)
        dup_rows = sales_df.iloc[rng.choice(n_s, cfg.n_duplicate_rows, replace=False)]
        sales_df = pd.concat([sales_df, dup_rows], ignore_index=True)

    # price rows only while the item is on sale (launch week .. stop week), like M5
    wk_active = np.zeros((n_s, n_weeks), dtype=bool)
    for w in range(n_weeks):
        wk_active[:, w] = active[:, wstarts[w]:(wstarts[w + 1] if w + 1 < n_weeks else n_cal)].any(axis=1)
    if cfg.inject_issues:
        for r, w in issues["price_gap_cells"]:
            wk_active[r, w] = False
    rr, ww = np.nonzero(wk_active)
    prices = pd.DataFrame({"store_id": store_of[rr], "item_id": [series[r][3] for r in rr],
                           "wm_yr_wk": week_codes[wstarts[ww]], "sell_price": wprice[rr, ww]})
    if cfg.inject_issues:
        truth["price_gap_cells"] = [[int(r), int(week_codes[wstarts[w]])]
                                    for r, w in issues["price_gap_cells"]]
    return SimulatedM5(sales=sales_df, calendar=cal, prices=prices, truth=truth)


def _inject(sales, lam, active, protected, cfg, rng) -> dict:
    """Plant data issues in place; return their exact positions."""
    wstarts, promo_day = protected[1], protected[2]
    protected = protected[0]
    n_s, n = sales.shape
    used = np.zeros_like(active)
    gap_days = sorted(rng.choice(np.arange(30, n // 2), cfg.n_gap_days, replace=False).tolist())
    used[:, gap_days] = True
    used[:, n - 70:] = True  # keep the backtest tail free of injected cell errors
    used |= ~active
    out: dict = {"gap_days": [int(d) for d in gap_days]}

    stock = []
    mean_lam = np.where(active, lam, np.nan)
    n_act = active.sum(axis=1)
    avg_lam = np.divide(np.nansum(mean_lam, axis=1), n_act, out=np.zeros(n_s), where=n_act > 0)
    big = np.flatnonzero(avg_lam >= 3.0)
    for r in rng.choice(big, min(cfg.n_stockouts, big.size), replace=False):
        start = int(rng.integers(120, n - 150))
        length = int(rng.integers(10, 15))
        if any(start <= g < start + length for g in gap_days):
            start += 30 if start + 30 < n - 150 else -30
        if not active[r, start - 40:start + length].all():
            continue
        sales[r, start:start + length] = 0.0
        used[r, start - 35:start + length + 35] = True
        stock.append([int(r), start, length])
    out["stockouts"] = stock

    def pick(k: int, extra_block: np.ndarray | None = None) -> list[tuple[int, int]]:
        block = used | (extra_block if extra_block is not None else False)
        cand = np.argwhere(~block)
        sel = cand[rng.choice(len(cand), k, replace=False)]
        for r, d in sel:
            used[r, max(0, d - 35):d + 36] = True  # keep imputation/outlier windows clean
        return [(int(r), int(d)) for r, d in sel]

    hi = np.broadcast_to(protected[None, :], used.shape) | (lam < 2.0) | promo_day
    gross = pick(cfg.n_gross_errors, hi)
    for r, d in gross:
        sales[r, d] = float(np.round(60 * lam[r, d] + 150))
    neg = pick(cfg.n_negative_cells)
    for r, d in neg:
        sales[r, d] = -float(rng.integers(1, 4))
    miss = pick(cfg.n_missing_cells)
    for r, d in miss:
        sales[r, d] = np.nan
    out.update(gross_errors=gross, negative_cells=neg, missing_cells=miss)

    # price gaps: interior weeks of an item's life, fully inside the sales range
    gaps = []
    tries = 0
    n_w = int(np.searchsorted(wstarts, n)) - 1
    while len(gaps) < cfg.n_price_gaps and tries < 5000:
        tries += 1
        r = int(rng.integers(0, n_s))
        w = int(rng.integers(10, max(11, n_w - 12)))
        a, b = int(wstarts[w - 1]), int(wstarts[w + 2])
        if not active[r, a:b].all() or (r, w) in gaps:
            continue
        gaps.append((r, w))
    out["price_gap_cells"] = gaps
    return out
