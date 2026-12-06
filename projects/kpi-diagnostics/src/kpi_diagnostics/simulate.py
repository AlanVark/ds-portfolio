"""Synthetic operational facts with planted drivers of known size and a truth table.

The generator works in two layers:

* ``expected_facts`` gives noise-free expected packages and bucket costs per site x route type x local
  business date, with any subset of the planted drivers switched on. The truth table is computed from this
  layer, so every injected contribution is known exactly.
* ``simulate_dataset`` draws noisy route batches from the all-drivers expectation, stamps them in UTC,
  and then injects data defects (duplicates, restatements, late loads, a site outage, zero-volume days).

Drivers switch on at the first day of the comparison period.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .config import BUCKETS, ROUTE_TYPES, Config
from .decompose import SegmentArrays, metric_shapley, rate_at_constant_mix, simpson_check
from .evidence import did_att

DRIVERS = ("mix_shift", "labor_efficiency", "fuel_reprice", "site_policy", "reclass", "labor_spikes")
TIMEZONES = ("America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles",
             "America/Phoenix")
_BASE_PKGS = {"urban": 4500.0, "suburban": 3500.0, "rural": 1500.0, "same_day": 500.0}
_RATES = {  # $ per package at site multiplier 1.0
    "labor": {"urban": 1.00, "suburban": 1.45, "rural": 2.30, "same_day": 3.00},
    "fuel": {"urban": 0.22, "suburban": 0.38, "rural": 0.70, "same_day": 0.80},
    "fleet": {"urban": 0.27, "suburban": 0.40, "rural": 0.68, "same_day": 0.90},
    "other": {"urban": 0.10, "suburban": 0.12, "rural": 0.20, "same_day": 0.35},
}
_FLEET_FIXED_SHARE = 0.10   # share of fleet cost that is a daily lease, independent of volume
_DOW_VOLUME = np.array([0.70, 1.12, 1.08, 1.05, 1.03, 1.04, 0.98])   # Sunday first
_DOW_LABOR = np.array([1.06, 1.0, 1.0, 1.0, 1.0, 1.0, 1.06])         # weekend premium
COST_COLS = [f"{b}_cost" for b in BUCKETS]


@dataclass
class SimulatedData:
    facts: pd.DataFrame          # raw route batches as delivered (with defects)
    sites: pd.DataFrame          # site master: site_id, timezone, region
    events: pd.DataFrame         # policy events
    expected: pd.DataFrame       # noise-free daily expectation, all drivers on
    truth: dict = field(default_factory=dict)


def _site_frame(cfg: Config) -> pd.DataFrame:
    s = cfg.simulation
    rng = np.random.default_rng(s.seed + 1)
    n = s.n_sites
    return pd.DataFrame({
        "site_id": [f"S{i:02d}" for i in range(1, n + 1)],
        "timezone": [TIMEZONES[i % len(TIMEZONES)] for i in range(n)],
        "region": [("east", "central", "mountain", "west", "west")[i % 5] for i in range(n)],
        "size": 0.7 + 0.6 * rng.random(n),
        "cost_mult": 0.88 + 0.24 * rng.random(n),
        "wage": 22.0 + 4.0 * rng.random(n),
    })


def _planted(cfg: Config) -> dict:
    s = cfg.simulation
    c0 = cfg.data.comparison_period[0]
    rng = np.random.default_rng(s.seed + 2)
    reclass_dates = [c0 + timedelta(days=10 + i) for i in range(s.reclass_days)]
    zero_dates = [c0 + timedelta(days=2 + i) for i in range(s.zero_volume_days)]
    end = s.start_date + timedelta(days=s.n_days - 1)
    outage_dates = [end - timedelta(days=i) for i in range(s.outage_days)] if s.outage_site else []
    excluded = set(s.policy_sites) | {s.reclass_site, s.zero_volume_site, s.outage_site}
    pool = [f"S{i:02d}" for i in range(1, s.n_sites + 1) if f"S{i:02d}" not in excluded]
    n_comp = (cfg.data.comparison_period[1] - c0).days + 1
    spike_sites = rng.choice(pool, size=min(s.n_spikes, len(pool)), replace=False)
    spike_days = rng.choice(np.arange(14, n_comp - 1), size=len(spike_sites), replace=False)
    spikes = [(str(a), c0 + timedelta(days=int(d))) for a, d in zip(spike_sites, spike_days, strict=True)]
    return {"change_date": c0, "reclass_dates": reclass_dates, "zero_dates": zero_dates,
            "outage_dates": outage_dates, "spikes": spikes}


def expected_facts(cfg: Config, active: frozenset | set | None = None) -> pd.DataFrame:
    """Noise-free daily expectation per site x route x business date with the given drivers active."""
    s = cfg.simulation
    active = set(DRIVERS) if active is None else set(active)
    if s.scenario == "clean":
        active = set()
    pl = _planted(cfg)
    sites = _site_frame(cfg)
    dates = pd.date_range(s.start_date, periods=s.n_days, freq="D")
    grid = pd.MultiIndex.from_product([sites["site_id"], list(ROUTE_TYPES), dates],
                                      names=["site_id", "route_type", "business_date"]).to_frame(index=False)
    g = grid.merge(sites, on="site_id", how="left")
    t = (g["business_date"] - dates[0]).dt.days.to_numpy()
    dow = ((g["business_date"].dt.dayofweek.to_numpy() + 1) % 7)   # Sunday = 0
    post = (g["business_date"] >= pd.Timestamp(pl["change_date"])).to_numpy()
    route = g["route_type"].to_numpy()
    base = np.array([_BASE_PKGS[r] for r in route])
    pk = base * g["size"].to_numpy() * _DOW_VOLUME[dow] * np.exp(s.growth_per_day * t)
    if "mix_shift" in active:
        shift = np.array([s.route_shift[r] for r in route])
        pk = np.where(post, pk * shift, pk)
    site = g["site_id"].to_numpy()
    dkey = g["business_date"].dt.date.to_numpy()
    zero = (site == s.zero_volume_site) & (route == "same_day") & np.isin(dkey, pl["zero_dates"])
    if s.scenario == "planted":
        pk = np.where(zero, 0.0, pk)
    cm = g["cost_mult"].to_numpy()
    rate = {b: np.array([_RATES[b][r] for r in route]) * cm for b in BUCKETS}
    labor_mult = _DOW_LABOR[dow].copy()
    adj = np.zeros(len(g))
    if "labor_efficiency" in active:
        adj += np.where(post, s.labor_efficiency, 0.0)
    if "site_policy" in active:
        adj += np.where(post & np.isin(site, s.policy_sites), s.policy_labor_effect, 0.0)
    labor_mult = labor_mult * (1.0 + adj)
    if "labor_spikes" in active:
        for sid, d in pl["spikes"]:
            labor_mult = np.where((site == sid) & (dkey == d), labor_mult * 1.6, labor_mult)
    fuel_mult = np.where(post, 1.0 + s.fuel_reprice, 1.0) if "fuel_reprice" in active else np.ones(len(g))
    base_scale = base * g["size"].to_numpy()          # fixed lease sized on typical (base) volume
    fleet_fixed = _FLEET_FIXED_SHARE * rate["fleet"] * base_scale
    out = g[["site_id", "route_type", "business_date"]].copy()
    out["packages"] = pk
    out["labor_cost"] = pk * rate["labor"] * labor_mult
    out["fuel_cost"] = pk * rate["fuel"] * fuel_mult
    out["fleet_cost"] = pk * rate["fleet"] * (1 - _FLEET_FIXED_SHARE) + fleet_fixed
    out["other_cost"] = pk * rate["other"]
    if "reclass" in active:
        m = (site == s.reclass_site) & np.isin(dkey, pl["reclass_dates"])
        moved = np.where(m, out["fleet_cost"].to_numpy() * s.reclass_share, 0.0)
        out["fleet_cost"] = out["fleet_cost"].to_numpy() - moved
        out["other_cost"] = out["other_cost"].to_numpy() + moved
    out["labor_hours"] = out["labor_cost"] / g["wage"].to_numpy()
    return out


def _period_rate(exp: pd.DataFrame, period: tuple[date, date], sites: list[str]) -> float:
    d = exp["business_date"].dt.date
    m = (d >= period[0]) & (d <= period[1]) & exp["site_id"].isin(sites)
    sub = exp.loc[m]
    return float(sub[COST_COLS].to_numpy().sum() / sub["packages"].sum())


def driver_truth(cfg: Config, sites: list[str]) -> dict:
    """Exact Shapley contributions of each planted driver to the expected change (like-for-like sites)."""
    base = _period_rate(expected_facts(cfg, set()), cfg.data.base_period, sites)
    cache: dict[frozenset, float] = {}

    def f(coal: frozenset) -> float:
        if coal not in cache:
            cache[coal] = _period_rate(expected_facts(cfg, coal), cfg.data.comparison_period, sites)
        return cache[coal]

    n = len(DRIVERS)
    phi = {}
    for d in DRIVERS:
        others = [x for x in DRIVERS if x != d]
        val = 0.0
        for k in range(n):
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            for sub in combinations(others, k):
                s0 = frozenset(sub)
                val += w * (f(s0 | {d}) - f(s0))
        phi[d] = val
    full = f(frozenset(DRIVERS))
    drift = f(frozenset()) - base
    att = full - f(frozenset(set(DRIVERS) - {"site_policy"}))
    return {"base_rate": base, "comparison_rate": full, "total_change": full - base,
            "baseline_drift": drift, "drivers": phi, "policy_att_on_metric": att}


def oracle(cfg: Config, exp: pd.DataFrame, sites: list[str]) -> dict:
    """The estimators applied to the noise-free expectation: the estimand each estimate should recover."""
    d = exp["business_date"].dt.date
    parts = {}
    for name, (p0, p1) in (("base", cfg.data.base_period), ("comparison", cfg.data.comparison_period)):
        m = (d >= p0) & (d <= p1) & exp["site_id"].isin(sites)
        parts[name] = exp.loc[m].groupby(["site_id", "route_type"])[["packages", *COST_COLS]].sum()
    idx = parts["base"].index.union(parts["comparison"].index)
    g0 = parts["base"].reindex(idx, fill_value=0.0)
    g1 = parts["comparison"].reindex(idx, fill_value=0.0)
    a = SegmentArrays(site=idx.get_level_values(0).to_numpy(), route=idx.get_level_values(1).to_numpy(),
                      buckets=list(BUCKETS), n0=g0["packages"].to_numpy(float),
                      n1=g1["packages"].to_numpy(float), c0=g0[COST_COLS].to_numpy(float),
                      c1=g1[COST_COLS].to_numpy(float))
    sh = metric_shapley(a)
    f = sh["factors"]
    simp = simpson_check(a, "route_type")
    return {"total_change": sh["total_change"], "shapley": f, "mix": f["site_mix"] + f["route_mix"],
            "rate_constant_mix": rate_at_constant_mix(a)["usd_per_package"],
            "did_att_metric": did_att(a, list(cfg.simulation.policy_sites))["att_metric"],
            "simpson_reversal": simp["reversal"],
            "route_changes": {g["group"]: g["change"] for g in simp["groups"]}}


def _batches(exp: pd.DataFrame, cfg: Config, sites: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Split each expected segment-day into a day and a night batch with noisy values and UTC stamps."""
    s = cfg.simulation
    n = len(exp)
    pk = exp["packages"].to_numpy()
    real = np.round(pk * np.clip(1 + s.noise_volume * rng.standard_normal(n), 0.5, 1.5))
    ratio = np.where(pk > 0, np.divide(real, pk, out=np.zeros(n), where=pk > 0), 1.0)
    day = exp[["site_id", "route_type", "business_date"]].copy()
    day_pk = np.round(real * 0.55)
    vals = {"packages": (day_pk, real - day_pk)}
    for c in [*COST_COLS, "labor_hours"]:
        noise = 1 + s.noise_cost * rng.standard_normal(n) if c != "labor_hours" else 1.0
        v = exp[c].to_numpy() * ratio * noise
        vals[c] = (v * 0.55, v * 0.45)
    if "labor_hours" in vals:   # keep hours consistent with the noisy labor cost
        lc = vals["labor_cost"][0] + vals["labor_cost"][1]
        base_lc = exp["labor_cost"].to_numpy() * ratio
        scale = np.divide(lc, base_lc, out=np.ones(n), where=base_lc > 0)
        vals["labor_hours"] = (vals["labor_hours"][0] * scale, vals["labor_hours"][1] * scale)
    parts = []
    for i, shift in enumerate(("day", "night")):
        b = day.copy()
        for c, pair in vals.items():
            b[c] = pair[i]
        b["shift"] = shift
        parts.append(b)
    out = pd.concat(parts, ignore_index=True)
    m = len(out)
    minutes = np.where(out["shift"].to_numpy() == "day", 15 * 60 + rng.integers(-60, 61, m),
                       23 * 60 + 20 + rng.integers(0, 36, m))
    local = out["business_date"] + pd.to_timedelta(minutes, unit="m")
    pieces = []
    for sid, zone in zip(sites["site_id"], sites["timezone"], strict=True):
        loc = local[out["site_id"] == sid]
        pieces.append(loc.dt.tz_localize(zone).dt.tz_convert("UTC"))
    utc = pd.concat(pieces).sort_index()
    out["event_ts_utc"] = utc
    out["loaded_at"] = utc + pd.to_timedelta(240 + rng.integers(0, 181, m), unit="m")
    out["record_id"] = (out["site_id"] + "-" + out["route_type"] + "-"
                        + out["business_date"].dt.strftime("%Y%m%d") + "-" + out["shift"])
    return out


def simulate_dataset(cfg: Config) -> SimulatedData:
    """Generate raw facts with defects, master data, events and the truth table (seeded, deterministic)."""
    s = cfg.simulation
    rng = np.random.default_rng(s.seed)
    sites = _site_frame(cfg)
    exp = expected_facts(cfg)
    raw = _batches(exp, cfg, sites, rng)
    pl = _planted(cfg)
    planted = s.scenario == "planted"
    end = pd.Timestamp(s.start_date + timedelta(days=s.n_days - 1))
    if planted:
        # restatements: preliminary load missed 10% of labor; the correction arrives 2-5 days later
        k = rng.random(len(raw)) < s.restatement_rate
        prelim = raw.loc[k].copy()
        prelim["labor_cost"] = prelim["labor_cost"] * 0.9
        prelim["labor_hours"] = prelim["labor_hours"] * 0.9
        raw.loc[k, "loaded_at"] = raw.loc[k, "loaded_at"] + pd.to_timedelta(
            rng.integers(2, 6, int(k.sum())), unit="D")
        raw = pd.concat([raw, prelim], ignore_index=True)
        # late arrivals: a share of the last week's batches load three days after the period closes
        recent = raw["event_ts_utc"] >= (end - pd.Timedelta(days=6)).tz_localize("UTC")
        late = recent.to_numpy() & (rng.random(len(raw)) < s.late_rate)
        raw.loc[late, "loaded_at"] = (end + pd.Timedelta(days=3, hours=9)).tz_localize("UTC")
        # site outage: the feed never delivers these days
        if s.outage_site:
            outage = [pd.Timestamp(d) for d in pl["outage_dates"]]
            drop = (raw["site_id"] == s.outage_site) & raw["business_date"].isin(outage)
            raw = raw.loc[~drop]
        # exact duplicates (re-sent files)
        dup = raw.sample(frac=s.duplicate_rate, random_state=s.seed)
        raw = pd.concat([raw, dup], ignore_index=True)
    raw = raw.sample(frac=1.0, random_state=s.seed + 3).reset_index(drop=True)
    cols = ["record_id", "site_id", "route_type", "shift", "event_ts_utc", "loaded_at", "packages",
            "labor_hours", *COST_COLS]
    raw = raw[cols]
    events = pd.DataFrame({
        "event_id": ["EV1", "EV2"],
        "event_name": ["new_sort_process", "fuel_contract_reprice"],
        "sites": [";".join(s.policy_sites), "ALL"],
        "start_date": [pl["change_date"].isoformat()] * 2,
        "description": ["New sort process at selected sites", "Network-wide fuel contract repricing"],
    })
    like_for_like = [x for x in sites["site_id"] if not (planted and x == s.outage_site)]
    truth = driver_truth(cfg, like_for_like) if planted else {}
    if planted:
        truth["oracle"] = oracle(cfg, exp, like_for_like)
        exp_all = expected_facts(cfg)
        d = exp_all["business_date"].dt.date
        m = (exp_all["site_id"] == s.reclass_site) & d.isin(pl["reclass_dates"])
        moved = float((expected_facts(cfg, set(DRIVERS) - {"reclass"}).loc[m, "fleet_cost"]
                       * s.reclass_share).sum())
        truth.update({
            "like_for_like_sites": like_for_like,
            "outage_site": s.outage_site,
            "policy_sites": list(s.policy_sites),
            "reclass": {"site": s.reclass_site, "dates": [x.isoformat() for x in pl["reclass_dates"]],
                        "from": "fleet", "to": "other", "amount_usd": moved},
            "spikes": [[a, b.isoformat()] for a, b in pl["spikes"]],
            "zero_volume": {"site": s.zero_volume_site, "route_type": "same_day",
                            "dates": [x.isoformat() for x in pl["zero_dates"]]},
            "simpson_grain": "route_type",
            "planted_params": {"route_shift": dict(s.route_shift), "labor_efficiency": s.labor_efficiency,
                               "fuel_reprice": s.fuel_reprice, "policy_labor_effect": s.policy_labor_effect,
                               "reclass_share": s.reclass_share},
        })
    return SimulatedData(facts=raw, sites=sites[["site_id", "timezone", "region"]], events=events,
                         expected=exp, truth=truth)
