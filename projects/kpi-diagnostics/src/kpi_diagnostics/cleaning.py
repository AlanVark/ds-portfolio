"""Explicit, logged cleaning: as-of snapshot -> dedupe -> restatements -> local business date ->
grain aggregation -> zero denominators -> site coverage (like-for-like).

Every rule appends one row to the cleaning log with the number of rows it touched, so a reviewer can see
exactly what changed between the raw feed and the metric inputs.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .config import BUCKETS, DataConfig

log = logging.getLogger("kpi_diagnostics")
COSTS = [f"{b}_cost" for b in BUCKETS]
GRAIN = ["site_id", "business_date", "route_type"]


@dataclass
class CleanResult:
    daily: pd.DataFrame                      # one row per site x business_date x route_type
    log: list[dict] = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)


def _entry(rule: str, rows_in: int, affected: int, action: str) -> dict:
    return {"rule": rule, "rows_in": int(rows_in), "rows_affected": int(affected), "action": action}


def as_of(facts: pd.DataFrame, snapshot_ts: pd.Timestamp | None) -> pd.DataFrame:
    """Rows that had been loaded at the snapshot time. Re-running with the same snapshot is reproducible."""
    if snapshot_ts is None:
        return facts
    return facts.loc[facts["loaded_at"] <= snapshot_ts]


def snapshot_id(visible: pd.DataFrame, snapshot_ts: pd.Timestamp | None) -> str:
    """Stable id of what was visible at the snapshot: cutoff + sorted (record_id, loaded_at) pairs."""
    h = hashlib.sha256(str(snapshot_ts).encode())
    keys = visible[["record_id", "loaded_at"]].astype(str).sort_values(["record_id", "loaded_at"])
    h.update("\n".join(keys["record_id"] + "|" + keys["loaded_at"]).encode())
    return h.hexdigest()[:12]


def local_business_date(ts_utc: pd.Series, site_ids: pd.Series, sites: pd.DataFrame) -> pd.Series:
    """Convert UTC event timestamps to the site's local calendar date (DST-aware, per IANA zone)."""
    zones = dict(zip(sites["site_id"], sites["timezone"], strict=True))
    out = pd.Series(pd.NaT, index=ts_utc.index, dtype="datetime64[ns]")
    parts = []
    for sid, zone in zones.items():
        m = site_ids == sid
        if m.any():
            loc = ts_utc[m].dt.tz_convert(zone).dt.tz_localize(None).dt.normalize()
            parts.append(loc.astype("datetime64[ns]"))
    if parts:
        out = pd.concat(parts).reindex(ts_utc.index)
    return out


def assign_period(d: pd.Series, cfg: DataConfig) -> pd.Series:
    """Label each business date base / comparison / history / outside."""
    dd = d.dt.date
    (b0, b1), (c0, c1) = cfg.base_period, cfg.comparison_period
    lab = np.where((dd >= b0) & (dd <= b1), "base",
                   np.where((dd >= c0) & (dd <= c1), "comparison",
                            np.where(dd < b0, "history", "outside")))
    return pd.Series(lab, index=d.index)


def _n_days(p: tuple[date, date]) -> int:
    return (p[1] - p[0]).days + 1


def clean(facts: pd.DataFrame, sites: pd.DataFrame, cfg: DataConfig) -> CleanResult:
    """Run every cleaning rule and return the grain-level daily table plus the cleaning log."""
    steps: list[dict] = []
    snap = pd.Timestamp(cfg.snapshot_ts) if cfg.snapshot_ts is not None else None
    n0 = len(facts)
    vis = as_of(facts, snap)
    steps.append(_entry("loaded after snapshot (as-of)", n0, n0 - len(vis),
                        "excluded; picked up by a later snapshot"))
    sid = snapshot_id(vis, snap)

    n1 = len(vis)
    vis = vis.drop_duplicates()
    steps.append(_entry("exact duplicate rows", n1, n1 - len(vis), "dropped"))

    n2 = len(vis)
    vis = vis.sort_values(["record_id", "loaded_at"]).drop_duplicates("record_id", keep="last")
    steps.append(_entry("superseded versions (restatements)", n2, n2 - len(vis),
                        "latest version as of snapshot kept"))

    vis = vis.copy()
    vis["business_date"] = local_business_date(vis["event_ts_utc"], vis["site_id"], sites)
    utc_date = vis["event_ts_utc"].dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    differs = int((utc_date != vis["business_date"]).sum())
    steps.append(_entry("UTC date differs from local business date", len(vis), differs,
                        "re-dated to site-local business date"))

    agg = (vis.groupby(GRAIN, as_index=False)
           .agg(packages=("packages", "sum"), labor_hours=("labor_hours", "sum"),
                **{c: (c, "sum") for c in COSTS}, n_batches=("record_id", "size")))
    agg["total_cost"] = agg[COSTS].sum(axis=1)
    agg["period"] = assign_period(agg["business_date"], cfg)
    zero = agg["packages"] <= 0
    agg["zero_denominator"] = zero
    agg["cost_without_volume"] = zero & (agg["total_cost"] > 0)
    steps.append(_entry("zero-package segment-days", len(agg), int(zero.sum()),
                        "kept in cost totals; daily rate set to null, not 0 or inf"))

    # coverage per site and period (like-for-like site set)
    in_p = agg[agg["period"].isin(["base", "comparison"])]
    days = in_p.groupby(["site_id", "period"])["business_date"].nunique().unstack(fill_value=0)
    days = days.reindex(index=sites["site_id"], columns=["base", "comparison"], fill_value=0)
    need = {"base": _n_days(cfg.base_period), "comparison": _n_days(cfg.comparison_period)}
    cov = days / pd.Series(need)
    low = cov.min(axis=1) < cfg.min_site_coverage
    excluded = sorted(cov.index[low].tolist())
    absent = sorted(set(sites["site_id"]) - set(agg["site_id"]))
    agg["included"] = ~agg["site_id"].isin(excluded)
    steps.append(_entry(f"site coverage < {cfg.min_site_coverage:.0%} in a period", len(agg),
                        int((~agg["included"]).sum()), f"site excluded from both periods: {excluded}"))

    n_routes = agg["route_type"].nunique()
    seg_days = in_p.groupby(["site_id", "business_date"]).size()
    missing_seg = int((n_routes - seg_days).clip(lower=0).sum())
    flags = {
        "excluded_sites": excluded,
        "absent_sites": absent,
        "site_coverage": {s: {k: round(float(v), 4) for k, v in row.items()} for s, row in cov.iterrows()},
        "zero_denominator_segment_days": int(zero.sum()),
        "cost_without_volume_segment_days": int(agg["cost_without_volume"].sum()),
        "missing_segment_days_in_periods": missing_seg,
        "late_rows_excluded": int(n0 - len(as_of(facts, snap))),
        "duplicates_dropped": int(n1 - n2),
        "restatements_resolved": int(n2 - len(vis)),
        "utc_date_differs": differs,
    }
    for e in steps:
        log.info("cleaning: %s -> %d affected", e["rule"], e["rows_affected"])
    snapshot = {"snapshot_ts": None if snap is None else snap.isoformat(), "snapshot_id": sid,
                "rows_visible": int(n1), "rows_raw": int(n0)}
    return CleanResult(daily=agg.sort_values(GRAIN).reset_index(drop=True), log=steps, flags=flags,
                       snapshot=snapshot)


def naive_daily(facts: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """What a quick query would do: no dedupe, every version summed, UTC dates, all sites kept.

    Used only to show how much the cleaning rules matter; never used for conclusions.
    """
    f = facts.copy()
    f["business_date"] = f["event_ts_utc"].dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    agg = f.groupby(GRAIN, as_index=False)[["packages", "labor_hours", *COSTS]].sum()
    agg["total_cost"] = agg[COSTS].sum(axis=1)
    agg["period"] = assign_period(agg["business_date"], cfg)
    agg["zero_denominator"] = agg["packages"] <= 0
    agg["included"] = True
    return agg
