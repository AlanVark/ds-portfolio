"""Data contracts for raw facts, site master and policy events. Errors stop the run; warnings are reported."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import BUCKETS

FACT_COLUMNS = ["record_id", "site_id", "route_type", "event_ts_utc", "loaded_at", "packages",
                "labor_hours", *[f"{b}_cost" for b in BUCKETS]]
SITE_COLUMNS = ["site_id", "timezone"]
EVENT_COLUMNS = ["event_id", "event_name", "sites", "start_date"]


class DataContractError(ValueError):
    """Raised when inputs cannot support a valid diagnostic run."""


@dataclass
class ContractReport:
    n_rows: int
    n_sites_master: int
    n_sites_in_facts: int
    n_events: int
    min_event_ts: str
    max_event_ts: str
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DataContractError(f"{name}: missing required columns {missing}")


def _valid_zone(zone: str) -> bool:
    try:
        pd.Timestamp("2026-01-01", tz="UTC").tz_convert(zone)
        return True
    except Exception:  # noqa: BLE001 - any parse failure means the zone is unusable
        return False


def validate_inputs(facts: pd.DataFrame, sites: pd.DataFrame, events: pd.DataFrame) -> ContractReport:
    """Check raw inputs. Raises DataContractError on anything that would make results wrong silently."""
    _require(facts, FACT_COLUMNS, "facts")
    _require(sites, SITE_COLUMNS, "sites")
    _require(events, EVENT_COLUMNS, "events")
    if facts.empty:
        raise DataContractError("facts: no rows")
    if sites["site_id"].duplicated().any():
        raise DataContractError("sites: duplicate site_id in site master")
    bad_zone = [z for z in sites["timezone"].dropna().unique() if not _valid_zone(str(z))]
    if bad_zone or sites["timezone"].isna().any():
        raise DataContractError(f"sites: unknown or missing IANA timezone(s) {bad_zone}")
    for c in ("record_id", "site_id", "route_type", "event_ts_utc", "loaded_at"):
        if facts[c].isna().any():
            raise DataContractError(f"facts: {int(facts[c].isna().sum())} null values in '{c}'")
    for c in ("event_ts_utc", "loaded_at"):
        if not isinstance(facts[c].dtype, pd.DatetimeTZDtype):
            raise DataContractError(f"facts: '{c}' must be a timezone-aware (UTC) timestamp")
    unknown = sorted(set(facts["site_id"]) - set(sites["site_id"]))
    if unknown:
        raise DataContractError(f"facts: sites not in site master (no timezone to localise): {unknown[:5]}")
    num = ["packages", "labor_hours", *[f"{b}_cost" for b in BUCKETS]]
    arr = facts[num].to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise DataContractError("facts: non-finite numeric values")
    if (facts["packages"] < 0).any() or (facts["labor_hours"] < 0).any():
        raise DataContractError("facts: negative packages or labor hours")
    if (facts["loaded_at"] < facts["event_ts_utc"]).any():
        raise DataContractError("facts: loaded_at earlier than event_ts_utc (clock or join error)")
    warnings: list[str] = []
    neg = int((facts[[f"{b}_cost" for b in BUCKETS]] < 0).any(axis=1).sum())
    if neg:
        warnings.append(f"{neg} rows with a negative cost bucket (accounting reversals?)")
    absent = sorted(set(sites["site_id"]) - set(facts["site_id"]))
    if absent:
        warnings.append(f"sites in master with no facts at all: {absent}")
    for _, ev in events.iterrows():
        if str(ev["sites"]) != "ALL":
            missing = sorted(set(str(ev["sites"]).split(";")) - set(sites["site_id"]))
            if missing:
                raise DataContractError(f"events: {ev['event_id']} names unknown sites {missing}")
        try:
            pd.Timestamp(ev["start_date"])
        except ValueError as exc:
            raise DataContractError(f"events: bad start_date for {ev['event_id']}") from exc
    return ContractReport(
        n_rows=len(facts), n_sites_master=int(sites["site_id"].nunique()),
        n_sites_in_facts=int(facts["site_id"].nunique()), n_events=len(events),
        min_event_ts=str(facts["event_ts_utc"].min()), max_event_ts=str(facts["event_ts_utc"].max()),
        warnings=warnings)
