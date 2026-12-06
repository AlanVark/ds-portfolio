"""Input tables: synthetic sample network, explicit cleaning, data contract and derived parameters."""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ModelConfig

log = logging.getLogger("fleet_opt")

VEHICLE_COLUMNS = ["type", "fixed_cost", "cost_per_km", "cost_per_hour", "capacity", "range_km",
                   "speed_kmh", "available", "is_ev", "charge_hours", "max_oneway_km", "load_hours"]
ZONE_COLUMNS = ["zone", "x_km", "y_km", "demand_p50", "demand_p90", "window_start_h", "window_end_h",
                "chargers", "intra_km_per_trip", "service_min_per_unit"]


class DataContractError(ValueError):
    """Input tables cannot support a valid plan (CLI exit code 2)."""


class InfeasibleInputError(ValueError):
    """Input is well-formed but no plan can satisfy the hard constraints (CLI exit code 3).

    Raise with a list of human-readable reasons: InfeasibleInputError(["zone 'x' unreachable", ...]).
    """

    @property
    def reasons(self) -> list[str]:
        first = self.args[0] if self.args else []
        return [str(r) for r in first] if isinstance(first, list) else [str(first)]

    def __str__(self) -> str:
        return "; ".join(self.reasons)


def sample_network() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic last-mile network: 4 vehicle types, 6 delivery zones. Illustrative numbers only."""
    vehicles = pd.DataFrame([
        # type, fixed $/day, $/km, $/h, units/trip, range km, km/h, available, EV, charge h, max one-way km,
        # load h
        ["large_van", 215.0, 0.42, 31.0, 190, 450, 34, 12, False, 0.0, 60, 0.45],
        ["small_van", 150.0, 0.30, 29.0, 110, 400, 36, 14, False, 0.0, 60, 0.30],
        ["ev_van", 185.0, 0.11, 29.0, 140, 170, 34, 10, True, 6.0, 60, 0.35],
        ["cargo_bike", 72.0, 0.02, 25.0, 45, 60, 15, 10, True, 1.0, 5, 0.15],
    ], columns=VEHICLE_COLUMNS)
    zones = pd.DataFrame([
        # zone, x, y (km from depot), P50, P90, window start/end (h), chargers, intra-zone km/trip, min/unit
        ["central", 1.2, 0.8, 820, 1060, 8.0, 18.0, 2, 14.0, 1.3],
        ["riverside", 4.0, -2.5, 610, 800, 8.0, 18.0, 2, 18.0, 1.6],
        ["north", 9.0, 7.0, 520, 700, 9.0, 19.0, 1, 24.0, 2.0],
        ["east", 11.0, -1.0, 470, 640, 8.0, 18.0, 2, 26.0, 2.1],
        ["suburbs", -14.0, 6.0, 380, 540, 9.0, 18.0, 1, 34.0, 2.6],
        ["airport", 21.0, -9.0, 300, 450, 6.0, 16.0, 0, 20.0, 1.8],
    ], columns=ZONE_COLUMNS)
    return vehicles, zones


def toy_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tiny 2-type x 2-zone network used to prove the branch-and-bound optimum by enumeration."""
    vehicles = pd.DataFrame([
        ["van", 120.0, 0.30, 25.0, 100, 400, 30, 4, False, 0.0, 50, 0.3],
        ["ev", 135.0, 0.10, 25.0, 90, 120, 30, 3, True, 5.0, 50, 0.3],
    ], columns=VEHICLE_COLUMNS)
    zones = pd.DataFrame([
        ["a", 2.0, 1.0, 260, 340, 8.0, 18.0, 1, 12.0, 1.5],
        ["b", 6.0, -3.0, 180, 260, 8.0, 18.0, 1, 18.0, 2.0],
    ], columns=ZONE_COLUMNS)
    return vehicles, zones


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV input table."""
    p = Path(path)
    if p.suffix != ".csv":
        raise DataContractError(f"unsupported file type {p.suffix!r}; use .csv")
    return pd.read_csv(p)


def _log_rule(logs: list[dict], table: str, rule: str, action: str, n: int) -> None:
    logs.append({"table": table, "rule": rule, "action": action, "rows": int(n)})
    if n:
        log.info("cleaning %s: %s -> %s (%d rows)", table, rule, action, n)


def _require(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DataContractError(f"{table}: missing required columns {missing}")


def _to_bool(s: pd.Series) -> pd.Series:
    m = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    return s.map(lambda v: m.get(str(v).strip().lower(), np.nan) if not isinstance(v, bool) else v)


def clean_vehicle_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop duplicate / unusable vehicle-type rows. Returns (clean_df, cleaning_log)."""
    _require(df, VEHICLE_COLUMNS, "vehicle_types")
    logs: list[dict] = []
    out = df[VEHICLE_COLUMNS].copy()
    out["type"] = out["type"].astype("string").str.strip()
    num = [c for c in VEHICLE_COLUMNS if c not in ("type", "is_ev")]
    for c in num:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["is_ev"] = _to_bool(out["is_ev"])

    dup = out["type"].duplicated(keep="first")
    _log_rule(logs, "vehicle_types", "duplicate type name", "drop (keep first)", dup.sum())
    out = out[~dup]
    bad_missing = out["type"].isna() | out[num].isna().any(axis=1) | out["is_ev"].isna()
    _log_rule(logs, "vehicle_types", "missing / non-numeric value", "drop", bad_missing.sum())
    out = out[~bad_missing]
    bad_range = ((out["capacity"] <= 0) | (out["speed_kmh"] <= 0) | (out["range_km"] <= 0)
                 | (out[["fixed_cost", "cost_per_km", "cost_per_hour", "available", "charge_hours",
                         "max_oneway_km", "load_hours"]] < 0).any(axis=1))
    _log_rule(logs, "vehicle_types", "non-positive capacity/speed/range or negative cost", "drop",
              bad_range.sum())
    out = out[~bad_range]
    frac = (out["available"] % 1 != 0)
    _log_rule(logs, "vehicle_types", "fractional availability", "floor", frac.sum())
    out = out.assign(available=np.floor(out["available"]).astype(int), is_ev=out["is_ev"].astype(bool))
    return out.reset_index(drop=True), logs


def clean_zones(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Repair or drop zone rows (negative demand, missing coordinates, inverted windows/quantiles)."""
    _require(df, ZONE_COLUMNS, "zones")
    logs: list[dict] = []
    out = df[ZONE_COLUMNS].copy()
    out["zone"] = out["zone"].astype("string").str.strip()
    for c in ZONE_COLUMNS[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    dup = out["zone"].duplicated(keep="first")
    _log_rule(logs, "zones", "duplicate zone id", "drop (keep first)", dup.sum())
    out = out[~dup]
    no_xy = out["zone"].isna() | out["x_km"].isna() | out["y_km"].isna()
    _log_rule(logs, "zones", "missing coordinates or id", "drop (zone cannot be planned)", no_xy.sum())
    out = out[~no_xy]
    other = [c for c in ZONE_COLUMNS[3:]]
    miss = out[other].isna().any(axis=1)
    _log_rule(logs, "zones", "missing demand/window/charger value", "drop", miss.sum())
    out = out[~miss]

    neg = (out[["demand_p50", "demand_p90"]] < 0).any(axis=1)
    _log_rule(logs, "zones", "negative demand quantile", "clip to 0", neg.sum())
    out = out.assign(demand_p50=out["demand_p50"].clip(lower=0), demand_p90=out["demand_p90"].clip(lower=0))
    inv_q = out["demand_p90"] < out["demand_p50"]
    _log_rule(logs, "zones", "P90 < P50 (quantiles crossed)", "swap", inv_q.sum())
    p50 = np.where(inv_q, out["demand_p90"], out["demand_p50"])
    p90 = np.where(inv_q, out["demand_p50"], out["demand_p90"])
    out = out.assign(demand_p50=p50, demand_p90=p90)
    inv_w = out["window_start_h"] > out["window_end_h"]
    _log_rule(logs, "zones", "time window ready > due", "swap start/end", inv_w.sum())
    ws = np.where(inv_w, out["window_end_h"], out["window_start_h"])
    we = np.where(inv_w, out["window_start_h"], out["window_end_h"])
    out = out.assign(window_start_h=ws, window_end_h=we)
    negc = (out["chargers"] < 0) | (out["chargers"] % 1 != 0)
    _log_rule(logs, "zones", "negative or fractional charger count", "floor at 0", negc.sum())
    out = out.assign(chargers=np.floor(out["chargers"].clip(lower=0)).astype(int))
    return out.reset_index(drop=True), logs


def validate_tables(vehicles: pd.DataFrame, zones: pd.DataFrame) -> list[str]:
    """Contract on CLEANED tables. Raises DataContractError; returns non-fatal warnings."""
    if vehicles.empty:
        raise DataContractError("vehicle_types: no usable rows after cleaning")
    if zones.empty:
        raise DataContractError("zones: no usable rows after cleaning")
    if ((zones["window_start_h"] < 0) | (zones["window_end_h"] > 24)).any():
        raise DataContractError("zones: time windows must lie within [0, 24] hours")
    if (vehicles["is_ev"] & (vehicles["charge_hours"] <= 0)).any():
        raise DataContractError("vehicle_types: EV types need charge_hours > 0")
    warnings = []
    if (zones["window_end_h"] - zones["window_start_h"] == 0).any():
        warnings.append("some zones have a zero-length delivery window and cannot be served")
    return warnings


@dataclass
class FleetInstance:
    """Derived MILP parameters. Index k = vehicle type, z = zone."""

    types: list[str]
    zones: list[str]
    fixed_cost: np.ndarray      # (K,)
    capacity: np.ndarray        # (K,) units per trip
    available: np.ndarray       # (K,)
    is_ev: np.ndarray           # (K,) bool
    charge_hours: np.ndarray    # (K,)
    chargers: np.ndarray        # (Z,)
    p50: np.ndarray             # (Z,)
    p90: np.ndarray             # (Z,)
    trips: np.ndarray           # (K, Z) max trips per vehicle per day (0 = not allowed)
    trip_km: np.ndarray         # (K, Z)
    trip_hours: np.ndarray      # (K, Z)
    unit_cost: np.ndarray       # (K, Z) variable $ per unit delivered (full-load trip-equivalents)
    charger_window_hours: float
    driver_pool: int | None
    min_vehicles: np.ndarray    # (Z,)
    penalty: float
    hard_demand: bool
    notes: list[str] = field(default_factory=list)

    @property
    def K(self) -> int:
        return len(self.types)

    @property
    def Z(self) -> int:
        return len(self.zones)

    def vehicle_cap(self) -> np.ndarray:
        """Units one vehicle of type k can deliver per day in zone z."""
        return self.capacity[:, None] * self.trips

    def with_changes(self, **kw) -> FleetInstance:
        """Copy with some fields replaced (used by sensitivity analysis)."""
        return replace(self, **kw)


def build_instance(vehicles: pd.DataFrame, zones: pd.DataFrame, mc: ModelConfig) -> FleetInstance:
    """Turn cleaned tables into trip counts, costs and limits.

    Time windows and range enter here: a vehicle of type k can run
    floor(min(shift, window length) / trip_hours) trips in zone z, and an EV at most floor(range / trip_km)
    trips on one overnight charge. Zones beyond a type's max one-way distance are not allowed (trips = 0).
    """
    K, Z = len(vehicles), len(zones)
    oneway = np.hypot(zones["x_km"].to_numpy(float), zones["y_km"].to_numpy(float))
    trip_km = np.repeat(2 * oneway[None, :] + zones["intra_km_per_trip"].to_numpy(float)[None, :], K, axis=0)
    cap = vehicles["capacity"].to_numpy(float)
    speed = vehicles["speed_kmh"].to_numpy(float)
    trip_h = (trip_km / speed[:, None] + vehicles["load_hours"].to_numpy(float)[:, None]
              + cap[:, None] * zones["service_min_per_unit"].to_numpy(float)[None, :] / 60.0)
    window = (zones["window_end_h"] - zones["window_start_h"]).to_numpy(float)
    usable = np.minimum(mc.shift_hours, window)[None, :]
    trips_time = np.floor(usable / trip_h + 1e-9)
    trips_range = np.floor(vehicles["range_km"].to_numpy(float)[:, None] / trip_km + 1e-9)
    trips = np.minimum(trips_time, trips_range)
    reach = oneway[None, :] <= vehicles["max_oneway_km"].to_numpy(float)[:, None]
    trips = np.where(reach, trips, 0).astype(int)
    trip_cost = (vehicles["cost_per_km"].to_numpy(float)[:, None] * trip_km
                 + vehicles["cost_per_hour"].to_numpy(float)[:, None] * trip_h)
    unit_cost = trip_cost / cap[:, None]
    p50 = zones["demand_p50"].to_numpy(float)
    min_v = np.where(p50 + zones["demand_p90"].to_numpy(float) > 0, mc.min_vehicles_per_zone, 0)
    return FleetInstance(
        types=[str(t) for t in vehicles["type"]], zones=[str(z) for z in zones["zone"]],
        fixed_cost=vehicles["fixed_cost"].to_numpy(float), capacity=cap,
        available=vehicles["available"].to_numpy(int), is_ev=vehicles["is_ev"].to_numpy(bool),
        charge_hours=vehicles["charge_hours"].to_numpy(float), chargers=zones["chargers"].to_numpy(int),
        p50=p50, p90=zones["demand_p90"].to_numpy(float), trips=trips, trip_km=trip_km, trip_hours=trip_h,
        unit_cost=unit_cost, charger_window_hours=mc.charger_window_hours, driver_pool=mc.driver_pool,
        min_vehicles=min_v.astype(int), penalty=mc.penalty_per_unit, hard_demand=mc.demand_mode == "hard")


def max_deliverable(inst: FleetInstance) -> np.ndarray:
    """Upper bound on units per zone if every allowed vehicle were sent there (chargers respected)."""
    out = np.zeros(inst.Z)
    for z in range(inst.Z):
        tot = 0.0
        for k in range(inst.K):
            if inst.trips[k, z] <= 0:
                continue
            n = inst.available[k]
            if inst.is_ev[k]:
                fits = inst.chargers[z] * inst.charger_window_hours / inst.charge_hours[k]
                n = min(n, int(math.floor(fits + 1e-9)))
            tot += n * inst.capacity[k] * inst.trips[k, z]
        out[z] = tot
    return out


def feasibility_issues(inst: FleetInstance, demand: np.ndarray | None = None) -> list[str]:
    """Reasons why no plan can meet the hard constraints. Empty list = no obvious blocker."""
    reasons = []
    for z, name in enumerate(inst.zones):
        if inst.min_vehicles[z] > 0 and not (inst.trips[:, z] > 0).any():
            reasons.append(f"zone '{name}' cannot be served by any vehicle type "
                           "(distance, range or delivery window too tight)")
    if inst.driver_pool is not None and inst.min_vehicles.sum() > inst.driver_pool:
        reasons.append(f"coverage needs {int(inst.min_vehicles.sum())} vehicles but the driver pool is "
                       f"{inst.driver_pool}")
    if inst.min_vehicles.sum() > inst.available.sum():
        reasons.append("coverage needs more vehicles than are available in total")
    if inst.hard_demand:
        d = inst.p90 if demand is None else np.asarray(demand, float)
        md = max_deliverable(inst)
        for z, name in enumerate(inst.zones):
            if d[z] > md[z] + 1e-9:
                reasons.append(f"hard demand in zone '{name}' ({d[z]:.0f}) exceeds the most any allowed "
                               f"fleet could deliver there ({md[z]:.0f})")
    return reasons


def tables_hash(*dfs: pd.DataFrame) -> str:
    """Stable content hash of input tables (part of run_id)."""
    h = hashlib.sha256()
    for df in dfs:
        h.update(pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy().tobytes())
    return h.hexdigest()
