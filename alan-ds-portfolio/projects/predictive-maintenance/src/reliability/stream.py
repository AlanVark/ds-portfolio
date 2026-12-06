"""Telemetry stream: seeded simulator, validating ingestion and windowed aggregation (event time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import celsius_to_kelvin
from .config import SensorRange, StreamConfig
from .synthetic import ai4i_failure_modes

SENSOR_COLS = ["air_temp", "process_temp", "rpm", "torque_nm", "tool_wear_min"]
_RANGE_KEY = {"air_temp": "air_temp_k", "process_temp": "process_temp_k", "rpm": "rpm",
              "torque_nm": "torque_nm", "tool_wear_min": "tool_wear_min"}
_WEAR_STEP = {"L": 2, "M": 3, "H": 5}


def simulate_telemetry(cfg: StreamConfig, reference: pd.DataFrame | None = None) -> dict:
    """Simulate devices following the AI4I failure rules, one reading per device per step.

    With `reference` (columns air_temp_k, process_temp_k, rpm, torque_nm, e.g. the AI4I training block),
    each reading's operating point is resampled jointly from it, so the pre-drift stream matches the
    training distribution; otherwise a parametric generator is used. Tool wear follows the AI4I rule
    (+2/3/5 min per process for L/M/H, tool replaced at 200-240 min or on a tool-wear failure).
    Returns {"events": raw events in ARRIVAL order (with injected defects), "failures": true failure
    log (device_id, ts), "truth": clean per-step readings}. After a failure the device is repaired
    (tool wear reset) and a new episode starts. Devices with `temp_unit = C` report deg C.
    """
    rng = np.random.default_rng(cfg.seed)
    n, T = cfg.n_devices, cfg.n_steps
    ptype = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    unit = np.where(rng.random(n) < cfg.p_celsius_device, "C", "K")
    wear = rng.integers(0, 200, n).astype(float)
    limit = rng.uniform(200, 240, n)
    episode = np.zeros(n, int)
    air = 300 + rng.normal(0, 1, n)
    step_inc = np.array([_WEAR_STEP[t] for t in ptype], float)
    recs, fails = [], []
    ref = None if reference is None else reference[["air_temp_k", "process_temp_k", "rpm",
                                                    "torque_nm"]].to_numpy(float)
    for t in range(T):
        if ref is not None:
            air, proc, rpm, torque = ref[rng.integers(0, len(ref), n)].T
        else:
            air = 0.9 * air + 0.1 * 300 + rng.normal(0, 0.4, n)
            proc = air + 10 + rng.normal(0, 1.0, n)
            torque = np.clip(rng.normal(40, 10, n), 3, 80)
            rpm = np.clip(rng.normal(6450, 900, n) / (torque * 2 * np.pi / 60), 1150, 2900).round()
        if cfg.drift_step is not None and t >= cfg.drift_step:
            torque = np.clip(torque + cfg.drift_torque_nm, 3, 90)
        wear = wear + step_inc
        twf = (wear >= limit) & (rng.random(n) < 0.45)
        modes = ai4i_failure_modes(air, proc, rpm, torque, wear, ptype, rng, twf)
        failed = np.max(np.column_stack(list(modes.values())), axis=1).astype(bool)
        recs.append(pd.DataFrame({
            "device_id": [f"D{i:04d}" for i in range(n)], "ts": t, "type": ptype, "episode": episode.copy(),
            "air_temp_k": air, "process_temp_k": proc, "rpm": rpm, "torque_nm": torque,
            "tool_wear_min": wear.copy(), "failed": failed.astype(int)}))
        for i in np.flatnonzero(failed):
            mode = next(k for k, v in modes.items() if v[i])
            fails.append({"device_id": f"D{i:04d}", "ts": t, "episode": int(episode[i]), "mode": mode})
        reset = twf | (wear >= limit)  # tool replaced at its limit or after a tool-wear failure
        wear[reset] = 0.0
        limit[reset] = rng.uniform(200, 240, int(reset.sum()))
        episode[failed] += 1
    truth = pd.concat(recs, ignore_index=True)
    ev = truth.drop(columns=["failed"]).copy()
    ev["temp_unit"] = np.repeat(unit[None, :], T, axis=0).ravel()
    cel = ev["temp_unit"] == "C"
    ev["air_temp"] = np.where(cel, ev["air_temp_k"] - 273.15, ev["air_temp_k"]).round(2)
    ev["process_temp"] = np.where(cel, ev["process_temp_k"] - 273.15, ev["process_temp_k"]).round(2)
    ev = ev.drop(columns=["air_temp_k", "process_temp_k"])
    ev["event_id"] = [f"{d}-{t}" for d, t in zip(ev["device_id"], ev["ts"], strict=True)]
    m = len(ev)
    miss = rng.random(m) < cfg.p_missing
    col = rng.choice(SENSOR_COLS, size=m)
    for c in SENSOR_COLS:
        ev[c] = ev[c].astype(float).mask(miss & (col == c))
    glitch = rng.random(m) < cfg.p_missing / 4  # sensor glitch: rpm reads 0
    ev["rpm"] = ev["rpm"].mask(glitch, 0.0)
    delay = np.where(rng.random(m) < cfg.p_out_of_order, rng.integers(1, cfg.max_clock_skew + 3, m), 0)
    ev["arrival"] = ev["ts"] + delay
    dup = ev[rng.random(m) < cfg.p_duplicate]
    ev = pd.concat([ev, dup], ignore_index=True)
    ev = ev.sample(frac=1.0, random_state=cfg.seed).sort_values("arrival", kind="stable")
    ev = ev.drop(columns=["episode"]).reset_index(drop=True)
    return {"events": ev, "failures": pd.DataFrame(fails, columns=["device_id", "ts", "episode", "mode"]),
            "truth": truth}


def ingest(events: pd.DataFrame, ranges: dict[str, SensorRange], max_skew: int) -> dict:
    """Validate raw telemetry. Returns clean readings (event-time order), quarantine and a counted log.

    Rules: duplicate event ids dropped; deg C converted to K; timestamps must be integers >= 0, not after
    arrival, and not later than `max_skew` steps (else quarantined as late); out-of-range values set
    missing; missing sensors forward-filled from the SAME device's earlier readings (never later ones);
    rows still missing a sensor are quarantined. Out-of-order arrivals are re-sorted by event time.
    """
    log = []
    ev = events.copy()
    n0 = len(ev)
    dup = ev.duplicated("event_id")
    ev = ev[~dup]
    log.append({"rule": "duplicate_event_id", "rows": int(dup.sum()), "action": "dropped"})
    cel = ev["temp_unit"].astype(str).str.upper() == "C"
    bad_unit = ~ev["temp_unit"].astype(str).str.upper().isin(["C", "K"])
    for c in ("air_temp", "process_temp"):
        ev[c] = np.where(cel, celsius_to_kelvin(ev[c]), ev[c].astype(float))
    log.append({"rule": "unit_conversion_C_to_K", "rows": int(cel.sum()), "action": "converted"})
    ts = pd.to_numeric(ev["ts"], errors="coerce")
    bad_ts = ts.isna() | (ts < 0) | (ts % 1 != 0) | (ts > ev["arrival"]) | bad_unit
    late = ~bad_ts & ((ev["arrival"] - ts) > max_skew)
    q = ev[bad_ts | late].assign(reason=np.where(bad_ts[bad_ts | late], "bad_timestamp_or_unit", "late"))
    ev = ev[~(bad_ts | late)].copy()
    log.append({"rule": "bad_timestamp_or_unit", "rows": int(bad_ts.sum()), "action": "quarantined"})
    log.append({"rule": "late_beyond_skew", "rows": int(late.sum()), "action": "quarantined"})
    ooo = int((ev["arrival"] != ev["ts"]).sum())
    ev = ev.sort_values(["device_id", "ts"], kind="stable")
    log.append({"rule": "out_of_order_within_skew", "rows": ooo, "action": "re-sorted by event time"})
    n_range = 0
    for c in SENSOR_COLS:
        r = ranges[_RANGE_KEY[c]]
        bad = (ev[c] < r.lo) | (ev[c] > r.hi)
        n_range += int(bad.sum())
        ev[c] = ev[c].mask(bad)
    log.append({"rule": "range_check", "rows": n_range, "action": "set missing"})
    n_miss = int(ev[SENSOR_COLS].isna().any(axis=1).sum())
    ev[SENSOR_COLS] = ev.groupby("device_id")[SENSOR_COLS].ffill()
    still = ev[SENSOR_COLS].isna().any(axis=1)
    log.append({"rule": "missing_sensor", "rows": n_miss, "action": "forward-filled from same device"})
    log.append({"rule": "missing_without_history", "rows": int(still.sum()), "action": "quarantined"})
    q = pd.concat([q, ev[still].assign(reason="missing_without_history")], ignore_index=True)
    ev = ev[~still].rename(columns={"air_temp": "air_temp_k", "process_temp": "process_temp_k"})
    log.append({"rule": "rows_accepted", "rows": int(len(ev)), "action": f"of {n0}"})
    return {"clean": ev.reset_index(drop=True), "quarantine": q, "log": log}


def assign_episodes(readings: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Episode = number of recorded failures of this device strictly before the reading's timestamp."""
    out = readings.copy()
    out["episode"] = 0
    for dev, f in failures.groupby("device_id"):
        m = out["device_id"] == dev
        out.loc[m, "episode"] = np.searchsorted(np.sort(f["ts"].to_numpy()), out.loc[m, "ts"].to_numpy(),
                                                side="left")
    return out


def window_aggregate(readings: pd.DataFrame, window: int) -> pd.DataFrame:
    """Per device and episode, trailing event-time window (ts - window, ts]: mean/max of sensors.

    Only readings at or before ts of the SAME episode contribute, so no reading after a failure (which
    starts a new episode) can leak into an earlier window.
    """
    r = readings.sort_values(["device_id", "episode", "ts"], kind="stable").copy()
    r["_t"] = pd.to_datetime(r["ts"], unit="s")
    keys = [r["device_id"], r["episode"]]
    out = r[["device_id", "episode", "ts", "type", "temp_unit"] + [c for c in r.columns
                                                                 if c in ("arrival", "event_id")]].copy()
    for c in ("torque_nm", "rpm", "process_temp_k", "air_temp_k"):
        s = r.set_index("_t")[c]
        roll = s.groupby([k.to_numpy() for k in keys]).rolling(f"{window}s").mean()
        out[f"{c}_wmean"] = roll.to_numpy()
    for c in ("air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"):
        out[c] = r[c].to_numpy()
    out["n_in_window"] = (r.set_index("_t")["rpm"].groupby([k.to_numpy() for k in keys])
                          .rolling(f"{window}s").count().to_numpy())
    return out.reset_index(drop=True)
