"""Seeded synthetic generators with known truth, used by tests and the fast `demo` command.

`synth_ai4i` follows the generation rules published with the UCI AI4I 2020 dataset (which is itself
synthetic). `synth_cmapss` produces run-to-failure engines with a known exponential degradation signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import CMAPSS_SENSORS

_WEAR_STEP = {"L": 2, "M": 3, "H": 5}
_OSF_LIMIT = {"L": 11000.0, "M": 12000.0, "H": 13000.0}
# (sensor, base level, degradation amplitude, noise sd); sign of amplitude = direction of wear.
_CM_SIGNALS = [
    ("s2", 642.0, 1.6, 0.5), ("s3", 1585.0, 18.0, 6.0), ("s4", 1400.0, 30.0, 9.0),
    ("s7", 554.0, -3.0, 0.9), ("s8", 2388.0, 0.25, 0.07), ("s9", 9050.0, 30.0, 22.0),
    ("s11", 47.3, 1.1, 0.27), ("s12", 521.7, -2.6, 0.7), ("s13", 2388.0, 0.25, 0.07),
    ("s14", 8140.0, 25.0, 19.0), ("s15", 8.42, 0.14, 0.037), ("s17", 392.0, 5.0, 1.5),
    ("s20", 38.8, -0.7, 0.18), ("s21", 23.3, -0.4, 0.11),
]
_CM_CONSTANT = {"s1": 518.67, "s5": 14.62, "s10": 1.3, "s16": 0.03, "s18": 2388.0, "s19": 100.0}


def ai4i_failure_modes(air_k, proc_k, rpm, torque, wear, ptype, rng, twf_draw=None) -> dict:
    """Apply the published AI4I failure rules to arrays. Returns 0/1 arrays per mode."""
    air_k, proc_k, rpm, torque, wear = (np.asarray(x, float) for x in (air_k, proc_k, rpm, torque, wear))
    power = torque * rpm * 2 * np.pi / 60.0
    limit = np.array([_OSF_LIMIT[str(t)] for t in np.asarray(ptype)])
    twf = np.zeros_like(wear) if twf_draw is None else np.asarray(twf_draw, float)
    return {
        "twf": twf.astype(int),
        "hdf": (((proc_k - air_k) < 8.6) & (rpm < 1380)).astype(int),
        "pwf": ((power < 3500) | (power > 9000)).astype(int),
        "osf": ((wear * torque) > limit).astype(int),
        "rnf": (rng.random(len(wear)) < 0.001).astype(int),
    }


def synth_ai4i(n: int = 3000, seed: int = 0, label_quirks: int = 3) -> pd.DataFrame:
    """AI4I-schema table with the documented rules; `label_quirks` failures get no mode flag."""
    rng = np.random.default_rng(seed)
    ptype = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = 300 + np.cumsum(rng.normal(0, 0.1, n)).clip(-5, 5) + rng.normal(0, 0.5, n)
    proc = air + 10 + rng.normal(0, 1.0, n)
    torque = np.clip(rng.normal(40, 10, n), 3, 80)
    rpm = np.clip(rng.normal(6450, 900, n) / (torque * 2 * np.pi / 60), 1150, 2900).round()
    wear = np.zeros(n)
    twf = np.zeros(n, int)
    w, limit = 0.0, rng.uniform(200, 240)
    for i in range(n):
        w += _WEAR_STEP[ptype[i]]
        wear[i] = w
        if w >= limit:
            twf[i] = int(rng.random() < 0.45)
            w, limit = 0.0, rng.uniform(200, 240)
    modes = ai4i_failure_modes(air, proc, rpm, torque, wear, ptype, rng, twf)
    fail = np.max(np.column_stack(list(modes.values())), axis=1)
    quirk = rng.choice(np.flatnonzero(fail == 0), size=min(label_quirks, int((fail == 0).sum())),
                       replace=False)
    fail[quirk] = 1
    df = pd.DataFrame({
        "udi": np.arange(1, n + 1), "product_id": [f"{t}{10000 + i}" for i, t in enumerate(ptype)],
        "type": ptype, "air_temp_k": air.round(1), "process_temp_k": proc.round(1), "rpm": rpm.astype(int),
        "torque_nm": torque.round(1), "tool_wear_min": wear.astype(int), "machine_failure": fail.astype(int),
    })
    for k, v in modes.items():
        df[k] = v
    return df


def _engine(rng, life: int, z: float, n_cycles: int) -> dict:
    c = np.arange(1, n_cycles + 1)
    deg = np.exp(3.0 * c / life) - 1
    deg = deg / (np.e ** 3 - 1)
    out = {"cycle": c, "op1": rng.normal(0, 0.002, n_cycles), "op2": rng.normal(0, 0.0003, n_cycles),
           "op3": np.full(n_cycles, 100.0)}
    for name, base, amp, sd in _CM_SIGNALS:
        shift = 0.5 * z * sd if name in ("s4", "s11", "s15") else 0.0
        out[name] = base + shift + amp * deg + rng.normal(0, sd, n_cycles)
    for name, val in _CM_CONSTANT.items():
        out[name] = np.full(n_cycles, val)
    out["s6"] = np.where(rng.random(n_cycles) < 0.02, 21.60, 21.61)
    return out


def synth_cmapss(n_train: int = 30, n_test: int = 10, seed: int = 0,
                 mean_life: float = 200.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Run-to-failure training engines and truncated test engines with RUL truth (known)."""
    rng = np.random.default_rng(seed)
    frames = []
    for split, n in (("train", n_train), ("test", n_test)):
        rows = []
        for u in range(1, n + 1):
            z = rng.normal()
            life = int(max(120, mean_life * np.exp(-0.25 * z) * rng.weibull(6.0)))
            stop = life if split == "train" else int(rng.integers(max(31, life // 4), life - 5))
            e = _engine(rng, life, z, stop)
            e["unit"] = np.full(stop, u)
            e["_life"] = np.full(stop, life)
            rows.append(pd.DataFrame(e))
        frames.append(pd.concat(rows, ignore_index=True))
    train, test = frames
    last = test.groupby("unit").agg(cycle=("cycle", "max"), life=("_life", "first"))
    rul = (last["life"] - last["cycle"]).astype(int).rename("rul_true")
    cols = ["unit", "cycle", "op1", "op2", "op3", *CMAPSS_SENSORS]
    return train[cols].copy(), test[cols].copy(), rul
