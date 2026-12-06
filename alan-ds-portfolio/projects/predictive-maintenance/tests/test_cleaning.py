import numpy as np
import pandas as pd
import pytest

from reliability.cleaning import KELVIN_OFFSET, clean_ai4i, clean_cmapss, kelvin_to_celsius, nzv_sensors
from reliability.config import Config
from reliability.contracts import DataContractError, validate_ai4i
from reliability.synthetic import synth_ai4i, synth_cmapss


def _log(log, rule):
    return next(e for e in log if e["rule"] == rule)["rows"]


def test_ai4i_rules_are_counted():
    cfg = Config().ai4i
    df = synth_ai4i(400, seed=1)
    dirty = pd.concat([df, df.iloc[[5]]], ignore_index=True)           # exact duplicate
    conflict = df.iloc[[7]].assign(torque_nm=11.1)                       # same UDI, other values
    dirty = pd.concat([dirty, conflict], ignore_index=True)
    dirty.loc[3, "rpm"] = np.nan                                         # missing reading
    dirty.loc[10, "rpm"] = 5000                                          # out of range
    dirty.loc[12, "air_temp_k"] = dirty.loc[12, "air_temp_k"] - KELVIN_OFFSET  # reported in deg C
    dirty = dirty.iloc[::-1].reset_index(drop=True)                      # out of order
    clean, log = clean_ai4i(dirty, cfg)
    assert _log(log, "missing_values") == 1
    assert _log(log, "duplicate_rows") == 1
    assert _log(log, "duplicate_udi") == 1
    assert _log(log, "range:rpm") == 1
    assert _log(log, "unit_inferred_celsius:air_temp_k") == 1
    assert _log(log, "out_of_order_udi") > 0
    assert clean["udi"].is_monotonic_increasing and clean["udi"].is_unique
    assert len(clean) == 400 - 2


def test_kelvin_to_celsius_is_exact():
    assert kelvin_to_celsius(273.15) == pytest.approx(0.0)
    assert np.allclose(kelvin_to_celsius([300.0, 310.0]), [26.85, 36.85])
    clean, _ = clean_ai4i(synth_ai4i(200, seed=2), Config().ai4i)
    assert (clean["air_temp_c"] - (clean["air_temp_k"] - 273.15)).abs().max() < 1e-12


def test_label_quirks_logged():
    df = synth_ai4i(2000, seed=4, label_quirks=3)
    df.loc[df.index[:2], ["machine_failure", "rnf"]] = [0, 1]  # RNF flag without failure
    _, log = clean_ai4i(df, Config().ai4i)
    assert _log(log, "label_failure_without_mode") >= 3
    assert _log(log, "label_mode_without_failure") >= 2


def test_contract_rejects_non_binary_label():
    df = synth_ai4i(100, seed=0)
    df.loc[0, "machine_failure"] = 2
    with pytest.raises(DataContractError, match="binary"):
        validate_ai4i(df)


def test_cmapss_dedupe_sort_and_nzv():
    tr, te, _ = synth_cmapss(6, 3, seed=1)
    dirty = pd.concat([tr, tr.iloc[[0, 1]]], ignore_index=True).sample(frac=1.0, random_state=0)
    out = clean_cmapss(dirty, te, Config().cmapss)
    log = out["log"]
    rows = {(e["table"], e["rule"]): e["rows"] for e in log}
    assert rows[("cmapss_train", "duplicate_unit_cycle")] == 2
    assert rows[("cmapss_train", "out_of_order_cycles")] > 0
    assert {"s1", "s5", "s6", "s10", "s16", "s18", "s19"} <= set(out["dropped"])
    assert "s2" in out["sensors"] and "s1" not in out["train"].columns
    assert out["train"].groupby("unit")["cycle"].apply(lambda c: c.is_monotonic_increasing).all()


def test_nzv_rule_keeps_low_cv_but_informative_sensor():
    df = pd.DataFrame({f"s{i}": np.ones(100) for i in range(1, 22)})
    df["s8"] = 2388 + np.random.default_rng(0).normal(0, 0.07, 100).round(2)  # tiny CV, many values
    df["s6"] = np.r_[np.full(98, 21.61), [21.60, 21.60]]                      # two values, 49:1
    kept, dropped = nzv_sensors(df, 19.0, 10.0)
    assert "s8" in kept and "s6" in dropped and "s1" in dropped


def test_cmapss_missing_filled_from_past_only():
    tr, te, _ = synth_cmapss(5, 2, seed=2)
    tr = tr.copy()
    u1 = tr.index[tr["unit"] == 1]
    tr.loc[u1[0], "s2"] = np.nan      # leading gap: no past value exists
    tr.loc[u1[10], "s2"] = np.nan     # interior gap
    prev = tr.loc[u1[9], "s2"]
    out = clean_cmapss(tr, te, Config().cmapss)
    t = out["train"]
    t1 = t[t["unit"] == 1].reset_index(drop=True)
    assert t1.loc[10, "s2"] == pytest.approx(prev)               # forward fill
    assert t1.loc[0, "s2"] == pytest.approx(tr["s2"].median())   # never back-filled from the future


def test_range_envelope_keeps_degradation_and_catches_faults():
    tr, te, _ = synth_cmapss(8, 3, seed=5)
    te = te.copy()
    te.loc[te.index[5], "s4"] = 0.0  # gross sensor fault
    out = clean_cmapss(tr, te, Config().cmapss)
    log = out["log"]
    tr_flag = next(e for e in log if e["rule"] == "range_check_sensors" and e["table"] == "cmapss_train")
    te_flag = next(e for e in log if e["rule"] == "range_check_sensors" and e["table"] == "cmapss_test")
    assert tr_flag["rows"] == 0 and te_flag["rows"] == 1
    assert any(e["rule"] == "diagnostic_mad_rule_would_flag" for e in log)
