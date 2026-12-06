"""Explicit leakage tests: label components, time order, engine grouping, trailing windows, post-failure."""
import numpy as np
import pandas as pd
import pytest

from reliability.cleaning import clean_ai4i, clean_cmapss
from reliability.config import AI4I_MODE_COLUMNS, Config
from reliability.contracts import DataContractError, assert_no_label_leakage
from reliability.features import add_rul, ai4i_features, ai4i_time_split, cmapss_features, unit_split
from reliability.stream import window_aggregate
from reliability.synthetic import synth_ai4i, synth_cmapss


def test_failure_mode_columns_never_reach_the_feature_matrix():
    cfg = Config().ai4i
    clean, _ = clean_ai4i(synth_ai4i(500, seed=0), cfg)
    X = ai4i_features(clean, cfg)
    assert not set(X.columns) & {*AI4I_MODE_COLUMNS, cfg.label}
    # Perturbing the label components must not change a single feature value.
    shuffled = clean.copy()
    for c in AI4I_MODE_COLUMNS:
        shuffled[c] = 1 - shuffled[c]
    shuffled[cfg.label] = 1 - shuffled[cfg.label]
    pd.testing.assert_frame_equal(X, ai4i_features(shuffled, cfg))


def test_leakage_guard_raises():
    with pytest.raises(DataContractError, match="leakage"):
        assert_no_label_leakage(["torque_nm", "osf"], AI4I_MODE_COLUMNS, "machine_failure")


def test_time_split_is_ordered_by_udi():
    cfg = Config().ai4i
    clean, _ = clean_ai4i(synth_ai4i(3000, seed=1), cfg)
    sp = ai4i_time_split(clean, cfg)
    udi = clean["udi"].to_numpy()
    assert udi[sp["train"]].max() < udi[sp["calib"]].min()
    assert udi[sp["calib"]].max() < udi[sp["test"]].min()
    assert len(set(sp["train"]) | set(sp["calib"]) | set(sp["test"])) == len(clean)


def test_split_requires_failures_in_every_block():
    cfg = Config().ai4i.model_copy(update={"min_positives_per_split": 10_000})
    clean, _ = clean_ai4i(synth_ai4i(600, seed=1), Config().ai4i)
    with pytest.raises(DataContractError, match="failures"):
        ai4i_time_split(clean, cfg)


def test_no_engine_in_both_train_and_validation():
    units = np.repeat(np.arange(1, 51), 7)
    tr, va = unit_split(units, 0.2, seed=3)
    assert set(tr).isdisjoint(va)
    assert len(va) == 10 and len(tr) == 40


def test_trailing_window_features_use_only_cycles_up_to_t():
    cfg = Config().cmapss
    tr, te, _ = synth_cmapss(4, 2, seed=7)
    out = clean_cmapss(tr, te, cfg)
    full = cmapss_features(out["train"], out["sensors"], cfg)
    t = 37
    trunc = out["train"][out["train"]["cycle"] <= t]
    part = cmapss_features(trunc, out["sensors"], cfg)
    a = full[full["cycle"] == t].set_index("unit").sort_index()
    b = part[part["cycle"] == t].set_index("unit").sort_index()
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-9)
    # And a future shock must not move features at t.
    shocked = out["train"].copy()
    shocked.loc[shocked["cycle"] > t, out["sensors"]] += 1e6
    c = cmapss_features(shocked, out["sensors"], cfg)
    pd.testing.assert_frame_equal(a, c[c["cycle"] == t].set_index("unit").sort_index(),
                                  check_exact=False, rtol=1e-9, atol=1e-9)


def test_rul_target_is_capped_and_has_no_post_failure_rows():
    tr, _, _ = synth_cmapss(5, 1, seed=8)
    r = add_rul(tr, 125)
    assert r["rul"].max() == 125 and (r["rul_raw"] >= 0).all()
    last = r.groupby("unit")["cycle"].idxmax()
    assert (r.loc[last, "rul_raw"] == 0).all()
    assert np.allclose(r["rul"], np.minimum(r["rul_raw"], 125))


def test_stream_windows_never_cross_a_failure():
    rows = []
    for ts in range(10):
        rows.append({"device_id": "D1", "ts": ts, "type": "L", "temp_unit": "K", "air_temp_k": 300.0,
                     "process_temp_k": 310.0, "rpm": 1500.0, "tool_wear_min": float(ts),
                     "torque_nm": 100.0 if ts <= 4 else 10.0, "episode": 0 if ts <= 4 else 1})
    agg = window_aggregate(pd.DataFrame(rows), window=5)
    after = agg[agg["ts"] == 5].iloc[0]
    assert after["torque_nm_wmean"] == pytest.approx(10.0)   # post-failure window excludes failed episode
    before = agg[agg["ts"] == 4].iloc[0]
    assert before["torque_nm_wmean"] == pytest.approx(100.0)  # and pre-failure window excludes later data
