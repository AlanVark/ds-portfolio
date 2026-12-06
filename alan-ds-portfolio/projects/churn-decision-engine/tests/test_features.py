import numpy as np
import pandas as pd
import pytest

from churn_engine.cleaning import clean_transactions
from churn_engine.config import FeatureConfig, SnapshotConfig, SplitConfig
from churn_engine.contracts import DataContractError, validate_feature_frame
from churn_engine.features import (
    NUMERIC_FEATURES,
    FeatureEncoder,
    build_snapshot,
    churn_labels,
    customer_holdout,
    invoice_table,
    snapshot_dates,
    temporal_split,
)

ASOF = pd.Timestamp("2011-03-01")


def _clean(sim_raw, make_cfg):
    cfg = make_cfg()
    return clean_transactions(sim_raw, cfg.cleaning, cfg.privacy)


def _features(pur, ret, asof=ASOF):
    return build_snapshot(invoice_table(pur), pur, ret, asof, SnapshotConfig())


def test_injected_future_records_do_not_change_features(sim_raw, make_cfg):
    pur, ret, _ = _clean(sim_raw, make_cfg)
    before = _features(pur, ret)
    key = before.index[0]
    fut = pd.DataFrame({"invoice": ["999999", "999998"], "stock_code": ["X1", "X2"], "quantity": [5.0, 1e4],
                        "price": [100.0, 3.0], "value": [500.0, 3e4],
                        "invoice_date": [ASOF, ASOF + pd.Timedelta(days=3)],
                        "customer_key": [key, "brand-new-customer"], "country": ["Narnia", "Narnia"]})
    fut_ret = pd.DataFrame({"invoice": ["C999999"], "value": [1e5],
                            "invoice_date": [ASOF + pd.Timedelta(days=1)],
                            "customer_key": [key]})
    after = _features(pd.concat([pur, fut], ignore_index=True), pd.concat([ret, fut_ret], ignore_index=True))
    pd.testing.assert_frame_equal(before, after)


def test_injected_past_record_does_change_features(sim_raw, make_cfg):
    pur, ret, _ = _clean(sim_raw, make_cfg)
    before = _features(pur, ret)
    key = before.index[0]
    past = pd.DataFrame({"invoice": ["999997"], "stock_code": ["X1"], "quantity": [5.0], "price": [100.0],
                         "value": [500.0], "invoice_date": [ASOF - pd.Timedelta(days=1)],
                         "customer_key": [key],
                         "country": ["United Kingdom"]})
    after = _features(pd.concat([pur, past], ignore_index=True), ret)
    assert after.loc[key, "recency_days"] < before.loc[key, "recency_days"]


def test_label_window_is_half_open_and_exact():
    inv = pd.DataFrame({"customer_key": ["a", "b", "c", "a"], "invoice": ["1", "2", "3", "4"],
                        "invoice_date": pd.to_datetime(["2011-01-01", "2011-01-02", "2011-01-03",
                                                        "2011-03-31"]),
                        "value": 1.0, "n_lines": 1, "country": "UK"})
    inv.loc[2, "invoice_date"] = ASOF + pd.Timedelta(days=90)  # exactly at the horizon: outside window
    lab = churn_labels(inv, pd.Index(["a", "b", "c"]), ASOF, 90)
    assert lab["churned"].tolist() == [0, 1, 1]
    assert lab.loc["a", "next_purchase_days"] == pytest.approx(30.0)


def test_only_mature_snapshots_are_returned():
    snaps, score_at = snapshot_dates(SnapshotConfig(), pd.Timestamp("2011-12-10"))
    assert snaps[-1] == pd.Timestamp("2011-09-01")
    assert all(s + pd.Timedelta(days=90) <= score_at for s in snaps)


def test_temporal_split_orders_blocks_and_purges_overlapping_label_windows():
    snaps, _ = snapshot_dates(SnapshotConfig(), pd.Timestamp("2011-12-10"))
    plan = temporal_split(snaps, SplitConfig(), 90)
    hz = pd.Timedelta(days=90)
    assert max(plan.fit) < min(plan.calib) and max(plan.calib) < min(plan.test)
    assert pd.Timestamp(max(plan.fit)) + hz <= pd.Timestamp(min(plan.calib))
    assert pd.Timestamp(max(plan.calib)) + hz <= pd.Timestamp(min(plan.test))
    assert set(plan.purged).isdisjoint(set(plan.fit) | set(plan.calib) | set(plan.test))
    with pytest.raises(DataContractError):
        temporal_split(snaps[:3], SplitConfig(), 90)


def test_feature_contract_rejects_ids_labels_and_nans():
    X = pd.DataFrame({"recency_days": [1.0, 2.0], "churned": [0, 1]})
    with pytest.raises(DataContractError, match="forbidden"):
        validate_feature_frame(X, FeatureConfig().forbidden_features)
    with pytest.raises(DataContractError, match="identifiers"):
        validate_feature_frame(pd.DataFrame({"customer_key_hash": [1.0]}), [])
    with pytest.raises(DataContractError, match="non-finite"):
        validate_feature_frame(pd.DataFrame({"x": [1.0, np.nan]}), [])


def test_encoder_maps_unseen_countries_to_other_and_reports_rate():
    fit = pd.DataFrame({c: [0.0] * 4 for c in NUMERIC_FEATURES})
    fit["country"] = ["United Kingdom", "United Kingdom", "Germany", "France"]
    enc = FeatureEncoder(FeatureConfig(top_countries=2)).fit(fit)
    new = fit.iloc[:2].copy()
    new["country"] = ["Atlantis", "Germany"]
    X = enc.transform(new)
    assert X["country_other"].tolist() == [1.0, 0.0]
    assert enc.unknown_rate(new) == pytest.approx(0.5)
    assert "customer_key" not in X.columns and len(X.columns) == len(NUMERIC_FEATURES) + 3
    again = FeatureEncoder.from_dict(enc.to_dict(), FeatureConfig(top_countries=2))
    pd.testing.assert_frame_equal(again.transform(new), X)


def test_customer_holdout_is_deterministic_and_customer_level():
    keys = pd.Series([f"k{i}" for i in range(2000)] * 2)
    m1, m2 = customer_holdout(keys, 0.3), customer_holdout(keys, 0.3)
    assert (m1 == m2).all() and 0.25 < m1.mean() < 0.35
    assert (m1[:2000] == m1[2000:]).all()  # the same customer is always on the same side
