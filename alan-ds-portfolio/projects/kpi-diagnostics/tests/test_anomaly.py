import numpy as np
import pandas as pd
import pytest

from kpi_diagnostics.anomaly import (
    detect_reclass,
    false_alert_rate,
    score_site_days,
    seasonal_baseline,
    trailing_robust_z,
)
from kpi_diagnostics.cleaning import clean
from kpi_diagnostics.metrics import MetricStore, load_metrics, select_metric
from kpi_diagnostics.simulate import simulate_dataset


def _site_days(n_days=84, seed=0, sites=("A", "B"), level=2.0, noise=0.02, buckets=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-07-19", periods=n_days)
    dow = np.array([1.06, 1, 1, 1, 1, 1, 1.06])
    rows = []
    for s in sites:
        for i, d in enumerate(dates):
            den = 1000.0
            r = level * dow[(d.dayofweek + 1) % 7] * (1 + noise * rng.standard_normal())
            row = {"site_id": s, "business_date": d, "period": "x", "den": den, "num": r * den}
            for b, share in (buckets or {}).items():
                row[f"comp_{b}"] = r * den * share * (1 + 0.01 * rng.standard_normal())
            rows.append(row)
    return pd.DataFrame(rows)


def test_false_alert_budget_on_clean_synthetic_data(make_cfg):
    cfg = make_cfg(scenario="clean", n_days=140)
    sim = simulate_dataset(cfg)
    m = select_metric(load_metrics(cfg.data.metrics_file), "cost_per_package")
    st = MetricStore(clean(sim.facts, sim.sites, cfg.data.model_copy(update={"snapshot_ts": None})).daily)
    st.compile(m)
    fa = false_alert_rate(score_site_days(st.daily_site(m), cfg.anomaly))
    assert fa["scored_site_days"] > 900
    assert fa["rate"] <= cfg.anomaly.false_alert_budget


def test_spike_is_detected_and_scores_use_only_the_past(make_cfg):
    cfg = make_cfg().anomaly
    ds = _site_days()
    spike = (ds["site_id"] == "A") & (ds["business_date"] == pd.Timestamp("2026-09-30"))
    ds.loc[spike, "num"] = ds.loc[spike, "num"] * 1.3
    sc = score_site_days(ds, cfg)
    hit = sc[(sc["site_id"] == "A") & (sc["business_date"] == pd.Timestamp("2026-09-30"))]
    assert bool(hit["alert"].iloc[0])
    # no look-ahead: changing the future does not change today's score
    ds2 = ds.copy()
    future = ds2["business_date"] > pd.Timestamp("2026-09-30")
    ds2.loc[future, "num"] = ds2.loc[future, "num"] * 3
    sc2 = score_site_days(ds2, cfg)
    upto = sc["business_date"] <= pd.Timestamp("2026-09-30")
    assert np.allclose(sc.loc[upto, "z"].to_numpy(), sc2.loc[upto, "z"].to_numpy(), equal_nan=True)


def test_seasonal_baseline_uses_same_weekday():
    x = np.tile(np.array([10.0, 1, 1, 1, 1, 1, 1]), 6)[None, :]
    b = seasonal_baseline(x, 4)
    assert b[0, 35] == 10.0 and b[0, 36] == 1.0
    assert np.isnan(b[0, 0])


def test_flat_history_does_not_produce_infinite_z():
    r = np.zeros((1, 60))
    r[0, 50] = 0.1
    z = trailing_robust_z(r, 28)
    assert np.isfinite(z[0, 40:]).all() and z[0, 50] > 10


def test_zero_denominator_days_are_not_scored(make_cfg):
    ds = _site_days()
    ds.loc[ds.index[60], ["den", "num"]] = 0.0
    sc = score_site_days(ds, make_cfg().anomaly)
    row = sc[(sc["site_id"] == ds.loc[ds.index[60], "site_id"])
             & (sc["business_date"] == ds.loc[ds.index[60], "business_date"])]
    assert row["z"].isna().all() and not row["alert"].any()


def test_reclass_detected_as_zero_sum_and_labor_spike_is_not(make_cfg):
    cfg = make_cfg().anomaly
    shares = {"labor": 0.6, "fuel": 0.15, "fleet": 0.18, "other": 0.07}
    ds = _site_days(buckets=shares)
    days = pd.date_range("2026-09-20", periods=3)
    m = (ds["site_id"] == "A") & ds["business_date"].isin(days)
    moved = ds.loc[m, "comp_fleet"] * 0.4
    ds.loc[m, "comp_fleet"] -= moved
    ds.loc[m, "comp_other"] += moved
    sp = (ds["site_id"] == "B") & (ds["business_date"] == pd.Timestamp("2026-09-25"))
    ds.loc[sp, "comp_labor"] *= 1.6
    out = detect_reclass(ds, list(shares), cfg)
    assert len(out["episodes"]) == 1
    e = out["episodes"][0]
    assert (e["site_id"], e["from_bucket"], e["to_bucket"]) == ("A", "fleet", "other")
    assert e["dates"] == [d.date().isoformat() for d in days]
    assert e["amount_usd"] == pytest.approx(moved.sum(), rel=0.1)
    assert e["zero_sum"] and e["net_ratio"] < 0.1
