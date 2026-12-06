import numpy as np
import pandas as pd
import pytest

from kpi_diagnostics.decompose import SegmentArrays
from kpi_diagnostics.evidence import (
    CAUSAL,
    _verdict_sign,
    _z,
    did_att,
    parse_events,
    permutation_p,
    regression_check,
    strat_index,
)


def _panel(effect=0.10, common=0.05):
    """4 sites x 2 routes; site A treated. Controls change by `common`, A by (1+common)(1+effect)."""
    site = np.repeat(["A", "B", "C", "D"], 2)
    route = np.tile(["u", "r"], 4)
    n0 = np.array([100, 50, 120, 40, 90, 60, 110, 30], float)
    r0 = np.array([1.0, 3.0, 1.1, 3.2, 0.9, 2.8, 1.05, 3.1])
    mult = np.where(site == "A", (1 + common) * (1 + effect), 1 + common)
    n1 = n0 * np.array([1.0, 1.3] * 4)
    return SegmentArrays(site=site, route=route, buckets=["labor"], n0=n0, n1=n1,
                         c0=(n0 * r0)[:, None], c1=(n1 * r0 * mult)[:, None])


def test_did_recovers_planted_effect_exactly():
    a = _panel(effect=0.10)
    d = did_att(a, ["A"])
    assert d["att_pct_on_treated"] == pytest.approx(0.10)
    treated = a.site == "A"
    expected = float((a.c1[treated, 0] - a.c1[treated, 0] / 1.10).sum() / a.n1.sum())
    assert d["att_metric"] == pytest.approx(expected)


def test_did_is_zero_under_parallel_proportional_change():
    assert did_att(_panel(effect=0.0), ["A"])["att_metric"] == pytest.approx(0.0, abs=1e-12)


def test_permutation_p_is_a_valid_probability():
    p = permutation_p(_panel(effect=0.10), ["A"])
    assert p["n_permutations"] == 4 and p["p_value"] == pytest.approx(0.25)


def _toy_daily(rate_change=0.05):
    rng = np.random.default_rng(0)
    rows = []
    for period, days in (("base", pd.date_range("2026-09-13", periods=28)),
                         ("comparison", pd.date_range("2026-10-11", periods=28))):
        for d in days:
            for s, lvl in (("A", 1.0), ("B", 1.3), ("C", 0.8), ("D", 1.1)):
                for route, rr, share0, share1 in (("u", 1.0, 0.8, 0.5), ("r", 4.0, 0.2, 0.5)):
                    n = 1000 * (share0 if period == "base" else share1)
                    rate = lvl * rr * (1 + rate_change * (period == "comparison"))
                    rate *= np.exp(0.01 * rng.standard_normal())
                    rows.append({"site_id": s, "route_type": route, "business_date": d, "period": period,
                                 "packages": n, "total_cost": n * rate, "included": True})
    return pd.DataFrame(rows)


def test_regression_with_fixed_effects_recovers_within_segment_change():
    res = regression_check(_toy_daily(0.05))
    assert res["segment_fe"]["pct"] == pytest.approx(0.05, abs=0.003)
    assert res["pooled_no_fe"]["pct"] > 0.5          # mix shift toward the 4x route dominates
    lo, hi = res["segment_fe"]["ci_pct"]
    assert lo < 0.05 < hi


def test_regression_matches_statsmodels_wls():
    sm = pytest.importorskip("statsmodels.api")
    d = _toy_daily(0.03)
    y = np.log(d["total_cost"] / d["packages"])
    x = pd.get_dummies(d["site_id"] + d["route_type"], drop_first=True, dtype=float)
    x["post"] = (d["period"] == "comparison").astype(float)
    x = pd.concat([x, pd.get_dummies(d["business_date"].dt.dayofweek, prefix="dow", drop_first=True,
                                     dtype=float)], axis=1)
    fit = sm.WLS(y, sm.add_constant(x), weights=d["packages"]).fit()
    assert regression_check(d)["segment_fe"]["coef_log"] == pytest.approx(fit.params["post"], abs=1e-8)


def test_events_get_a_design_only_with_a_comparison_group(make_cfg):
    cfg = make_cfg()
    ev = pd.DataFrame({"event_id": ["E1", "E2", "E3"], "event_name": ["a", "b", "c"],
                       "sites": ["S01;S02", "ALL", "S01"], "start_date": ["2026-10-11"] * 2 + ["2026-10-20"]})
    out = {e["event_id"]: e for e in parse_events(ev, [f"S{i:02d}" for i in range(1, 7)], cfg)}
    assert out["E1"]["design"] and out["E1"]["controls"] == ["S03", "S04", "S05", "S06"]
    assert not out["E2"]["design"] and "no comparison group" in out["E2"]["design_reason"]
    assert not out["E3"]["design"] and "starts" in out["E3"]["design_reason"]


@pytest.mark.parametrize("est,lo,hi,sign,expected", [
    (0.05, 0.02, 0.08, 1, "supported"), (0.005, -0.01, 0.009, 1, "refuted"),
    (0.02, -0.01, 0.05, 1, "inconclusive"), (-0.05, -0.08, -0.02, -1, "supported"),
    (0.05, 0.02, 0.08, -1, "refuted")])
def test_verdict_rules(est, lo, hi, sign, expected):
    assert _verdict_sign(est, lo, hi, 0.01, sign) == expected


def test_causal_label_only_where_design_exists(planted):
    _, _, res = planted
    design = {e["event_id"] for e in res["events"] if e["design"]}
    for h in res["hypotheses"]:
        if h["label"] == CAUSAL:
            assert h["id"].startswith("H4_") and h["id"].split("_", 1)[1] in design
    assert any(h["label"] == CAUSAL for h in res["hypotheses"])
    assert all("accounting" in h["label"] for h in res["hypotheses"] if h["id"].startswith("H5_"))


def test_normal_quantile_and_stratified_resampling():
    assert _z(0.975) == pytest.approx(1.959963985, abs=1e-8)
    assert _z(0.01) == pytest.approx(-2.326347874, abs=1e-8)
    dow = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    idx = strat_index(np.random.default_rng(0), dow)
    assert sorted(np.bincount(dow[idx]).tolist()) == [3, 3, 3]


def test_normal_quantile_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for p in (0.001, 0.05, 0.3, 0.9, 0.999):
        assert _z(p) == pytest.approx(stats.norm.ppf(p), abs=1e-8)
