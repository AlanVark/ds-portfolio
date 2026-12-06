import numpy as np
import pandas as pd
import pytest

from causal_impact.estimators import bootstrap_weights, cohort_time_att, naive_pre_post, to_panel, twfe
from causal_impact.simulate import simulate_panel

COLS = ("station_id", "week", "treatment_start", "cost_per_unit")


def _fit(df, cfg, **kw):
    e = cfg.estimation
    panel = to_panel(df, *COLS)
    args = dict(control_group=e.control_group, n_boot=e.n_boot, seed=e.seed,
                min_controls=e.min_controls_per_cell, alpha=e.alpha, event_window=e.event_window)
    args.update(kw)
    return cohort_time_att(panel, **args)


def test_exact_two_by_two_did():
    # Treated: 10 -> 15, control: 10 -> 12. DiD = 3 exactly.
    df = pd.DataFrame({
        "station_id": ["A", "A", "B", "B", "C", "C", "D", "D"],
        "week": [1, 2] * 4,
        "treatment_start": [2, 2, 2, 2, np.nan, np.nan, np.nan, np.nan],
        "cost_per_unit": [10, 15, 11, 16, 10, 12, 9, 11],
    })
    res = cohort_time_att(to_panel(df, *COLS, truth_col=None), n_boot=99, min_controls=1,
                          event_window=(-2, 0))
    assert res["overall"]["estimate"] == pytest.approx(3.0)
    assert twfe(df, *COLS)["estimate"] == pytest.approx(3.0)
    assert naive_pre_post(df, *COLS) == pytest.approx(5.0)  # naive ignores the common +2 shift


def test_recovers_known_effect_under_staggered_adoption(make_cfg):
    cfg = make_cfg()
    o = _fit(simulate_panel(cfg.simulation), cfg)["overall"]
    assert abs(o["estimate"] - o["true_value"]) < 3 * o["se"]
    assert o["ci_low"] < o["ci_high"]


def test_naive_pre_post_is_biased_by_trend_and_seasonality(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    o = _fit(df, cfg)["overall"]
    naive_err = abs(naive_pre_post(df, *COLS) - o["true_value"])
    assert naive_err > 2 * abs(o["estimate"] - o["true_value"])


def test_twfe_is_biased_with_dynamic_effects_and_few_never_treated(make_cfg):
    cfg = make_cfg(cohort_share=[0.3, 0.3, 0.3], dynamic_slope=-0.03, dynamic_cap=20, noise_sd=0.02)
    df = simulate_panel(cfg.simulation)
    o = _fit(df, cfg)["overall"]
    tw = twfe(df, *COLS)["estimate"]
    assert abs(tw - o["true_value"]) > 3 * abs(o["estimate"] - o["true_value"])


def test_null_effect_interval_covers_zero(make_cfg):
    cfg = make_cfg(scenario="null")
    o = _fit(simulate_panel(cfg.simulation), cfg)["overall"]
    assert o["true_value"] == 0
    assert o["ci_low"] <= 0 <= o["ci_high"]


def test_bootstrap_is_deterministic_and_stratified():
    g = np.array([5, 5, 5, np.inf, np.inf, 9, 9, 9, 9])
    w1, w2 = bootstrap_weights(g, 50, seed=1), bootstrap_weights(g, 50, seed=1)
    assert np.array_equal(w1, w2)
    assert np.all(w1[0] == 1)
    for stratum in np.unique(g):
        assert np.all(w1[1:, g == stratum].sum(1) == (g == stratum).sum())


def test_missing_weeks_still_recover_effect(make_cfg):
    cfg = make_cfg(missing_rate=0.05)
    o = _fit(simulate_panel(cfg.simulation), cfg)["overall"]
    assert abs(o["estimate"] - o["true_value"]) < 3 * o["se"]


def test_not_yet_treated_drops_cells_without_controls(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    df = df[df.treatment_start.notna()]
    res = _fit(df, cfg, control_group="not_yet_treated")
    assert res["dropped_cells"], "late cohort post-periods have no not-yet-treated controls"
    assert all("controls" in c["reason"] for c in res["dropped_cells"])
    assert np.isfinite(res["overall"]["estimate"])


def test_no_estimable_cells_raises():
    df = pd.DataFrame({"station_id": ["A", "A"], "week": [1, 2], "treatment_start": [2, 2],
                       "cost_per_unit": [1.0, 2.0]})
    with pytest.raises(ValueError, match="no estimable"):
        cohort_time_att(to_panel(df, *COLS, truth_col=None), n_boot=49)
