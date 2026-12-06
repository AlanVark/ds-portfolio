import numpy as np
import pandas as pd
import pytest

from causal_impact.contracts import DataContractError, pre_period_baseline, validate_panel
from causal_impact.simulate import simulate_panel


def _df(cfg):
    return simulate_panel(cfg.simulation)


def test_clean_panel_passes(make_cfg):
    cfg = make_cfg()
    rep = validate_panel(_df(cfg), cfg.data, cfg.estimation)
    assert rep.n_units == cfg.simulation.n_stations
    assert rep.missing_unit_periods == 0


def test_duplicate_station_week_rejected(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="duplicate"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_inconsistent_treatment_start_rejected(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    treated_station = df.loc[df.treatment_start.notna(), "station_id"].iloc[0]
    idx = df.index[df.station_id == treated_station][5]
    df.loc[idx, "treatment_start"] = df.loc[idx, "treatment_start"] + 1
    with pytest.raises(DataContractError, match="constant"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_missing_column_rejected(make_cfg):
    cfg = make_cfg()
    with pytest.raises(DataContractError, match="missing required"):
        validate_panel(_df(cfg).drop(columns=["labor_hours"]), cfg.data, cfg.estimation)


def test_no_never_treated_rejected_for_never_treated_design(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    df = df[df.treatment_start.notna()]
    with pytest.raises(DataContractError, match="never-treated"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_cohort_without_pre_period_rejected(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    first = df.loc[df.treatment_start.notna(), "station_id"].iloc[0]
    df.loc[df.station_id == first, "treatment_start"] = 1
    with pytest.raises(DataContractError, match="pre-period"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_negative_labor_hours_rejected(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    df.loc[0, "labor_hours"] = -1
    with pytest.raises(DataContractError, match="non-negative"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_infinite_outcome_rejected(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    df.loc[3, "cost_per_unit"] = np.inf
    with pytest.raises(DataContractError, match="infinite"):
        validate_panel(df, cfg.data, cfg.estimation)


def test_missing_weeks_warn_not_fail(make_cfg):
    cfg = make_cfg(missing_rate=0.05)
    rep = validate_panel(_df(cfg), cfg.data, cfg.estimation)
    assert rep.missing_unit_periods > 0
    assert any("missing unit-periods" in w for w in rep.warnings)


def test_baseline_covariates_ignore_post_treatment_values(make_cfg):
    cfg = make_cfg()
    df = _df(cfg)
    before = pre_period_baseline(df, cfg.data)
    tampered = df.copy()
    post = tampered.week >= tampered.treatment_start.min()
    tampered.loc[post, "labor_hours"] *= 100
    after = pre_period_baseline(tampered, cfg.data)
    assert np.allclose(before.to_numpy(), after.to_numpy())
