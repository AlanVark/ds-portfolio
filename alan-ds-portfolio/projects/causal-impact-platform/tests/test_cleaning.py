import numpy as np
import pandas as pd
import pytest

from causal_impact.cleaning import CLEANING_RULES, clean_panel
from causal_impact.config import CleaningConfig, DataConfig
from causal_impact.contracts import DataContractError, validate_panel
from causal_impact.pipeline import run
from causal_impact.simulate import DIRTY_RULES, simulate_panel

N_DIRTY = 4


def _dirty(make_cfg, n=N_DIRTY):
    cfg = make_cfg(dirty_records=n)
    return cfg, simulate_panel(cfg.simulation)


def test_cleaning_is_a_no_op_on_clean_data(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    out, log = clean_panel(df, cfg.data, cfg.cleaning)
    assert len(out) == len(df)
    assert [r["rule"] for r in log] == list(CLEANING_RULES)
    assert all(r["rows_dropped"] == 0 for r in log)


@pytest.mark.parametrize("rule", list(DIRTY_RULES))
def test_each_rule_removes_exactly_the_injected_rows(make_cfg, rule):
    cfg, df = _dirty(make_cfg)
    out, log = clean_panel(df, cfg.data, cfg.cleaning)
    counts = {r["rule"]: r["rows_dropped"] for r in log}
    assert counts[rule] == N_DIRTY          # no false positives, no misses
    assert (out["dirty_rule"] == "").all()  # every injected record is gone


def test_duplicates_keep_the_first_record(make_cfg):
    cfg, df = _dirty(make_cfg)
    dups = df[df.dirty_rule == "duplicate_station_week"]
    out, _ = clean_panel(df, cfg.data, cfg.cleaning)
    merged = dups.merge(out, on=["station_id", "week"], suffixes=("_dup", "_kept"))
    assert len(merged) == len(dups)
    assert np.allclose(merged.cost_per_unit_kept, merged.cost_per_unit_dup - 0.5)


def test_raw_dirty_panel_fails_contract_but_cleaned_passes(make_cfg):
    cfg, df = _dirty(make_cfg)
    with pytest.raises(DataContractError):
        validate_panel(df, cfg.data, cfg.estimation)
    out, _ = clean_panel(df, cfg.data, cfg.cleaning)
    rep = validate_panel(out, cfg.data, cfg.estimation)
    assert rep.n_units == cfg.simulation.n_stations


def test_week_range_is_configurable(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    out, log = clean_panel(df, cfg.data, CleaningConfig(max_week=60))
    dropped = {r["rule"]: r["rows_dropped"] for r in log}["out_of_range_week"]
    assert dropped == cfg.simulation.n_stations * (cfg.simulation.n_weeks - 60)
    assert out.week.max() == 60


def test_absolute_hours_bound_catches_unit_errors():
    df = pd.DataFrame({"station_id": ["A"] * 6, "week": range(1, 7), "treatment_start": np.nan,
                       "cost_per_unit": 1.0, "eligible_units": 1000,
                       "labor_hours": [12.0, 12.5, 11.8, 12.2, 720.0, 12.1]})
    out, log = clean_panel(df, DataConfig(covariates=[]), CleaningConfig())
    assert {r["rule"]: r["rows_dropped"] for r in log}["impossible_labor_hours"] == 1
    assert 720.0 not in out.labor_hours.to_numpy()


def test_cleaning_never_reads_the_injection_label(make_cfg):
    cfg, df = _dirty(make_cfg)
    a, _ = clean_panel(df, cfg.data, cfg.cleaning)
    b, _ = clean_panel(df.drop(columns=["dirty_rule"]), cfg.data, cfg.cleaning)
    assert len(a) == len(b)


def test_pipeline_reports_cleaning_and_still_recovers_effect(make_cfg):
    cfg, df = _dirty(make_cfg, n=6)
    res = run(df, cfg)
    cl = res["cleaning"]
    assert cl["rows_in"] == len(df)
    assert cl["rows_dropped"] == 5 * 6
    o = res["overall"]
    assert abs(o["estimate"] - o["true_value"]) < 3 * o["se"]
