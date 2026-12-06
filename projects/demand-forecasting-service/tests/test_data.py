import numpy as np
import pandas as pd
import pytest

from demand_forecast.cli import main
from demand_forecast.config import load_config
from demand_forecast.contracts import CALENDAR_COLS, PRICE_COLS, SALES_KEYS, DataContractError, validate_m5
from demand_forecast.m5io import m5_to_long, read_m5, write_m5
from demand_forecast.simulate import simulate_m5


def test_fixture_is_in_exact_m5_file_format(tiny):
    sales, cal, prices = tiny
    assert list(sales.columns[:6]) == SALES_KEYS
    assert sales.columns[6] == "d_1" and sales.columns[-1] == "d_28"
    assert list(cal.columns[:len(CALENDAR_COLS)]) == CALENDAR_COLS
    assert {"snap_CA", "snap_TX", "snap_WI"} <= set(cal.columns)
    assert list(prices.columns) == PRICE_COLS
    assert sales["id"].str.endswith("_evaluation").all()


def test_loader_melts_wide_to_long_and_joins_weekly_prices(tiny):
    long = m5_to_long(*tiny)
    assert len(long) == 6 * 27  # 6 rows incl. one duplicate, 27 day columns (d_12 absent)
    row = long[(long["id"] == "FOODS_1_002_CA_1_evaluation") & (long["d"] == "d_13")].iloc[0]
    assert pd.Timestamp(row["date"]) == pd.Timestamp("2016-01-14")
    assert row["sell_price"] == pytest.approx(3.5)
    pre = long[(long["id"] == "FOODS_1_002_CA_1_evaluation") & (long["d"] == "d_1")].iloc[0]
    assert np.isnan(pre["sell_price"])  # not launched yet: no price row
    assert "d_12" not in set(long["d"])


def test_contract_reports_planted_issues_as_warnings(tiny):
    rep = validate_m5(*tiny)
    assert rep.duplicate_series_rows == 1
    assert rep.negative_cells == 1
    assert rep.missing_cells == 1
    assert rep.missing_day_columns == 1
    assert rep.future_calendar_days == 28
    assert rep.last_sales_date == "2016-01-29"


@pytest.mark.parametrize("breaker,match", [
    ("drop_column", "missing required columns"),
    ("unknown_day", "not in calendar"),
    ("bad_price", "positive"),
    ("bad_hierarchy", "inconsistent hierarchy"),
    ("dup_calendar", "duplicate dates"),
])
def test_contract_fails_loudly(tiny, breaker, match):
    sales, cal, prices = (x.copy() for x in tiny)
    if breaker == "drop_column":
        sales = sales.drop(columns=["store_id"])
    elif breaker == "unknown_day":
        sales["d_99"] = 1
    elif breaker == "bad_price":
        prices.loc[0, "sell_price"] = -1.0
    elif breaker == "bad_hierarchy":
        sales.loc[0, "state_id"] = "TX"
    elif breaker == "dup_calendar":
        cal = pd.concat([cal, cal.iloc[[3]]], ignore_index=True)
    with pytest.raises(DataContractError, match=match):
        validate_m5(sales, cal, prices)


def test_simulator_writes_m5_schema_with_known_structure(small_cfg, small_sim):
    s = small_cfg.simulation
    assert len(small_sim.calendar) == s.n_days + s.future_days
    dcols = [c for c in small_sim.sales.columns if c.startswith("d_")]
    assert len(dcols) == s.n_days - s.n_gap_days
    assert list(small_sim.sales.columns[:6]) == SALES_KEYS
    cold = small_sim.prices[small_sim.prices["store_id"] == s.cold_start.store]
    weeks = small_sim.calendar["wm_yr_wk"].to_numpy()
    launch_week = weeks[s.n_days - s.cold_start.launch_days_before_end]
    assert cold["wm_yr_wk"].min() >= launch_week  # cold-start store has no price before it opens
    rep = validate_m5(small_sim.sales, small_sim.calendar, small_sim.prices)
    assert rep.duplicate_series_rows == s.n_duplicate_rows


def test_simulator_is_deterministic(small_cfg):
    a = simulate_m5(small_cfg.simulation)
    b = simulate_m5(small_cfg.simulation)
    pd.testing.assert_frame_equal(a.sales, b.sales)
    pd.testing.assert_frame_equal(a.prices, b.prices)


def test_write_read_roundtrip(tmp_path, tiny):
    write_m5(*tiny, tmp_path)
    back = read_m5(tmp_path, load_config(CONFIG_PATH).data)
    pd.testing.assert_frame_equal(back[0], tiny[0], check_dtype=False)
    assert len(back[1]) == len(tiny[1]) and len(back[2]) == len(tiny[2])


def test_cli_validate_exit_codes(tmp_path, tiny):
    good = tmp_path / "good"
    write_m5(*tiny, good)
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(good)]) == 0
    sales, cal, prices = (x.copy() for x in tiny)
    prices.loc[0, "sell_price"] = 0.0
    bad = tmp_path / "bad"
    write_m5(sales, cal, prices, bad)
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(bad)]) == 2
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path / "missing")]) == 2
