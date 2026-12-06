import numpy as np
import pandas as pd
import pytest

from demand_forecast.cleaning import clean_m5, prepare_calendar
from demand_forecast.config import load_config
from demand_forecast.m5io import m5_to_long

S1, S2, S3, S4, S5 = range(5)  # fixture rows in order of appearance


def _clean(sales, cal, prices):
    cfg = load_config(CONFIG_PATH)
    data, log = clean_m5(m5_to_long(sales, cal, prices), cal, prices, cfg.cleaning)
    return data, dict(zip(log["rule"], log["count"], strict=True))


def test_duplicate_item_days_dropped(tiny):
    data, counts = _clean(*tiny)
    assert counts["duplicate_item_days"] == 27
    assert len(data.meta) == 5


def test_calendar_gap_filled_then_imputed(tiny):
    data, counts = _clean(*tiny)
    assert counts["calendar_gap_cells"] == 5  # d_12 absent for all 5 active series
    assert data.actual[S1, 11] == pytest.approx(5.0)  # same weekday one week earlier
    assert data.actual[S2, 11] == pytest.approx(1.0)  # no earlier same weekday on sale -> trailing mean
    assert data.flags["imputed"][:, 11].sum() == 5


def test_negative_sales_treated_as_missing(tiny):
    data, counts = _clean(*tiny)
    assert counts["negative_sales_cells"] == 1
    assert data.actual[S1, 19] == pytest.approx(6.0)  # mean of d_13 and d_6 (same weekday)


def test_missing_cell_imputed_from_same_weekday(tiny):
    data, counts = _clean(*tiny)
    assert counts["missing_sales_cells"] == 1
    assert data.actual[S1, 14] == pytest.approx(2.5)  # mean of d_8 (2) and d_1 (3)


def test_prelaunch_zeros_are_not_demand(tiny):
    data, counts = _clean(*tiny)
    assert counts["prelaunch_cells"] == 7
    assert np.isnan(data.actual[S2, :7]).all()
    assert not data.active[S2, :7].any() and data.active[S2, 7:].all()


def test_discontinued_item_excluded_after_last_price(tiny):
    data, counts = _clean(*tiny)
    assert counts["post_discontinuation_cells"] == 7
    assert np.isnan(data.actual[S4, 21:28]).all()
    assert np.isfinite(data.actual[S4, :21]).all()


def test_price_gap_forward_filled_and_flagged(tiny):
    data, counts = _clean(*tiny)
    assert counts["price_gap_cells"] == 7
    assert data.flags["price_ffilled"][S3, 14:21].all()
    assert np.allclose(data.price[S3, 14:21], 9.97)


def test_stockout_proxy_is_causal_and_imputes_training_value(tiny):
    data, counts = _clean(*tiny)
    # 10 zeros from d_15 for a ~7/day item: days 7..10 of the run are flagged (causal rule)
    assert counts["stockout_proxy_cells"] == 4
    assert data.flags["stockout"][S5, 20:24].all() and not data.flags["stockout"][S5, :20].any()
    assert data.actual[S5, 20] == 0.0  # the observed value is kept
    assert data.train[S5, 20] == pytest.approx(95 / 14)  # pre-run 14-day mean


def test_true_zeros_of_intermittent_item_are_kept(tiny):
    data, counts = _clean(*tiny)
    assert counts["intermittent_series"] == 1
    assert (data.actual[S3, :28] == 0).sum() == 24
    assert not data.flags["stockout"][S3].any()


def test_gross_error_capped_in_training_only_and_events_exempt(tiny):
    sales, cal, prices = (x.copy() for x in tiny)
    sales.loc[0, "d_22"] = 500  # keying error on an ordinary day
    sales.loc[0, "d_27"] = 500  # same size on a calendar event day -> exempt
    cal.loc[cal["d"] == "d_27", "event_name_1"] = "SuperBowl"
    cal.loc[cal["d"] == "d_27", "event_type_1"] = "Sporting"
    data, counts = _clean(sales, cal, prices)
    assert counts["item_gross_error_cells"] == 1
    assert data.actual[S1, 21] == 500 and data.train[S1, 21] < 100
    assert data.train[S1, 26] == 500


def test_calendar_rows_filled_when_dates_missing(tiny):
    cal = tiny[1].drop(index=[40]).reset_index(drop=True)
    out, filled = prepare_calendar(cal)
    assert filled == 1 and len(out) == len(tiny[1])
    assert pd.Index(out.index).is_monotonic_increasing


def test_cleaning_is_causal_truncation_invariant(small_cfg, small_sim):
    """Cleaning the first T days alone gives exactly the same values as cleaning the full history."""
    sales, cal, prices = small_sim.sales, small_sim.calendar, small_sim.prices
    T = 300
    keep = [c for c in sales.columns if not c.startswith("d_") or int(c[2:]) <= T]
    full, _ = clean_m5(m5_to_long(sales, cal, prices), cal, prices, small_cfg.cleaning)
    part, _ = clean_m5(m5_to_long(sales[keep], cal, prices), cal, prices, small_cfg.cleaning)
    assert np.allclose(part.actual[:, :T], full.actual[:, :T], equal_nan=True)
    assert np.allclose(part.train[:, :T], full.train[:, :T], equal_nan=True)


def test_planted_issues_are_found_on_synthetic_data(small_cfg, small_prep, small_sim):
    counts = dict(zip(small_prep["cleaning_log"]["rule"], small_prep["cleaning_log"]["count"], strict=True))
    tr, s = small_sim.truth, small_cfg.simulation
    assert counts["negative_sales_cells"] == len(tr["negative_cells"])
    assert counts["missing_sales_cells"] == len(tr["missing_cells"])
    assert counts["price_gap_cells"] == 7 * len(tr["price_gap_cells"])
    assert counts["calendar_gap_cells"] > 0
    assert counts["duplicate_item_days"] == s.n_duplicate_rows * (s.n_days - s.n_gap_days)
    assert len(tr["gross_errors"]) <= counts["item_gross_error_cells"] <= len(tr["gross_errors"]) + 2
    stock = small_prep["clean"].flags["stockout"]
    for r, start, length in tr["stockouts"]:
        assert stock[r, start:start + length].any()
    assert counts["node_unexplained_surge_cells"] >= 1  # the planted store-wide peak
