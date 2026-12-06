import numpy as np
import pandas as pd
import pytest

from demand_forecast.metrics import bias, coverage, mase_scale, pinball, wape
from demand_forecast.probabilistic import _order_stat, apply_quantiles, residual_table


def test_quantiles_are_monotone_and_non_negative_even_if_residual_quantiles_cross():
    df = pd.DataFrame({"h": [1, 2, 3], "level": "store", "yhat": [5.0, 0.5, 50.0],
                       "scale": [10.0, 10.0, 10.0]})
    table = pd.DataFrame([{"level": "store", "bucket": 0, "n": 50, "q10": 0.4, "q50": 0.0, "q90": -0.3},
                          {"level": "*", "bucket": 0, "n": 50, "q10": 0.4, "q50": 0.0, "q90": -0.3}])
    out = apply_quantiles(df, table, [0.1, 0.5, 0.9], 7)
    Q = out[["q10", "q50", "q90"]].to_numpy()
    assert (np.diff(Q, axis=1) >= 0).all()
    assert (Q >= 0).all()


def test_conformal_quantiles_reach_nominal_coverage_on_exchangeable_errors():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"h": rng.integers(1, 29, n), "level": "store", "yhat": 100.0, "scale": 10.0,
                       "y": 100 + 10 * rng.standard_t(5, n)})
    calib, test = df.iloc[:2000], df.iloc[2000:]
    out = apply_quantiles(test, residual_table(calib, [0.1, 0.5, 0.9], 7), [0.1, 0.5, 0.9], 7)
    assert coverage(out["y"], out["q10"], out["q90"]) == pytest.approx(0.8, abs=0.04)
    assert np.mean(out["y"] <= out["q90"]) == pytest.approx(0.9, abs=0.03)


def test_finite_sample_order_statistic():
    r = np.arange(1, 10, dtype=float)
    assert _order_stat(r, 0.9) == 9.0  # ceil(10 * 0.9) = 9th value
    assert _order_stat(r, 0.1) == 1.0  # floor(10 * 0.1) = 1st value
    assert _order_stat(r, 0.5) == 5.0


def test_pinball_known_values():
    assert pinball([10.0], [8.0], 0.9) == pytest.approx(1.8)  # under-forecast costs tau
    assert pinball([10.0], [12.0], 0.9) == pytest.approx(0.2)  # over-forecast costs 1 - tau
    assert pinball([10.0], [10.0], 0.5) == 0.0


def test_mase_of_seasonal_naive_on_pure_weekly_pattern_is_zero_and_scale_is_positive():
    y = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 10)
    assert mase_scale(y, 7) == 1.0  # zero in-sample error -> guarded to 1
    noisy = y + np.random.default_rng(1).normal(0, 1, y.size)
    assert mase_scale(noisy, 7) > 0


def test_wape_and_bias_signs():
    y = np.array([10.0, 20.0, np.nan])
    assert wape(y, [12.0, 18.0, 5.0]) == pytest.approx(4 / 30)
    assert bias(y, [5.0, 10.0, 0.0]) == pytest.approx(-0.5)
    assert bias(y, [15.0, 30.0, 0.0]) == pytest.approx(0.5)
