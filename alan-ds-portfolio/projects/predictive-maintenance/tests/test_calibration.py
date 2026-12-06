import numpy as np
import pytest

from reliability.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    brier,
    ece,
    pav,
    reliability_table,
    wilson,
)
from reliability.models import sigmoid


def test_pav_is_monotone_and_matches_hand_example():
    out = pav([1, 3, 2, 4, 1, 5])
    assert np.all(np.diff(out) >= -1e-12)
    assert np.allclose(out, [1, 2.5, 2.5, 2.5, 2.5, 5])


def _miscalibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.beta(0.5, 8, n)
    y = (rng.random(n) < true_p).astype(float)
    reported = sigmoid(2.0 * np.log(true_p / (1 - true_p)) + 1.0)  # overconfident and biased
    return reported, y, true_p


@pytest.mark.parametrize("cal", [PlattCalibrator, IsotonicCalibrator])
def test_calibrators_reduce_ece_out_of_sample(cal):
    p, y, _ = _miscalibrated()
    c = cal().fit(p[:10000], y[:10000])
    before = ece(p[10000:], y[10000:])
    after = ece(c.transform(p[10000:]), y[10000:])
    assert after < 0.5 * before
    assert brier(c.transform(p[10000:]), y[10000:]) < brier(p[10000:], y[10000:])


def test_isotonic_output_is_monotone():
    p, y, _ = _miscalibrated(3000, seed=1)
    c = IsotonicCalibrator().fit(p, y)
    grid = np.linspace(0, 1, 101)
    assert np.all(np.diff(c.transform(grid)) >= -1e-12)


def test_brier_ece_and_reliability_table_basics():
    assert brier([0.0, 1.0], [0, 1]) == 0.0
    assert brier([0.5, 0.5], [0, 1]) == pytest.approx(0.25)
    p = np.r_[np.full(50, 0.1), np.full(50, 0.9)]
    y = np.r_[np.zeros(45), np.ones(5), np.ones(45), np.zeros(5)]
    assert ece(p, y, n_bins=2) == pytest.approx(0.0)
    rows = reliability_table(p, y, edges=[0, 0.5, 1])
    assert [r["n"] for r in rows] == [50, 50]
    lo, hi = wilson(5, 50)
    assert lo < 0.1 < hi


def test_isotonic_matches_sklearn():
    iso = pytest.importorskip("sklearn.isotonic")
    p, y, _ = _miscalibrated(2000, seed=2)
    ours = IsotonicCalibrator().fit(p, y).transform(p)
    ref = iso.IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(p)
    assert np.allclose(ours, ref, atol=1e-8)
