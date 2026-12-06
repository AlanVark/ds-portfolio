import numpy as np
import pytest

from exptoolkit.sequential import group_sequential_bounds, obf_spending, peeking_simulation


def test_obf_bounds_match_published_lan_demets_values():
    b3 = group_sequential_bounds(3, 0.05, "obf")
    assert np.allclose(b3["z_bounds"], [3.710, 2.511, 1.993], atol=0.01)
    b = group_sequential_bounds(5, 0.05, "obf")
    # Lan-DeMets O'Brien-Fleming-type spending, 5 equally spaced looks, two-sided alpha 0.05
    assert np.allclose(b["z_bounds"], [4.877, 3.357, 2.680, 2.290, 2.031], atol=0.01)
    assert b["cumulative_alpha"][-1] == pytest.approx(0.05)
    assert obf_spending(1.0) == pytest.approx(0.05)


def test_pocock_bounds_are_flat_and_single_look_is_fixed():
    b = group_sequential_bounds(4, 0.05, "pocock")
    z = np.array(b["z_bounds"])
    assert z.max() - z.min() < 0.15 and z.min() > 1.96
    one = group_sequential_bounds(1, 0.05)
    assert one["z_bounds"][0] == pytest.approx(1.959964, abs=1e-5)
    with pytest.raises(ValueError):
        group_sequential_bounds(3, info_times=[0.5, 0.4, 1.0])


def test_peeking_inflates_type_one_error_and_alpha_spending_fixes_it():
    res = peeking_simulation(looks=5, n_per_look=40, reps=4000, seed=3)
    assert res["naive_peeking"]["rate"] > 0.10
    assert abs(res["alpha_spending"]["rate"] - 0.05) < 4 * res["alpha_spending"]["mc_se"] + 0.005
    assert abs(res["fixed_horizon"]["rate"] - 0.05) < 4 * res["fixed_horizon"]["mc_se"] + 0.005


@pytest.mark.parametrize("looks", [10, 20, 50])
def test_many_looks_bounds_stay_finite_and_hold_alpha(looks):
    # regression: with 20 looks the first OBF increment is ~1e-23, which used to underflow 1 - p/2 to 1.0
    b = group_sequential_bounds(looks, 0.05, "obf")
    z = np.array(b["z_bounds"], float)
    assert np.isfinite(z).all() and (np.diff(z) < 0).all()
    # final bound rises with the number of looks but stays below the continuous-monitoring limit
    assert 1.96 < z[-1] < 2.25 and b["cumulative_alpha"][-1] == pytest.approx(0.05)
    if looks == 20:
        res = peeking_simulation(looks=20, n_per_look=20, reps=3000, seed=5)
        assert abs(res["alpha_spending"]["rate"] - 0.05) < 4 * res["alpha_spending"]["mc_se"] + 0.005
        assert res["naive_peeking"]["rate"] > 0.15

