import numpy as np
import pytest

from fleet_opt.data import build_instance, clean_vehicle_types, clean_zones, sample_network
from fleet_opt.scenarios import demand_scenarios, norm_ppf, sample_disruptions


def test_quantiles_recovered_known_truth():
    p50, p90 = np.array([800.0, 300.0]), np.array([1000.0, 450.0])
    sc = demand_scenarios(p50, p90, 200000, 0.4, 1)
    assert np.quantile(sc.demand, 0.5, axis=0).tolist() == pytest.approx(p50.tolist(), rel=0.01)
    assert np.quantile(sc.demand, 0.9, axis=0).tolist() == pytest.approx(p90.tolist(), rel=0.01)


def test_lhs_recovers_quantiles_and_is_reproducible():
    p50, p90 = np.array([500.0]), np.array([700.0])
    a = demand_scenarios(p50, p90, 2000, 0.5, 3, sampling="lhs")
    b = demand_scenarios(p50, p90, 2000, 0.5, 3, sampling="lhs")
    c = demand_scenarios(p50, p90, 2000, 0.5, 4, sampling="lhs")
    assert np.array_equal(a.demand, b.demand) and a.scenario_id == b.scenario_id
    assert a.scenario_id != c.scenario_id
    assert np.quantile(a.demand, 0.9) == pytest.approx(700, rel=0.01)


def test_zero_median_gives_zero_demand():
    sc = demand_scenarios(np.array([0.0, 10.0]), np.array([0.0, 12.0]), 100, 0.5, 1)
    assert np.all(sc.demand[:, 0] == 0)


def test_norm_ppf_known_values():
    assert norm_ppf(np.array([0.5, 0.9, 0.975, 0.001])).tolist() == pytest.approx(
        [0.0, 1.2815515655, 1.9599639845, -3.0902323062], abs=1e-8)


def test_disruptions_bounds(make_cfg):
    v, z = sample_network()
    inst = build_instance(clean_vehicle_types(v)[0], clean_zones(z)[0], make_cfg().model)
    X = np.where(inst.trips > 0, 2, 0)
    X[inst.is_ev] = np.minimum(X[inst.is_ev], 1)
    none = sample_disruptions(inst, X, 50, 0.0, 0.0, 1)
    assert np.all(none == X)
    some = sample_disruptions(inst, X, 500, 0.2, 0.0, 1)
    assert np.all(some <= X) and some.mean() == pytest.approx(0.8 * X.mean(), rel=0.05)
    dark = sample_disruptions(inst, X, 50, 0.0, 1.0, 1)
    assert dark[:, inst.is_ev, :].sum() == 0 and np.all(dark[:, ~inst.is_ev, :] == X[~inst.is_ev])
