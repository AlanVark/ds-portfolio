from itertools import permutations
from math import factorial

import numpy as np
import pytest

from kpi_diagnostics.decompose import (
    SegmentArrays,
    bridge_variants,
    metric_shapley,
    rate_at_constant_mix,
    segment_drilldown,
    shapley_values,
    simpson_check,
    total_cost_bridge,
    waterfall,
)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_shapley_efficiency_on_random_games(seed):
    rng = np.random.default_rng(seed)
    n = 5
    table = rng.normal(size=1 << n)

    def v(mask):
        return float(table[sum(1 << i for i, b in enumerate(mask) if b)])

    phi = shapley_values(v, n)
    assert phi.sum() == pytest.approx(table[-1] - table[0], abs=1e-12)


def test_shapley_matches_brute_force_permutations():
    rng = np.random.default_rng(5)
    n = 4
    table = rng.normal(size=1 << n)

    def v(mask):
        return float(table[sum(1 << i for i, b in enumerate(mask) if b)])

    brute = np.zeros(n)
    for order in permutations(range(n)):
        mask = [False] * n
        for i in order:
            before = v(tuple(mask))
            mask[i] = True
            brute[i] += v(tuple(mask)) - before
    brute /= factorial(n)
    assert shapley_values(v, n).tolist() == pytest.approx(brute.tolist(), abs=1e-12)


def test_shapley_symmetry_and_dummy():
    # v = x0 * x1 (symmetric players 0 and 1), player 2 never matters
    phi = shapley_values(lambda m: float(m[0] and m[1]), 3)
    assert phi[0] == pytest.approx(0.5) and phi[1] == pytest.approx(0.5)
    assert phi[2] == pytest.approx(0.0)


def test_shapley_refuses_too_many_factors():
    with pytest.raises(ValueError, match="limited"):
        shapley_values(lambda m: 0.0, 13)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_metric_shapley_sums_to_total_with_new_and_zero_volume_segments(random_arrays, seed):
    a = random_arrays(seed)
    sh = metric_shapley(a)
    assert abs(sh["efficiency_gap"]) < 1e-12
    assert sh["value_none"] == pytest.approx(a.rate0) and sh["value_all"] == pytest.approx(a.rate1)
    assert sh["factors"]["zero_volume"] == pytest.approx(40.0 / a.n1.sum())   # cost with no packages


@pytest.mark.parametrize("seed", [0, 3])
def test_bridge_variants_all_sum_to_total_but_split_differently(random_arrays, seed):
    a = random_arrays(seed)
    br = bridge_variants(a)
    for v in br.values():
        assert abs(v["sum_check"]) < 1e-12
    assert br["base_weighted_rate"]["rate"] != pytest.approx(br["comparison_weighted_rate"]["rate"])
    mid = br["midpoint_shapley"]
    avg = (br["base_weighted_rate"]["mix"] + br["comparison_weighted_rate"]["mix"]) / 2
    assert mid["mix"] == pytest.approx(avg)


def test_midpoint_bridge_equals_two_factor_shapley(random_arrays):
    a = random_arrays(2)
    w0, w1 = a.n0 / a.n0.sum(), a.n1 / a.n1.sum()
    r0 = np.divide(a.c0.sum(1), a.n0, out=np.zeros(len(a.n0)), where=a.n0 > 0)
    r1 = np.divide(a.c1.sum(1), a.n1, out=np.zeros(len(a.n1)), where=a.n1 > 0)
    r0 = np.where(a.n0 > 0, r0, r1)
    r1 = np.where(a.n1 > 0, r1, r0)
    phi = shapley_values(lambda m: float((w1 if m[0] else w0) @ (r1 if m[1] else r0)), 2)
    mid = bridge_variants(a)["midpoint_shapley"]
    assert phi[0] == pytest.approx(mid["mix"]) and phi[1] == pytest.approx(mid["rate"])


def test_new_segment_has_no_rate_effect_only_mix(random_arrays):
    a = random_arrays(0)
    d = segment_drilldown(a).set_index(["site_id", "route_type"])
    assert d.loc[("S0", "R0"), "rate_contribution"] == pytest.approx(0.0)
    assert d.loc[("S0", "R0"), "mix_contribution"] != 0


def test_drilldown_and_waterfall_and_cost_bridge_add_up(random_arrays):
    a = random_arrays(4)
    sh = metric_shapley(a)
    d = segment_drilldown(a)
    assert d["total_contribution"].sum() + sh["factors"]["zero_volume"] == pytest.approx(sh["total_change"])
    w = waterfall(a, sh)
    assert w[-2]["cumulative"] == pytest.approx(a.rate1)
    assert abs(total_cost_bridge(a, sh)["sum_check"]) < 1e-6


def test_weighted_ratio_is_share_weighted_rates():
    a = SegmentArrays(site=np.array(["A", "A"]), route=np.array(["u", "r"]), buckets=["labor"],
                      n0=np.array([90.0, 10.0]), n1=np.array([60.0, 40.0]),
                      c0=np.array([[90.0], [50.0]]), c1=np.array([[60.0], [200.0]]))
    assert a.rate0 == pytest.approx(0.9 * 1 + 0.1 * 5)
    assert a.rate1 == pytest.approx(0.6 * 1 + 0.4 * 5)
    assert rate_at_constant_mix(a)["usd_per_package"] == pytest.approx(0.0)   # pure mix change
    assert bridge_variants(a)["midpoint_shapley"]["rate"] == pytest.approx(0.0)


def test_simpson_reversal_detected_and_explained():
    # both groups get 10% cheaper, but volume moves to the expensive group
    a = SegmentArrays(site=np.array(["A", "A"]), route=np.array(["cheap", "dear"]), buckets=["labor"],
                      n0=np.array([90.0, 10.0]), n1=np.array([50.0, 50.0]),
                      c0=np.array([[90.0], [50.0]]), c1=np.array([[45.0], [225.0]]))
    s = simpson_check(a, "route_type")
    assert s["total_change"] > 0 and all(g["change"] < 0 for g in s["groups"])
    assert s["reversal"] and s["mix_effect"] > 0 > s["rate_effect"]
    assert "mix effect" in s["explanation"]
    b = SegmentArrays(site=a.site, route=a.route, buckets=a.buckets, n0=a.n0, n1=a.n0, c0=a.c0, c1=a.c0 * 0.9)
    assert not simpson_check(b, "route_type")["reversal"]
