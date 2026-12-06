import pytest

from causal_impact.pipeline import run
from causal_impact.sensitivity import evalue_continuous, evalue_rr, omitted_confounder_grid
from causal_impact.simulate import simulate_panel


def test_evalue_known_values():
    assert evalue_rr(2.0) == pytest.approx(2 + 2 ** 0.5)
    assert evalue_rr(0.5) == pytest.approx(evalue_rr(2.0))   # protective effects are inverted
    assert evalue_rr(1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        evalue_rr(0.0)


def test_evalue_continuous_uses_ci_limit_nearest_null():
    covers = evalue_continuous(-0.1, -0.2, 0.01, sd=0.1)
    assert covers["evalue_ci"] == 1.0
    assert covers["rr_approx"] == pytest.approx(2.718281828 ** 0.91)
    clear = evalue_continuous(-0.1, -0.15, -0.05, sd=0.1)
    assert 1.0 < clear["evalue_ci"] < clear["evalue_point"]


def test_omitted_confounder_grid_moves_towards_zero():
    g = omitted_confounder_grid(-0.10, [0.1, 0.2], [0.5, 1.0], observed_shift=0.05)
    rows = {(r["gamma"], r["delta"]): r for r in g["rows"]}
    assert rows[(0.1, 0.5)]["adjusted"] == pytest.approx(-0.05)
    assert not rows[(0.1, 0.5)]["explained_away"]
    assert rows[(0.1, 1.0)]["explained_away"]
    assert g["breakdown_gamma_times_delta"] == pytest.approx(0.10)
    assert g["breakdown_vs_observed"] == pytest.approx(2.0)


def test_pipeline_reports_cross_section_sensitivity(make_cfg):
    cfg = make_cfg()
    res = run(simulate_panel(cfg.simulation), cfg)
    xs = res["diagnostics"]["cross_section_sensitivity"]
    assert xs["evalue"]["evalue_point"] > 1
    assert len(xs["omitted_confounder"]["rows"]) == 9
