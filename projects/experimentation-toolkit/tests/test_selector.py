from pathlib import Path

import pytest
from pydantic import ValidationError

from exptoolkit.config import MetricSpec, load_config
from exptoolkit.selector import select_all, select_test

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_hillstrom_design_is_accepted(cfg):
    recs = select_all(cfg.experiment)
    by = {r.metric: r for r in recs}
    assert by["visit"].test == "two_proportion_z" and by["visit"].status == "ok"
    assert by["spend"].test == "welch_t" and "bootstrap_mean_diff" in by["spend"].robustness_checks
    assert any("holm" in x for x in by["visit"].rationale)
    assert not any(r.status == "refuse" for r in recs)


def test_refuses_cluster_randomized_design_analysed_per_unit():
    cfg = load_config(CONFIG_PATH.parent / "examples" / "refuse_cluster_naive.yaml")
    r = select_test(cfg.experiment)
    assert r.status == "refuse" and r.test is None
    assert "cluster" in r.refusals[0] and "ols_cr1" in r.refusals[0]


def test_refuses_peeking_and_paired_test_on_unpaired_data():
    cfg = load_config(CONFIG_PATH.parent / "examples" / "refuse_peeking_paired.yaml")
    r = select_test(cfg.experiment)
    assert r.status == "refuse" and len(r.refusals) == 2
    assert any("monitoring" in x for x in r.refusals) and any("paired" in x for x in r.refusals)


def test_cluster_design_auto_selects_cr1_with_few_cluster_warning(make_exp):
    exp = make_exp(randomization_unit="store", analysis_unit="order", expected_n_clusters=12, icc=0.02,
                   expected_cluster_size=100)
    r = select_test(exp)
    assert r.test == "ols_cr1" and any("12 clusters" in w for w in r.warnings)


def test_tiny_expected_cells_switch_to_fisher(make_exp):
    exp = make_exp(primary_metric={"name": "rare", "type": "binary", "baseline_rate": 0.01},
                   planned_analysis="two_proportion_z")
    r = select_test(exp, profile={"n_per_arm": 200})
    assert r.test == "fisher_exact" and r.status == "warn"


def test_student_t_with_unbalanced_arms_is_replaced_by_welch(make_exp):
    exp = make_exp(primary_metric={"name": "minutes", "type": "continuous", "baseline_sd": 3.0},
                   arms=["c", "t"], control_arm="c", allocation=[0.8, 0.2], secondary_metrics=[],
                   guardrails=[],
                   planned_analysis="student_t")
    r = select_test(exp)
    assert r.test == "welch_t" and any("Welch" in w for w in r.warnings)


@pytest.mark.parametrize("mtype,expected", [("ordinal", "mann_whitney_u"), ("count", "poisson_rate"),
                                            ("continuous", "welch_t")])
def test_metric_type_mapping(make_exp, mtype, expected):
    spec = MetricSpec(name="m", type=mtype, baseline_sd=1.0, baseline_mean=2.0)
    assert select_test(make_exp(), spec).test == expected


def test_paired_binary_design_uses_mcnemar_and_type_mismatch_refused(make_exp):
    assert select_test(make_exp(paired_design=True)).test == "mcnemar"
    r = select_test(make_exp(planned_analysis="poisson_rate"))
    assert r.status == "refuse" and "binary" in r.refusals[0]


def test_config_validators_reject_bad_designs(make_exp):
    with pytest.raises(ValidationError, match="sum to 1"):
        make_exp(allocation=[0.5, 0.3, 0.3])
    with pytest.raises(ValidationError, match="control_arm"):
        make_exp(control_arm="nobody")
    with pytest.raises(ValidationError, match="numerator"):
        MetricSpec(name="rpv", type="ratio")
    with pytest.raises(ValidationError, match="exactly one"):
        make_exp(stopping_rule={"type": "fixed_horizon", "looks": 3})
    with pytest.raises(ValidationError):
        make_exp(unknown_key=1)
