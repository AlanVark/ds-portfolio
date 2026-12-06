import math

import numpy as np
import pandas as pd
import pytest

from churn_engine.config import DecisionConfig, MonitoringConfig
from churn_engine.decision import (
    PENDING,
    ApprovalRequiredError,
    approve,
    export_for_execution,
    recommend_offers,
)
from churn_engine.experiment import (
    design_experiment,
    minimum_detectable_relative_reduction,
    norm_ppf,
    power_two_proportions,
    sample_size_two_proportions,
    srm_test,
)
from churn_engine.monitoring import monitor, psi


@pytest.mark.parametrize("p,z", [(0.975, 1.959963984540054), (0.8, 0.8416212335729143), (0.001,
                                                                                         -3.090232306167813)])
def test_norm_ppf_matches_reference_values(p, z):
    assert norm_ppf(p) == pytest.approx(z, abs=1e-9)


def test_normal_quantiles_match_scipy_reference():
    st = pytest.importorskip("scipy.stats")
    for p in (1e-6, 0.01, 0.3, 0.5, 0.77, 0.999):
        assert norm_ppf(p) == pytest.approx(float(st.norm.ppf(p)), abs=1e-10)


def test_sample_size_matches_textbook_and_achieves_power():
    d = sample_size_two_proportions(0.10, 0.12, 0.05, 0.80, 0.5)
    assert 3800 <= d["n_control"] <= 3850  # standard two-proportion result ~3,841 per arm
    pw = power_two_proportions(0.10, 0.12, d["n_control"], d["n_treatment"])
    assert 0.80 <= pw < 0.81
    unequal = sample_size_two_proportions(0.10, 0.12, 0.05, 0.80, 0.8)
    assert unequal["n_total"] > d["n_total"]  # unbalanced allocation costs sample size


def test_minimum_detectable_effect_inverts_power():
    mde = minimum_detectable_relative_reduction(0.4, 100, 400, 0.05, 0.8)
    assert power_two_proportions(0.4, 0.4 * (1 - mde), 100, 400) == pytest.approx(0.8, abs=1e-6)
    assert minimum_detectable_relative_reduction(0.4, 1000, 4000) < mde


def test_srm_test_flags_broken_randomisation():
    assert srm_test(5000, 5000, 0.5)["p_value"] > 0.5
    assert srm_test(5300, 4700, 0.5)["p_value"] < 1e-6


def test_experiment_design_reports_waves_and_guardrails():
    ex = design_experiment(0.6, 0.1, 0.05, 0.8, 0.2, n_available=500)
    assert ex["waves_needed"] == math.ceil(ex["design"]["n_total"] / 500)
    assert ex["power_one_wave"] < 0.8 and len(ex["guardrails"]) >= 4


def test_psi_is_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-12)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, a + 1.5) > 0.25
    assert psi(np.array([0.0, 1.0] * 50), np.array([1.0] * 100)) > 0.25  # discrete feature


def test_monitor_raises_alerts_for_drift_unknown_categories_and_staleness():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"recency_days": rng.normal(50, 10, 2000), "spend": rng.normal(5, 1, 2000)})
    cur = ref.assign(recency_days=ref["recency_days"] + 30)
    s = rng.random(2000)
    m = monitor(ref, cur, s, s, unknown_rate=0.2, staleness_days=60, cfg=MonitoringConfig())
    text = " ".join(m["alerts"])
    assert "recency_days" in text and "spend" not in text
    assert "unknown country" in text and "days old" in text
    ok = monitor(ref, ref, s, s, 0.0, 1, MonitoringConfig())
    assert ok["alerts"] == [] and ok["score_status"] == "ok"


def _scored(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"customer_key": [f"k{i:04d}" for i in range(n)], "p_churn": rng.random(n),
                         "spend_365d": rng.gamma(2, 400, n),
                         "country_group": rng.choice(["UK", "non-UK"], n)})


def test_offers_respect_budget_and_need_human_approval():
    cfg = DecisionConfig(budget_offers=50, holdout_share=0.2)
    recs = recommend_offers(_scored(), cfg, "wave-test")
    assert len(recs) <= 50 and (recs["approval_status"] == PENDING).all()
    assert (recs["expected_net_value_illustrative"] > 0).all()
    assert recs["expected_net_value_illustrative"].is_monotonic_decreasing
    with pytest.raises(ApprovalRequiredError):
        export_for_execution(recs)
    with pytest.raises(ApprovalRequiredError):
        approve(recs, "  ")
    out = export_for_execution(approve(recs, "A. Planner", "reviewed selection rates"))
    assert len(out) == (recs["arm"] == "offer").sum()
    assert set(out.columns) == {"customer_key", "wave_id", "rank"}


def test_holdout_assignment_is_deterministic_and_near_target_share():
    cfg = DecisionConfig(budget_offers=2000, holdout_share=0.2, cost_per_offer=0.0)
    a = recommend_offers(_scored(4000, 2), cfg, "w1")
    b = recommend_offers(_scored(4000, 2), cfg, "w1")
    assert a["arm"].equals(b["arm"])
    assert 0.16 < (a["arm"] == "holdout").mean() < 0.24
