import numpy as np
import pandas as pd
import pytest

from churn_engine.config import UpliftConfig, UpliftGBMConfig
from churn_engine.contracts import DataContractError, validate_hillstrom
from churn_engine.synthetic import simulate_hillstrom
from churn_engine.uplift import (
    UPLIFT_FEATURES,
    TLearner,
    XLearner,
    policy_comparison,
    prepare_hillstrom,
    qini_curve,
    stratified_holdout,
)

CFG = UpliftConfig(n_boot=30, gbm=UpliftGBMConfig(n_trees=60, max_depth=2, min_leaf=200))


def _data(n=24000):
    df = simulate_hillstrom(n, seed=4)
    X, T, Y = prepare_hillstrom(df, CFG)
    d = df.loc[df["segment"].isin([CFG.treatment_arm, CFG.control_arm])]
    return d, X, T, Y, d["true_uplift"].to_numpy(), d["true_base"].to_numpy()


def test_prepare_uses_only_pre_treatment_covariates():
    d, X, T, Y, tau, _ = _data(3000)
    assert X.shape[1] == len(UPLIFT_FEATURES)
    for col in d.columns:  # no outcome, assignment or simulation truth can be a feature column
        if col in ("visit", "conversion", "spend", "segment", "true_uplift", "true_base"):
            assert not any(np.allclose(X[:, j], pd.to_numeric(d[col], errors="coerce").fillna(-9))
                           for j in range(X.shape[1]))
    assert set(np.unique(T)) == {0, 1}


def test_t_and_x_learners_recover_known_heterogeneous_effect():
    _, X, T, Y, tau, _ = _data()
    hold = stratified_holdout(T, 0.5, 0)
    for learner in (TLearner(CFG), XLearner(CFG)):
        est = learner.fit(X[~hold], T[~hold], Y[~hold]).effect(X[hold])
        assert np.corrcoef(est, tau[hold])[0, 1] > 0.6
        assert abs(est.mean() - tau[hold].mean()) < 0.02


def test_uplift_targeting_beats_risk_targeting_when_effects_differ():
    _, X, T, Y, tau, base = _data()
    hold = stratified_holdout(T, 0.5, 1)
    xl = XLearner(CFG).fit(X[~hold], T[~hold], Y[~hold])
    pol = policy_comparison({"risk": 1 - xl.control_response(X[hold]), "x_learner": xl.effect(X[hold]),
                             "oracle": tau[hold]}, T[hold], Y[hold], 0.2, 30, 0, population=len(T))
    p = pol["policies"]
    assert p["x_learner"]["uplift_in_targeted"] > p["risk"]["uplift_in_targeted"]
    assert p["x_learner"]["diff_vs_risk"]["ci_low"] > 0


def test_qini_of_true_effect_beats_random_and_ends_at_total():
    _, X, T, Y, tau, _ = _data(12000)
    good = qini_curve(tau, T, Y)
    rnd = qini_curve(np.random.default_rng(0).random(len(T)), T, Y)
    assert good["qini_coefficient"] > rnd["qini_coefficient"]
    assert good["qini"][-1] == pytest.approx(rnd["qini"][-1])
    assert good["frac"][0] == 0 and good["frac"][-1] == 1


def test_stratified_holdout_keeps_arm_ratio():
    T = np.array([1] * 300 + [0] * 700)
    m = stratified_holdout(T, 0.5, 3)
    assert T[m].sum() == 150 and (1 - T[m]).sum() == 350


def test_hillstrom_contract_rejects_missing_arm_and_columns():
    df = simulate_hillstrom(600)
    assert validate_hillstrom(df, "Mens E-Mail", "No E-Mail")["n_used"] > 0
    with pytest.raises(DataContractError, match="arm"):
        validate_hillstrom(df, "SMS", "No E-Mail")
    with pytest.raises(DataContractError, match="missing"):
        validate_hillstrom(df.drop(columns=["visit"]), "Mens E-Mail", "No E-Mail")
