import numpy as np
import pandas as pd
import pytest

from reliability.evaluation import (
    average_precision,
    bootstrap_ci,
    cost_optimal_threshold,
    event_level,
    expected_cost,
    phm08_score,
    precision_recall_at_k,
    rmse,
    roc_auc,
)


def test_average_precision_hand_example():
    s = [0.9, 0.8, 0.7, 0.6]
    y = [1, 0, 1, 0]
    assert average_precision(s, y) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))
    assert roc_auc(s, y) == pytest.approx(0.75)


def test_ranking_metrics_match_sklearn():
    m = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500) + 0.5 * y
    assert average_precision(s, y) == pytest.approx(m.average_precision_score(y, s), abs=1e-12)
    assert roc_auc(s, y) == pytest.approx(m.roc_auc_score(y, s), abs=1e-12)


def test_precision_at_k_respects_the_alert_budget():
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.05])
    y = np.array([1, 0, 1, 1, 0])
    p, r = precision_recall_at_k(s, y, 2)
    assert p == pytest.approx(0.5) and r == pytest.approx(1 / 3)
    assert precision_recall_at_k(s, y, 99)[0] == pytest.approx(0.6)  # k clipped to n


def test_cost_threshold_is_the_brute_force_minimum():
    rng = np.random.default_rng(1)
    p = rng.random(300)
    y = (rng.random(300) < p * 0.3).astype(int)
    res = cost_optimal_threshold(p, y, 5000, 250)
    brute = min(expected_cost(p >= t, y, 5000, 250) for t in np.r_[p, 2.0])
    assert res["cost"] == pytest.approx(brute)
    assert res["bayes_threshold"] == pytest.approx(0.05)
    # Raising the inspection cost can only raise (or keep) the chosen threshold.
    assert cost_optimal_threshold(p, y, 5000, 2000)["threshold"] >= res["threshold"]


def test_phm08_penalises_late_predictions_more():
    assert phm08_score([110], [100]) > phm08_score([90], [100]) > 0
    assert phm08_score([100], [100]) == 0
    assert rmse([1, 3], [1, 1]) == pytest.approx(np.sqrt(2))


def test_event_level_lead_time_and_false_alarms():
    rows = []
    for unit, alert_at_rul, early in ((1, 25, False), (2, 5, False), (3, 25, True)):
        for c in range(1, 101):
            rul = 100 - c
            pred = 0.0 if rul <= alert_at_rul else 200.0
            if early and rul == 90:
                pred = 0.0
            rows.append({"unit": unit, "cycle": c, "rul_raw": rul, "pred": pred})
    ev = event_level(pd.DataFrame(rows), alert_rul=30, lead_time=10, false_alarm_rul=80)
    per = ev["per_engine"].set_index("unit")
    assert per.loc[1, "lead_time"] == 25 and per.loc[1, "caught"]
    assert per.loc[2, "lead_time"] == 5 and not per.loc[2, "caught"]
    assert per.loc[3, "false_alarm_cycles"] == 1
    assert ev["recall_at_lead"] == pytest.approx(2 / 3)
    assert ev["false_alarms_per_engine_cycle"] == pytest.approx(1 / 300)


def test_grouped_bootstrap_resamples_whole_groups():
    x = np.r_[np.zeros(50), np.ones(50)]
    groups = np.r_[np.zeros(50), np.ones(50)]
    res = bootstrap_ci(np.mean, [x], 200, 0, groups=groups)
    assert res["ci_low"] == 0.0 and res["ci_high"] == 1.0  # only 0, 0.5 or 1 are possible
