import itertools

import numpy as np
import pytest

from churn_engine.calibration import Calibrator, calibration_by_cohort, choose_calibrator, pav
from churn_engine.metrics import (
    average_precision,
    brier,
    cluster_bootstrap,
    ece,
    roc_auc,
    top_k,
    value_curve,
)


def _brute_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    tot = sum((p > n) + 0.5 * (p == n) for p, n in itertools.product(pos, neg))
    return tot / (len(pos) * len(neg))


def test_roc_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200) + 0.3 * y, 1)  # many ties
    assert roc_auc(y, s) == pytest.approx(_brute_auc(y, s), abs=1e-12)
    assert roc_auc(y, -s) == pytest.approx(1 - roc_auc(y, s), abs=1e-12)


def test_average_precision_hand_example():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert average_precision(y, s) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))


def test_top_k_precision_lift_and_value_curve():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10)[::-1].astype(float)
    t = top_k(y, s, 0.2)
    assert t["precision"] == 1.0 and t["lift"] == pytest.approx(5.0) and t["recall"] == 1.0
    vc = value_curve(y, s, np.full(10, 100.0), save_rate=0.5, cost=10.0, n_points=10)
    assert vc[2]["net_value"] == pytest.approx(2 * (50 - 10))
    assert vc[-1]["net_value"] == pytest.approx(2 * 50 - 10 * 10)


def test_ece_and_brier_are_zero_for_perfect_predictions():
    y = np.array([0, 1, 1, 0])
    assert brier(y, y.astype(float)) == 0.0
    assert ece(y, y.astype(float)) == 0.0


def test_pav_is_monotone_and_matches_known_solution():
    x = np.arange(6, dtype=float)
    y = np.array([1, 3, 2, 4, 3.5, 5])
    hi, v = pav(x, y)
    assert np.all(np.diff(v) >= 0)
    assert np.allclose(v, [1, 2.5, 3.75, 5])


def test_platt_and_isotonic_fix_a_distorted_score():
    rng = np.random.default_rng(2)
    p_true = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p_true).astype(int)
    groups = rng.random(20000) < 0.5
    logit_p = np.log(p_true / (1 - p_true))
    linear = 1 / (1 + np.exp(-(2.5 * logit_p - 1.0)))  # a distortion Platt scaling can undo exactly
    cubic = p_true ** 3  # monotone but not logit-linear: isotonic handles it
    for m, distorted in (("platt", linear), ("isotonic", cubic), ("platt", cubic)):
        c = Calibrator(m).fit(distorted[groups], y[groups])
        after, before = ece(y[~groups], c.transform(distorted[~groups])), ece(y[~groups], distorted[~groups])
        assert after < 0.5 * before
        if (m, distorted is cubic) != ("platt", True):
            assert after < 0.03
    distorted = cubic
    cal, info = choose_calibrator(distorted, y, "auto", groups)
    assert info["chosen"] in ("platt", "isotonic") and set(info["cross_fit"]) == {"platt", "isotonic"}


def test_calibration_by_cohort_covers_each_value():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.5)
    rows = calibration_by_cohort(y, p, {"g": np.array(["a", "b"] * 50)})
    assert {r["value"] for r in rows} == {"a", "b"} and all(r["n"] == 50 for r in rows)


def test_cluster_bootstrap_intervals_cover_point_estimate():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    s1 = rng.random(600)
    s2 = s1 + 0.8 * y
    clusters = np.repeat(np.arange(200), 3)
    out = cluster_bootstrap(y, {"base": s1, "model": s2}, clusters, 60, seed=0)
    ci = out["metrics"]["model"]["roc_auc"]
    assert ci["ci_low"] <= roc_auc(y, s2) <= ci["ci_high"]
    assert out["diff_vs_first"]["model"]["roc_auc"]["ci_low"] > 0
    assert out["n_clusters"] == 200


def test_metrics_match_sklearn_reference():
    skm = pytest.importorskip("sklearn.metrics")
    iso = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500) + 0.4 * y, 2)
    assert roc_auc(y, s) == pytest.approx(skm.roc_auc_score(y, s), abs=1e-12)
    assert average_precision(y, s) == pytest.approx(skm.average_precision_score(y, s), abs=1e-12)
    ref = iso.IsotonicRegression(out_of_bounds="clip").fit(s, y)
    ours = Calibrator("isotonic").fit(s, y)
    assert np.allclose(ours.transform(np.unique(s)), ref.predict(np.unique(s)), atol=1e-12)
