import pytest

from exptoolkit.config import ValidationConfig
from exptoolkit.pipeline import write_validation
from exptoolkit.validation import (
    cuped_suite,
    missingness_suite,
    run_validation,
    type_one_error_suite,
)

SMALL = {"reps": 120, "power_reps": 60, "peeking_reps": 400, "peeking_looks": [1, 5], "permutation_reps": 20,
         "n_per_arm": 100}


def test_naive_cluster_analysis_over_rejects_and_cluster_aware_holds():
    vc = ValidationConfig(reps=300, icc=0.1, cluster_count=30, cluster_size=20, permutation_reps=20)
    rows = {r["test"]: r for r in type_one_error_suite(vc)}
    assert rows["welch_t (naive)"]["rate"] > 0.15
    assert rows["ols_cr1"]["valid_at_level"] and rows["cluster_means_welch"]["valid_at_level"]
    assert rows["poisson_exact (naive)"]["rate"] > 0.15 and rows["quasi_poisson"]["valid_at_level"]


def test_cuped_measured_reduction_tracks_theory():
    out = cuped_suite(ValidationConfig(cuped_rho=0.7, n_per_arm=200), reps=200)
    assert out["measured_variance_reduction"] == pytest.approx(0.49, abs=0.1)
    assert abs(out["bias_cuped"]) < 4 * out["bias_cuped_mc_se"]
    assert out["power_cuped"]["rate"] > out["power_unadjusted"]["rate"]


def test_mnar_missingness_biases_complete_case_estimate():
    mc, mn = missingness_suite(ValidationConfig(n_per_arm=200), reps=200)
    assert abs(mc["bias"]) < 4 * mc["bias_mc_se"]
    assert mn["bias"] < -4 * mn["bias_mc_se"]          # high values missing -> treatment mean biased down


def test_full_suite_runs_and_writes_artifacts(tmp_path):
    vc = ValidationConfig(**SMALL)
    val = run_validation(vc, "test")
    assert val["summary"]["valid_tests_total"] == 16 and val["summary"]["naive_analyses_total"] == 4
    assert {r["looks"] for r in val["peeking"]} == {1, 5}
    assert all("seed" in r for r in val["type_one_error"])
    vdir = write_validation(val, tmp_path)
    for f in ("validation.json", "type_one_error.csv", "power.csv", "peeking.csv", "validation_report.html",
              "type1.png", "power.png", "peeking.png"):
        assert (vdir / f).exists(), f
    assert type_one_error_suite(vc)[0]["rate"] == val["type_one_error"][0]["rate"]   # seeded, reproducible
