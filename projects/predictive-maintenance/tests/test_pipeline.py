import json

import numpy as np

from reliability.pipeline import run, run_ai4i, run_id_for, write_artifacts


def test_end_to_end_on_synthetic_data(make_cfg, small_data, tmp_path):
    cfg = make_cfg()
    res = run(small_data, cfg, tmp_path)
    ai, cm, sv, pr = res["ai4i"], res["cmapss"], res["survival"], res["production"]
    # The GBM must beat the rule baseline on ranking and the RUL model must beat mean life.
    assert ai["models"]["gbm"]["pr_auc"]["estimate"] > ai["models"]["rule"]["pr_auc"]["estimate"]
    assert cm["test"]["gbm"]["rmse"]["estimate"] < cm["test"]["mean_life_baseline"]["rmse"]["estimate"]
    assert cm["split"]["overlap"] == 0
    assert sv["censored_engines"] > 0
    assert pr["max_inspections_per_step"] <= pr["budget_per_step"]
    assert pr["canary"]["action"] == "rollback" and pr["active_model_after"] == "gbm-v2"
    run_dir = write_artifacts(res, tmp_path)
    for f in ("results.json", "report.html", "report.md", "cleaning_log.csv", "calibration.png"):
        assert (run_dir / f).exists()
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    payload = json.loads((run_dir / "results.json").read_text())
    assert "_pr" not in payload["ai4i"] and payload["run_id"] == res["run_id"]
    html = (run_dir / "report.html").read_text()
    assert "data:image/png;base64," in html and "synthetic" in html


def test_reproducible_results_and_run_id(make_cfg, small_data):
    cfg = make_cfg()
    a, b = run_ai4i(small_data["ai4i"], cfg), run_ai4i(small_data["ai4i"], cfg)
    assert a["models"]["gbm"]["pr_auc"] == b["models"]["gbm"]["pr_auc"]
    assert np.array_equal(a["_test_p"], b["_test_p"])
    assert run_id_for("x", cfg) == run_id_for("x", cfg)
    assert run_id_for("x", cfg) != run_id_for("y", cfg)
    assert run_id_for("x", cfg) != run_id_for("x", make_cfg(seed=1))


def test_cost_threshold_respects_cost_ratio(make_cfg, small_data):
    cheap = run_ai4i(small_data["ai4i"], make_cfg(costs={"inspection": 50.0}))
    dear = run_ai4i(small_data["ai4i"], make_cfg(costs={"inspection": 2000.0}))
    assert cheap["decision"]["gbm"]["bayes_threshold"] < dear["decision"]["gbm"]["bayes_threshold"]
    assert cheap["decision"]["gbm"]["test"]["alerts"] >= dear["decision"]["gbm"]["test"]["alerts"]
