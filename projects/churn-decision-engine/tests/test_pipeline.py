import json

import numpy as np
import pandas as pd
import pytest

from churn_engine.contracts import DataContractError, validate_raw_transactions
from churn_engine.pipeline import run_id_for, write_artifacts
from churn_engine.scoring import score_with_registry


def test_artifacts_are_versioned_complete_and_pickle_free(sim_run, tmp_path):
    res, _, _, _ = sim_run
    run_dir = write_artifacts(res, tmp_path, charts=False)
    for name in ("results.json", "report.html", "report.md", "cleaning_log.csv", "recommendations.csv",
                 "scored_cohort.csv", "feature_table.csv", "drift.csv", "models/registry.json"):
        assert (run_dir / name).exists(), name
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    assert not list(run_dir.rglob("*.pkl")) and not list(run_dir.rglob("*.pickle"))
    payload = json.loads((run_dir / "results.json").read_text())
    assert payload["scoring"]["status"] == "PENDING_HUMAN_APPROVAL"
    assert payload["champion"] in {"logistic_irls", "random_forest", "hist_gbm"}
    assert "uplift" in payload and payload["uplift"]["n_holdout"] > 0


def test_leakage_checks_and_split_hold(sim_run):
    res, _, _, _ = sim_run
    lk = res["leakage_checks"]
    assert lk["features_exclude_ids_and_labels"] and lk["train_before_test"]
    assert not {"customer_key", "churned", "next_purchase_days"} & set(res["features"])
    assert res["metrics"]["grouped"]["overlap_customers"] == 0
    sp = res["snapshots"]["split"]
    assert max(sp["fit"]) < min(sp["calib"]) and max(sp["calib"]) < min(sp["test"])


def test_models_beat_baseline_and_calibration_helps_on_synthetic(sim_run):
    res, _, _, _ = sim_run
    tm = res["metrics"]["test"]
    champ = res["champion"]
    assert tm[champ]["roc_auc"] > 0.6
    assert tm[f"{champ}_calibrated"]["brier"] <= tm[champ]["brier"] + 0.01
    assert res["explain"]["efficiency_max_abs_error"] < 1e-8


def test_no_raw_customer_ids_in_outputs(sim_run):
    res, raw, _, _ = sim_run
    raw_ids = set(raw["Customer ID"].dropna().astype(int).astype(str))
    for name in ("scored_cohort", "recommendations", "feature_table"):
        f = res["_frames"][name]
        assert "Customer ID" not in f.columns
        keys = set(f["customer_key"].astype(str))
        assert keys.isdisjoint(raw_ids)
        assert all(len(k) == 16 and all(c in "0123456789abcdef" for c in k) for k in keys)


def test_run_id_is_deterministic_and_config_sensitive(sim_run):
    res, raw, hill, cfg = sim_run
    assert run_id_for(raw, hill, cfg) == res["run_id"] == run_id_for(raw.copy(), hill.copy(), cfg)
    other = cfg.model_copy(update={"decision": cfg.decision.model_copy(update={"budget_offers": 61})})
    assert run_id_for(raw, hill, other) != res["run_id"]


def test_registry_scoring_reproduces_pipeline_and_handles_unknown_country(sim_run, tmp_path):
    res, raw, _, cfg = sim_run
    run_dir = write_artifacts(res, tmp_path, charts=False)
    scored, info = score_with_registry(raw, run_dir, cfg)
    ref = res["_frames"]["scored_cohort"].set_index("customer_key")["p_churn"]
    got = scored.set_index("customer_key")["p_churn"].reindex(ref.index)
    assert np.allclose(got.to_numpy(), ref.to_numpy(), atol=1e-12)
    assert info["unknown_category_rate"] == 0.0
    odd = raw.copy()
    cid = odd["Customer ID"].dropna().iloc[-1]
    odd.loc[odd["Customer ID"] == cid, "Country"] = "Atlantis"
    scored2, info2 = score_with_registry(odd, run_dir, cfg)
    assert info2["unknown_category_rate"] > 0 and scored2["p_churn"].between(0, 1).all()


def test_raw_contract_fails_loudly():
    with pytest.raises(DataContractError, match="missing required columns"):
        validate_raw_transactions(pd.DataFrame({"Invoice": ["1"]}))
    short = pd.DataFrame({"Invoice": ["1"], "StockCode": ["A"], "Description": ["x"], "Quantity": [1],
                          "InvoiceDate": ["2010-01-01"], "Price": [1.0], "Customer ID": [1.0],
                          "Country": ["UK"]})
    with pytest.raises(DataContractError, match="days of history"):
        validate_raw_transactions(short)
