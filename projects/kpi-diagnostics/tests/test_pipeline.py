import json

import pandas as pd
import pytest

from kpi_diagnostics.contracts import DataContractError, validate_inputs
from kpi_diagnostics.pipeline import run, run_id_for, write_artifacts


def test_run_id_is_deterministic_and_input_sensitive(planted, make_cfg):
    cfg, sim, res = planted
    h = res["metric"]["definition_hash"]
    a = run_id_for(sim.facts, sim.sites, sim.events, cfg, h)
    assert a == res["run_id"] == run_id_for(sim.facts, sim.sites, sim.events, cfg, h)
    assert a != run_id_for(sim.facts, sim.sites, sim.events, make_cfg(n_boot=61), h)
    assert a != run_id_for(sim.facts.iloc[1:], sim.sites, sim.events, cfg, h)


def test_evidence_json_has_required_fields(planted):
    _, _, res = planted
    for k in ("shapley", "drilldown_top", "data_quality", "metric", "snapshot", "hypotheses", "alert",
              "verification_plan", "sql_checks"):
        assert k in res
    assert res["metric"]["version"] == "2.0.0" and len(res["metric"]["definition_hash"]) == 12
    assert len(res["snapshot"]["snapshot_id"]) == 12
    al = res["alert"]
    assert al["snapshot_id"] == res["snapshot"]["snapshot_id"] and al["metric_version"] == "2.0.0"
    assert al["severity"] in ("medium", "high") and al["top_segments"]


def test_artifacts_written_and_latest_updated(planted, tmp_path):
    _, _, res = planted
    run_dir = write_artifacts(res, tmp_path)
    for f in ("results.json", "alert.json", "report.html", "report.md", "drilldown.csv", "cleaning_log.csv",
              "waterfall.png", "metric_views.sql"):
        assert (run_dir / f).exists(), f
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    loaded = json.loads((run_dir / "results.json").read_text())
    assert loaded["headline"]["change"] == pytest.approx(res["headline"]["change"])
    html = (run_dir / "report.html").read_text()
    assert "Accounting decomposition is not causation" in html and "data:image/png;base64" in html


def test_snapshot_rerun_reproduces_numbers_when_late_data_lands(planted, make_cfg):
    cfg, sim, res = planted
    snap = pd.Timestamp(cfg.data.snapshot_ts)
    late = sim.facts.sample(50, random_state=1).copy()
    late["labor_cost"] = late["labor_cost"] * 2
    late["loaded_at"] = snap + pd.Timedelta(days=2)
    res2 = run(pd.concat([sim.facts, late], ignore_index=True), sim.sites, sim.events, cfg)
    assert res2["snapshot"]["snapshot_id"] == res["snapshot"]["snapshot_id"]
    assert res2["headline"]["change"] == pytest.approx(res["headline"]["change"], abs=1e-12)
    keys = sorted(res["shapley"]["factors"])
    assert [res2["shapley"]["factors"][k] for k in keys] == pytest.approx(
        [res["shapley"]["factors"][k] for k in keys], abs=1e-12)


def test_contract_rejects_unknown_site_and_negative_packages(planted):
    _, sim, _ = planted
    f = sim.facts.head(20).copy()
    f.loc[f.index[0], "site_id"] = "ZZ"
    with pytest.raises(DataContractError, match="site master"):
        validate_inputs(f, sim.sites, sim.events)
    g = sim.facts.head(20).copy()
    g.loc[g.index[0], "packages"] = -1
    with pytest.raises(DataContractError, match="negative"):
        validate_inputs(g, sim.sites, sim.events)


def test_contract_rejects_missing_columns_and_naive_timestamps(planted):
    _, sim, _ = planted
    with pytest.raises(DataContractError, match="missing required columns"):
        validate_inputs(sim.facts.drop(columns=["fuel_cost"]), sim.sites, sim.events)
    f = sim.facts.head(5).copy()
    f["event_ts_utc"] = f["event_ts_utc"].dt.tz_localize(None)
    with pytest.raises(DataContractError, match="timezone-aware"):
        validate_inputs(f, sim.sites, sim.events)


def test_verification_plan_puts_the_causal_driver_first(planted):
    _, _, res = planted
    plan = res["verification_plan"]
    assert plan[0]["hypothesis"].startswith("H4_") and "Switchback" in plan[0]["action"]
