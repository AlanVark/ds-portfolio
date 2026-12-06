import json

import numpy as np
import pandas as pd
import yaml

from demand_forecast.cli import main
from demand_forecast.forecasters import BASELINE
from demand_forecast.pipeline import run_id_for


def test_artifacts_are_written_and_report_is_self_contained(small_run):
    res, run_dir, out = small_run
    for f in ("results.json", "report.html", "report.md", "forecasts.csv", "capacity_recommendations.csv",
              "cleaning_log.csv", "metrics_by_horizon.csv", "cost_curve.csv", "warehouse_day.csv",
              "backtest.png", "cost.png", "registry/index.json", "registry/CHAMPION"):
        assert (run_dir / f).exists(), f
    assert (out / "LATEST").read_text() == res["run_id"]
    page = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and "src=\"http" not in page
    assert "SIMULATED" in page
    loaded = json.loads((run_dir / "results.json").read_text())
    assert loaded["run_id"] == res["run_id"] and "_tables" not in loaded


def test_forecasts_persist_origin_target_horizon_version_and_valid_quantiles(small_cfg, small_run):
    res, run_dir, _ = small_run
    fc = pd.read_csv(run_dir / "forecasts.csv")
    for c in ("forecast_origin", "target_date", "horizon", "model_version", "q10", "q50", "q80", "q90"):
        assert c in fc.columns
    H = small_cfg.backtest.horizon
    assert set(fc["horizon"]) == set(range(1, H + 1))
    gap = (pd.to_datetime(fc["target_date"]) - pd.to_datetime(fc["forecast_origin"])).dt.days
    assert (gap == fc["horizon"]).all()
    q = fc[["q10", "q50", "q80", "q90"]].to_numpy()
    assert (np.diff(q, axis=1) >= -1e-9).all() and (q >= 0).all()
    assert fc["model_version"].str.startswith(res["gate"]["champion"]).all()
    assert res["forecast"]["registry_roundtrip_identical"]


def test_gate_result_drives_the_released_model(small_run):
    res, _, _ = small_run
    g = res["gate"]
    assert g["fallback"] == (g["champion"] == BASELINE)
    if not g["fallback"]:
        c = g["candidates"][g["champion"]]
        assert c["mase_vs_baseline"] < 0 and c["pinball_vs_baseline"] < 0
    assert res["forecast"]["model"] == g["champion"]


def test_cold_start_store_gets_hierarchy_share_forecast(small_cfg, small_run):
    res, run_dir, _ = small_run
    fc = pd.read_csv(run_dir / "forecasts.csv")
    store = small_cfg.simulation.cold_start.store
    rows = fc[fc["node"] == store]
    assert len(rows) == small_cfg.backtest.horizon
    assert rows["cold_start"].all() and rows["model_version"].str.endswith("+hierarchy_share").all()
    methods = {r["method"] for r in res["failure_cases"]["cold_start"]}
    assert "hierarchy_share_fallback" in methods
    plan = pd.read_csv(run_dir / "capacity_recommendations.csv")
    assert store in set(plan["node"]) and (plan["headcount"] >= 0).all()


def test_capacity_simulation_is_labelled_and_compares_policies(small_run):
    res, _, _ = small_run
    cap = res["capacity"]
    assert cap["simulated"] is True
    assert set(cap["policies"]["policies"]) == {
        "seasonal_naive_point", "champion_p50", "champion_cost_optimal", "seasonal_naive_cost_optimal"}
    assert 0.5 <= cap["best_tau_on_grid"] <= 0.95
    assert res["metrics"]["coherence_max_abs_error"]["mint_shrink"] < 1e-6


def test_run_id_is_deterministic_and_config_sensitive(small_cfg, small_sim, make_cfg):
    a = run_id_for(small_sim.sales, small_sim.calendar, small_sim.prices, small_cfg)
    b = run_id_for(small_sim.sales, small_sim.calendar, small_sim.prices, small_cfg)
    other = small_cfg.model_copy(update={"gate": small_cfg.gate.model_copy(update={"min_improvement": 0.05})})
    assert a == b and len(a) == 12
    assert run_id_for(small_sim.sales, small_sim.calendar, small_sim.prices, other) != a


def test_cli_demo_end_to_end(tmp_path, small_cfg):
    cfg_path = tmp_path / "small.yaml"
    cfg_path.write_text(yaml.safe_dump(small_cfg.model_dump(mode="json")), encoding="utf-8")
    assert main(["--config", str(cfg_path), "demo", "--out", str(tmp_path / "runs")]) == 0
    run_id = (tmp_path / "runs" / "LATEST").read_text()
    assert (tmp_path / "runs" / run_id / "report.html").exists()
