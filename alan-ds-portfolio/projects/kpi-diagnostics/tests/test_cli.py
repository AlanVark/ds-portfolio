import json

from kpi_diagnostics.cli import main

from .conftest import CONFIG_PATH


def test_simulate_then_run_from_folder(tmp_path):
    data = tmp_path / "data"
    assert main(["--config", str(CONFIG_PATH), "simulate", "--out", str(data)]) == 0
    assert (data / "facts.csv.gz").exists() and (data / "truth.json").exists()
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(data)]) == 0
    out = tmp_path / "runs"
    assert main(["--config", str(CONFIG_PATH), "run", "--data", str(data), "--out", str(out)]) == 0
    run_id = (out / "LATEST").read_text()
    res = json.loads((out / run_id / "results.json").read_text())
    assert res["validation"]["passed"]


def test_validate_returns_2_on_contract_violation(tmp_path):
    (tmp_path / "facts.csv").write_text(
        "record_id,site_id,route_type,event_ts_utc,loaded_at,packages,labor_hours,labor_cost,fuel_cost,"
        "fleet_cost,other_cost\nr1,ZZ,urban,2026-10-12T20:00:00Z,2026-10-13T01:00:00Z,1,1,1,1,1,1\n")
    (tmp_path / "sites.csv").write_text("site_id,timezone\nA,America/New_York\n")
    (tmp_path / "events.csv").write_text("event_id,event_name,sites,start_date\n")
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path)]) == 2


def test_missing_input_file_returns_2(tmp_path):
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path)]) == 2
