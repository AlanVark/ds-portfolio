from causal_impact.cli import main

from .conftest import CONFIG_PATH


def test_demo_end_to_end(tmp_path):
    assert main(["--config", str(CONFIG_PATH), "demo", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "LATEST").exists()


def test_validate_returns_2_on_contract_violation(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("station_id,week,treatment_start,cost_per_unit\nA,1,,1.0\nA,1,,1.0\n")
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(bad)]) == 2
