import json

import yaml

from churn_engine.cli import main


def _small_yaml(tmp_path, make_cfg):
    p = tmp_path / "small.yaml"
    p.write_text(yaml.safe_dump(make_cfg(n_customers=400, n_hillstrom=2000).model_dump(mode="json")))
    return p


def test_demo_then_score_end_to_end(tmp_path, make_cfg):
    cfg_path = _small_yaml(tmp_path, make_cfg)
    out = tmp_path / "runs"
    assert main(["--config", str(cfg_path), "demo", "--out", str(out)]) == 0
    run_id = (out / "LATEST").read_text()
    payload = json.loads((out / run_id / "results.json").read_text())
    assert payload["data_label"] == "synthetic demo data"


def test_validate_returns_2_on_contract_violation(tmp_path, make_cfg):
    bad = tmp_path / "bad.csv"
    bad.write_text("Invoice,StockCode,Quantity\n1,A,1\n")
    assert main(["--config", str(_small_yaml(tmp_path, make_cfg)), "validate", "--data", str(bad)]) == 2
    assert main(["--config", str(_small_yaml(tmp_path, make_cfg)), "validate",
                 "--data", str(tmp_path / "missing.csv")]) == 2


def test_score_with_unknown_run_dir_returns_2(tmp_path, make_cfg):
    data = tmp_path / "tx.csv"
    data.write_text("Invoice,StockCode,Description,Quantity,InvoiceDate,Price,Customer ID,Country\n")
    assert main(["--config", str(_small_yaml(tmp_path, make_cfg)), "score", "--data", str(data),
                 "--run-dir", str(tmp_path / "nope")]) == 2


def test_design_command(tmp_path, make_cfg):
    assert main(["--config", str(_small_yaml(tmp_path, make_cfg)), "design", "--p-churn", "0.6",
                 "--n-available", "500"]) == 0
