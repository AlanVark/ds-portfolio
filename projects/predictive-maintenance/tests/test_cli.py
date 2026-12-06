import yaml

from reliability.cli import main

from .conftest import CONFIG_PATH


def _write_cfg(make_cfg, tmp_path):
    p = tmp_path / "fast.yaml"
    p.write_text(yaml.safe_dump(make_cfg().model_dump(mode="json")))
    return p


def test_demo_end_to_end(make_cfg, tmp_path):
    cfg = _write_cfg(make_cfg, tmp_path)
    assert main(["--config", str(cfg), "demo", "--out", str(tmp_path / "runs")]) == 0
    run_id = (tmp_path / "runs" / "LATEST").read_text()
    assert (tmp_path / "runs" / run_id / "report.html").exists()
    assert (tmp_path / "runs" / run_id / "registry" / "ACTIVE").exists()


def test_validate_returns_2_on_contract_violation(tmp_path):
    (tmp_path / "ai4i2020").mkdir()
    (tmp_path / "cmapss").mkdir()
    (tmp_path / "ai4i2020" / "ai4i2020.csv").write_text("UDI,Type\n1,L\n")
    for f in ("train", "test", "RUL"):
        (tmp_path / "cmapss" / f"{f}_FD001.txt").write_text("1 1\n")
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path)]) == 2


def test_missing_data_folder_returns_2(tmp_path):
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path / "nope")]) == 2


def test_simulate_stream_writes_events(make_cfg, tmp_path):
    cfg = _write_cfg(make_cfg, tmp_path)
    out = tmp_path / "ev.csv"
    assert main(["--config", str(cfg), "simulate-stream", "--out", str(out)]) == 0
    assert out.read_text().startswith("device_id")
