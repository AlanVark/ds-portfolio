from pathlib import Path

import yaml

from exptoolkit.cli import main
from exptoolkit.simulate import simulate_hillstrom_like

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _fast_config(tmp_path) -> str:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["analysis"]["n_boot"] = 299
    raw["validation"].update({"reps": 60, "power_reps": 50, "peeking_reps": 200, "peeking_looks": [1, 3],
                              "permutation_reps": 20, "n_per_arm": 60})
    p = tmp_path / "fast.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(p)


def test_plan_writes_markdown(tmp_path):
    out = tmp_path / "plan.md"
    assert main(["--config", str(CONFIG_PATH), "plan", "--out", str(out)]) == 0
    assert "Pre-registration" in out.read_text(encoding="utf-8")


def test_select_exits_3_on_refused_design():
    cfg = str(CONFIG_PATH.parent / "examples" / "refuse_cluster_naive.yaml")
    assert main(["--config", cfg, "select"]) == 3
    assert main(["--config", str(CONFIG_PATH), "select"]) == 0


def test_analyze_and_validate_on_csv_and_contract_exit_code(tmp_path):
    cfg = _fast_config(tmp_path)
    data = tmp_path / "exp.csv"
    simulate_hillstrom_like(2400, seed=4).to_csv(data, index=False)
    assert main(["--config", cfg, "validate", "--data", str(data)]) == 0
    assert main(["--config", cfg, "analyze", "--data", str(data), "--out", str(tmp_path / "runs")]) == 0
    run_id = (tmp_path / "runs" / "LATEST").read_text()
    assert (tmp_path / "runs" / run_id / "report.html").exists()
    assert main(["--config", cfg, "analyze", "--data", str(tmp_path / "missing.csv")]) == 2
    broken = tmp_path / "broken.csv"
    simulate_hillstrom_like(500, seed=1).drop(columns=["visit"]).to_csv(broken, index=False)
    assert main(["--config", cfg, "validate", "--data", str(broken)]) == 2


def test_demo_and_simulate_commands(tmp_path):
    cfg = _fast_config(tmp_path)
    assert main(["--config", cfg, "demo", "--n", "1800", "--out", str(tmp_path / "runs")]) == 0
    assert main(["--config", cfg, "simulate", "--out", str(tmp_path / "val")]) == 0
    vid = (tmp_path / "val" / "LATEST").read_text()
    assert (tmp_path / "val" / vid / "validation_report.html").exists()
