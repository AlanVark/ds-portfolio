import json

from fleet_opt.cli import main
from fleet_opt.data import sample_network
from fleet_opt.monitoring import demand_input_drift, psi
from fleet_opt.pipeline import run, write_artifacts

from .conftest import CONFIG_PATH


def test_fast_pipeline_writes_versioned_artifacts(make_cfg, fixtures_dir, tmp_path):
    cfg = make_cfg()
    v, z = sample_network()
    res = run(cfg, v, z, fixtures_dir / "solomon", skip_analysis=True)
    assert res["toy_proof"]["match"]
    assert res["extensive_vs_benders"]["relative_difference"] < 1e-6
    assert {r["instance"] for r in res["routing"]} == {"solomon10_C101", "solomon12_R101"}
    assert all(r["validator"] for r in res["routing"])
    run_dir = write_artifacts(res, tmp_path)
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    for f in ("results.json", "report.html", "report.md", "plan.csv", "comparison.csv", "cleaning_log.csv"):
        assert (run_dir / f).exists()
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64" in html and "Amazon" not in html
    saved = json.loads((run_dir / "results.json").read_text())
    assert saved["recommendation"]["approval"]["required"] is True


def test_run_id_is_deterministic(make_cfg):
    from fleet_opt.pipeline import run_id_for

    v, z = sample_network()
    cfg = make_cfg()
    assert run_id_for(v, z, cfg, {}) == run_id_for(v, z, cfg, {})
    assert run_id_for(v, z.assign(demand_p50=z["demand_p50"] + 1), cfg, {}) != run_id_for(v, z, cfg, {})


def test_cli_validate_dirty_tables_ok(fixtures_dir):
    rc = main(["--config", str(CONFIG_PATH), "validate",
               "--vehicles", str(fixtures_dir / "vehicles_dirty.csv"),
               "--zones", str(fixtures_dir / "zones_dirty.csv")])
    assert rc == 0


def test_cli_returns_2_on_contract_violation(tmp_path, fixtures_dir):
    bad = tmp_path / "vehicles.csv"
    bad.write_text("type,fixed_cost\nvan,100\n")
    rc = main(["--config", str(CONFIG_PATH), "validate", "--vehicles", str(bad),
               "--zones", str(fixtures_dir / "zones_dirty.csv")])
    assert rc == 2


def test_cli_returns_3_and_refuses_infeasible_input(tmp_path):
    v, z = sample_network()
    vp, zp = tmp_path / "v.csv", tmp_path / "z.csv"
    v.to_csv(vp, index=False)
    z.assign(x_km=z["x_km"] * 50).to_csv(zp, index=False)   # every zone out of reach
    assert main(["--config", str(CONFIG_PATH), "plan", "--vehicles", str(vp), "--zones", str(zp)]) == 3


def test_monitoring_signals():
    assert psi([1, 2, 3, 4, 5] * 40, [1, 2, 3, 4, 5] * 40) < 1e-9
    assert psi(list(range(200)), [x + 100 for x in range(200)]) > 0.25
    drift = demand_input_drift({"a": 100, "b": 50}, {"a": 130, "c": 10})
    assert any("+30%" in d for d in drift)
    assert any("'c'" in d for d in drift) and any("'b'" in d for d in drift)
