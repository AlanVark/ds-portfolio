import json

from causal_impact.pipeline import run, run_id_for, write_artifacts
from causal_impact.simulate import simulate_panel


def test_artifacts_are_versioned_and_complete(make_cfg, tmp_path):
    cfg = make_cfg()
    res = run(simulate_panel(cfg.simulation), cfg)
    run_dir = write_artifacts(res, tmp_path)
    for name in ("results.json", "report.html", "report.md", "event_study.png", "att_gt.csv"):
        assert (run_dir / name).exists(), name
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    payload = json.loads((run_dir / "results.json").read_text())
    assert payload["decision"]["decision"] in {"ROLL_OUT", "DO_NOT_ROLL_OUT", "INCONCLUSIVE",
                                               "HOLD_DESIGN_FAILED"}
    assert "true_value" in payload["overall"]


def test_run_id_is_deterministic_and_config_sensitive(make_cfg):
    cfg = make_cfg()
    df = simulate_panel(cfg.simulation)
    assert run_id_for(df, cfg) == run_id_for(df.copy(), cfg)
    assert run_id_for(df, cfg) != run_id_for(df, make_cfg(n_boot=299))
