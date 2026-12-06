import json

from causal_impact.hillstrom import read_hillstrom
from causal_impact.montecarlo import monte_carlo_draws, summarise_monte_carlo
from causal_impact.pipeline import run, write_artifacts
from causal_impact.simulate import simulate_panel

from .conftest import HILLSTROM_FIXTURE


def test_comparison_table_covers_every_estimator(make_cfg):
    cfg = make_cfg()
    res = run(simulate_panel(cfg.simulation), cfg)
    names = [r["estimator"] for r in res["comparison_table"]]
    assert len(names) == 7
    assert sum(r["role"] == "primary" for r in res["comparison_table"]) == 1
    assert all(r["true_value"] is not None for r in res["comparison_table"])
    assert set(res["group_decisions"]["segment"]) == {"large", "small"}
    assert set(res["group_decisions"]["cohort"]) == {"30", "42", "54"}


def test_full_report_with_hillstrom_section(make_cfg, tmp_path):
    cfg = make_cfg(dirty_records=3)
    cfg = cfg.model_copy(update={"hillstrom": cfg.hillstrom.model_copy(update={"n_boot": 19})})
    res = run(simulate_panel(cfg.simulation), cfg, hillstrom_df=read_hillstrom(HILLSTROM_FIXTURE))
    run_dir = write_artifacts(res, tmp_path)
    for name in ("estimator_comparison.csv", "cleaning_log.csv", "balance.csv", "hillstrom_validation.csv",
                 "propensity_overlap.png", "hillstrom_validation.png", "estimator_comparison.png"):
        assert (run_dir / name).exists(), name
    page = (run_dir / "report.html").read_text(encoding="utf-8")
    for section in ("Cleaning removed", "AIPW", "Hillstrom", "E-value", "balance"):
        assert section in page, section
    payload = json.loads((run_dir / "results.json").read_text())
    assert payload["cleaning"]["rows_dropped"] == 15
    assert payload["hillstrom"]["outcomes"]["visit"]["benchmark_att"]["estimate"] is not None


def test_monte_carlo_chunks_pool_to_the_same_answer(make_cfg):
    cfg = make_cfg(n_stations=60)
    whole = monte_carlo_draws(cfg, reps=2, n_boot=49)
    parts = (monte_carlo_draws(cfg, reps=1, n_boot=49)
             + monte_carlo_draws(cfg, reps=1, n_boot=49, rep_offset=1))
    assert whole == parts
    s = summarise_monte_carlo(whole)
    for k in ("cohort_time_bias", "twfe_bias", "aipw_bias", "ipw_bias", "regression_cr1_coverage"):
        assert k in s
