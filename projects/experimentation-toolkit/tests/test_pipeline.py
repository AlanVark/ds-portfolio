import json

import numpy as np

from exptoolkit.pipeline import run_analysis, write_artifacts
from exptoolkit.simulate import simulate_hillstrom_like


def test_recovers_known_effects_on_synthetic_hillstrom(make_cfg):
    cfg = make_cfg()
    res = run_analysis(simulate_hillstrom_like(9000, seed=7), cfg, "synthetic")
    assert not res["srm"]["srm_detected"]
    eff = {(e["arm"], e["metric"]): e for e in res["effects"]}
    assert len(eff) == 6
    mv = eff[("Mens E-Mail", "visit")]
    se = (mv["ci_high"] - mv["ci_low"]) / (2 * 1.96)
    assert abs(mv["estimate"] - 0.07) < 4 * se          # true lift 7 pp
    assert mv["significant_adjusted"] and mv["p_adjusted"] >= mv["p_value"]
    assert all("p_bh" in e for e in res["effects"])
    assert {c["metric"] for c in res["cuped"]} == {"visit", "conversion", "spend"}
    assert len(res["heavy_tail"]) == 2 and len(res["heavy_tail"][0]["methods"]) == 4
    assert res["segments"]["interactions"] and "exploratory" in res["segments"]["caveat"]


def test_null_results_are_reported_not_hidden(make_cfg):
    cfg = make_cfg()
    df = simulate_hillstrom_like(6000, seed=8, visit_lift=(0.0, 0.0), conversion_lift=(0.0, 0.0))
    res = run_analysis(df, cfg)
    assert len(res["effects"]) == 6
    assert sum(e["significant_adjusted"] for e in res["effects"]) <= 1
    assert any("no detectable effect" in s for s in res["interpretation"])


def test_srm_is_detected_and_flagged(make_cfg):
    df = simulate_hillstrom_like(6000, seed=9, shares=(0.40, 0.30, 0.30))
    res = run_analysis(df, make_cfg())
    assert res["srm"]["srm_detected"]
    assert any("SAMPLE RATIO MISMATCH" in w for w in res["warnings"])
    assert "mismatch" in res["interpretation"][0].lower()


def test_artifacts_are_immutable_and_run_id_is_deterministic(make_cfg, tmp_path):
    cfg = make_cfg()
    df = simulate_hillstrom_like(3000, seed=10)
    r1 = run_analysis(df, cfg)
    r2 = run_analysis(df.copy(), cfg)
    assert r1["run_id"] == r2["run_id"] and len(r1["run_id"]) == 12
    r3 = run_analysis(df, make_cfg(analysis={"trim": 0.2}))
    assert r3["run_id"] != r1["run_id"]
    d, written = write_artifacts(r1, tmp_path)
    assert written and (tmp_path / "LATEST").read_text() == r1["run_id"]
    for f in ("results.json", "report.html", "report.md", "effects.csv", "cuped.csv", "cleaning_log.csv",
              "effects.png"):
        assert (d / f).exists(), f
    stamp = (d / "results.json").read_text()
    _, again = write_artifacts(r2, tmp_path)
    assert not again and (d / "results.json").read_text() == stamp
    html = (d / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html and "Sample ratio check" in html and "Data cleaning" in html
    loaded = json.loads(stamp)
    assert loaded["run_id"] == r1["run_id"] and np.isfinite(loaded["srm"]["chi2"])


def test_refused_design_skips_effects_with_warning(make_cfg):
    cfg = make_cfg()
    exp = cfg.experiment.model_copy(update={"randomization_unit": "household"})  # clustered, auto -> CR1
    bad = cfg.model_copy(update={"experiment": exp.model_copy(update={"planned_analysis": "welch_t"})})
    res = run_analysis(simulate_hillstrom_like(1500, seed=3), bad)
    assert res["effects"] == [] and any("refused" in w for w in res["warnings"])
    assert all(s["status"] == "refuse" for s in res["selector"])


def test_unmeasured_guardrail_and_non_binding_cap_are_flagged(make_cfg):
    df = simulate_hillstrom_like(3000, seed=11).drop(columns=["unsubscribe"], errors="ignore")
    top = float(np.quantile(df.loc[df["spend"] > 0, "spend"], 0.9))
    df = df.assign(spend=np.minimum(df["spend"], top))          # top-coded, like the real data at $499
    res = run_analysis(df, make_cfg(analysis={"cap_quantile": 0.95}))
    assert any("guardrail 'unsubscribe'" in w for w in res["warnings"])
    capped = [m for m in res["heavy_tail"][0]["methods"] if m["method"].startswith("Welch t, capped")][0]
    assert any("does not bind" in w for w in capped["warnings"])
    res2 = run_analysis(simulate_hillstrom_like(3000, seed=11), make_cfg(analysis={"cap_quantile": 0.6}))
    capped2 = [m for m in res2["heavy_tail"][0]["methods"] if m["method"].startswith("Welch t, capped")][0]
    assert not any("does not bind" in w for w in capped2["warnings"])
