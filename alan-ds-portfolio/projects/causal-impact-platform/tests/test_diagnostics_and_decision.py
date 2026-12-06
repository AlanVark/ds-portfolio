from causal_impact.config import DecisionConfig
from causal_impact.decision import DO_NOT_ROLL_OUT, HOLD_DESIGN_FAILED, INCONCLUSIVE, ROLL_OUT, recommend
from causal_impact.pipeline import run
from causal_impact.simulate import simulate_panel


def test_violated_parallel_trends_is_detected_and_blocks_rollout(make_cfg):
    cfg = make_cfg(scenario="violated_trend")
    res = run(simulate_panel(cfg.simulation), cfg)
    assert res["diagnostics"]["pretrend"]["p_value"] < cfg.decision.pretrend_p_min
    assert res["decision"]["decision"] == HOLD_DESIGN_FAILED
    assert "pretrend" in res["decision"]["failed_gates"]


def test_parallel_design_passes_gates_and_rolls_out(make_cfg):
    cfg = make_cfg()
    res = run(simulate_panel(cfg.simulation), cfg)
    assert res["diagnostics"]["placebo"]["covers_zero"]
    assert res["decision"]["decision"] == ROLL_OUT


def test_null_effect_is_not_rolled_out(make_cfg):
    cfg = make_cfg(scenario="null")
    res = run(simulate_panel(cfg.simulation), cfg)
    assert res["decision"]["decision"] in {INCONCLUSIVE, HOLD_DESIGN_FAILED}


def test_segments_report_heterogeneous_effects(make_cfg):
    cfg = make_cfg()
    seg = run(simulate_panel(cfg.simulation), cfg)["segments"]
    assert set(seg) == {"large", "small"}
    assert seg["large"]["true_value"] < seg["small"]["true_value"]  # bigger savings at large sites


def test_recommend_rules():
    cfg = DecisionConfig(min_practical_effect=0.02)
    ok = {"pretrend": True, "placebo_covers_zero": True}
    good = {"estimate": -0.10, "ci_low": -0.12, "ci_high": -0.08}
    tiny = {"estimate": -0.01, "ci_low": -0.015, "ci_high": -0.005}
    harm = {"estimate": 0.05, "ci_low": 0.03, "ci_high": 0.07}
    assert recommend(good, ok, cfg)["decision"] == ROLL_OUT
    assert recommend(tiny, ok, cfg)["decision"] == INCONCLUSIVE
    assert recommend(harm, ok, cfg)["decision"] == DO_NOT_ROLL_OUT
    assert recommend(good, {**ok, "pretrend": False}, cfg)["decision"] == HOLD_DESIGN_FAILED
    assert recommend(good, {**ok, "pretrend": None}, cfg)["decision"] == ROLL_OUT  # n/a is not a fail
