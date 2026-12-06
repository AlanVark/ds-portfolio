"""Known-truth recovery on the planted synthetic scenario (the core validation of the method)."""
import pytest


def test_all_recovery_gates_pass(planted):
    _, _, res = planted
    val = res["validation"]
    failed = [c for c in val["checks"] if not c["passed"]]
    assert not failed, failed
    assert val["passed"]


def test_planted_mix_and_policy_contributions_recovered(planted):
    _, sim, res = planted
    t = sim.truth
    b = res["bootstrap"]
    assert b["mix"]["estimate"] == pytest.approx(t["drivers"]["mix_shift"], abs=0.01)
    assert b["did_EV1"]["estimate"] == pytest.approx(t["policy_att_on_metric"], abs=0.005)
    assert b["shapley_rate_fuel"]["estimate"] == pytest.approx(t["drivers"]["fuel_reprice"], abs=0.003)
    # the truth lies inside the bootstrap interval for the design-based estimate
    assert b["did_EV1"]["ci_low"] <= t["policy_att_on_metric"] <= b["did_EV1"]["ci_high"]


def test_contributions_sum_to_total_change(planted):
    _, _, res = planted
    sh = res["shapley"]
    assert abs(sh["efficiency_gap"]) < 1e-9
    assert sum(sh["factors"].values()) == pytest.approx(res["headline"]["change"], abs=1e-9)
    assert abs(res["total_cost_bridge"]["sum_check"]) < 1e-3


def test_simpson_reversal_detected_and_explained(planted):
    _, sim, res = planted
    s = res["simpson"]
    assert s["reversal"] and s["grain"] == sim.truth["simpson_grain"]
    assert all(g["change"] < 0 for g in s["groups"]) and s["total_change"] > 0
    assert s["mix_effect"] > abs(s["rate_effect"])
    assert all(res["bootstrap"][f"route_change_{g['group']}"]["ci_high"] < 0 for g in s["groups"])


def test_reclass_detected_as_zero_sum(planted):
    _, sim, res = planted
    rc = sim.truth["reclass"]
    eps = res["reclass"]["episodes"]
    assert [e["site_id"] for e in eps] == [rc["site"]]
    e = eps[0]
    assert (e["from_bucket"], e["to_bucket"]) == (rc["from"], rc["to"])
    assert len(set(e["dates"]) & set(rc["dates"])) >= len(rc["dates"]) - 1
    assert e["amount_usd"] == pytest.approx(rc["amount_usd"], rel=0.15)
    assert e["zero_sum"]


def test_hypothesis_verdicts_match_planted_story(planted):
    _, _, res = planted
    v = {h["id"]: h["verdict"] for h in res["hypotheses"]}
    assert v["H1"] == "supported"          # mix drove the rise
    assert v["H3"] == "refuted"            # but not alone: like-for-like rates moved
    assert v["H2"] == "refuted"            # and they moved DOWN, not up
    assert v["H4_EV1"] == "supported"      # the policy sites got costlier (causal design)
    assert v["H7"] == "refuted"            # fleet 'saving' is a reclass
    assert v["H8"] == "refuted"            # not a data artefact after cleaning
    assert res["hypotheses"][0]["id"] == "H1"


def test_missing_site_excluded_like_for_like(planted):
    _, sim, res = planted
    assert res["data_quality"]["flags"]["excluded_sites"] == [sim.truth["outage_site"]]
    assert sim.truth["outage_site"] not in {r["site_id"] for r in res["rollup_site"]}


def test_regression_sanity_check_agrees_and_flips_sign(planted):
    _, _, res = planted
    r = res["regression_check"]
    assert r["agrees_with_decomposition"]
    assert r["pooled_no_fe"]["pct"] > 0 > r["segment_fe"]["pct"]


def test_metric_v1_would_report_the_reclass_as_a_saving(planted):
    _, _, res = planted
    v1, v2 = res["metric_versions"]["1.0.0"], res["metric_versions"]["2.0.0"]
    assert "rate_other" not in v1 and v2["rate_other"] > 0
    assert v1["total_change"] < v2["total_change"]
