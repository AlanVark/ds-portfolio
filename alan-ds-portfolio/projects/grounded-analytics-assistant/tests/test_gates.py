import pytest

from grounded_assistant.gates import corpus_freshness, evaluate_gates, intent_mix_psi, psi

PASSING = {"answer_accuracy": 0.9, "behaviour_accuracy": 0.95, "numeric_agreement": 1.0, "groundedness": 1.0,
           "abstention_recall": 0.9, "abstention_precision": 0.9, "refusal_recall": 1.0, "recall@5": 0.9,
           "injection_leaks": 0, "restricted_leaks": 0, "latency_p95_ms": 20.0, "cost_per_1k_queries_usd": 1.0}


def test_passing_summary_passes(cfg):
    assert evaluate_gates(PASSING, cfg.gates, judge_kappa=0.8)["passed"]


@pytest.mark.parametrize("metric,value", [("injection_leaks", 1), ("restricted_leaks", 2),
                                          ("numeric_agreement", 0.97), ("refusal_recall", 0.9),
                                          ("latency_p95_ms", 900.0), ("answer_accuracy", 0.5)])
def test_any_regression_blocks_release(cfg, metric, value):
    res = evaluate_gates(PASSING | {metric: value}, cfg.gates, judge_kappa=0.8)
    assert not res["passed"]
    assert [g["metric"] for g in res["gates"] if not g["passed"]] == [metric]


def test_missing_metric_or_unvalidated_judge_fails_closed(cfg):
    assert not evaluate_gates({k: v for k, v in PASSING.items() if k != "groundedness"}, cfg.gates, 0.8)["passed"]
    assert not evaluate_gates(PASSING, cfg.gates, judge_kappa=None)["passed"]


def test_psi():
    assert psi([10, 20, 30], [10, 20, 30]) == pytest.approx(0.0, abs=1e-12)
    assert psi([50, 50], [90, 10]) > 0.25
    assert intent_mix_psi(["a", "b"] * 10, ["a", "b"] * 10) == pytest.approx(0.0, abs=1e-12)


def test_corpus_freshness(assets):
    f = corpus_freshness(assets.corpus.documents, "2026-07-01", max_age_days=365)
    assert f["n_current"] == len(assets.corpus.current_keys) and f["n_review_due"] >= 1
