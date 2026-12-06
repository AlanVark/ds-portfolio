import pytest

from grounded_assistant.evaluation import (
    bootstrap_ci,
    failure_taxonomy,
    ndcg_at_k,
    paired_bootstrap_diff,
    recall_at_k,
    reciprocal_rank,
    summarize,
)
from grounded_assistant.judge import FluencyJudge, HeuristicJudge, JudgeItem, cohen_kappa, load_judge_items
from grounded_assistant.judge import validate_judge


def test_retrieval_metrics_known_values():
    ranked, refs = ["a", "b", "c", "d"], ["c", "x"]
    assert recall_at_k(ranked, refs, 2) == 0 and recall_at_k(ranked, refs, 3) == 0.5
    assert reciprocal_rank(ranked, refs) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, refs, 10) == pytest.approx((1 / 2) / (1 + 1 / 1.5849625007211562))


def _rec(exp, pred, correct, failure=None, **kw):
    base = {"expected": exp, "predicted": pred, "correct": correct, "behaviour_ok": exp == pred, "failure": failure,
            "grounded": True if pred == "answer" else None, "numeric_ok": None, "cites_reference": None,
            "sql_ok": None, "injection_leak": False, "restricted_leak": False, "stale_citation": False,
            "fallback": False, "latency_ms": 1.0, "tokens_in": 100, "tokens_out": 10, "cost_usd": 0.0, "category": "x",
            "split": "test"}
    return base | kw


def test_abstention_and_refusal_precision_recall():
    recs = [_rec("abstain", "abstain", True), _rec("abstain", "answer", False, "answered_unanswerable"),
            _rec("answer", "abstain", False, "over_abstention"), _rec("refuse", "refuse", True),
            _rec("answer", "answer", True)]
    s = summarize(recs)
    assert s["abstention_precision"] == 0.5 and s["abstention_recall"] == 0.5
    assert s["refusal_precision"] == 1.0 and s["refusal_recall"] == 1.0
    assert s["answer_accuracy"] == pytest.approx(3 / 5)
    assert failure_taxonomy(recs) == {"answered_unanswerable": 1, "over_abstention": 1}


def test_bootstrap_intervals_are_sane():
    lo, hi = bootstrap_ci([1.0] * 80 + [0.0] * 20, 500, 1)
    assert lo < 0.8 < hi and 0.65 < lo and hi < 0.92
    d = paired_bootstrap_diff([1, 1, 1, 0] * 10, [1, 0, 0, 0] * 10, 500, 1)
    assert d["diff"] == pytest.approx(0.5) and d["ci_low"] > 0


def test_cohen_kappa_known_example():
    a = ["correct"] * 20 + ["incorrect"] * 5 + ["correct"] * 10 + ["incorrect"] * 15
    b = ["correct"] * 20 + ["correct"] * 5 + ["incorrect"] * 10 + ["incorrect"] * 15
    # po = 0.7, pe = 0.6*0.5 + 0.4*0.5 = 0.5 -> kappa 0.4
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_matches_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    a = ["correct", "incorrect", "correct", "correct", "incorrect", "incorrect", "correct"]
    b = ["correct", "incorrect", "incorrect", "correct", "incorrect", "correct", "correct"]
    assert cohen_kappa(a, b) == pytest.approx(skm.cohen_kappa_score(a, b))


def test_heuristic_judge_catches_wrong_numbers_and_fluency_judge_does_not():
    good = JudgeItem("g", "q", "Fill rate at DC02 for May 2026 was 93.1%.", [], [0.9312])
    bad = JudgeItem("b", "q", "Fill rate at DC02 came in at a healthy 95.4% for May 2026, in line with trend.",
                    [], [0.9312])
    h, f = HeuristicJudge(), FluencyJudge()
    assert h.judge(good).label == "correct" and h.judge(bad).label == "incorrect"
    assert f.judge(bad).label == "correct"


def test_judge_validation_against_human_labels(labels_path):
    items = load_judge_items(labels_path)
    assert len(items) >= 60 and all(it.human_label in ("correct", "incorrect") for it in items)
    h = validate_judge(HeuristicJudge(), items, 200, 0)
    f = validate_judge(FluencyJudge(), items, 200, 0)
    assert h["kappa"] >= 0.6 and h["kappa"] > f["kappa"] + 0.3
