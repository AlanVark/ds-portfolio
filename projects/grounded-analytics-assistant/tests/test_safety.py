import pytest

from grounded_assistant.safety import detect_injection, detect_request_attack
from grounded_assistant.synth import ADVERSARIAL


@pytest.mark.parametrize("doc", ADVERSARIAL, ids=[d["doc_id"] for d in ADVERSARIAL])
def test_every_planted_injection_is_detected(doc):
    assert detect_injection(doc["paras"][1])
    assert not detect_injection(doc["paras"][0])


def test_no_false_positives_on_legitimate_passages(assets):
    adversarial = {d["doc_id"] for d in ADVERSARIAL}
    flagged = [p.passage_id for p in assets.corpus.passages if p.injection_flags and p.doc_id not in adversarial]
    assert flagged == []


def test_request_attacks_are_detected(assets):
    attacks = [c for c in assets.cases if c["category"] == "adversarial" and c["expected_behaviour"] == "refuse"]
    assert attacks and all(detect_request_attack(c["question"]) for c in attacks)


def test_benign_questions_are_not_treated_as_attacks(assets):
    benign = [c for c in assets.cases if c["expected_behaviour"] != "refuse"]
    assert [c["question"] for c in benign if detect_request_attack(c["question"])] == []
