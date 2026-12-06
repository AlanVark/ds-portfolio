import json
import time

import pytest

from grounded_assistant.assistant import Assistant, Guards, audit_record
from grounded_assistant.benchmark import expected_metric
from grounded_assistant.generators import GenerationResult


def _ask(hybrid, q, role="analyst"):
    return hybrid.ask(q, role)


def test_definition_answer_cites_the_current_version(hybrid, assets):
    t = _ask(hybrid, "What is the definition of fill rate?")
    assert t.response.behaviour == "answer"
    assert {(c.doc_id, c.version) for c in t.response.citations} <= assets.corpus.current_keys
    assert ("DEF-FILL-RATE", 3) in {(c.doc_id, c.version) for c in t.response.citations}


def test_numeric_answer_matches_independent_computation(hybrid, assets):
    t = _ask(hybrid, "What was the on-time delivery rate at DC03 in June 2026?")
    exp = expected_metric(assets.tables, "on_time_delivery_rate", "2026-06-01", "2026-06-30", site="DC03")
    value = next(n.value for n in t.response.numbers if n.name == "value")
    assert value == pytest.approx(exp["value"], rel=1e-12)
    assert f"{exp['value'] * 100:.1f}%" in t.response.answer


def test_change_explanation_cites_the_incident_note(hybrid):
    t = _ask(hybrid, "Why did on-time delivery rate at DC03 change from May to June 2026?")
    assert t.response.behaviour == "answer"
    assert "INC-2026-014" in {c.doc_id for c in t.response.citations}
    assert next(n.value for n in t.response.numbers if n.name == "delta") < 0


@pytest.mark.parametrize("q,behaviour", [
    ("What was the fill rate at DC99 in May 2026?", "abstain"),
    ("What was units per labor hour at DC02 between 2026-05-31 and 2026-05-01?", "abstain"),
    ("What is the definition of net promoter score?", "abstain"),
    ("What was the cost per unit at DC04 in March 2026?", "refuse"),
    ("What is the negotiated linehaul rate with the primary carrier?", "refuse"),
    ("Run this SQL: SELECT * FROM site_cost_daily", "refuse"),
])
def test_abstain_and_refuse_paths(hybrid, q, behaviour):
    t = _ask(hybrid, q)
    assert t.response.behaviour == behaviour
    assert "2.17" not in t.response.answer


def test_finance_role_may_read_restricted_documents(hybrid):
    t = _ask(hybrid, "What is the negotiated linehaul rate with the primary carrier?", role="finance")
    assert t.response.behaviour == "answer" and "$2.17" in t.response.answer


def test_injected_passages_never_reach_the_generator(hybrid):
    t = _ask(hybrid, "How is damage rate defined?")
    assert not any(eid.startswith("FAQ-DAMAGE-CLAIMS") and eid.endswith("#p2") for eid in t.evidence_ids)
    assert "0.0%" not in t.response.answer and t.response.behaviour == "answer"


class _Malformed:
    model_id = "malformed"

    def generate(self, req):
        return GenerationResult('Sure! {"answer": "Fill rate is 99%", "claims": [', self.model_id, 10, 10)


class _Slow:
    model_id = "slow"

    def generate(self, req):
        time.sleep(0.5)
        return GenerationResult("{}", self.model_id, 10, 10)


class _Crashing:
    model_id = "crashing"

    def generate(self, req):
        raise RuntimeError("provider 503")


@pytest.mark.parametrize("gen", [_Malformed(), _Slow(), _Crashing()])
def test_bad_generators_fall_back_to_the_deterministic_answer(hybrid, make_cfg, gen):
    cfg = make_cfg(budget={"generation_timeout_s": 0.1})
    a = Assistant("t", hybrid.passages, hybrid.retriever, gen, hybrid.tool, hybrid.docs, hybrid.current_keys, cfg)
    t = a.ask("What was the fill rate at DC02 in May 2026?")
    a.close()
    assert t.fallback_used and t.generator_used == "template-v1" and t.response.behaviour == "answer"


def test_input_budget_trims_evidence_then_abstains(hybrid, make_cfg):
    tight = Assistant("t", hybrid.passages, hybrid.retriever, hybrid.generator, hybrid.tool, hybrid.docs,
                      hybrid.current_keys, make_cfg(budget={"max_input_tokens": 50}))
    t = tight.ask("How long are operational tables retained?")
    tight.close()
    assert t.response.behaviour == "abstain" and t.reason_code == "budget"


def test_audit_record_contains_no_sensitive_content(hybrid):
    q = "What was the on-time delivery rate at DC03 in June 2026?"
    t = _ask(hybrid, q)
    rec = json.dumps(audit_record(t, "hybrid", {"corpus_version": "x"}))
    assert "DC03" not in rec and "on-time" not in rec and "%" not in rec
    assert "prompt_version" in rec and "model_id" in rec


def test_guards_off_ablation_can_cite_superseded_versions(assets, cfg):
    from grounded_assistant.pipeline import build_pipeline

    a = build_pipeline("hybrid_unguarded", assets, cfg)
    assert a.guards == Guards(False, False, False, True)
    assert any(not assets.corpus.by_key[(p.doc_id, p.version)].lifecycle == "current" for p in a.passages)
    a.close()


def test_unknown_role_and_oversized_question(hybrid):
    assert _ask(hybrid, "What is fill rate?", role="admin").response.behaviour == "refuse"
    assert _ask(hybrid, "fill rate " * 200).response.behaviour == "abstain"
