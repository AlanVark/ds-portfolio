import pytest

from grounded_assistant.schema import AssistantResponse
from grounded_assistant.verify import extract_numbers, number_matches, verify_response


def _doc_key(assets, doc_id):
    return next(k for k in assets.corpus.current_keys if k[0] == doc_id)


def _answer(assets, text_extra=None, version=None, number=None, quote_shift=0):
    key = _doc_key(assets, "DEF-FILL-RATE")
    doc = assets.corpus.by_key[key]
    q = "Fill rate is defined as units shipped divided by units ordered net of cancellations."
    s = doc.body.find(q) + quote_shift
    claims = [{"text": q, "kind": "evidence", "citation_ids": [0]}]
    numbers = []
    answer = q
    if number is not None:
        t = f"Fill rate at DC02 for May 2026 was {number}."
        claims.append({"text": t, "kind": "tool", "number_ids": [0]})
        numbers = [{"name": "value", "value": 0.9312, "unit": "pct", "source": "tool:metric_by_site_period"}]
        answer += " " + t
    if text_extra:
        answer += " " + text_extra
    return AssistantResponse.model_validate({
        "answer": answer, "claims": claims, "numbers": numbers,
        "citations": [{"doc_id": "DEF-FILL-RATE", "version": version or key[1], "start": s, "end": s + len(q),
                       "quote": q}]})


def _verify(assets, resp, values=(0.9312,)):
    return verify_response(resp, assets.corpus.by_key, list(values), {"DC02"}, assets.corpus.current_keys)


def test_valid_grounded_answer_passes(assets):
    rep = _verify(assets, _answer(assets, number="93.1%"))
    assert rep.ok, rep.problems


def test_shifted_span_fails(assets):
    assert any(p.startswith("citation_span_mismatch") for p in _verify(assets, _answer(assets, quote_shift=3)).problems)


def test_stale_version_citation_is_flagged(assets):
    rep = _verify(assets, _answer(assets, version=2))
    assert any(p.startswith(("stale_citation", "citation_span_mismatch")) for p in rep.problems)


@pytest.mark.parametrize("written,ok", [("93.1%", True), ("93%", True), ("93.12%", True), ("94.1%", False),
                                        ("0.93", True), ("0.95", False)])
def test_numeric_agreement_is_rounding_aware(assets, written, ok):
    assert _verify(assets, _answer(assets, number=written)).ok is ok


def test_unsupported_prose_outside_claims_is_flagged(assets):
    rep = _verify(assets, _answer(assets, text_extra="This is the best fill rate in the network."))
    assert any(p.startswith("unsupported_text") for p in rep.problems)


def test_number_helpers_mask_identifiers():
    nums = extract_numbers("DC03 in June 2026 (DEF-OTD v2, 2026-06-08) was 80.1% and 1,234 units at 06:00")
    assert nums == [(80.1, 1), (1234.0, 0)]
    assert number_matches(80.1, 1, [0.8012 * 100]) and not number_matches(80.1, 1, [0.8031 * 100])
