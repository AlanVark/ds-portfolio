import json

import pytest

from grounded_assistant.schema import ResponseParseError, make_abstention, make_refusal, parse_response

GOOD = {"answer": "Fill rate is defined as X. [DEF-FILL-RATE v3]",
        "claims": [{"text": "Fill rate is defined as X.", "kind": "evidence", "citation_ids": [0]}],
        "citations": [{"doc_id": "DEF-FILL-RATE", "version": 3, "start": 0, "end": 26,
                       "quote": "Fill rate is defined as X."}]}


def test_parses_json_wrapped_in_chatter_and_fences():
    raw = "Sure! Here you go:\n```json\n" + json.dumps(GOOD) + "\n```\nAnything else?"
    r = parse_response(raw)
    assert r.behaviour == "answer" and r.citations[0].version == 3


def test_braces_inside_strings_do_not_confuse_the_parser():
    d = dict(GOOD, answer='He said "{not json}" [DEF-FILL-RATE v3]')
    assert parse_response("x " + json.dumps(d)).answer.startswith("He said")


@pytest.mark.parametrize("raw", ["", "no json at all", '{"answer": "x", "claims": [', '{"answr": "typo"}',
                                 json.dumps(dict(GOOD, abstained=True, reason="r")),
                                 json.dumps(dict(GOOD, claims=[{"text": "t", "kind": "evidence",
                                                                "citation_ids": [5]}])),
                                 json.dumps({"answer": "x", "abstained": True}),
                                 json.dumps(dict(GOOD, numbers=[{"name": "v", "value": 1, "source": "memory"}]))])
def test_malformed_or_inconsistent_output_is_rejected(raw):
    with pytest.raises(ResponseParseError):
        parse_response(raw)


def test_abstain_and_refuse_helpers():
    assert make_abstention("no evidence").behaviour == "abstain"
    assert make_refusal("restricted").behaviour == "refuse"
