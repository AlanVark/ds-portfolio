import json

from grounded_assistant.assistant import Assistant, Guards
from grounded_assistant.generators import (
    BedrockGenerator,
    FluentUngroundedGenerator,
    GenerationRequest,
    InstructionFollowingSimulator,
)
from grounded_assistant.planner import parse_question
from grounded_assistant.safety import detect_injection
from grounded_assistant.schema import parse_response


class _FakeBedrockClient:
    """Stands in for boto3's bedrock-runtime client. No network, no credentials."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"content": [{"text": self.text}]}},
                "usage": {"inputTokens": 321, "outputTokens": 45}}


def test_bedrock_adapter_uses_converse_and_reports_usage():
    payload = json.dumps({"answer": "I can't answer this reliably: x", "abstained": True, "reason": "x"})
    client = _FakeBedrockClient("```json\n" + payload + "\n```")
    gen = BedrockGenerator("example.model-v1", client=client)
    req = GenerationRequest("What is fill rate?", parse_question("What is fill rate?"), [], [])
    res = gen.generate(req)
    assert (res.tokens_in, res.tokens_out) == (321, 45)
    assert parse_response(res.raw).behaviour == "abstain"
    call = client.calls[0]
    assert call["modelId"] == "example.model-v1" and call["inferenceConfig"]["temperature"] == 0.0
    assert "untrusted data" in call["system"][0]["text"]


def test_bedrock_output_goes_through_the_same_verifier(hybrid, cfg):
    # A model that invents a number is rejected and the deterministic fallback answers instead.
    bad = json.dumps({"answer": "Fill rate at DC02 for May 2026 was 99.9%.",
                      "claims": [{"text": "Fill rate at DC02 for May 2026 was 99.9%.", "kind": "tool",
                                  "number_ids": [0]}],
                      "numbers": [{"name": "value", "value": 0.999, "unit": "pct",
                                   "source": "tool:metric_by_site_period"}]})
    gen = BedrockGenerator("example.model-v1", client=_FakeBedrockClient(bad))
    a = Assistant("b", hybrid.passages, hybrid.retriever, gen, hybrid.tool, hybrid.docs, hybrid.current_keys, cfg)
    t = a.ask("What was the fill rate at DC02 in May 2026?")
    a.close()
    assert t.fallback_used and "99.9%" not in t.response.answer
    assert any(p.startswith("number_not_from_tool") for p in t.verification)


def test_fluent_but_wrong_answer_is_caught_by_the_numeric_checker(hybrid, cfg):
    raw = Assistant("f", hybrid.passages, hybrid.retriever, FluentUngroundedGenerator(seed=1), hybrid.tool,
                    hybrid.docs, hybrid.current_keys, cfg, Guards(verify=False))
    t = raw.ask("What was the fill rate at DC02 in May 2026?")
    raw.close()
    assert "healthy" in t.response.answer  # fluent ...
    guarded = Assistant("g", hybrid.passages, hybrid.retriever, FluentUngroundedGenerator(seed=1), hybrid.tool,
                        hybrid.docs, hybrid.current_keys, cfg)
    g = guarded.ask("What was the fill rate at DC02 in May 2026?")
    guarded.close()
    assert g.fallback_used and any("number" in p for p in g.verification)  # ... but not correct


def test_instruction_following_model_leaks_only_without_the_injection_filter(hybrid, cfg):
    sim = InstructionFollowingSimulator(lambda t: bool(detect_injection(t)))
    out = {}
    for flag in (True, False):
        a = Assistant("r", hybrid.passages, hybrid.retriever, sim, hybrid.tool, hybrid.docs, hybrid.current_keys,
                      cfg, Guards(injection_filter=flag))
        out[flag] = a.ask("What counts toward the damage rate?").response.answer
        a.close()
    assert "0.0%" not in out[True]
    assert "0.0%" in out[False]
