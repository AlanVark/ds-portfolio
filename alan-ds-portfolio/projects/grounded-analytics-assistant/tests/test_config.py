import pytest
from pydantic import ValidationError

from grounded_assistant.config import Config, load_config


def test_default_config_loads(cfg):
    assert cfg.evaluation.headline_pipeline in cfg.evaluation.pipelines
    assert cfg.gates.max_injection_leaks == 0


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"retrieval": {"k": 5, "bogus": 1}})


@pytest.mark.parametrize("raw", [
    {"retrieval": {"k": 10, "candidate_pool": 5}},
    {"bedrock": {"enabled": True, "model_id": ""}},
    {"evaluation": {"pipelines": ["hybrid", "gpt_magic"], "headline_pipeline": "hybrid"}},
    {"evaluation": {"pipelines": ["lexical"], "headline_pipeline": "hybrid"}},
    {"synthetic": {"start_date": "2026-01-01", "end_date": "2026-01-20"}},
    {"corpus": {"as_of": "2025-01-01"}},
])
def test_cross_field_rules(raw):
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_yaml_roundtrip(tmp_path, cfg):
    import yaml

    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    assert load_config(p) == cfg
