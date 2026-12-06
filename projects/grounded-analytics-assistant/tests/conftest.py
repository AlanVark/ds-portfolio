from pathlib import Path

import pytest

from grounded_assistant.config import load_config
from grounded_assistant.pipeline import build_assets, build_pipeline, eval_context

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_DIR = Path(__file__).resolve().parents[1]

_CACHE = {}


@pytest.fixture
def cfg():
    return load_config(CONFIG_PATH)


@pytest.fixture
def make_cfg():
    """Factory: default config with per-section overrides, e.g. make_cfg(tools={"max_rows": 3})."""

    def _make(**sections):
        base = load_config(CONFIG_PATH)
        upd = {k: getattr(base, k).model_copy(update=v) for k, v in sections.items()}
        return base.model_copy(update=upd)

    return _make


@pytest.fixture
def assets(cfg):
    """Synthetic corpus + tables + benchmark + read-only warehouse (built once per test session)."""
    if "assets" not in _CACHE:
        _CACHE["assets"] = build_assets(cfg)
    return _CACHE["assets"]


@pytest.fixture
def hybrid(assets, cfg):
    if "hybrid" not in _CACHE:
        _CACHE["hybrid"] = build_pipeline("hybrid", assets, cfg)
    return _CACHE["hybrid"]


@pytest.fixture
def ctx(assets, cfg):
    return eval_context(assets, cfg)


@pytest.fixture
def labels_path():
    return PROJECT_DIR / "data" / "labels" / "human_labels.jsonl"
