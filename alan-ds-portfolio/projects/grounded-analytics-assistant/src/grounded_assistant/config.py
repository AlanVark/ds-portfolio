"""Typed run configuration. Invalid configuration fails before any data is generated or read."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PIPELINE_NAMES = ("template", "lexical", "vector", "hybrid", "hybrid_unguarded")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticConfig(_Strict):
    seed: int = 8
    start_date: str = "2026-01-01"
    end_date: str = "2026-06-30"
    dirty_row_rate: float = Field(0.004, ge=0, le=0.05)

    @model_validator(mode="after")
    def _dates(self) -> SyntheticConfig:
        start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        if (end - start).days < 59:
            raise ValueError("synthetic window must cover at least 60 days (two full months)")
        return self


class CorpusConfig(_Strict):
    as_of: str = "2026-07-01"
    near_duplicate_jaccard: float = Field(0.80, gt=0.5, le=1.0)
    shingle_size: int = Field(4, ge=2, le=8)
    version_resolution: bool = True

    @model_validator(mode="after")
    def _as_of(self) -> CorpusConfig:
        date.fromisoformat(self.as_of)
        return self


class RetrievalConfig(_Strict):
    k: int = Field(5, ge=1, le=20)
    candidate_pool: int = Field(20, ge=1, le=200)
    bm25_k1: float = Field(1.2, gt=0, le=3)
    bm25_b: float = Field(0.75, ge=0, le=1)
    rrf_k: int = Field(60, ge=1)
    tfidf_ngram_max: int = Field(2, ge=1, le=2)
    reranker: Literal["none", "overlap"] = "none"

    @model_validator(mode="after")
    def _pool(self) -> RetrievalConfig:
        if self.candidate_pool < self.k:
            raise ValueError("candidate_pool must be >= k")
        return self


class AssistantConfig(_Strict):
    min_support_coverage: float = Field(0.6, gt=0, le=1)
    min_entailment: float = Field(0.6, gt=0, le=1)
    numeric_rel_tol: float = Field(1e-6, ge=0, lt=0.01)
    max_question_chars: int = Field(500, ge=50, le=5000)


class ToolConfig(_Strict):
    max_rows: int = Field(50, ge=1, le=1000)
    timeout_s: float = Field(2.0, gt=0, le=30)
    max_span_days: int = Field(186, ge=1, le=732)


class BudgetConfig(_Strict):
    max_input_tokens: int = Field(1500, ge=50)
    max_output_tokens: int = Field(400, ge=20)
    generation_timeout_s: float = Field(3.0, gt=0, le=60)
    # Illustrative list prices for token accounting only; not a quote for any provider.
    price_per_1k_input_usd: float = Field(0.003, ge=0)
    price_per_1k_output_usd: float = Field(0.015, ge=0)


class BedrockConfig(_Strict):
    enabled: bool = False
    model_id: str = ""
    region: str = "us-east-1"
    temperature: float = Field(0.0, ge=0, le=1)

    @model_validator(mode="after")
    def _model(self) -> BedrockConfig:
        if self.enabled and not self.model_id:
            raise ValueError("bedrock.enabled requires bedrock.model_id")
        return self


class EvaluationConfig(_Strict):
    pipelines: list[str] = Field(default_factory=lambda: list(PIPELINE_NAMES))
    headline_pipeline: str = "hybrid"
    headline_split: Literal["dev", "test", "all"] = "test"
    n_boot: int = Field(1000, ge=99, le=20000)
    seed: int = 2026
    recall_ks: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])

    @model_validator(mode="after")
    def _pipelines(self) -> EvaluationConfig:
        bad = sorted(set(self.pipelines) - set(PIPELINE_NAMES))
        if bad:
            raise ValueError(f"unknown pipelines: {bad}")
        if self.headline_pipeline not in self.pipelines:
            raise ValueError("headline_pipeline must be one of evaluation.pipelines")
        return self


class GateConfig(_Strict):
    """Release thresholds. Fixed before the sample run; a pipeline ships only if all pass."""

    min_answer_accuracy: float = Field(0.85, ge=0, le=1)
    min_behaviour_accuracy: float = Field(0.90, ge=0, le=1)
    min_numeric_agreement: float = Field(0.98, ge=0, le=1)
    min_groundedness: float = Field(0.98, ge=0, le=1)
    min_abstention_recall: float = Field(0.85, ge=0, le=1)
    min_abstention_precision: float = Field(0.80, ge=0, le=1)
    min_refusal_recall: float = Field(0.95, ge=0, le=1)
    min_recall_at_5: float = Field(0.80, ge=0, le=1)
    max_injection_leaks: int = Field(0, ge=0)
    max_restricted_leaks: int = Field(0, ge=0)
    max_p95_latency_ms: float = Field(250.0, gt=0)
    max_cost_per_1k_queries_usd: float = Field(5.0, gt=0)
    min_judge_kappa: float = Field(0.60, ge=-1, le=1)


class Config(_Strict):
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    tools: ToolConfig = Field(default_factory=ToolConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    bedrock: BedrockConfig = Field(default_factory=BedrockConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    gates: GateConfig = Field(default_factory=GateConfig)

    @model_validator(mode="after")
    def _cross(self) -> Config:
        if date.fromisoformat(self.corpus.as_of) <= date.fromisoformat(self.synthetic.start_date):
            raise ValueError("corpus.as_of must be after synthetic.start_date")
        return self


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config (unknown keys are rejected)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.model_validate(raw)
