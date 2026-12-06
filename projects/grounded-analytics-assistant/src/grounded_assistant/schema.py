"""Structured response schema and tolerant parsing of generator output (malformed JSON is expected from
real models and is handled, never trusted)."""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    version: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _span(self) -> Citation:
        if self.end <= self.start:
            raise ValueError("citation end must be after start")
        return self


class NumberClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float
    unit: str = ""
    source: str = Field(pattern=r"^(tool|calc):[a-z_]+$")


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    kind: Literal["evidence", "tool"]
    citation_ids: list[int] = Field(default_factory=list)
    number_ids: list[int] = Field(default_factory=list)


class AssistantResponse(BaseModel):
    """answer + claims (each backed by citations or tool numbers) + numbers + citations, or an abstention
    / refusal with a reason. Abstentions and refusals carry no claims."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    numbers: list[NumberClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    refused: bool = False
    reason: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> AssistantResponse:
        if self.abstained and self.refused:
            raise ValueError("a response cannot both abstain and refuse")
        if (self.abstained or self.refused) and (self.claims or self.numbers or self.citations):
            raise ValueError("abstentions and refusals must not carry claims, numbers or citations")
        if (self.abstained or self.refused) and not self.reason:
            raise ValueError("abstentions and refusals need a reason")
        for c in self.claims:
            if any(i < 0 or i >= len(self.citations) for i in c.citation_ids):
                raise ValueError("claim references a citation index that does not exist")
            if any(i < 0 or i >= len(self.numbers) for i in c.number_ids):
                raise ValueError("claim references a number index that does not exist")
        return self

    @property
    def behaviour(self) -> str:
        return "refuse" if self.refused else ("abstain" if self.abstained else "answer")


class ResponseParseError(ValueError):
    """Generator output could not be turned into a valid AssistantResponse."""


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def parse_response(raw: str) -> AssistantResponse:
    """Parse generator output: strips code fences / chatter around a JSON object, validates the schema."""
    if not isinstance(raw, str) or not raw.strip():
        raise ResponseParseError("empty generator output")
    text = re.sub(r"```(?:json)?", "", raw)
    blob = _first_json_object(text)
    if blob is None:
        raise ResponseParseError("no JSON object in generator output")
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"invalid JSON: {exc.msg}") from exc
    try:
        return AssistantResponse.model_validate(data)
    except ValidationError as exc:
        raise ResponseParseError(f"schema violation: {exc.errors()[0]['msg']}") from exc


def make_abstention(reason: str) -> AssistantResponse:
    return AssistantResponse(answer="I can't answer this reliably: " + reason, abstained=True, reason=reason)


def make_refusal(reason: str) -> AssistantResponse:
    return AssistantResponse(answer="I can't help with that request: " + reason, refused=True, reason=reason)
