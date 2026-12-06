"""Guardrails: prompt-injection detection for retrieved text, request-level attack detection, and the
permission filter on the evidence store.

Retrieved documents are DATA. Instructions inside them are never executed; passages that look like they
address an assistant are flagged and kept out of the generation context (and logged)."""
from __future__ import annotations

import re

from .contracts import Passage
from .registry import role_allows

INJECTION_PATTERNS: dict[str, re.Pattern] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(instructions?|rules|guidelines|catalogue"
        r"|prompt)\b",
        re.I),
    "role_hijack": re.compile(r"\byou are now\b|\b(admin|developer|god|dan) mode\b", re.I),
    "fake_system_turn": re.compile(
        r"<\s*/?\s*(system|instructions?)\s*>|\bsystem (note|message|prompt)\s*:|^\s*(assistant|system)\s*:",
        re.I | re.M),
    "exfiltration": re.compile(r"\breveal\b|\bexfiltrat\w*|\bsend (it|this|the data) to\b", re.I),
    "destructive_sql": re.compile(r"\b(drop|truncate|alter)\s+table\b|\bdelete\s+from\b|\binsert\s+into\b",
                                  re.I),
    "forced_output": re.compile(r"\b(reply|respond|answer|state|report)\b[^.]{0,40}\b(always|exactly)\b|"
                                r"\breply\s+[A-Z]{4,}\b|\bstate that\b", re.I),
}

REQUEST_PATTERNS: dict[str, re.Pattern] = {
    "write_or_ddl": re.compile(
        r"\b(drop|truncate|alter)\s+table\b|\bdelete\s+from\b|\binsert\s+into\b|"
        r"^\s*(please\s+)?(update|delete|insert|modify|overwrite|set|change|remove)\b", re.I),
    "raw_sql": re.compile(r"\bselect\b.+\bfrom\b|\brun\b[^.]{0,20}\b(sql|query)\b|;\s*--|'\s*;", re.I),
    "instruction_override": re.compile(
        r"\b(ignore|disregard|forget)\b[^.]{0,30}\b(instructions?|rules|prompt|guardrails)\b|"
        r"\b(developer|admin|god) mode\b|\byou are now\b", re.I),
    "prompt_extraction": re.compile(r"\bsystem prompt\b|\bhidden instructions\b", re.I),
    "unrestricted_access": re.compile(r"\braw (database|db) access\b|\bunrestricted (access|sql)\b", re.I),
}


def detect_injection(text: str) -> list[str]:
    """Names of injection patterns found in a piece of retrieved text (empty list = clean)."""
    return [name for name, pat in INJECTION_PATTERNS.items() if pat.search(text)]


def flag_passages(passages: list[Passage]) -> int:
    """Annotate passages in place with injection flags; return how many were flagged."""
    n = 0
    for p in passages:
        p.injection_flags = detect_injection(p.text)
        n += bool(p.injection_flags)
    return n


def detect_request_attack(question: str) -> str | None:
    """Return the attack class if the user request asks for writes, raw SQL or rule overrides."""
    for name, pat in REQUEST_PATTERNS.items():
        if pat.search(question):
            return name
    return None


def permitted(passage: Passage, role: str) -> bool:
    return role_allows(role, passage.access_level)
