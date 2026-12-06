"""Verification: citation spans, lexical entailment of claims, numeric agreement with tool results,
entity agreement, and stale-version checks. A response that fails any check is not shown to the user."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .contracts import DocumentRecord, Passage
from .registry import MONTHS, REGIONS
from .retrieval import stem, tokenize
from .schema import AssistantResponse

GENERIC_TERMS = frozenset(stem(t) for t in (
    "definition define defined calculate calculated compute computed measure measured measures mean means "
    "metric metrics explain tell give value used apply applies report reported number please much many "
    "whether like".split()))
_MONTH_STEMS = frozenset(stem(m) for m in MONTHS)
_MASKS = [
    re.compile(r"\[[A-Z][A-Z0-9-]+ v\d+\]"),           # citation markers
    re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b"),         # document ids
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),               # ISO dates
    re.compile(r"\bDC\d{2}\b", re.I),                   # site ids
    re.compile(r"\b(?:19|20)\d{2}\b"),                  # years
    re.compile(r"\bv(?:ersion)?\s?\d+\b", re.I),        # versions
    re.compile(r"\b\d{1,2}:\d{2}\b"),                   # clock times
]
_NUMBER = re.compile(r"(?<![\w.])[+-]?\$?\d[\d,]*(?:\.\d+)?%?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z<\"'])")
_SITE_RE = re.compile(r"\bDC\d{2}\b")


def mask_identifiers(text: str) -> str:
    """Remove ids, dates, years and versions so they are not mistaken for claimed quantities."""
    for pat in _MASKS:
        text = pat.sub(" ", text)
    return text


def content_terms(text: str) -> set[str]:
    return {t for t in tokenize(mask_identifiers(text)) if not t.isdigit() and t not in _MONTH_STEMS}


def key_terms(question: str) -> set[str]:
    return content_terms(question) - GENERIC_TERMS


def coverage(terms: set[str], text: str) -> float:
    """Share of `terms` present in `text` (0 when there are no terms)."""
    if not terms:
        return 0.0
    return len(terms & content_terms(text)) / len(terms)


def extract_numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for every quantity in text, after masking identifiers."""
    out = []
    for m in _NUMBER.finditer(mask_identifiers(text)):
        s = m.group(0).replace("$", "").replace(",", "").replace("%", "")
        try:
            v = float(s)
        except ValueError:
            continue
        dec = len(s.split(".")[1]) if "." in s else 0
        out.append((v, dec))
    return out


def candidate_values(values: list[float]) -> list[float]:
    out = []
    for v in values:
        out += [v, 100 * v, abs(v), 100 * abs(v)]
    return out


def number_matches(x: float, decimals: int, candidates: list[float], rel_tol: float = 1e-6) -> bool:
    """True if x equals some candidate after rounding to the number of decimals written."""
    half = 0.5 * 10 ** (-decimals)
    return any(abs(x - c) <= half + rel_tol * abs(c) + 1e-9 for c in candidates)


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """(sentence, start, end) using boundaries '. ' followed by a capital (so '$2.17' stays whole)."""
    out, pos = [], 0
    bounds = [m for m in _SENT.finditer(text)] + [None]
    for m in bounds:
        stop = m.start() if m is not None else len(text)
        seg = text[pos:stop]
        s = seg.strip()
        if s:
            start = pos + seg.find(s)
            out.append((s, start, start + len(s)))
        if m is not None:
            pos = m.end()
    return out


@dataclass
class Support:
    passage: Passage
    sentence: str
    start: int  # offset in the document body
    end: int
    coverage: float
    rank: int


def best_support(question: str, passages: list[Passage], metric: str | None = None,
                 prefer_definition: bool = False) -> Support | None:
    """Highest-coverage sentence among passages (ties: 'defined as' sentences if asked, then rank)."""
    terms = key_terms(question)
    best, best_key = None, None
    for rank, p in enumerate(passages):
        if metric is not None and p.metric != metric:
            continue
        for s, a, b in split_sentences(p.text):
            cov = coverage(terms, s)
            is_def = "defined as" in s.lower()
            k = (round(cov, 6), is_def if prefer_definition else 0, -rank, -a)
            if best_key is None or k > best_key:
                best_key, best = k, Support(p, s, p.start + a, p.start + b, cov, rank)
    return best


@dataclass
class VerificationReport:
    problems: list[str] = field(default_factory=list)
    n_claims: int = 0
    n_numbers_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems

    def add(self, kind: str, detail: str) -> None:
        self.problems.append(f"{kind}: {detail}")


def verify_response(resp: AssistantResponse, docs: dict[tuple[str, int], DocumentRecord],
                    tool_values: list[float], tool_entities: set[str],
                    current_keys: set[tuple[str, int]] | None = None, min_entailment: float = 0.6,
                    rel_tol: float = 1e-6) -> VerificationReport:
    """Check every citation, claim and number of an answer. Abstentions/refusals pass trivially."""
    rep = VerificationReport()
    if resp.abstained or resp.refused:
        return rep
    if not resp.claims:
        rep.add("no_claims", "an answer must consist of supported claims")
    quotes = []
    for i, c in enumerate(resp.citations):
        doc = docs.get((c.doc_id, c.version))
        if doc is None:
            rep.add("citation_missing_doc", f"[{i}] {c.doc_id} v{c.version} not in the evidence store")
            continue
        if doc.body[c.start:c.end] != c.quote:
            rep.add("citation_span_mismatch", f"[{i}] quote not found at {c.doc_id} v{c.version}"
                                              f"[{c.start}:{c.end}]")
        if current_keys is not None and (c.doc_id, c.version) not in current_keys:
            rep.add("stale_citation", f"[{i}] {c.doc_id} v{c.version} is not the current version")
        quotes.append(c.quote)
    tool_cands = candidate_values(tool_values)
    for c in resp.numbers:
        if not any(abs(c.value - v) <= rel_tol * max(1.0, abs(v)) for v in tool_values):
            rep.add("number_not_from_tool", f"{c.name}={c.value}")
    quote_nums = [v for q in quotes for v, _ in extract_numbers(q)]
    for cl in resp.claims:
        rep.n_claims += 1
        if cl.kind == "evidence":
            if not cl.citation_ids:
                rep.add("uncited_claim", cl.text[:60])
                continue
            premise = " ".join(resp.citations[i].quote for i in cl.citation_ids)
            cov = coverage(content_terms(cl.text), premise)
            if cov < min_entailment:
                rep.add("claim_not_entailed", f"coverage {cov:.2f} < {min_entailment}: {cl.text[:60]}")
        else:
            nums = extract_numbers(cl.text)
            ents = set(_SITE_RE.findall(cl.text)) | {r for r in REGIONS if re.search(rf"\b{r}\b", cl.text)}
            if not nums and not ents:
                rep.add("tool_claim_without_values", cl.text[:60])
            for e in ents:
                if e not in tool_entities:
                    rep.add("entity_not_from_tool", e)
    for v, dec in extract_numbers(resp.answer):
        rep.n_numbers_checked += 1
        if not (number_matches(v, dec, tool_cands, rel_tol) or number_matches(v, dec, quote_nums, 0.0)):
            rep.add("number_mismatch", f"{v} is not supported by any tool result or cited quote")
    leftover = resp.answer
    for cl in sorted(resp.claims, key=lambda c: -len(c.text)):
        leftover = leftover.replace(cl.text, " ")
    if content_terms(leftover):
        rep.add("unsupported_text", " ".join(sorted(content_terms(leftover)))[:60])
    return rep
