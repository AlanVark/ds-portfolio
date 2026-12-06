"""Corpus cleaning: parse front matter, enforce the metadata contract, normalise text, drop exact and
near-duplicates, resolve versions (draft / future-dated / superseded), and split into citable passages.

Every rule is counted in the cleaning log, so the report can show exactly what was removed and why.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from .config import CorpusConfig
from .contracts import (
    COUNT_COLUMNS,
    HOUR_COLUMNS,
    PART_WHOLE,
    DataContractError,
    DocumentRecord,
    Passage,
    check_doc_metadata,
)
from .registry import SITES

log = logging.getLogger("grounded_assistant")

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)
_SMART = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
          "\u00a0": " "}


def parse_markdown(text: str) -> tuple[dict, str]:
    """Split a markdown document into (front-matter dict, body). Raises ValueError if malformed."""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    m = _FRONT_MATTER.match(norm)
    if not m:
        raise ValueError("no front matter block")
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("front matter is not a mapping")
    for k, v in list(meta.items()):
        if isinstance(v, date):
            meta[k] = v.isoformat()
    return meta, m.group(2)


def normalise_body(body: str) -> str:
    """Canonical text: LF line endings, ASCII quotes/dashes, no trailing spaces, single blank lines."""
    out = body.replace("\r\n", "\n").replace("\r", "\n")
    for k, v in _SMART.items():
        out = out.replace(k, v)
    out = "\n".join(line.rstrip() for line in out.split("\n"))
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip() + "\n"


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


@dataclass
class CleanCorpus:
    documents: list[DocumentRecord]           # every retained document (current + superseded + excluded)
    passages: list[Passage]                   # passages of retained documents
    quarantined: list[dict]
    log: list[dict]
    version: str = ""
    by_key: dict = field(default_factory=dict)

    @property
    def current_keys(self) -> set[tuple[str, int]]:
        return {d.key for d in self.documents if d.lifecycle == "current"}

    def served_passages(self) -> list[Passage]:
        return [p for p in self.passages if p.is_current]


def split_passages(doc: DocumentRecord) -> list[Passage]:
    """One passage per paragraph; headings are skipped. Offsets index into doc.body."""
    out, pos, i = [], 0, 0
    for block in doc.body.split("\n\n"):
        start = doc.body.find(block, pos)
        pos = start + len(block)
        # a heading line glued to its first paragraph is dropped, the paragraph is kept
        text = "\n".join(ln for ln in block.strip().split("\n") if not ln.startswith("#")).strip()
        if not text:
            continue
        i += 1
        s = doc.body.find(text, start)
        out.append(Passage(f"{doc.doc_id}@v{doc.version}#p{i}", doc.doc_id, doc.version, doc.title, text, s,
                           s + len(text), doc.access_level, doc.doc_type, doc.metric, doc.site,
                           doc.event_start, doc.event_end, doc.is_current))
    return out


def _log(entries: list[dict], rule: str, action: str, items: list[str]) -> None:
    entries.append({"rule": rule, "action": action, "count": len(items), "examples": items[:4]})


def clean_corpus(raw: list[tuple[str, str]], cfg: CorpusConfig) -> CleanCorpus:
    """Apply the cleaning rules in a fixed order and return the cleaned corpus plus its log."""
    entries: list[dict] = []
    as_of = date.fromisoformat(cfg.as_of)
    quarantined, parsed = [], []
    bad_parse, bad_meta, fixed = [], [], []
    for source, text in raw:
        try:
            meta, body = parse_markdown(text)
        except (ValueError, yaml.YAMLError) as exc:
            bad_parse.append(source)
            quarantined.append({"source": source, "problems": [f"parse error: {exc}"]})
            continue
        problems = check_doc_metadata(meta)
        if problems:
            bad_meta.append(f"{source}: {problems[0]}")
            quarantined.append({"source": source, "problems": problems})
            continue
        clean = normalise_body(body)
        if clean != body.strip() + "\n" or "\r" in text:
            fixed.append(source)
        parsed.append(DocumentRecord(
            doc_id=str(meta["doc_id"]), title=str(meta["title"]), version=int(meta["version"]),
            status=meta["status"], owner=str(meta["owner"]), access_level=meta["access_level"],
            effective_date=str(meta["effective_date"]), doc_type=meta["doc_type"], body=clean, source=source,
            metric=meta.get("metric") or None, site=meta.get("site") or None,
            event_start=meta.get("event_start") or None, event_end=meta.get("event_end") or None))
    _log(entries, "unparseable_front_matter", "quarantined", bad_parse)
    _log(entries, "metadata_contract", "quarantined", bad_meta)
    _log(entries, "text_normalisation", "fixed", fixed)

    # exact duplicates: same (doc_id, version) and identical normalised body
    seen, kept, exact = {}, [], []
    for d in sorted(parsed, key=lambda r: r.source):
        h = hashlib.sha256(d.body.encode()).hexdigest()
        if (d.doc_id, d.version) in seen:
            if seen[(d.doc_id, d.version)] == h:
                exact.append(d.source)
                continue
            raise DataContractError(f"{d.doc_id} v{d.version} exists twice with different content")
        seen[(d.doc_id, d.version)] = h
        kept.append(d)
    _log(entries, "exact_duplicate", "dropped", exact)

    # near-duplicates across different doc_ids: keep the earliest-published copy
    kept.sort(key=lambda r: (r.effective_date, r.doc_id, r.version))
    sh = {id(d): _shingles(d.body, cfg.shingle_size) for d in kept}
    survivors, near = [], []
    for d in kept:
        dup_of = next((s for s in survivors if s.doc_id != d.doc_id
                       and jaccard(sh[id(d)], sh[id(s)]) >= cfg.near_duplicate_jaccard), None)
        if dup_of is not None:
            near.append(f"{d.doc_id} ~ {dup_of.doc_id}")
            continue
        survivors.append(d)
    _log(entries, "near_duplicate", "dropped", near)

    # version resolution
    drafts, future, superseded = [], [], []
    by_id: dict[str, list[DocumentRecord]] = {}
    for d in survivors:
        if d.status == "draft":
            d.lifecycle = "draft"
            drafts.append(f"{d.doc_id} v{d.version}")
        elif date.fromisoformat(d.effective_date) > as_of:
            d.lifecycle = "future_effective"
            future.append(f"{d.doc_id} v{d.version}")
        else:
            by_id.setdefault(d.doc_id, []).append(d)
    for versions in by_id.values():
        versions.sort(key=lambda r: r.version)
        for d in versions[:-1]:
            d.lifecycle = "superseded"
            superseded.append(f"{d.doc_id} v{d.version}")
        versions[-1].lifecycle = "current"
    for d in survivors:
        d.is_current = d.lifecycle == "current" or (
            not cfg.version_resolution and d.lifecycle == "superseded")
    _log(entries, "draft_status", "excluded", drafts)
    _log(entries, "future_effective_date", "excluded", future)
    _log(entries, "superseded_version", "archived" if cfg.version_resolution else "kept (resolution off)",
         superseded)

    survivors.sort(key=lambda r: (r.doc_id, r.version))
    passages = [p for d in survivors for p in split_passages(d)]
    served = [d for d in survivors if d.is_current]
    digest = hashlib.sha256("".join(f"{d.doc_id}{d.version}{d.body}" for d in served).encode()).hexdigest()
    log.info("corpus cleaned: %d raw -> %d retained (%d served), %d passages", len(raw), len(survivors),
             len(served), len(passages))
    return CleanCorpus(survivors, passages, quarantined, entries, digest[:12],
                       {d.key: d for d in survivors})


def read_corpus_dir(path: str | Path) -> list[tuple[str, str]]:
    """Read every *.md file in a directory as (filename, text)."""
    p = Path(path)
    if not p.is_dir():
        raise DataContractError(f"corpus directory not found: {p}")
    files = sorted(p.glob("*.md"))
    if not files:
        raise DataContractError(f"no markdown documents in {p}")
    return [(f.name, f.read_text(encoding="utf-8")) for f in files]


# --------------------------------------------------------------------------------------------- tables
def clean_tables(raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Clean the daily load: unknown sites, exact re-loads, negative values, superseded loads, and parts
    that exceed their whole. Returns (clean tables, cleaning log)."""
    d = raw["daily_site_metrics"].copy()
    d["date"] = pd.to_datetime(d["date"])
    entries: list[dict] = []
    n0 = len(d)
    unknown = ~d["site_id"].isin(list(SITES))
    entries.append({"rule": "unknown_site_id", "action": "dropped", "count": int(unknown.sum())})
    d = d[~unknown]
    ex = d.duplicated()
    entries.append({"rule": "exact_duplicate_row", "action": "dropped", "count": int(ex.sum())})
    d = d[~ex]
    measures = [*COUNT_COLUMNS, *HOUR_COLUMNS]
    neg = (d[measures] < 0).any(axis=1) | d[measures].isna().any(axis=1)
    entries.append({"rule": "negative_or_null_measure", "action": "dropped", "count": int(neg.sum())})
    d = d[~neg]
    d = d.sort_values(["site_id", "date", "loaded_at"], kind="stable")
    superseded = d.duplicated(["site_id", "date"], keep="last")
    entries.append({"rule": "superseded_load_same_key", "action": "dropped (kept latest load)",
                    "count": int(superseded.sum())})
    d = d[~superseded].copy()
    capped = 0
    for part, whole in PART_WHOLE:
        bad = d[part] > d[whole]
        capped += int(bad.sum())
        d[part] = d[part].where(~bad, d[whole])
    entries.append({"rule": "part_exceeds_whole", "action": "capped to whole", "count": capped})
    d = d.drop(columns=["loaded_at"]).reset_index(drop=True)
    entries.append({"rule": "rows_in_out", "action": f"{n0} -> {len(d)}", "count": n0 - len(d)})
    cost = raw["site_cost_daily"].copy()
    cost["date"] = pd.to_datetime(cost["date"])
    cost = cost.drop_duplicates(["site_id", "date"], keep="last").reset_index(drop=True)
    return {"sites": raw["sites"].copy(), "daily_site_metrics": d, "site_cost_daily": cost}, entries
