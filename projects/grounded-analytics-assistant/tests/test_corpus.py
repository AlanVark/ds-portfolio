import pytest

from grounded_assistant.contracts import DataContractError, check_doc_metadata
from grounded_assistant.corpus import clean_corpus, normalise_body, parse_markdown, split_passages
from grounded_assistant.synth import DEFINITIONS, generate_corpus


def _log(corpus, rule):
    return next(e for e in corpus.log if e["rule"] == rule)


def test_parse_front_matter_and_dates():
    meta, body = parse_markdown("---\ndoc_id: DEF-X\nversion: 2\neffective_date: 2026-01-01\n---\nHello.\n")
    assert meta["doc_id"] == "DEF-X" and meta["version"] == 2 and meta["effective_date"] == "2026-01-01"
    assert body.strip() == "Hello."
    with pytest.raises(ValueError):
        parse_markdown("no front matter here")


def test_metadata_contract_quarantines_bad_documents(cfg):
    c = clean_corpus(generate_corpus(), cfg.corpus)
    assert _log(c, "metadata_contract")["count"] == 3
    srcs = {q["source"] for q in c.quarantined}
    assert srcs == {"def-net-sales.md", "pol-travel.md", "def-scrap-rate.md"}
    assert check_doc_metadata({"doc_id": "DEF-A", "title": "t", "version": True, "status": "published",
                               "owner": "o", "access_level": "internal", "effective_date": "2026-01-01",
                               "doc_type": "faq"})  # bool is not a valid version


def test_exact_and_near_duplicates_are_dropped(cfg):
    c = clean_corpus(generate_corpus(), cfg.corpus)
    assert _log(c, "exact_duplicate")["count"] == 1
    near = _log(c, "near_duplicate")
    assert near["count"] == 5 and all(x.startswith("WIKI-") for x in near["examples"])
    assert not any(d.doc_id.startswith("WIKI-") for d in c.documents)


def test_version_resolution(cfg):
    c = clean_corpus(generate_corpus(), cfg.corpus)
    assert _log(c, "draft_status")["count"] == 1
    assert _log(c, "future_effective_date")["count"] == 1
    assert _log(c, "superseded_version")["count"] == sum("stale" in d for d in DEFINITIONS.values())
    cur = {d.doc_id: d.version for d in c.documents if d.lifecycle == "current"}
    assert cur["DEF-FILL-RATE"] == 3 and cur["DEF-OTD"] == 2 and cur["DEF-RETURN-RATE"] == 1
    served = {(p.doc_id, p.version) for p in c.served_passages()}
    assert ("DEF-FILL-RATE", 2) not in served and ("DEF-OTD", 3) not in served


def test_version_resolution_off_serves_superseded(make_cfg):
    cfg = make_cfg(corpus={"version_resolution": False})
    c = clean_corpus(generate_corpus(), cfg.corpus)
    served = {(p.doc_id, p.version) for p in c.served_passages()}
    assert ("DEF-FILL-RATE", 2) in served and ("DEF-FILL-RATE", 2) not in c.current_keys


def test_normalisation_fixes_text():
    assert normalise_body("It\u2019s  \r\nok\n\n\n\nend") == "It's\nok\n\nend\n"


def test_passage_offsets_point_into_body(cfg):
    c = clean_corpus(generate_corpus(), cfg.corpus)
    for d in c.documents:
        for p in split_passages(d):
            assert d.body[p.start:p.end] == p.text
            assert not p.text.startswith("#")


def test_same_version_with_different_content_is_a_contract_error(cfg):
    raw = generate_corpus()
    name, text = next((n, t) for n, t in raw if n == "def-uplh_v2.md")
    with pytest.raises(DataContractError):
        clean_corpus(raw + [("copy.md", text.replace("including overtime", "excluding overtime"))], cfg.corpus)
