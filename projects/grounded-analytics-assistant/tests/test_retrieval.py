import math

import numpy as np
import pytest

from grounded_assistant.contracts import Passage
from grounded_assistant.retrieval import (
    BM25Retriever,
    HybridRetriever,
    OverlapReranker,
    TfidfEmbedder,
    VectorRetriever,
    reciprocal_rank_fusion,
    stem,
    tokenize,
)


def _p(i, text, access="internal"):
    return Passage(f"D{i}@v1#p1", f"DOC-{i}", 1, f"t{i}", text, 0, len(text), access, "faq", None, None, None,
                   None, True)


def test_tokenize_and_stem_are_consistent():
    assert tokenize("The Units shipped, per labor-hour!") == ["unit", "ship", "labor", "hour"]
    assert stem("included") == stem("include") == stem("includes")
    assert stem("rates") == stem("rate")


def test_bm25_matches_hand_computation():
    ps = [_p(0, "alpha beta"), _p(1, "alpha alpha gamma"), _p(2, "delta")]
    r = BM25Retriever(ps, k1=1.2, b=0.75)
    # doc lengths include the title token (t0 / t1 / t2): 3, 4, 2 -> avgdl 3
    n, df = 3, 2
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expect1 = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 4 / 3))
    assert r.scores("alpha")[1] == pytest.approx(expect1)
    assert [i for i, _ in r.search("alpha", 3)] == [1, 0]


def test_tfidf_rows_are_unit_norm_and_cosine_ranks_exact_match_first():
    ps = [_p(0, "fill rate units shipped"), _p(1, "dock to stock hours"), _p(2, "damage rate units")]
    v = VectorRetriever(ps, TfidfEmbedder(2))
    assert np.allclose(np.linalg.norm(v.matrix, axis=1), 1.0)
    assert v.search("dock to stock hours", 1)[0][0] == 1


def test_tfidf_matches_sklearn():
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    texts = ["fill rate units shipped", "units shipped per labor hour", "damage rate damaged units shipped"]
    mine = TfidfEmbedder(2).fit(texts)
    ref = sk.TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                             sublinear_tf=True, smooth_idf=True, norm="l2")
    m_ref = ref.fit_transform(texts).toarray()
    order = [mine.vocab[t] for t in ref.get_feature_names_out()]
    assert np.allclose(mine.embed(texts)[:, order], m_ref)


def test_reciprocal_rank_fusion_math():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], rrf_k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)


def test_mask_is_applied_before_ranking_so_restricted_text_is_never_returned():
    ps = [_p(0, "negotiated linehaul rate primary carrier", "restricted"), _p(1, "carrier tender notes")]
    mask = np.array([p.access_level != "restricted" for p in ps])
    for r in (BM25Retriever(ps), VectorRetriever(ps, TfidfEmbedder())):
        assert all(i != 0 for i, _ in r.search("negotiated linehaul rate primary carrier", 5, mask))
    h = HybridRetriever(ps, [BM25Retriever(ps), VectorRetriever(ps, TfidfEmbedder())], reranker=OverlapReranker())
    assert all(i != 0 for i, _ in h.search("negotiated linehaul rate", 5, mask))


def test_hybrid_retrieves_definition_passages(assets, hybrid):
    cases = [c for c in assets.cases if c["category"] == "definition_lookup"]
    hits = 0
    for c in cases:
        ranked = [hybrid.passages[i].passage_id for i, _ in hybrid.retriever.search(c["question"], 5)]
        hits += bool(set(ranked) & set(c["reference_passage_ids"]))
    assert hits / len(cases) >= 0.8
