"""Retrieval over citable passages: BM25 (lexical), TF-IDF cosine ("vector"), reciprocal-rank fusion
(hybrid), an optional reranker, and the keyword-map lookup used by the template baseline.

All retrievers rank only passages allowed by a boolean mask. The mask is how the permission filter and
the version policy are applied: a filtered passage is never scored, so it can never be returned.
A dense embedding model (e.g. a hosted embedding endpoint) is a drop-in replacement for TfidfEmbedder:
implement `fit` / `embed` from the EmbeddingProvider protocol and pass it to VectorRetriever.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

from .contracts import Passage

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this these those it its "
    "what which who whom how does do did per into than then not no yes can could should would will i me my "
    "we our you your us there their they them if so such any all about".split())


def stem(tok: str) -> str:
    """Very light suffix stripping, applied identically to queries and passages."""
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    for suf, min_len in (("ing", 6), ("ed", 5), ("s", 4)):
        if len(tok) >= min_len and tok.endswith(suf) and not tok.endswith("ss"):
            tok = tok[: -len(suf)]
            if len(tok) > 3 and tok[-1] == tok[-2] and tok[-1] not in "lsaeiou":
                tok = tok[:-1]
            break
    if len(tok) > 4 and tok.endswith("e"):
        tok = tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed, lightly stemmed. '-' splits words."""
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top-k (passage index, score) among passages where mask is True."""


def _top_k(scores: np.ndarray, k: int, mask: np.ndarray | None) -> list[tuple[int, float]]:
    s = scores.astype(float).copy()
    if mask is not None:
        s[~mask] = -np.inf
    order = np.lexsort((np.arange(len(s)), -s))  # score desc, index asc (deterministic ties)
    out = [(int(i), float(s[i])) for i in order[:k] if np.isfinite(s[i]) and s[i] > 0]
    return out


class BM25Retriever:
    """Okapi BM25 with the non-negative (Lucene) idf: log(1 + (N - df + 0.5) / (df + 0.5))."""

    name = "bm25"

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(f"{p.title} {p.text}") for p in passages]
        self.n = len(docs)
        self.doc_len = np.array([len(d) for d in docs], float)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for t, tf in Counter(d).items():
                self.postings.setdefault(t, []).append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(ps) + 0.5) / (len(ps) + 0.5))
                    for t, ps in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for t in set(tokenize(query)):
            for i, tf in self.postings.get(t, ()):
                s[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[i])
        return s

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return _top_k(self.scores(query), k, mask)


class EmbeddingProvider(Protocol):
    def fit(self, texts: list[str]) -> EmbeddingProvider: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Sublinear-tf, smooth-idf, L2-normalised TF-IDF over unigrams (+ bigrams).

    Matches sklearn's TfidfVectorizer(sublinear_tf=True, smooth_idf=True, norm='l2') on the same tokens
    (cross-checked in CI)."""

    def __init__(self, ngram_max: int = 2):
        self.ngram_max = ngram_max
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)

    def _grams(self, text: str) -> list[str]:
        toks = tokenize(text)
        out = list(toks)
        if self.ngram_max >= 2:
            out += [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]
        return out

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        grams = [set(self._grams(t)) for t in texts]
        terms = sorted(set().union(*grams)) if grams else []
        self.vocab = {t: i for i, t in enumerate(terms)}
        df = np.zeros(len(terms))
        for g in grams:
            for t in g:
                df[self.vocab[t]] += 1
        n = len(texts)
        self.idf = np.log((1 + n) / (1 + df)) + 1.0
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)))
        for r, t in enumerate(texts):
            for g, c in Counter(self._grams(t)).items():
                j = self.vocab.get(g)
                if j is not None:
                    m[r, j] = 1.0 + math.log(c)
        m *= self.idf
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1.0, norms)


class VectorRetriever:
    """Cosine similarity between L2-normalised embeddings from any EmbeddingProvider."""

    name = "vector"

    def __init__(self, passages: list[Passage], provider: EmbeddingProvider):
        texts = [f"{p.title} {p.text}" for p in passages]
        self.provider = provider.fit(texts)
        self.matrix = self.provider.embed(texts)

    def scores(self, query: str) -> np.ndarray:
        q = self.provider.embed([query])[0]
        return self.matrix @ q

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        return _top_k(self.scores(query), k, mask)


def reciprocal_rank_fusion(rankings: list[list[int]], rrf_k: int = 60) -> list[tuple[int, float]]:
    """Fuse ranked lists: score(d) = sum_r 1 / (rrf_k + rank_r(d)), ranks starting at 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[tuple[int, float]], passages: list[Passage]
               ) -> list[tuple[int, float]]: ...


class OverlapReranker:
    """Cheap reranker: blends fused rank with query-term coverage of the passage. A cross-encoder or a
    hosted rerank model plugs in through the same Reranker protocol."""

    def __init__(self, weight: float = 0.5):
        self.weight = weight

    def rerank(self, query, candidates, passages):
        q = set(tokenize(query))
        out = []
        for rank, (i, s) in enumerate(candidates, start=1):
            cov = len(q & set(tokenize(passages[i].text))) / max(1, len(q))
            out.append((i, (1 - self.weight) / rank + self.weight * cov))
        return sorted(out, key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    """BM25 + vector candidates fused with RRF, then an optional reranker."""

    name = "hybrid"

    def __init__(self, passages: list[Passage], retrievers: list, rrf_k: int = 60, pool: int = 20,
                 reranker: Reranker | None = None):
        self.passages, self.retrievers, self.rrf_k, self.pool = passages, retrievers, rrf_k, pool
        self.reranker = reranker

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        ranks = [[i for i, _ in r.search(query, self.pool, mask)] for r in self.retrievers]
        fused = reciprocal_rank_fusion(ranks, self.rrf_k)[: self.pool]
        if self.reranker is not None:
            fused = self.reranker.rerank(query, fused, self.passages)
        return fused[:k]


class KeywordMapRetriever:
    """Template baseline: no ranking model. Maps a named metric to its catalogue definition passages."""

    name = "keyword_map"

    def __init__(self, passages: list[Passage], metric_finder, doc_for_metric: dict[str, str]):
        self.passages, self.metric_finder, self.doc_for_metric = passages, metric_finder, doc_for_metric

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        metric = self.metric_finder(query)
        if metric is None:
            return []
        doc_id = self.doc_for_metric.get(metric)
        hits = [i for i, p in enumerate(self.passages)
                if p.doc_id == doc_id and (mask is None or mask[i])]
        return [(i, 1.0 / (r + 1)) for r, i in enumerate(hits[:k])]
