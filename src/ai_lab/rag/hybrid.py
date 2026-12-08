"""Hybrid retrieval pieces (Day 13): BM25 keyword search, Reciprocal Rank Fusion and a
cross-encoder reranker.

- BM25 (rank_bm25) scores chunks by matching words, so exact terms such as "Bitwarden",
  "extension 4444" or "LOP" are found even when the embedding misses them.
- RRF merges ranked lists: score(d) = sum over lists of 1 / (k + rank of d), k = 60.
- The cross-encoder (sentence-transformers) reads the question and a chunk TOGETHER and gives
  a relevance score; slower than vectors, so it only re-orders the top candidates.
"""

import re
from collections.abc import Sequence
from typing import Protocol

from rank_bm25 import BM25Okapi

from ai_lab.rag.docs import Chunk

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it me my of on or "
    "the to what when where which who why will with you your".split()
)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, n: int = 20) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion of several ranked id lists (best first)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder; the model (~90 MB) downloads on first use and is
    cached by Hugging Face on the machine."""

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        self.name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # the "rerank" dependency group is not installed
                raise RuntimeError(
                    "sentence-transformers is not installed - run `uv sync` (rerank group)"
                ) from exc
            self._model = CrossEncoder(self.name)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._load().predict([(query, t) for t in texts])]


class WordOverlapReranker:
    """Offline stand-in for tests: share of query words found in the chunk."""

    name = "word-overlap"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) / (len(q) or 1) for t in texts]
