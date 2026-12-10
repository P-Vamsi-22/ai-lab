"""Configurable retrieval for RAG v2 (Day 13): chunker + retrieval mode.

Modes
- vector:         Chroma cosine search (Day 12, v1)
- bm25:           keyword search only
- hybrid:         vector top-20 and BM25 top-20 fused with RRF
- vector_rerank:  vector top-10 re-ordered by the cross-encoder
- hybrid_rerank:  hybrid top-10 re-ordered by the cross-encoder (v2)

The "I don't know" threshold always uses the best VECTOR cosine score, so refusal behaves the
same in every mode.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_lab.rag.chunking import CHUNKERS
from ai_lab.rag.docs import POLICY_DIR, Chunk, load_documents
from ai_lab.rag.hybrid import BM25Index, Reranker, rrf
from ai_lab.rag.store import COLLECTION, Hit, VectorStore

MODES = ("vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank")


@dataclass(frozen=True)
class RagConfig:
    name: str
    chunker: str = "section"
    mode: str = "vector"
    candidates: int = 20  # results taken from each retriever before fusion
    rerank_top: int = 10  # candidates the cross-encoder re-orders

    def __post_init__(self) -> None:
        if self.chunker not in CHUNKERS:
            raise ValueError(f"unknown chunker {self.chunker!r}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")

    @property
    def needs_reranker(self) -> bool:
        return self.mode.endswith("rerank")


CONFIGS: dict[str, RagConfig] = {
    "v1": RagConfig("v1"),  # Day 12 baseline: section chunks, vector search
    "fixed500": RagConfig("fixed500", chunker="fixed500"),
    "recursive800": RagConfig("recursive800", chunker="recursive800"),
    "bm25": RagConfig("bm25", mode="bm25"),
    "hybrid": RagConfig("hybrid", mode="hybrid"),
    "rerank": RagConfig("rerank", mode="vector_rerank"),
    "v2": RagConfig("v2", mode="hybrid_rerank"),  # improvement 1 + improvement 2
}


def collection_name(chunker: str) -> str:
    return COLLECTION if chunker == "section" else f"{COLLECTION}-{chunker}"


@dataclass
class Retrieval:
    hits: list[Hit]
    best_vector: float  # top cosine of the vector search (for the threshold)
    ms: float  # local retrieval time: search + BM25 + fusion + rerank (not the query embedding)
    vector_ids: list[str] = field(default_factory=list)
    bm25_ids: list[str] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        config: RagConfig,
        embedder: Any,
        store: VectorStore,
        chunks: list[Chunk],
        reranker: Reranker | None = None,
    ) -> None:
        if config.needs_reranker and reranker is None:
            raise ValueError(f"config {config.name} needs a reranker")
        self.config = config
        self.embedder = embedder
        self.store = store
        self.chunks = {c.id: c for c in chunks}
        uses_bm25 = config.mode in ("bm25", "hybrid", "hybrid_rerank")
        self.bm25 = BM25Index(chunks) if uses_bm25 else None
        self.reranker = reranker

    async def search(self, query: str, k: int = 4, where: dict | None = None) -> Retrieval:
        cfg = self.config
        [vector] = await self.embedder.embed([query])
        start = time.perf_counter()
        n = max(k, cfg.candidates)
        vhits = self.store.search(vector, n, where)
        best = vhits[0].score if vhits else 0.0
        vector_ids = [h.id for h in vhits]
        bm25_ids: list[str] = []
        ranked: list[tuple[str, float]]
        if cfg.mode in ("vector", "vector_rerank"):
            ranked = [(h.id, h.score) for h in vhits]
        else:
            bm25 = self.bm25.search(query, n)  # type: ignore[union-attr]
            bm25_ids = [i for i, _ in bm25]
            ranked = bm25 if cfg.mode == "bm25" else rrf([vector_ids, bm25_ids])
        if cfg.needs_reranker:
            top = [doc_id for doc_id, _ in ranked[: cfg.rerank_top]]
            scores = self.reranker.score(query, [self.chunks[i].text for i in top])  # type: ignore[union-attr]
            ranked = sorted(zip(top, scores, strict=True), key=lambda x: -x[1])
        hits = [
            Hit(doc_id, round(score, 4), self.chunks[doc_id].text, self.chunks[doc_id].metadata)
            for doc_id, score in ranked[:k]
        ]
        ms = (time.perf_counter() - start) * 1000
        return Retrieval(hits, best, ms, vector_ids, bm25_ids)


@dataclass
class IndexReport:
    chunker: str
    documents: int
    chunks: int
    embedded: int  # sent to the API this time
    cached: int


async def build_retriever(
    config: RagConfig,
    embedder: Any,
    chroma_path: str | Path,
    reranker: Reranker | None = None,
    folder: Path = POLICY_DIR,
    collection: str | None = None,
) -> tuple[Retriever, IndexReport]:
    """Chunk the documents with the config's chunker, embed (cached) and index them in that
    chunker's own Chroma collection, then return a ready retriever."""
    docs = load_documents(folder)
    chunks = CHUNKERS[config.chunker](docs)
    before = (embedder.stats.embedded, embedder.stats.cached)
    vectors = await embedder.embed([c.text for c in chunks])
    store = VectorStore(chroma_path, collection or collection_name(config.chunker))
    store.index(chunks, vectors, embedder.model)
    report = IndexReport(
        config.chunker,
        len(docs),
        len(chunks),
        embedder.stats.embedded - before[0],
        embedder.stats.cached - before[1],
    )
    return Retriever(config, embedder, store, chunks, reranker), report
