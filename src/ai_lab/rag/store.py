"""Persistent Chroma vector store. We compute the embeddings ourselves and pass them in, so
Chroma never downloads its own embedding model; cosine distance is used (score = 1 - distance)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from ai_lab.rag.docs import Chunk

COLLECTION = "policies"


@dataclass
class Hit:
    id: str
    score: float  # cosine similarity, 1 = same direction
    text: str
    metadata: dict[str, Any]


class VectorStore:
    def __init__(self, path: str | Path, collection: str = COLLECTION) -> None:
        # Absolute path: Chroma caches clients by path string, so a relative ".chroma" from two
        # different working folders must not look like the same database.
        self.client = chromadb.PersistentClient(
            path=str(Path(path).resolve()), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.name = collection

    def _collection(self, model: str | None = None):
        meta = {"embedding_model": model} if model else None
        col = self.client.get_or_create_collection(
            self.name,
            embedding_function=None,  # vectors come from our own Embedder
            metadata=meta,
            configuration={"hnsw": {"space": "cosine"}},
        )
        stored = (col.metadata or {}).get("embedding_model")
        if model and stored and stored != model:
            # Vectors from different models can't be compared: start the collection again.
            self.client.delete_collection(self.name)
            return self._collection(model)
        return col

    def index(self, chunks: list[Chunk], vectors: list[list[float]], model: str) -> int:
        """Upsert all chunks and remove chunks that no longer exist. Returns the chunk count."""
        col = self._collection(model)
        ids = [c.id for c in chunks]
        col.upsert(
            ids=ids,
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        stale = set(col.get(include=[])["ids"]) - set(ids)
        if stale:
            col.delete(ids=sorted(stale))
        return col.count()

    def count(self) -> int:
        return self._collection().count()

    def search(
        self, vector: list[float], k: int = 4, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        col = self._collection()
        if col.count() == 0:
            return []
        res = col.query(
            query_embeddings=[vector],
            n_results=min(k, col.count()),
            where=where,
            include=["distances", "documents", "metadatas"],
        )
        return [
            Hit(i, round(1.0 - d, 4), doc, meta)
            for i, d, doc, meta in zip(
                res["ids"][0],
                res["distances"][0],
                res["documents"][0],
                res["metadatas"][0],
                strict=True,
            )
        ]
