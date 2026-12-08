"""Text embeddings (Day 12): batched API calls, a disk cache keyed by text hash, cosine similarity.

`Embedder.embed(texts)` returns one vector per text, in order. Texts already in the cache are
not sent again; the rest are sent in batches of `batch_size` to the OpenAI-compatible
`/embeddings` endpoint (Gemini's by default). `embed(texts)` is the same as a plain function.
"""

import asyncio
import hashlib
import re
import sqlite3
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai_lab.client import AsyncAPIClient, ClientError
from ai_lab.config import Settings, get_settings


class EmbeddingCache:
    """SQLite file: key = sha256(model + text) -> float32 vector. One file, survives restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()

    def get(self, key: str) -> list[float] | None:
        row = self._db.execute("SELECT vec FROM emb WHERE key = ?", (key,)).fetchone()
        return array("f", row[0]).tolist() if row else None

    def put_many(self, items: list[tuple[str, list[float]]]) -> None:
        rows = [(k, array("f", v).tobytes()) for k, v in items]
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM emb").fetchone()[0]

    def close(self) -> None:
        self._db.close()


@dataclass
class EmbedStats:
    api_calls: int = 0  # HTTP requests sent
    embedded: int = 0  # texts sent to the API
    cached: int = 0  # texts answered from the cache
    input_tokens: int = 0  # as reported by the API (0 if it doesn't report usage)


class Embedder:
    """Embeds texts with an OpenAI-compatible /embeddings endpoint, with batching and a cache."""

    def __init__(
        self,
        client: AsyncAPIClient,
        model: str,
        *,
        cache: EmbeddingCache | None = None,
        batch_size: int = 50,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.client = client
        self.model = model
        self.cache = cache
        self.batch_size = batch_size
        self.stats = EmbedStats()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [EmbeddingCache.key(self.model, t) for t in texts]
        found: dict[str, list[float]] = {}
        if self.cache is not None:
            for k in set(keys):
                vec = self.cache.get(k)
                if vec is not None:
                    found[k] = vec
        self.stats.cached += sum(k in found for k in keys)
        # Each missing text is sent once, even if it appears several times in `texts`.
        pairs = zip(keys, texts, strict=True)
        missing = list(dict.fromkeys((k, t) for k, t in pairs if k not in found))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = await self._call([t for _, t in batch])
            new = list(zip([k for k, _ in batch], vectors, strict=True))
            found.update(new)
            if self.cache is not None:
                self.cache.put_many(new)
        return [found[k] for k in keys]

    async def _call(self, texts: list[str]) -> list[list[float]]:
        data = await self.client.post_json("/embeddings", {"model": self.model, "input": texts})
        try:
            rows = sorted(data["data"], key=lambda r: r.get("index", 0))
            vectors = [list(map(float, r["embedding"])) for r in rows]
        except (KeyError, TypeError) as exc:
            raise ClientError("unexpected response shape from the embeddings API") from exc
        if len(vectors) != len(texts):
            raise ClientError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        self.stats.api_calls += 1
        self.stats.embedded += len(texts)
        usage = data.get("usage") or {}
        self.stats.input_tokens += int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        return vectors


def build_embed_client(settings: Settings) -> AsyncAPIClient:
    return AsyncAPIClient(
        settings.llm_base_url,
        timeout_s=settings.request_timeout_s,
        max_retries=settings.max_retries,
        backoff_base_s=settings.backoff_base_s,
        headers={"Authorization": f"Bearer {settings.llm_api_key.get_secret_value()}"},
        requests_per_minute=settings.embedding_requests_per_minute or None,
    )


def build_embedder(settings: Settings, client: AsyncAPIClient) -> Embedder:
    return Embedder(
        client,
        settings.embedding_model,
        cache=EmbeddingCache(settings.embedding_cache_path),
        batch_size=settings.embedding_batch_size,
    )


def embed(texts: list[str], settings: Settings | None = None) -> list[list[float]]:
    """embed(texts) -> list[list[float]]: batched, cached on disk by text hash."""
    settings = settings or get_settings()

    async def run() -> list[list[float]]:
        async with build_embed_client(settings) as client:
            embedder = build_embedder(settings, client)
            try:
                return await embedder.embed(texts)
            finally:
                embedder.cache.close()

    return asyncio.run(run())


# ---------- similarity ----------


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def cosine_matrix(vectors: list[list[float]]) -> np.ndarray:
    m = np.asarray(vectors, dtype=float)
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    return m @ m.T


def nearest_neighbours(vectors: list[list[float]]) -> list[tuple[int, float]]:
    """For each vector: (index of the most similar OTHER vector, its cosine)."""
    sims = cosine_matrix(vectors)
    np.fill_diagonal(sims, -np.inf)
    return [(int(row.argmax()), float(row.max())) for row in sims]


# ---------- offline embedder for tests ----------


class HashingEmbedder:
    """Deterministic bag-of-words vectors (no API). For tests and offline runs only - it matches
    words, not meaning, so it does NOT show why 'refund' and 'reimbursement' are close."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.model = f"hashing-{dim}"
        self.stats = EmbedStats()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.stats.embedded += len(texts)
        out = []
        for text in texts:
            v = np.zeros(self.dim)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out
