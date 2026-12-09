"""The policy knowledge base behind the MCP tools: the Day 12/13 retriever (v1 = section chunks +
vector search, the configuration Day 13 recommended) plus the raw documents for resources."""

import asyncio
import re
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from ai_lab.client import ClientError
from ai_lab.config import Settings
from ai_lab.rag.docs import POLICY_DIR, Document, load_documents
from ai_lab.rag.retrievers import CONFIGS, Retriever, build_retriever

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLDER = PROJECT_ROOT / POLICY_DIR  # absolute: works whatever folder a client starts in
DOC_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,60}$")
MAX_CHUNK_CHARS = 1200  # keep tool results small: they go into the model's context


class SearchUnavailable(Exception):
    pass


def doc_id(doc: Document) -> str:
    return doc.source.removesuffix(".md")


def render(doc: Document) -> str:
    parts = [f"# {doc.title}"]
    parts += [f"## {heading}\n{text}" for heading, text in doc.sections]
    return "\n\n".join(parts)


class PolicyKB:
    def __init__(
        self,
        retriever: Retriever | None = None,
        *,
        settings: Settings | None = None,
        folder: Path = DEFAULT_FOLDER,
        min_score: float = 0.60,
    ) -> None:
        """Pass a ready `retriever` (tests), or `settings` to build the real one (Gemini
        embeddings + Chroma) lazily on the first search, so listing tools stays instant."""
        if retriever is None and settings is None:
            raise ValueError("need a retriever or settings")
        self._retriever = retriever
        self._settings = settings
        self._lock = asyncio.Lock()
        self._stack = AsyncExitStack()
        self.min_score = min_score
        self.folder = folder
        self.docs = {doc_id(d): d for d in load_documents(folder)}

    async def _get_retriever(self) -> Retriever:
        async with self._lock:
            if self._retriever is None:
                from ai_lab.embeddings import build_embed_client, build_embedder

                settings = self._settings
                client = await self._stack.enter_async_context(build_embed_client(settings))
                embedder = build_embedder(settings, client)
                self._stack.callback(embedder.cache.close)
                self._retriever, _ = await build_retriever(
                    CONFIGS["v1"], embedder, settings.chroma_path, folder=self.folder
                )
            return self._retriever

    async def aclose(self) -> None:
        await self._stack.aclose()

    async def search(self, query: str, k: int = 4) -> dict[str, Any]:
        try:
            retriever = await self._get_retriever()
            r = await retriever.search(query, k)
        except ClientError as exc:  # embedding API down, quota, bad key: a clean tool error
            raise SearchUnavailable(f"policy search is unavailable right now ({exc})") from None
        if r.best_vector < self.min_score:
            return {
                "found": False,
                "best_score": round(r.best_vector, 3),
                "results": [],
                "message": "No policy matches this question well enough - say you don't know.",
            }
        return {
            "found": True,
            "best_score": round(r.best_vector, 3),
            "results": [
                {
                    "id": h.id,
                    "document": str(h.metadata.get("source", "")).removesuffix(".md"),
                    "title": h.metadata.get("title"),
                    "section": h.metadata.get("section"),
                    "score": round(h.score, 3),
                    "text": h.text[:MAX_CHUNK_CHARS],
                }
                for h in r.hits
            ],
        }

    def list_documents(self) -> list[dict[str, str]]:
        return [
            {"id": i, "title": d.title, "category": d.meta.get("category", "")}
            for i, d in self.docs.items()
        ]

    def read_document(self, name: str) -> str | None:
        if not DOC_ID.match(name):
            return None
        doc = self.docs.get(name)
        return render(doc) if doc else None
