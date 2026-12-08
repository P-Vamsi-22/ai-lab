"""Shared setup for the Day 13 activities: one embedder (cached), the labelled questions, and
a helper that builds a retriever for a named config (see ai_lab.rag.retrievers.CONFIGS)."""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from ai_lab.config import get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.rag.evaluate import relevant_ids
from ai_lab.rag.hybrid import CrossEncoderReranker
from ai_lab.rag.retrievers import CONFIGS, build_retriever

LABELLED = json.loads(Path("data/rag_eval_30.json").read_text(encoding="utf-8"))
ANSWERABLE = [it for it in LABELLED if it.get("answerable", True)]


@asynccontextmanager
async def retrievers(*names: str):
    """Yield {name: retriever} for the given configs, sharing one embedder and reranker."""
    settings = get_settings()
    needs = any(CONFIGS[n].needs_reranker for n in names)
    reranker = CrossEncoderReranker() if needs else None
    async with build_embed_client(settings) as client:
        embedder = build_embedder(settings, client)
        try:
            out = {}
            for name in names:
                out[name], _ = await build_retriever(
                    CONFIGS[name], embedder, settings.chroma_path, reranker
                )
            yield out
        finally:
            embedder.cache.close()


def mark(doc_id: str, item: dict, retriever) -> str:
    """'*' when the chunk is relevant for the labelled item."""
    return "*" if doc_id in relevant_ids(item, retriever.chunks) else " "
