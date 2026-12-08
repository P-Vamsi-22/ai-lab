"""Activity: rag.py with ingest(), retrieve(query, k), answer(query) - our own SDK, no framework.
Answers cite source chunk ids.

    uv run python activities/day12/rag.py
"""

import asyncio

from ai_lab.client import ClientError
from ai_lab.rag.pipeline import IngestReport, RagAnswer, open_pipeline
from ai_lab.rag.store import Hit


def ingest() -> IngestReport:
    """Load data/policies/*.md, chunk, embed (cached) and upsert into Chroma."""

    async def run():
        async with open_pipeline() as pipe:
            return await pipe.ingest()

    return asyncio.run(run())


def retrieve(query: str, k: int = 4) -> list[Hit]:
    """Top-k chunks with cosine scores."""

    async def run():
        async with open_pipeline() as pipe:
            return await pipe.retrieve(query, k)

    return asyncio.run(run())


def answer(query: str) -> RagAnswer:
    """Retrieve, then generate an answer that cites chunk ids (or 'I don't know')."""

    async def run():
        async with open_pipeline() as pipe:
            return await pipe.answer(query)

    return asyncio.run(run())


if __name__ == "__main__":
    try:
        r = ingest()
        print(
            f"ingest: {r.documents} docs -> {r.chunks} chunks ({r.embedded} embedded, "
            f"{r.cached} cached), {r.stored} in Chroma\n"
        )
        for q in [
            "How many days of casual leave can I carry over?",
            "What should I do if I clicked a link in a phishing email and typed my password?",
        ]:
            for h in retrieve(q, k=4):
                print(f"  {h.score:.3f}  {h.id}")
            a = answer(q)
            print(
                f"Q: {q}\nA: {a.answer}\ncitations: {', '.join(a.citations) or '-'} "
                f"({a.reason}, {a.usage.input_tokens} in / {a.usage.output_tokens} out tokens)\n"
            )
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
