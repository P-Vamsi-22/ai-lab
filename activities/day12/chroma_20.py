"""Vector DB activity: persistent Chroma collection from 20 Markdown files with metadata
(source, section, category), then 3 similarity queries with a metadata filter.

    uv run python activities/day12/chroma_20.py   (run twice: the 2nd run re-uses .chroma/)
"""

import asyncio

from ai_lab.client import ClientError
from ai_lab.rag.pipeline import open_pipeline

QUERIES = [
    ("How much can I spend on meals when I travel?", {"category": "hr"}),
    ("Is it safe to use hotel Wi-Fi?", {"category": "it"}),
    ("When is my account switched off?", {"source": "access-requests.md"}),
]


async def run() -> None:
    async with open_pipeline() as pipe:
        report = await pipe.ingest()
        print(
            f"{report.documents} Markdown files -> {report.chunks} chunks | embedded now "
            f"{report.embedded}, from cache {report.cached} | stored in .chroma: {report.stored}"
        )
        sample = (await pipe.retrieve("casual leave", k=1))[0]
        print(f"example metadata: {sample.id} -> {sample.metadata}\n")
        for n, (question, where) in enumerate(QUERIES, 1):
            plain = await pipe.retrieve(question, k=3)
            filtered = await pipe.retrieve(question, k=3, where=where)
            print(f"Query {n}: {question}\n  filter: {where}")
            for h in filtered:
                meta = h.metadata
                print(f"    {h.score:.3f}  {h.id:<26} [{meta['category']}] {meta['section']}")
            print(f"  without filter, top hit: {plain[0].id} ({plain[0].score:.3f})\n")


def main() -> None:
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None


if __name__ == "__main__":
    main()
