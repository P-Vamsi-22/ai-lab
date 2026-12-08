"""Activity: relevance-score threshold - the bot says 'I don't know' when nothing scores high
enough. 2 off-topic questions + 1 on-topic question for comparison.

    uv run python activities/day12/threshold_offtopic.py
"""

import asyncio

from ai_lab.client import ClientError
from ai_lab.rag.pipeline import open_pipeline

QUESTIONS = [
    ("off-topic", "What is the capital of Australia?"),
    ("off-topic", "Give me a recipe for chicken biryani."),
    ("on-topic", "How long are deleted OneDrive files kept?"),
]


async def run() -> None:
    async with open_pipeline() as pipe:
        await pipe.ingest()
        print(f"threshold (AI_LAB_RAG_MIN_SCORE): {pipe.min_score}\n")
        for kind, q in QUESTIONS:
            a = await pipe.answer(q)
            top = a.hits[0].id if a.hits else "-"
            print(f"[{kind}] {q}\n  best score {a.best_score:.3f} ({top}) -> {a.reason}")
            print(f"  A: {a.answer}  cites: {', '.join(a.citations) or '-'}\n")


def main() -> None:
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None


if __name__ == "__main__":
    main()
