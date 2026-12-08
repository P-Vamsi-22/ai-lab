"""Ask the policy bot one question:  uv run python -m ai_lab.rag "How many leave days do I get?" """

import asyncio
import sys

from ai_lab.client import ClientError
from ai_lab.rag.pipeline import open_pipeline


async def ask(question: str) -> None:
    async with open_pipeline() as pipe:
        report = await pipe.ingest()
        print(
            f"index: {report.chunks} chunks "
            f"({report.embedded} embedded now, {report.cached} cached)"
        )
        ans = await pipe.answer(question)
    print("retrieved:")
    for h in ans.hits:
        print(f"  {h.score:.3f}  {h.id:<26} {h.metadata.get('section', '')}")
    print(f"\nQ: {question}\nA: {ans.answer}")
    print(f"citations: {', '.join(ans.citations) or '-'}  ({ans.reason})")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m ai_lab.rag "your question"')
    try:
        asyncio.run(ask(" ".join(sys.argv[1:])))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None


if __name__ == "__main__":
    main()
