"""Activity: re-index the Day 12 corpus with two chunkers - fixed 500 characters vs recursive
800 with 100 overlap - and compare the top-3 results for 5 queries.

    uv run python activities/day13/chunk_compare.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import LABELLED, mark, retrievers  # noqa: E402

from ai_lab.client import ClientError  # noqa: E402

QUERY_IDS = [3, 10, 15, 18, 24]  # 5 labelled questions
CHUNKERS = ["fixed500", "recursive800"]


async def run() -> None:
    async with retrievers(*CHUNKERS) as rs:
        for name, r in rs.items():
            sizes = [len(c.text) for c in r.chunks.values()]
            print(f"{name}: {len(sizes)} chunks, average {sum(sizes) // len(sizes)} characters")
        hits = {name: 0 for name in CHUNKERS}
        for qid in QUERY_IDS:
            item = next(it for it in LABELLED if it["id"] == qid)
            print(f"\nQ{qid}: {item['question']}   (answer is in: {item['source']})")
            for name, r in rs.items():
                res = await r.search(item["question"], k=3)
                found = any(mark(h.id, item, r) == "*" for h in res.hits)
                hits[name] += found
                print(
                    f"  {name:<13}"
                    + "  |  ".join(f"{mark(h.id, item, r)}{h.id} {h.score:.3f}" for h in res.hits)
                )
                snippet = res.hits[0].text.replace("\n", " ")[:90]
                print(f'  {"":<13}top 1: "{snippet}..."')
        print("\n* = chunk contains the answer")
        for name in CHUNKERS:
            print(f"{name}: answer in the top 3 for {hits[name]}/{len(QUERY_IDS)} queries")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
