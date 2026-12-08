"""Activity: a ~15-line function that returns hit rate@k and MRR for the Day 12 retriever over
10 labelled questions; compare k=3 vs k=5.

    uv run python activities/day13/hit_rate_mrr.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import ANSWERABLE, retrievers  # noqa: E402

from ai_lab.client import ClientError  # noqa: E402
from ai_lab.rag.evaluate import relevant_ids  # noqa: E402


def hit_rate_and_mrr(results: list[list[str]], relevant: list[set[str]], k: int):
    """results[i] = ranked chunk ids for question i; relevant[i] = its relevant chunk ids.
    Hit rate@k: share of questions with a relevant chunk in the top k.
    MRR@k: average of 1/rank of the first relevant chunk (0 if none in the top k)."""
    hits, reciprocal_ranks = 0, []
    for ranked, rel in zip(results, relevant, strict=True):
        rank = next((i for i, doc_id in enumerate(ranked[:k], start=1) if doc_id in rel), None)
        if rank is not None:
            hits += 1
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    return hits / len(results), sum(reciprocal_ranks) / len(results)


async def run() -> None:
    questions = ANSWERABLE[:10]
    async with retrievers("v1") as rs:
        r = rs["v1"]
        results, relevant = [], []
        for item in questions:
            res = await r.search(item["question"], k=5)
            ids = [h.id for h in res.hits]
            rel = relevant_ids(item, r.chunks)
            results.append(ids)
            relevant.append(rel)
            rank = next((i for i, d in enumerate(ids, 1) if d in rel), None)
            print(f"Q{item['id']:>2} relevant {sorted(rel)}  first found at rank {rank or '-'}")
    print()
    for k in (3, 5):
        hit, mrr = hit_rate_and_mrr(results, relevant, k)
        print(f"k={k}: hit rate@{k} = {hit:.2f}   MRR@{k} = {mrr:.3f}")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
