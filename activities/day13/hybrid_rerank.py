"""Activity + check: BM25 next to the vector retriever, fused with RRF, then the top 10 re-ranked
by a cross-encoder (sentence-transformers). Compares hit rate and MRR on the 26 answerable
labelled questions, and shows two example queries.

    uv run python activities/day13/hybrid_rerank.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import ANSWERABLE, mark, retrievers  # noqa: E402

from ai_lab.client import ClientError  # noqa: E402
from ai_lab.rag.evaluate import relevant_ids, retrieval_metrics  # noqa: E402

CONFIGS = ["v1", "bm25", "hybrid", "v2"]
LABEL = {
    "v1": "vector only (v1)",
    "bm25": "BM25 only",
    "hybrid": "vector + BM25 (RRF)",
    "v2": "RRF + cross-encoder",
}
EXAMPLES = [2, 9]  # "ext 4444" and "93 days": exact terms and numbers


async def run() -> None:
    async with retrievers(*CONFIGS) as rs:
        for qid in EXAMPLES:
            item = next(it for it in ANSWERABLE if it["id"] == qid)
            print(f"Q{qid}: {item['question']}  (answer in {item['source']})")
            for name, r in rs.items():
                res = await r.search(item["question"], k=5)
                print(
                    f"  {LABEL[name]:<22}"
                    + " ".join(f"{mark(h.id, item, r)}{h.id}" for h in res.hits)
                )
            print()
        print(f"{'retriever':<22} hit@3  hit@5  MRR@5   (26 labelled questions, * = relevant)")
        base = None
        for name, r in rs.items():
            rankings, relevant = [], []
            for item in ANSWERABLE:
                res = await r.search(item["question"], k=5)
                rankings.append([h.id for h in res.hits])
                relevant.append(relevant_ids(item, r.chunks))
            m = retrieval_metrics(rankings, relevant)
            base = base or m
            delta = m["mrr@5"] - base["mrr@5"]
            print(
                f"{LABEL[name]:<22} {m['hit@3']:.3f}  {m['hit@5']:.3f}  {m['mrr@5']:.3f}"
                f"   MRR change vs v1: {delta:+.3f}"
            )


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
