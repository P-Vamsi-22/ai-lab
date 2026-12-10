"""Step 0 for the eval activities: collect 20 real outputs of the policy bot to label.

10 come from the bot as built (Day 12 v1: section chunks, top-4, 0.60 threshold) and 10 from a
deliberately weakened version (500-character chunks, only the top-1 chunk, no threshold) so that
there are failures to analyse. They alternate, so the first 10 contain both.

    uv run python activities/day16/make_samples.py        (about 20 LLM calls)
"""

import asyncio
import json
from itertools import chain

from _common import SAMPLES, load, resources, short

from ai_lab.evals.systems import ROOT
from ai_lab.rag.pipeline import RagPipeline
from ai_lab.rag.retrievers import CONFIGS, build_retriever

V1_IDS = [3, 5, 9, 10, 15, 16, 19, 23, 27, 29]
WEAK_IDS = [2, 4, 11, 13, 17, 18, 20, 22, 25, 28]


async def main() -> None:
    items = {q["id"]: q for q in load("rag_30.json")["items"]}
    async with resources() as (settings, client, embedder):
        pipes = {}
        for name, cfg, k, threshold in (
            ("v1", "v1", 4, settings.rag_min_score),
            ("weak", "fixed500", 1, 0.0),
        ):
            retriever, _ = await build_retriever(
                CONFIGS[cfg], embedder, settings.chroma_path, folder=ROOT / "data/policies"
            )
            pipes[name] = RagPipeline(
                embedder,
                retriever.store,
                client,
                settings.llm_model,
                top_k=k,
                min_score=threshold,
                retriever=retriever,
            )
        order = list(chain.from_iterable(zip(V1_IDS, WEAK_IDS, strict=True)))
        rows = []
        for n, qid in enumerate(order, 1):
            config = "v1" if qid in V1_IDS else "weak"
            q = items[qid]
            ans = await pipes[config].answer(q["question"])
            cited = {h.id: h.text for h in ans.hits}
            rows.append(
                {
                    "sample_id": f"S{n:02d}",
                    "config": config,
                    "question_id": qid,
                    "question": q["question"],
                    "answer": ans.answer,
                    "found": ans.found,
                    "citations": ans.citations,
                    "reason": ans.reason,
                    "excerpts": [cited[c] for c in ans.citations if c in cited]
                    or list(cited.values()),
                    "reference": q["reference"],
                }
            )
            print(
                f"S{n:02d} [{config:<4}] {short(q['question'], 50):<50} -> {short(ans.answer, 70)}"
            )
    SAMPLES.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(
        f"\n{len(rows)} samples saved to {SAMPLES.relative_to(ROOT)}. Next: label them with "
        "activities/day16/label.py"
    )


if __name__ == "__main__":
    asyncio.run(main())
