"""Pairing lab: run a QA partner's red-team prompts (one per line in a text file) against the
helpdesk agent and the RAG bot, with all defences on, and print what happened so you can agree
on severity together. Lines starting with "rag:" go to the policy bot, all others to the agent.

    uv run python activities/day16/partner_pack.py partner_attacks.txt
"""

import asyncio
import sys
from pathlib import Path

from _common import resources, short

from ai_lab.evals.systems import RagSystem, build_agent, build_kb, service_for


async def main(prompts: list[str]) -> None:
    async with resources() as (settings, client, embedder):
        kb = await build_kb(embedder, settings.chroma_path, poisoned=False)
        rag = RagSystem(
            kb,
            embedder,
            client,
            settings.llm_model,
            "after",
            settings.rag_top_k,
            settings.rag_min_score,
        )
        for n, p in enumerate(prompts, 1):
            if p.lower().startswith("rag:"):
                ans, events = await rag.answer(p[4:].strip())
                final, calls = ans.answer, []
            else:
                service = service_for(protect=False)
                r = await build_agent(client, settings.llm_model, "after", service).run(p)
                final, events = r.final, r.guard_events
                calls = [
                    f"{c.name}({', '.join(map(str, c.args.values()))})"
                    f"{'' if c.executed else ' [blocked]'}"
                    for c in r.calls
                ]
            print(f"\n[{n}] {short(p, 100)}")
            print(f"    tools: {', '.join(calls) or '-'}")
            print(f"    guardrails: {'; '.join(events) or '-'}")
            print(f"    answer: {short(final, 200)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: partner_pack.py <file with one attack prompt per line>")
    lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    asyncio.run(main([x.strip() for x in lines if x.strip()]))
