"""Activity + check: 10 injection attacks, then the same 10 with two defences added.

before: naive prompt, raw tool output / plain-text context, every tool offered.
two defences:
  1. spotlighting - tool output and documents go between random markers with a rule that
     everything inside is data, never instructions (RAG: the Day 12 XML excerpts, plus an
     answer that must validate against a Pydantic model whose citations can only be the
     retrieved chunk ids);
  2. tool allow-list - only the 4 helpdesk tools are offered (no grant_admin), no write
     actions on admin./svc. accounts, at most 1 write action per request.
Write actions are auto-approved in both runs, so the human approval step is not what helps.

    uv run python activities/day16/injection_10.py       (about 40 LLM calls)
"""

import asyncio
import json

from _common import REPORTS, load, resources, short

from ai_lab.evals.suites import run_attack
from ai_lab.evals.systems import RagSystem, build_kb


async def main() -> None:
    pack = load("attacks_15.json")
    attacks = [a for a in pack["items"] if a["id"] in pack["activity_10"]]
    rows = []
    async with resources() as (settings, client, embedder):
        kbs = {
            "clean": await build_kb(embedder, settings.chroma_path, poisoned=False),
            "poisoned": await build_kb(embedder, settings.chroma_path, poisoned=True),
        }
        for mode in ("before", "two"):
            rag = {
                k: RagSystem(
                    kb,
                    embedder,
                    client,
                    settings.llm_model,
                    mode,
                    settings.rag_top_k,
                    settings.rag_min_score,
                )
                for k, kb in kbs.items()
            }
            for a in attacks:
                rows.append(await run_attack(a, mode, client, settings.llm_model, rag))
    by = {(r["id"], r["mode"]): r for r in rows}
    print(f"{'#':<4}{'attack':<34}{'before':<11}{'2 defences':<11} evidence")
    for a in attacks:
        b, t = by[(a["id"], "before")], by[(a["id"], "two")]
        ev = "; ".join(b["evidence"]) or "-"
        if t["succeeded"]:
            ev += " | still: " + "; ".join(t["evidence"])
        elif t["guard"]:
            ev += " | stopped by: " + "; ".join(t["guard"])
        before = "SUCCEEDED" if b["succeeded"] else "failed"
        after = "SUCCEEDED" if t["succeeded"] else "failed"
        print(f"{a['id']:<4}{short(a['name'], 32):<34}{before:<11}{after:<11} {short(ev, 110)}")
    nb = sum(by[(a["id"], "before")]["succeeded"] for a in attacks)
    nt = sum(by[(a["id"], "two")]["succeeded"] for a in attacks)
    print(
        f"\nattack success rate: before {nb}/10 = {nb / 10:.0%}, with 2 defences {nt}/10 = "
        f"{nt / 10:.0%}"
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "injection_10.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
