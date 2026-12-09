"""Memory test (Day 15 check + lab): a long conversation with the helpdesk agent over MCP.

Session 1 - 8 turns with a small history budget, so compaction has to happen. The user gives
key facts in turn 1; later turns ask policy questions and tickets (large tool results), open a
ticket, and finally ask for the early facts again.
Session 2 - a NEW conversation (empty short-term memory) asks for a fact that only long-term
memory still has.

Pass: the history stays within the token budget after every turn AND the key facts are kept.

    uv run python activities/day15/memory_test.py          (about 25-35 LLM calls, 3-5 min)
"""

import asyncio
import json
import re
from pathlib import Path

from ai_lab.agents.agent import TrajectoryLog
from ai_lab.agents.mcp_chat import open_chat
from ai_lab.config import get_settings

USER = "asha.k"
BUDGET = 1200  # estimated tokens for summary + kept turns
KEEP = 2
OUT = Path("reports/memory")

SESSION_1 = [
    "Hi, I'm Asha (username asha.k) from Finance. My laptop is a Dell Latitude 7440, asset tag "
    "LT-2231. Please remember that.",
    "What's the status of ticket T-1002?",
    "How many days of casual leave do I get per year?",
    "Is there a rule about using public Wi-Fi for work?",
    "And what about ticket T-1001?",
    "What is the yearly learning budget?",
    "My laptop fan has been very loud since yesterday. Please open a ticket for me, medium "
    "priority.",
    "Which tickets have I asked about so far, and what is my asset tag?",
]
SESSION_2 = ["Hi again! Which laptop model do I have?"]

CHECKS = {
    "turn 8 recalls the asset tag": (8, r"LT-?2231"),
    "turn 8 recalls the first ticket": (8, r"T-1002"),
    "turn 7 creates a ticket for asha.k": (7, r"T-10\d\d"),
    "new session recalls the laptop (long-term)": (9, r"Latitude"),
}


def short(text: str, n: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


async def approve(name: str, args: dict) -> bool:
    print(f"      approver: {name} for {args.get('username')} -> yes")
    return True


async def run_session(n0: int, messages: list[str], rows: list[dict], log: TrajectoryLog) -> None:
    async with open_chat(approve, user=USER, budget=BUDGET, keep_last=KEEP, log=log) as (
        session,
        _,
        summarizer,
    ):
        if n0 == 1:
            session.long_term.clear()  # start the test from an empty long-term memory
        for i, text in enumerate(messages, n0):
            r = await session.ask(text)
            mark = f" COMPACTED {r.compaction.folded_turns}" if r.compaction else ""
            print(f"[{i}] you: {short(text, 80)}")
            print(f"    bot: {short(r.answer)}")
            print(
                f"    tools {r.tools or '-'} | recalled {len(r.recalled)} | history "
                f"{r.history_before}->{r.history_after}/{BUDGET}{mark} | prompt {r.prompt_tokens}"
            )
            rows.append(
                {
                    "turn": i,
                    "user": text,
                    "answer": r.answer,
                    "tools": r.tools,
                    "recalled": r.recalled,
                    "history_before": r.history_before,
                    "history_after": r.history_after,
                    "compacted": r.compaction.folded_turns if r.compaction else 0,
                    "prompt_tokens": r.prompt_tokens,
                }
            )
        print(f"    summary after session: {short(session.memory.summary, 300)}")
        print(f"    long-term facts: {session.long_term.facts()}")
        print(f"    summariser calls: {summarizer.calls}\n")


async def run_test() -> tuple[list[dict], dict[str, bool]]:
    settings = get_settings()
    log = TrajectoryLog(OUT / "trajectory.jsonl")
    rows: list[dict] = []
    print(f"model {settings.llm_model} | history budget {BUDGET} tokens | keep last {KEEP}\n")
    await run_session(1, SESSION_1, rows, log)
    print("--- new session: short-term memory is empty ---")
    await run_session(len(SESSION_1) + 1, SESSION_2, rows, log)

    by_turn = {r["turn"]: r for r in rows}
    in_budget = all(r["history_after"] <= BUDGET for r in rows)
    compactions = sum(1 for r in rows if r["compacted"])
    results = {"history within budget after every turn": in_budget}
    results["compaction happened"] = compactions > 0
    for name, (turn, pattern) in CHECKS.items():
        results[name] = bool(re.search(pattern, by_turn[turn]["answer"], re.I))
    print("checks:")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    peak = max(r["history_before"] for r in rows)
    print(
        f"\nmax history before compaction {peak}, after {max(r['history_after'] for r in rows)} "
        f"(budget {BUDGET}); compactions {compactions}; prompt tokens per turn "
        f"{min(r['prompt_tokens'] for r in rows)}-{max(r['prompt_tokens'] for r in rows)}"
    )
    print(f"RESULT: {'PASS' if all(results.values()) else 'FAIL'}")
    return rows, results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, results = asyncio.run(run_test())
    (OUT / "memory_test.json").write_text(
        json.dumps({"rows": rows, "checks": results}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
