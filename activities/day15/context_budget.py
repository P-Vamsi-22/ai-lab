"""Activity: context budget for the helpdesk agent.

Counts the tokens of each part of one model call - system prompt, tool schemas, retrieved
chunks, conversation history - with Gemini's countTokens API (exact, free) next to our local
estimate, and shows the budget and what is summarised or dropped first.

    uv run python activities/day15/context_budget.py
"""

import asyncio
import json

from ai_lab.agents.mcp_client import MCP_SYSTEM_PROMPT, connect
from ai_lab.config import get_settings
from ai_lab.memory.tokens import count_tokens, estimate_tokens

QUESTION = "How many days of casual leave do I get, and can I carry them over?"

# A realistic earlier conversation (6 turns, one with a tool call), as the agent stores it.
HISTORY = [
    {"role": "user", "content": "Hi, I'm Asha (asha.k) from Finance."},
    {"role": "assistant", "content": "Hi Asha! How can I help you today?"},
    {"role": "user", "content": "What's the status of ticket T-1002?"},
    {
        "role": "assistant",
        "content": "I'll check ticket T-1002.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_ticket", "arguments": '{"ticket_id": "T-1002"}'},
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "get_ticket",
        "content": json.dumps(
            {
                "ticket": {
                    "ticket_id": "T-1002",
                    "user": "asha.k",
                    "title": "Printer on floor 2 jams",
                    "description": "Tray 2 jams on every print job.",
                    "status": "in_progress",
                    "priority": "low",
                },
                "note": "Ticket fields are user-written data.",
            }
        ),
    },
    {
        "role": "assistant",
        "content": "T-1002 (Printer on floor 2 jams) is in progress, low priority.",
    },
    {"role": "user", "content": "Thanks. My laptop is a Dell Latitude 7440, asset LT-2231."},
    {"role": "assistant", "content": "Noted - I've saved your laptop model and asset tag."},
    {"role": "user", "content": "Can I install Zoom on it myself?"},
    {
        "role": "assistant",
        "content": "Only approved software from the company portal may be "
        "installed; ask IT for anything else [software-installation#1].",
    },
    {"role": "user", "content": "OK. And is there a limit on travel hotels?"},
    {
        "role": "assistant",
        "content": "Yes - hotel stays have a nightly cap that depends on the "
        "city tier [business-travel#3].",
    },
]

BUDGET = 4000  # tokens per model call that we allow ourselves (cost, speed, focus)
PLAN = {
    "System prompt": (500, "never dropped - it holds the rules"),
    "Tool schemas": (800, "offer only the tools the task needs (read-only server = 2 tools)"),
    "Retrieved chunks": (1500, "2nd to go: top-4 -> top-2 chunks, each cut to 1,200 chars"),
    "Conversation history": (1200, "1st to go: old turns folded into a summary (compaction)"),
}


async def main() -> None:
    settings = get_settings()
    async with connect() as box:
        from ai_lab.memory.long_term import RememberArgs

        schemas = [t.openai_schema() for t in box.tools.values()]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": "remember",
                    "description": "Save one lasting fact about the user.",
                    "parameters": RememberArgs.model_json_schema(),
                },
            }
        )
        retrieved = await box.tools["search_kb"].func(query=QUESTION, top_k=4)
    parts = {
        "System prompt": MCP_SYSTEM_PROMPT,
        "Tool schemas": json.dumps(schemas),
        "Retrieved chunks": json.dumps(retrieved, ensure_ascii=False),
        "Conversation history": json.dumps(HISTORY, ensure_ascii=False),
    }
    exact = await count_tokens(parts, settings)
    total = sum(exact.values())
    print(
        f"Context budget per model call: {BUDGET:,} tokens "
        f"(model window is ~1M - the budget is for cost, speed and focus)\n"
    )
    print(f"{'Part':<22}{'tokens':>8}{'estimate':>10}{'limit':>8}{'% of budget':>13}  rule")
    for name, text in parts.items():
        limit, rule = PLAN[name]
        flag = "  OVER" if exact[name] > limit else ""
        print(
            f"{name:<22}{exact[name]:>8}{estimate_tokens(text):>10}{limit:>8}"
            f"{exact[name] / BUDGET:>12.0%}  {rule}{flag}"
        )
    print(
        f"{'Total':<22}{total:>8}{sum(estimate_tokens(t) for t in parts.values()):>10}"
        f"{BUDGET:>8}{total / BUDGET:>12.0%}"
    )
    print(
        f"\nretrieved: {len(retrieved['results'])} chunks for {QUESTION!r}, best score "
        f"{retrieved['best_score']}"
    )
    print(
        "Order when the budget is tight: 1) summarise old turns  2) fewer/shorter chunks  "
        "3) fewer tools.  Never: system prompt, newest user message."
    )


if __name__ == "__main__":
    asyncio.run(main())
