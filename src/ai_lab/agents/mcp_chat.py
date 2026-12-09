"""Day 15 lab: the helpdesk agent as an MCP client, with short- and long-term memory.

    uv run python -m ai_lab.agents.mcp_chat              # chat; you approve write actions
    uv run python -m ai_lab.agents.mcp_chat --http       # use the HTTP server (token from .env)

Commands in the chat: /memory (summary, kept turns, saved facts), /quit
"""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from ai_lab.agents.agent import Approver, HelpdeskAgent, TrajectoryLog
from ai_lab.agents.mcp_client import MCP_SYSTEM_PROMPT, McpToolbox, connect
from ai_lab.client import ClientError
from ai_lab.config import Settings, get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.llm import build_client
from ai_lab.memory.long_term import LongTermMemory, remember_tool
from ai_lab.memory.session import ChatSession, TurnReport
from ai_lab.memory.short_term import ConversationMemory, LLMSummarizer


@asynccontextmanager
async def open_chat(
    approver: Approver,
    *,
    user: str,
    settings: Settings | None = None,
    budget: int | None = None,
    keep_last: int | None = None,
    http: bool = False,
    log: TrajectoryLog | None = None,
) -> AsyncIterator[tuple[ChatSession, McpToolbox, LLMSummarizer]]:
    settings = settings or get_settings()
    url = token = None
    if http:
        if settings.mcp_token is None:
            raise SystemExit("--http needs AI_LAB_MCP_TOKEN in .env")
        url = f"http://127.0.0.1:{settings.mcp_port}/mcp"
        token = settings.mcp_token.get_secret_value()
    async with (
        connect(approver=approver, url=url, token=token) as box,
        build_client(settings) as llm,
        build_embed_client(settings) as eclient,
    ):
        embedder = build_embedder(settings, eclient)
        ltm = LongTermMemory(embedder, settings.memory_path, user, settings.memory_collection)
        agent = HelpdeskAgent(
            llm,
            settings.llm_model,
            box.tools | {"remember": remember_tool(ltm)},
            box.bridge.approve,
            system_prompt=MCP_SYSTEM_PROMPT,
            tool_timeout_s=30,
            run_timeout_s=150,
            log=log,
            label=user,
        )
        summarizer = LLMSummarizer(llm, settings.llm_model)
        memory = ConversationMemory(
            summarizer,
            budget or settings.memory_budget_tokens,
            keep_last or settings.memory_keep_turns,
        )
        try:
            yield ChatSession(agent, memory, ltm), box, summarizer
        finally:
            embedder.cache.close()


def show(r: TurnReport, budget: int) -> None:
    tools = ", ".join(r.tools) or "-"
    line = f"  [tools: {tools} | history {r.history_before} -> {r.history_after}/{budget} tokens"
    if r.compaction:
        line += f" | COMPACTED {r.compaction.folded_turns} turn(s)"
    if r.recalled:
        line += f" | recalled {len(r.recalled)} fact(s)"
    print(line + f" | prompt {r.prompt_tokens} tokens]")


async def ask_human(name: str, args: dict) -> bool:
    answer = await asyncio.to_thread(input, f"  APPROVE {name}({json.dumps(args)})? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


async def chat(user: str, http: bool) -> None:
    log = TrajectoryLog(Path("reports/mcp/chat.jsonl"))
    async with open_chat(ask_human, user=user, http=http, log=log) as (session, box, _):
        print(f"Connected to the MCP server: tools {list(box.tools)}. /memory, /quit\n")
        while True:
            text = (await asyncio.to_thread(input, "you> ")).strip()
            if text in ("/quit", "/exit"):
                break
            if text == "/memory":
                m = session.memory
                print(f"  summary: {m.summary or '(none yet)'}")
                print(f"  kept turns: {len(m.turns)}, about {m.tokens()} tokens")
                print(f"  saved facts: {session.long_term.facts()}")
                continue
            if text:
                r = await session.ask(text)
                print(f"bot> {r.answer}")
                show(r, session.memory.budget)


def main() -> None:
    parser = argparse.ArgumentParser(description="helpdesk chat over MCP, with memory")
    parser.add_argument("--user", default="asha.k", help="whose long-term memory to use")
    parser.add_argument("--http", action="store_true", help="connect over HTTP with the token")
    args = parser.parse_args()
    try:
        asyncio.run(chat(args.user, args.http))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
