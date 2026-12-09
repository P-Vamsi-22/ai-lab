"""Talk to the IT helpdesk agent; YOU approve each write action (y/n).

uv run python -m ai_lab.agents "I forgot my password, my username is asha.k"
"""

import asyncio
import json
import sys
from pathlib import Path

from ai_lab.agents.agent import HelpdeskAgent, TrajectoryLog
from ai_lab.agents.it_api import MockITService
from ai_lab.agents.tools import it_tools
from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.llm import build_client


async def ask_human(name: str, args: dict) -> bool:
    answer = await asyncio.to_thread(input, f"  APPROVE {name}({json.dumps(args)})? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


async def main_async(message: str) -> None:
    settings = get_settings()
    service = MockITService()
    log = TrajectoryLog(Path("reports/agent/interactive.jsonl"))
    async with build_client(settings) as client:
        agent = HelpdeskAgent(
            client, settings.llm_model, it_tools(service), ask_human, log=log, label="interactive"
        )
        r = await agent.run(message)
    for c in r.calls:
        state = "executed" if c.executed else "NOT executed"
        print(f"  tool: {c.name}({c.args}) -> {state}: {c.result}")
    print(f"\nagent ({r.status}, {r.steps} steps): {r.final}")
    print(f"trajectory: {log.path} (run {r.run_id})")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m ai_lab.agents "your request"')
    try:
        asyncio.run(main_async(" ".join(sys.argv[1:])))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None


if __name__ == "__main__":
    main()
