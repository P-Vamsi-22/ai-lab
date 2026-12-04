"""Diagnostic task: call an LLM API from Python and get JSON validated with Pydantic.

Run:  uv run python scripts/diagnostic_llm.py
Needs AI_LAB_LLM_API_KEY in .env (see .env.example).
"""

import asyncio
import sys
import time

from pydantic import ValidationError

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.llm import LLMOutputError, build_client, triage_ticket

TICKETS = [
    ("Can't log in to VPN", "Since this morning the VPN says 'authentication failed' for me."),
    ("Laptop screen flickers", "The display flickers and goes black when I move the lid."),
]


async def main() -> int:
    try:
        settings = get_settings()
    except ValidationError:
        print("Missing setting: put AI_LAB_LLM_API_KEY in .env (copy .env.example).")
        return 2
    print(f"Model: {settings.llm_model}")
    async with build_client(settings) as client:
        for title, body in TICKETS:
            started = time.perf_counter()
            try:
                result = await triage_ticket(client, settings.llm_model, title, body)
            except LLMOutputError as exc:
                print(f"[{title}] invalid model output: {exc}")
                continue
            except ClientError as exc:
                print(f"[{title}] API error after {exc.attempts} attempt(s): {exc}")
                return 1
            ms = (time.perf_counter() - started) * 1000
            print(f"[{title}] {ms:.0f} ms -> {result.model_dump_json()}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
