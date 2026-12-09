"""Activity: routing + parallelization in plain Python.
A router classifies each request (billing / tech / other) with structured output and sends it
to one of 3 handler prompts; then 2 handlers run in parallel with asyncio.gather.

    uv run python activities/day14/router.py
"""

import asyncio
import time
from typing import Literal

from pydantic import BaseModel, Field

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.llm import build_client, chat
from ai_lab.structured import structured_call

REQUESTS = [
    "I was charged twice for my software subscription this month.",
    "The VPN keeps disconnecting every few minutes when I work from home.",
    "What time is the team lunch on Friday?",
    "Outlook won't open since this morning's update.",
]


class Route(BaseModel):
    category: Literal["billing", "tech", "other"]
    reason: str = Field(max_length=150)


ROUTER = (
    "Classify the user's request: billing (charges, invoices, refunds, payments), tech (IT "
    "problems with devices, software, network, accounts) or other (anything else)."
)
HANDLERS = {
    "billing": "You are billing support. Reply in 2 short sentences: acknowledge and say what "
    "you will check (invoice, duplicate charge, refund).",
    "tech": "You are IT support. Reply with 2-3 short numbered troubleshooting steps.",
    "other": "You are a helpdesk. Say politely in 1-2 sentences that this desk handles billing "
    "and IT problems, and suggest who might help instead.",
}


async def route(client, model: str, text: str) -> Route:
    r = await structured_call(
        client,
        model,
        [{"role": "system", "content": ROUTER}, {"role": "user", "content": text}],
        Route,
        temperature=0,
    )
    return r.value if r.valid else Route(category="other", reason="router output invalid")


async def handle(client, model: str, category: str, text: str) -> str:
    res = await chat(
        client,
        model,
        [{"role": "system", "content": HANDLERS[category]}, {"role": "user", "content": text}],
        temperature=0,
    )
    return res.content.strip()


async def run() -> None:
    settings = get_settings().model_copy(update={"requests_per_minute": 0})  # no spacing here
    model = settings.llm_model
    async with build_client(settings) as client:
        routes = []
        for text in REQUESTS:
            r = await route(client, model, text)
            routes.append(r)
            print(f"[{r.category:<7}] {text}\n           reason: {r.reason}")
        a, b = REQUESTS[0], REQUESTS[1]
        ca, cb = routes[0].category, routes[1].category

        t0 = time.perf_counter()
        await handle(client, model, ca, a)
        await handle(client, model, cb, b)
        sequential = time.perf_counter() - t0

        t0 = time.perf_counter()
        reply_a, reply_b = await asyncio.gather(
            handle(client, model, ca, a), handle(client, model, cb, b)
        )
        parallel = time.perf_counter() - t0
        print(f"\n{ca} handler -> {reply_a}\n\n{cb} handler -> {reply_b}")
        print(f"\n2 handlers one after another: {sequential:.1f} s")
        print(f"2 handlers with asyncio.gather: {parallel:.1f} s")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
