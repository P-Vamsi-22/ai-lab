"""Check: extract a Pydantic object from 20 tickets (pass: >= 95 % valid; retries on errors).

Run: uv run python activities/day11/extract_20.py
"""

import asyncio
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.llm import build_client
from ai_lab.structured import structured_call


class TicketInfo(BaseModel):
    system: str = Field(min_length=2, description="The system or device the ticket is about")
    problem: str = Field(min_length=5, max_length=120, description="The problem in a few words")
    users_affected: Literal["one", "team", "everyone", "unknown"]
    request_type: Literal["incident", "request", "question"]
    workaround: bool = Field(description="True if the user says they can still work")


SYSTEM = (
    "Extract structured fields from an IT support ticket. Use only what the ticket says; "
    "use 'unknown' when the number of affected users is not stated. Reply with JSON only."
)


async def main() -> None:
    settings = get_settings()
    tickets = pd.read_csv("data/tickets.csv").sample(20, random_state=11)["text"].tolist()
    sem = asyncio.Semaphore(4)

    async def one(client, text):
        async with sem:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
            try:
                return await structured_call(
                    client, settings.llm_model, msgs, TicketInfo, max_attempts=3, temperature=0
                )
            except ClientError as exc:  # API failure (not the model's fault): report, go on
                return exc

    async with build_client(settings) as client:
        results = await asyncio.gather(*(one(client, t) for t in tickets))

    api_errors = [r for r in results if isinstance(r, ClientError)]
    for text, r in zip(tickets, results, strict=True):
        if isinstance(r, ClientError):
            print(f"[API ERROR] {text[:51]:<51} -> {r}")
            continue
        shown = r.value.model_dump_json() if r.valid else f"INVALID {r.errors}"
        print(f"[{r.attempts} try] {text[:55]:<55} -> {shown}")
    results = [r for r in results if not isinstance(r, ClientError)]
    if api_errors:
        print(
            f"\n{len(api_errors)} ticket(s) not answered because of API errors - run again later."
        )
    first = sum(r.valid and r.attempts == 1 for r in results)
    retried = sum(r.attempts > 1 for r in results)
    valid = sum(r.valid for r in results)
    n = len(results)
    print(
        f"\nanswered: {n}/20 | valid on first try: {first} | needed a retry: {retried} | "
        f"valid in the end: {valid}/{n} = {valid / max(n, 1):.0%} (pass >= 95 %)"
    )


asyncio.run(main())
