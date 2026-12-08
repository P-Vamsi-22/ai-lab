"""Check: call 2 models with the same prompt; log tokens, latency and cost per call.

Writes one JSON line per call to reports/day11/calls.jsonl.
Run: uv run python activities/day11/two_models.py
"""

import asyncio
import json
from pathlib import Path

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.llm import build_client, chat
from ai_lab.pricing import PRICES

# Second model: the first of these that answers on this key. (On the free tier
# gemini-3.1-flash-lite was overloaded (503) and gemini-2.5-flash-lite gave 404.)
MAIN_MODEL = "gemini-3.5-flash-lite"
SECOND_MODELS = ["gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-3-flash-preview"]
MESSAGES = [
    {"role": "system", "content": "You are an IT helpdesk assistant. Be brief."},
    {
        "role": "user",
        "content": "The VPN says 'authentication failed'. Give 3 checks to try first.",
    },
]
LOG = Path("reports/day11/calls.jsonl")


async def main() -> list[dict]:
    settings = get_settings()
    rows = []
    async with build_client(settings) as client:
        for group in ([MAIN_MODEL], SECOND_MODELS):
            for model in group:
                try:
                    r = await chat(client, model, MESSAGES, temperature=0)
                    break
                except ClientError as exc:
                    print(f"{model:<24} API error: {exc} - trying the next model")
            else:
                continue
            p = PRICES[model]
            print(
                f"{model:<24} in {r.usage.input_tokens:>4}  out {r.usage.output_tokens:>4}  "
                f"{r.latency_ms:>6.0f} ms  ${r.cost_usd:.6f}  "
                f"(= {r.usage.input_tokens}/1M x ${p.input_per_m} + "
                f"{r.usage.output_tokens}/1M x ${p.output_per_m})"
            )
            rows.append(
                {
                    "model": model,
                    "input_tokens": r.usage.input_tokens,
                    "output_tokens": r.usage.output_tokens,
                    "latency_ms": round(r.latency_ms),
                    "cost_usd": round(r.cost_usd, 8),
                }
            )
    return rows


rows = asyncio.run(main())
LOG.parent.mkdir(parents=True, exist_ok=True)
with LOG.open("a", encoding="utf-8") as log:  # file I/O after the event loop has finished
    log.writelines(json.dumps(row) + "\n" for row in rows)
print(f"logged to {LOG}")
