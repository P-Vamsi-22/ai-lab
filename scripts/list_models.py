"""List the models this API key can use (GET /models on the OpenAI-compatible endpoint).

Run: uv run python scripts/list_models.py
"""

import asyncio

from ai_lab.config import get_settings
from ai_lab.llm import build_client


async def main() -> None:
    async with build_client(get_settings()) as client:
        data = await client.get_json("/models")
    ids = sorted(m["id"].removeprefix("models/") for m in data.get("data", []))
    for model_id in ids:
        if "gemini" in model_id and ("flash" in model_id or "pro" in model_id):
            print(model_id)


asyncio.run(main())
