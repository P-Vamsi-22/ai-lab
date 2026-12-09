"""Token counting.

`estimate_tokens` is a fast local estimate (about 4 characters per token for English and JSON)
used to decide when to compact. `count_tokens` asks Gemini's countTokens endpoint for the exact
number (free, no generation) - used by the context-budget activity to check the estimate.
"""

import json
import math
from typing import Any

import httpx

from ai_lab.config import Settings

CHARS_PER_TOKEN = 4


def as_text(obj: Any) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)


def estimate_tokens(obj: Any) -> int:
    text = as_text(obj)
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def messages_tokens(messages: list[dict]) -> int:
    # content + tool calls + ~4 tokens of per-message overhead
    return sum(
        estimate_tokens(m.get("content") or "") + estimate_tokens(m.get("tool_calls") or "") + 4
        for m in messages
    )


async def count_tokens(texts: dict[str, str], settings: Settings) -> dict[str, int]:
    """Exact token counts from Gemini (models/<model>:countTokens). The key goes in a header."""
    base = settings.llm_base_url.removesuffix("/").removesuffix("/openai")
    url = f"{base}/models/{settings.llm_model}:countTokens"
    headers = {"x-goog-api-key": settings.llm_api_key.get_secret_value()}
    out: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=settings.request_timeout_s, headers=headers) as http:
        for name, text in texts.items():
            body = {"contents": [{"role": "user", "parts": [{"text": text or " "}]}]}
            r = await http.post(url, json=body)
            r.raise_for_status()
            out[name] = int(r.json()["totalTokens"])
    return out
