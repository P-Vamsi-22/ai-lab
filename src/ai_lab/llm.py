"""Ask an LLM (OpenAI-compatible chat API) to triage a ticket; validate its JSON with Pydantic."""

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ai_lab.client import AsyncAPIClient, ClientError
from ai_lab.config import Settings
from ai_lab.models import TriageResult
from ai_lab.pricing import Usage, cost_usd

SYSTEM_PROMPT = (
    "You triage IT support tickets. Reply with ONLY a JSON object with these keys: "
    '"category" (one of: access, hardware, software, network, billing, other), '
    '"priority" (integer 1-5, 5 = most urgent), "summary" (one sentence, under 200 characters).'
)


class LLMOutputError(Exception):
    """The model answered, but not with JSON that fits TriageResult."""


def parse_triage(content: str) -> TriageResult:
    """Turn the model's text into a validated TriageResult (tolerates ```json fences)."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"model did not return JSON: {text[:80]!r}") from exc
    try:
        return TriageResult.model_validate(data)
    except ValidationError as exc:
        count = exc.error_count()
        raise LLMOutputError(f"JSON does not match the schema: {count} error(s)") from exc


def build_client(settings: Settings) -> AsyncAPIClient:
    return AsyncAPIClient(
        settings.llm_base_url,
        timeout_s=settings.request_timeout_s,
        max_retries=settings.max_retries,
        backoff_base_s=settings.backoff_base_s,
        headers={"Authorization": f"Bearer {settings.llm_api_key.get_secret_value()}"},
        requests_per_minute=settings.requests_per_minute or None,
    )


async def triage_ticket(client: AsyncAPIClient, model: str, title: str, body: str) -> TriageResult:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Title: {title}\n\nDescription: {body}"},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    data = await client.post_json("/chat/completions", payload)
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ClientError("unexpected response shape from the LLM API") from exc
    return parse_triage(content)


@dataclass
class ChatResult:
    """One chat call: the text plus what it cost and how long it took."""

    model: str
    content: str
    usage: Usage
    latency_ms: float

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.usage)


async def chat(
    client: AsyncAPIClient,
    model: str,
    messages: list[dict[str, str]],
    **params: Any,
) -> ChatResult:
    """POST /chat/completions and measure latency and tokens (any OpenAI-compatible API).
    Latency = server time of the successful attempt (no rate-limit queueing or retry waits)."""
    data, latency_ms = await client.post_json_timed(
        "/chat/completions", {"model": model, "messages": messages, **params}
    )
    try:
        content = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ClientError("unexpected response shape from the LLM API") from exc
    return ChatResult(model, content, Usage.from_openai(data.get("usage") or {}), latency_ms)
