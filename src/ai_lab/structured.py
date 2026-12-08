"""Structured output with validation and retries (Day 11).

Ask the model for JSON that matches a Pydantic model (the JSON schema is sent as
`response_format`), validate the reply, and if it is invalid send the validation errors back
and ask again - up to `max_attempts` times.
"""

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ai_lab.client import AsyncAPIClient
from ai_lab.llm import chat
from ai_lab.pricing import Usage


@dataclass
class StructuredResult[T: BaseModel]:
    value: T | None  # None = still invalid after every attempt
    attempts: int
    usage: Usage
    latency_ms: float
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.value is not None


def response_format(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
    }


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return text


async def structured_call[T: BaseModel](
    client: AsyncAPIClient,
    model: str,
    messages: list[dict[str, str]],
    schema: type[T],
    *,
    max_attempts: int = 3,
    **params: Any,
) -> StructuredResult[T]:
    history = list(messages)
    total_in = total_out = 0
    latency = 0.0
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        result = await chat(
            client, model, history, response_format=response_format(schema), **params
        )
        total_in += result.usage.input_tokens
        total_out += result.usage.output_tokens
        latency += result.latency_ms
        try:
            value = schema.model_validate(json.loads(_strip_fences(result.content)))
        except (json.JSONDecodeError, ValidationError) as exc:
            problem = (
                str(exc).splitlines()[0]
                if isinstance(exc, json.JSONDecodeError)
                else (
                    "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
                )
            )
            errors.append(problem)
            history += [
                {"role": "assistant", "content": result.content},
                {
                    "role": "user",
                    "content": f"That reply was not valid ({problem}). "
                    "Return only corrected JSON that matches the schema.",
                },
            ]
            continue
        return StructuredResult(value, attempt, Usage(total_in, total_out), latency, errors)
    return StructuredResult(None, max_attempts, Usage(total_in, total_out), latency, errors)
