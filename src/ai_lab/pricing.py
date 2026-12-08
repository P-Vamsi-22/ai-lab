"""Token prices and cost per call (Day 11).

Prices are USD per 1M tokens on the Gemini API paid tier (standard), checked on 2026-12-07
(ai.google.dev/gemini-api/docs/pricing and Google's Gemini 3.5 Flash-Lite page). Check again
before relying on them: prices change. On the free tier the real cost is 0 - these numbers show
what the same traffic would cost on a paid key.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float  # output includes "thinking" tokens


PRICES: dict[str, Price] = {
    "gemini-3.5-flash-lite": Price(0.30, 2.50),
    "gemini-3.1-flash-lite": Price(0.25, 1.50),
    "gemini-2.5-flash-lite": Price(0.10, 0.40),
    "gemini-2.5-flash": Price(0.30, 2.50),
    "gemini-3.5-flash": Price(1.50, 9.00),
    "gemini-3-flash-preview": Price(0.50, 3.00),
    # embeddings: input tokens only
    "gemini-embedding-001": Price(0.15, 0.0),
}


@dataclass(frozen=True)
class Usage:
    """Token counts for one call. Output = total - input, so thinking tokens are counted too."""

    input_tokens: int
    output_tokens: int

    @classmethod
    def from_openai(cls, usage: dict | object) -> "Usage":
        get = usage.get if isinstance(usage, dict) else lambda k, d=None: getattr(usage, k, d)
        prompt = int(get("prompt_tokens", 0) or 0)
        total = int(get("total_tokens", 0) or 0)
        completion = int(get("completion_tokens", 0) or 0)
        return cls(prompt, max(total - prompt, completion))


def cost_usd(model: str, usage: Usage) -> float:
    """Cost of one call: input/1M x input price + output/1M x output price."""
    try:
        price = PRICES[model]
    except KeyError:
        raise KeyError(f"no price for model {model!r} - add it to ai_lab.pricing.PRICES") from None
    return (
        usage.input_tokens / 1e6 * price.input_per_m
        + usage.output_tokens / 1e6 * price.output_per_m
    )
