import pytest

from ai_lab.pricing import PRICES, Usage, cost_usd


def test_cost_per_call_formula():
    # 1,000 input tokens and 500 output tokens on gemini-3.5-flash-lite ($0.30 / $2.50 per 1M)
    assert cost_usd("gemini-3.5-flash-lite", Usage(1000, 500)) == pytest.approx(
        1000 / 1e6 * 0.30 + 500 / 1e6 * 2.50
    )  # = $0.00155


def test_thinking_tokens_count_as_output():
    # Some APIs leave thinking tokens out of completion_tokens but include them in total_tokens.
    u = Usage.from_openai({"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 160})
    assert (u.input_tokens, u.output_tokens) == (100, 60)


def test_unknown_model_has_no_silent_zero_cost():
    with pytest.raises(KeyError, match="no price"):
        cost_usd("some-new-model", Usage(1, 1))
    assert all(
        p.output_per_m >= p.input_per_m for name, p in PRICES.items() if "embedding" not in name
    )
