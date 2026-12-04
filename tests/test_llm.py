import pytest

from ai_lab.client import AsyncAPIClient
from ai_lab.llm import LLMOutputError, parse_triage, triage_ticket


async def test_triage_returns_validated_model(server):
    async with AsyncAPIClient(server.url) as c:
        result = await triage_ticket(c, "test-model", "VPN down", "cannot log in")
    assert result.category == "network" and result.priority == 3


def test_fenced_json_is_accepted():
    fenced = '```json\n{"category": "access", "priority": 2, "summary": "Reset password."}\n```'
    r = parse_triage(fenced)
    assert r.category == "access"


@pytest.mark.parametrize(
    "content",
    [
        "Sure! The category is network.",  # not JSON
        '{"category": "weather", "priority": 3, "summary": "Not a real category."}',
        '{"category": "network", "priority": 9, "summary": "Priority out of range."}',
        '{"category": "network", "priority": 3}',  # missing summary
    ],
)
async def test_bad_model_output_is_rejected(server, content):
    server.llm_content = content
    async with AsyncAPIClient(server.url) as c:
        with pytest.raises(LLMOutputError):
            await triage_ticket(c, "test-model", "t", "b")
