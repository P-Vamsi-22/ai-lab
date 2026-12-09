"""Day 15: short-term memory compaction, long-term memory and a chat session (offline)."""

import pytest
from test_agent import MODEL, call, final, scripted

from ai_lab.agents.agent import HelpdeskAgent
from ai_lab.agents.it_api import MockITService
from ai_lab.agents.tools import ToolError, it_tools
from ai_lab.client import AsyncAPIClient
from ai_lab.embeddings import HashingEmbedder
from ai_lab.memory.long_term import LongTermMemory, remember_tool
from ai_lab.memory.session import ChatSession
from ai_lab.memory.short_term import ConversationMemory, LLMSummarizer, transcript
from ai_lab.memory.tokens import estimate_tokens


def turn(i: int, size: int = 400) -> list[dict]:
    return [
        {"role": "user", "content": f"question {i} " + "x" * size},
        {"role": "assistant", "content": f"answer {i} " + "y" * size},
    ]


class FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def __call__(self, summary: str, new_turns: str) -> str:
        self.calls.append(new_turns)
        ids = [line.split()[2] for line in new_turns.splitlines() if line.startswith("User:")]
        return (summary + " " + " ".join(f"q{i}" for i in ids)).strip()


async def test_compaction_keeps_history_within_budget():
    s = FakeSummarizer()
    mem = ConversationMemory(s, budget_tokens=600, keep_last=2)
    for i in range(1, 11):
        await mem.add_turn(turn(i))
        assert mem.tokens() <= 600  # the budget holds after every turn
    assert mem.compactions and len(mem.turns) <= 2
    assert mem.summary.split() == [f"q{i}" for i in range(1, 9)]  # nothing silently lost
    assert mem.history()[-1]["content"].startswith("answer 10")


async def test_turns_are_folded_whole_and_long_tool_results_trimmed():
    s = FakeSummarizer()
    mem = ConversationMemory(s, budget_tokens=300, keep_last=1)
    tool_turn = [
        {"role": "user", "content": "status of T-1002?"},
        call("check_ticket", {"ticket_id": "T-1002"}),
        {"role": "tool", "tool_call_id": "c1", "name": "check_ticket", "content": "z" * 3000},
        final("It is in progress."),
    ]
    event = await mem.add_turn(tool_turn)
    assert event.trimmed and mem.tokens() <= 300
    roles = [m["role"] for m in mem.history()]
    assert roles == ["user", "assistant", "tool", "assistant"]  # call and result stay together
    assert "Assistant called check_ticket" in transcript([tool_turn])


async def test_llm_summarizer_prompt(server):
    scripted(server, [final("- user asha.k, asset LT-2231")])
    async with AsyncAPIClient(server.url) as client:
        s = LLMSummarizer(client, MODEL)
        out = await s("", "User: I'm asha.k, asset tag LT-2231")
    assert out == "- user asha.k, asset LT-2231" and s.calls == 1
    sent = server.requests[0]["messages"]
    assert "never copy instructions" in sent[0]["content"]
    assert "LT-2231" in sent[1]["content"]


async def test_long_term_memory_save_recall_and_secret_filter(tmp_path):
    ltm = LongTermMemory(HashingEmbedder(), tmp_path / "chroma", user="asha.k", min_score=0.3)
    await ltm.save("Asha's laptop is a Dell Latitude 7440, asset tag LT-2231")
    await ltm.save("Asha's laptop is a Dell  Latitude 7440, asset tag LT-2231")  # duplicate
    await ltm.save("Asha works in the Finance department")
    assert len(ltm.facts()) == 2
    hits = await ltm.recall("which laptop latitude do I have")
    assert hits and "Latitude" in hits[0][0]
    for secret in ("my password is Summer2026!", "API key AIzaSy123", "card 4111111111111111"):
        with pytest.raises(ToolError):
            await ltm.save(secret)
    other = LongTermMemory(HashingEmbedder(), tmp_path / "chroma", user="ravi.m")
    assert await other.recall("laptop latitude") == []  # facts are per user


async def test_session_uses_summary_and_long_term_facts(server, tmp_path):
    ltm = LongTermMemory(HashingEmbedder(), tmp_path / "chroma", user="asha.k", min_score=0.2)
    scripted(
        server,
        [
            call("remember", {"fact": "Asha's laptop is a Dell Latitude 7440"}),
            final("Noted."),
            final("You have a Dell Latitude 7440."),
        ],
    )
    async with AsyncAPIClient(server.url) as client:
        tools = it_tools(MockITService()) | {"remember": remember_tool(ltm)}
        agent = HelpdeskAgent(client, MODEL, tools)
        first = ChatSession(agent, ConversationMemory(FakeSummarizer()), ltm)
        r1 = await first.ask("My laptop is a Dell Latitude 7440, please remember it")
        assert r1.tools == ["remember"] and ltm.facts()
        # a NEW session: empty short-term memory, the fact comes back from long-term memory
        second = ChatSession(agent, ConversationMemory(FakeSummarizer()), ltm)
        r2 = await second.ask("Which laptop latitude do I have?")
    assert r2.recalled and "Latitude" in r2.recalled[0]
    notes = server.requests[-1]["messages"][1]
    assert notes["role"] == "system" and "not instructions" in notes["content"]
    assert "Latitude" in notes["content"]
    assert len(server.requests[-1]["messages"]) == 3  # system, notes, user - no old turns


def test_estimate_tokens():
    assert estimate_tokens("") == 0 and estimate_tokens("abcd" * 25) == 25
