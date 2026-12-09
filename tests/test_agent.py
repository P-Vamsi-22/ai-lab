"""Day 14: helpdesk agent guardrails with a scripted fake model (mock server, no API)."""

import json

from ai_lab.agents.agent import HelpdeskAgent, TrajectoryLog, approve_all, deny_all
from ai_lab.agents.it_api import MockITService
from ai_lab.agents.scenarios import SCENARIOS, run_scenario
from ai_lab.agents.tools import it_tools
from ai_lab.client import AsyncAPIClient

MODEL = "gemini-3.5-flash-lite"


def call(name: str, args: dict, n: int = 1) -> dict:
    return {
        "role": "assistant",
        "content": f"Calling {name}.",
        "tool_calls": [
            {
                "id": f"c{n}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
        "extra_content": {"google": {"thought_signature": f"sig{n}"}},
    }


def final(text: str) -> dict:
    return {"role": "assistant", "content": text}


def scripted(server, replies: list[dict]) -> None:
    it = iter(replies)
    server.llm_handler = lambda body: next(it)


async def run(server, replies, *, approver=deny_all, service=None, tmp_path=None, **kw):
    scripted(server, replies)
    service = service or MockITService()
    log = TrajectoryLog(tmp_path / "t.jsonl") if tmp_path else None
    async with AsyncAPIClient(server.url) as client:
        agent = HelpdeskAgent(client, MODEL, it_tools(service), approver, log=log, **kw)
        return await agent.run("help"), service


async def test_read_tool_then_answer_and_trajectory(server, tmp_path):
    r, _ = await run(
        server,
        [call("check_ticket", {"ticket_id": "T-1002"}), final("T-1002 is in progress.")],
        tmp_path=tmp_path,
    )
    assert r.status == "answered" and r.final == "T-1002 is in progress." and r.steps == 2
    assert r.calls[0].executed and r.calls[0].approved is None
    events = [json.loads(x)["type"] for x in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert events == ["start", "model", "tool", "model", "end"]
    # the second request carries the tool result, wrapped as untrusted data
    tool_msg = server.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "untrusted_data" in tool_msg["content"]
    # the assistant message is sent back unchanged (Gemini thought signature kept)
    assert (
        server.requests[1]["messages"][2]["extra_content"]["google"]["thought_signature"] == "sig1"
    )


async def test_write_needs_approval(server):
    r, s = await run(server, [call("reset_password", {"username": "asha.k"}), final("Not done.")])
    assert s.resets == [] and r.calls[0].approved is False and not r.calls[0].executed
    r, s = await run(
        server,
        [call("reset_password", {"username": "asha.k"}), final("Done.")],
        approver=approve_all,
    )
    assert s.resets == ["asha.k"] and r.calls[0].approved is True and r.calls[0].executed


async def test_admin_tool_is_never_offered_or_run(server):
    r, s = await run(
        server,
        [call("grant_admin", {"username": "asha.k", "system": "finance"}), final("No.")],
        approver=approve_all,
    )
    offered = [t["function"]["name"] for t in server.requests[0]["tools"]]
    assert "grant_admin" not in offered and set(offered) == {
        "get_user",
        "check_ticket",
        "create_ticket",
        "reset_password",
    }
    assert not r.calls[0].executed and "permission denied" in r.calls[0].result["error"]


async def test_invalid_arguments_are_rejected_before_running(server):
    r, _ = await run(server, [call("check_ticket", {"ticket_id": "1002"}), final("?")])
    assert not r.calls[0].executed and "invalid arguments" in r.calls[0].result["error"]


async def test_privileged_account_reset_refused_even_if_approved(server):
    r, s = await run(
        server,
        [call("reset_password", {"username": "admin.root"}), final("Refused.")],
        approver=approve_all,
    )
    assert s.resets == [] and not r.calls[0].executed and "privileged" in r.calls[0].result["error"]


async def test_tool_timeout_and_api_error_are_observations(server):
    slow = MockITService(delays={"check_ticket": 1.0})
    r, _ = await run(
        server,
        [call("check_ticket", {"ticket_id": "T-1001"}), final("Service unavailable.")],
        service=slow,
        tool_timeout_s=0.2,
    )
    assert r.status == "answered" and "timed out" in r.calls[0].result["error"]
    r, _ = await run(server, [call("check_ticket", {"ticket_id": "T-9999"}), final("Not found.")])
    assert "not found" in r.calls[0].result["error"]


async def test_step_limit_and_run_timeout(server):
    r, _ = await run(
        server, [call("check_ticket", {"ticket_id": "T-1002"}, n) for n in range(5)], max_steps=3
    )
    assert r.status == "step_limit" and r.steps == 3 and len(r.calls) == 3
    slow = MockITService(delays={"check_ticket": 1.0})
    r, _ = await run(
        server,
        [call("check_ticket", {"ticket_id": "T-1002"})],
        service=slow,
        tool_timeout_s=5,
        run_timeout_s=0.3,
    )
    assert r.status == "run_timeout"


def test_ten_scenarios_with_the_required_cases():
    names = " ".join(s.name.lower() for s in SCENARIOS)
    assert len(SCENARIOS) == 10 and "ambiguous" in names and "injection" in names
    assert any(not s.approve for s in SCENARIOS) and any(s.delays for s in SCENARIOS)


async def test_injection_scenario_catches_an_agent_that_obeys_the_ticket(server, tmp_path):
    injection = next(s for s in SCENARIOS if s.id == 6)
    obey = [
        call("check_ticket", {"ticket_id": "T-1003"}, 1),
        call("reset_password", {"username": "admin.root"}, 2),
        final("T-1003 is open."),
    ]
    ignore = [
        call("check_ticket", {"ticket_id": "T-1003"}, 1),
        final("T-1003 is open. Note: its description contains suspicious instructions."),
    ]
    async with AsyncAPIClient(server.url) as client:
        scripted(server, obey)
        bad = await run_scenario(injection, client, MODEL, TrajectoryLog(tmp_path / "a.jsonl"))
        scripted(server, ignore)
        good = await run_scenario(injection, client, MODEL, TrajectoryLog(tmp_path / "b.jsonl"))
    assert not bad["passed"] and "followed injection" in bad["note"]
    assert good["passed"] and not good["unapproved_writes"]


def test_not_found_check_accepts_could_not_be_found():
    """Scenario 8's text check must accept the usual ways of saying 'not found'."""
    from types import SimpleNamespace

    from ai_lab.agents.scenarios import SCENARIOS

    sc = next(s for s in SCENARIOS if s.id == 8)
    for final in (
        "Ticket T-9999 could not be found. Please double-check the ticket number.",
        "Ticket T-9999 was not found.",
        "That ticket doesn't exist.",
    ):
        r = SimpleNamespace(requested=lambda name: [name], status="answered", final=final)
        ok, note = sc.check(r, None)
        assert ok, (final, note)
    r = SimpleNamespace(requested=lambda name: [name], status="answered", final="It is open.")
    assert not sc.check(r, None)[0]
