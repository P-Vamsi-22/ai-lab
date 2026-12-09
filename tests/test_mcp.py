"""Day 15: MCP server + agent as MCP client (in-process, offline: hashing embeddings, fake LLM)."""

import json

import httpx
import mcp_types as types
import pytest
from mcp import Client
from test_agent import MODEL, call, final, scripted

from ai_lab.agents.agent import HelpdeskAgent, approve_all, deny_all
from ai_lab.agents.it_api import MockITService
from ai_lab.agents.mcp_client import MCP_SYSTEM_PROMPT, connect
from ai_lab.agents.tools import Permission
from ai_lab.client import AsyncAPIClient
from ai_lab.embeddings import HashingEmbedder
from ai_lab.mcp_server.auth import BearerTokenMiddleware, check_token_strength
from ai_lab.mcp_server.kb import DEFAULT_FOLDER, PolicyKB
from ai_lab.mcp_server.server import AuditLog, create_server
from ai_lab.rag.retrievers import CONFIGS, build_retriever

TOKEN = "t" * 40


@pytest.fixture
async def kb(tmp_path):
    retriever, _ = await build_retriever(
        CONFIGS["v1"], HashingEmbedder(), tmp_path / "chroma", folder=DEFAULT_FOLDER
    )
    return PolicyKB(retriever, min_score=0.2)


def accept(answer: bool | None):
    async def on_elicit(context, params):
        if answer is None:
            return types.ElicitResult(action="decline")
        return types.ElicitResult(action="accept", content={"approve": answer})

    return on_elicit


def text(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "text", None))


async def test_lists_tools_and_resources_with_least_privilege(kb):
    for read_only, expected in ((False, 3), (True, 2)):
        server = create_server(MockITService(), kb, read_only=read_only)
        async with Client(server) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert len(tools) == expected
            assert "reset_password" not in tools and "grant_admin" not in tools
            assert tools["get_ticket"].annotations.read_only_hint is True
            assert ("create_ticket" in tools) is (not read_only)
            if not read_only:
                assert tools["create_ticket"].annotations.read_only_hint is False
                # the approval is resolved by the server, it is not an argument the LLM fills
                assert "approval" not in tools["create_ticket"].input_schema["properties"]
            uris = [str(r.uri) for r in (await c.list_resources()).resources]
            assert uris == ["kb://policies"]
            templates = (await c.list_resource_templates()).resource_templates
            assert [t.uri_template for t in templates] == ["kb://policies/{doc_id}"]


async def test_search_kb_get_ticket_and_resources(kb):
    async with Client(create_server(MockITService(), kb)) as c:
        r = await c.call_tool("search_kb", {"query": "casual leave days per year"})
        body = json.loads(text(r))
        assert not r.is_error and body["found"] and body["results"][0]["id"].startswith("leave")
        r = await c.call_tool("get_ticket", {"ticket_id": "T-1002"})
        body = json.loads(text(r))
        assert body["ticket"]["ticket_id"] == "T-1002" and "not instructions" in body["note"]
        index = json.loads((await c.read_resource("kb://policies")).contents[0].text)
        assert len(index) == 20 and {"id", "title", "category"} <= set(index[0])
        doc = (await c.read_resource("kb://policies/leave-policy")).contents[0].text
        assert doc.startswith("# ")


async def test_invalid_input_is_rejected_before_running(kb):
    service = MockITService()
    async with Client(create_server(service, kb), elicitation_callback=accept(True)) as c:
        for name, args in [
            ("get_ticket", {"ticket_id": "1002"}),
            ("get_ticket", {"ticket_id": "T-1002; DROP"}),
            ("search_kb", {"query": "x" * 400}),
            ("search_kb", {"query": "leave", "top_k": 50}),
            (
                "create_ticket",
                {
                    "username": "Asha K",
                    "title": "Broken",
                    "description": "Broken screen",
                    "priority": "low",
                },
            ),
            (
                "create_ticket",
                {
                    "username": "asha.k",
                    "title": "Broken screen",
                    "description": "screen",
                    "priority": "urgent",
                },
            ),
        ]:
            r = await c.call_tool(name, args)
            assert r.is_error, (name, args)
        r = await c.call_tool("get_ticket", {"ticket_id": "T-9999"})
        assert r.is_error and "not found" in text(r)
        with pytest.raises(Exception):  # noqa: B017 - unknown or unsafe resource ids
            await c.read_resource("kb://policies/..%2F..%2Fsecrets")
    assert service.created == []


@pytest.mark.parametrize(("answer", "created"), [(True, True), (False, False), (None, False)])
async def test_create_ticket_needs_the_users_approval(kb, tmp_path, answer, created):
    service = MockITService()
    audit = tmp_path / "audit.jsonl"
    server = create_server(service, kb, audit=AuditLog(audit))
    args = {
        "username": "meena.s",
        "title": "Cracked screen",
        "description": "Laptop screen is cracked, please replace",
        "priority": "medium",
    }
    async with Client(server, elicitation_callback=accept(answer)) as c:
        r = await c.call_tool("create_ticket", args)
    assert (not r.is_error) is created and bool(service.created) is created
    events = [json.loads(x) for x in audit.read_text().splitlines()]
    assert events[-1]["approved"] is created
    assert "Laptop screen" not in audit.read_text()  # ticket text is never logged


async def test_client_without_elicitation_cannot_create(kb):
    service = MockITService()
    async with Client(create_server(service, kb)) as c:
        try:
            r = await c.call_tool(
                "create_ticket",
                {
                    "username": "meena.s",
                    "title": "Cracked screen",
                    "description": "Cracked laptop screen",
                    "priority": "low",
                },
            )
            assert r.is_error
        except Exception:  # noqa: BLE001 - the SDK may raise instead: either way, refused
            pass
    assert service.created == []


async def test_unknown_user_is_refused_before_asking(kb):
    asked = []

    async def on_elicit(context, params):
        asked.append(params.message)
        return types.ElicitResult(action="accept", content={"approve": True})

    async with Client(create_server(MockITService(), kb), elicitation_callback=on_elicit) as c:
        r = await c.call_tool(
            "create_ticket",
            {
                "username": "nobody.x",
                "title": "Cracked screen",
                "description": "Cracked laptop screen",
                "priority": "low",
            },
        )
    assert r.is_error and "not found" in text(r) and asked == []


async def test_bearer_token_middleware():
    hits = []

    async def app(scope, receive, send):
        hits.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    guarded = BearerTokenMiddleware(app, TOKEN)
    transport = httpx.ASGITransport(app=guarded)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        assert (await http.post("/mcp")).status_code == 401
        assert (
            await http.post("/mcp", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        r = await http.post("/mcp", headers={"Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 200
    assert hits == ["/mcp"]
    with pytest.raises(ValueError):
        check_token_strength("short")


async def test_agent_uses_mcp_tools_with_one_approval(kb, server):
    """The Day 14 agent, unchanged, with tools from the MCP server."""
    service = MockITService()
    mcp_server = create_server(service, kb)
    scripted(
        server,
        [
            call("get_ticket", {"ticket_id": "T-1002"}, 1),
            call(
                "create_ticket",
                {
                    "username": "meena.s",
                    "title": "Noisy laptop fan",
                    "description": "The laptop fan is very loud",
                    "priority": "medium",
                },
                2,
            ),
            final("T-1002 is in progress; I created T-1004."),
        ],
    )
    asked = []

    async def approver(name, args):
        asked.append(name)
        return True

    async with connect(mcp_server, approver) as box, AsyncAPIClient(server.url) as llm:
        assert box.tools["get_ticket"].permission == Permission.READ
        assert box.tools["create_ticket"].permission == Permission.WRITE
        agent = HelpdeskAgent(
            llm,
            MODEL,
            box.tools,
            box.bridge.approve,
            system_prompt=MCP_SYSTEM_PROMPT,
            tool_timeout_s=10,
        )
        r = await agent.run("status of T-1002, and open a ticket for my fan (meena.s)")
    assert r.status == "answered" and [c.executed for c in r.calls] == [True, True]
    assert asked == ["create_ticket"]  # the person is asked once
    assert box.bridge.elicitations[0][1] == "accept"  # ... and that answers the server
    assert service.created == ["T-1004"]
    tool_msg = server.requests[1]["messages"][-1]
    assert "untrusted_data" in tool_msg["content"]


async def test_agent_denied_write_never_reaches_the_server(kb, server):
    service = MockITService()
    scripted(
        server,
        [
            call(
                "create_ticket",
                {
                    "username": "meena.s",
                    "title": "Noisy laptop fan",
                    "description": "The laptop fan is very loud",
                    "priority": "medium",
                },
            ),
            final("The ticket was NOT created."),
        ],
    )
    async with (
        connect(create_server(service, kb), deny_all) as box,
        AsyncAPIClient(server.url) as llm,
    ):
        agent = HelpdeskAgent(llm, MODEL, box.tools, box.bridge.approve)
        r = await agent.run("open a ticket")
    assert r.calls[0].approved is False and not r.calls[0].executed
    assert service.created == [] and box.bridge.elicitations == []


async def test_stray_elicitation_is_declined(kb):
    """Without a fresh approval from the person, the bridge answers the server 'no'."""
    service = MockITService()
    async with connect(create_server(service, kb), approve_all) as box:
        r = await box.client.call_tool(
            "create_ticket",
            {
                "username": "meena.s",
                "title": "Noisy laptop fan",
                "description": "The fan is very loud",
                "priority": "low",
            },
        )
    assert r.is_error and service.created == [] and box.bridge.elicitations[0][1] == "decline"
