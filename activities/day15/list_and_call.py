"""Check: a Python MCP client lists and calls the tools of both Day 15 servers (stdio).

uv run python activities/day15/list_and_call.py
"""

import asyncio
import json
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from ai_lab.agents.mcp_client import PROJECT_ROOT

SERVERS = {
    "policy-docs (activity)": ["activities/day15/docs_server.py"],
    "it-helpdesk (lab)": ["-m", "ai_lab.mcp_server"],
}
CALLS = {
    "search_docs": {"query": "How many days of casual leave do I get?"},
    "get_document": {"doc_id": "leave-policy"},
    "search_kb": {"query": "Can I use public Wi-Fi for work?"},
    "get_ticket": {"ticket_id": "T-1002"},
}


def short(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


async def check(name: str, args: list[str]) -> None:
    params = StdioServerParameters(command=sys.executable, args=args, cwd=str(PROJECT_ROOT))
    async with Client(params) as c:
        print(f"\n=== {name}  (protocol {c.protocol_version})")
        for t in (await c.list_tools()).tools:
            ro = "read-only" if t.annotations and t.annotations.read_only_hint else "write"
            print(f"  tool      {t.name:<14} [{ro}]  args: {list(t.input_schema['properties'])}")
        for r in (await c.list_resources()).resources:
            print(f"  resource  {r.uri}")
        for t in (await c.list_resource_templates()).resource_templates:
            print(f"  template  {t.uri_template}")
        for tool in [t.name for t in (await c.list_tools()).tools]:
            if tool in CALLS:
                r = await c.call_tool(tool, CALLS[tool])
                body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                try:
                    data = json.loads(body)
                    if "results" in data:
                        body = f"found={data['found']} best={data['best_score']} ids=" + str(
                            [x["id"] for x in data["results"]]
                        )
                except json.JSONDecodeError:
                    pass
                print(f"  call {tool}({CALLS[tool]}) -> error={r.is_error}: {short(body)}")
        uri = "docs://index" if "docs" in name else "kb://policies"
        index = json.loads((await c.read_resource(uri)).contents[0].text)
        print(f"  read {uri} -> {len(index)} documents, first: {index[0]}")


async def main() -> None:
    for name, args in SERVERS.items():
        await check(name, args)


if __name__ == "__main__":
    asyncio.run(main())
