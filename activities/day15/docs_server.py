"""Activity: a small MCP server over the Day 12 retriever - 2 tools + 1 resource.

    uv run python activities/day15/docs_server.py                      # stdio
    npx @modelcontextprotocol/inspector uv run python activities/day15/docs_server.py

Tools:    search_docs(query)  - the Day 12 policy search
          get_document(doc_id) - one whole policy
Resource: docs://index        - every policy: id, title, category
"""

import json
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from ai_lab.config import get_settings
from ai_lab.mcp_server.kb import PolicyKB, SearchUnavailable

settings = get_settings()
kb = PolicyKB(settings=settings, min_score=settings.rag_min_score)
mcp = MCPServer("policy-docs", instructions="Search the company policies and cite chunk ids.")
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


@mcp.tool(annotations=READ)
async def search_docs(
    query: Annotated[str, Field(min_length=3, max_length=300, description="The question")],
) -> dict:
    """Search the company policy documents (Day 12 retriever). Returns the best sections with
    ids and similarity scores, or found=false when nothing matches well enough."""
    try:
        return await kb.search(query, 4)
    except SearchUnavailable as exc:
        raise ToolError(str(exc)) from None


@mcp.tool(annotations=READ)
def get_document(
    doc_id: Annotated[str, Field(pattern=r"^[a-z0-9-]{1,60}$", description="e.g. leave-policy")],
) -> str:
    """Return one whole policy document as markdown (ids are listed in docs://index)."""
    text = kb.read_document(doc_id)
    if text is None:
        raise ToolError(f"unknown document {doc_id!r} - see docs://index")
    return text


@mcp.resource("docs://index", mime_type="application/json", title="Policy index")
def index() -> str:
    """Every policy document: id, title and category."""
    return json.dumps(kb.list_documents(), indent=1)


if __name__ == "__main__":
    mcp.run("stdio")
