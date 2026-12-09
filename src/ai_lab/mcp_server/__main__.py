"""Run the IT helpdesk MCP server.

    uv run python -m ai_lab.mcp_server                 # stdio (MCP Inspector, Claude Desktop)
    uv run python -m ai_lab.mcp_server --read-only     # no create_ticket
    uv run python -m ai_lab.mcp_server --http          # http://127.0.0.1:8765/mcp, needs token

stdout belongs to the MCP protocol in stdio mode, so everything else goes to stderr.
"""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from ai_lab.agents.it_api import MockITService
from ai_lab.config import get_settings
from ai_lab.mcp_server.auth import BearerTokenMiddleware
from ai_lab.mcp_server.kb import PolicyKB
from ai_lab.mcp_server.server import AuditLog, create_server

AUDIT = Path("reports/mcp/audit.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="IT helpdesk MCP server")
    parser.add_argument("--http", action="store_true", help="streamable HTTP on 127.0.0.1")
    parser.add_argument("--read-only", action="store_true", help="hide create_ticket")
    args = parser.parse_args()
    try:
        settings = get_settings()
    except ValidationError:
        sys.exit("AI_LAB_LLM_API_KEY is missing: put it in .env in the project folder")
    kb = PolicyKB(settings=settings, min_score=settings.rag_min_score)
    mcp = create_server(MockITService(), kb, read_only=args.read_only, audit=AuditLog(AUDIT))
    if not args.http:
        mcp.run("stdio")
        return
    if settings.mcp_token is None:
        sys.exit("--http needs AI_LAB_MCP_TOKEN in .env (at least 32 characters)")
    import uvicorn

    app = BearerTokenMiddleware(
        mcp.streamable_http_app(host="127.0.0.1"), settings.mcp_token.get_secret_value()
    )
    print(
        f"MCP server on http://127.0.0.1:{settings.mcp_port}/mcp (token required)", file=sys.stderr
    )
    uvicorn.run(app, host="127.0.0.1", port=settings.mcp_port, log_level="warning")


if __name__ == "__main__":
    main()
