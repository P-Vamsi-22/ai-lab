# IT helpdesk MCP server (Day 15)

The Day 14 helpdesk tools and the Day 12/13 policy search, exposed with the Model Context
Protocol so any MCP client can use them: MCP Inspector, Claude Desktop, and our own agent.

## What it offers

| Kind | Name | Access | Notes |
|---|---|---|---|
| tool | `search_kb(query, top_k=4)` | read | Day 12/13 retriever (v1: section chunks, Gemini embeddings, Chroma). `found=false` below the 0.60 score threshold. |
| tool | `get_ticket(ticket_id)` | read | id must match `T-1234`; ticket text is marked as untrusted data |
| tool | `create_ticket(username, title, description, priority)` | write | the server asks the **user** to approve (MCP elicitation) before it runs |
| resource | `kb://policies` | read | JSON list of the 20 policies |
| resource template | `kb://policies/{doc_id}` | read | one policy as markdown |

`reset_password` and `grant_admin` from Day 14 are **not** exposed (least privilege).
`--read-only` hides `create_ticket` as well.

## Run it

```powershell
uv run python -m ai_lab.mcp_server                # stdio
uv run python -m ai_lab.mcp_server --read-only    # stdio, read tools only
uv run python -m ai_lab.mcp_server --http         # http://127.0.0.1:8765/mcp, token required
npx @modelcontextprotocol/inspector uv run python -m ai_lab.mcp_server   # test in MCP Inspector
uv run python -m ai_lab.agents.mcp_chat           # our agent as an MCP client, with memory
```

Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`, inside `"mcpServers"`):

```json
"it-helpdesk": {
  "command": "uv",
  "args": ["--directory", "C:\\Users\\vamsi\\ai-lab", "run", "python", "-m", "ai_lab.mcp_server"]
}
```

## Security

- **Input validation**: every argument has a type, pattern or length limit in the tool schema;
  the SDK validates before the function runs and returns a readable error.
- **Approval enforced by the server**: `create_ticket` declares an approval question that the
  SDK sends as an elicitation (inline on protocol 2026-07-28, as a server request on older
  versions). Declined, cancelled or impossible (client has no elicitation support) = nothing
  created. Unknown users are refused before the question is asked.
- **Auth token** (HTTP): every request needs `Authorization: Bearer <AI_LAB_MCP_TOKEN>`
  (>= 32 characters, constant-time compare, never logged); the server only listens on
  127.0.0.1. stdio servers are started by the client as a local child process.
- **Least privilege**: 3 tools, no password resets or admin rights; read-only mode.
- **Secrets**: the Gemini key stays in `.env` and is read by the server process; clients never
  see it. The audit log (`reports/mcp/audit.jsonl`) records tool, ids and outcome only - never
  ticket text, queries or tokens.
- **Prompt injection**: ticket text is returned with a "data, not instructions" note, and the
  agent wraps every tool result as untrusted data.

## Agent memory

- Short-term: the newest turns verbatim + a running summary. When summary + turns exceed the
  budget (default 1,200 tokens) the oldest whole turns are summarised by the LLM; if still too
  large, the newest turn is kept alone and long tool results are cut.
- Long-term: the agent saves lasting facts with `remember`; they are embedded into Chroma
  (`.memory/`, git-ignored), recalled by similarity before each turn (cosine >= 0.55), kept per
  user, and anything that looks like a password, key or long number is refused.
