"""Activity: the same agent in LangGraph - a state graph with an LLM node, a ToolNode and a
conditional edge (tools_condition). Prints every step and compares line counts with the
hand-written loop.

    uv run python activities/day14/langgraph_agent.py
"""

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ai_lab.agents.it_api import ITApiError, MockITService
from ai_lab.config import get_settings

settings = get_settings()
service = MockITService()
SYSTEM = "You are an IT helpdesk assistant. Before each tool call, say in one sentence why."


# --- core start ---
@tool
def check_ticket(ticket_id: str) -> dict:
    """Get a ticket's title, description, status, priority and reporter (id like T-1002)."""
    try:
        return service.check_ticket(ticket_id)
    except ITApiError as exc:
        return {"error": str(exc)}


@tool
def get_user(username: str) -> dict:
    """Look up a user's name, department and whether the account is locked (e.g. asha.k)."""
    try:
        return service.get_user(username)
    except ITApiError as exc:
        return {"error": str(exc)}


tools = [check_ticket, get_user]
llm = ChatGoogleGenerativeAI(
    model=settings.llm_model, api_key=settings.llm_api_key.get_secret_value(), temperature=0
).bind_tools(tools)


def agent(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", else END
graph.add_edge("tools", "agent")
app = graph.compile()
# --- core end ---


def core_lines(path: Path) -> int:
    text = path.read_text(encoding="utf-8").split("# --- core start ---")[1]
    body = text.split("# --- core end ---")[0]
    return sum(1 for line in body.splitlines() if line.strip() and not line.strip().startswith("#"))


def show(question: str, max_steps: int = 5) -> None:
    print(f"\nQ: {question}")
    inputs = {"messages": [SystemMessage(SYSTEM), HumanMessage(question)]}
    # recursion_limit counts graph steps: agent + tools per round, so 2 x max_steps + 1
    for update in app.stream(inputs, {"recursion_limit": 2 * max_steps + 1}, stream_mode="updates"):
        for node, data in update.items():
            msg = data["messages"][-1]
            if node == "agent" and msg.tool_calls:
                text = str(msg.text)  # plain text, even when Gemini returns content parts
                print(f"  [agent] Thought: {text or '(none given)'}")
                for c in msg.tool_calls:
                    print(f"          Action: {c['name']}({c['args']})")
            elif node == "tools":
                for m in data["messages"]:
                    print(f"  [tools] Observation: {m.content}")
            else:
                text = str(msg.text)  # plain text, even when Gemini returns content parts
                print(f"  [agent] Final answer: {text}")


if __name__ == "__main__":
    show("Who reported ticket T-1001, and which department are they in?")
    show("What's the status of ticket T-9999?")
    here = Path(__file__).parent
    print("\ncore lines of code (no blanks/comments):")
    print(f"  hand-written loop: {core_lines(here / 'agent_loop.py')}")
    print(f"  LangGraph:         {core_lines(here / 'langgraph_agent.py')}")
    print("\ngraph structure (Mermaid):")
    print(app.get_graph().draw_mermaid())
