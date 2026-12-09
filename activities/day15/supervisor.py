"""Activity + check: a LangGraph supervisor with two specialist workers, compared with a single
agent that has all the tools.

- researcher: answers company-policy questions with search_policies (Day 12/13 retriever)
- math:       exact arithmetic with small calculator tools
- supervisor: reads the request and the results so far, picks the next worker and gives it ONE
              precise task (structured output), or finishes; a final node writes the answer.

The same 3 prompts then go to a single ReAct agent with all 6 tools; LLM calls, tokens and
time are counted for both.

    uv run python activities/day15/supervisor.py            (about 25-35 LLM calls)
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from ai_lab.config import get_settings
from ai_lab.mcp_server.kb import PolicyKB

PROMPTS = [
    "How many days of casual leave do I get per year?",
    "What is 18% of 45,000?",
    "What is the yearly learning budget, and how much is left if I have already spent 12,500?",
]
MAX_HOPS = 4

settings = get_settings()
kb = PolicyKB(settings=settings, min_score=settings.rag_min_score)


# ---------- tools ----------
@tool
async def search_policies(query: str) -> str:
    """Search the company policy documents. Returns the best sections with their ids."""
    result = await kb.search(query, 3)
    if not result["found"]:
        return "No matching policy found."
    return "\n\n".join(f"[{r['id']}] {r['text']}" for r in result["results"])


@tool
def add(a: float, b: float) -> float:
    """a + b"""
    return a + b


@tool
def subtract(a: float, b: float) -> float:
    """a - b"""
    return a - b


@tool
def multiply(a: float, b: float) -> float:
    """a * b"""
    return a * b


@tool
def divide(a: float, b: float) -> float:
    """a / b"""
    return a / b if b else float("nan")


@tool
def percent_of(percent: float, value: float) -> float:
    """percent % of value, e.g. percent_of(18, 45000) = 8100"""
    return percent * value / 100


RESEARCH_TOOLS = [search_policies]
MATH_TOOLS = [add, subtract, multiply, divide, percent_of]


# ---------- counting LLM calls ----------
@dataclass(eq=False)  # callback handlers must be hashable
class Meter(AsyncCallbackHandler):
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    path: list[str] = field(default_factory=list)

    async def on_llm_end(self, response, **kwargs) -> None:
        self.calls += 1
        for gen in response.generations[0]:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
            self.tokens_in += usage.get("input_tokens", 0)
            self.tokens_out += usage.get("output_tokens", 0)


limiter = InMemoryRateLimiter(requests_per_second=0.2, check_every_n_seconds=0.1)
llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    api_key=settings.llm_api_key.get_secret_value(),
    rate_limiter=limiter,
    max_retries=4,
)


# ---------- workers: small ReAct graphs ----------
def react(tools: list, prompt: str):
    model = llm.bind_tools(tools)

    async def agent(state: MessagesState, config: RunnableConfig) -> dict:
        reply = await model.ainvoke([SystemMessage(prompt), *state["messages"]], config)
        return {"messages": [reply]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


researcher = react(
    RESEARCH_TOOLS,
    "You are a research worker. Answer the task only from search_policies results and cite "
    "the ids. Give numbers exactly as written. Be brief.",
)
mathematician = react(
    MATH_TOOLS,
    "You are a math worker. Use the calculator tools for every calculation; never do "
    "arithmetic in your head. Reply with the result and the steps in one or two lines.",
)
single_agent = react(
    RESEARCH_TOOLS + MATH_TOOLS,
    "You are a helpdesk assistant. Use search_policies for company policy facts (cite ids) and "
    "the calculator tools for every calculation. Be brief.",
)


# ---------- supervisor graph ----------
class Route(BaseModel):
    next: Literal["researcher", "math", "FINISH"]
    task: str = Field(description="The exact task for that worker (empty if FINISH)")
    reason: str = Field(description="One short sentence")


class State(MessagesState):
    hops: list[str]
    task: str


SUPERVISOR = """You manage two workers:
- researcher: looks up company policy facts (leave, budgets, travel, IT rules).
- math: does exact arithmetic with a calculator.
Read the user's request and the worker results so far. Choose the next worker and give it ONE
precise, self-contained task (include any numbers it needs), or FINISH when the results so far
answer the whole request. Do not repeat a task that was already done."""

router = llm.with_structured_output(Route)


def brief(state: State) -> str:
    """The request plus the workers' results, as ONE user message (Gemini wants the
    conversation to end with a user turn)."""
    request = state["messages"][0].content
    done = [
        f"- {m.name}: {m.content}"
        for m in state["messages"][1:]
        if getattr(m, "name", None) in ("researcher", "math")
    ]
    return f"User request: {request}\n\nResults so far:\n" + ("\n".join(done) or "(none yet)")


async def supervisor(state: State, config: RunnableConfig) -> dict:
    if len(state["hops"]) >= MAX_HOPS:
        return {"hops": [*state["hops"], "FINISH (hop limit)"]}
    route: Route = await router.ainvoke(
        [SystemMessage(SUPERVISOR), HumanMessage(brief(state))], config
    )
    hop = route.next if route.next == "FINISH" else f"{route.next}: {route.task}"
    return {"hops": [*state["hops"], hop], "task": route.task}


def next_node(state: State) -> str:
    last = state["hops"][-1]
    return "answer" if last.startswith("FINISH") else last.split(":")[0]


def worker_node(name: str, graph):
    async def run(state: State, config: RunnableConfig) -> dict:
        # the worker sees only its task, not the whole conversation: a small, focused context
        out = await graph.ainvoke({"messages": [HumanMessage(state["task"])]}, config)
        return {"messages": [AIMessage(str(out["messages"][-1].text), name=name)]}

    return run


async def answer(state: State, config: RunnableConfig) -> dict:
    final = await llm.ainvoke(
        [
            SystemMessage(
                "Write the final answer to the user's request from the worker results. "
                "Keep the policy citations. Two or three sentences."
            ),
            HumanMessage(brief(state)),
        ],
        config,
    )
    return {"messages": [AIMessage(str(final.text), name="answer")]}


g = StateGraph(State)
g.add_node("supervisor", supervisor)
g.add_node("researcher", worker_node("researcher", researcher))
g.add_node("math", worker_node("math", mathematician))
g.add_node("answer", answer)
g.add_edge(START, "supervisor")
g.add_conditional_edges("supervisor", next_node, ["researcher", "math", "answer"])
g.add_edge("researcher", "supervisor")
g.add_edge("math", "supervisor")
g.add_edge("answer", END)
team = g.compile()


async def run_team(prompt: str) -> dict:
    meter, start = Meter(), time.perf_counter()
    out = await team.ainvoke(
        {"messages": [HumanMessage(prompt)], "hops": [], "task": ""},
        {"callbacks": [meter], "recursion_limit": 25},
    )
    workers = [h.split(":")[0] for h in out["hops"] if not h.startswith("FINISH")]
    return {
        "hops": out["hops"],
        "workers": workers,
        "answer": str(out["messages"][-1].content),
        "calls": meter.calls,
        "tokens": meter.tokens_in + meter.tokens_out,
        "seconds": round(time.perf_counter() - start, 1),
    }


async def run_single(prompt: str) -> dict:
    meter, start = Meter(), time.perf_counter()
    out = await single_agent.ainvoke(
        {"messages": [HumanMessage(prompt)]}, {"callbacks": [meter], "recursion_limit": 15}
    )
    tools = [c["name"] for m in out["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    return {
        "tools": tools,
        "answer": str(out["messages"][-1].text),
        "calls": meter.calls,
        "tokens": meter.tokens_in + meter.tokens_out,
        "seconds": round(time.perf_counter() - start, 1),
    }


def short(text: str, n: int = 150) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


async def compare() -> list[dict]:
    rows = []
    print("=== Supervisor + researcher + math ===")
    for i, p in enumerate(PROMPTS, 1):
        r = await run_team(p)
        rows.append({"prompt": p, "team": r})
        print(f"\n[{i}] {p}")
        for h in r["hops"]:
            print(f"    supervisor -> {short(h, 120)}")
        print(f"    workers used: {r['workers'] or '-'}")
        print(f"    answer: {short(r['answer'], 220)}")
        print(f"    {r['calls']} LLM calls, {r['tokens']} tokens, {r['seconds']} s")
    print("\n=== Single agent with all 6 tools ===")
    for i, p in enumerate(PROMPTS, 1):
        r = await run_single(p)
        rows[i - 1]["single"] = r
        print(f"\n[{i}] {p}")
        print(f"    tools used: {r['tools'] or '-'}")
        print(f"    answer: {short(r['answer'], 220)}")
        print(f"    {r['calls']} LLM calls, {r['tokens']} tokens, {r['seconds']} s")
    print("\n=== Comparison (totals for the 3 prompts) ===")
    for k in ("team", "single"):
        name = "supervisor + 2 workers" if k == "team" else "single agent"
        calls = sum(r[k]["calls"] for r in rows)
        tokens = sum(r[k]["tokens"] for r in rows)
        secs = sum(r[k]["seconds"] for r in rows)
        print(f"  {name:<24} {calls:>3} LLM calls  {tokens:>6} tokens  {secs:>6.1f} s")
    print("  (time includes the free-tier rate limiter: about 1 call every 5 s)")
    return rows


def main() -> None:
    rows = asyncio.run(compare())
    out = Path("reports/supervisor.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
