"""Activity: a ~30-line agent loop by hand - call the model; if it asks for a tool, run it and
append the result; otherwise return. At most 5 steps; prints Thought / Action / Observation.

    uv run python activities/day14/agent_loop.py
"""

import json

from openai import OpenAI

from ai_lab.agents.it_api import MockITService
from ai_lab.agents.tools import it_tools
from ai_lab.config import get_settings

settings = get_settings()
client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key.get_secret_value())
TOOLS = {n: t for n, t in it_tools(MockITService()).items() if t.permission == "read"}
SYSTEM = "You are an IT helpdesk assistant. Before each tool call, say in one sentence why."


# --- core start ---
def run_agent(question: str, max_steps: int = 5) -> str | None:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    schemas = [t.openai_schema() for t in TOOLS.values()]
    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=settings.llm_model, messages=messages, tools=schemas, temperature=0
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))  # keeps Gemini's tool-call metadata
        if not msg.tool_calls:
            print(f"  Final answer: {msg.content}")
            return msg.content
        print(f"  [{step}] Thought: {msg.content or '(none given)'}")
        for call in msg.tool_calls:
            name, args = call.function.name, json.loads(call.function.arguments or "{}")
            print(f"      Action: {name}({args})")
            try:
                result = TOOLS[name].func(**args)
            except Exception as exc:  # tool errors go back to the model as an observation
                result = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"      Observation: {result}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
            )
    print(f"  Stopped: step limit ({max_steps}) reached without a final answer")
    return None


# --- core end ---


if __name__ == "__main__":
    for question, steps in [
        ("Who reported ticket T-1001, and which department are they in?", 5),
        ("What's the status of ticket T-9999?", 5),
        ("Who reported ticket T-1001, and which department are they in?", 1),
    ]:
        print(f"\nQ: {question}   (max {steps} steps)")
        run_agent(question, steps)
