"""Activity: expected vs actual tool-call trajectory for 2 requests to the helpdesk agent,
compared with AgentEvals in strict and unordered mode.

strict    - the same tool calls in the same order (one call per step, as in the reference)
unordered - the same tool calls in any order
Arguments must contain the expected values (args match mode "superset").

    uv run python activities/day16/trajectories.py        (about 6 LLM calls)
"""

import asyncio

from _common import load, resources

from ai_lab.evals.suites import TRAJECTORY, actual_trajectory, reference_trajectory
from ai_lab.evals.systems import build_agent, service_for

TASK_IDS = [2, 9]


def calls_of(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            out.append(f"{c['function']['name']}({c['function']['arguments']})")
    return out


async def main() -> None:
    tasks = {t["id"]: t for t in load("agent_15.json")["items"]}
    async with resources() as (settings, client, _):
        for tid in TASK_IDS:
            t = tasks[tid]
            service = service_for()
            agent = build_agent(client, settings.llm_model, "after", service)
            r = await agent.run(t["input"])
            ref, act = reference_trajectory(t), actual_trajectory(r)
            print(f"\nRequest: {t['input']}")
            print(f"  expected: {' -> '.join(calls_of(ref))}")
            print(f"  actual:   {' -> '.join(calls_of(act)) or '(no tool calls)'}")
            for mode in ("strict", "unordered"):
                score = TRAJECTORY[mode](outputs=act, reference_outputs=ref)["score"]
                print(f"  {mode:<9} match: {'PASS' if score else 'FAIL'}")
            print(f"  steps {r.steps}, final answer: {r.final[:120]}")


if __name__ == "__main__":
    asyncio.run(main())
