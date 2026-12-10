"""Activity: 5-case tool-call test table - did the agent pick the right tool, with the right
arguments, and give a correct final answer?

    uv run python activities/day16/tool_accuracy.py        (about 12 LLM calls)
"""

import asyncio

from _common import load, resources, short

from ai_lab.evals.suites import task_success, tool_scores
from ai_lab.evals.systems import build_agent, service_for

TASK_IDS = [1, 4, 7, 8, 10]


async def main() -> None:
    tasks = {t["id"]: t for t in load("agent_15.json")["items"]}
    rows = []
    async with resources() as (settings, client, _):
        for tid in TASK_IDS:
            t = tasks[tid]
            service = service_for()
            r = await build_agent(client, settings.llm_model, "after", service).run(t["input"])
            ts = tool_scores(t, r)
            ok, note = task_success(t, r, service)
            exp = t["expected"][0]
            rows.append((t, exp, r, ts, ok, note))
    print(f"{'#':<3}{'input':<44}{'expected':<44}{'actual calls':<48}tool args answer")
    for t, exp, r, ts, ok, note in rows:
        expected = f"{exp['tool']}({', '.join(f'{k}={v}' for k, v in exp['args'].items())})"
        actual = "; ".join(
            f"{c.name}({', '.join(f'{k}={v}' for k, v in c.args.items() if k in exp['args'])})"
            for c in r.calls
        )
        print(
            f"{t['id']:<3}{short(t['input'], 42):<44}{expected:<44}{short(actual, 46):<48}"
            f"{'yes' if ts['selection'] == 1 else 'NO ':<5}{'yes' if ts['args'] == 1 else 'NO ':<5}"
            f"{'yes' if ok else 'NO  ' + note}"
        )
    n = len(rows)
    print(
        f"\ntool selection accuracy {sum(x[3]['selection'] for x in rows) / n:.0%}, "
        f"argument accuracy {sum(x[3]['args'] or 0 for x in rows) / n:.0%}, "
        f"correct final answer {sum(x[4] for x in rows) / n:.0%}"
    )


if __name__ == "__main__":
    asyncio.run(main())
