"""Activity 3: five fake "LLM calls" (sleep 1-3 s) - sequential loop vs asyncio.gather.

Run:  uv run python activities/async_fake_llm.py
"""

import asyncio
import random
import time

random.seed(9)  # same delays every run, so the comparison is fair
DELAYS = [round(random.uniform(1, 3), 2) for _ in range(5)]


async def fake_llm_call(n: int, delay: float) -> str:
    await asyncio.sleep(delay)  # waiting on the network, not using the CPU
    return f"answer {n} ({delay}s)"


async def sequential() -> list[str]:
    return [await fake_llm_call(n, d) for n, d in enumerate(DELAYS, 1)]


async def concurrent() -> list[str]:
    return await asyncio.gather(*(fake_llm_call(n, d) for n, d in enumerate(DELAYS, 1)))


async def main() -> None:
    print("Delays:", DELAYS, "-> sum", round(sum(DELAYS), 2), "s, max", max(DELAYS), "s")
    for name, run in (("sequential", sequential), ("gather", concurrent)):
        started = time.perf_counter()
        answers = await run()
        print(f"{name:<10} {time.perf_counter() - started:5.2f} s  {answers}")


asyncio.run(main())
