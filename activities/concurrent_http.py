"""Check: 3 real HTTP calls (1 s each) with a timeout - sequential vs concurrent.

Uses the local mock server, so no internet or API key is needed.
Run:  uv run python activities/concurrent_http.py
"""

import asyncio
import time

from ai_lab.client import AsyncAPIClient, ClientError
from ai_lab.mock_server import MockServer


async def main(base_url: str) -> None:
    async with AsyncAPIClient(base_url, timeout_s=2.0, max_retries=0) as client:
        started = time.perf_counter()
        for _ in range(3):
            await client.get_json("/delay/1")
        seq = time.perf_counter() - started

        started = time.perf_counter()
        await asyncio.gather(*(client.get_json("/delay/1") for _ in range(3)))
        conc = time.perf_counter() - started
        print(f"3 calls sequential: {seq:.2f} s")
        print(f"3 calls concurrent: {conc:.2f} s  ({seq / conc:.1f}x faster)")

        started = time.perf_counter()
        try:
            await client.get_json("/delay/5")  # slower than the 2 s timeout
        except ClientError as exc:
            print(f"timeout check     : {exc} after {time.perf_counter() - started:.2f} s")


with MockServer() as server:
    asyncio.run(main(server.url))
