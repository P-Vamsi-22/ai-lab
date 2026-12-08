import asyncio
import time

import httpx
import pytest

from ai_lab.client import AsyncAPIClient, ClientError


def client(server, **kw):
    kw.setdefault("timeout_s", 2.0)
    kw.setdefault("backoff_base_s", 0.01)
    return AsyncAPIClient(server.url, **kw)


async def test_returns_json(server):
    async with client(server) as c:
        assert await c.get_json("/delay/0") == {"slept": 0.0}


async def test_retries_temporary_errors_then_succeeds(server):
    async with client(server, max_retries=3) as c:
        body = await c.get_json("/flaky/a?fail=2&code=503")
    assert body == {"ok": True, "attempts": 3}


async def test_retries_rate_limit_429(server):
    async with client(server, max_retries=1) as c:
        assert (await c.get_json("/flaky/b?fail=1&code=429"))["ok"] is True


async def test_gives_up_after_max_retries(server):
    async with client(server, max_retries=2) as c:
        with pytest.raises(ClientError) as exc:
            await c.get_json("/status/503")
    assert exc.value.status == 503 and exc.value.attempts == 3


async def test_does_not_retry_client_errors(server):
    async with client(server, max_retries=3) as c:
        with pytest.raises(ClientError) as exc:
            await c.get_json("/status/404")
    assert exc.value.status == 404 and exc.value.attempts == 1


async def test_timeout_is_enforced_and_retried(server):
    started = time.perf_counter()
    async with client(server, timeout_s=0.2, max_retries=1) as c:
        with pytest.raises(ClientError, match="timeout") as exc:
            await c.get_json("/delay/2")
    assert exc.value.attempts == 2
    assert time.perf_counter() - started < 1.5  # did not wait the full 2 s per try


async def test_connection_error_is_reported():
    # Simulated refused connection (a closed port behaves differently on Windows and Linux).
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(refuse)
    async with AsyncAPIClient(
        "http://api.test", max_retries=1, backoff_base_s=0.01, transport=transport
    ) as c:
        with pytest.raises(ClientError, match="connection error") as exc:
            await c.get_json("/")
    assert exc.value.attempts == 2


async def test_non_json_body_is_an_error(server):
    async with client(server) as c:
        with pytest.raises(ClientError, match="not JSON"):
            await c.get_json("/notjson")


async def test_three_concurrent_calls_beat_sequential(server):
    async with client(server, max_retries=0) as c:
        started = time.perf_counter()
        for _ in range(3):
            await c.get_json("/delay/0.3")
        sequential = time.perf_counter() - started

        started = time.perf_counter()
        await asyncio.gather(*(c.get_json("/delay/0.3") for _ in range(3)))
        concurrent = time.perf_counter() - started
    assert concurrent < sequential / 2


def _transport(responses):
    """httpx mock transport that returns the given responses in order and records call times."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(time.perf_counter())
        return responses[min(len(calls), len(responses)) - 1]

    return httpx.MockTransport(handler), calls


async def test_waits_as_long_as_the_server_asks_on_429():
    body = '[{"error": {"code": 429, "details": [{"retryDelay": "0.4s"}]}}]'
    transport, calls = _transport([httpx.Response(429, text=body), httpx.Response(200, json={})])
    async with AsyncAPIClient("http://api.test", backoff_base_s=0.01, transport=transport) as c:
        await c.get_json("/")
    assert calls[1] - calls[0] >= 0.4  # waited retryDelay, not the 0.01 s backoff


async def test_daily_quota_429_is_not_retried():
    body = '{"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel"}}'
    transport, calls = _transport([httpx.Response(429, text=body)])
    async with AsyncAPIClient("http://api.test", max_retries=5, transport=transport) as c:
        with pytest.raises(ClientError, match="daily quota"):
            await c.get_json("/")
    assert len(calls) == 1


async def test_rate_limit_spaces_requests():
    transport, calls = _transport([httpx.Response(200, json={})])
    async with AsyncAPIClient("http://api.test", transport=transport, requests_per_minute=300) as c:
        await asyncio.gather(*(c.get_json("/") for _ in range(4)))  # 300/min = one per 0.2 s
    gaps = [b - a for a, b in zip(calls, calls[1:], strict=False)]
    assert min(gaps) >= 0.18


async def test_timed_latency_excludes_retry_waits():
    transport, _ = _transport([httpx.Response(503), httpx.Response(200, json={"ok": 1})])
    async with AsyncAPIClient("http://api.test", backoff_base_s=0.3, transport=transport) as c:
        started = time.perf_counter()
        data, latency_ms = await c.post_json_timed("/", {})
        wall_ms = (time.perf_counter() - started) * 1000
    assert data == {"ok": 1}
    assert wall_ms >= 300 and latency_ms < 100  # the 0.3 s backoff is not counted as latency
