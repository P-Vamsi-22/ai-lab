"""Async HTTP client wrapper: a timeout on every call, retries with backoff for temporary errors.

Retried: timeouts, connection errors, 429 and 5xx - waiting at least as long as the server's
Retry-After / retryDelay asks. Not retried: other 4xx (our request is wrong, sending it again
won't help) and a 429 for a DAILY quota (it only resets the next day).
Optional rate limit (requests_per_minute) keeps us under the provider's per-minute quota.
"""

import asyncio
import logging
import random
import re
import time
from types import TracebackType
from typing import Any, Self

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class ClientError(Exception):
    """The request failed for good (after any retries)."""

    def __init__(self, message: str, *, status: int | None = None, attempts: int = 1) -> None:
        super().__init__(message)
        self.status = status
        self.attempts = attempts


class AsyncAPIClient:
    """Thin wrapper around httpx.AsyncClient. Use it as `async with AsyncAPIClient(...) as c:`."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 20.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,  # tests can pass a mock transport
        requests_per_minute: float | None = None,  # None = no limit
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._interval_s = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next_slot = 0.0
        self._slot_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_s),
            headers=headers,
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    def _delay(self, attempt: int) -> float:
        """Exponential backoff with jitter: base, 2*base, 4*base … (+ up to 10 %)."""
        delay = self.backoff_base_s * (2 ** (attempt - 1))
        return delay + random.uniform(0, delay * 0.1)

    async def _wait_for_slot(self) -> None:
        """Rate limiter: start at most `requests_per_minute` requests per minute (shared by all
        concurrent tasks), so we stay under the provider's quota instead of hitting 429s."""
        if not self._interval_s:
            return
        async with self._slot_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._interval_s
        if wait > 0:
            await asyncio.sleep(wait)

    async def request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send a request and return the decoded JSON body."""
        data, _ = await self.request_json_timed(method, path, **kwargs)
        return data

    async def request_json_timed(self, method: str, path: str, **kwargs: Any) -> tuple[Any, float]:
        """Like request_json, plus the server time (ms) of the attempt that succeeded - without
        rate-limit waits, backoff sleeps or failed attempts, so it is the real call latency."""
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            await self._wait_for_slot()
            delay = self._delay(attempt)
            started = time.perf_counter()
            try:
                response = await self._http.request(method, path, **kwargs)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                timed_out = isinstance(exc, httpx.TimeoutException)
                reason = "timeout" if timed_out else "connection error"
                if attempt == attempts:
                    raise ClientError(
                        f"{method} {path} failed: {reason}", attempts=attempt
                    ) from exc
                log.warning("%s %s: %s (attempt %d/%d)", method, path, reason, attempt, attempts)
            else:
                status = response.status_code
                if status == 429 and _is_daily_quota(response.text):
                    # Retrying can't help until the quota resets (next day): stop now.
                    raise ClientError(
                        f"{method} {path} failed: HTTP 429 daily quota exhausted",
                        status=429,
                        attempts=attempt,
                    )
                if status in RETRY_STATUS and attempt < attempts:
                    server_wait = _retry_after_s(response)  # the server says how long to wait
                    if server_wait is not None:
                        delay = max(delay, server_wait + 0.5)
                    log.warning(
                        "%s %s: HTTP %d, retrying in %.1f s (attempt %d/%d)",
                        method,
                        path,
                        status,
                        delay,
                        attempt,
                        attempts,
                    )
                elif response.is_error:
                    raise ClientError(
                        f"{method} {path} failed: HTTP {status}", status=status, attempts=attempt
                    )
                else:
                    try:
                        return response.json(), (time.perf_counter() - started) * 1000
                    except ValueError as exc:
                        raise ClientError(
                            f"{method} {path}: response is not JSON", attempts=attempt
                        ) from exc
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def get_json(self, path: str, **kwargs: Any) -> Any:
        return await self.request_json("GET", path, **kwargs)

    async def post_json(self, path: str, payload: dict[str, Any], **kwargs: Any) -> Any:
        return await self.request_json("POST", path, json=payload, **kwargs)

    async def post_json_timed(
        self, path: str, payload: dict[str, Any], **kwargs: Any
    ) -> tuple[Any, float]:
        return await self.request_json_timed("POST", path, json=payload, **kwargs)


_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _retry_after_s(response: httpx.Response) -> float | None:
    """Seconds to wait, from a Retry-After header or a Google RetryInfo `retryDelay` field."""
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = _RETRY_DELAY.search(response.text)
    return float(match.group(1)) if match else None


def _is_daily_quota(body: str) -> bool:
    """Google quota errors name the quota, e.g. ...RequestsPerDayPerProjectPerModel..."""
    return "PerDay" in body
