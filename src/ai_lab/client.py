"""Async HTTP client wrapper: a timeout on every call, retries with backoff for temporary errors.

Retried: timeouts, connection errors, 429 and 5xx. Not retried: other 4xx (our request is wrong,
sending it again won't help).
"""

import asyncio
import logging
import random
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
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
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

    async def request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send a request and return the decoded JSON body."""
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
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
                if response.status_code in RETRY_STATUS and attempt < attempts:
                    log.warning(
                        "%s %s: HTTP %d (attempt %d/%d)",
                        method,
                        path,
                        response.status_code,
                        attempt,
                        attempts,
                    )
                elif response.is_error:
                    raise ClientError(
                        f"{method} {path} failed: HTTP {response.status_code}",
                        status=response.status_code,
                        attempts=attempt,
                    )
                else:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise ClientError(
                            f"{method} {path}: response is not JSON", attempts=attempt
                        ) from exc
            await asyncio.sleep(self._delay(attempt))
        raise AssertionError("unreachable")  # pragma: no cover

    async def get_json(self, path: str, **kwargs: Any) -> Any:
        return await self.request_json("GET", path, **kwargs)

    async def post_json(self, path: str, payload: dict[str, Any], **kwargs: Any) -> Any:
        return await self.request_json("POST", path, json=payload, **kwargs)
