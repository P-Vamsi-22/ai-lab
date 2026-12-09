"""Bearer-token check for the HTTP transport (a small ASGI middleware).

Every HTTP request must carry "Authorization: Bearer <token>" with the token from .env
(AI_LAB_MCP_TOKEN). The comparison is constant-time and the token is never logged. This is a
simple shared secret for a local lab server; a multi-user deployment would use the SDK's OAuth
support instead.
"""

import hmac
import json
from typing import Any

MIN_TOKEN_CHARS = 32


def check_token_strength(token: str) -> None:
    if len(token) < MIN_TOKEN_CHARS:
        raise ValueError(
            f"AI_LAB_MCP_TOKEN must be at least {MIN_TOKEN_CHARS} characters - create one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )


class BearerTokenMiddleware:
    def __init__(self, app: Any, token: str) -> None:
        check_token_strength(token)
        self.app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":  # lifespan events pass through
            await self.app(scope, receive, send)
            return
        given = dict(scope.get("headers") or []).get(b"authorization", b"")
        if hmac.compare_digest(given, self._expected):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"error": "unauthorized: send Authorization: Bearer <token>"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b"Bearer"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
