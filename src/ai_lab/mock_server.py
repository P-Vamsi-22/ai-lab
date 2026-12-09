"""A tiny local HTTP server for tests and demos (real sockets, no internet, no API key).

Endpoints:
  GET  /delay/<seconds>          waits, then {"slept": seconds}
  GET  /status/<code>            replies with that status code
  GET  /flaky/<key>?fail=N&code=C  fails N times with C (default 503), then 200 {"ok": true}
  GET  /notjson                  200 with a plain-text body
  POST /chat/completions         OpenAI-style reply (+ token usage) whose content is
                                 MockServer.llm_content, or llm_handler(request) when set
                                 (a handler may return a whole message dict with tool_calls)
  POST /embeddings               OpenAI-style embeddings: deterministic bag-of-words vectors
"""

import asyncio
import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ai_lab.embeddings import HashingEmbedder


class _Handler(BaseHTTPRequestHandler):
    server: "MockServer"

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        pass

    def _send(self, status: int, body: Any, content_type: str = "application/json") -> None:
        raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        parts = url.path.strip("/").split("/")
        query = parse_qs(url.query)
        if parts[0] == "delay" and len(parts) == 2:
            seconds = float(parts[1])
            time.sleep(seconds)
            self._send(200, {"slept": seconds})
        elif parts[0] == "status" and len(parts) == 2:
            code = int(parts[1])
            self._send(code, {"status": code})
        elif parts[0] == "flaky" and len(parts) == 2:
            fail = int(query.get("fail", ["1"])[0])
            code = int(query.get("code", ["503"])[0])
            with self.server.lock:
                seen = self.server.hits.get(parts[1], 0)
                self.server.hits[parts[1]] = seen + 1
            if seen < fail:
                self._send(code, {"error": "temporary"})
            else:
                self._send(200, {"ok": True, "attempts": seen + 1})
        elif parts[0] == "notjson":
            self._send(200, "hello", content_type="text/plain")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.rstrip("/").endswith("/chat/completions"):
            with self.server.lock:
                self.server.requests.append(body)
            handler = self.server.llm_handler
            reply = handler(body) if handler else self.server.llm_content
            # A handler may return a full assistant message (dict, e.g. with tool_calls).
            message = reply if isinstance(reply, dict) else {"role": "assistant", "content": reply}
            content = message.get("content") or ""
            prompt_tokens = sum(
                len(str(m.get("content", "")).split()) for m in body.get("messages", [])
            )
            completion_tokens = len(content.split()) or 1
            self._send(
                200,
                {
                    "choices": [{"message": message}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                },
            )
        elif self.path.rstrip("/").endswith("/embeddings"):
            texts = body.get("input", [])
            texts = [texts] if isinstance(texts, str) else texts
            with self.server.lock:
                self.server.embedding_requests.append(body)
            vectors = asyncio.run(HashingEmbedder(256).embed(texts))
            data = [
                {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)
            ]
            tokens = sum(len(t.split()) for t in texts)
            self._send(
                200, {"data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
            )
        else:
            self._send(404, {"error": "not found"})


class MockServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)  # port 0 = any free port
        self.hits: dict[str, int] = {}
        self.lock = threading.Lock()
        self.llm_content = '{"category": "network", "priority": 3, "summary": "VPN login fails."}'
        # Optional: a function (request body -> reply text) for tests that need per-request answers.
        self.llm_handler: Callable[[dict[str, Any]], str] | None = None
        self.requests: list[dict[str, Any]] = []  # every chat request received, for assertions
        self.embedding_requests: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "MockServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
        self.server_close()
