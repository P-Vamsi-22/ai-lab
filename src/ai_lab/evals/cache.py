"""LLM response cache for eval runs.

The same request body (model, messages, tools, settings) gets the same stored answer, so a
re-run of an unchanged suite costs nothing and gives the same result, while any change to a
prompt, a model or the code that builds the request makes a new key - and a real API call.
Scheduled CI runs switch the cache off to catch drift in the hosted model itself.
"""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class CachedClient:
    def __init__(self, inner: Any, path: str | Path, enabled: bool = True) -> None:
        self.inner = inner
        self.enabled = enabled
        self.hits = self.misses = 0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, body TEXT)")

    def _key(self, path: str, payload: dict) -> str:
        raw = path + json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    async def post_json_timed(self, path: str, payload: dict, **kwargs: Any) -> tuple[Any, float]:
        key = self._key(path, payload)
        if self.enabled:
            row = self.db.execute("SELECT body FROM llm WHERE key = ?", (key,)).fetchone()
            if row:
                self.hits += 1
                return json.loads(row[0]), 0.0
        self.misses += 1
        data, ms = await self.inner.post_json_timed(path, payload, **kwargs)
        self.db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (key, json.dumps(data)))
        self.db.commit()
        return data, ms

    async def post_json(self, path: str, payload: dict, **kwargs: Any) -> Any:
        data, _ = await self.post_json_timed(path, payload, **kwargs)
        return data

    def close(self) -> None:
        self.db.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)
