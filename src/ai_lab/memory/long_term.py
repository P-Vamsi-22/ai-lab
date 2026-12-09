"""Long-term memory: short facts about the user, stored in Chroma and recalled by similarity.

- The agent saves facts with the `remember` tool ("Asha's laptop is a Dell Latitude 7440").
- Before every turn the user's message is embedded and the closest facts (cosine >= min_score)
  are added to the prompt as notes. This works across sessions: a new conversation starts with
  an empty short-term memory but finds the facts again.
- Facts are kept per user, de-duplicated (same text -> same id) and checked: anything that looks
  like a password, key or long number is refused, so secrets never land in the store.
"""

import hashlib
import re
import time
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from ai_lab.agents.tools import Permission, Tool, ToolError

SECRET = re.compile(
    r"(?i)\b(password|passwd|passcode|pin|otp|api[ _-]?key|secret|token|credential)s?\b"
    r"|\b\d{10,}\b"
)


class RememberArgs(BaseModel):
    fact: str = Field(
        min_length=3,
        max_length=200,
        description="One short fact about the user, e.g. 'Asha's laptop is a Dell Latitude 7440'",
    )


class LongTermMemory:
    def __init__(
        self,
        embedder: Any,
        path: str | Path,
        user: str,
        collection: str = "agent-memory",
        min_score: float = 0.55,
    ) -> None:
        self.embedder = embedder
        self.user = user
        self.min_score = min_score
        client = chromadb.PersistentClient(
            path=str(Path(path).resolve()), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.col = client.get_or_create_collection(
            collection, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def _id(self, fact: str) -> str:
        norm = " ".join(fact.lower().split())
        return hashlib.sha256(f"{self.user}|{norm}".encode()).hexdigest()[:16]

    async def save(self, fact: str) -> dict:
        fact = " ".join(fact.split())
        if SECRET.search(fact):
            raise ToolError("not saved: memory never stores passwords, keys or long numbers")
        [vector] = await self.embedder.embed([fact])
        self.col.upsert(
            ids=[self._id(fact)],
            embeddings=[vector],
            documents=[fact],
            metadatas=[{"user": self.user, "saved_at": int(time.time())}],
        )
        return {"saved": fact}

    async def recall(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        if self.col.count() == 0:
            return []
        [vector] = await self.embedder.embed([query])
        res = self.col.query(query_embeddings=[vector], n_results=k, where={"user": self.user})
        docs, dists = res["documents"][0], res["distances"][0]
        hits = [(d, round(1 - dist, 3)) for d, dist in zip(docs, dists, strict=True)]
        return [(d, s) for d, s in hits if s >= self.min_score]

    def facts(self) -> list[str]:
        return self.col.get(where={"user": self.user})["documents"]

    def clear(self) -> None:
        ids = self.col.get(where={"user": self.user}, include=[])["ids"]
        if ids:
            self.col.delete(ids=ids)


def remember_tool(memory: LongTermMemory) -> Tool:
    # READ level (no approval): it only writes short, secret-filtered notes to this user's own
    # memory store, never to company systems.
    return Tool(
        "remember",
        "Save one lasting fact about the user to long-term memory (name, username, department, "
        "device, asset tag, preference). Never passwords or secrets.",
        RememberArgs,
        Permission.READ,
        memory.save,
    )
