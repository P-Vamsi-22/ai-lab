"""Shared setup for the Day 16 activities: real Gemini client (with the eval response cache),
embedder, and the eval datasets."""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from ai_lab.config import get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.evals.cache import CachedClient
from ai_lab.evals.systems import ROOT
from ai_lab.llm import build_client

DATA = ROOT / "data/evals"
SAMPLES = DATA / "rag_samples.jsonl"
LABELS = DATA / "human_labels.jsonl"
REPORTS = ROOT / "reports/evals"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def short(text: str, n: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


@asynccontextmanager
async def resources(rpm: int = 12):
    settings = get_settings().model_copy(update={"requests_per_minute": rpm})
    async with build_client(settings) as raw, build_embed_client(settings) as eclient:
        client = CachedClient(raw, ROOT / ".cache/llm_eval.sqlite")
        embedder = build_embedder(settings, eclient)
        try:
            yield settings, client, embedder
        finally:
            client.close()
            embedder.cache.close()
