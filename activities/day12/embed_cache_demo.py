"""Activity 3: embed() batches calls, caches vectors on disk by text hash, prints the dimension.

uv run python activities/day12/embed_cache_demo.py   (run it twice: the 2nd run makes 0 calls)
"""

import asyncio
import time

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.embeddings import EmbeddingCache, build_embed_client, build_embedder

TEXTS = [
    f"Ticket {n}: {t}"
    for n, t in enumerate(
        [
            "VPN disconnects every hour",
            "Outlook asks for my password again",
            "New starter needs a laptop",
            "Printer jams on tray 2",
            "Request access to the finance share",
            "Teams calls have no audio",
            "Expense claim rejected",
            "Wi-Fi is slow on floor 3",
            "Phone lost in a taxi",
            "Install Python on my laptop",
            "Leave request stuck in approval",
            "Monitor flickers",
        ],
        1,
    )
]


async def run(label: str, batch_size: int) -> None:
    settings = get_settings()
    async with build_embed_client(settings) as client:
        emb = build_embedder(settings, client)
        emb.batch_size = batch_size
        start = time.perf_counter()
        vectors = await emb.embed(TEXTS)
        ms = (time.perf_counter() - start) * 1000
        s = emb.stats
        print(
            f"{label}: {len(vectors)} texts -> {s.api_calls} API call(s) "
            f"(batch size {batch_size}), {s.embedded} embedded, {s.cached} from cache, "
            f"{ms:.0f} ms | dimension {len(vectors[0])}"
        )
        emb.cache.close()


def main() -> None:
    settings = get_settings()
    print(f"model {settings.embedding_model} | cache {settings.embedding_cache_path}")
    try:
        asyncio.run(run("call 1", batch_size=5))
        asyncio.run(run("call 2 (same texts)", batch_size=5))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    cache = EmbeddingCache(settings.embedding_cache_path)
    print(f"vectors in the cache file: {len(cache)}")
    cache.close()


if __name__ == "__main__":
    main()
