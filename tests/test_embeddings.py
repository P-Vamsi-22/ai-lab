"""Embedder: batching, disk cache by text hash, order, errors; cosine helpers."""

import json

import httpx
import numpy as np
import pytest

from ai_lab.client import AsyncAPIClient, ClientError
from ai_lab.embeddings import (
    Embedder,
    EmbeddingCache,
    cosine,
    cosine_matrix,
    nearest_neighbours,
)


def fake_api(calls: list[list[str]]):
    """/embeddings stand-in: vector = [len(text), number of 'a's, 1]."""

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        calls.append(texts)
        data = [
            {"index": i, "embedding": [float(len(t)), float(t.count("a")), 1.0]}
            for i, t in enumerate(texts)
        ]
        return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": len(texts)}})

    return httpx.MockTransport(handler)


async def test_batches_requests_and_keeps_order(tmp_path):
    calls: list[list[str]] = []
    texts = ["a", "bb", "ccc", "a", "dddd", "eeeee"]  # "a" twice -> sent once
    async with AsyncAPIClient("http://x", transport=fake_api(calls)) as client:
        emb = Embedder(client, "m", cache=EmbeddingCache(tmp_path / "c.sqlite"), batch_size=2)
        vectors = await emb.embed(texts)
    assert [v[0] for v in vectors] == [1, 2, 3, 1, 4, 5]
    assert [len(c) for c in calls] == [2, 2, 1]  # 5 unique texts in batches of 2
    assert emb.stats.api_calls == 3 and emb.stats.embedded == 5 and emb.stats.input_tokens == 5


async def test_cache_survives_restart_and_avoids_api_calls(tmp_path):
    path = tmp_path / "c.sqlite"
    calls: list[list[str]] = []
    async with AsyncAPIClient("http://x", transport=fake_api(calls)) as client:
        first = Embedder(client, "m", cache=EmbeddingCache(path))
        v1 = await first.embed(["refund", "reimbursement"])
        first.cache.close()
        again = Embedder(client, "m", cache=EmbeddingCache(path))  # new process, same file
        v2 = await again.embed(["reimbursement", "refund"])
        other_model = Embedder(client, "m2", cache=EmbeddingCache(path))
        await other_model.embed(["refund"])  # different model -> different key
    assert v2 == [v1[1], v1[0]]
    assert again.stats.api_calls == 0 and again.stats.cached == 2
    assert len(calls) == 2  # first call + other model only
    assert EmbeddingCache.key("m", "x") != EmbeddingCache.key("m2", "x")


async def test_wrong_number_of_vectors_is_an_error(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    async with AsyncAPIClient("http://x", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ClientError):
            await Embedder(client, "m").embed(["one", "two"])


def test_cosine_helpers():
    vecs = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]
    m = cosine_matrix(vecs)
    assert np.allclose(np.diag(m), 1.0) and np.allclose(m, m.T)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert nearest_neighbours(vecs)[0][0] == 1 and nearest_neighbours(vecs)[2][0] == 1
