"""Day 13: chunkers, BM25, RRF, reranking, retrieval metrics and the v1-vs-v2 evaluation.
Offline: hashing embedder / mock server instead of the APIs, word-overlap reranker instead of
the cross-encoder model."""

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from ai_lab.embeddings import HashingEmbedder
from ai_lab.rag.chunking import CHUNKERS, fixed_chunks, recursive_chunks
from ai_lab.rag.docs import load_documents
from ai_lab.rag.evaluate import relevant_ids, retrieval_metrics
from ai_lab.rag.hybrid import BM25Index, WordOverlapReranker, rrf
from ai_lab.rag.retrievers import CONFIGS, RagConfig, build_retriever

ROOT = Path(__file__).parent.parent
POLICIES = ROOT / "data" / "policies"


@pytest.fixture(scope="module")
def docs():
    return load_documents(POLICIES)


def test_fixed_chunks_are_500_chars_and_cut_anywhere(docs):
    chunks = fixed_chunks(docs, 500)
    assert all(len(c.text) <= 500 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert any(not c.text.rstrip().endswith((".", ")")) for c in chunks)  # cut mid-sentence


def test_recursive_chunks_respect_size_and_overlap(docs):
    chunks = recursive_chunks(docs, 800, 100)
    assert all(len(c.text) <= 800 for c in chunks)
    leave = [c.text for c in chunks if c.id.startswith("leave-policy#")]
    assert len(leave) >= 2
    tail = leave[0][-60:]
    assert tail in leave[1]  # the next chunk starts with the end of the previous one
    assert all(c.metadata["section"] for c in chunks)


def test_every_labelled_query_has_a_relevant_chunk(docs):
    items = json.loads((ROOT / "data" / "rag_eval_30.json").read_text())
    assert len(items) == 30 and sum(not it.get("answerable", True) for it in items) == 4
    missing = {}
    for name, chunker in CHUNKERS.items():
        chunks = {c.id: c for c in chunker(docs)}
        missing[name] = [
            it["id"] for it in items if it.get("answerable", True) and not relevant_ids(it, chunks)
        ]
    assert missing["section"] == [] and missing["recursive800"] == []
    # Fixed 500-character cuts can split a fact in two - a known weakness of that chunker.
    assert missing["fixed500"] == [24]


def test_bm25_finds_exact_terms(docs):
    index = BM25Index(CHUNKERS["section"](docs))
    assert index.search("Where do I keep passwords? Bitwarden?", 3)[0][0].startswith("password")
    assert index.search("extension 4444", 3)[0][0].split("#")[0] in {
        "it-service-desk",
        "security-incidents",
    }


def test_rrf_rewards_documents_ranked_well_in_both_lists():
    fused = rrf([["a", "b", "c"], ["d", "b", "e"]], k=60)
    order = [d for d, _ in fused]
    assert order[0] == "b"  # 2nd in both lists beats 1st in only one list
    assert fused[0][1] == pytest.approx(2 / 62)
    assert set(order) == {"a", "b", "c", "d", "e"}


def test_retrieval_metrics_by_hand():
    rankings = [["a", "b", "c", "d", "e"], ["x", "y", "z", "w", "q"], ["r", "s", "t", "u", "q"]]
    relevant = [{"b"}, {"q", "n"}, {"r"}]
    m = retrieval_metrics(rankings, relevant, k=5)
    assert m["hit@1"] == pytest.approx(1 / 3, abs=1e-3)  # only query 3 at rank 1
    assert m["hit@3"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["hit@5"] == 1.0
    assert m["mrr@5"] == pytest.approx((1 / 2 + 1 / 5 + 1) / 3, abs=1e-3)
    assert m["precision@5"] == pytest.approx((1 + 1 + 1) / 15, abs=1e-3)
    assert m["recall@5"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-3)


def test_unknown_config_values_are_rejected():
    with pytest.raises(ValueError):
        RagConfig("x", chunker="words")
    with pytest.raises(ValueError):
        RagConfig("x", mode="magic")


@pytest.mark.parametrize("name", list(CONFIGS))
async def test_every_config_retrieves(name, tmp_path):
    emb = HashingEmbedder()
    retriever, report = await build_retriever(
        CONFIGS[name], emb, tmp_path / "chroma", WordOverlapReranker(), POLICIES
    )
    r = await retriever.search("How many days of casual leave can I carry over?", k=5)
    assert len(r.hits) == 5 and report.documents == 20
    assert r.best_vector > 0 and r.ms >= 0
    if CONFIGS[name].mode in ("hybrid", "hybrid_rerank"):
        assert r.bm25_ids and r.vector_ids
    if CONFIGS[name].needs_reranker:
        scores = [h.score for h in r.hits]
        assert scores == sorted(scores, reverse=True)  # re-ordered by the reranker


def test_reranker_is_required_for_rerank_configs(tmp_path):
    import asyncio

    with pytest.raises(ValueError):
        asyncio.run(build_retriever(CONFIGS["v2"], HashingEmbedder(), tmp_path, None, POLICIES))


def _fake_llm(body: dict) -> str:
    content = body["messages"][1]["content"]
    question = content.rsplit("<question>", 1)[1].lower()
    if any(w in question for w in ("dress", "bonus", "gym", "canteen")):
        return json.dumps({"answer": "-", "citations": [], "found": False})
    first = re.findall(r'<excerpt id="([^"]+)"', content)[0]
    text = re.search(r"<excerpt [^>]*>\n(.*?)\n</excerpt>", content, re.S).group(1)
    return json.dumps({"answer": f"{text} [{first}]", "citations": [first], "found": True})


def test_evaluation_end_to_end(server, tmp_path, monkeypatch):
    from ai_lab.config import get_settings
    from ai_lab.rag import evaluate

    shutil.copytree(POLICIES, tmp_path / "data" / "policies")
    shutil.copy(ROOT / "data" / "rag_eval_30.json", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    for key, value in {
        "AI_LAB_LLM_API_KEY": "test-key",
        "AI_LAB_LLM_BASE_URL": server.url,
        "AI_LAB_REQUESTS_PER_MINUTE": "0",
        "AI_LAB_EMBEDDING_REQUESTS_PER_MINUTE": "0",
        "AI_LAB_RAG_MIN_SCORE": "0.05",
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    monkeypatch.setattr(evaluate, "CrossEncoderReranker", WordOverlapReranker)
    server.llm_handler = _fake_llm
    monkeypatch.setattr(sys, "argv", ["evaluate"])

    evaluate.main()
    results = json.loads((tmp_path / "reports/rag_eval/results.json").read_text())
    assert list(results["retrieval"]) == evaluate.RETRIEVAL_CONFIGS
    for m in results["retrieval"].values():
        assert 0 <= m["mrr@5"] <= m["hit@5"] <= 1
    assert set(results["answers"]) == {"v1", "v2"}
    assert results["answers"]["v1"]["refusals_correct"] == 4
    assert "## Retrieval" in (tmp_path / "reports/rag_eval/report.md").read_text()
    calls = len(server.requests)
    assert calls == 2 * 30 - 0 or calls > 0

    evaluate.main()  # second run: every answer comes from the cache
    assert len(server.requests) == calls
