"""Mini-Project 1 evaluation (Day 13): RAG v1 vs v2 on 30 labelled queries.

    uv run python -m ai_lab.rag.evaluate            # retrieval for every config + answers v1/v2
    uv run python -m ai_lab.rag.evaluate --no-answers

Relevance: a retrieved chunk is relevant when it comes from the query's source document AND
contains the query's evidence phrase. This works for every chunker, because chunk ids differ
between chunkers but the text does not.

Retrieval metrics (26 answerable queries, top 5): hit rate@1/3/5, MRR@5, precision@5, recall@5.
Answer metrics (all 30, top-4 context like Day 12): correct answers, refusals, citation precision.
Answers are cached in reports/rag_eval/answers.jsonl, so a re-run only calls the LLM for missing
or failed ones.
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from ai_lab.client import ClientError
from ai_lab.config import Settings, get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.llm import build_client
from ai_lab.rag.hybrid import CrossEncoderReranker, Reranker
from ai_lab.rag.pipeline import RagAnswer, RagPipeline
from ai_lab.rag.retrievers import CONFIGS, Retriever, build_retriever
from ai_lab.rag.smoke import grade

QUESTIONS = Path("data/rag_eval_30.json")
OUT = Path("reports/rag_eval")
ANSWER_VERSION = "a1"  # bump when the prompt or answer settings change
RETRIEVAL_CONFIGS = ["v1", "fixed500", "recursive800", "bm25", "hybrid", "rerank", "v2"]
ANSWER_CONFIGS = ["v1", "v2"]
K = 5


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def relevant_ids(item: dict, chunks: dict) -> set[str]:
    if not item.get("answerable", True):
        return set()
    phrase = _norm(item["evidence"])
    sources = set(_sources(item))
    return {
        cid for cid, c in chunks.items() if cid.split("#")[0] in sources and phrase in _norm(c.text)
    }


def _sources(item: dict) -> list[str]:
    """`source` may be one document or a list (when the fact is in more than one)."""
    src = item.get("source") or []
    return [src] if isinstance(src, str) else list(src)


def retrieval_metrics(rankings: list[list[str]], relevant: list[set[str]], k: int = K) -> dict:
    """Hit rate@1/3/k, MRR@k, precision@k and recall@k, averaged over the queries."""
    hit = {1: [], 3: [], k: []}
    rr, prec, rec = [], [], []
    for ranked, rel in zip(rankings, relevant, strict=True):
        top = ranked[:k]
        for n in hit:
            hit[n].append(any(r in rel for r in ranked[:n]))
        first = next((i for i, r in enumerate(top, 1) if r in rel), None)
        rr.append(1 / first if first else 0.0)
        found = sum(r in rel for r in top)
        prec.append(found / k)
        rec.append(found / len(rel) if rel else 0.0)
    mean = statistics.mean
    return {
        "hit@1": round(mean(hit[1]), 3),
        "hit@3": round(mean(hit[3]), 3),
        f"hit@{k}": round(mean(hit[k]), 3),
        f"mrr@{k}": round(mean(rr), 3),
        f"precision@{k}": round(mean(prec), 3),
        f"recall@{k}": round(mean(rec), 3),
    }


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[min(len(s) - 1, round(q * (len(s) - 1)))], 1)


@dataclass
class Shared:
    settings: Settings
    embedder: object
    reranker: Reranker | None


async def eval_retrieval(shared: Shared, name: str, items: list[dict]) -> tuple[dict, list[dict]]:
    config = CONFIGS[name]
    retriever, report = await build_retriever(
        config, shared.embedder, shared.settings.chroma_path, shared.reranker
    )
    answerable = [it for it in items if it.get("answerable", True)]
    rankings, relevant, times, rows = [], [], [], []
    for it in answerable:
        r = await retriever.search(it["question"], k=K)
        ids = [h.id for h in r.hits]
        rel = relevant_ids(it, retriever.chunks)
        rankings.append(ids)
        relevant.append(rel)
        times.append(r.ms)
        rows.append({"config": name, "id": it["id"], "retrieved": ids, "relevant": sorted(rel)})
    metrics = retrieval_metrics(rankings, relevant)
    metrics.update(
        chunks=report.chunks,
        retrieval_p50_ms=_pct(times, 0.5),
        retrieval_p95_ms=_pct(times, 0.95),
    )
    return metrics, rows


def _load_answers() -> dict[str, dict]:
    path = OUT / "answers.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["reason"] != "api_error":
            out[rec["key"]] = rec
    return out


async def eval_answers(
    shared: Shared, llm, name: str, items: list[dict], cache: dict[str, dict]
) -> list[dict]:
    settings = shared.settings
    retriever: Retriever
    retriever, _ = await build_retriever(
        CONFIGS[name], shared.embedder, settings.chroma_path, shared.reranker
    )
    pipe = RagPipeline(
        shared.embedder,
        retriever.store,
        llm,
        settings.llm_model,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
        retriever=retriever,
    )
    records = []
    for it in items:
        key = f"{ANSWER_VERSION}|{name}|{settings.llm_model}|k{settings.rag_top_k}|{it['question']}"
        if key in cache:
            records.append(cache[key])
            continue
        ans: RagAnswer = await pipe.answer(it["question"])
        g = grade(
            {
                "question": it["question"],
                "expected_sources": _sources(it),
                "keywords": it["keywords"],
                "answerable": it.get("answerable", True),
            },
            ans,
        )
        rec = {
            "key": key,
            "config": name,
            "id": it["id"],
            "question": it["question"],
            "answerable": it.get("answerable", True),
            "answer": ans.answer,
            "citations": ans.citations,
            "reason": ans.reason,
            "correct": g.correct,
            "citation_precision": g.citation_precision,
            "note": g.note,
            "input_tokens": ans.usage.input_tokens,
            "output_tokens": ans.usage.output_tokens,
            "llm_ms": round(ans.latency_ms, 1),
            "retrieval_ms": round(ans.retrieval_ms, 1),
            "cost_usd": ans.cost,
        }
        mark = "ok " if g.correct else "BAD"
        print(f"  [{name}] {it['id']:>2} {mark} {ans.reason:<15} {', '.join(ans.citations) or '-'}")
        records.append(rec)
        cache[key] = rec
        with (OUT / "answers.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def answer_summary(records: list[dict]) -> dict:
    ans = [r for r in records if r["answerable"]]
    ref = [r for r in records if not r["answerable"]]
    precisions = [r["citation_precision"] for r in ans if r["citation_precision"] is not None]
    called = [r for r in records if r["llm_ms"]]
    n = len(called) or 1
    cost = sum(r["cost_usd"] for r in records)
    return {
        "correct": sum(r["correct"] for r in records),
        "total": len(records),
        "answerable_correct": sum(r["correct"] for r in ans),
        "answerable": len(ans),
        "refusals_correct": sum(r["correct"] for r in ref),
        "unanswerable": len(ref),
        "citation_precision": round(statistics.mean(precisions), 3) if precisions else 0.0,
        "llm_calls": len(called),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in called) / n),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in called) / n),
        "cost_per_1k_queries": round(cost / len(records) * 1000, 4) if records else 0.0,
        "llm_p50_ms": _pct([r["llm_ms"] for r in called], 0.5),
        "llm_p95_ms": _pct([r["llm_ms"] for r in called], 0.95),
        "retrieval_p50_ms": _pct([r["retrieval_ms"] for r in records], 0.5),
        "retrieval_p95_ms": _pct([r["retrieval_ms"] for r in records], 0.95),
    }


LABELS = {
    "v1": "v1 baseline: section chunks, vector",
    "fixed500": "fixed 500-char chunks, vector",
    "recursive800": "recursive 800/100 chunks, vector",
    "bm25": "BM25 only",
    "hybrid": "hybrid: vector + BM25 (RRF)",
    "rerank": "vector + cross-encoder rerank",
    "v2": "v2: hybrid + cross-encoder rerank",
}


def write_report(retrieval: dict, answers: dict, rerank_load_s: float | None) -> str:
    lines = [
        "# RAG v1 vs v2 - evaluation report",
        "",
        "## Retrieval (26 answerable queries, top 5)",
        "",
        "| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | P@5 | R@5 | p50 / p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in retrieval.items():
        lines.append(
            f"| {LABELS[name]} | {m['chunks']} | {m['hit@1']} | {m['hit@3']} | {m['hit@5']} | "
            f"{m['mrr@5']} | {m['precision@5']} | {m['recall@5']} | "
            f"{m['retrieval_p50_ms']} / {m['retrieval_p95_ms']} |"
        )
    if answers:
        lines += [
            "",
            "## Answers (30 queries: 26 answerable + 4 unanswerable, top-4 context)",
            "",
            "| Config | Correct | Answerable | Refusals | Citation precision | LLM calls | "
            "Avg tokens in/out | Cost / 1k queries | LLM p50 / p95 ms | Retrieval p50 / p95 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, s in answers.items():
            lines.append(
                f"| {LABELS[name]} | {s['correct']}/{s['total']} | {s['answerable_correct']}/"
                f"{s['answerable']} | {s['refusals_correct']}/{s['unanswerable']} | "
                f"{s['citation_precision']} | {s['llm_calls']} | {s['avg_input_tokens']} / "
                f"{s['avg_output_tokens']} | ${s['cost_per_1k_queries']} | {s['llm_p50_ms']} / "
                f"{s['llm_p95_ms']} | {s['retrieval_p50_ms']} / {s['retrieval_p95_ms']} |"
            )
    if rerank_load_s is not None:
        lines += ["", f"Cross-encoder model load (once per process): {rerank_load_s:.1f} s"]
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    (OUT / "results.json").write_text(
        json.dumps({"retrieval": retrieval, "answers": answers}, indent=2), encoding="utf-8"
    )
    return text


async def run(args: argparse.Namespace, items: list[dict]) -> str:
    settings = get_settings()
    needs_rerank = any(CONFIGS[c].needs_reranker for c in args.configs + args.answers)
    reranker, load_s = None, None
    if needs_rerank:
        reranker = CrossEncoderReranker()
        t0 = time.perf_counter()
        reranker.score("warm up", ["load the model once"])
        load_s = time.perf_counter() - t0
    async with build_embed_client(settings) as eclient, build_client(settings) as llm:
        embedder = build_embedder(settings, eclient)
        shared = Shared(settings, embedder, reranker)
        try:
            retrieval, rows = {}, []
            for name in args.configs:
                metrics, r = await eval_retrieval(shared, name, items)
                retrieval[name] = metrics
                rows += r
                print(
                    f"{LABELS[name]:<36} hit@3 {metrics['hit@3']:.3f}  hit@5 {metrics['hit@5']:.3f}"
                    f"  MRR@5 {metrics['mrr@5']:.3f}  ({metrics['chunks']} chunks)"
                )
            (OUT / "retrieval.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            answers = {}
            if args.answers:
                cache = _load_answers()
                for name in args.answers:
                    print(f"\nanswers with {LABELS[name]}:")
                    answers[name] = answer_summary(
                        await eval_answers(shared, llm, name, items, cache)
                    )
        finally:
            embedder.cache.close()
    return write_report(retrieval, answers, load_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG v1 vs v2 evaluation")
    parser.add_argument("--configs", nargs="+", default=RETRIEVAL_CONFIGS, choices=list(CONFIGS))
    parser.add_argument("--answers", nargs="*", default=ANSWER_CONFIGS, choices=list(CONFIGS))
    parser.add_argument("--no-answers", action="store_true", help="retrieval metrics only")
    args = parser.parse_args()
    if args.no_answers:
        args.answers = []
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        report = asyncio.run(run(args, items))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    print("\n" + report)
    print(f"files: {OUT / 'report.md'}, {OUT / 'results.json'}, {OUT / 'answers.jsonl'}")


if __name__ == "__main__":
    main()
