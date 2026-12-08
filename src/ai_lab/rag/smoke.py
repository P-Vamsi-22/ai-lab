"""15-question smoke test for the policy RAG (Day 12 lab).

    uv run python -m ai_lab.rag.smoke [--min-score 0.6] [--k 4]

An answerable question counts as correct when the bot answers, cites at least one chunk of an
expected document, and the answer contains every expected keyword. An unanswerable question is
correct when the bot says it doesn't know. Writes reports/rag/smoke_test.jsonl and .md.
"""

import argparse
import asyncio
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.rag.pipeline import RagAnswer, RagPipeline, open_pipeline

QUESTIONS = Path("data/rag_smoke_test.json")
OUT = Path("reports/rag")
PASS_MARK = 11


@dataclass
class Grade:
    correct: bool
    cited_expected: bool  # at least one citation from an expected document
    citation_precision: float | None  # share of citations from expected documents
    note: str


def _norm(text: str) -> str:
    return text.lower().replace(",", "").replace("₹", "")


def grade(item: dict, ans: RagAnswer) -> Grade:
    if not item.get("answerable", True):
        ok = not ans.found
        return Grade(ok, True, None, "refused as expected" if ok else "answered - should refuse")
    if not ans.found:
        return Grade(False, False, None, f"no answer ({ans.reason})")
    sources = [c.split("#")[0] for c in ans.citations]
    expected = set(item["expected_sources"])
    good = sum(s in expected for s in sources)
    precision = good / len(sources) if sources else 0.0
    missing = [k for k in item["keywords"] if _norm(k) not in _norm(ans.answer)]
    ok = good > 0 and not missing
    note = "ok" if ok else ("wrong source" if not good else f"missing: {', '.join(missing)}")
    return Grade(ok, good > 0, precision, note)


def _p(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


async def run(pipe: RagPipeline, items: list[dict]) -> list[tuple[dict, RagAnswer, Grade]]:
    report = await pipe.ingest()
    print(
        f"ingest: {report.documents} documents -> {report.chunks} chunks "
        f"({report.embedded} embedded now, {report.cached} from cache) | in Chroma: {report.stored}"
    )
    print(f"retrieval: top-{pipe.top_k}, min score {pipe.min_score}\n")
    rows = []
    for item in items:
        ans = await pipe.answer(item["question"])
        g = grade(item, ans)
        rows.append((item, ans, g))
        mark = "PASS" if g.correct else "FAIL"
        cites = ", ".join(ans.citations) or "-"
        score = f"best {ans.best_score:.3f}"
        print(f"[{item['id']:>2}] {mark}  {score}  {ans.reason:<15} cites: {cites}")
        print(f"     Q: {item['question']}")
        print(f"     A: {ans.answer}")
        if ans.error:
            print(f"     error: {ans.error}")
    return rows


def write_reports(rows: list[tuple[dict, RagAnswer, Grade]]) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "smoke_test.jsonl").open("w", encoding="utf-8") as f:
        for item, ans, g in rows:
            rec = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item.get("answerable", True),
                "expected_sources": item["expected_sources"],
                "found": ans.found,
                "reason": ans.reason,
                "answer": ans.answer,
                "citations": ans.citations,
                "best_score": ans.best_score,
                "retrieved": [[h.id, h.score] for h in ans.hits],
                "correct": g.correct,
                "note": g.note,
                "input_tokens": ans.usage.input_tokens,
                "output_tokens": ans.usage.output_tokens,
                "latency_ms": round(ans.latency_ms, 1),
                "cost_usd": ans.cost,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    answerable = [(i, a, g) for i, a, g in rows if i.get("answerable", True)]
    refusals = [(i, a, g) for i, a, g in rows if not i.get("answerable", True)]
    precisions = [
        g.citation_precision for _, _, g in answerable if g.citation_precision is not None
    ]
    lat = [a.latency_ms for _, a, _ in rows if a.latency_ms]
    summary = {
        "correct": sum(g.correct for _, _, g in rows),
        "total": len(rows),
        "answerable_correct": sum(g.correct for _, _, g in answerable),
        "answerable": len(answerable),
        "refusals_correct": sum(g.correct for _, _, g in refusals),
        "unanswerable": len(refusals),
        "cited_expected_doc": sum(g.cited_expected for _, _, g in answerable),
        "citation_precision": round(statistics.mean(precisions), 3) if precisions else 0.0,
        "llm_calls": sum(1 for _, a, _ in rows if a.latency_ms),
        "cost_usd": round(sum(a.cost for _, a, _ in rows), 6),
        "p50_ms": round(_p(lat, 0.5), 1),
        "p95_ms": round(_p(lat, 0.95), 1),
    }
    lines = [
        "| # | Question | Expected | Answer | Citations | Best score | Correct |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item, ans, g in rows:
        exp = ", ".join(item["expected_sources"]) or "not found"
        lines.append(
            f"| {item['id']} | {item['question']} | {exp} | {ans.answer} | "
            f"{', '.join(ans.citations) or '-'} | {ans.best_score:.3f} | "
            f"{'yes' if g.correct else 'no - ' + g.note} |"
        )
    s = summary
    lines += [
        "",
        f"**Score: {s['correct']}/{s['total']}** (pass >= {PASS_MARK}) - answerable "
        f"{s['answerable_correct']}/{s['answerable']}, refusals {s['refusals_correct']}/"
        f"{s['unanswerable']}; citation precision {s['citation_precision']}; "
        f"{s['llm_calls']} LLM calls, ${s['cost_usd']}, p50/p95 {s['p50_ms']}/{s['p95_ms']} ms",
    ]
    (OUT / "smoke_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


async def _main(args: argparse.Namespace, items: list[dict]) -> dict:
    async with open_pipeline(get_settings(), min_score=args.min_score) as pipe:
        if args.k:
            pipe.top_k = args.k
        rows = await run(pipe, items)
    return write_reports(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-score", type=float, default=None, help="retrieval threshold")
    parser.add_argument("--k", type=int, default=None, help="chunks retrieved per question")
    args = parser.parse_args()
    try:
        items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
        s = asyncio.run(_main(args, items))
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    verdict = "PASS" if s["correct"] >= PASS_MARK else "FAIL"
    print(
        f"\nscore: {s['correct']}/{s['total']} ({verdict}, pass >= {PASS_MARK}) | answerable "
        f"{s['answerable_correct']}/{s['answerable']} | refusals {s['refusals_correct']}/"
        f"{s['unanswerable']} | citation precision {s['citation_precision']} | "
        f"{s['llm_calls']} LLM calls ${s['cost_usd']} | p50/p95 {s['p50_ms']}/{s['p95_ms']} ms"
    )
    print(f"log: {OUT / 'smoke_test.jsonl'} | table: {OUT / 'smoke_test.md'}")


if __name__ == "__main__":
    main()
