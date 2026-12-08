"""Structured output with retries, and the LLM-vs-baseline evaluation, against the mock server."""

import argparse
import json

from ai_lab.client import AsyncAPIClient
from ai_lab.config import Settings
from ai_lab.priority import llm_eval
from ai_lab.priority.llm_eval import PriorityPrediction
from ai_lab.structured import structured_call

MSGS = [{"role": "user", "content": "Ticket: VPN down for everyone"}]


async def test_valid_json_on_first_try(server):
    server.llm_content = '{"priority": "critical"}'
    async with AsyncAPIClient(server.url) as c:
        r = await structured_call(c, "gemini-3.5-flash-lite", MSGS, PriorityPrediction)
    assert r.valid and r.value.priority == "critical" and r.attempts == 1
    assert server.requests[0]["response_format"]["type"] == "json_schema"


async def test_invalid_output_is_retried_with_the_error(server):
    replies = iter(['{"priority": "urgent"}', '{"priority": "high"}'])
    server.llm_handler = lambda body: next(replies)
    async with AsyncAPIClient(server.url) as c:
        r = await structured_call(c, "gemini-3.5-flash-lite", MSGS, PriorityPrediction)
    assert r.valid and r.value.priority == "high" and r.attempts == 2
    retry_msg = server.requests[1]["messages"][-1]["content"]
    assert "not valid" in retry_msg and "priority" in retry_msg
    assert r.usage.input_tokens > 0  # tokens of both attempts are counted


async def test_gives_up_after_max_attempts(server):
    server.llm_content = "sorry, I can't"
    async with AsyncAPIClient(server.url) as c:
        r = await structured_call(
            c, "gemini-3.5-flash-lite", MSGS, PriorityPrediction, max_attempts=3
        )
    assert not r.valid and r.attempts == 3 and len(r.errors) == 3


def _answer_from_ticket(body: dict) -> str:
    """Fake LLM: reads the ticket between the LAST <ticket> tags and applies simple rules."""
    text = body["messages"][-1]["content"].rsplit("<ticket>", 1)[1].lower()
    if "everyone" in text or "outage" in text or "breach" in text:
        p = "critical"
    elif "how do i" in text or "please" in text or "typo" in text or "feature" in text:
        p = "low"
    elif "team" in text or "deadline" in text or "cannot access" in text:
        p = "high"
    else:
        p = "medium"
    return json.dumps({"priority": p})


def test_evaluation_uses_day10_split_caches_calls_and_reports_cost(server, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    from ai_lab.priority.data import make_tickets

    make_tickets().to_csv(tmp_path / "data/tickets.csv", index=False)
    server.llm_handler = _answer_from_ticket
    settings = Settings(
        llm_api_key="test", llm_base_url=server.url, llm_model="gemini-3.5-flash-lite"
    )
    args = argparse.Namespace(
        model="gemini-3.5-flash-lite",
        runs=2,
        limit=40,
        concurrency=8,
        variants=["zero_shot", "few_shot"],
        rpm=0,
    )

    results = llm_eval.run(args, settings)
    calls_first = len(server.requests)
    assert calls_first == 40 * 2 * 2  # tickets x variants x runs

    few = results["LLM few-shot (gemini-3.5-flash-lite)"]
    assert few["runs"] == 2 and few["errors"] == 0
    assert few["cost_per_1k"] > 0 and few["p95_ms"] >= few["p50_ms"]
    assert 0 <= few["macro_f1"] <= 1
    assert "ML baseline (TF-IDF + LogReg)" in results
    assert (tmp_path / "reports/llm_eval/comparison.md").read_text().startswith("| Model |")

    llm_eval.run(args, settings)  # same args again: everything comes from the cache
    assert len(server.requests) == calls_first


def test_split_is_the_same_as_day_10():
    train, test = llm_eval.load_split()
    assert len(test) == 300 and len(train) == 900
    assert test["priority"].value_counts()["critical"] == 28  # Day 10 test support


def test_cache_ignores_old_api_failures(tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text(
        '{"key": "a", "error": null}\n{"key": "b", "error": "invalid_output"}\n'
        '{"key": "c", "error": "POST /chat/completions failed: HTTP 503"}\n'
    )
    assert set(llm_eval.load_cache(path)) == {"a", "b"}  # "c" will be called again


def test_unfinished_runs_are_not_scored():
    import pandas as pd

    test = pd.DataFrame({"id": [1, 2], "priority": ["low", "high"]})
    row = {
        "variant": "zero_shot",
        "pred": "low",
        "error": None,
        "latency_ms": 10.0,
        "input_tokens": 10,
        "output_tokens": 2,
    }
    rows = [row | {"run": 1, "id": 1}, row | {"run": 1, "id": 2}, row | {"run": 2, "id": 1}]
    out = llm_eval.summarise(rows, test, "gemini-3.5-flash-lite")["zero_shot"]
    assert out["runs"] == 1 and out["incomplete_runs"] == 1 and out["accuracy"] == 0.5
