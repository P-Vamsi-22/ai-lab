"""Day 11 lab: LLM ticket classifier (zero-shot and few-shot, structured output) compared with
the Day 10 ML baseline on the SAME test split - accuracy, macro F1, cost per 1k tickets and
p95 latency.

Run:  uv run python -m ai_lab.priority.llm_eval            (full test set, 2 runs per variant)
      uv run python -m ai_lab.priority.llm_eval --limit 40 --runs 1   (quick check)
Results are cached in reports/llm_eval/calls.jsonl, so a run stopped by a rate limit resumes
where it stopped instead of paying for the same calls again.
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

from ai_lab.client import AsyncAPIClient, ClientError
from ai_lab.config import Settings, get_settings
from ai_lab.pricing import Usage, cost_usd
from ai_lab.priority.data import PRIORITIES, make_tickets
from ai_lab.priority.train import DATA, SEED, build_pipeline
from ai_lab.prompts import ExampleSelector, load_template
from ai_lab.structured import structured_call

OUT = Path("reports/llm_eval")
VARIANTS = {"zero_shot": 0, "few_shot": 6}  # name -> number of examples
TEMPLATE = ("ticket_priority", "v1")
KEY_VERSION = "m2"  # measurement version: older cached rows (latency incl. retry waits) are ignored


class PriorityPrediction(BaseModel):
    priority: Literal["critical", "high", "medium", "low"]


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly the Day 10 split (same data, seed, stratification, test size).
    Without data/tickets.csv in the current folder the same seeded tickets are generated."""
    df = pd.read_csv(DATA) if DATA.exists() else make_tickets(seed=SEED)
    train, test = train_test_split(df, test_size=0.25, stratify=df["priority"], random_state=SEED)
    return train, test


def p95(values: list[float]) -> float:
    return float(np.percentile(values, 95)) if values else float("nan")


def score(y_true: list[str], y_pred: list[str | None]) -> dict:
    pred = [p or "invalid" for p in y_pred]  # an invalid answer counts as wrong
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, labels=PRIORITIES, average="macro", zero_division=0),
        "critical_recall": recall_score(
            y_true, pred, labels=["critical"], average="macro", zero_division=0
        ),
    }


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    # Only answered calls count as done; API failures (from older runs) are tried again.
    return {r["key"]: r for r in rows if r.get("error") in (None, "invalid_output")}


async def classify_all(
    client: AsyncAPIClient,
    model: str,
    test: pd.DataFrame,
    selector: ExampleSelector,
    variants: dict[str, int],
    runs: int,
    cache: dict[str, dict],
    concurrency: int,
) -> list[dict]:
    """Classify every (variant, run, ticket) not already cached. Returns the new rows."""
    template = load_template(*TEMPLATE)
    sem = asyncio.Semaphore(concurrency)
    new_rows: list[dict] = []
    quota_gone = asyncio.Event()  # daily quota hit: stop instead of failing 1,000 more calls

    async def one(variant: str, k: int, run: int, ticket_id: int, text: str) -> None:
        key = f"{KEY_VERSION}|{model}|{template.version}|{variant}|run{run}|{ticket_id}"
        if key in cache:
            return
        messages = template.render(text, selector.select(text, k))
        async with sem:
            if quota_gone.is_set():
                return
            try:
                r = await structured_call(
                    client, model, messages, PriorityPrediction, max_attempts=2, temperature=0
                )
                row = {
                    "pred": r.value.priority if r.valid else None,
                    "attempts": r.attempts,
                    "input_tokens": r.usage.input_tokens,
                    "output_tokens": r.usage.output_tokens,
                    "latency_ms": round(r.latency_ms, 1),
                    "error": None if r.valid else "invalid_output",
                }
            except ClientError as exc:  # API down / rate limited after retries: record, go on
                if "daily quota" in str(exc):
                    quota_gone.set()
                row = {
                    "pred": None,
                    "attempts": exc.attempts,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_ms": None,
                    "error": str(exc)[:120],
                }
        row |= {"key": key, "model": model, "variant": variant, "run": run, "id": int(ticket_id)}
        new_rows.append(row)

    jobs = [
        one(variant, k, run, tid, text)
        for variant, k in variants.items()
        for run in range(1, runs + 1)
        for tid, text in zip(test["id"], test["text"], strict=True)
    ]
    await asyncio.gather(*jobs)
    return new_rows


def summarise(rows: list[dict], test: pd.DataFrame, model: str) -> dict[str, dict]:
    truth = dict(zip(test["id"], test["priority"], strict=True))
    out: dict[str, dict] = {}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        per_run = []
        latencies: list[float] = []
        costs: list[float] = []
        errors = 0
        incomplete = 0
        for run in sorted({r["run"] for r in rows if r["variant"] == variant}):
            rr = sorted(
                (r for r in rows if r["variant"] == variant and r["run"] == run),
                key=lambda r: r["id"],
            )
            if len(rr) < len(truth):  # unfinished run (e.g. daily quota): not scored yet
                incomplete += 1
                continue
            per_run.append(score([truth[r["id"]] for r in rr], [r["pred"] for r in rr]))
            latencies += [r["latency_ms"] for r in rr if r["latency_ms"] is not None]
            costs += [cost_usd(model, Usage(r["input_tokens"], r["output_tokens"])) for r in rr]
            errors += sum(r["error"] is not None for r in rr)
        if not per_run:
            continue
        metric = {k: [m[k] for m in per_run] for k in per_run[0]}
        out[variant] = {
            **{k: statistics.mean(v) for k, v in metric.items()},
            **{f"{k}_std": statistics.pstdev(v) for k, v in metric.items()},
            "runs": len(per_run),
            "cost_per_1k": statistics.mean(costs) * 1000,
            "p50_ms": float(np.percentile(latencies, 50)) if latencies else float("nan"),
            "p95_ms": p95(latencies),
            "errors": errors,
            "calls": len(costs),
            "incomplete_runs": incomplete,
        }
    return out


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Day 10 model on the same split; latency = one ticket at a time, like an API request."""
    pipe = build_pipeline().fit(train["text"], train["priority"])
    latencies = []
    preds = []
    for text in test["text"]:
        t = time.perf_counter()
        preds.append(pipe.predict([text])[0])
        latencies.append((time.perf_counter() - t) * 1000)
    return {
        **score(test["priority"].tolist(), preds),
        "cost_per_1k": 0.0,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": p95(latencies),
        "runs": 1,
    }


def table(results: dict[str, dict]) -> str:
    lines = [
        "| Model | Accuracy | Macro F1 | Critical recall | Cost / 1k tickets | p50 / p95 latency |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in results.items():
        spread = f" ± {m['macro_f1_std']:.3f}" if m.get("runs", 1) > 1 else ""
        lines.append(
            f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f}{spread} | "
            f"{m['critical_recall']:.3f} | ${m['cost_per_1k']:.4f} | "
            f"{m['p50_ms']:.1f} / {m['p95_ms']:.1f} ms |"
        )
    return "\n".join(lines)


async def _call_llm(args, settings, test, selector, variants, cache) -> list[dict]:
    client = AsyncAPIClient(
        settings.llm_base_url,
        timeout_s=settings.request_timeout_s,
        max_retries=5,  # rate limits (429) need patience
        backoff_base_s=2.0,
        headers={"Authorization": f"Bearer {settings.llm_api_key.get_secret_value()}"},
        requests_per_minute=args.rpm or None,
    )
    async with client:
        return await classify_all(
            client, args.model, test, selector, variants, args.runs, cache, args.concurrency
        )


def run(args: argparse.Namespace, settings: Settings) -> dict:
    train, test = load_split()
    if args.limit and args.limit < len(test):  # stratified subset for quick, cheap checks
        test, _ = train_test_split(
            test, train_size=args.limit, stratify=test["priority"], random_state=SEED
        )
    selector = ExampleSelector(train)  # few-shot pool = TRAINING tickets only
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "calls.jsonl"
    cache = load_cache(cache_path)
    variants = {v: VARIANTS[v] for v in args.variants}

    new = asyncio.run(_call_llm(args, settings, test, selector, variants, cache))
    # Cache answered calls only (valid or invalid output). API failures are NOT cached, so the
    # next run tries them again.
    done = [r for r in new if r["error"] in (None, "invalid_output")]
    with cache_path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in done)
    cache |= {r["key"]: r for r in done}
    failed = len(new) - len(done)

    ids = set(test["id"])
    rows = [
        r
        for r in cache.values()
        if r["key"].startswith(f"{KEY_VERSION}|")
        and r["model"] == args.model
        and r["id"] in ids
        and r["variant"] in variants
        and r["run"] <= args.runs
    ]
    llm = summarise(rows, test, args.model)
    results = {"ML baseline (TF-IDF + LogReg)": baseline(train, test)}
    results |= {f"LLM {v.replace('_', '-')} ({args.model})": m for v, m in llm.items()}
    md = table(results)
    expected = len(test) * len(variants) * args.runs
    print(
        f"test tickets: {len(test)} | answered this run: {len(done)} | API failures: {failed}"
        f" | done {len(rows)}/{expected}\n"
    )
    if len(rows) < expected:
        print(
            "NOT COMPLETE - run the same command again later (e.g. tomorrow if the daily quota"
            " is used up); finished calls are cached and won't be repeated."
        )
        print("Only complete runs are scored below.\n")
    print(md)
    for name, m in llm.items():
        print(
            f"{name}: {m['runs']} complete run(s), {m['errors']} invalid of {m['calls']} calls"
            + (
                f", {m['incomplete_runs']} unfinished run(s) left out"
                if m["incomplete_runs"]
                else ""
            )
        )
    (OUT / "comparison.md").write_text(md + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="default: AI_LAB_LLM_MODEL")
    parser.add_argument("--runs", type=int, default=2, help="repeated runs per variant")
    parser.add_argument(
        "--limit", type=int, default=0, help="use a stratified subset of the test set"
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="max requests per minute (default: AI_LAB_REQUESTS_PER_MINUTE)",
    )
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args(argv)
    settings = get_settings()
    args.model = args.model or settings.llm_model
    args.rpm = settings.requests_per_minute if args.rpm is None else args.rpm
    return run(args, settings)


if __name__ == "__main__":
    main()
