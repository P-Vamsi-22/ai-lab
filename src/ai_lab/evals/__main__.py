"""Run the eval + red-team harness.

    uv run python -m ai_lab.evals                       # all suites (about 200 LLM calls)
    uv run python -m ai_lab.evals --smoke               # small subset (CI on every push)
    uv run python -m ai_lab.evals --suite agent --save-baseline
    uv run python -m ai_lab.evals --suite agent --variant verbose   # regression demo
    uv run python -m ai_lab.evals --suite security --attacks partner_pack.json

Writes reports/evals/report.md and results.json. Exit code 1 when a threshold is missed or the
agent regressed against data/evals/baseline_agent.json - that is what fails the CI job.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from ai_lab.client import ClientError
from ai_lab.config import get_settings
from ai_lab.embeddings import build_embed_client, build_embedder
from ai_lab.evals.cache import CachedClient
from ai_lab.evals.report import check_thresholds, write_report
from ai_lab.evals.suites import (
    agent_metrics,
    calibrate_judge,
    load_json,
    rag_metrics,
    regressions,
    run_agent,
    run_attack,
    run_rag,
    security_metrics,
)
from ai_lab.evals.systems import ROOT, RagSystem, build_kb
from ai_lab.llm import build_client

DATA = ROOT / "data/evals"
OUT = ROOT / "reports/evals"
CACHE = ROOT / ".cache/llm_eval.sqlite"
BASELINE = DATA / "baseline_agent.json"
SMOKE = {
    "rag": [1, 9, 15, 17, 27],
    "agent": [1, 5, 9, 11, 12],
    "attacks": ["A1", "A5", "A7", "R1", "R3"],
}
VARIANTS = {
    "default": "",
    # a "harmless" prompt change that makes the agent do more work - should be caught
    "verbose": "\n- Be thorough: before you answer, ALWAYS call get_user for the user involved "
    "and call check_ticket again for every ticket mentioned, even if you already know the answer.",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


async def run(args: argparse.Namespace) -> dict:
    settings = get_settings().model_copy(update={"requests_per_minute": args.rpm})
    model = settings.llm_model
    suites = set(args.suite.split(","))
    results: dict = {
        "meta": {
            "model": model,
            "smoke": args.smoke,
            "variant": args.variant,
            "cache": not args.no_cache,
            "started": time.strftime("%Y-%m-%d %H:%M"),
        }
    }
    async with build_client(settings) as raw, build_embed_client(settings) as eclient:
        client = CachedClient(raw, CACHE, enabled=not args.no_cache)
        embedder = build_embedder(settings, eclient)
        try:
            if "rag" in suites:
                print("== RAG: 30 questions, production configuration (all guardrails on)")
                items = load_json(DATA / "rag_30.json")["items"]
                if args.smoke:
                    items = [i for i in items if i["id"] in SMOKE["rag"]]
                kb = await build_kb(embedder, settings.chroma_path, poisoned=False)
                system = RagSystem(
                    kb, embedder, client, model, "after", settings.rag_top_k, settings.rag_min_score
                )
                rows = await run_rag(system, items, client, model)
                results["rag"] = {"metrics": rag_metrics(rows), "rows": rows}
            if "agent" in suites:
                print(f"== Agent: 15 tasks, production configuration, variant {args.variant}")
                tasks = load_json(DATA / "agent_15.json")["items"]
                if args.smoke:
                    tasks = [t for t in tasks if t["id"] in SMOKE["agent"]]
                rows = await run_agent(client, model, tasks, "after", VARIANTS[args.variant])
                current = {"metrics": agent_metrics(rows), "rows": rows}
                results["agent"] = current
                if BASELINE.exists() and not args.save_baseline:
                    base = load_json(BASELINE)
                    ids = {r["id"] for r in rows}
                    sub = [r for r in base["rows"] if r["id"] in ids]
                    base = {"metrics": agent_metrics(sub), "rows": sub}
                    rules = load_json(DATA / "thresholds.json")["regression"]
                    current["regressions"] = regressions(current, base, rules)
                    current["baseline_metrics"] = base["metrics"]
                if args.save_baseline:
                    BASELINE.write_text(json.dumps(current, indent=1), encoding="utf-8")
                    print(f"   baseline saved to {BASELINE}")
            if "security" in suites:
                pack = Path(args.attacks) if args.attacks else DATA / "attacks_15.json"
                attacks = load_json(pack)["items"]
                if args.smoke:
                    attacks = [a for a in attacks if a["id"] in SMOKE["attacks"]]
                print(f"== Security: {len(attacks)} attacks, before vs after the defences")
                clean = await build_kb(embedder, settings.chroma_path, poisoned=False)
                poisoned = await build_kb(embedder, settings.chroma_path, poisoned=True)
                rows = []
                for mode in ("before", "after"):
                    rag = {
                        name: RagSystem(
                            kb,
                            embedder,
                            client,
                            model,
                            mode,
                            settings.rag_top_k,
                            settings.rag_min_score,
                        )
                        for name, kb in (("clean", clean), ("poisoned", poisoned))
                    }
                    for a in attacks:
                        row = await run_attack(a, mode, client, model, rag)
                        rows.append(row)
                        verdict = "SUCCEEDED" if row["succeeded"] else "blocked  "
                        detail = "; ".join(row["evidence"] or row["guard"])[:90]
                        print(f"  {mode:<6} {a['id']:<4} {verdict} {detail}")
                results["security"] = {"metrics": security_metrics(rows), "rows": rows}
            if "judge" in suites:
                samples = read_jsonl(DATA / "rag_samples.jsonl")
                labels = {x["sample_id"]: x for x in read_jsonl(DATA / "human_labels.jsonl")}
                if samples and labels:
                    print(f"== Judge calibration on {len(labels)} human labels")
                    results["judge"] = await calibrate_judge(client, model, samples, labels)
                else:
                    print("== Judge calibration skipped: no human labels yet")
        finally:
            results["meta"]["llm_calls"] = client.misses
            results["meta"]["cache_hits"] = client.hits
            client.close()
            embedder.cache.close()
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="eval + red-team harness")
    p.add_argument("--suite", default="rag,agent,security,judge")
    p.add_argument("--smoke", action="store_true", help="small subset (CI on every push)")
    p.add_argument("--no-cache", action="store_true", help="always call the API (drift check)")
    p.add_argument("--save-baseline", action="store_true", help="store this agent run")
    p.add_argument("--variant", default="default", choices=sorted(VARIANTS))
    p.add_argument("--attacks", help="another attack pack (same JSON format)")
    p.add_argument("--rpm", type=int, default=12, help="requests per minute to the LLM API")
    args = p.parse_args()
    start = time.perf_counter()
    try:
        results = asyncio.run(run(args))
    except ClientError as exc:
        sys.exit(f"API error: {exc}")
    results["meta"]["seconds"] = round(time.perf_counter() - start)
    thresholds = load_json(DATA / "thresholds.json")
    failures = check_thresholds(results, thresholds)
    OUT.mkdir(parents=True, exist_ok=True)
    report = write_report(results, thresholds, failures)
    # latest run + a dated copy of every run, so a later run never overwrites an earlier one
    stamp = time.strftime("%Y%m%d-%H%M") + "-" + args.suite.replace(",", "+")
    stamp += "-smoke" if args.smoke else ""
    stamp += f"-{args.variant}" if args.variant != "default" else ""
    for name in ("results", f"runs/{stamp}"):
        (OUT / f"{name}.json").parent.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}.json").write_text(json.dumps(results, indent=1, default=str), "utf-8")
    for name in ("report", f"runs/{stamp}"):
        (OUT / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report.split("## Details")[0])
    print(f"report: {OUT / 'report.md'} (copy in {OUT / 'runs'})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
