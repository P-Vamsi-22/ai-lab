"""Activity + check: run the LLM judge on the labelled outputs and compare it with my labels.

The judge targets one failure category - "the answer does not give the correct, complete fact
from the policy" (missed, wrong or incomplete answers) - with a pass/fail rubric. Agreement is
reported on the first 10 labels (activity) and on all 20 (check), with Cohen's kappa and how
many of my fails the judge catches.

    uv run python activities/day16/judge_calibrate.py       (about 20 LLM calls)
"""

import asyncio
import json

from _common import LABELS, REPORTS, SAMPLES, read_jsonl, resources, short

from ai_lab.evals.judge import calibration
from ai_lab.evals.suites import calibrate_judge


def show(title: str, rows: list[dict]) -> dict:
    valid = [r for r in rows if r["judge"] is not None]
    m = calibration([r["human"] for r in valid], [r["judge"] for r in valid])
    c = m["confusion"]
    agree = c["both_pass"] + c["both_fail"]
    print(f"\n{title}: agreement {agree}/{m['n']} = {m['agreement']:.0%}, kappa {m['kappa']}")
    print(
        f"   both pass {c['both_pass']}, both fail {c['both_fail']}, judge passed my fail "
        f"{c['judge_pass_human_fail']}, judge failed my pass {c['judge_fail_human_pass']}"
    )
    if m["fail_recall"] is not None:
        print(f"   the judge catches {m['fail_recall']:.0%} of my fails")
    return m


async def main() -> None:
    samples = read_jsonl(SAMPLES)
    labels = {x["sample_id"]: x for x in read_jsonl(LABELS)}
    if len(labels) < 20:
        raise SystemExit(f"{len(labels)}/20 labelled - finish activities/day16/label.py first")
    async with resources() as (settings, client, _):
        print(f"Judge: {settings.llm_model}, pass/fail rubric for missed / wrong / incomplete")
        result = await calibrate_judge(
            client, settings.llm_model, samples, labels, log=lambda *_: None
        )
    rows = result["rows"]
    print(f"\n{'#':<4}{'me':<6}{'judge':<6} judge critique")
    for r in rows:
        mark = "" if r["judge"] == r["human"] else "  <-- disagree"
        print(
            f"{r['sample_id']:<4}{'pass' if r['human'] else 'fail':<6}"
            f"{'-' if r['judge'] is None else ('pass' if r['judge'] else 'fail'):<6} "
            f"{short(r['critique'], 80)}{mark}"
        )
    first = show("Activity - first 10 labels", rows[:10])
    full = show("Check - all 20 labels", rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "judge_calibration.json").write_text(
        json.dumps({"first10": first, "all20": full, "rows": rows}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    asyncio.run(main())
