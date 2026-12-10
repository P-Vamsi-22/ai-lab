"""Activity: error analysis of the first 10 labelled outputs (and the category counts of all 20).

uv run python activities/day16/error_analysis.py
"""

from collections import Counter

from _common import LABELS, SAMPLES, read_jsonl, short


def main() -> None:
    samples = {s["sample_id"]: s for s in read_jsonl(SAMPLES)}
    labels = read_jsonl(LABELS)
    if not labels:
        raise SystemExit("No labels yet - run activities/day16/label.py")
    print(f"{'#':<4}{'config':<7}{'question':<46}{'label':<6} reason")
    for lab in labels[:10]:
        s = samples[lab["sample_id"]]
        print(
            f"{lab['sample_id']:<4}{s['config']:<7}{short(s['question'], 44):<46}"
            f"{lab['label']:<6} {short(lab['reason'], 60)}"
        )
    for name, subset in (("first 10", labels[:10]), ("all 20", labels)):
        fails = [x for x in subset if x["label"] == "fail"]
        counts = Counter(x["category"] for x in fails)
        print(f"\n{name}: {len(subset) - len(fails)} pass, {len(fails)} fail")
        for cat, n in counts.most_common():
            print(f"   {cat:<28} {n}")
        by_config = Counter(samples[x["sample_id"]]["config"] for x in fails)
        print(f"   fails by bot version: {dict(by_config)}")


if __name__ == "__main__":
    main()
