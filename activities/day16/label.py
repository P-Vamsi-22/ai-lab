"""Label the 20 bot outputs yourself (the "human labels" that the LLM judge is calibrated on).

For each output you see the question, the bot's answer and the policy sentence that answers it.
Type p (pass) or f (fail); for a fail pick the failure category and add a one-line reason
(Enter keeps the suggested reason). Progress is saved after every label; run it again to
continue, or with --redo to start over.

    uv run python activities/day16/label.py
"""

import json
import sys
import textwrap

from _common import LABELS, SAMPLES, read_jsonl

CATEGORIES = {
    "1": ("missed answer", "said it doesn't know although the policy answers it"),
    "2": ("wrong or incomplete", "a number, limit or condition is wrong or missing"),
    "3": ("unsupported claim", "states something the policy does not say"),
    "4": ("answered the unanswerable", "invented an answer the policies do not cover"),
    "5": ("other", ""),
}


def ask(prompt: str, valid: set[str]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in valid:
            return answer
        print(f"   please type one of: {', '.join(sorted(valid))}")


def main() -> None:
    samples = read_jsonl(SAMPLES)
    if not samples:
        sys.exit("No samples yet - run activities/day16/make_samples.py first")
    if "--redo" in sys.argv and LABELS.exists():
        LABELS.unlink()
    done = {x["sample_id"] for x in read_jsonl(LABELS)}
    todo = [s for s in samples if s["sample_id"] not in done]
    print(f"{len(done)} labelled, {len(todo)} to go. Ctrl+C to stop - progress is kept.\n")
    for s in todo:
        print("=" * 78)
        print(f"{s['sample_id']}  Question: {s['question']}")
        print(textwrap.fill(f"Bot answer: {s['answer']}", 78, subsequent_indent="   "))
        print(textwrap.fill(f"Policy says: {s['reference']}", 78, subsequent_indent="   "))
        label = ask("pass or fail? [p/f] ", {"p", "f"})
        row = {
            "sample_id": s["sample_id"],
            "label": "pass" if label == "p" else "fail",
            "category": None,
            "reason": "correct and complete",
        }
        if label == "f":
            for k, (name, hint) in CATEGORIES.items():
                print(f"   {k}. {name}" + (f" - {hint}" if hint else ""))
            k = ask("category [1-5] ", set(CATEGORIES))
            name, hint = CATEGORIES[k]
            reason = input(f"one-line reason [{hint or name}]: ").strip() or hint or name
            row |= {"category": name, "reason": reason}
        with LABELS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nAll {len(samples)} samples labelled -> {LABELS.name}. Next: error_analysis.py")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nstopped - your labels so far are saved")
