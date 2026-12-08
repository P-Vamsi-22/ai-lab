"""Activity 1: embed 10 sentences, print the cosine-similarity matrix, find the closest pair.

uv run python activities/day12/similarity_10.py
"""

import numpy as np

from ai_lab.client import ClientError
from ai_lab.embeddings import cosine_matrix, embed

SENTENCES = [
    "I forgot my password and can't log in.",
    "How do I reset my login credentials?",
    "The office printer is out of toner.",
    "The printer on the second floor isn't printing.",
    "I'd like to book two days of annual leave.",
    "Can I take next Friday off as a holiday?",
    "My travel expenses haven't been paid back yet.",
    "When will I be reimbursed for the hotel?",
    "The Wi-Fi in the meeting room keeps dropping.",
    "Our team won the football match on Sunday.",
]


def main() -> None:
    try:
        vectors = embed(SENTENCES)
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    print(f"{len(vectors)} sentences, vector dimension {len(vectors[0])}\n")
    for i, s in enumerate(SENTENCES, 1):
        print(f"S{i:<2} {s}")
    sims = cosine_matrix(vectors)
    n = len(SENTENCES)
    print("\ncosine similarity matrix:")
    print("     " + "".join(f"S{j + 1:<5}" for j in range(n)))
    for i in range(n):
        print(f"S{i + 1:<3} " + "".join(f"{sims[i, j]:<6.2f}" for j in range(n)))
    upper = [(sims[i, j], i, j) for i in range(n) for j in range(i + 1, n)]
    best, low = max(upper), min(upper)
    print(f"\nclosest pair:  S{best[1] + 1} + S{best[2] + 1}  cosine {best[0]:.3f}")
    print(f"   {SENTENCES[best[1]]}\n   {SENTENCES[best[2]]}")
    print(f"least similar: S{low[1] + 1} + S{low[2] + 1}  cosine {low[0]:.3f}")
    off = sims[~np.eye(n, dtype=bool)]
    print(f"all pairs: min {off.min():.3f}  mean {off.mean():.3f}  max {off.max():.3f}")


if __name__ == "__main__":
    main()
