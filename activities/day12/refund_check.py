"""Activity 2: are 'refund' and 'reimbursement' close in embedding space? Compare with controls.

uv run python activities/day12/refund_check.py
"""

from ai_lab.client import ClientError
from ai_lab.embeddings import cosine, embed

WORDS = ["refund", "reimbursement", "repayment", "invoice", "password", "holiday", "printer"]
PAIRS = [
    ("I want a refund for the hotel I paid for.", "I want reimbursement for the hotel I paid for."),
    ("I want a refund for the hotel I paid for.", "I want to change my password."),
]


def main() -> None:
    try:
        vectors = dict(zip(WORDS, embed(WORDS), strict=True))
        sentence_vecs = embed([s for pair in PAIRS for s in pair])
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    print("cosine similarity with 'refund':")
    for word in sorted(WORDS[1:], key=lambda w: -cosine(vectors["refund"], vectors[w])):
        print(f"  {word:<14} {cosine(vectors['refund'], vectors[word]):.3f}")
    print("\nsentences:")
    for k, (a, b) in enumerate(PAIRS):
        score = cosine(sentence_vecs[2 * k], sentence_vecs[2 * k + 1])
        print(f"  {score:.3f}  '{a}'  vs  '{b}'")


if __name__ == "__main__":
    main()
