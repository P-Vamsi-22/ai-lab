"""Check: embed 20 sentences (5 topics x 4); show each one's nearest neighbour and cosine.

uv run python activities/day12/neighbours_20.py
"""

from ai_lab.client import ClientError
from ai_lab.embeddings import embed, nearest_neighbours

TOPICS = {
    "password": [
        "I forgot my password.",
        "My account is locked after too many sign-in attempts.",
        "How do I set up multi-factor authentication?",
        "The authenticator app stopped sending codes.",
    ],
    "leave": [
        "How many vacation days do I have left?",
        "I want to take annual leave in May.",
        "Can I carry unused holidays into next year?",
        "Who approves my time-off request?",
    ],
    "money": [
        "When will my travel expenses be reimbursed?",
        "I need a refund for a cancelled flight I paid for.",
        "My expense claim was rejected.",
        "How do I claim the cost of a client dinner?",
    ],
    "hardware": [
        "My laptop screen is cracked.",
        "The keyboard on my notebook stopped working.",
        "I need a second monitor for my desk.",
        "My laptop battery drains very fast.",
    ],
    "network": [
        "The Wi-Fi keeps disconnecting.",
        "The VPN won't connect from home.",
        "Internet is very slow in the office.",
        "I can't reach the shared drive over the network.",
    ],
}


def main() -> None:
    labels = [t for t, items in TOPICS.items() for _ in items]
    sentences = [s for items in TOPICS.values() for s in items]
    try:
        vectors = embed(sentences)
    except ClientError as exc:
        raise SystemExit(f"API error: {exc}") from None
    same = 0
    print(f"{'sentence':<55} {'nearest neighbour':<55} cosine  same topic")
    for i, (j, score) in enumerate(nearest_neighbours(vectors)):
        ok = labels[i] == labels[j]
        same += ok
        print(f"{sentences[i]:<55} {sentences[j]:<55} {score:.3f}   {'yes' if ok else 'NO'}")
    print(f"\nnearest neighbour in the same topic: {same}/{len(sentences)}")


if __name__ == "__main__":
    main()
