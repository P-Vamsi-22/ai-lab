"""Synthetic labelled support tickets (seeded, so the same file is produced every time).

No instructor dataset was provided, so tickets are generated from templates. Four priorities,
imbalanced like a real desk: critical is rare. Some phrases are shared between neighbouring
priorities and ~8 % of labels are flipped to a neighbour (label noise, as when agents disagree),
so the task is not trivially easy.
"""

import random
from pathlib import Path

import pandas as pd

PRIORITIES = ["critical", "high", "medium", "low"]
SHARE = {"critical": 0.10, "high": 0.25, "medium": 0.35, "low": 0.30}

SYSTEMS = [
    "VPN",
    "email",
    "payroll system",
    "laptop",
    "printer",
    "website",
    "database",
    "Wi-Fi",
    "CRM",
    "shared drive",
    "phone line",
    "billing portal",
]

# {s} = the system. A few phrases appear under two neighbouring priorities on purpose (marked
# "shared"): real tickets are ambiguous too, so even a perfect model cannot get them all right.
SYMPTOMS = {
    "critical": [
        "The {s} is down for everyone.",
        "Production outage: nobody can use the {s}.",
        "All users are locked out of the {s}.",
        "Customer payments are failing in the {s}.",
        "Possible security breach on the {s}.",
        "We lost data after the {s} update.",
        "The {s} has been completely down for an hour.",
        "The {s} is not working for anyone in the office.",  # shared with high
    ],
    "high": [
        "The {s} is not working for my whole team.",
        "The {s} is very slow and blocks our deadline today.",
        "I cannot access the {s} since this morning.",
        "Every save in the {s} gives an error.",
        "The {s} is down for our department.",
        "The {s} keeps crashing during client calls.",
        "The {s} is not working for anyone in the office.",  # shared with critical
        "The {s} is not working.",  # shared with medium
    ],
    "medium": [
        "The {s} sometimes shows an error.",
        "The {s} is slow at times.",
        "The {s} fails now and then.",
        "The {s} needs a restart every day.",
        "The {s} gives an intermittent error.",
        "The {s} is not working for me but I have a workaround.",
        "The {s} is not working.",  # shared with high
        "How do I fix the error message in the {s}?",  # shared with low
    ],
    "low": [
        "How do I change the settings of the {s}?",
        "Please create a new account for the {s}.",
        "Please add me to the group for the {s}.",
        "There is a small typo on the {s} page.",
        "Feature request for the {s}.",
        "When possible, update my profile in the {s}.",
        "Can someone show me how to use the {s}?",
        "How do I fix the error message in the {s}?",  # shared with medium
    ],
}
OPENERS = ["Hi team,", "Hello,", "", "Urgent:", "FYI", "Good morning,", "Quick one:", "Help -"]
CLOSERS = ["Thanks.", "", "Please check.", "Regards.", "Asap please.", "No rush.", "Can you help?"]
NEIGHBOURS = {
    "critical": ["high"],
    "high": ["critical", "medium"],
    "medium": ["high", "low"],
    "low": ["medium"],
}


def make_tickets(n: int = 1200, seed: int = 42, noise: float = 0.08) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        priority = rng.choices(PRIORITIES, weights=[SHARE[p] for p in PRIORITIES])[0]
        sentence = rng.choice(SYMPTOMS[priority]).format(s=rng.choice(SYSTEMS))
        text = " ".join(
            part for part in (rng.choice(OPENERS), sentence, rng.choice(CLOSERS)) if part
        )
        label = rng.choice(NEIGHBOURS[priority]) if rng.random() < noise else priority
        rows.append({"id": i + 1, "text": text, "priority": label})
    return pd.DataFrame(rows)


def main() -> None:
    out = Path("data/tickets.csv")
    out.parent.mkdir(exist_ok=True)
    df = make_tickets()
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} tickets")
    print(df["priority"].value_counts().to_string())


if __name__ == "__main__":
    main()
