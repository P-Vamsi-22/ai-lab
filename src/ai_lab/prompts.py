"""Prompt templates kept in versioned files (prompts/<name>/<version>.toml) and dynamic
few-shot example selection (Day 11)."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    system: str
    user: str
    examples_header: str
    example: str

    def render(self, ticket: str, examples: list[tuple[str, str]] | None = None) -> list[dict]:
        """Build chat messages. Ticket text is XML-escaped so it can't break out of its tags."""
        block = ""
        if examples:
            items = "\n".join(
                self.example.format(ticket=escape(t), priority=p) for t, p in examples
            )
            block = self.examples_header.format(items=items)
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.format(examples=block, ticket=escape(ticket))},
        ]


def load_template(name: str, version: str, prompts_dir: Path = PROMPTS_DIR) -> PromptTemplate:
    data = tomllib.loads((prompts_dir / name / f"{version}.toml").read_text(encoding="utf-8"))
    if data["version"] != version or data["name"] != name:
        raise ValueError(f"{name}/{version}.toml says {data['name']}/{data['version']}")
    return PromptTemplate(
        name=data["name"],
        version=data["version"],
        system=data["system"],
        user=data["user"],
        examples_header=data["examples_header"],
        example=data["example"],
    )


class ExampleSelector:
    """Pick the k labelled examples most similar to a new ticket (TF-IDF cosine), making sure
    every label appears at least once so the model sees all classes. The pool must be TRAINING
    data only - never the tickets being evaluated."""

    def __init__(self, pool: pd.DataFrame, text_col: str = "text", label_col: str = "priority"):
        self.texts = pool[text_col].tolist()
        self.labels = pool[label_col].tolist()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2)).fit(self.texts)
        self.matrix = self.vectorizer.transform(self.texts)

    def select(self, ticket: str, k: int) -> list[tuple[str, str]]:
        if k <= 0:
            return []
        scores = cosine_similarity(self.vectorizer.transform([ticket]), self.matrix)[0]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))  # stable tie-break
        chosen: list[int] = []
        for label in dict.fromkeys(self.labels):  # best match of each label first
            best = next(i for i in order if self.labels[i] == label)
            chosen.append(best)
        for i in order:  # then fill with the most similar remaining examples
            if len(chosen) >= k:
                break
            if i not in chosen:
                chosen.append(i)
        chosen = sorted(chosen[:k], key=lambda i: -scores[i])
        return [(self.texts[i], self.labels[i]) for i in chosen]
