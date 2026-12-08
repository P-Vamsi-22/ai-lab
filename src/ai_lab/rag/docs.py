"""Load Markdown policy documents and split them into chunks with metadata.

One chunk = one section (`## heading` or numbered heading such as "7. Carry-over") of a document;
long sections are split by paragraph. Each chunk gets a stable id `<file stem>#<n>`
(e.g. `leave-policy#7`), which answers cite.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

POLICY_DIR = Path("data/policies")
MAX_CHARS = 1000  # sections longer than this are split at paragraph breaks
# Sections start at a `## Heading` line or a numbered heading line such as "7. Carry-over of
# unused leave" (a short line starting with a number and a dot, not ending with a full stop).
NUMBERED_HEADING = re.compile(r"^\d{1,2}\.\s+\S.{0,78}(?<!\.)$")


@dataclass
class Document:
    source: str  # file name, e.g. annual-leave.md
    title: str
    meta: dict[str, str]
    sections: list[tuple[str, str]]  # (section heading, section text)


@dataclass
class Chunk:
    id: str
    text: str  # what is embedded and shown to the LLM
    metadata: dict[str, str | int] = field(default_factory=dict)


def parse_markdown(source: str, raw: str) -> Document:
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        header, _, body = raw[3:].partition("\n---")
        for line in header.strip().splitlines():
            key, _, value = line.partition(":")
            if value:
                meta[key.strip()] = value.strip()
    title = meta.get("title", Path(source).stem)
    sections: list[tuple[str, str]] = []
    heading, lines = "Overview", []
    has_h1 = False
    for line in body.splitlines():
        if line.startswith("# "):
            title, has_h1 = meta.get("title", line[2:].strip()), True
        elif line.startswith("## ") or NUMBERED_HEADING.match(line):
            text = "\n".join(lines).strip()
            if text and not (heading == "Overview" and not sections and _is_title(text, has_h1)):
                sections.append((heading, text))
            heading, lines = line.removeprefix("## ").strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((heading, "\n".join(lines).strip()))
    return Document(source, title, meta, sections)


def _is_title(text: str, has_h1: bool) -> bool:
    """A single line before the first section in a file without a `# ` title is the document's
    own title line (e.g. 'SAMPLE LEAVE POLICY ...'), not a section."""
    return not has_h1 and "\n" not in text


def load_documents(folder: Path = POLICY_DIR) -> list[Document]:
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no .md files in {folder}")
    return [parse_markdown(f.name, f.read_text(encoding="utf-8")) for f in files]


def _split(text: str, max_chars: int) -> list[str]:
    parts, current = [], ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def chunk_documents(docs: list[Document], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        stem = Path(doc.source).stem
        n = 0
        for section, text in doc.sections:
            for part in _split(text, max_chars):
                n += 1
                chunks.append(
                    Chunk(
                        id=f"{stem}#{n}",
                        # The title and section go into the text too, so the vector knows the topic.
                        text=f"{doc.title} - {section}\n{part}",
                        metadata={
                            "source": doc.source,
                            "title": doc.title,
                            "section": section,
                            "category": doc.meta.get("category", "unknown"),
                            "owner": doc.meta.get("owner", "unknown"),
                            "chunk": n,
                        },
                    )
                )
    return chunks
