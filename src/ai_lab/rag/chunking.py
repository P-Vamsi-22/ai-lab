"""Chunking strategies for Day 13 (compared against Day 12's section chunks).

- section:      one chunk per document section, title + section name in front (Day 12, v1)
- fixed500:     plain 500-character windows over the whole document, no overlap
- recursive800: split at paragraphs, then lines, then sentences, then words, and pack the
                pieces into chunks of at most 800 characters with about 100 characters of
                overlap between neighbouring chunks (the "recursive character" splitter idea)

All chunkers keep the same metadata (source, title, section, category, owner, chunk) and the
same id format `<file stem>#<n>`; for fixed/recursive chunks `section` is the section the chunk
starts in.
"""

from collections.abc import Callable
from pathlib import Path

from ai_lab.rag.docs import Chunk, Document, chunk_documents

SEPARATORS = ["\n\n", "\n", ". ", " "]


def document_text(doc: Document) -> tuple[str, list[tuple[int, str]]]:
    """The document as one string (title, then each heading and its text) plus the character
    offset where each section starts."""
    parts, starts, pos = [doc.title], [], len(doc.title)
    for heading, text in doc.sections:
        block = f"{heading}\n{text}"
        pos += 2  # the "\n\n" before the block
        starts.append((pos, heading))
        parts.append(block)
        pos += len(block)
    return "\n\n".join(parts), starts


def _section_at(starts: list[tuple[int, str]], offset: int) -> str:
    current = starts[0][1] if starts else "Overview"
    for pos, heading in starts:
        if pos <= offset:
            current = heading
    return current


def _make(doc: Document, n: int, text: str, section: str) -> Chunk:
    stem = Path(doc.source).stem
    return Chunk(
        id=f"{stem}#{n}",
        text=text,
        metadata={
            "source": doc.source,
            "title": doc.title,
            "section": section,
            "category": doc.meta.get("category", "unknown"),
            "owner": doc.meta.get("owner", "unknown"),
            "chunk": n,
        },
    )


def fixed_chunks(docs: list[Document], size: int = 500) -> list[Chunk]:
    """Cut every `size` characters, wherever that falls (mid-word, mid-sentence)."""
    chunks = []
    for doc in docs:
        text, starts = document_text(doc)
        n = 0
        for start in range(0, len(text), size):
            piece = text[start : start + size].strip()
            if piece:
                n += 1
                chunks.append(_make(doc, n, piece, _section_at(starts, start)))
    return chunks


def _pieces(text: str, start: int, size: int, seps: list[str]) -> list[tuple[int, str]]:
    """Split `text` (beginning at offset `start`) into pieces no longer than `size`, trying the
    coarsest separator first. Separators stay attached to the end of their piece."""
    if len(text) <= size:
        return [(start, text)]
    for i, sep in enumerate(seps):
        if sep in text:
            out, pos = [], start
            parts = text.split(sep)
            for j, part in enumerate(parts):
                piece = part + (sep if j < len(parts) - 1 else "")
                if piece:
                    out.extend(_pieces(piece, pos, size, seps[i + 1 :]))
                pos += len(piece)
            return out
    return [(start + k, text[k : k + size]) for k in range(0, len(text), size)]  # no separator


def _recursive_doc(doc: Document, size: int, overlap: int) -> list[Chunk]:
    text, starts = document_text(doc)
    windows: list[list[tuple[int, str]]] = []
    window: list[tuple[int, str]] = []
    for piece in _pieces(text, 0, size, SEPARATORS):
        if window and sum(len(p) for _, p in window) + len(piece[1]) > size:
            windows.append(window)
            # The next chunk starts with the last ~`overlap` characters of this one (cut at a
            # word boundary), so a fact on the border appears whole in at least one chunk.
            end = window[-1][0] + len(window[-1][1])
            tail = "".join(p for _, p in window)[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            window = [(end - len(tail), tail)] if tail.strip() else []
        window.append(piece)
    if window:
        windows.append(window)
    chunks: list[Chunk] = []
    for w in windows:
        body = "".join(p for _, p in w).strip()
        if body:
            chunks.append(_make(doc, len(chunks) + 1, body, _section_at(starts, w[0][0])))
    return chunks


def recursive_chunks(docs: list[Document], size: int = 800, overlap: int = 100) -> list[Chunk]:
    return [c for doc in docs for c in _recursive_doc(doc, size, overlap)]


CHUNKERS: dict[str, Callable[[list[Document]], list[Chunk]]] = {
    "section": chunk_documents,
    "fixed500": fixed_chunks,
    "recursive800": recursive_chunks,
}
