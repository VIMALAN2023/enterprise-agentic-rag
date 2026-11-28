"""Loading documents and splitting them into retrievable chunks.

Chunking is structure-aware: Markdown is split on headings first so a chunk never mixes two
policy sections, and each chunk carries its section path ("Travel Policy > Hotels") so both
the retriever and the generator see where the text came from.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    id: str  # stable: "<source>#<n>"
    source: str  # file name
    title: str  # document title
    section: str  # heading path inside the document
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def search_text(self) -> str:
        """Text used for embedding and keyword search: context headers + body."""
        return f"{self.title}\n{self.section}\n{self.text}"


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (document title, [(section path, body), ...]) for Markdown-ish text."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return "", [("", text.strip())]

    title = ""
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    for i, match in enumerate(matches):
        level, heading = len(match.group(1)), match.group(2).strip()
        if level == 1 and not title:
            title = heading
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            path = " > ".join(h for lvl, h in stack if lvl > 1 or not title)
            sections.append((path, body))
    return title, sections


def window(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of ~`size` characters, breaking on paragraph or sentence ends."""
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_document(path: Path, size: int, overlap: int) -> list[Chunk]:
    title, sections = split_sections(load_text(path))
    title = title or path.stem.replace("-", " ").title()
    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in window(body, size, overlap):
            chunks.append(
                Chunk(
                    id=f"{path.name}#{len(chunks)}",
                    source=path.name,
                    title=title,
                    section=section,
                    text=piece,
                )
            )
    return chunks


def load_corpus(docs_dir: Path, size: int, overlap: int) -> list[Chunk]:
    files = sorted(p for p in docs_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        raise FileNotFoundError(f"No {sorted(SUPPORTED)} files found in {docs_dir}")
    return [chunk for path in files for chunk in chunk_document(path, size, overlap)]
