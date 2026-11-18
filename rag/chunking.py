"""Splitting pages into overlapping, sentence-aligned chunks."""

import re
from dataclasses import dataclass

from rag.documents import Page


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def split_into_units(text: str, max_len: int) -> list[str]:
    """Sentences and bullet lines. A sentence is cut only if it alone is longer than max_len."""
    units = []
    for line in text.splitlines():
        for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
            if sentence:
                units.extend(sentence[i:i + max_len] for i in range(0, len(sentence), max_len))
    return units


def overlap_tail(units: list[str], overlap: int, max_len: int) -> list[str]:
    """The last units of a chunk whose total length fits into `overlap` characters.

    If even the last sentence is longer than `overlap`, it is still carried over as long as
    it takes at most half of a chunk: one shared sentence is better than no overlap at all.
    """
    tail: list[str] = []
    length = 0
    for unit in reversed(units):
        if length + len(unit) > overlap:
            break
        tail.insert(0, unit)
        length += len(unit) + 1
    if not tail and units and len(units[-1]) <= max_len // 2:
        tail = [units[-1]]
    return tail


def chunk_page(page: Page, size: int, overlap: int) -> list[Chunk]:
    texts: list[str] = []
    current: list[str] = []
    for unit in split_into_units(page.text, size):
        if current and len("\n".join(current + [unit])) > size:
            texts.append("\n".join(current))
            current = overlap_tail(current, overlap, size)
            if len("\n".join(current + [unit])) > size:
                current = []
        current.append(unit)
    if current:
        texts.append("\n".join(current))
    return [Chunk(page.source, page.page, text) for text in texts]


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Chunks never cross page boundaries, so every citation points to exactly one page."""
    return [chunk for page in pages for chunk in chunk_page(page, size, overlap)]
