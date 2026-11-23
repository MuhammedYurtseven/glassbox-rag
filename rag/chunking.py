"""Splitting pages into overlapping, sentence-aligned chunks that know their section."""

import re
from collections import Counter
from dataclasses import dataclass

from rag.documents import Page, heading_title


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str
    section: str = ""  # title of the section the chunk belongs to ("" before the first heading)


def split_into_units(text: str, max_len: int, whole_lines: frozenset[str] = frozenset()) -> list[str]:
    """Sentences and bullet lines. A sentence is cut only if it alone is longer than max_len.
    Lines in `whole_lines` (headings such as "1. Why fine-tuning is expensive") are never split."""
    units = []
    for line in text.splitlines():
        line = line.strip()
        if line in whole_lines and len(line) <= max_len:
            units.append(line)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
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


def section_of(units: list[str], sections: list[str]) -> str:
    """The section(s) a chunk's text belongs to. A chunk that spans a heading gets both titles
    ("5. Lab 6 / Office hours"); one carried over by the overlap only gets its title if it is
    more than the overlap, i.e. if the chunk has real text from it."""
    weight: Counter[str] = Counter()
    for unit, section in zip(units, sections):
        weight[section] += len(unit)
    named = [section for section in dict.fromkeys(sections) if section]
    if len(named) > 1:
        # drop a section that only reaches into the chunk through a short overlap at its start
        named = [s for i, s in enumerate(named) if i > 0 or weight[s] > sum(weight.values()) // 4]
    return " / ".join(named)


def chunk_page_with_sections(page: Page, size: int, overlap: int, section: str = "") -> tuple[list[Chunk], str]:
    """Chunks of one page, and the section that is still open at its end (it continues on the next page).

    Consecutive heading lines form one title ("Week 6" + "Efficient Fine-Tuning" -> "Week 6 Efficient Fine-Tuning").
    """
    headings = frozenset(page.headings)
    units, sections = [], []
    previous_was_heading = False
    for unit in split_into_units(page.text, size, headings):
        if unit in headings:
            title = heading_title(unit)
            section = f"{section} {title}" if previous_was_heading else title
            previous_was_heading = True
        else:
            previous_was_heading = False
        units.append(unit)
        sections.append(section)

    chunks: list[Chunk] = []
    current: list[int] = []  # indices into units

    def text_of(indices: list[int]) -> str:
        return "\n".join(units[i] for i in indices)

    def close() -> None:
        chunks.append(Chunk(page.source, page.page, text_of(current), section_of([units[i] for i in current], [sections[i] for i in current])))

    for index in range(len(units)):
        if current and len(text_of(current + [index])) > size:
            close()
            kept = overlap_tail([units[i] for i in current], overlap, size)
            current = current[len(current) - len(kept):] if kept else []
            if len(text_of(current + [index])) > size:
                current = []
        current.append(index)
    if current:
        close()
    return chunks, section


def chunk_page(page: Page, size: int, overlap: int) -> list[Chunk]:
    return chunk_page_with_sections(page, size, overlap)[0]


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Chunks never cross page boundaries, so every citation points to exactly one page.
    Sections do: a section that starts on page 2 continues on page 3 until the next heading."""
    chunks: list[Chunk] = []
    open_section: dict[str, str] = {}
    for page in pages:
        page_chunks, open_section[page.source] = chunk_page_with_sections(
            page, size, overlap, open_section.get(page.source, "")
        )
        chunks.extend(page_chunks)
    return chunks


def shared_overlap(previous: str, current: str) -> int:
    """How many leading characters of `current` repeat the end of `previous` (the overlap tail).

    Only whole lines count, because the overlap carries whole sentences: a shared "." is not overlap.
    """
    for length in range(min(len(previous), len(current)), 0, -1):
        ends_line = length == len(current) or current[length] == "\n"
        starts_line = length == len(previous) or previous[-length - 1] == "\n"
        if ends_line and starts_line and previous.endswith(current[:length]):
            return length
    return 0
