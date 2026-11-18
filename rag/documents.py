"""Reading course notes and cleaning the extracted text."""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

MIN_PAGE_CHARS = 30  # pages with less text (scanned / image-only slides) are dropped


@dataclass(frozen=True)
class Page:
    source: str  # file name, shown to the user as the citation
    page: int    # 1-based page number
    text: str


# ---------------------------------------------------------------- reading

def read_pdf(path: Path) -> list[Page]:
    import pymupdf  # imported lazily so the rest of the module works without it

    with pymupdf.open(path) as doc:
        return [
            Page(path.name, number, pdf_page.get_text("text", sort=True))
            for number, pdf_page in enumerate(doc, start=1)
        ]


def read_text_file(path: Path) -> list[Page]:
    return [Page(path.name, 1, path.read_text(encoding="utf-8"))]


READERS: dict[str, Callable[[Path], list[Page]]] = {
    ".pdf": read_pdf,
    ".txt": read_text_file,
    ".md": read_text_file,
}

SUPPORTED_SUFFIXES = tuple(READERS)


def read_document(path: Path) -> list[Page]:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return reader(path)


def load_folder(folder: Path) -> list[Page]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in READERS)
    return [page for path in files for page in read_document(path)]


# ---------------------------------------------------------------- cleaning

def normalize_unicode(text: str) -> str:
    # NFKC: ligatures ("ﬁ" -> "fi"), non-breaking spaces, decomposed accented letters
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def join_hyphenated_words(text: str) -> str:
    # A soft hyphen (U+00AD) at a line end marks a word broken across lines: join it.
    # Anywhere else it is a visible hyphen that some PDF writers encode as U+00AD ("4­bit"): keep it as "-".
    text = text.replace("­\n", "").replace("­", "-")
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "trans-\nformer" -> "transformer"


def basic_clean(text: str) -> str:
    # whitespace first, so "trans- \nformer" becomes "trans-\nformer" before joining
    return join_hyphenated_words(normalize_whitespace(normalize_unicode(text)))


def line_key(line: str) -> str:
    # "Page 3 / 20" and "Page 4 / 20" count as the same line
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: list[Page], min_ratio: float = 0.5, min_pages: int = 4) -> dict[str, set[str]]:
    """Lines that appear on most pages of the same file are headers/footers, not content."""
    pages_by_source: dict[str, list[Page]] = defaultdict(list)
    for page in pages:
        pages_by_source[page.source].append(page)

    repeated = {}
    for source, doc_pages in pages_by_source.items():
        if len(doc_pages) < min_pages:
            continue
        counts: Counter[str] = Counter()
        for page in doc_pages:
            counts.update({line_key(line) for line in page.text.splitlines() if line.strip()})
        repeated[source] = {key for key, n in counts.items() if n >= min_ratio * len(doc_pages)}
    return repeated


def remove_lines(text: str, keys: set[str]) -> str:
    return normalize_whitespace("\n".join(line for line in text.splitlines() if line_key(line) not in keys))


def clean_pages(pages: list[Page], min_chars: int = MIN_PAGE_CHARS) -> list[Page]:
    basic = [replace(p, text=basic_clean(p.text)) for p in pages]
    repeated = find_repeated_lines(basic)
    cleaned = [replace(p, text=remove_lines(p.text, repeated.get(p.source, set()))) for p in basic]
    return [p for p in cleaned if len(p.text) >= min_chars]
