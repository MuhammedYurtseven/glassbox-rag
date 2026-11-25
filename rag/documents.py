"""Reading course notes and cleaning the extracted text."""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

MIN_PAGE_CHARS = 30  # PDF pages with less text (scanned / image-only slides) are dropped


HEADING_SIZE_RATIO = 1.12  # a PDF line this much larger than the body text is a heading
MAX_HEADING_CHARS = 90


@dataclass(frozen=True)
class Page:
    source: str  # file name, shown to the user as the citation
    page: int    # 1-based page number
    text: str
    headings: tuple[str, ...] = ()  # lines of `text` that are section headings, in reading order


# ---------------------------------------------------------------- reading

def looks_like_heading_text(line: str) -> bool:
    line = line.strip()
    return 2 < len(line) <= MAX_HEADING_CHARS and any(c.isalpha() for c in line)


def read_pdf(path: Path) -> list[Page]:
    """Text of every page, plus its headings: lines set in a larger font than the body text.

    The body size is the font size that covers the most characters in the document, so the rule
    adapts to each PDF (slides use bigger fonts than lecture notes, but titles are bigger still).
    """
    import pymupdf  # imported lazily so the rest of the module works without it

    # Opened from bytes: on Windows a PDF that fails to open would otherwise stay locked until garbage collection
    with pymupdf.open(stream=path.read_bytes(), filetype="pdf") as doc:
        texts = [pdf_page.get_text("text", sort=True) for pdf_page in doc]
        lines_per_page: list[list[tuple[float, str]]] = []
        chars_per_size: Counter[float] = Counter()
        for pdf_page in doc:
            lines = []
            for block in pdf_page.get_text("dict", sort=True)["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    size = round(max(s["size"] for s in spans), 1)
                    chars_per_size[size] += len(text)
                    lines.append((size, text))
            lines_per_page.append(lines)

    body_size = chars_per_size.most_common(1)[0][0] if chars_per_size else 0
    pages = []
    for number, (text, lines) in enumerate(zip(texts, lines_per_page), start=1):
        headings = tuple(
            line for size, line in lines
            if body_size and size >= body_size * HEADING_SIZE_RATIO and looks_like_heading_text(line)
        )
        pages.append(Page(path.name, number, text, headings))
    return pages


def find_text_headings(text: str) -> tuple[str, ...]:
    """Headings of a plain-text or Markdown note: "# Title" lines, and short stand-alone lines
    (a blank line or the start of the file before them, a blank line after, no closing punctuation)."""
    lines = text.splitlines()
    headings = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"#{1,6}\s+\S", stripped):
            headings.append(stripped)
            continue
        before_blank = i == 0 or not lines[i - 1].strip()
        after_blank = i + 1 < len(lines) and not lines[i + 1].strip()
        if (before_blank and after_blank and looks_like_heading_text(stripped)
                and len(stripped) <= 70 and not stripped.endswith((".", ",", ";", ":", "?", "!"))):
            headings.append(stripped)
    return tuple(headings)


def read_text_file(path: Path) -> list[Page]:
    text = path.read_text(encoding="utf-8")
    return [Page(path.name, 1, text, find_text_headings(text))]


def heading_title(line: str) -> str:
    """The heading as shown to people: Markdown "#" marks removed."""
    return line.lstrip("#").strip()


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


@dataclass(frozen=True)
class RemovedLine:
    text: str   # how the line first appeared, e.g. "Generative AI · Week 6 · Page 3"
    key: str    # the normalised form that was matched, e.g. "generative ai · week # · page #"
    pages: int  # on how many pages it appeared


@dataclass(frozen=True)
class CleaningReport:
    """What cleaning changed, so the UI can show the parsing step instead of only its result."""

    removed_lines: list[RemovedLine]
    dropped_pages: list[tuple[str, int]]  # (source, page) left with too little text


def clean_with_report(pages: list[Page], min_chars: int = MIN_PAGE_CHARS) -> tuple[list[Page], CleaningReport]:
    basic = [replace(p, text=basic_clean(p.text)) for p in pages]
    repeated = find_repeated_lines(basic)
    cleaned = [
        clean_headings(replace(p, text=remove_lines(p.text, repeated.get(p.source, set()))), repeated.get(p.source, set()))
        for p in basic
    ]
    kept = [p for p in cleaned if not is_too_short(p, min_chars)]

    first_seen: dict[tuple[str, str], str] = {}
    page_counts: Counter[tuple[str, str]] = Counter()
    for page in basic:
        keys = repeated.get(page.source, set())
        seen_here = set()
        for line in page.text.splitlines():
            key = line_key(line)
            if key in keys and key not in seen_here:
                seen_here.add(key)
                first_seen.setdefault((page.source, key), line.strip())
                page_counts[(page.source, key)] += 1
    report = CleaningReport(
        removed_lines=[RemovedLine(text, key, page_counts[(source, key)]) for (source, key), text in first_seen.items()],
        dropped_pages=[(p.source, p.page) for p in cleaned if is_too_short(p, min_chars)],
    )
    return kept, report


def is_too_short(page: Page, min_chars: int) -> bool:
    """A PDF page with almost no text is an image-only or scanned slide. A short text or Markdown note
    is what someone wrote on purpose ("Argentina won the 2022 World Cup."), so it only has to be non-empty."""
    if page.source.lower().endswith(".pdf"):
        return len(page.text) < min_chars
    return not page.text.strip()


def clean_headings(page: Page, removed_keys: set[str]) -> Page:
    """Cleans the headings like the text, so each one is still exactly a line of the cleaned page.
    A repeated slide header is not a heading: it was removed from the text."""
    lines = {line.strip() for line in page.text.splitlines()}
    headings: list[str] = []
    for heading in page.headings:
        line = basic_clean(heading)
        if line and line in lines and line_key(line) not in removed_keys and line not in headings:
            headings.append(line)
    return replace(page, headings=tuple(headings))


def clean_pages(pages: list[Page], min_chars: int = MIN_PAGE_CHARS) -> list[Page]:
    return clean_with_report(pages, min_chars)[0]
