from rag.chunking import chunk_page, chunk_pages, split_into_units
from rag.documents import Page, clean_pages, load_folder

from tests.conftest import SAMPLES_DIR

SIZE, OVERLAP = 600, 150


def sample_pages() -> list[Page]:
    return clean_pages(load_folder(SAMPLES_DIR))


def test_chunks_respect_size_limit():
    chunks = chunk_pages(sample_pages(), SIZE, OVERLAP)
    assert chunks
    assert all(0 < len(c.text) <= SIZE for c in chunks)


def test_no_sentence_is_lost():
    for page in sample_pages():
        joined = "\n".join(c.text for c in chunk_page(page, SIZE, OVERLAP))
        for unit in split_into_units(page.text, SIZE):
            assert unit in joined


def test_consecutive_chunks_overlap():
    for page in sample_pages():
        chunks = chunk_page(page, SIZE, OVERLAP)
        for first, second in zip(chunks, chunks[1:]):
            assert set(first.text.splitlines()) & set(second.text.splitlines())


def test_chunks_never_cross_pages():
    pages = [Page("a.pdf", 1, "First page. " * 50), Page("a.pdf", 2, "Second page. " * 50)]
    for chunk in chunk_pages(pages, SIZE, OVERLAP):
        assert ("First" in chunk.text) != ("Second" in chunk.text)


def test_overlong_sentence_is_cut():
    page = Page("a.txt", 1, "x" * 1500)
    assert [len(c.text) for c in chunk_page(page, SIZE, OVERLAP)] == [600, 600, 300]
