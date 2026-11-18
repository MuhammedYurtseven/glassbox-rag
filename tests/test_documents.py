from rag.documents import (
    Page,
    basic_clean,
    clean_pages,
    join_hyphenated_words,
    line_key,
    normalize_unicode,
    normalize_whitespace,
)


def test_normalize_unicode_expands_ligatures():
    assert normalize_unicode("ﬁne-tuning") == "fine-tuning"


def test_join_hyphenated_words_handles_line_break_and_soft_hyphen():
    assert join_hyphenated_words("trans-\nformer") == "transformer"
    assert join_hyphenated_words("trans­\nformer") == "transformer"


def test_soft_hyphen_inside_a_line_is_a_real_hyphen():
    # some PDF writers store the visible hyphen of "4-bit" as U+00AD
    assert join_hyphenated_words("4­bit NormalFloat") == "4-bit NormalFloat"


def test_join_hyphenated_words_keeps_spaced_dash():
    assert join_hyphenated_words("Week 1 - Transformers") == "Week 1 - Transformers"


def test_normalize_whitespace_collapses_spaces_and_blank_lines():
    assert normalize_whitespace("a   b\n\n\n\nc") == "a b\n\nc"


def test_basic_clean_joins_hyphen_followed_by_trailing_space():
    assert basic_clean("trans- \nformer") == "transformer"


def test_line_key_ignores_page_numbers():
    assert line_key("Page 3 / 20") == line_key("Page 4 / 20")


def test_clean_pages_removes_headers_and_footers_but_keeps_content():
    topics = ["attention", "scaling", "alignment", "diffusion", "retrieval"]
    pages = [
        Page("slides.pdf", n, f"CS 4XX Generative AI\nTopic: {topics[n - 1]}\n\nPage {n} / 5")
        for n in range(1, 6)
    ]
    cleaned = clean_pages(pages, min_chars=1)
    assert [p.text for p in cleaned] == [f"Topic: {t}" for t in topics]


def test_clean_pages_drops_nearly_empty_pages():
    pages = [Page("a.pdf", 1, "This page has enough text to be worth searching."), Page("a.pdf", 2, "  12 ")]
    assert [p.page for p in clean_pages(pages)] == [1]
