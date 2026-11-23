"""Section headings: detected while reading, carried into chunks and embeddings, and measured."""

import pymupdf
import pytest

from rag.chunking import chunk_pages
from rag.documents import Page, clean_with_report, find_text_headings, read_pdf
from rag.evaluation import EvalCase
from rag.retrieval import Chunk, Retriever, embedding_text
from rag.service import RagService, document_sections

from tests.conftest import FakeEmbedder

BODY = "Body text in the normal font size explains the topic of this section in plain words."


@pytest.fixture
def lecture_pdf(tmp_path):
    """Two pages: big section titles, a small repeated header, normal-size body text."""
    path = tmp_path / "lecture.pdf"
    doc = pymupdf.open()
    for number, (title, body) in enumerate([("1. Attention", BODY), ("2. Diffusion models", BODY)], start=1):
        page = doc.new_page()
        page.insert_text((72, 50), "Generative AI - Week 6", fontsize=8)
        page.insert_text((72, 100), title, fontsize=18)
        for line in range(6):
            page.insert_text((72, 140 + line * 16), f"{body} Line {line} of page {number}.", fontsize=10)
    doc.save(path)
    return path


def test_pdf_headings_are_the_lines_in_a_larger_font(lecture_pdf):
    pages = read_pdf(lecture_pdf)
    assert [p.headings for p in pages] == [("1. Attention",), ("2. Diffusion models",)]


def test_text_headings_are_markdown_titles_and_short_standalone_lines():
    text = "Week 1 - Transformers\n\nAttention lets tokens look at each other.\n\n## Scaled dot product\nIt divides by sqrt(d_k).\n\nA sentence on its own line.\n"
    assert find_text_headings(text) == ("Week 1 - Transformers", "## Scaled dot product")


def test_a_repeated_header_is_not_a_heading():
    pages = [Page("s.pdf", n, f"Course header\nTopic {chr(64 + n)}\nSome text about it here.", ("Course header",)) for n in range(1, 6)]
    kept, report = clean_with_report(pages)
    assert all(p.headings == () for p in kept)
    assert report.removed_lines[0].text == "Course header"


def test_chunks_carry_their_section_across_pages():
    pages = [
        Page("n.md", 1, "# Attention\nAttention compares queries with keys.", ("# Attention",)),
        Page("n.md", 2, "The scores are scaled by the square root of the key size.", ()),
        Page("n.md", 3, "## Diffusion\nDiffusion removes noise step by step.", ("## Diffusion",)),
    ]
    chunks = chunk_pages(pages, 600, 150)
    assert [c.section for c in chunks] == ["Attention", "Attention", "Diffusion"]


def test_a_chunk_spanning_two_sections_names_both():
    page = Page("n.md", 1, "# Lab\n" + "Lab details. " * 10 + "\n# Office hours\n" + "Ask questions here. " * 10,
                ("# Lab", "# Office hours"))
    assert chunk_pages([page], 600, 150)[0].section == "Lab / Office hours"


def test_section_titles_are_embedded_but_not_shown_to_the_model():
    chunk = Chunk("week_6.pdf", 2, "The update is scaled by alpha over r.", "2. LoRA")
    assert embedding_text(chunk) == "week 6\n2. LoRA\nThe update is scaled by alpha over r."
    assert embedding_text(chunk, with_section=False) == "week 6\nThe update is scaled by alpha over r."
    assert chunk.text == "The update is scaled by alpha over r."


def test_document_sections_list_headings_paragraphs_and_list_items():
    page = Page("n.md", 1, "# Lab\nFine-tune a model.\n\n- Groups of three\n- Due Friday\n\n# Office hours\nWednesday 14:00.",
                ("# Lab", "# Office hours"))
    sections = document_sections([page])
    assert [s["title"] for s in sections] == ["Lab", "Office hours"]
    assert [e["kind"] for e in sections[0]["elements"]] == ["heading", "paragraph", "list", "list"]


def test_evaluation_compares_with_the_other_section_title_setting(settings, chat, tmp_path):
    service = RagService(settings, Retriever(FakeEmbedder(), with_sections=True), chat)
    note = tmp_path / "notes.md"
    note.write_text("# Office hours\n\nWednesday 14:00 in room B-214.\n\n# Exam\n\nThursday 10:00 in room B-201.\n", encoding="utf-8")
    service.add_files([note])
    report = service.evaluate([EvalCase("When are the office hours?", "notes.md")])
    assert report["section_titles"] is True
    assert report["results"][0]["comparison_rank"] is not None
    assert report["comparison"]["section_titles"] is False and set(report["comparison"]) >= {"hit_1", "hit_k"}

    off = RagService(settings, Retriever(FakeEmbedder()), chat)  # section titles are off by default
    off.add_files([note])
    assert off.evaluate([EvalCase("When are the office hours?", "notes.md")])["comparison"]["section_titles"] is True

    no_headings = RagService(settings, Retriever(FakeEmbedder()), chat)
    no_headings.add_text("plain.txt", "Office hours are on Wednesday at 14:00 in room B-214, after the lecture.")
    assert no_headings.evaluate([EvalCase("When are the office hours?", "plain.txt")])["comparison"] is None


def test_parsing_and_vector_views_expose_sections(service):
    service.add_text("exam.txt", "Final Exam\n\nThe final exam is on 14 January in room B-201.")
    pages = service.document_pages("exam.txt")
    assert [s["title"] for s in pages["sections"]] == ["Final Exam"]
    chunk = service.document_chunks("exam.txt")["chunks"][0]
    assert chunk["section"] == "Final Exam"
    vector = service.chunk_vector(chunk["position"])
    assert vector["embedded_text"] == "exam\n" + chunk["text"]  # section titles are off by default
