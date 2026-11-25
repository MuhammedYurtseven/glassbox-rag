import pytest

from rag.config import Settings
from rag.documents import Page, clean_with_report
from rag.prompts import NOT_FOUND_TEXT, RAG_SYSTEM_PROMPT
from rag.retrieval import Retriever
from rag.service import RagService

from tests.conftest import FakeEmbedder

ANNOUNCEMENT = "The final exam takes place on 14 January in room B-201."


def test_samples_are_loaded_and_marked(service):
    status = service.status()
    assert status["chunks"] > 0
    assert {d["source"] for d in status["documents"]} >= {"week01_transformers.md", "week05_retrieval_augmented_generation.md"}
    assert all(d["sample"] for d in status["documents"])


def test_library_starts_empty_and_asking_explains_what_to_do(settings, chat):
    empty = RagService(settings, Retriever(FakeEmbedder()), chat)
    assert empty.status()["chunks"] == 0
    assert empty.map_points() == []
    with pytest.raises(ValueError, match="Add some documents"):
        next(empty.ask("What is DPO?"))


def test_ask_streams_sources_then_rag_then_plain(service, chat):
    events = list(service.ask("What is self-attention?"))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "embedding" and kinds[-1] == "done"
    assert kinds.index("sources") < kinds.index("rag") < kinds.index("plain")
    sources = next(e for e in events if e["type"] == "sources")
    assert len(sources["hits"]) == 3
    assert set(sources["query_point"]) == {"x", "y"}
    assert "plain_s" in events[-1] and "rag_s" in events[-1]
    # first call is the RAG prompt with numbered sources
    assert chat.calls[0][0]["content"] == RAG_SYSTEM_PROMPT
    assert "[1] (" in chat.calls[0][1]["content"]


def test_ask_without_compare_skips_plain_answer(service, chat):
    kinds = [e["type"] for e in service.ask("What is self-attention?", compare=False)]
    assert "plain" not in kinds
    assert len(chat.calls) == 1


def test_added_text_is_searchable_and_can_be_removed(service):
    before = service.status()["chunks"]
    result = service.add_text("announcement.txt", ANNOUNCEMENT)
    assert result["added"] == [{"source": "announcement.txt", "chunks": 1}]
    doc = next(d for d in result["status"]["documents"] if d["source"] == "announcement.txt")
    assert not doc["sample"]

    sources = next(e for e in service.ask("which room is the final exam in") if e["type"] == "sources")
    assert sources["hits"][0]["source"] == "announcement.txt"

    assert service.remove("announcement.txt")["status"]["chunks"] == before


def test_adding_a_document_twice_replaces_it(service):
    service.add_text("announcement.txt", ANNOUNCEMENT)
    service.add_text("announcement.txt", "The final exam moved to room C-104.")
    docs = [d for d in service.status()["documents"] if d["source"] == "announcement.txt"]
    assert [(d["chunks"], d["pages"], d["sample"]) for d in docs] == [(1, 1, False)]
    assert docs[0]["size"] == len("The final exam moved to room C-104.") and docs[0]["added_at"] > 0


def test_add_files_reports_skipped_files(service, tmp_path):
    good = tmp_path / "lecture.txt"
    good.write_text("Low-rank adaptation fine-tunes small matrices added to the frozen weights.", encoding="utf-8")
    empty = tmp_path / "scan.txt"
    empty.write_text("  ", encoding="utf-8")
    other = tmp_path / "slides.pptx"
    other.write_bytes(b"x")

    result = service.add_files([good, empty, other])
    assert [a["source"] for a in result["added"]] == ["lecture.txt"]
    assert {s["source"] for s in result["skipped"]} == {"scan.txt", "slides.pptx"}


def test_remove_unknown_document_is_an_error(service):
    with pytest.raises(ValueError):
        service.remove("missing.pdf")


def test_clear_empties_the_library(service):
    assert service.clear()["chunks"] == 0
    assert service.map_points() == []


def test_add_text_rejects_empty_text(service):
    with pytest.raises(ValueError, match="no text"):
        service.add_text("empty.txt", "   ")


def test_a_short_note_is_indexed(service):
    """A typed fact can be short; only PDF pages need a minimum amount of text."""
    assert service.add_text("short.txt", "Exam on Monday.")["added"][0]["chunks"] == 1
    assert [c["text"] for c in service.document_chunks("short.txt")["chunks"]] == ["Exam on Monday."]


def test_a_nearly_empty_pdf_page_is_still_dropped():
    pages = [Page("slides.pdf", 1, "12"), Page("slides.pdf", 2, "Attention compares queries with keys and values.")]
    kept, report = clean_with_report(pages)
    assert [p.page for p in kept] == [2] and report.dropped_pages == [("slides.pdf", 1)]


def test_map_points_cover_every_chunk_and_stay_oriented(service):
    before = {(p["source"], p["preview"]): (p["x"], p["y"]) for p in service.map_points()}
    service.add_text("announcement.txt", ANNOUNCEMENT)
    after = service.map_points()
    assert len(after) == service.status()["chunks"]
    # adding one document must not mirror the map: most points keep the sign of their coordinates
    same_side = sum(
        1 for p in after
        if (p["source"], p["preview"]) in before
        and (p["x"] * before[(p["source"], p["preview"])][0] >= 0)
    )
    assert same_side >= 0.8 * len(before)


def test_prompts_answer_in_the_question_language():
    assert NOT_FOUND_TEXT in RAG_SYSTEM_PROMPT
    assert "partially" in RAG_SYSTEM_PROMPT
    assert "same language as the question" in RAG_SYSTEM_PROMPT


def test_samples_flag_is_reported(tmp_path, chat):
    settings = Settings(samples_dir=tmp_path / "missing")
    assert RagService(settings, Retriever(FakeEmbedder()), chat).status()["samples_available"] is False
