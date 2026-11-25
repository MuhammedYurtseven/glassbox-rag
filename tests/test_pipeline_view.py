"""The data behind the Pipeline page: parsing report, chunks, vectors and the retrieval evaluation."""

import json

import pytest
from fastapi.testclient import TestClient

import server
from rag.chunking import shared_overlap
from rag.documents import Page, clean_with_report
from rag.evaluation import EvalCase, SAMPLE_CASES
from rag.retrieval import Retriever
from rag.service import RagService

from tests.conftest import FakeEmbedder, FakeReranker

LONG_NOTE = " ".join(
    f"Sentence number {i} explains a separate detail about retrieval augmented generation." for i in range(30)
)


def slide(number: int, body: str) -> Page:
    return Page("slides.pdf", number, f"Generative AI · Week 6\n{body}\nPage {number} / 5")


# ---------------------------------------------------------------- parsing report

def test_cleaning_report_lists_removed_headers_and_dropped_pages():
    topics = ["Attention lets every token look at the others.", "Scaling laws relate compute and data.",
              "RLHF trains a reward model from preferences.", "Diffusion models remove noise step by step."]
    pages = [slide(n, topic) for n, topic in enumerate(topics, start=1)]
    pages.append(slide(5, "Short"))
    kept, report = clean_with_report(pages)

    assert [p.page for p in kept] == [1, 2, 3, 4]
    assert report.dropped_pages == [("slides.pdf", 5)]
    removed = {line.text: line.pages for line in report.removed_lines}
    assert removed == {"Generative AI · Week 6": 5, "Page 1 / 5": 5}  # first appearance, counted on every page
    assert all("Week 6" not in p.text for p in kept)


def test_short_documents_keep_every_line():
    kept, report = clean_with_report([Page("note.txt", 1, "A single page note that is long enough.")])
    assert report.removed_lines == [] and report.dropped_pages == []
    assert kept[0].text == "A single page note that is long enough."


# ---------------------------------------------------------------- chunk overlap

def test_shared_overlap_counts_whole_repeated_lines_only():
    assert shared_overlap("First sentence.\nSecond sentence.", "Second sentence.\nThird sentence.") == len("Second sentence.")
    assert shared_overlap("Ends with a dot.", ".\nNew text") == 0  # a shared "." is not overlap
    assert shared_overlap("Nothing in common.", "Completely different.") == 0


# ---------------------------------------------------------------- service read models

def test_document_pages_show_raw_and_clean_text(service):
    service.add_text("exam.txt", "  The   final exam   is on 14 January in room B-201.  ")
    pages = service.document_pages("exam.txt")
    assert pages["pages"][0]["raw"].startswith("  The   final")
    assert pages["pages"][0]["clean"] == "The final exam is on 14 January in room B-201."
    assert pages["pages"][0]["kept"] is True and pages["pages"][0]["chunks"] == 1
    assert pages["raw_chars"] > pages["clean_chars"]


def test_unknown_document_is_a_lookup_error(service):
    with pytest.raises(LookupError):
        service.document_pages("missing.pdf")
    with pytest.raises(LookupError):
        service.document_chunks("missing.pdf")


def test_document_chunks_point_at_index_positions_and_measure_overlap(service):
    service.add_text("long.txt", LONG_NOTE)
    result = service.document_chunks("long.txt")
    chunks = result["chunks"]
    assert len(chunks) > 1 and result["chunk_size"] == 600
    everything = service._retriever.chunks
    assert all(everything[c["position"]].text == c["text"] for c in chunks)
    assert chunks[0]["overlap"] == 0
    assert all(c["overlap"] > 0 for c in chunks[1:])  # the last sentence is carried into the next chunk
    assert all(c["chars"] <= 600 for c in chunks)


def test_chunk_vector_returns_the_full_vector_and_its_nearest_chunks(service):
    vector = service.chunk_vector(0)
    assert vector["dimensions"] == FakeEmbedder.dim == len(vector["vector"])
    assert vector["norm"] == pytest.approx(1.0, abs=0.01)
    assert len(vector["neighbours"]) == 5
    assert all(n["position"] != 0 for n in vector["neighbours"])
    scores = [n["score"] for n in vector["neighbours"]]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(LookupError):
        service.chunk_vector(10_000)


# ---------------------------------------------------------------- evaluation

def test_suggested_cases_cover_only_documents_in_the_library(service):
    cases = service.suggested_cases()
    assert len(cases) == len(SAMPLE_CASES)  # samples are loaded, test_lecture.pdf is not
    assert {c["source"] for c in cases} == {c.source for c in SAMPLE_CASES}


def test_evaluation_compares_vector_search_with_reranking(settings, chat):
    service = RagService(settings, Retriever(FakeEmbedder()), chat, FakeReranker(keyword="b-201"))
    service.load_samples()
    service.add_text("exam.txt", "The final exam takes place in room B-201 on 14 January.")
    report = service.evaluate([EvalCase("Where is the final exam?", "exam.txt"), EvalCase("What is DPO?", "week03_alignment.md")])

    assert report["cases"] == 2 and report["top_k"] == 3 and report["candidates"] == 8
    exam = report["results"][0]
    assert exam["rerank_rank"] == 1 and exam["found"] == {"source": "exam.txt", "page": 1}
    assert report["rerank"]["hit_1"] >= 0.5
    for mode in ("vector", "rerank"):
        assert 0 <= report[mode]["hit_1"] <= report[mode]["hit_k"] <= 1


def test_evaluation_page_must_match_when_given(service):
    service.add_text("exam.txt", "The final exam takes place in room B-201 on 14 January.")
    report = service.evaluate([EvalCase("final exam room B-201", "exam.txt", page=7)])
    assert report["results"][0]["vector_rank"] is None  # the text is on page 1, not 7


def test_evaluation_rejects_unknown_documents_and_empty_sets(service):
    with pytest.raises(ValueError, match="Not in the knowledge base"):
        service.evaluate([EvalCase("Anything?", "missing.pdf")])
    with pytest.raises(ValueError, match="at least one"):
        service.evaluate([])


# ---------------------------------------------------------------- API

@pytest.fixture
def client(service):
    server.app.state.service = service
    server.app.state.access_code = ""
    return TestClient(server.app)


def test_pipeline_endpoints(client):
    client.post("/api/documents/text", json={"name": "ödev notu.txt", "text": LONG_NOTE})
    name = "%C3%B6dev%20notu.txt"  # file names travel URL-encoded

    pages = client.get(f"/api/pipeline/documents/{name}/pages")
    assert pages.status_code == 200 and pages.json()["source"] == "ödev notu.txt"
    chunks = client.get(f"/api/pipeline/documents/{name}/chunks").json()["chunks"]
    vector = client.get(f"/api/pipeline/chunks/{chunks[0]['position']}/vector").json()
    assert vector["source"] == "ödev notu.txt"

    assert client.get("/api/pipeline/documents/missing.pdf/pages").status_code == 404
    assert client.get("/api/pipeline/chunks/99999/vector").status_code == 404


def test_evaluation_endpoints(client):
    cases = client.get("/api/evaluation/cases").json()
    report = client.post("/api/evaluation", json={"cases": cases[:3]})
    assert report.status_code == 200 and report.json()["cases"] == 3

    bad = client.post("/api/evaluation", json={"cases": [{"question": "x", "source": "missing.pdf"}]})
    assert bad.status_code == 400
    assert client.post("/api/evaluation", json={"cases": [{"question": "x", "source": "a.md", "page": 0}]}).status_code == 422


# ---------------------------------------------------------------- indexing stage by stage

def test_streaming_upload_reports_each_prepare_stage_in_order(service, tmp_path):
    path = tmp_path / "exam.txt"
    path.write_text("The final exam takes place in room B-201 on 14 January.", encoding="utf-8")
    events = list(service.add_file_streaming(path))

    assert [e.get("stage", e["type"]) for e in events] == ["document", "parsing", "chunking", "embeddings", "done"]
    assert events[0]["pages"] == 1 and events[2]["chunks"] == 1 and events[3]["dimensions"] == FakeEmbedder.dim
    assert {"source": "exam.txt", "chunks": 1} in events[-1]["added"]
    assert any(d["source"] == "exam.txt" for d in events[-1]["status"]["documents"])


def test_streaming_upload_of_an_empty_document_is_skipped(service, tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("  \n\n  ", encoding="utf-8")
    events = list(service.add_file_streaming(path))
    assert [e.get("stage", e["type"]) for e in events] == ["document", "parsing", "done"]
    assert events[-1]["skipped"][0]["source"] == "empty.txt"


def test_streaming_upload_endpoint(client):
    response = client.post("/api/documents/file/stream", content=LONG_NOTE.encode(), headers={"X-Filename": "long.txt"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [e.get("stage", e["type"]) for e in events] == ["document", "parsing", "chunking", "embeddings", "done"]
    assert client.post("/api/documents/file/stream", content=b"x", headers={"X-Filename": "a.exe"}).status_code == 400


# ---------------------------------------------------------------- review fixes

def test_streaming_upload_refits_the_map_when_the_client_leaves(service, tmp_path):
    path = tmp_path / "exam.txt"
    path.write_text("The final exam takes place in room B-201 on 14 January.", encoding="utf-8")
    stream = service.add_file_streaming(path)
    for event in stream:
        if event.get("stage") == "embeddings":
            break  # the browser went away right after the document was embedded
    stream.close()
    assert any(d["source"] == "exam.txt" for d in service.status()["documents"])
    assert len(service.map_points()) == service.status()["chunks"]
    assert len({(p["x"], p["y"]) for p in service.map_points()}) > 1  # projected, not all zeros


def test_evaluation_rejects_a_question_without_text(service):
    with pytest.raises(ValueError, match="needs some text"):
        service.evaluate([EvalCase("   ", "week01_transformers.md")])


def test_a_corrupt_pdf_is_a_clear_400(client):
    response = client.post("/api/documents/file", content=b"%PDF-1.7 not really a pdf", headers={"X-Filename": "broken.pdf"})
    assert response.status_code == 400
    assert "broken.pdf" in response.json()["detail"]


@pytest.mark.parametrize("value, expected", [("1", True), ("True", True), (" on ", True), ("0", False), ("no", False)])
def test_section_titles_setting_accepts_common_spellings(monkeypatch, value, expected):
    from rag.config import Settings

    monkeypatch.setenv("RAG_SECTION_TITLES", value)
    assert Settings().section_titles is expected


# ---------------------------------------------------------------- BM25, the k curve and the answer check

def test_bm25_ranks_texts_that_share_rare_words_first():
    from rag.bm25 import BM25

    index = BM25(["the final exam is in room B-201", "the lab is on friday", "the the the the"])
    assert index.search("final exam room", 3)[0] == 0
    assert index.search("unrelated words", 3) == []


def test_evaluation_reports_bm25_and_a_hit_at_k_curve(service):
    report = service.evaluate([EvalCase("What is DPO?", "week03_alignment.md"), EvalCase("Sort a list in Python?")])
    assert report["cases"] == 1  # a question without a source has no retrieval target
    assert set(report["bm25"]) == {"hit_1", "hit_k"}
    curve = report["curve"]
    assert curve["k"] == [1, 3, 5]  # the test settings fetch 8 candidates
    for method in ("bm25", "vector", "rerank"):
        assert curve[method] == sorted(curve[method])  # more chunks can only find more


def test_answer_check_counts_expected_text_and_not_covered(settings, tmp_path):
    from rag.retrieval import Retriever
    from tests.conftest import FakeChat, FakeEmbedder

    class Teacher(FakeChat):
        def stream(self, messages, stats=None):
            question = messages[-1]["content"].rsplit("Question:", 1)[-1]
            yield "This is not covered in the course notes." if "Python" in question else "The exam is in room B-201 [1]."

    service = RagService(settings, Retriever(FakeEmbedder()), Teacher())
    service.add_text("exam.txt", "The final exam takes place in room B-201 on 14 January.")
    events = list(service.evaluate_answers([
        EvalCase("Where is the exam?", "exam.txt", answer="B-201|B201"),
        EvalCase("When is the exam?", "exam.txt", answer="14 January"),
        EvalCase("How do I sort a list in Python?"),
        EvalCase("Retrieval only", "exam.txt"),  # no expected answer: not checked
    ]))
    answers = [e for e in events if e["type"] == "answer"]
    assert [a["correct"] for a in answers] == [True, False, True]
    done = events[-1]
    assert done["correct"] == 2 and done["covered"] == {"cases": 2, "correct": 1} and done["uncovered"] == {"cases": 1, "correct": 1}


def test_answer_matching_ignores_punctuation_and_case():
    from rag.evaluation import contains_expected, says_not_covered

    assert contains_expected("It cuts them by 10.000 times.", "10,000|10000")
    assert contains_expected("Using NormalFloat (NF4).", "nf4")
    assert not contains_expected("About 3 GB.", "3.5")
    assert says_not_covered("Bu bilgi ders notlarında yok.")


def test_answer_endpoint_streams_one_event_per_question(client):
    body = {"cases": [{"question": "How do I sort a list in Python?"}, {"question": "What is DPO?", "source": "week03_alignment.md", "answer": "preference"}]}
    response = client.post("/api/evaluation/answers", json=body)
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["answer", "answer", "done"]
    assert client.post("/api/evaluation/answers", json={"cases": [{"question": "x", "source": "week03_alignment.md"}]}).status_code == 400
