import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture
def client(service):
    # No `with` block: the real lifespan (which needs Ollama) does not run
    server.app.state.service = service
    server.app.state.access_code = ""
    return TestClient(server.app)


def read_events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_status_and_map(client):
    status = client.get("/api/status").json()
    assert status["course"] == "Test Course"
    assert len(client.get("/api/map").json()) == status["chunks"]


def test_ask_streams_server_sent_events(client):
    response = client.post("/api/ask", json={"question": "What is DPO?", "compare": True})
    assert response.headers["content-type"].startswith("text/event-stream")
    kinds = [e["type"] for e in read_events(response)]
    assert kinds[0] == "embedding" and kinds[-1] == "done"
    assert "sources" in kinds and "reranked" in kinds


def test_ask_on_empty_library_returns_an_error_event(client):
    client.delete("/api/documents")
    events = read_events(client.post("/api/ask", json={"question": "What is DPO?"}))
    assert events == [{"type": "error", "message": "Add some documents first, then ask about them."}]


def test_ask_rejects_empty_question(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_add_text_then_remove_it(client):
    before = client.get("/api/status").json()["chunks"]
    added = client.post("/api/documents/text", json={"name": "announcement.txt", "text": "The final exam is on 14 January."})
    assert added.status_code == 200
    assert client.delete("/api/documents/announcement.txt").json()["status"]["chunks"] == before
    assert client.delete("/api/documents/announcement.txt").status_code == 400


def test_add_file_accepts_text_and_rejects_other_types(client):
    ok = client.post(
        "/api/documents/file",
        content="Extra note: LoRA fine-tunes a model by training small low-rank matrices.".encode(),
        headers={"X-Filename": "extra%20note.txt"},
    )
    assert ok.status_code == 200
    assert ok.json()["added"] == [{"source": "extra note.txt", "chunks": 1}]

    rejected = client.post("/api/documents/file", content=b"MZ", headers={"X-Filename": "virus.exe"})
    assert rejected.status_code == 400


def test_clear_then_load_samples(client):
    assert client.delete("/api/documents").json()["chunks"] == 0
    loaded = client.post("/api/documents/sample").json()
    assert len(loaded["added"]) == 5
    assert loaded["status"]["chunks"] > 0


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<html" in response.text.lower()


def test_static_files_are_revalidated(client):
    for path in ("/", "/app.js", "/styles.css", "/logo.png"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"


def test_the_terminal_says_once_when_the_code_changed_after_start(monkeypatch, capsys):
    monkeypatch.setattr(server, "CODE_CHECK_SECONDS", 0)
    asyncio.run(asyncio.wait_for(server.watch_code("the code the server started with"), timeout=5))
    assert capsys.readouterr().out.count("Restart it") == 1


def test_the_terminal_stays_quiet_while_the_code_is_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(server, "CODE_CHECK_SECONDS", 0)
    with pytest.raises(TimeoutError):
        asyncio.run(asyncio.wait_for(server.watch_code(server.code_fingerprint()), timeout=0.2))
    assert capsys.readouterr().out == ""
