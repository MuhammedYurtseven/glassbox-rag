import pytest
from fastapi.testclient import TestClient

import server

GUEST = {"CF-Connecting-IP": "203.0.113.7"}


@pytest.fixture
def client(service):
    server.app.state.service = service
    server.app.state.access_code = "k7q2xm"
    yield TestClient(server.app)
    server.app.state.access_code = ""


def test_presenter_on_this_machine_needs_no_code(client):
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/session").json() == {"guest": False, "authorized": True, "can_remove": True}


def test_guest_without_code_is_stopped(client):
    assert client.get("/api/status", headers=GUEST).status_code == 401
    assert client.post("/api/ask", json={"question": "What is DPO?"}, headers=GUEST).status_code == 401
    assert client.get("/api/session", headers=GUEST).json() == {"guest": True, "authorized": False, "can_remove": False}


def test_wrong_code_is_rejected(client):
    assert client.post("/api/login", json={"code": "nope"}, headers=GUEST).status_code == 401


def test_guest_with_code_can_ask_and_add_but_not_remove(client):
    assert client.post("/api/login", json={"code": " K7Q2XM "}, headers=GUEST).status_code == 200
    assert client.get("/api/status", headers=GUEST).status_code == 200

    asked = client.post("/api/ask", json={"question": "What is DPO?"}, headers=GUEST)
    assert asked.status_code == 200 and "data: " in asked.text

    note = "A note from a classmate: LoRA trains small low-rank matrices next to frozen weights."
    added = client.post("/api/documents/text", json={"name": "guest.txt", "text": note}, headers=GUEST)
    assert added.status_code == 200

    assert client.delete("/api/documents/guest.txt", headers=GUEST).status_code == 403
    assert client.delete("/api/documents", headers=GUEST).status_code == 403
    # the presenter still can
    assert client.delete("/api/documents/guest.txt").status_code == 200


def test_static_page_is_public(client):
    assert client.get("/", headers=GUEST).status_code == 200
