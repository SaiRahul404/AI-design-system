import pytest
from fastapi.testclient import TestClient

import app as app_module
from llm import AnswerResult


class FakeLLM:
    def __init__(self, fail=False):
        self.fail = fail
        self.kbs = []

    def __call__(self, question, kb):
        self.kbs.append(dict(kb))
        if self.fail:
            raise ValueError("LLM reply is not JSON")
        return AnswerResult("Within 30 days.", "refunds", ["refunds"], 1000, 30, 768)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "KB", dict(app_module.KB))  # each test gets a fresh KB copy
    return TestClient(app_module.app)


def test_ask_returns_llm_source_and_tokens(client, monkeypatch):
    monkeypatch.setattr(app_module, "answer", FakeLLM())

    body = client.post("/ask", json={"question": "How do refunds work?"}).json()

    assert body["source"] == "llm"
    assert body["primary_topic"] == "refunds"
    assert body["tokens"] == {"prompt": 1000, "completion": 30, "cached_prompt": 768, "embedding": 0}
    assert body["cache_error"] is False


def test_ask_llm_failure_502(client, monkeypatch):
    monkeypatch.setattr(app_module, "answer", FakeLLM(fail=True))

    response = client.post("/ask", json={"question": "How do refunds work?"})

    assert response.status_code == 502
    assert "ValueError" in response.json()["detail"]


def test_empty_question_422(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_put_updates_kb_used_by_next_ask(client, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(app_module, "answer", llm)

    assert client.put("/kb/refunds", json={"text": "new text"}).status_code == 200
    client.post("/ask", json={"question": "How do refunds work?"})

    assert llm.kbs[-1]["refunds"] == "new text"
    assert client.get("/kb/refunds").json()["text"] == "new text"


def test_put_unknown_topic_404(client):
    before = client.get("/kb").json()

    assert client.put("/kb/pizza", json={"text": "x"}).status_code == 404
    assert client.get("/kb").json() == before
    assert client.get("/kb/pizza").status_code == 404
