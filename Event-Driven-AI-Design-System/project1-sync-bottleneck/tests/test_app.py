from fastapi.testclient import TestClient

import app as app_module
from llm import ChaosError

client = TestClient(app_module.app)


def test_summarize_ok(monkeypatch):
    monkeypatch.setattr(app_module, "summarize", lambda text: "S")

    response = client.post("/summarize", json={"text": "hello"})

    assert response.status_code == 200
    assert response.json()["summary"] == "S"


def test_llm_failure_returns_502(monkeypatch):
    def failing(text):
        raise ChaosError("chaos: simulated LLM failure")

    monkeypatch.setattr(app_module, "summarize", failing)

    response = client.post("/summarize", json={"text": "hello"})

    assert response.status_code == 502
    assert "ChaosError" in response.json()["detail"]


def test_empty_text_422():
    response = client.post("/summarize", json={"text": ""})

    assert response.status_code == 422


def test_index_serves_page():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "AI Summarizer" in response.text


def test_index_does_not_need_a_worker_thread():
    # sync endpoints share the 4-thread pool; the page must load during a burst
    import asyncio

    assert asyncio.iscoroutinefunction(app_module.index)
