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


def test_index_loads_while_all_threads_are_busy(monkeypatch):
    # the page must load during a burst, when every one of the 4 threads is stuck in an LLM call
    import threading

    release = threading.Event()
    monkeypatch.setattr(app_module, "summarize", lambda text: release.wait(10) and "S")
    with TestClient(app_module.app) as c:
        hogs = [threading.Thread(target=c.post, args=("/summarize",), kwargs={"json": {"text": "x"}})
                for _ in range(app_module.SYNC_MAX_CONCURRENCY + 2)]
        [t.start() for t in hogs]
        page = {}
        loader = threading.Thread(target=lambda: page.update(r=c.get("/")))
        try:
            import time
            time.sleep(0.5)  # let the hogs take every thread
            loader.start()
            loader.join(timeout=3)
            assert "r" in page, "GET / waited for a worker thread"
            assert page["r"].status_code == 200
        finally:
            release.set()
            [t.join() for t in hogs]
            loader.join()
