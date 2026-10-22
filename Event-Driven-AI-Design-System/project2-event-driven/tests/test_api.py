import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

import api
from jobs import ensure_group


@pytest.fixture
def client():
    r = fakeredis.FakeRedis(decode_responses=True)
    ensure_group(r)
    api.app.dependency_overrides[api.get_r] = lambda: r
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_post_returns_202_and_queued(client):
    response = client.post("/jobs", json={"text": "hello"})

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "queued"
    assert "text" not in status


def test_get_unknown_job_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_empty_text_422(client):
    assert client.post("/jobs", json={"text": ""}).status_code == 422


class DownRedis:
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise redis.exceptions.ConnectionError("connection refused")

        return fail


def test_redis_down_503():
    api.app.dependency_overrides[api.get_r] = lambda: DownRedis()
    try:
        response = TestClient(api.app).post("/jobs", json={"text": "hello"})
    finally:
        api.app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "docker compose up -d" in response.json()["detail"]


def test_concurrent_first_requests_set_up_redis_once(monkeypatch):
    import threading
    import time

    created = []

    def slow_get_redis():
        created.append(1)
        time.sleep(0.05)  # widen the race window
        return fakeredis.FakeRedis(decode_responses=True)

    monkeypatch.setattr(api, "get_redis", slow_get_redis)
    monkeypatch.setattr(api, "_redis", None)

    threads = [threading.Thread(target=api.get_r) for _ in range(10)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert len(created) == 1


def test_index_serves_page_even_if_redis_down():
    api.app.dependency_overrides[api.get_r] = lambda: DownRedis()
    try:
        response = TestClient(api.app).get("/")
    finally:
        api.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert "AI Summarizer" in response.text
