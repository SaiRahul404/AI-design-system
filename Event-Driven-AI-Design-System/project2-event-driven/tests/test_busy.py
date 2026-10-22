import fakeredis
import pytest
from fastapi.testclient import TestClient

import api
from jobs import STREAM, ensure_group, job_key, mark_done


@pytest.fixture
def r():
    r = fakeredis.FakeRedis(decode_responses=True)
    ensure_group(r)
    return r


@pytest.fixture
def client(r):
    api.app.dependency_overrides[api.get_r] = lambda: r
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_start_busy_enqueues_100_jobs(client, r):
    response = client.post("/demo/busy")

    assert response.status_code == 202
    assert response.json() == {"started": 100}
    assert r.xlen(STREAM) == 100
    assert client.get("/demo/busy").json()["running"] is True


def test_second_click_while_running_is_409(client, r):
    client.post("/demo/busy")

    assert client.post("/demo/busy").status_code == 409
    assert r.xlen(STREAM) == 100


def test_not_running_once_all_finished(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        mark_done(r, job_id, "S")

    assert client.get("/demo/busy").json()["running"] is False
    assert client.post("/demo/busy").status_code == 202


def test_not_running_after_flush(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        r.delete(job_key(job_id))

    assert client.get("/demo/busy").json()["running"] is False


def test_two_simultaneous_clicks_start_only_one_burst(client, r, monkeypatch):
    import threading
    import time

    real_enqueue = api.enqueue_job

    def slow_enqueue(r, text):
        time.sleep(0.002)  # widen the window between "not running" and "burst recorded"
        return real_enqueue(r, text)

    monkeypatch.setattr(api, "enqueue_job", slow_enqueue)
    codes = []
    clicks = [threading.Thread(target=lambda: codes.append(client.post("/demo/busy").status_code)) for _ in range(2)]
    [t.start() for t in clicks]
    [t.join() for t in clicks]

    assert sorted(codes) == [202, 409]
    assert r.xlen(STREAM) == 100


def test_status_reports_each_users_job(client, r):
    client.post("/demo/busy")
    ids = r.lrange(api.BURST_KEY, 0, -1)
    mark_done(r, ids[0], "S")
    r.hset(job_key(ids[1]), "status", "processing")
    r.hset(job_key(ids[2]), "status", "failed")

    body = client.get("/demo/busy").json()

    assert body["users"][:4] == ["done", "processing", "failed", "queued"]
    assert len(body["users"]) == 100
    assert 0 <= body["accepted_s"] < 5


def test_status_before_any_burst(client):
    assert client.get("/demo/busy").json() == {"running": False, "users": [], "accepted_s": None}
