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
    assert client.get("/demo/busy").json() == {"running": True}


def test_second_click_while_running_is_409(client, r):
    client.post("/demo/busy")

    assert client.post("/demo/busy").status_code == 409
    assert r.xlen(STREAM) == 100


def test_not_running_once_all_finished(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        mark_done(r, job_id, "S")

    assert client.get("/demo/busy").json() == {"running": False}
    assert client.post("/demo/busy").status_code == 202


def test_not_running_after_flush(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        r.delete(job_key(job_id))

    assert client.get("/demo/busy").json() == {"running": False}
