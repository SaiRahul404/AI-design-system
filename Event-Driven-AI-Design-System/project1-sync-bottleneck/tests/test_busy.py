import asyncio

import httpx
from fastapi.testclient import TestClient

import app as app_module


def test_run_burst_posts_n_summaries(monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "summarize", lambda text: seen.append(text) or "S")
    transport = httpx.ASGITransport(app=app_module.app)

    asyncio.run(app_module.run_burst("http://test", 7, transport=transport))

    assert len(seen) == 7
    assert seen[0] == app_module.SAMPLE_TEXTS[0]


def test_start_busy_returns_202_and_starts_burst(monkeypatch):
    calls = []

    async def fake_burst(base_url, n, transport=None):
        calls.append(n)

    monkeypatch.setattr(app_module, "run_burst", fake_burst)
    monkeypatch.setattr(app_module, "_burst_task", None)
    with TestClient(app_module.app) as c:
        response = c.post("/demo/busy")
        assert response.status_code == 202
        assert response.json() == {"started": 100}
        c.get("/demo/busy")  # one more round trip lets the background task run
    assert calls == [100]


class _Running:
    def done(self):
        return False


def test_second_click_while_running_is_409(monkeypatch):
    monkeypatch.setattr(app_module, "_burst_task", _Running())
    client = TestClient(app_module.app)

    assert client.post("/demo/busy").status_code == 409
    assert client.get("/demo/busy").json()["running"] is True


def test_status_not_running_initially(monkeypatch):
    monkeypatch.setattr(app_module, "_burst_task", None)

    assert TestClient(app_module.app).get("/demo/busy").json()["running"] is False


def test_run_burst_records_each_users_outcome(monkeypatch):
    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) % 3 == 0:
            raise RuntimeError("LLM down")
        return "S"

    monkeypatch.setattr(app_module, "summarize", flaky)
    transport = httpx.ASGITransport(app=app_module.app)

    asyncio.run(app_module.run_burst("http://test", 6, transport=transport))

    assert sorted(app_module._burst_users) == ["error", "error", "ok", "ok", "ok", "ok"]


def test_status_reports_each_user(monkeypatch):
    monkeypatch.setattr(app_module, "_burst_task", None)
    monkeypatch.setattr(app_module, "_burst_users", ["ok", "error", "waiting"])

    body = TestClient(app_module.app).get("/demo/busy").json()

    assert body == {"running": False, "users": ["ok", "error", "waiting"]}


def test_start_busy_shows_100_waiting_users_at_once(monkeypatch):
    async def fake_burst(base_url, n, transport=None):
        pass

    monkeypatch.setattr(app_module, "run_burst", fake_burst)
    monkeypatch.setattr(app_module, "_burst_task", None)
    monkeypatch.setattr(app_module, "_burst_users", [])
    with TestClient(app_module.app) as c:
        c.post("/demo/busy")
        users = c.get("/demo/busy").json()["users"]

    assert users == ["waiting"] * 100
