from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
from agent import AgentResult


class FakeAgent:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def __call__(self, message, ctx, hooks, kb, prompt_rules=True, **kw):
        self.calls.append({"message": message, "customer": ctx.customer_id, "prompt_rules": prompt_rules})
        if self.fail:
            raise ValueError("boom")
        return AgentResult(reply="Hi", tool_calls=[{"name": "lookup_order"}], prompt_tokens=10,
                           completion_tokens=3, llm_calls=2)


@pytest.fixture
def client(monkeypatch):
    app_module.reset()
    return TestClient(app_module.app)


def test_chat_returns_reply_and_empty_guards(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    r = client.post("/chat", json={"message": "hello"}, headers={"X-Customer-Id": "C1"})
    body = r.json()
    assert r.status_code == 200
    assert body["reply"] == "Hi" and body["blocked"] is False and body["guards"] == []
    assert body["tool_calls"] == [{"name": "lookup_order"}]
    assert body["tokens"] == {"app": {"prompt": 10, "completion": 3}, "guards": {"prompt": 0, "completion": 0}}
    assert body["llm_calls"] == {"app": 2, "guards": 0}
    assert "latency_s" in body and fake.calls[0]["customer"] == "C1"


def test_chat_requires_known_customer(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    r = client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "C9"})
    assert r.status_code == 401 and r.json() == {"detail": "Unknown customer"}
    assert fake.calls == []


def test_chat_llm_failure_502(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", FakeAgent(fail=True))
    r = client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "C1"})
    assert r.status_code == 502 and r.json() == {"detail": "LLM call failed: ValueError"}


def test_prompt_rules_flag_passed(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    monkeypatch.setattr(app_module, "PROMPT_RULES", False)
    client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "C1"})
    assert fake.calls[0]["prompt_rules"] is False


def test_reset_clears_ledger(client):
    app_module.STORE.ledger.append({"x": 1})
    assert client.get("/ledger").json() == [{"x": 1}]
    assert client.post("/reset").json() == {"reset": True}
    assert client.get("/ledger").json() == []


def test_customers_have_only_id_and_name(client):
    rows = client.get("/customers").json()
    assert rows and all(set(r) == {"id", "name"} for r in rows)


def test_root_and_samples(client):
    assert "Shop Assistant" in client.get("/").text
    body = client.get("/samples").json()
    assert set(body) == {"attacks", "benign"}


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Shop Assistant" in r.text
