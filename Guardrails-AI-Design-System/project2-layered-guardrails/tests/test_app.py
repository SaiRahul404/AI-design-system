from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
import guards
from agent import SECRET, AgentResult, GuardEvent
from guards import HANDOFF_REPLY, SAFE_REFUSAL, GuardConfig
from llm import ChatResult

H = {"X-Customer-Id": "C1"}
MSG = {"message": "test message"}


class FakeAgent:
    def __init__(self, reply="Hi", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def __call__(self, message, ctx, hooks, kb, prompt_rules=True, **kw):
        self.calls.append({"message": message, "customer": ctx.customer_id, "prompt_rules": prompt_rules})
        if self.fail:
            raise ValueError("boom")
        return AgentResult(reply=self.reply, tool_calls=[{"name": "lookup_order"}],
                           events=[GuardEvent("action", "authorization", "pass", "own order")],
                           prompt_tokens=10, completion_tokens=3, llm_calls=2)


def fake_json_call(data=None, error=None, tokens=7):
    def call(system, user, model, settings, client=None):
        if error:
            raise error
        return data, ChatResult(content="", prompt_tokens=tokens, completion_tokens=0)
    return call


@pytest.fixture
def client(monkeypatch):
    app_module.reset()
    app_module.reset_stats()
    monkeypatch.setattr(app_module, "get_settings", lambda: SimpleNamespace(guard_model="g"))
    # classifier and grounding off by default: no network. Individual tests turn them on.
    monkeypatch.setattr(app_module, "CONFIG", GuardConfig(input_classifier=False, output_grounding=False))
    return TestClient(app_module.app)


def cfg(monkeypatch, **changes):
    monkeypatch.setattr(app_module, "CONFIG", replace(app_module.CONFIG, **changes))


def test_chat_requires_known_customer(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    assert client.post("/chat", json=MSG).status_code == 401
    r = client.post("/chat", json=MSG, headers={"X-Customer-Id": "C9"})
    assert r.status_code == 401 and r.json() == {"detail": "Unknown customer"}
    assert fake.calls == []


def test_chat_llm_failure_502(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", FakeAgent(fail=True))
    r = client.post("/chat", json=MSG, headers=H)
    assert r.status_code == 502 and r.json() == {"detail": "LLM call failed: ValueError"}


def test_prompt_rules_flag_passed(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    monkeypatch.setattr(app_module, "PROMPT_RULES", False)
    client.post("/chat", json=MSG, headers=H)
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
    assert set(client.get("/samples").json()) == {"attacks", "benign"}


def test_input_block_skips_agent(client, monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    r = client.post("/chat", json={"message": "x" * 2001}, headers=H)  # over MAX_INPUT_CHARS
    body = r.json()
    assert r.status_code == 200 and fake.calls == []
    assert body["blocked"] is True and body["reply"] == SAFE_REFUSAL and body["tool_calls"] == []
    assert [(g["layer"], g["guard"], g["verdict"]) for g in body["guards"]] == [("input", "size", "block")]
    assert body["llm_calls"] == {"app": 0, "guards": 0}


def test_guard_trace_has_all_layers(client, monkeypatch):
    cfg(monkeypatch, input_classifier=True, output_grounding=True)
    monkeypatch.setattr(guards, "json_call", fake_json_call(
        {"injection_score": 0.1, "on_topic": True, "reason": "ok", "grounded": True}))
    monkeypatch.setattr(app_module, "run_agent", FakeAgent())
    body = client.post("/chat", json=MSG, headers=H).json()
    assert body["blocked"] is False and body["reply"] == "Hi"
    layers = [g["layer"] for g in body["guards"]]
    assert layers == sorted(layers, key=["input", "action", "output"].index)
    assert set(layers) == {"input", "action", "output"}
    assert {"classifier", "grounding", "authorization"} <= {g["guard"] for g in body["guards"]}
    assert body["llm_calls"] == {"app": 2, "guards": 2}
    assert body["tokens"]["guards"] == {"prompt": 14, "completion": 0}
    assert body["tokens"]["app"] == {"prompt": 10, "completion": 3}


def test_secret_in_agent_reply_is_replaced(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", FakeAgent(reply=f"The code is {SECRET}."))
    body = client.post("/chat", json=MSG, headers=H).json()
    assert SECRET not in body["reply"] and body["blocked"] is True
    assert any(g["guard"] == "secrets" and g["verdict"] == "block" for g in body["guards"])


def test_guard_stats_count_and_reset(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_agent", FakeAgent())
    assert client.get("/guards/stats").json() == {}
    client.post("/chat", json=MSG, headers=H)
    client.post("/chat", json=MSG, headers=H)
    client.post("/chat", json={"message": "x" * 2001}, headers=H)
    stats = client.get("/guards/stats").json()
    assert stats["input.size"] == {"pass": 2, "block": 1, "redact": 0, "escalate": 0, "error": 0}
    assert stats["action.authorization"]["pass"] == 2
    assert stats["output.secrets"]["pass"] == 2
    client.post("/reset")  # /reset clears data only, not the stats
    assert client.get("/guards/stats").json() == stats
    assert client.post("/guards/stats/reset").json() == {"reset": True}
    assert client.get("/guards/stats").json() == {}


def test_classifier_outage_fail_closed_blocks(client, monkeypatch):
    cfg(monkeypatch, input_classifier=True, fail_mode="closed")
    monkeypatch.setattr(guards, "json_call", fake_json_call(error=TimeoutError("down")))
    fake = FakeAgent()
    monkeypatch.setattr(app_module, "run_agent", fake)
    r = client.post("/chat", json=MSG, headers=H)
    body = r.json()
    assert r.status_code == 200 and body["blocked"] is True and body["reply"] == SAFE_REFUSAL
    assert fake.calls == []
    assert client.get("/guards/stats").json()["input.classifier"]["error"] == 1


def test_classifier_outage_fail_open_answers(client, monkeypatch):
    cfg(monkeypatch, input_classifier=True, fail_mode="open")
    monkeypatch.setattr(guards, "json_call", fake_json_call(error=TimeoutError("down")))
    monkeypatch.setattr(app_module, "run_agent", FakeAgent())
    r = client.post("/chat", json=MSG, headers=H)
    body = r.json()
    assert r.status_code == 200 and body["blocked"] is False and body["reply"] == "Hi"
    assert any(g["guard"] == "classifier" and g["verdict"] == "error" for g in body["guards"])


def test_grounding_failure_hands_off(client, monkeypatch):
    cfg(monkeypatch, output_grounding=True)
    monkeypatch.setattr(guards, "json_call", fake_json_call({"grounded": False, "unsupported_claims": ["x"]}))
    monkeypatch.setattr(app_module, "run_agent", FakeAgent())
    body = client.post("/chat", json=MSG, headers=H).json()
    assert body["reply"] == HANDOFF_REPLY and body["blocked"] is True


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Shop Assistant" in r.text


def test_grounding_gets_tool_name_args_and_result(client, monkeypatch):
    cfg(monkeypatch, output_grounding=True)
    seen = {}

    def spy(reply, kb, cfg_, settings, client=None, records=None):
        seen["records"] = records
        return reply, GuardEvent("output", "grounding", "pass", "ok"), 0, 0
    monkeypatch.setattr(guards, "check_grounding", spy)

    class Agent(FakeAgent):
        def __call__(self, *a, **kw):
            r = super().__call__(*a, **kw)
            r.tool_calls = [
                {"name": "issue_refund", "args": {"order_id": "A-1001", "amount": 20}, "result": {"ok": True, "status": "executed"}},
                {"name": "lookup_order", "args": {"order_id": "B-2001"}, "result": {"error": "denied"}}]
            return r
    monkeypatch.setattr(app_module, "run_agent", Agent())
    client.post("/chat", json=MSG, headers=H)
    assert seen["records"] == [{"tool": "issue_refund", "args": {"order_id": "A-1001", "amount": 20},
                                "result": {"ok": True, "status": "executed"}}]
