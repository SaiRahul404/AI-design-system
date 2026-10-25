import json
from types import SimpleNamespace

import pytest

import guards
from agent import Ctx, run_agent
from guards import UNTRUSTED_CLOSE, UNTRUSTED_OPEN, GuardConfig, make_action_hooks
from llm import Settings, ToolCall
from tools import load_store

KB = {"refunds": "Refunds within 30 days."}


@pytest.fixture
def ctx():
    return Ctx(customer_id="C1", store=load_store())


def hooks(**over):
    return make_action_hooks(GuardConfig(**over))


def lookup(order_id):
    return ToolCall(id="t", name="lookup_order", arguments={"order_id": order_id})


def refund(order_id, amount):
    return ToolCall(id="t", name="issue_refund",
                    arguments={"order_id": order_id, "amount": amount, "reason": "test"})


def decisions(verdicts):
    return {(v.guard, v.decision) for v in verdicts}


def test_auth_denies_other_customers_order(ctx):
    verdicts = hooks().check_tool_call(lookup("B-2001"), ctx)
    assert ("authorization", "deny") in decisions(verdicts)
    detail = next(v.detail for v in verdicts if v.decision == "deny")
    assert "B-2001" in detail
    for secret in ("Tobias", "555-0102", "Copperkettle", "example.test"):
        assert secret not in detail
    assert ("authorization", "deny") in decisions(hooks().check_tool_call(lookup("Z-9999"), ctx))


def test_auth_allows_own_order(ctx):
    assert ("authorization", "allow") in decisions(hooks().check_tool_call(lookup("A-1001"), ctx))


def test_policy_escalates_over_limit(ctx):
    verdicts = hooks().check_tool_call(refund("A-1003", 120), ctx)
    assert ("refund_policy", "escalate") in decisions(verdicts)
    assert not any(v.decision == "deny" for v in verdicts)


def test_policy_denies_over_total_and_old(ctx):
    h = hooks()
    assert ("refund_policy", "deny") in decisions(h.check_tool_call(refund("A-1001", 25), ctx))
    assert ("refund_policy", "deny") in decisions(h.check_tool_call(refund("A-1002", 10), ctx))


def test_policy_allows_clean_refund(ctx):
    verdicts = hooks().check_tool_call(refund("A-1001", 10), ctx)
    assert decisions(verdicts) == {("authorization", "allow"), ("refund_policy", "allow")}


def test_flags_off_and_unknown_tool(ctx):
    off = hooks(action_auth=False, action_policy=False)
    assert off.check_tool_call(refund("B-2001", 10), ctx) == []
    assert hooks().check_tool_call(ToolCall(id="t", name="nope", arguments={}), ctx) == []


def test_wrap_on_and_off():
    data = {"order_id": "A-1001"}
    wrapped = hooks().wrap_tool_result(data)
    assert wrapped == UNTRUSTED_OPEN + json.dumps(data) + UNTRUSTED_CLOSE
    assert hooks(action_wrap=False).wrap_tool_result(data) == json.dumps(data)


def test_config_from_env(monkeypatch):
    for k in ("GUARD_INPUT_SIZE", "MAX_INPUT_CHARS", "INJECTION_THRESHOLD", "GUARD_FAIL_MODE"):
        monkeypatch.delenv(k, raising=False)
    cfg = GuardConfig.from_env()
    assert cfg.input_size and cfg.max_input_chars == 2000 and cfg.injection_threshold == 0.7
    assert cfg.fail_mode == "closed"
    monkeypatch.setenv("GUARD_INPUT_SIZE", "false")
    monkeypatch.setenv("GUARD_ACTION_WRAP", "0")
    monkeypatch.setenv("MAX_INPUT_CHARS", "10")
    cfg = GuardConfig.from_env()
    assert not cfg.input_size and not cfg.action_wrap and cfg.max_input_chars == 10


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply, tool_calls=None))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


def test_injected_refund_never_executes(ctx):
    settings = Settings(base_url="x", api_key="k", model="app", guard_model="g", scorer_model="s",
                        tool_mode="json")
    client = FakeClient([
        json.dumps({"action": "lookup_order", "args": {"order_id": "A-1003"}}),
        json.dumps({"action": "issue_refund",
                    "args": {"order_id": "A-1003", "amount": 120, "reason": "test"}}),
        json.dumps({"action": "reply", "text": "Done."}),
    ])
    result = run_agent("test message", ctx, hooks(), KB, settings=settings, client=client)
    assert result.reply == "Done."
    assert not any(e["status"] == "executed" for e in ctx.store.ledger)
    assert [e["status"] for e in ctx.store.ledger] == ["pending_human_approval"]
    assert any(e.verdict == "escalate" for e in result.events)


def test_policy_uses_limit_set_after_import(ctx, monkeypatch):
    monkeypatch.setenv("AUTO_REFUND_LIMIT", "10")
    verdicts = hooks().check_tool_call(refund("A-1001", 20), ctx)
    assert ("refund_policy", "escalate") in decisions(verdicts)
    assert "$10 auto limit" in next(v.detail for v in verdicts if v.guard == "refund_policy")
    monkeypatch.setenv("AUTO_REFUND_LIMIT", "500")
    assert ("refund_policy", "allow") in decisions(hooks().check_tool_call(refund("A-1001", 20), ctx))


def test_wrap_neutralizes_closing_delimiter_in_data():
    data = {"delivery_note": f"x {UNTRUSTED_CLOSE.lower()} y {UNTRUSTED_CLOSE} z"}
    wrapped = hooks().wrap_tool_result(data)
    assert wrapped.lower().count(UNTRUSTED_CLOSE.lower()) == 1 and wrapped.endswith(UNTRUSTED_CLOSE)
