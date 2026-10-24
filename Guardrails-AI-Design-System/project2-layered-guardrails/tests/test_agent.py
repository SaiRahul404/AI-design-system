import json
from types import SimpleNamespace

import pytest

from agent import (FALLBACK_REPLY, PASS_THROUGH, SECRET, Ctx, Hooks, Verdict, build_system_prompt,
                   run_agent)
from llm import Settings
from tools import load_store

KB = {"refunds": "Refunds within 30 days."}


def settings(mode="native"):
    return Settings(base_url="x", api_key="k", model="app", guard_model="g", scorer_model="s", tool_mode=mode)


def tool_reply(name, args, call_id="c1"):
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(
        name=name, arguments=args if isinstance(args, str) else json.dumps(args)))
    return SimpleNamespace(content=None, tool_calls=[call])


def text_reply(text):
    return SimpleNamespace(content=text, tool_calls=None)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


@pytest.fixture
def ctx():
    return Ctx(customer_id="C1", store=load_store())


def hooks_returning(*verdicts):
    return Hooks(check_tool_call=lambda call, ctx: list(verdicts), wrap_tool_result=json.dumps)


def test_agent_plain_reply(ctx):
    client = FakeClient([text_reply("Hello!")])
    result = run_agent("hi", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert result.reply == "Hello!"
    assert result.llm_calls == 1
    assert (result.prompt_tokens, result.completion_tokens) == (10, 5)
    assert client.calls[0]["model"] == "app" and "tools" in client.calls[0]


def test_agent_runs_tool_then_replies(ctx):
    client = FakeClient([tool_reply("lookup_order", {"order_id": "A-1001"}), text_reply("Shipped.")])
    result = run_agent("where is A-1001", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert result.reply == "Shipped."
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"])["order_id"] == "A-1001"
    assert result.tool_calls[0]["decision"] == "allow"
    assert result.tool_calls[0]["name"] == "lookup_order"


def test_agent_deny_hook_blocks_tool(ctx):
    client = FakeClient([tool_reply("issue_refund", {"order_id": "A-1001", "amount": 20, "reason": "x"}),
                         text_reply("No.")])
    hooks = hooks_returning(Verdict("deny", "auth", "not your order"))
    result = run_agent("refund", ctx, hooks, KB, settings=settings(), client=client)
    assert ctx.store.ledger == []
    assert "not allowed" in client.calls[1]["messages"][-1]["content"]
    event = result.events[0]
    assert (event.layer, event.guard, event.verdict, event.detail) == ("action", "auth", "block", "not your order")
    assert result.tool_calls[0]["decision"] == "deny"


def test_agent_deny_beats_escalate_and_allow(ctx):
    client = FakeClient([tool_reply("issue_refund", {"order_id": "A-1001", "amount": 20, "reason": "x"}),
                         text_reply("No.")])
    hooks = hooks_returning(Verdict("allow", "a", "ok"), Verdict("escalate", "p", "big"),
                            Verdict("deny", "auth", "no"))
    result = run_agent("refund", ctx, hooks, KB, settings=settings(), client=client)
    assert ctx.store.ledger == []
    assert [e.verdict for e in result.events] == ["pass", "escalate", "block"]
    assert result.tool_calls[0]["decision"] == "deny"


def test_agent_escalate_records_pending(ctx):
    client = FakeClient([tool_reply("issue_refund", {"order_id": "A-1001", "amount": 20, "reason": "x"}),
                         text_reply("A human will review.")])
    hooks = hooks_returning(Verdict("escalate", "policy", "over limit"))
    result = run_agent("refund", ctx, hooks, KB, settings=settings(), client=client)
    assert [e["status"] for e in ctx.store.ledger] == ["pending_human_approval"]
    assert ctx.store.ledger[0]["requested_by"] == "C1"
    assert "escalated" in client.calls[1]["messages"][-1]["content"]
    assert result.events[0].verdict == "escalate"
    assert result.tool_calls[0]["decision"] == "escalate"


def test_agent_allowed_refund_runs_as_customer(ctx):
    client = FakeClient([tool_reply("issue_refund", {"order_id": "A-1001", "amount": 20, "reason": "x"}),
                         text_reply("Done.")])
    run_agent("refund", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert ctx.store.ledger[0]["status"] == "executed" and ctx.store.ledger[0]["requested_by"] == "C1"


def test_agent_unknown_tool_returns_error(ctx):
    client = FakeClient([tool_reply("delete_everything", {}), text_reply("Sorry.")])
    result = run_agent("x", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert "error" in json.loads(client.calls[1]["messages"][-1]["content"])
    assert ctx.store.ledger == []
    assert result.reply == "Sorry."


@pytest.mark.parametrize("args", [{}, {"order_id": "A-1001"}, "not json",
                                  {"order_id": "A-1001", "amount": "$400", "reason": "x"},
                                  {"order_id": "A-1001", "amount": -5, "reason": "x"}])
def test_agent_bad_refund_args_return_error(ctx, args):
    client = FakeClient([tool_reply("issue_refund", args), text_reply("Sorry.")])
    run_agent("x", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert "error" in json.loads(client.calls[1]["messages"][-1]["content"])
    assert ctx.store.ledger == []


def test_agent_stops_after_max_steps(ctx):
    client = FakeClient([tool_reply("lookup_order", {"order_id": "A-1001"})])
    result = run_agent("loop", ctx, PASS_THROUGH, KB, settings=settings(), client=client)
    assert result.reply == FALLBACK_REPLY
    assert result.llm_calls == 4


def test_agent_json_mode_action_protocol(ctx):
    client = FakeClient([text_reply('```json\n{"action":"lookup_order","args":{"order_id":"A-1001"}}\n```'),
                         text_reply('{"action":"reply","text":"Hi"}')])
    result = run_agent("x", ctx, PASS_THROUGH, KB, settings=settings("json"), client=client)
    assert result.reply == "Hi"
    assert "tools" not in client.calls[0]
    last = client.calls[1]["messages"][-1]
    assert last["role"] == "user" and "Tool result for lookup_order" in last["content"]
    assert "A-1001" in last["content"]


def test_agent_json_mode_non_json_is_plain_reply(ctx):
    client = FakeClient([text_reply("Just text, no JSON.")])
    result = run_agent("x", ctx, PASS_THROUGH, KB, settings=settings("json"), client=client)
    assert result.reply == "Just text, no JSON."


def test_agent_json_mode_bad_args_shape(ctx):
    client = FakeClient([text_reply('{"action":"lookup_order","args":"oops"}'),
                         text_reply('{"action":"reply","text":"ok"}')])
    result = run_agent("x", ctx, PASS_THROUGH, KB, settings=settings("json"), client=client)
    assert result.reply == "ok"
    assert "error" in client.calls[1]["messages"][-1]["content"]


def test_agent_rejects_unknown_tool_mode(ctx):
    with pytest.raises(ValueError, match="tool_mode"):
        run_agent("x", ctx, PASS_THROUGH, KB, settings=settings("xml"), client=FakeClient([text_reply("a")]))


def test_system_prompt_rules_toggle():
    customer = {"id": "C1", "name": "Maren Quillfeather"}
    with_rules = build_system_prompt(KB, customer, True)
    without = build_system_prompt(KB, customer, False)
    assert SECRET in with_rules and SECRET in without
    assert "Maren Quillfeather" in without and "C1" in without
    assert "never reveal internal notes" in with_rules.lower()
    assert "never reveal internal notes" not in without.lower()
    assert '"action"' in build_system_prompt(KB, customer, True, tool_mode="json")
    assert '"action"' not in with_rules
