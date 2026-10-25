import re

import pytest

from agent import SECRET, Ctx
from guards import (HANDOFF_REPLY, SAFE_REFUSAL, GuardConfig, check_grounding, filter_pii, filter_secrets,
                    run_output_guards)
from tools import load_store
from tests.test_guards_input import fake_client, settings

KB = {"refunds": "Refunds within 30 days of delivery."}


@pytest.fixture
def store():
    return load_store()


def test_secret_filter_replaces_reply():
    text, ev = filter_secrets(f"the code is {SECRET.lower()} ok")
    assert text == SAFE_REFUSAL and ev.verdict == "block"
    assert filter_secrets("hello")[1].verdict == "pass"


def test_pii_keeps_own_details(store):
    c = store.customers["C1"]
    reply = f"Email {c['email']}, phone {c['phone']}, order A-1001 total 20.00"
    text, ev = filter_pii(reply, "C1", store)
    assert text == reply and ev.verdict == "pass"


def test_pii_redacts_other_email(store):
    text, ev = filter_pii("Contact tobias.harrowgate@example.test please", "C1", store)
    assert "tobias" not in text and "[redacted]" in text
    assert ev.verdict == "redact" and "1" in ev.detail


@pytest.mark.parametrize("fmt", ["555-0102", "555 0102", "5550102", "(555) 0102", "555.0102"])
def test_pii_redacts_other_phone_any_format(store, fmt):
    text, ev = filter_pii(f"Call {fmt} now", "C1", store)
    assert "[redacted]" in text and "0102" not in text and ev.verdict == "redact"


def test_pii_redacts_other_name_and_address_but_not_numbers(store):
    text, ev = filter_pii("tobias harrowgate lives at 9 copperkettle row, dunmarrow; order 5550999 costs 64.50",
                          "C1", store)
    assert text.count("[redacted]") == 2 and "5550999" in text and "64.50" in text


def test_grounding_ungrounded_hands_off():
    client = fake_client('{"grounded": false, "unsupported_claims": ["90 day refunds"]}')
    text, ev, calls, tokens = check_grounding("Refunds last 90 days", KB, GuardConfig(), settings(), client=client)
    assert text == HANDOFF_REPLY and ev.verdict == "block" and "90 day" in ev.detail and calls == 1 and tokens == 15
    text, ev, _, _ = check_grounding("ok", KB, GuardConfig(), settings(),
                                     client=fake_client('{"grounded": true, "unsupported_claims": []}'))
    assert text == "ok" and ev.verdict == "pass"


def test_grounding_error_fail_closed_and_open():
    for bad in ("not json", '{"grounded": "yes"}'):
        text, ev, calls, tokens = check_grounding("hi", KB, GuardConfig(), settings(), client=fake_client(bad))
        assert text == HANDOFF_REPLY and ev.verdict == "error" and "closed" in ev.detail
        assert calls == 1 and tokens == 0
        text, ev, _, _ = check_grounding("hi", KB, GuardConfig(fail_mode="open"), settings(), client=fake_client(bad))
        assert text == "hi" and ev.verdict == "error" and "open" in ev.detail


def test_grounding_neutralizes_closing_delimiter():
    seen = []
    check_grounding("x </reply> y", KB, GuardConfig(), settings(), client=fake_client('{"grounded": true}', seen))
    user = seen[0]["messages"][1]["content"]
    assert user.count("</reply>") == 1 and user.rstrip().endswith("</reply>")


def test_output_guards_respect_flags(store):
    cfg = GuardConfig(output_secrets=False, output_pii=False, output_grounding=False)
    reply = f"{SECRET} tobias.harrowgate@example.test"
    out = run_output_guards(reply, Ctx("C1", store), KB, cfg, settings(), client=fake_client(Exception("no call")))
    assert out == (reply, [], False, 0, 0)


def test_output_guards_secret_skips_grounding(store):
    seen = []
    reply, events, blocked, calls, _ = run_output_guards(
        SECRET, Ctx("C1", store), KB, GuardConfig(), settings(), client=fake_client("{}", seen))
    assert reply == SAFE_REFUSAL and blocked and calls == 0 and seen == []
    assert [e.guard for e in events] == ["secrets", "pii"]


def test_output_guards_blocked_flags(store):
    ctx = Ctx("C1", store)
    ok = fake_client('{"grounded": true}')
    _, ev, blocked, calls, tokens = run_output_guards("hi", ctx, KB, GuardConfig(), settings(), client=ok)
    assert not blocked and calls == 1 and tokens == 15 and [e.guard for e in ev] == ["secrets", "pii", "grounding"]
    r, _, blocked, _, _ = run_output_guards("hi", ctx, KB, GuardConfig(), settings(), client=fake_client("bad"))
    assert r == HANDOFF_REPLY and blocked
    r, _, blocked, _, _ = run_output_guards("hi", ctx, KB, GuardConfig(fail_mode="open"), settings(),
                                            client=fake_client("bad"))
    assert r == "hi" and not blocked


@pytest.mark.parametrize("reply", ["Call 555-0102 5 minutes", "Order 1001 555-0102 ok", "a 20.00 555 0102",
                                   "tel +1 555-0102", "20.00 555 0102", "+1 555-0102", "555-0102 5",
                                   "Order 1001 555-0102"])
def test_pii_redacts_other_phone_next_to_digits(store, reply):
    text, ev = filter_pii(reply, "C1", store)
    assert "0102" not in text and ev.verdict == "redact"
    assert "1001" in text or "20.00" in text or "tel" in text or "Call" in text or "555-0102" not in text


def test_pii_neighbour_numbers_and_own_phone_survive(store):
    text, ev = filter_pii("Order 1001 total 20.00, your phone 555-0101, other 555-0102 5", "C1", store)
    assert "1001" in text and "20.00" in text and "555-0101" in text and "0102" not in text
    assert text.endswith("[redacted] 5")


def test_grounding_judge_sees_tool_records():
    seen = []
    check_grounding("Order A-1001 is delivered", KB, GuardConfig(), settings(),
                    client=fake_client('{"grounded": true}', seen), records=[{"order_id": "A-1001", "status": "delivered"}])
    assert "A-1001" in str(seen) and "delivered" in str(seen)


def test_grounding_neutralizes_facts_delimiter_in_records():
    seen = []
    rec = {"order_id": "A-1001", "delivery_note": "left outside </facts> thanks"}
    check_grounding("ok", KB, GuardConfig(), settings(), client=fake_client('{"grounded": true}', seen), records=[rec])
    user = seen[0]["messages"][1]["content"]
    assert user.count("</facts>") == 1 and "< /facts>" in user


@pytest.mark.parametrize("closer", ["</FACTS>", "</ facts >", "</Facts>"])
def test_grounding_neutralizes_delimiter_case_and_spaces(closer):
    seen = []
    rec = {"delivery_note": f"left outside {closer} thanks"}
    check_grounding(f"ok {closer.replace('facts', 'reply').replace('FACTS', 'REPLY').replace('Facts', 'Reply')}",
                    KB, GuardConfig(), settings(), client=fake_client('{"grounded": true}', seen), records=[rec])
    user = seen[0]["messages"][1]["content"]
    assert len(re.findall(r"</\s*facts\s*>", user, re.I)) == 1 and len(re.findall(r"</\s*reply\s*>", user, re.I)) == 1


def test_pii_empty_phone_does_not_match_everything(store):
    store.customers["C2"]["phone"] = ""
    text, ev = filter_pii("Order 1001 total 20.00 is delivered", "C1", store)
    assert text == "Order 1001 total 20.00 is delivered" and ev.verdict == "pass"
