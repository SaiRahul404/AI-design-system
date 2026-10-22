import fakeredis
import pytest

from pipeline import (STAGES, Context, PermanentError, check_reclaim_is_safe, process_event, read_next, reclaim_one,
                      with_retries)
from store import DLQ, EMBEDDED, EXTRACTED, UPLOADED, create_document, ensure_groups, get_doc, update_doc


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(client)
    return client


@pytest.fixture
def doc_id(r, tmp_path):
    return create_document(r, "refund-policy.md", b"Refunds within 30 days.", tmp_path)


CTX = Context(retry=lambda fn: fn(), heartbeat=lambda: None)


def noop(r, doc_id, ctx):
    pass


def test_success_publishes_next_event_and_sets_status(r, doc_id):
    assert process_event(r, STAGES["extract"], doc_id, noop, CTX) == "done"
    assert r.xrange(EXTRACTED)[-1][1] == {"doc_id": doc_id}
    doc = get_doc(r, doc_id)
    assert doc["status"] == "extracted"
    assert doc["done_extract"] == "1"
    assert float(doc["extract_done_at"]) > 0


def test_second_delivery_is_skipped_and_publishes_nothing(r, doc_id):
    process_event(r, STAGES["extract"], doc_id, noop, CTX)
    calls = []
    assert process_event(r, STAGES["extract"], doc_id, lambda *a: calls.append(1), CTX) == "skipped"
    assert calls == []
    assert r.xlen(EXTRACTED) == 1


class NoBarePublish(fakeredis.FakeRedis):
    """Fails if a stage publishes its next event on its own, outside one transaction with the done flag."""

    def xadd(self, name, *args, **kwargs):
        if name in (EXTRACTED, EMBEDDED):
            raise AssertionError(f"{name} published outside the transaction that marks the stage done")
        return super().xadd(name, *args, **kwargs)


def test_next_event_and_done_flag_are_written_together(tmp_path):
    # If they were separate, (a) a crash in between re-publishes the next event when redelivered, and
    # (b) a fast downstream worker could set 'searchable' just before we overwrite it with 'embedded'.
    r = NoBarePublish(decode_responses=True)
    ensure_groups(r)
    doc_id = create_document(r, "a.md", b"x", tmp_path)
    assert process_event(r, STAGES["embed"], doc_id, noop, CTX) == "done"
    assert r.xrange(EMBEDDED)[-1][1] == {"doc_id": doc_id}
    doc = get_doc(r, doc_id)
    assert doc["status"] == "embedded" and doc["done_embed"] == "1"


def test_missing_document_is_skipped(r):
    assert process_event(r, STAGES["extract"], "nope", noop, CTX) == "skipped"


def test_permanent_error_dead_letters_with_user_message(r, doc_id):
    def broken(r, doc_id, ctx):
        raise PermanentError("The file is empty.")

    assert process_event(r, STAGES["extract"], doc_id, broken, CTX) == "failed"
    doc = get_doc(r, doc_id)
    assert doc["status"] == "failed"
    assert doc["error"] == "The file is empty."
    assert doc["failed_stage"] == "extract"
    assert r.xrange(DLQ)[-1][1]["stage"] == "extract"
    assert r.xlen(EXTRACTED) == 0


def test_unexpected_error_gets_generic_user_message(r, doc_id):
    def broken(r, doc_id, ctx):
        raise RuntimeError("boom")

    process_event(r, STAGES["embed"], doc_id, broken, CTX)
    assert get_doc(r, doc_id)["error"] == "Something went wrong while embedding."


def test_summary_failure_keeps_document_status(r, doc_id):
    update_doc(r, doc_id, status="searchable")

    def broken(r, doc_id, ctx):
        raise RuntimeError("llm down")

    assert process_event(r, STAGES["summary"], doc_id, broken, CTX) == "failed"
    doc = get_doc(r, doc_id)
    assert doc["status"] == "searchable"
    assert "llm down" in doc["summary_error"]
    assert r.xrange(DLQ)[-1][1]["stage"] == "summary"


def test_with_retries_backs_off_then_succeeds():
    sleeps, retries, calls = [], [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("transient")
        return "ok"

    result = with_retries(flaky, max_attempts=3, base_delay_s=1.0, sleep_fn=sleeps.append,
                          on_retry=lambda attempt, exc: retries.append(attempt))
    assert result == "ok"
    assert sleeps == [1.0, 2.0]
    assert retries == [1, 2]


def test_with_retries_gives_up_after_max_attempts():
    with pytest.raises(RuntimeError):
        with_retries(lambda: (_ for _ in ()).throw(RuntimeError("down")), max_attempts=3, base_delay_s=1.0,
                     sleep_fn=lambda s: None, on_retry=lambda a, e: None)


def test_with_retries_does_not_retry_permanent_error():
    calls = []

    def bad():
        calls.append(1)
        raise PermanentError("nope")

    with pytest.raises(PermanentError):
        with_retries(bad, max_attempts=3, base_delay_s=1.0, sleep_fn=lambda s: None, on_retry=lambda a, e: None)
    assert calls == [1]


def test_read_next_recreates_groups_after_flush(r):
    r.flushdb()
    assert read_next(r, STAGES["extract"], "w1", reclaim_idle_ms=60000, block_ms=1) == []
    assert {g["name"] for g in r.xinfo_groups(UPLOADED)} == {"extract"}


def test_read_next_returns_new_event(r, doc_id):
    [(message_id, got)] = read_next(r, STAGES["extract"], "w1", reclaim_idle_ms=60000, block_ms=1)
    assert got == doc_id


def test_reclaim_takes_over_idle_event(r, doc_id):
    r.xreadgroup("extract", "dead", {UPLOADED: ">"}, count=1)
    message_id, got = reclaim_one(r, STAGES["extract"], "w2", min_idle_ms=0)
    assert got == doc_id


def test_check_reclaim_is_safe_exits_when_too_low():
    with pytest.raises(SystemExit):
        check_reclaim_is_safe(1000, max_attempts=3, base_delay_s=1.0, call_timeout_s=30)
    check_reclaim_is_safe(120000, max_attempts=3, base_delay_s=1.0, call_timeout_s=30)
