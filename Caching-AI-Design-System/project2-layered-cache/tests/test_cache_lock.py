import threading
import time

import fakeredis
import pytest

from cache import acquire_lock, release_lock, store, wait_for_entry

Q = "Do you ship to Mexico?"
ENTRY = {"question": Q, "answer": "No, US and Canada only.", "primary_topic": "shipping", "topics": ["shipping"]}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


def test_only_one_request_gets_the_lock(r):
    first = acquire_lock(r, Q, ttl_ms=5000)
    second = acquire_lock(r, "  do you SHIP to mexico ", ttl_ms=5000)  # same normalized question

    assert first is not None
    assert second is None


def test_lock_expires_so_a_crashed_holder_cannot_block_forever(r):
    acquire_lock(r, Q, ttl_ms=5000)

    assert 0 < r.pttl(next(iter(r.keys("cache:lock:*")))) <= 5000


def test_release_lock_only_by_its_owner(r):
    token = acquire_lock(r, Q, ttl_ms=5000)

    release_lock(r, Q, "someone-else")
    assert acquire_lock(r, Q, ttl_ms=5000) is None  # still held

    release_lock(r, Q, token)
    assert acquire_lock(r, Q, ttl_ms=5000) is not None  # free again


def test_wait_for_entry_returns_once_the_answer_is_stored(r):
    acquire_lock(r, Q, ttl_ms=5000)  # another request is asking the LLM
    threading.Timer(0.2, lambda: store(r, Q, ENTRY, ttl_s=60)).start()

    started = time.perf_counter()
    entry = wait_for_entry(r, Q, timeout_s=2.0, poll_s=0.02)

    assert entry == ENTRY
    assert time.perf_counter() - started < 1.0


def test_wait_for_entry_gives_up_after_timeout(r):
    acquire_lock(r, Q, ttl_ms=5000)  # held, but its holder never answers
    started = time.perf_counter()

    assert wait_for_entry(r, Q, timeout_s=0.2, poll_s=0.02) is None
    assert time.perf_counter() - started >= 0.2


def test_wait_stops_early_when_lock_released_without_answer(r):
    # If the lock holder's LLM call failed, waiters should not wait the full timeout.
    token = acquire_lock(r, Q, ttl_ms=5000)
    threading.Timer(0.1, lambda: release_lock(r, Q, token)).start()

    started = time.perf_counter()
    assert wait_for_entry(r, Q, timeout_s=3.0, poll_s=0.02) is None
    assert time.perf_counter() - started < 1.0
