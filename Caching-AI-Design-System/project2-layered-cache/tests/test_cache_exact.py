import fakeredis
import pytest

from cache import entry_id, exact_get, normalize, record, store

ENTRY = {"question": "What is your refund policy?", "answer": "30 days.",
         "primary_topic": "refunds", "topics": ["refunds", "cancellations"]}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


def test_normalize_variants_equal():
    variants = ["What is your refund policy?", "  what is YOUR refund   policy ", "what is your refund policy!!"]

    assert len({normalize(v) for v in variants}) == 1
    assert len({entry_id(v) for v in variants}) == 1


def test_exact_hit_after_store(r):
    store(r, "What is your refund policy?", ENTRY, ttl_s=60)

    assert exact_get(r, "  WHAT IS YOUR REFUND POLICY?? ") == ENTRY


def test_exact_miss_for_different_question(r):
    store(r, "What is your refund policy?", ENTRY, ttl_s=60)

    assert exact_get(r, "How do refunds work?") is None


def test_store_sets_ttl(r):
    eid = store(r, "What is your refund policy?", ENTRY, ttl_s=60)

    assert 0 < r.ttl(f"cache:exact:{eid}") <= 60


def test_store_tags_topics(r):
    eid = store(r, "What is your refund policy?", ENTRY, ttl_s=60)

    assert r.sismember("cache:tag:refunds", eid)
    assert r.sismember("cache:tag:cancellations", eid)


def test_record_counts(r):
    record(r, "exact_hits")
    record(r, "exact_hits")

    assert r.hget("cache:stats", "exact_hits") == "2"
