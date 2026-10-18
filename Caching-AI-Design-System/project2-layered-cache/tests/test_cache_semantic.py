import fakeredis
import pytest

from cache import clear, cosine, exact_get, invalidate_topic, record, semantic_get, stats, store

REFUNDS = {"question": "What is your refund policy?", "answer": "30 days.", "primary_topic": "refunds", "topics": ["refunds"]}
SHIPPING = {"question": "How long does shipping take?", "answer": "3-5 days.", "primary_topic": "shipping", "topics": ["shipping"]}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


def test_cosine_identical_is_one():
    assert cosine([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_cosine_orthogonal_is_zero():
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)


def test_semantic_hit_above_threshold(r):
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0, 0.0])

    hit = semantic_get(r, [0.95, 0.312, 0.0], threshold=0.90)

    assert hit is not None
    entry, similarity = hit
    assert entry == REFUNDS
    assert similarity == pytest.approx(0.95, abs=0.001)


def test_semantic_miss_below_threshold(r):
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0, 0.0])

    assert semantic_get(r, [0.95, 0.312, 0.0], threshold=0.97) is None


def test_semantic_picks_best_match(r):
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0])
    store(r, SHIPPING["question"], SHIPPING, ttl_s=60, vector=[0.0, 1.0])

    entry, _ = semantic_get(r, [0.1, 0.99], threshold=0.5)

    assert entry == SHIPPING


def test_semantic_skips_expired_entries(r):
    r.sadd("cache:vec_ids", "gone")  # its cache:vec:gone key already expired

    assert semantic_get(r, [1.0, 0.0], threshold=0.5) is None
    assert not r.sismember("cache:vec_ids", "gone")


def test_invalidate_topic_removes_tagged_only(r):
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0])
    store(r, SHIPPING["question"], SHIPPING, ttl_s=60, vector=[0.0, 1.0])

    assert invalidate_topic(r, "refunds") == 1

    assert exact_get(r, REFUNDS["question"]) is None
    assert semantic_get(r, [1.0, 0.0], threshold=0.9) is None
    assert exact_get(r, SHIPPING["question"]) == SHIPPING
    assert semantic_get(r, [0.0, 1.0], threshold=0.9) is not None


def test_clear_and_stats(r):
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0])
    record(r, "exact_hits")

    assert stats(r)["entries"] == 1
    assert stats(r)["exact_hits"] == 1
    assert stats(r)["semantic_hits"] == 0

    clear(r)

    assert stats(r)["entries"] == 0
    assert stats(r)["exact_hits"] == 0


def test_invalidate_counts_only_entries_that_still_existed(r):
    # Review finding: tag sets outlive their entries (no TTL), so "1 invalidated" was reported for nothing.
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60, vector=[1.0, 0.0])
    r.delete(*r.keys("cache:exact:*"), *r.keys("cache:vec:*"))  # as if the TTL had expired

    assert invalidate_topic(r, "refunds") == 0


def test_invalidate_keeps_ids_tagged_during_invalidation():
    # Review finding: deleting the whole tag set wiped ids added between reading and deleting it.
    class RacyRedis(fakeredis.FakeRedis):
        def smembers(self, name):
            members = super().smembers(name)
            if name == "cache:tag:refunds":
                super().sadd(name, "stored-meanwhile")  # another request tags a fresh entry right now
            return members

    r = RacyRedis(decode_responses=True)
    store(r, REFUNDS["question"], REFUNDS, ttl_s=60)

    invalidate_topic(r, "refunds")

    assert r.smembers("cache:tag:refunds") == {"stored-meanwhile"}
