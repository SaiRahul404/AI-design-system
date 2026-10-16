import fakeredis
import pytest

from jobs import enqueue_job, ensure_group, get_job, mark_failed, mark_processing, queue_stats


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_group(client)
    return client


def test_enqueue_creates_queued_job_and_stream_entry(r):
    job_id = enqueue_job(r, "some text")

    job = get_job(r, job_id)
    assert job["status"] == "queued"
    assert job["attempts"] == "0"
    assert queue_stats(r)["stream_length"] == 1


def test_mark_processing_increments_attempts(r):
    job_id = enqueue_job(r, "some text")

    assert mark_processing(r, job_id) == 1
    assert mark_processing(r, job_id) == 2


def test_mark_failed_writes_dlq(r):
    job_id = enqueue_job(r, "some text")

    mark_failed(r, job_id, "ChaosError: boom")

    assert get_job(r, job_id)["status"] == "failed"
    assert queue_stats(r)["dlq_length"] == 1


def test_ensure_group_twice_is_safe(r):
    ensure_group(r)  # second call must not raise BUSYGROUP


def test_get_unknown_job_is_none(r):
    assert get_job(r, "does-not-exist") is None
