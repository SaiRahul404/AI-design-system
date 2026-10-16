import fakeredis
import httpx
import openai
import pytest

from jobs import GROUP, STREAM, enqueue_job, ensure_group, get_job, mark_done, queue_stats
from llm import ChaosError
from worker import process_job, reclaim_one


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_group(client)
    return client


class FlakyLLM:
    """Fails `failures` times with `error`, then succeeds."""

    def __init__(self, failures=0, error=None):
        self.failures = failures
        self.error = error or ChaosError("chaos: simulated LLM failure")
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "short summary"


def run(r, job_id, llm):
    sleeps = []
    outcome = process_job(r, job_id, summarize_fn=llm, sleep_fn=sleeps.append, max_attempts=3, base_delay_s=1.0)
    return outcome, sleeps


def test_success_marks_done(r):
    job_id = enqueue_job(r, "text")

    outcome, sleeps = run(r, job_id, FlakyLLM())

    assert outcome == "done"
    assert get_job(r, job_id)["summary"] == "short summary"
    assert sleeps == []


def test_retries_then_succeeds(r):
    job_id = enqueue_job(r, "text")

    outcome, sleeps = run(r, job_id, FlakyLLM(failures=2))

    assert outcome == "done"
    assert get_job(r, job_id)["attempts"] == "3"
    assert sleeps == [1.0, 2.0]


def test_exhausted_retries_go_to_dlq(r):
    job_id = enqueue_job(r, "text")

    outcome, sleeps = run(r, job_id, FlakyLLM(failures=99))

    assert outcome == "failed"
    assert get_job(r, job_id)["status"] == "failed"
    assert queue_stats(r)["dlq_length"] == 1
    assert sleeps == [1.0, 2.0]


def test_non_retryable_goes_straight_to_dlq(r):
    job_id = enqueue_job(r, "text")
    request = httpx.Request("POST", "http://litellm.local/chat/completions")
    auth_error = openai.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)

    outcome, sleeps = run(r, job_id, FlakyLLM(failures=99, error=auth_error))

    assert outcome == "failed"
    assert get_job(r, job_id)["attempts"] == "1"
    assert sleeps == []


def test_done_job_is_skipped(r):
    job_id = enqueue_job(r, "text")
    mark_done(r, job_id, "already summarized")
    llm = FlakyLLM()

    outcome, _ = run(r, job_id, llm)

    assert outcome == "skipped"
    assert llm.calls == 0


def test_reclaim_picks_up_unacked_message(r):
    job_id = enqueue_job(r, "text")
    r.xreadgroup(GROUP, "dead", {STREAM: ">"}, count=1)  # a worker takes it... and dies (never acks)

    claimed = reclaim_one(r, "w2", min_idle_ms=0)

    assert claimed is not None
    assert claimed[1] == job_id


def test_reclaim_returns_none_when_nothing_pending(r):
    assert reclaim_one(r, "w2", min_idle_ms=0) is None


def test_reclaim_threshold_too_low_refuses_to_start():
    from worker import check_reclaim_is_safe

    with pytest.raises(SystemExit, match="RECLAIM_IDLE_MS"):
        check_reclaim_is_safe(60000, max_attempts=3, base_delay_s=1.0, llm_timeout_s=30.0)  # needs > 93s
    check_reclaim_is_safe(120000, max_attempts=3, base_delay_s=1.0, llm_timeout_s=30.0)  # ok


def test_blocking_read_is_shorter_than_socket_timeout():
    # Regression: redis-py 8 defaults to a 5s socket timeout; XREADGROUP block=5000
    # timed out at the socket and crashed every idle worker.
    import worker
    from jobs import get_redis

    socket_timeout = get_redis().connection_pool.connection_kwargs["socket_timeout"]

    assert socket_timeout is not None
    assert worker.BLOCK_MS / 1000 < socket_timeout


def test_reclaim_check_counts_chaos_extra_latency():
    # Review finding: with 30s chaos latency a healthy worker can hold a job ~183s,
    # so 120s reclaim would steal a live job.
    from worker import check_reclaim_is_safe

    with pytest.raises(SystemExit, match="RECLAIM_IDLE_MS"):
        check_reclaim_is_safe(120000, max_attempts=3, base_delay_s=1.0, llm_timeout_s=30.0, chaos_extra_latency_s=30.0)


def test_read_next_survives_flushdb(r):
    # Review finding: FLUSHDB deletes the consumer group; the worker must recreate it, not crash.
    from worker import read_next

    r.flushdb()

    assert read_next(r, "w1", reclaim_idle_ms=120000, block_ms=10) == []
    job_id = enqueue_job(r, "text")
    batch = read_next(r, "w1", reclaim_idle_ms=120000, block_ms=10)
    assert [job for _mid, job in batch] == [job_id]
