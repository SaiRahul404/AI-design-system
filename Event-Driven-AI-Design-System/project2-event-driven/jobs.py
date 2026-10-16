"""Job store + event stream, backed by Redis.

Two Redis structures do all the work:
  * job:<id>        a HASH holding the job's state (queued/processing/done/failed)
  * summarize-jobs  a STREAM: the queue of "please summarize job <id>" events.
                    Workers read it through a CONSUMER GROUP, so each event goes
                    to exactly one worker, and un-acked events can be reclaimed.
  * summarize-dlq   a STREAM: the dead-letter queue for jobs that kept failing.
"""

import os
import time
import uuid
from pathlib import Path

import redis
from dotenv import load_dotenv

STREAM = "summarize-jobs"
GROUP = "summarizers"
DLQ_STREAM = "summarize-dlq"
SOCKET_TIMEOUT_S = 10


def job_key(job_id: str) -> str:
    return f"job:{job_id}"


def get_redis() -> redis.Redis:
    load_dotenv(Path(__file__).parent / ".env")
    # Explicit socket timeout: must be longer than the worker's blocking read (worker.BLOCK_MS).
    return redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6380/0"), decode_responses=True,
                                socket_timeout=SOCKET_TIMEOUT_S)


def ensure_group(r: redis.Redis) -> None:
    try:
        r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):  # group already exists -> fine
            raise


def enqueue_job(r: redis.Redis, text: str) -> str:
    job_id = uuid.uuid4().hex
    # 1) record the job's state, 2) publish the event. (A production system would
    # make these atomic, e.g. with the transactional-outbox pattern.)
    r.hset(job_key(job_id), mapping={"status": "queued", "text": text, "attempts": 0, "created_at": time.time()})
    r.xadd(STREAM, {"job_id": job_id})
    return job_id


def get_job(r: redis.Redis, job_id: str) -> dict | None:
    return r.hgetall(job_key(job_id)) or None


def mark_processing(r: redis.Redis, job_id: str) -> int:
    r.hset(job_key(job_id), "status", "processing")
    return r.hincrby(job_key(job_id), "attempts", 1)


def mark_done(r: redis.Redis, job_id: str, summary: str) -> None:
    r.hset(job_key(job_id), mapping={"status": "done", "summary": summary, "finished_at": time.time()})


def mark_failed(r: redis.Redis, job_id: str, error: str) -> None:
    r.hset(job_key(job_id), mapping={"status": "failed", "error": error, "finished_at": time.time()})
    attempts = r.hget(job_key(job_id), "attempts")
    r.xadd(DLQ_STREAM, {"job_id": job_id, "error": error, "attempts": attempts})


def queue_stats(r: redis.Redis) -> dict:
    return {
        "stream_length": r.xlen(STREAM),
        "pending": r.xpending(STREAM, GROUP)["pending"],
        "dlq_length": r.xlen(DLQ_STREAM),
    }
