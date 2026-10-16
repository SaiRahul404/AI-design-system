"""Project 2 worker: consumes job events and does the slow LLM work.

Run one or more, each in its own terminal:
    .venv\\Scripts\\python worker.py --name w1
    .venv\\Scripts\\python worker.py --name w2

What each piece teaches:
  * consumer group  -> every event goes to exactly ONE worker; add workers to scale
  * XACK            -> an event is only "done" once the worker says so
  * retries+backoff -> transient LLM failures don't lose work
  * dead-letter     -> permanent failures are parked, not dropped
  * idempotency     -> a duplicate/reclaimed event for a finished job is skipped
  * XAUTOCLAIM      -> events held by a crashed worker are taken over
"""

import argparse
import os
import sys
import time

import redis

from jobs import GROUP, STREAM, ensure_group, get_job, get_redis, mark_done, mark_failed, mark_processing
from llm import get_settings, is_retryable, summarize

REDIS_DOWN = "Redis unavailable - run: docker compose up -d"
BLOCK_MS = 2000  # how long one read waits for new jobs; must stay below jobs.SOCKET_TIMEOUT_S


def process_job(r, job_id: str, summarize_fn=summarize, sleep_fn=time.sleep,
                max_attempts: int = 3, base_delay_s: float = 1.0) -> str:
    job = get_job(r, job_id)
    if job is None or job["status"] in ("done", "failed"):
        return "skipped"  # idempotency: already handled, don't pay for the LLM twice

    while True:
        attempt = mark_processing(r, job_id)
        try:
            mark_done(r, job_id, summarize_fn(job["text"]))
            return "done"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if not is_retryable(exc) or attempt >= max_attempts:
                mark_failed(r, job_id, error)
                return "failed"
            delay = base_delay_s * 2 ** (attempt - 1)
            print(f"    job {job_id[:8]} attempt {attempt} failed ({error}); retrying in {delay:g}s", flush=True)
            sleep_fn(delay)


def reclaim_one(r, consumer: str, min_idle_ms: int) -> tuple[str, str] | None:
    """Take over one event that another (probably dead) worker never acked."""
    _next, messages, *_ = r.xautoclaim(STREAM, GROUP, consumer, min_idle_time=min_idle_ms, start_id="0-0", count=1)
    for message_id, fields in messages:
        if fields:  # None/empty if the entry was deleted from the stream
            return message_id, fields["job_id"]
    return None


def check_reclaim_is_safe(reclaim_idle_ms: int, max_attempts: int, base_delay_s: float, llm_timeout_s: float,
                          chaos_extra_latency_s: float = 0.0) -> None:
    # A live worker can hold a job for (all LLM timeouts + chaos delays + all backoffs).
    # Reclaiming sooner would let a second worker "steal" a job that is still being worked on.
    worst_case_s = ((llm_timeout_s + chaos_extra_latency_s) * max_attempts
                    + base_delay_s * (2 ** (max_attempts - 1) - 1))
    if reclaim_idle_ms / 1000 <= worst_case_s:
        sys.exit(f"RECLAIM_IDLE_MS={reclaim_idle_ms} is too low: a healthy worker may hold a job "
                 f"for up to {worst_case_s:.0f}s. Set it above {worst_case_s * 1000:.0f}.")


def read_next(r, name: str, reclaim_idle_ms: int, block_ms: int = BLOCK_MS) -> list[tuple[str, str]]:
    """Next (message_id, job_id) to work on: first any job abandoned by a dead worker, else a new one."""
    try:
        claimed = reclaim_one(r, name, reclaim_idle_ms)
        if claimed:
            print(f"[{name}] reclaimed {claimed[1][:8]} from a dead worker", flush=True)
            return [claimed]
        response = r.xreadgroup(GROUP, name, {STREAM: ">"}, count=1, block=block_ms)
    except redis.exceptions.ResponseError as exc:
        if "NOGROUP" not in str(exc):
            raise
        # The stream/group was deleted (e.g. FLUSHDB between experiments): recreate and carry on.
        print(f"[{name}] consumer group missing - recreating it", flush=True)
        ensure_group(r)
        return []
    return [(mid, fields["job_id"]) for _stream, entries in response for mid, fields in entries]


def run_worker(name: str) -> None:
    settings = get_settings()
    max_attempts = int(os.getenv("MAX_ATTEMPTS", "3"))
    base_delay_s = float(os.getenv("RETRY_BASE_DELAY_S", "1"))
    reclaim_idle_ms = int(os.getenv("RECLAIM_IDLE_MS", "120000"))
    check_reclaim_is_safe(reclaim_idle_ms, max_attempts, base_delay_s, settings.timeout_s,
                          settings.chaos_extra_latency_ms / 1000)

    r = get_redis()
    try:
        ensure_group(r)
    except redis.exceptions.ConnectionError:
        sys.exit(REDIS_DOWN)

    print(f"[{name}] waiting for jobs on '{STREAM}' (model={settings.model}, chaos={settings.chaos_failure_rate})", flush=True)
    while True:
        for message_id, job_id in read_next(r, name, reclaim_idle_ms):
            start = time.perf_counter()
            outcome = process_job(r, job_id, summarize_fn=lambda text: summarize(text, settings),
                                  max_attempts=max_attempts, base_delay_s=base_delay_s)
            r.xack(STREAM, GROUP, message_id)  # only now is the event considered handled
            attempts = (get_job(r, job_id) or {}).get("attempts", "?")
            print(f"[{name}] job {job_id[:8]} -> {outcome:<7} attempts={attempts} {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="w1", help="unique worker name (consumer name in the group)")
    run_worker(parser.parse_args().name)
