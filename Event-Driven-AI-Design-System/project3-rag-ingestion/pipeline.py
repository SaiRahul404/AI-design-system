"""The pipeline: which stages exist, and the plumbing every stage worker shares.

Each stage is a consumer group reading one stream. It never calls the next stage;
it saves its work and PUBLISHES an event that the next stage happens to listen to.

What each piece teaches:
  * STAGES                -> a chain of events: uploaded -> extracted -> embedded -> searchable
  * consumer group        -> every event goes to exactly ONE worker of that stage; add workers per stage
  * process_event order   -> do the work, publish, mark done, then ack: a duplicate delivery is skipped
  * with_retries          -> transient failures are retried with backoff (per call: per chunk for embed)
  * PermanentError        -> errors retrying can't fix go straight to the dead-letter queue
  * dead_letter           -> failures are parked with stage + error, never dropped
  * heartbeat             -> a worker on a long document says "still alive" so it isn't reclaimed
  * reclaim_one           -> events held by a crashed worker are taken over (XAUTOCLAIM)
"""

import sys
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

import redis

import llm
from store import (EMBEDDED, EXTRACTED, UPLOADED, add_retry, dead_letter, ensure_groups, get_doc, publish,
                   update_doc)

T = TypeVar("T")
BLOCK_MS = 2000  # how long one read waits for new events; must stay below store.SOCKET_TIMEOUT_S


@dataclass(frozen=True)
class Stage:
    name: str                   # also the consumer group's name
    input_stream: str
    output_stream: str | None   # the event this stage publishes when done (None = end of the line)
    working_status: str | None  # document status while this stage works on it
    done_status: str | None     # document status once this stage is done


STAGES = {
    "extract": Stage("extract", UPLOADED, EXTRACTED, "extracting", "extracted"),
    "embed": Stage("embed", EXTRACTED, EMBEDDED, "embedding", "embedded"),
    "index": Stage("index", EMBEDDED, None, "indexing", "searchable"),
    # Fan-out add-on: a second group on doc-extracted. It doesn't change the document's status.
    "summary": Stage("summary", EXTRACTED, None, None, None),
}


class PermanentError(Exception):
    """A failure retrying can't fix (unreadable file, too long...). Its message is shown to users."""


def is_retryable(exc: Exception) -> bool:
    return not isinstance(exc, PermanentError) and llm.is_retryable(exc)


@dataclass
class Context:
    retry: Callable[[Callable[[], T]], T]  # wrap one risky call: retried with backoff
    heartbeat: Callable[[], None]          # "still working on it" between calls


Handler = Callable[[redis.Redis, str, Context], None]


def with_retries(fn: Callable[[], T], *, max_attempts: int, base_delay_s: float, sleep_fn,
                 on_retry: Callable[[int, Exception], None]) -> T:
    attempt = 1
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_attempts:
                raise
            on_retry(attempt, exc)
            sleep_fn(base_delay_s * 2 ** (attempt - 1))
            attempt += 1


def process_event(r: redis.Redis, stage: Stage, doc_id: str, handler: Handler, ctx: Context) -> str:
    doc = get_doc(r, doc_id)
    if doc is None or doc.get(f"done_{stage.name}"):
        return "skipped"  # idempotency: already handled (a duplicate or reclaimed event)

    if stage.working_status:
        update_doc(r, doc_id, status=stage.working_status)
    try:
        handler(r, doc_id, ctx)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        dead_letter(r, doc_id, stage.name, error)
        if stage.name == "summary":
            update_doc(r, doc_id, summary_error=error)  # an add-on failing never fails the document
        else:
            message = str(exc) if isinstance(exc, PermanentError) else f"Something went wrong while {stage.working_status}."
            update_doc(r, doc_id, status="failed", error=message, failed_stage=stage.name)
        return "failed"

    # Publish BEFORE marking done: if we crash in between, the event is redelivered and the
    # next stage skips the duplicate. The other order could lose the next event for good.
    if stage.output_stream:
        publish(r, stage.output_stream, doc_id)
    fields = {f"done_{stage.name}": 1, f"{stage.name}_done_at": time.time()}
    if stage.done_status:
        fields["status"] = stage.done_status
    update_doc(r, doc_id, **fields)
    return "done"


def make_context(r: redis.Redis, stage: Stage, consumer: str, message_id: str, doc_id: str, *,
                 max_attempts: int, base_delay_s: float, sleep_fn=time.sleep) -> Context:
    def on_retry(attempt: int, exc: Exception) -> None:
        add_retry(r, doc_id)
        delay = base_delay_s * 2 ** (attempt - 1)
        print(f"    {stage.name} {doc_id[:8]} attempt {attempt} failed ({type(exc).__name__}: {exc}); "
              f"retrying in {delay:g}s", flush=True)

    def retry(fn):
        return with_retries(fn, max_attempts=max_attempts, base_delay_s=base_delay_s, sleep_fn=sleep_fn,
                            on_retry=on_retry)

    def heartbeat() -> None:
        # Re-claiming our own event resets its idle time, so nobody takes it over while we're alive.
        r.xclaim(stage.input_stream, stage.name, consumer, min_idle_time=0, message_ids=[message_id], justid=True)

    return Context(retry=retry, heartbeat=heartbeat)


def reclaim_one(r: redis.Redis, stage: Stage, consumer: str, min_idle_ms: int) -> tuple[str, str] | None:
    """Take over one event that another (probably dead) worker of this stage never acked."""
    _next, messages, *_ = r.xautoclaim(stage.input_stream, stage.name, consumer, min_idle_time=min_idle_ms,
                                       start_id="0-0", count=1)
    for message_id, fields in messages:
        if fields:  # None/empty if the entry was deleted from the stream
            return message_id, fields["doc_id"]
    return None


def read_next(r: redis.Redis, stage: Stage, consumer: str, reclaim_idle_ms: int,
              block_ms: int = BLOCK_MS) -> list[tuple[str, str]]:
    """Next (message_id, doc_id): first any event abandoned by a dead worker, else a new one."""
    try:
        claimed = reclaim_one(r, stage, consumer, reclaim_idle_ms)
        if claimed:
            print(f"[{consumer}] reclaimed {claimed[1][:8]} from a dead worker", flush=True)
            return [claimed]
        response = r.xreadgroup(stage.name, consumer, {stage.input_stream: ">"}, count=1, block=block_ms)
    except redis.exceptions.ResponseError as exc:
        if "NOGROUP" not in str(exc):
            raise
        # The streams/groups were deleted (e.g. FLUSHDB between experiments): recreate and carry on.
        print(f"[{consumer}] consumer group missing - recreating it", flush=True)
        ensure_groups(r)
        return []
    return [(mid, fields["doc_id"]) for _stream, entries in response or [] for mid, fields in entries]


def check_reclaim_is_safe(reclaim_idle_ms: int, max_attempts: int, base_delay_s: float, call_timeout_s: float,
                          extra_delay_s: float = 0.0) -> None:
    # Between heartbeats a live worker can spend (all timeouts + delays + all backoffs) on ONE call.
    # Reclaiming sooner would let a second worker "steal" an event that is still being worked on.
    worst_case_s = ((call_timeout_s + extra_delay_s) * max_attempts
                    + base_delay_s * (2 ** (max_attempts - 1) - 1))
    if reclaim_idle_ms / 1000 <= worst_case_s:
        sys.exit(f"RECLAIM_IDLE_MS={reclaim_idle_ms} is too low: a healthy worker may spend up to "
                 f"{worst_case_s:.0f}s on one call. Set it above {worst_case_s * 1000:.0f}.")
