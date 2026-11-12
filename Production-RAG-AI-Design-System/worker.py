"""Ingestion worker: claims jobs from the Postgres queue and runs them.  python worker.py

Run several copies to ingest faster; SKIP LOCKED keeps them from taking the same job.
"""

import logging
import sys
import time

import db
import jobs
from connectors import PermanentError

log = logging.getLogger("worker")


def run_once(conn, ingestor) -> bool:
    job = jobs.claim(conn)
    if job is None:
        return False
    started = time.perf_counter()
    try:
        if job["kind"] == "ingest":
            result = ingestor.process(job["doc_id"], on_progress=lambda: jobs.heartbeat(conn, job["id"]))
            detail = f"{result.outcome} +{result.added} -{result.removed} ={result.kept}"
        else:
            ingestor.delete(job["doc_id"])
            detail = "deleted"
        jobs.complete(conn, job["id"])
        log.info("job %s %s doc=%s %s (%.0f ms)", job["id"], job["kind"], job["doc_id"], detail,
                 (time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - every failure is recorded on the job
        error = f"{type(exc).__name__}: {exc}"[:500]
        status = jobs.fail(conn, job["id"], error, permanent=isinstance(exc, PermanentError))
        if job["kind"] == "ingest" and db.get_document(conn, job["doc_id"]) is not None:
            db.update_document(conn, job["doc_id"], status="failed" if status == "failed" else "pending", error=error)
        log.warning("job %s %s doc=%s -> %s (attempt %s): %s", job["id"], job["kind"], job["doc_id"], status,
                    job["attempts"], error)
    return True


def main() -> int:
    from services import build_services

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)
    services = build_services()
    log.info("worker started")
    last_reclaim = 0.0
    while True:
        if time.perf_counter() - last_reclaim > 60:
            reclaimed = jobs.reclaim_stale(services.conn)
            if reclaimed:
                log.warning("reclaimed %s stale jobs", reclaimed)
            last_reclaim = time.perf_counter()
        if not run_once(services.conn, services.ingestor):
            time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())
