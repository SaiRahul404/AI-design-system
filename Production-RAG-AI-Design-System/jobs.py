"""A job queue in a Postgres table: no extra broker to run, same guarantees at this scale.

  enqueue   -> a row with status 'queued', owned by a tenant
  claim     -> a worker takes the oldest ready job with FOR UPDATE SKIP LOCKED, so two workers never
               take the same job. A document with a job already running is skipped, so two uploads of
               the same file never index it at the same time. Jobs out of attempts are never claimed.
  heartbeat -> a long job refreshes locked_at while it works, so it is not mistaken for a dead one
  fail      -> retry later with exponential backoff (2, 4, 8 s), or give up: permanent errors and
               jobs out of attempts end as 'failed' with the error kept.
  reclaim   -> a job 'running' with no heartbeat for too long belonged to a worker that died. It goes back
               to the queue, unless it is out of attempts: a document that crashes the worker every time
               must end 'failed', not crash-loop forever.
"""


def backoff_seconds(attempts: int) -> int:
    return 2 ** attempts


def enqueue(conn, kind: str, doc_id: str, tenant_id: str) -> int:
    return conn.execute("INSERT INTO jobs (kind, doc_id, tenant_id) VALUES (%s, %s, %s) RETURNING id",
                        (kind, doc_id, tenant_id)).fetchone()["id"]


def get_job(conn, job_id: int) -> dict | None:
    return conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()


def claim(conn) -> dict | None:
    return conn.execute(
        """UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
           WHERE id = (
               SELECT j.id FROM jobs j
               WHERE j.status = 'queued' AND j.run_after <= now() AND j.attempts < j.max_attempts
                 AND NOT EXISTS (SELECT 1 FROM jobs r WHERE r.doc_id = j.doc_id AND r.status = 'running')
               ORDER BY j.id
               FOR UPDATE SKIP LOCKED
               LIMIT 1)
           RETURNING *"""
    ).fetchone()


def heartbeat(conn, job_id: int) -> None:
    conn.execute("UPDATE jobs SET locked_at = now() WHERE id = %s AND status = 'running'", (job_id,))


def complete(conn, job_id: int) -> None:
    conn.execute("UPDATE jobs SET status = 'done', locked_at = NULL WHERE id = %s", (job_id,))


def fail(conn, job_id: int, error: str, permanent: bool) -> str:
    job = get_job(conn, job_id)
    give_up = permanent or job["attempts"] >= job["max_attempts"]
    if give_up:
        conn.execute("UPDATE jobs SET status = 'failed', last_error = %s, locked_at = NULL WHERE id = %s",
                     (error, job_id))
        return "failed"
    conn.execute(
        """UPDATE jobs SET status = 'queued', last_error = %s, locked_at = NULL,
                  run_after = now() + make_interval(secs => %s) WHERE id = %s""",
        (error, backoff_seconds(job["attempts"]), job_id),
    )
    return "queued"


def reclaim_stale(conn, older_than_s: int = 600) -> int:
    """Returns how many stale jobs were handled (requeued or given up)."""
    stale = "status = 'running' AND locked_at < now() - make_interval(secs => %s)"
    given_up = conn.execute(
        f"""UPDATE jobs SET status = 'failed', locked_at = NULL,
                   last_error = 'worker stopped responding on every attempt (crash or out of memory?)'
            WHERE {stale} AND attempts >= max_attempts RETURNING doc_id, kind""",
        (older_than_s,),
    ).fetchall()
    for job in given_up:
        if job["kind"] == "ingest":
            conn.execute("UPDATE documents SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
                         ("worker stopped responding on every attempt (crash or out of memory?)", job["doc_id"]))
    requeued = conn.execute(f"UPDATE jobs SET status = 'queued', locked_at = NULL WHERE {stale}",
                            (older_than_s,)).rowcount
    return len(given_up) + requeued
