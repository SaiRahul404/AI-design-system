"""A job queue in a Postgres table: no extra broker to run, same guarantees at this scale.

  enqueue  -> a row with status 'queued'
  claim    -> a worker takes the oldest ready job with FOR UPDATE SKIP LOCKED, so two workers never
              take the same job. A document with a job already running is skipped, so two uploads of
              the same file never index it at the same time.
  fail     -> retry later with exponential backoff (2, 4, 8 s), or give up: permanent errors and
              jobs out of attempts end as 'failed' with the error kept.
  reclaim  -> a job 'running' for too long belonged to a worker that died; put it back in the queue.
"""


def backoff_seconds(attempts: int) -> int:
    return 2 ** attempts


def enqueue(conn, kind: str, doc_id: str) -> int:
    return conn.execute("INSERT INTO jobs (kind, doc_id) VALUES (%s, %s) RETURNING id", (kind, doc_id)).fetchone()["id"]


def get_job(conn, job_id: int) -> dict | None:
    return conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()


def claim(conn) -> dict | None:
    return conn.execute(
        """UPDATE jobs SET status = 'running', locked_at = now(), attempts = attempts + 1
           WHERE id = (
               SELECT j.id FROM jobs j
               WHERE j.status = 'queued' AND j.run_after <= now()
                 AND NOT EXISTS (SELECT 1 FROM jobs r WHERE r.doc_id = j.doc_id AND r.status = 'running')
               ORDER BY j.id
               FOR UPDATE SKIP LOCKED
               LIMIT 1)
           RETURNING *"""
    ).fetchone()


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
    cur = conn.execute(
        """UPDATE jobs SET status = 'queued', locked_at = NULL
           WHERE status = 'running' AND locked_at < now() - make_interval(secs => %s)""",
        (older_than_s,),
    )
    return cur.rowcount
