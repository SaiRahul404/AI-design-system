import httpx
import pytest

import db
import jobs
from connectors import fetch as real_fetch
from connectors import fetch_url
from ingest import Ingestor
from vectorstore import acl_filter
from worker import run_once

pytestmark = pytest.mark.integration

SECTIONS = [f"# Section {i}\n\nParagraph {i} explains policy number {i} in detail." for i in range(5)]


def _write(tmp_path, name, text):
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return f


def _make_doc(pg, uri, kind="file", roles=("everyone",), tenant="A"):
    src = db.create_source(pg, tenant, "src", kind)
    return db.create_document(pg, src, tenant, "", str(uri), list(roles))


@pytest.fixture
def ingestor(pg, store, dense, sparse, settings):
    return Ingestor(pg, store, dense, sparse, settings)


def test_ingest_then_skip_unchanged(pg, store, ingestor, dense, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "\n\n".join(SECTIONS)))
    first = ingestor.process(doc)
    assert first.outcome == "indexed" and first.added == 5 and first.removed == 0
    row = db.get_document(pg, doc)
    assert row["status"] == "ready" and row["chunk_count"] == 5 and row["title"] == "Section 0"
    calls = dense.calls
    second = ingestor.process(doc)
    assert second.outcome == "skipped"
    assert dense.calls == calls
    assert store.count_doc(doc) == 5


def test_incremental_diff(pg, store, ingestor, tmp_path):
    path = _write(tmp_path, "p.md", "\n\n".join(SECTIONS))
    doc = _make_doc(pg, path)
    ingestor.process(doc)
    edited = list(SECTIONS)
    edited[2] = "# Section 2\n\nParagraph 2 was rewritten with new numbers."
    path.write_text("\n\n".join(edited), encoding="utf-8")
    res = ingestor.process(doc)
    assert (res.outcome, res.added, res.removed, res.kept) == ("indexed", 1, 1, 4)
    assert store.count_doc(doc) == 5
    ords = sorted(r["ordinal"] for r in db.get_chunks(pg, list(db.get_chunk_ids(pg, doc))).values())
    assert ords == [0, 1, 2, 3, 4]


def test_roles_only_change(pg, store, ingestor, dense, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "\n\n".join(SECTIONS)))
    ingestor.process(doc)
    db.update_document(pg, doc, roles=["hr"])
    assert ingestor.process(doc).outcome == "roles_updated"
    q = dense.embed(["policy number"])[0]
    assert store.search_dense(q, acl_filter("A", ["hr"]), 10)
    assert store.search_dense(q, acl_filter("A", ["eng"]), 10) == []


def test_delete_propagates(pg, store, ingestor, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "\n\n".join(SECTIONS)))
    ingestor.process(doc)
    ingestor.delete(doc)
    assert store.count_doc(doc) == 0
    assert db.get_chunk_ids(pg, doc) == set()
    assert db.get_document(pg, doc) is None


def test_process_no_text_fails(pg, ingestor, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "blank.md", "   \n\n  "))
    job = jobs.enqueue(pg, "ingest", doc, "A")
    assert run_once(pg, ingestor) is True
    row = db.get_document(pg, doc)
    assert row["status"] == "failed" and "no extractable text" in row["error"]
    j = pg.execute("SELECT * FROM jobs WHERE id = %s", (job,)).fetchone()
    assert j["status"] == "failed" and j["attempts"] == 1


def test_permanent_error_not_retried(pg, store, dense, sparse, settings):
    mock = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(404)))
    ing = Ingestor(pg, store, dense, sparse, settings,
                   fetch=lambda kind, uri: fetch_url(uri, client=mock) if kind == "url" else real_fetch(kind, uri))
    doc = _make_doc(pg, "https://example.com/gone", kind="url")
    job = jobs.enqueue(pg, "ingest", doc, "A")
    run_once(pg, ing)
    j = pg.execute("SELECT * FROM jobs WHERE id = %s", (job,)).fetchone()
    assert j["status"] == "failed" and j["attempts"] == 1
    assert db.get_document(pg, doc)["status"] == "failed"


def test_transient_error_retries_then_fails(pg, store, dense, sparse, settings):
    def flaky(kind, uri):
        raise RuntimeError("connection reset")

    ing = Ingestor(pg, store, dense, sparse, settings, fetch=flaky)
    doc = _make_doc(pg, "https://example.com/flaky", kind="url")
    job = jobs.enqueue(pg, "ingest", doc, "A")
    statuses = []
    for _ in range(3):
        pg.execute("UPDATE jobs SET run_after = now()")
        assert run_once(pg, ing) is True
        statuses.append(pg.execute("SELECT status FROM jobs WHERE id = %s", (job,)).fetchone()["status"])
    assert statuses == ["queued", "queued", "failed"]
    j = pg.execute("SELECT * FROM jobs WHERE id = %s", (job,)).fetchone()
    assert j["attempts"] == 3 and "connection reset" in j["last_error"]
    assert db.get_document(pg, doc)["status"] == "failed"


def test_retry_waits_for_backoff(pg, store, dense, sparse, settings):
    ing = Ingestor(pg, store, dense, sparse, settings, fetch=lambda k, u: (_ for _ in ()).throw(RuntimeError("x")))
    doc = _make_doc(pg, "https://example.com/x", kind="url")
    jobs.enqueue(pg, "ingest", doc, "A")
    run_once(pg, ing)
    assert run_once(pg, ing) is False  # run_after is 2 s in the future


def test_claim_skips_doc_with_running_job(pg, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "x"))
    first = jobs.enqueue(pg, "ingest", doc, "A")
    second = jobs.enqueue(pg, "ingest", doc, "A")
    assert jobs.claim(pg)["id"] == first
    assert jobs.claim(pg) is None
    jobs.complete(pg, first)
    assert jobs.claim(pg)["id"] == second


def test_reclaim_stale(pg, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "x"))
    job = jobs.enqueue(pg, "ingest", doc, "A")
    jobs.claim(pg)
    pg.execute("UPDATE jobs SET locked_at = now() - interval '20 minutes' WHERE id = %s", (job,))
    assert jobs.reclaim_stale(pg, older_than_s=600) == 1
    assert pg.execute("SELECT status FROM jobs WHERE id = %s", (job,)).fetchone()["status"] == "queued"


def test_delete_job_via_worker(pg, store, ingestor, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "\n\n".join(SECTIONS)))
    ingestor.process(doc)
    jobs.enqueue(pg, "delete", doc, "A")
    run_once(pg, ingestor)
    assert db.get_document(pg, doc) is None and store.count_doc(doc) == 0


def test_reclaim_gives_up_after_max_attempts(pg, tmp_path):
    # A document that crashes the worker never reaches fail(); reclaim must not requeue it forever.
    doc = _make_doc(pg, _write(tmp_path, "p.md", "x"))
    job = jobs.enqueue(pg, "ingest", doc, "A")
    pg.execute("UPDATE jobs SET attempts = max_attempts - 1 WHERE id = %s", (job,))
    jobs.claim(pg)                                    # attempt == max_attempts, then the worker dies
    pg.execute("UPDATE jobs SET locked_at = now() - interval '20 minutes' WHERE id = %s", (job,))
    assert jobs.reclaim_stale(pg, older_than_s=600) == 1
    j = jobs.get_job(pg, job)
    assert j["status"] == "failed" and "worker" in j["last_error"]
    assert db.get_document(pg, doc)["status"] == "failed"


def test_claim_skips_exhausted_jobs(pg, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "x"))
    job = jobs.enqueue(pg, "ingest", doc, "A")
    pg.execute("UPDATE jobs SET attempts = max_attempts WHERE id = %s", (job,))
    assert jobs.claim(pg) is None


def test_heartbeat_keeps_long_job_from_reclaim(pg, tmp_path):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "x"))
    job = jobs.enqueue(pg, "ingest", doc, "A")
    jobs.claim(pg)
    pg.execute("UPDATE jobs SET locked_at = now() - interval '20 minutes' WHERE id = %s", (job,))
    jobs.heartbeat(pg, job)
    assert jobs.reclaim_stale(pg, older_than_s=600) == 0


def test_ingest_reports_progress_per_batch(pg, store, dense, sparse, settings, tmp_path):
    text = "\n\n".join(f"# S{i}\n\nBody number {i}." for i in range(70))   # 70 chunks -> 2 batches of 64
    doc = _make_doc(pg, _write(tmp_path, "big.md", text))
    beats = []
    Ingestor(pg, store, dense, sparse, settings).process(doc, on_progress=lambda: beats.append(1))
    assert len(beats) >= 2


def test_worker_heartbeats_during_ingest(pg, store, dense, sparse, settings, tmp_path, monkeypatch):
    doc = _make_doc(pg, _write(tmp_path, "p.md", "\n\n".join(SECTIONS)))
    jobs.enqueue(pg, "ingest", doc, "A")
    beats = []
    monkeypatch.setattr(jobs, "heartbeat", lambda conn, job_id: beats.append(job_id))
    run_once(pg, Ingestor(pg, store, dense, sparse, settings))
    assert beats
