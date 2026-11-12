import pytest
from fastapi.testclient import TestClient

import db
from app import create_app
from services import build_services
from tests.fakes import FakeLLM, FakeReranker
from worker import run_once

pytestmark = pytest.mark.integration


@pytest.fixture
def svc(pg, store, dense, sparse, settings, tmp_path):
    return build_services(settings.replace(upload_dir=str(tmp_path / "uploads"), rerank_min_score=0.0),
                          conn=pg, store=store, dense=dense, sparse=sparse, reranker=FakeReranker(),
                          llm=FakeLLM(["Employees get 24 days of annual leave [1]."]))


@pytest.fixture
def client(svc):
    return TestClient(create_app(svc))


def _source(client, kind="file", tenant="A"):
    r = client.post("/sources", json={"tenant_id": tenant, "name": "HR", "kind": kind})
    assert r.status_code == 201
    return r.json()["id"]


def test_upload_creates_doc_and_job(client, pg, svc):
    src = _source(client)
    r = client.post(f"/sources/{src}/documents", data={"tenant_id": "A", "roles": "hr, finance"},
                    files={"file": ("leave.md", b"# Leave\n\nEmployees get 24 days of annual leave.", "text/markdown")})
    assert r.status_code == 202
    body = r.json()
    doc = db.get_document(pg, body["doc_id"])
    assert doc["roles"] == ["hr", "finance"] and doc["status"] == "pending"
    assert client.get(f"/jobs/{body['job_id']}", params={"tenant_id": "A"}).json()["status"] == "queued"
    assert run_once(pg, svc.ingestor)
    assert client.get(f"/documents/{body['doc_id']}", params={"tenant_id": "A"}).json()["status"] == "ready"


def test_query_validation_422(client, svc):
    for question in ("", "   ", "x" * (svc.settings.max_question_chars + 1)):
        r = client.post("/query", json={"tenant_id": "A", "roles": [], "question": question})
        assert r.status_code == 422, question[:10]


def test_upload_to_other_tenant_source_404(client):
    src = _source(client, tenant="B")
    r = client.post(f"/sources/{src}/documents", data={"tenant_id": "A"},
                    files={"file": ("x.md", b"# X\n\nhello", "text/markdown")})
    assert r.status_code == 404
    r = client.post(f"/sources/{src}/text", json={"tenant_id": "A", "title": "t", "text": "hello"})
    assert r.status_code == 404


def test_wrong_source_kind_400(client):
    src = _source(client, kind="url")
    r = client.post(f"/sources/{src}/text", json={"tenant_id": "A", "title": "t", "text": "hello"})
    assert r.status_code == 400


def test_query_returns_trace_id_and_trace_readable(client, pg, svc):
    src = _source(client, kind="text")
    r = client.post(f"/sources/{src}/text", json={"tenant_id": "A", "title": "HR Handbook",
                                                  "text": "# Leave\n\nEmployees get 24 days of annual leave."})
    assert r.status_code == 202
    run_once(pg, svc.ingestor)
    r = client.post("/query", json={"tenant_id": "A", "roles": ["eng"], "question": "How many days of annual leave?"})
    assert r.status_code == 200
    out = r.json()
    assert out["abstained"] is False and out["citations"][0]["title"] == "HR Handbook"
    trace = client.get(f"/traces/{out['trace_id']}", params={"tenant_id": "A"})
    assert trace.status_code == 200 and "rerank" in trace.json()["stages"]
    assert client.get(f"/traces/{out['trace_id']}", params={"tenant_id": "B"}).status_code == 404


def test_delete_document_enqueues_job(client, pg, svc):
    src = _source(client, kind="text")
    doc = client.post(f"/sources/{src}/text", json={"tenant_id": "A", "title": "t", "text": "hello world."}).json()["doc_id"]
    run_once(pg, svc.ingestor)
    r = client.delete(f"/documents/{doc}", params={"tenant_id": "A"})
    assert r.status_code == 202
    run_once(pg, svc.ingestor)
    assert client.get(f"/documents/{doc}", params={"tenant_id": "A"}).status_code == 404


def test_health_reports_components(client):
    body = client.get("/health").json()
    assert body["postgres"] == "ok" and body["qdrant"] == "ok"


SECTIONS3 = ["# Leave\n\nEmployees get 24 days of annual leave.", "# Sick\n\nTwelve paid sick days.",
             "# Travel\n\nEconomy class under six hours."]


def _upload(client, src, body: str, roles="everyone", name="policy.md", tenant="A"):
    return client.post(f"/sources/{src}/documents", data={"tenant_id": tenant, "roles": roles},
                       files={"file": (name, body.encode("utf-8"), "text/markdown")})


def test_reupload_same_file_updates_document_and_skips(client, pg, svc):
    src = _source(client)
    first = _upload(client, src, "\n\n".join(SECTIONS3)).json()
    run_once(pg, svc.ingestor)
    calls = svc.dense.calls
    second = _upload(client, src, "\n\n".join(SECTIONS3))
    assert second.status_code == 202
    assert second.json()["doc_id"] == first["doc_id"] and second.json()["updated"] is True
    run_once(pg, svc.ingestor)
    assert svc.dense.calls == calls                       # unchanged file: nothing embedded
    assert pg.execute("SELECT count(*) AS n FROM documents").fetchone()["n"] == 1


def test_reupload_changed_file_reembeds_only_changed_chunk(client, pg, svc):
    src = _source(client)
    doc = _upload(client, src, "\n\n".join(SECTIONS3)).json()["doc_id"]
    run_once(pg, svc.ingestor)
    before = db.get_chunk_ids(pg, doc)
    edited = [SECTIONS3[0], "# Sick\n\nFifteen paid sick days.", SECTIONS3[2]]
    _upload(client, src, "\n\n".join(edited))
    run_once(pg, svc.ingestor)
    after = db.get_chunk_ids(pg, doc)
    assert len(before ^ after) == 2 and len(before & after) == 2
    assert svc.store.count_doc(doc) == 3


def test_reupload_with_new_roles_restricts_document(client, pg, svc):
    from vectorstore import acl_filter
    src = _source(client)
    doc = _upload(client, src, "\n\n".join(SECTIONS3)).json()["doc_id"]
    run_once(pg, svc.ingestor)
    _upload(client, src, "\n\n".join(SECTIONS3), roles="hr")
    run_once(pg, svc.ingestor)
    q = svc.dense.embed(["annual leave"])[0]
    assert svc.store.search_dense(q, acl_filter("A", ["eng"]), 10) == []
    assert {h.doc_id for h in svc.store.search_dense(q, acl_filter("A", ["hr"]), 10)} == {doc}


def test_text_and_url_updates_reuse_document(client, pg):
    text_src = _source(client, kind="text")
    a = client.post(f"/sources/{text_src}/text", json={"tenant_id": "A", "title": "FAQ", "text": "v1"}).json()
    b = client.post(f"/sources/{text_src}/text", json={"tenant_id": "A", "title": "FAQ", "text": "v2"}).json()
    assert a["doc_id"] == b["doc_id"] and b["updated"] is True
    url_src = _source(client, kind="url")
    c = client.post(f"/sources/{url_src}/urls", json={"tenant_id": "A", "url": "https://example.com/x"}).json()
    d = client.post(f"/sources/{url_src}/urls", json={"tenant_id": "A", "url": "https://example.com/x"}).json()
    assert c["doc_id"] == d["doc_id"] and c["updated"] is False


def test_empty_roles_rejected(client):
    src = _source(client)
    assert _upload(client, src, "# A\n\nhello", roles=" , ").status_code == 422
    text_src = _source(client, kind="text")
    r = client.post(f"/sources/{text_src}/text", json={"tenant_id": "A", "title": "t", "text": "x", "roles": []})
    assert r.status_code == 422
    r = client.post(f"/sources/{text_src}/text", json={"tenant_id": "A", "title": "t", "text": "x"})
    assert r.status_code == 202                            # omitted -> everyone (explicit default)


def test_job_status_scoped_to_tenant(client):
    src = _source(client)
    job = _upload(client, src, "# A\n\nhello").json()["job_id"]
    assert client.get(f"/jobs/{job}", params={"tenant_id": "A"}).status_code == 200
    assert client.get(f"/jobs/{job}", params={"tenant_id": "B"}).status_code == 404
    assert client.get(f"/jobs/{job}").status_code == 422
