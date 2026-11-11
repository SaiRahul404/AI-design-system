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
    assert client.get(f"/jobs/{body['job_id']}").json()["status"] == "queued"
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
