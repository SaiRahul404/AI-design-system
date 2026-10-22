import base64

import fakeredis
import pytest
from fastapi.testclient import TestClient

import api
from store import UPLOADED, ensure_groups


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(client)
    return client


@pytest.fixture
def client(r, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "UPLOADS_DIR", tmp_path)
    api.app.dependency_overrides[api.get_r] = lambda: r
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def upload(client, filename="refund-policy.md", data=b"Refunds within 30 days."):
    return client.post("/documents", json={"filename": filename, "content_b64": base64.b64encode(data).decode()})


def test_upload_returns_202_and_publishes_event(client, r):
    response = upload(client)
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "uploaded"
    assert r.xrange(UPLOADED)[-1][1] == {"doc_id": body["doc_id"]}


def test_same_file_twice_makes_two_documents(client, r, tmp_path):
    first = upload(client).json()["doc_id"]
    second = upload(client).json()["doc_id"]
    assert first != second
    assert len(list(tmp_path.iterdir())) == 2
    assert r.xlen(UPLOADED) == 2


def test_upload_strips_path_from_filename(client, r, tmp_path):
    doc_id = upload(client, filename="../../evil.md").json()["doc_id"]
    assert (tmp_path / f"{doc_id}.md").exists()
    assert [p.parent for p in tmp_path.parent.rglob(f"{doc_id}*")] == [tmp_path]
    docs = client.get("/documents").json()["documents"]
    assert docs[0]["title"] == "Evil"


def test_upload_rejects_other_extensions(client):
    response = upload(client, filename="report.pdf")
    assert response.status_code == 400
    assert response.json()["detail"] == "Only .txt and .md files are supported."


def test_upload_accepts_uppercase_txt(client):
    assert upload(client, filename="NOTES.TXT").status_code == 202


def test_upload_rejects_too_large(client):
    assert upload(client, data=b"a" * 200_001).status_code == 413


def test_upload_rejects_bad_base64(client):
    response = client.post("/documents", json={"filename": "a.md", "content_b64": "%%% not base64 %%%"})
    assert response.status_code == 400


def test_list_documents_hides_path(client):
    upload(client)
    [doc] = client.get("/documents").json()["documents"]
    assert "path" not in doc
    assert doc["title"] == "Refund policy"


def test_upload_samples_uploads_every_sample(client, r):
    body = client.post("/demo/upload-samples").json()
    assert body["count"] == 21
    assert body["accepted_in_s"] >= 0
    assert r.xlen(UPLOADED) == 21


def test_ask_returns_answer_and_sources(client, monkeypatch):
    seen = {}

    def fake_ask(r, question, embed_fn, answer_fn, min_similarity):
        seen["question"] = question
        return {"answer": "Within 30 days.", "sources": ["Refund policy"]}

    monkeypatch.setattr(api, "ask", fake_ask)
    response = client.post("/ask", json={"question": "Refunds?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Within 30 days.", "sources": ["Refund policy"]}
    assert seen["question"] == "Refunds?"


def test_ask_returns_502_when_embedding_fails(client, monkeypatch):
    def broken(text):
        raise RuntimeError("embedding API down")

    monkeypatch.setattr(api, "embed", broken)
    response = client.post("/ask", json={"question": "Refunds?"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Couldn't answer right now, please try again."


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_root_serves_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Ask a question" in response.text
    assert "Upload sample documents" in response.text
