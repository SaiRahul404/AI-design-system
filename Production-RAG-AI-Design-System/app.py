"""HTTP API.  uvicorn app:create_app --factory --port 8501   (and run `python worker.py` alongside)

Uploads are accepted instantly (202) and queued; the worker ingests them. Every request names its
tenant, and every read checks the tenant: a source, document or trace of another tenant is a 404.
In a real deployment an auth gateway would set tenant_id and roles; here the caller passes them.
"""

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

import db
import jobs
from answer import QueryRequest
from services import Services, build_services

MAX_UPLOAD_BYTES = 20_000_000


class SourceIn(BaseModel):
    tenant_id: str
    name: str
    kind: str = Field(pattern="^(file|url|text)$")


class UrlIn(BaseModel):
    tenant_id: str
    url: str = Field(pattern="^https?://")
    roles: list[str] = ["everyone"]


class TextIn(BaseModel):
    tenant_id: str
    title: str
    text: str
    roles: list[str] = ["everyone"]


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class QueryIn(BaseModel):
    tenant_id: str
    roles: list[str] = []
    question: str
    history: list[Turn] = []
    source_ids: list[str] | None = None


def _roles(raw: str | list[str]) -> list[str]:
    """Roles given but empty ("", " , ", []) are an error, never a silent "everyone": that would publish
    the document to the whole tenant. Omitting the field is the only way to get the "everyone" default."""
    items = raw.split(",") if isinstance(raw, str) else raw
    roles = [r.strip() for r in items if r and r.strip()]
    if not roles:
        raise HTTPException(422, 'roles is empty; omit it for "everyone" or list at least one role')
    return roles


def create_app(services: Services | None = None) -> FastAPI:
    svc = services or build_services()
    s = svc.settings
    conn = svc.conn
    app = FastAPI(title="Production RAG")

    def owned_source(source_id: str, tenant_id: str, kind: str) -> dict:
        src = db.get_source(conn, source_id)
        if src is None or src["tenant_id"] != tenant_id:
            raise HTTPException(404, "source not found")
        if src["kind"] != kind:
            raise HTTPException(400, f"source kind is {src['kind']!r}, not {kind!r}")
        return src

    def owned_document(doc_id: str, tenant_id: str) -> dict:
        doc = db.get_document(conn, doc_id)
        if doc is None or doc["tenant_id"] != tenant_id:
            raise HTTPException(404, "document not found")
        return doc

    def save_upload(doc_id: str, filename: str, data: bytes) -> Path:
        folder = Path(s.upload_dir) / doc_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (Path(filename).name or "upload")
        path.write_bytes(data)
        return path

    def accept(src: dict, name: str, title: str, uri_for, roles: list[str]) -> dict:
        """Create the document, or UPDATE it when the source already has one with this name (same file
        name, URL or text title). An update re-ingests incrementally: unchanged -> skipped, roles only ->
        payload update, edited -> only the changed chunks are embedded."""
        existing = db.find_document(conn, src["id"], name)
        if existing:
            doc_id = existing["id"]
            db.update_document(conn, doc_id, roles=roles, status="pending", error=None,
                               **({"title": title} if title else {}))
        else:
            doc_id = db.create_document(conn, src["id"], src["tenant_id"], title, "pending", roles, name=name)
        db.update_document(conn, doc_id, uri=str(uri_for(doc_id)))
        return {"doc_id": doc_id, "job_id": jobs.enqueue(conn, "ingest", doc_id, src["tenant_id"]),
                "updated": existing is not None}

    @app.post("/sources", status_code=201)
    def create_source(body: SourceIn):
        return {"id": db.create_source(conn, body.tenant_id, body.name, body.kind)}

    @app.get("/sources")
    def list_sources(tenant_id: str = Query(...)):
        return db.list_sources(conn, tenant_id)

    @app.post("/sources/{source_id}/documents", status_code=202)
    async def upload(source_id: str, tenant_id: str = Form(...), roles: str = Form("everyone"),
                     file: UploadFile = File(...)):
        src = owned_source(source_id, tenant_id, "file")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES} bytes")
        filename = Path(file.filename or "upload").name or "upload"
        return accept(src, filename, "", lambda doc_id: save_upload(doc_id, filename, data), _roles(roles))

    @app.post("/sources/{source_id}/text", status_code=202)
    def add_text(source_id: str, body: TextIn):
        src = owned_source(source_id, body.tenant_id, "text")
        return accept(src, body.title, body.title,
                      lambda doc_id: save_upload(doc_id, "text.md", body.text.encode("utf-8")), _roles(body.roles))

    @app.post("/sources/{source_id}/urls", status_code=202)
    def add_url(source_id: str, body: UrlIn):
        src = owned_source(source_id, body.tenant_id, "url")
        return accept(src, body.url, "", lambda doc_id: body.url, _roles(body.roles))

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str, tenant_id: str = Query(...)):
        return owned_document(doc_id, tenant_id)

    @app.delete("/documents/{doc_id}", status_code=202)
    def delete_document(doc_id: str, tenant_id: str = Query(...)):
        owned_document(doc_id, tenant_id)
        return {"job_id": jobs.enqueue(conn, "delete", doc_id, tenant_id)}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int, tenant_id: str = Query(...)):
        job = jobs.get_job(conn, job_id)
        if job is None or job["tenant_id"] != tenant_id:  # job ids are sequential: never show another tenant's
            raise HTTPException(404, "job not found")
        return job

    @app.post("/query")
    def query(body: QueryIn):
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "question is empty")
        if len(question) > s.max_question_chars:
            raise HTTPException(422, f"question longer than {s.max_question_chars} characters")
        try:
            return svc.rag.query(QueryRequest(body.tenant_id, body.roles, question,
                                              [t.model_dump() for t in body.history], body.source_ids))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - model/provider failures surface as 502, not a fake answer
            raise HTTPException(502, f"upstream model error: {type(exc).__name__}: {str(exc)[:200]}") from exc

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str, tenant_id: str = Query(...)):
        trace = db.get_trace(conn, trace_id)
        if trace is None or trace["tenant_id"] != tenant_id:
            raise HTTPException(404, "trace not found")
        return trace

    @app.get("/health")
    def health():
        status = {}
        try:
            conn.execute("SELECT 1")
            status["postgres"] = "ok"
        except Exception as exc:  # noqa: BLE001
            status["postgres"] = f"error: {exc}"
        try:
            svc.store.client.get_collections()
            status["qdrant"] = "ok"
        except Exception as exc:  # noqa: BLE001
            status["qdrant"] = f"error: {exc}"
        status["models"] = {"dense": svc.dense.model, "sparse": s.sparse_model, "reranker": s.rerank_model,
                            "answer": s.answer_model}
        return status

    return app
