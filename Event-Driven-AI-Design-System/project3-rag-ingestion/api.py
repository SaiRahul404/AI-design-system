"""Project 3: the RAG ingestion API.

Uploading never waits for the pipeline: the file is saved, a DocumentUploaded event is
published, and the API answers 202 Accepted in milliseconds. The stage workers
(worker.py) take it from there. Asking a question is the one synchronous path (search.py).

Run: .venv\\Scripts\\uvicorn api:app --port 8203
"""

import base64
import binascii
import os
import threading
import time
from pathlib import Path

import redis
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from embeddings import embed
from llm import answer_from_context
from search import ask
from store import create_document, ensure_groups, get_redis, list_docs, utf8_console

utf8_console()

load_dotenv(Path(__file__).parent / ".env")

REDIS_DOWN = "Redis unavailable - run: docker compose up -d"
HERE = Path(__file__).parent
UPLOADS_DIR = HERE / "data" / "uploads"
SAMPLES_DIR = HERE / "samples"
ALLOWED_SUFFIXES = {".txt", ".md"}
MAX_UPLOAD_BYTES = 200_000
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.3"))

app = FastAPI(title="Project 3 - Event-Driven RAG Ingestion")
_redis = None
_redis_lock = threading.Lock()  # many requests arrive at once; set up Redis only once


def get_r() -> redis.Redis:
    global _redis
    with _redis_lock:
        if _redis is None:
            r = get_redis()
            ensure_groups(r)  # raises ConnectionError (-> 503) if Redis is down; retried next request
            _redis = r
    return _redis


@app.exception_handler(redis.exceptions.ConnectionError)
async def redis_down(request: Request, exc: redis.exceptions.ConnectionError):
    return JSONResponse(status_code=503, content={"detail": REDIS_DOWN})


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1)
    content_b64: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "static" / "index.html")


@app.post("/documents", status_code=202)
def upload_document(body: UploadRequest, r: redis.Redis = Depends(get_r)):
    filename = Path(body.filename.replace("\\", "/")).name  # only the base name, never a path
    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Only .txt and .md files are supported.")
    try:
        data = base64.b64decode(body.content_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="The file content couldn't be read.") from None
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is too large (200 KB max).")
    doc_id = create_document(r, filename, data, UPLOADS_DIR)  # save + publish event, then return immediately
    return {"doc_id": doc_id, "status": "uploaded"}


@app.get("/documents")
def read_documents(r: redis.Redis = Depends(get_r)):
    return {"documents": list_docs(r)}


@app.post("/demo/upload-samples")
def upload_samples(r: redis.Redis = Depends(get_r)):
    start = time.perf_counter()
    files = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in ALLOWED_SUFFIXES)
    for path in files:
        create_document(r, path.name, path.read_bytes(), UPLOADS_DIR)
    return {"count": len(files), "accepted_in_s": round(time.perf_counter() - start, 3)}


@app.post("/ask")
def ask_question(body: AskRequest, r: redis.Redis = Depends(get_r)):
    try:
        return ask(r, body.question, embed, answer_from_context, MIN_SIMILARITY)
    except redis.exceptions.ConnectionError:
        raise
    except Exception as exc:
        print(f"/ask failed: {type(exc).__name__}: {exc}", flush=True)
        raise HTTPException(status_code=502, detail="Couldn't answer right now, please try again.") from None
