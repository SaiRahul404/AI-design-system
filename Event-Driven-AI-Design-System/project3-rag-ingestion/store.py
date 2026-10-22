"""Document store + event streams, backed by Redis.

The pipeline is a chain of STREAMS. Each stage reads one stream through its own
CONSUMER GROUP and, when its work is saved, publishes to the next stream:

  doc-uploaded  --(group extract)-->  doc-extracted  --(group embed)-->  doc-embedded  --(group index)
                                      doc-extracted  --(group summary)   <- fan-out: a 2nd group, same events
  ingest-dlq    the dead-letter queue: events that failed for good, with the stage and the error

Events carry only a doc_id ("claim check"). The data lives elsewhere:
  * data/uploads/<doc_id>.<ext>   the uploaded file
  * doc:<id>                      HASH: title, filename, status, retries, timestamps...
  * text:<id>                     STRING: the extracted text
  * chunk:<id>:<n>                HASH: one chunk's text + its embedding vector (JSON)
  * index:chunks                  SET of chunk keys that are searchable
  * docs                          SORTED SET of doc ids by upload time
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import redis
from dotenv import load_dotenv

UPLOADED = "doc-uploaded"
EXTRACTED = "doc-extracted"
EMBEDDED = "doc-embedded"
DLQ = "ingest-dlq"
INDEX_SET = "index:chunks"
DOCS_ZSET = "docs"
# (stream, consumer group). Two groups on doc-extracted = fan-out: each gets every event.
GROUPS = [(UPLOADED, "extract"), (EXTRACTED, "embed"), (EXTRACTED, "summary"), (EMBEDDED, "index")]
SOCKET_TIMEOUT_S = 10


def utf8_console() -> None:
    """Windows writes redirected output (pipes, log files) as cp1252, which can't print '☕' or
    Japanese titles: a worker would crash on the print AFTER its work. Always print UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def doc_key(doc_id: str) -> str:
    return f"doc:{doc_id}"


def chunk_key(doc_id: str, n: int) -> str:
    return f"chunk:{doc_id}:{n}"


def get_redis() -> redis.Redis:
    load_dotenv(Path(__file__).parent / ".env")
    # Explicit socket timeout: must be longer than the worker's blocking read (pipeline.BLOCK_MS).
    return redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6382/0"), decode_responses=True,
                                socket_timeout=SOCKET_TIMEOUT_S)


def ensure_groups(r: redis.Redis) -> None:
    for stream, group in GROUPS:
        try:
            # id="0": a new group starts at the beginning of the stream, so it sees every past event (replay).
            r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.exceptions.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):  # group already exists -> fine
                raise


def _title(filename: str) -> str:
    title = Path(filename).stem.replace("-", " ").replace("_", " ").strip()
    return title[:1].upper() + title[1:] if title else "Untitled"


def create_document(r: redis.Redis, filename: str, data: bytes, uploads_dir: Path) -> str:
    doc_id = uuid.uuid4().hex
    base = Path(filename).name  # never trust a path from the client
    path = Path(uploads_dir) / f"{doc_id}{Path(base).suffix.lower()}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    now = time.time()
    # 1) save the file and the document's state, 2) publish the event (claim check: just the id).
    r.hset(doc_key(doc_id), mapping={"title": _title(base), "filename": base, "path": str(path),
                                     "status": "uploaded", "retries": 0, "created_at": now})
    r.zadd(DOCS_ZSET, {doc_id: now})
    r.xadd(UPLOADED, {"doc_id": doc_id})
    return doc_id


def get_doc(r: redis.Redis, doc_id: str) -> dict | None:
    return r.hgetall(doc_key(doc_id)) or None


def update_doc(r: redis.Redis, doc_id: str, **fields) -> None:
    r.hset(doc_key(doc_id), mapping=fields)


def add_retry(r: redis.Redis, doc_id: str) -> int:
    return r.hincrby(doc_key(doc_id), "retries", 1)


def list_docs(r: redis.Redis) -> list[dict]:
    docs = []
    for doc_id in r.zrevrange(DOCS_ZSET, 0, -1):
        doc = get_doc(r, doc_id)
        if doc:
            doc.pop("path", None)
            docs.append({"doc_id": doc_id, **doc})
    return docs


def finish_stage(r: redis.Redis, doc_id: str, output_stream: str | None, fields: dict) -> None:
    """Publish the next event AND record that this stage is done, in ONE transaction (MULTI/EXEC).
    Either both happen or neither: no duplicate next event after a crash, and the next stage can
    never see the event before this stage's status is written (so it can't be overwritten)."""
    tx = r.pipeline(transaction=True)
    if output_stream:
        tx.xadd(output_stream, {"doc_id": doc_id})
    tx.hset(doc_key(doc_id), mapping=fields)
    tx.execute()


def dead_letter(r: redis.Redis, doc_id: str, stage: str, error: str) -> None:
    r.xadd(DLQ, {"doc_id": doc_id, "stage": stage, "error": error})


def save_text(r: redis.Redis, doc_id: str, text: str) -> None:
    r.set(f"text:{doc_id}", text)


def get_text(r: redis.Redis, doc_id: str) -> str | None:
    return r.get(f"text:{doc_id}")


def save_chunk(r: redis.Redis, doc_id: str, n: int, text: str, vector: list[float]) -> None:
    r.hset(chunk_key(doc_id, n), mapping={"doc_id": doc_id, "n": n, "text": text, "vector": json.dumps(vector)})


def add_to_index(r: redis.Redis, keys: list[str]) -> None:
    if keys:
        r.sadd(INDEX_SET, *keys)


def indexed_chunks(r: redis.Redis) -> list[dict]:
    titles = {}
    chunks = []
    for key in sorted(r.smembers(INDEX_SET)):
        chunk = r.hgetall(key)
        if not chunk:
            continue
        doc_id = chunk["doc_id"]
        if doc_id not in titles:
            titles[doc_id] = r.hget(doc_key(doc_id), "title") or "Untitled"
        chunks.append({"doc_id": doc_id, "title": titles[doc_id], "text": chunk["text"],
                       "vector": json.loads(chunk["vector"])})
    return chunks


def stats(r: redis.Redis) -> dict:
    stages = {}
    for stream, group in GROUPS:
        info = next((g for g in r.xinfo_groups(stream) if g["name"] == group), None)
        if info is None:
            stages[group] = {"waiting": 0, "in_progress": 0}
            continue
        last_id = info["last-delivered-id"]
        waiting = len(r.xrange(stream, min=f"({last_id}")) if last_id != "0-0" else r.xlen(stream)
        stages[group] = {"waiting": waiting, "in_progress": info["pending"]}
    by_status: dict[str, int] = {}
    for doc_id in r.zrange(DOCS_ZSET, 0, -1):
        status = r.hget(doc_key(doc_id), "status") or "unknown"
        by_status[status] = by_status.get(status, 0) + 1
    return {"stages": stages, "dlq": r.xlen(DLQ), "docs_by_status": by_status}
