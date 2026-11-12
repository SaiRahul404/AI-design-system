"""Ingestion of one document: fetch -> parse -> chunk -> diff -> embed -> index.

Re-ingesting is incremental, because chunk IDs are hashes of their content:
  * same content and same roles  -> 'skipped'        (nothing is embedded or written)
  * same content, new roles      -> 'roles_updated'  (payload update in Qdrant only)
  * changed content              -> 'indexed'        (only NEW chunks are embedded; stale ones deleted)

Order matters: new points are written BEFORE stale points are deleted, so a document being re-indexed
is never missing from search.
"""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import db
from chunking import chunk_markdown, embedding_text
from connectors import PermanentError
from connectors import fetch as default_fetch
from parsing import parse
from vectorstore import PointIn

EMBED_BATCH = 64


@dataclass
class IngestResult:
    doc_id: str
    outcome: str  # skipped | roles_updated | indexed
    added: int
    removed: int
    kept: int


class Ingestor:
    def __init__(self, conn, store, dense, sparse, settings, fetch=default_fetch):
        self.conn = conn
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.settings = settings
        self.fetch = fetch

    def _content_hash(self, markdown: str) -> str:
        # Chunking settings are part of the hash: changing them re-chunks every document on its next ingest.
        key = f"{markdown}\n|chunk={self.settings.max_chunk_tokens}|headers={self.settings.context_headers}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def process(self, doc_id: str, on_progress=None) -> IngestResult:
        """`on_progress()` is called after each embedding batch (the worker uses it as a job heartbeat)."""
        on_progress = on_progress or (lambda: None)
        doc = db.get_document(self.conn, doc_id)
        if doc is None:
            raise PermanentError(f"document not found: {doc_id}")
        db.update_document(self.conn, doc_id, status="processing", error=None)

        parsed = parse(self.fetch(doc["source_kind"], doc["uri"]))
        roles = list(doc["roles"])
        title = doc["title"] or parsed.title
        content_hash = self._content_hash(parsed.markdown)
        existing = db.get_chunk_ids(self.conn, doc_id)

        if content_hash == doc["content_hash"] and existing:
            outcome = "skipped"
            if sorted(doc["indexed_roles"] or []) != sorted(roles):
                self.store.set_roles(doc_id, roles)
                outcome = "roles_updated"
            db.update_document(self.conn, doc_id, status="ready", indexed_roles=roles)
            return IngestResult(doc_id, outcome, 0, 0, len(existing))

        chunks = list({c.id: c for c in chunk_markdown(doc_id, parsed.markdown, self.settings.max_chunk_tokens)}.values())
        if not chunks:
            raise PermanentError("no extractable text (empty or scanned document; OCR is not supported in v1)")
        # renumber after removing exact duplicate chunks, so ordinals stay 0..n-1
        chunks = [c.__class__(c.id, i, c.section_path, c.text, c.token_count) for i, c in enumerate(chunks)]

        new = [c for c in chunks if c.id not in existing]
        stale = existing - {c.id for c in chunks}
        if existing and sorted(doc["indexed_roles"] or []) != sorted(roles):
            self.store.set_roles(doc_id, roles)  # kept chunks get the new roles too

        for start in range(0, len(new), EMBED_BATCH):  # batch by batch, so a long ingest reports progress
            batch = new[start:start + EMBED_BATCH]
            texts = [embedding_text(title, c, self.settings.context_headers) for c in batch]
            dense_vecs = self.dense.embed(texts)
            sparse_vecs = self.sparse.embed(texts)
            self.store.upsert([
                PointIn(chunk_id=c.id, dense=d, sparse=s, payload={
                    "tenant_id": doc["tenant_id"], "source_id": doc["source_id"], "doc_id": doc_id,
                    "roles": roles, "title": title, "section_path": c.section_path,
                })
                for c, d, s in zip(batch, dense_vecs, sparse_vecs)
            ])
            on_progress()
        self.store.delete_chunks(sorted(stale))
        db.replace_chunks(self.conn, doc_id, chunks)
        db.update_document(self.conn, doc_id, status="ready", title=title, content_hash=content_hash,
                           parser=parsed.parser, warnings=parsed.warnings, chunk_count=len(chunks),
                           indexed_roles=roles)
        return IngestResult(doc_id, "indexed", len(new), len(stale), len(chunks) - len(new))

    def delete(self, doc_id: str) -> None:
        doc = db.get_document(self.conn, doc_id)
        self.store.delete_doc(doc_id)
        db.delete_document_rows(self.conn, doc_id)
        if doc and doc["source_kind"] in ("file", "text"):
            folder = Path(doc["uri"]).parent
            if folder.name == doc_id:  # only the per-document upload folder, never anything else
                shutil.rmtree(folder, ignore_errors=True)
