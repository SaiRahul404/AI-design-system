"""Postgres access: sources, documents, chunk text, embedding cache and query traces.

The connection runs in autocommit mode: each function is its own transaction. Code that must change
several rows together wraps the calls in `with conn.transaction():`.
"""

from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from chunking import Chunk

_JSON_FIELDS = {"warnings", "request", "stages", "response"}


def connect(database_url: str) -> psycopg.Connection:
    return psycopg.connect(database_url, autocommit=True, row_factory=dict_row)


def init_schema(conn) -> None:
    conn.execute((Path(__file__).parent / "schema.sql").read_text(encoding="utf-8"))


# ---------- sources ----------

def create_source(conn, tenant_id: str, name: str, kind: str) -> str:
    return conn.execute(
        "INSERT INTO sources (tenant_id, name, kind) VALUES (%s, %s, %s) RETURNING id", (tenant_id, name, kind)
    ).fetchone()["id"]


def list_sources(conn, tenant_id: str) -> list[dict]:
    return conn.execute("SELECT * FROM sources WHERE tenant_id = %s ORDER BY created_at, id", (tenant_id,)).fetchall()


def get_source(conn, source_id: str) -> dict | None:
    return conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()


# ---------- documents ----------

def create_document(conn, source_id: str, tenant_id: str, title: str, uri: str, roles: list[str],
                    name: str | None = None) -> str:
    """`name` identifies the document inside its source (file name, URL, or text title)."""
    return conn.execute(
        "INSERT INTO documents (source_id, tenant_id, title, uri, roles, name) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (source_id, tenant_id, title, uri, list(roles), name),
    ).fetchone()["id"]


def find_document(conn, source_id: str, name: str) -> dict | None:
    return conn.execute("SELECT * FROM documents WHERE source_id = %s AND name = %s ORDER BY updated_at LIMIT 1",
                        (source_id, name)).fetchone()


def get_document(conn, doc_id: str) -> dict | None:
    return conn.execute(
        "SELECT d.*, s.kind AS source_kind FROM documents d JOIN sources s ON s.id = d.source_id WHERE d.id = %s",
        (doc_id,),
    ).fetchone()


def update_document(conn, doc_id: str, **fields) -> None:
    if not fields:
        return
    assignments = [sql.SQL("{} = %s").format(sql.Identifier(k)) for k in fields]
    values = [Jsonb(v) if k in _JSON_FIELDS else v for k, v in fields.items()]
    query = sql.SQL("UPDATE documents SET {}, updated_at = now() WHERE id = %s").format(sql.SQL(", ").join(assignments))
    conn.execute(query, [*values, doc_id])


def delete_document_rows(conn, doc_id: str) -> None:
    conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))  # chunks cascade


# ---------- chunks ----------

def get_chunk_ids(conn, doc_id: str) -> set[str]:
    return {r["id"] for r in conn.execute("SELECT id FROM chunks WHERE doc_id = %s", (doc_id,))}


def replace_chunks(conn, doc_id: str, chunks: list[Chunk]) -> None:
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, doc_id, ordinal, section_path, text, token_count) VALUES (%s, %s, %s, %s, %s, %s)",
                [(c.id, doc_id, c.ordinal, c.section_path, c.text, c.token_count) for c in chunks],
            )


def get_chunks(conn, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        """SELECT c.id, c.doc_id, c.ordinal, c.section_path, c.text, c.token_count, d.title, d.source_id
           FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id = ANY(%s)""",
        (list(ids),),
    ).fetchall()
    return {r["id"]: r for r in rows}


def get_neighbours(conn, doc_id: str, ordinals: list[int]) -> dict[int, dict]:
    """Chunks of one document by position: {ordinal: {"id", "text"}}."""
    rows = conn.execute(
        "SELECT ordinal, id, text FROM chunks WHERE doc_id = %s AND ordinal = ANY(%s)", (doc_id, list(ordinals))
    ).fetchall()
    return {r["ordinal"]: {"id": r["id"], "text": r["text"]} for r in rows}


# ---------- embedding cache ----------

class PgEmbeddingCache:
    def __init__(self, conn):
        self.conn = conn

    def get_many(self, model: str, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        rows = self.conn.execute(
            "SELECT key, vector FROM embedding_cache WHERE model = %s AND key = ANY(%s)", (model, list(keys))
        ).fetchall()
        return {r["key"]: list(r["vector"]) for r in rows}

    def put_many(self, model: str, items: dict[str, list[float]]) -> None:
        if not items:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO embedding_cache (key, model, vector) VALUES (%s, %s, %s) ON CONFLICT (key) DO NOTHING",
                [(k, model, v) for k, v in items.items()],
            )


# ---------- traces ----------

def save_trace(conn, trace: dict) -> str:
    return conn.execute(
        """INSERT INTO traces (tenant_id, request, stages, response, latency_ms, cost_usd)
           VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
        (trace["tenant_id"], Jsonb(trace["request"]), Jsonb(trace["stages"]), Jsonb(trace["response"]),
         int(trace["latency_ms"]), float(trace.get("cost_usd", 0.0))),
    ).fetchone()["id"]


def get_trace(conn, trace_id: str) -> dict | None:
    return conn.execute("SELECT * FROM traces WHERE id = %s", (trace_id,)).fetchone()
