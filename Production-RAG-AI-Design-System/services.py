"""Wiring: build every component once (models are loaded here, not per request).

Tests pass their own fakes for any component; everything not passed is built for real.
"""

from dataclasses import dataclass

import db
from answer import RagService
from config import Settings, get_settings
from ingest import Ingestor
from retrieval import Retriever
from vectorstore import VectorStore


@dataclass
class Services:
    settings: Settings
    conn: object
    store: VectorStore
    dense: object
    sparse: object
    reranker: object
    llm: object
    ingestor: Ingestor
    retriever: Retriever
    rag: RagService


def build_services(settings: Settings | None = None, *, conn=None, store=None, dense=None, sparse=None,
                   reranker=None, llm=None) -> Services:
    s = settings or get_settings()
    if conn is None:
        conn = db.connect(s.database_url)
        db.init_schema(conn)
    if store is None:
        from qdrant_client import QdrantClient
        store = VectorStore(QdrantClient(url=s.qdrant_url, timeout=30), s.collection_alias, s.collection_name, s.embed_dim)
        store.ensure_collection()
    if dense is None:
        from embeddings import DenseEmbedder
        dense = DenseEmbedder(s, cache=db.PgEmbeddingCache(conn))
    if sparse is None:
        from embeddings import SparseEmbedder
        sparse = SparseEmbedder(s.sparse_model)
    if reranker is None:
        from reranker import Reranker
        reranker = Reranker(s.rerank_model)
    if llm is None:
        from llm import LLM
        llm = LLM(s)
    ingestor = Ingestor(conn, store, dense, sparse, s)
    retriever = Retriever(conn, store, dense, sparse, reranker, s)
    return Services(s, conn, store, dense, sparse, reranker, llm, ingestor, retriever, RagService(conn, retriever, llm, s))
