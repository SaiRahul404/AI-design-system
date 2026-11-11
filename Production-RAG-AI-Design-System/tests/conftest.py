"""Integration fixtures: real Postgres (rag_test) and Qdrant from docker compose, fake dense vectors.

Only tests marked `integration` use these; `pytest -m integration` runs them.
"""

import pytest

from config import get_settings

TEST_ALIAS = "test_chunks"
TEST_COLLECTION = "test_chunks_v1"
TEST_DIM = 64


@pytest.fixture(scope="session")
def settings():
    return get_settings(collection_alias=TEST_ALIAS, collection_name=TEST_COLLECTION, embed_dim=TEST_DIM)


@pytest.fixture
def pg(settings):
    import db

    conn = db.connect(settings.test_database_url)
    db.init_schema(conn)
    conn.execute("TRUNCATE sources, documents, chunks, jobs, embedding_cache, traces RESTART IDENTITY CASCADE")
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def qdrant_client(settings):
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.qdrant_url, timeout=10)


@pytest.fixture
def store(settings, qdrant_client):
    from qdrant_client import models

    from vectorstore import VectorStore

    for alias in qdrant_client.get_aliases().aliases:
        if alias.alias_name == TEST_ALIAS:
            qdrant_client.update_collection_aliases(change_aliases_operations=[
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=TEST_ALIAS))])
    if qdrant_client.collection_exists(TEST_COLLECTION):
        qdrant_client.delete_collection(TEST_COLLECTION)
    vs = VectorStore(qdrant_client, alias=TEST_ALIAS, collection=TEST_COLLECTION, dim=TEST_DIM)
    vs.ensure_collection()
    return vs


@pytest.fixture(scope="session")
def sparse(settings):
    from embeddings import SparseEmbedder

    return SparseEmbedder(settings.sparse_model)


@pytest.fixture
def dense():
    from tests.fakes import FakeDense

    return FakeDense(TEST_DIM)
