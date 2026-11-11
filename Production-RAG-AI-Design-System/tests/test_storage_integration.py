import pytest

import db
from chunking import chunk_markdown
from vectorstore import PointIn, acl_filter

pytestmark = pytest.mark.integration


def _doc(pg, tenant="A", roles=("everyone",), title="Doc"):
    src = db.create_source(pg, tenant, "src", "text")
    return src, db.create_document(pg, src, tenant, title, "/tmp/x.md", list(roles))


def _index(store, dense, sparse, chunk_id, text, tenant, roles, doc_id, source_id="s"):
    store.upsert([PointIn(
        chunk_id=chunk_id, dense=dense.embed([text])[0], sparse=sparse.embed([text])[0],
        payload={"tenant_id": tenant, "roles": list(roles), "doc_id": doc_id, "source_id": source_id,
                 "title": "t", "section_path": ""},
    )])


def test_schema_idempotent(pg):
    db.init_schema(pg)
    db.init_schema(pg)


def test_source_and_document_roundtrip(pg):
    src, doc = _doc(pg, roles=["hr"])
    assert db.get_source(pg, src)["tenant_id"] == "A"
    row = db.get_document(pg, doc)
    assert row["status"] == "pending" and row["roles"] == ["hr"]
    db.update_document(pg, doc, status="ready", warnings=["low_text"], chunk_count=3)
    row = db.get_document(pg, doc)
    assert row["status"] == "ready" and row["warnings"] == ["low_text"] and row["chunk_count"] == 3
    assert [s["id"] for s in db.list_sources(pg, "A")] == [src]
    assert db.list_sources(pg, "B") == []


def test_replace_chunks_and_neighbours(pg):
    _, doc = _doc(pg, title="Handbook")
    text = "\n\n".join(f"# S{i}\n\nBody {i}." for i in range(4))
    chunks = chunk_markdown(doc, text, 350)
    db.replace_chunks(pg, doc, chunks)
    assert db.get_chunk_ids(pg, doc) == {c.id for c in chunks}
    rows = db.get_chunks(pg, [chunks[1].id])
    assert rows[chunks[1].id]["title"] == "Handbook"
    assert rows[chunks[1].id]["ordinal"] == 1
    assert db.get_neighbours(pg, doc, [0, 2]) == {
        0: {"id": chunks[0].id, "text": chunks[0].text},
        2: {"id": chunks[2].id, "text": chunks[2].text},
    }
    db.replace_chunks(pg, doc, chunks[:2])
    assert db.get_chunk_ids(pg, doc) == {chunks[0].id, chunks[1].id}


def test_embedding_cache_roundtrip(pg):
    cache = db.PgEmbeddingCache(pg)
    cache.put_many("m", {"k1": [0.5, 0.25]})
    cache.put_many("m", {"k1": [9.0, 9.0]})  # already cached: kept as first written
    assert cache.get_many("m", ["k1", "k2"]) == {"k1": [0.5, 0.25]}
    assert cache.get_many("other", ["k1"]) == {}


def test_trace_roundtrip(pg):
    tid = db.save_trace(pg, {"tenant_id": "A", "request": {"q": 1}, "stages": {"s": {"ms": 2}},
                             "response": {"answer": "x"}, "latency_ms": 12, "cost_usd": 0.001})
    row = db.get_trace(pg, tid)
    assert row["stages"] == {"s": {"ms": 2}} and row["latency_ms"] == 12


def test_delete_document_rows(pg):
    _, doc = _doc(pg)
    db.replace_chunks(pg, doc, chunk_markdown(doc, "hello world.", 350))
    db.delete_document_rows(pg, doc)
    assert db.get_document(pg, doc) is None
    assert db.get_chunk_ids(pg, doc) == set()


def test_acl_isolation(store, dense, sparse):
    text = "annual leave policy for employees"
    _index(store, dense, sparse, "c-hr", text, "A", ["hr"], "d1")
    _index(store, dense, sparse, "c-all", text, "A", ["everyone"], "d2")
    _index(store, dense, sparse, "c-b", text, "B", ["everyone"], "d3")
    q = dense.embed([text])[0]
    ids = lambda tenant, roles: {h.chunk_id for h in store.search_dense(q, acl_filter(tenant, roles), 10)}
    assert ids("A", ["eng"]) == {"c-all"}
    assert ids("A", ["hr"]) == {"c-hr", "c-all"}
    assert ids("B", ["hr"]) == {"c-b"}


def test_acl_filter_empty_roles_only_everyone(store, dense, sparse):
    text = "salary bands for engineers"
    _index(store, dense, sparse, "c-hr", text, "A", ["hr"], "d1")
    _index(store, dense, sparse, "c-all", text, "A", ["everyone"], "d2")
    hits = store.search_dense(dense.embed([text])[0], acl_filter("A", []), 10)
    assert {h.chunk_id for h in hits} == {"c-all"}
    hits = store.search_sparse(sparse.embed_query(text), acl_filter("A", []), 10)
    assert {h.chunk_id for h in hits} == {"c-all"}


def test_source_filter(store, dense, sparse):
    _index(store, dense, sparse, "c1", "travel policy", "A", ["everyone"], "d1", source_id="s1")
    _index(store, dense, sparse, "c2", "travel policy", "A", ["everyone"], "d2", source_id="s2")
    hits = store.search_dense(dense.embed(["travel policy"])[0], acl_filter("A", [], source_ids=["s2"]), 10)
    assert [h.chunk_id for h in hits] == ["c2"]


def test_delete_doc_and_set_roles(store, dense, sparse):
    _index(store, dense, sparse, "c1", "expense claims", "A", ["hr"], "d1")
    _index(store, dense, sparse, "c2", "expense claims receipts", "A", ["hr"], "d1")
    _index(store, dense, sparse, "c3", "expense claims", "A", ["everyone"], "d2")
    q = dense.embed(["expense claims"])[0]
    store.set_roles("d1", ["everyone"])
    assert {h.chunk_id for h in store.search_dense(q, acl_filter("A", ["eng"]), 10)} == {"c1", "c2", "c3"}
    store.delete_chunks(["c2"])
    store.delete_doc("d2")
    assert {h.chunk_id for h in store.search_dense(q, acl_filter("A", ["eng"]), 10)} == {"c1"}


def test_sparse_finds_exact_id(store, dense, sparse):
    for i, num in enumerate(["INV-20931", "INV-20932", "INV-30001", "INV-11111"]):
        _index(store, dense, sparse, f"c{i}", f"Invoice {num} for consulting services, payable in 30 days.",
               "A", ["everyone"], f"d{i}")
    hits = store.search_sparse(sparse.embed_query("what is INV-20931?"), acl_filter("A", []), 4)
    assert hits[0].chunk_id == "c0"
    assert hits[0].doc_id == "d0"
