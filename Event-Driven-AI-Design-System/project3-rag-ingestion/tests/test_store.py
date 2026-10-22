import fakeredis
import pytest

from store import (DLQ, EXTRACTED, UPLOADED, add_to_index, chunk_key, create_document, dead_letter, ensure_groups,
                   get_doc, indexed_chunks, list_docs, save_chunk, stats)


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(client)
    return client


def test_ensure_groups_is_repeatable(r):
    ensure_groups(r)
    assert {g["name"] for g in r.xinfo_groups(EXTRACTED)} == {"embed", "summary"}


def test_create_document_saves_file_hash_and_event(r, tmp_path):
    doc_id = create_document(r, "travel-policy.md", b"hi", tmp_path)
    assert (tmp_path / f"{doc_id}.md").read_bytes() == b"hi"
    doc = get_doc(r, doc_id)
    assert doc["status"] == "uploaded"
    assert doc["title"] == "Travel policy"
    assert doc["filename"] == "travel-policy.md"
    assert r.xrange(UPLOADED)[-1][1] == {"doc_id": doc_id}


def test_list_docs_newest_first_without_path(r, tmp_path):
    first = create_document(r, "a.md", b"a", tmp_path)
    second = create_document(r, "b.md", b"b", tmp_path)
    docs = list_docs(r)
    assert [d["doc_id"] for d in docs] == [second, first]
    assert all("path" not in d for d in docs)


def test_indexed_chunks_returns_only_indexed(r, tmp_path):
    doc_id = create_document(r, "refund-policy.md", b"x", tmp_path)
    save_chunk(r, doc_id, 0, "indexed text", [0.1, 0.2])
    save_chunk(r, doc_id, 1, "not yet indexed", [0.3, 0.4])
    add_to_index(r, [chunk_key(doc_id, 0)])
    assert indexed_chunks(r) == [{"doc_id": doc_id, "title": "Refund policy", "text": "indexed text",
                                  "vector": [0.1, 0.2]}]


def test_stats_counts_waiting_and_pending(r, tmp_path):
    create_document(r, "a.md", b"a", tmp_path)
    create_document(r, "b.md", b"b", tmp_path)
    r.xreadgroup("extract", "w1", {UPLOADED: ">"}, count=1)
    s = stats(r)
    assert s["stages"]["extract"] == {"waiting": 1, "in_progress": 1}
    assert s["stages"]["embed"] == {"waiting": 0, "in_progress": 0}
    assert s["docs_by_status"] == {"uploaded": 2}
    assert s["dlq"] == 0


def test_dead_letter_records_stage_and_error(r):
    dead_letter(r, "abc", "extract", "The file is empty.")
    assert r.xrange(DLQ)[-1][1] == {"doc_id": "abc", "stage": "extract", "error": "The file is empty."}
