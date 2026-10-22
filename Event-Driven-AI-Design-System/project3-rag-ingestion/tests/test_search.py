import fakeredis
import pytest

from search import NOT_YET, ask, cosine, search
from store import add_to_index, chunk_key, create_document, ensure_groups, save_chunk


@pytest.fixture
def r():
    client = fakeredis.FakeRedis(decode_responses=True)
    ensure_groups(client)
    return client


def add_doc(r, tmp_path, name, text, vector, indexed=True):
    doc_id = create_document(r, name, b"x", tmp_path)
    save_chunk(r, doc_id, 0, text, vector)
    if indexed:
        add_to_index(r, [chunk_key(doc_id, 0)])
    return doc_id


def test_cosine_basics():
    assert cosine([1, 2], [1, 2]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_search_ignores_unindexed_chunks(r, tmp_path):
    a = add_doc(r, tmp_path, "a.md", "indexed", [1.0, 0.0])
    add_doc(r, tmp_path, "b.md", "embedded but not indexed", [1.0, 0.0], indexed=False)
    hits = search(r, [1.0, 0.0])
    assert [h["doc_id"] for h in hits] == [a]


def test_search_orders_best_first_and_limits(r, tmp_path):
    for i in range(6):
        add_doc(r, tmp_path, f"d{i}.md", f"t{i}", [1.0, i / 10])
    hits = search(r, [1.0, 0.0], top_k=4)
    assert len(hits) == 4
    assert [h["text"] for h in hits] == ["t0", "t1", "t2", "t3"]


def test_ask_below_cutoff_says_not_yet_without_llm(r, tmp_path):
    add_doc(r, tmp_path, "a.md", "unrelated", [0.1, 1.0])

    def answer_fn(*a):
        pytest.fail("the LLM must not be called")

    result = ask(r, "q", embed_fn=lambda q: [1.0, 0.0], answer_fn=answer_fn, min_similarity=0.3)
    assert result == {"answer": NOT_YET, "sources": []}


def test_ask_with_empty_index_says_not_yet(r):
    result = ask(r, "q", embed_fn=lambda q: [1.0, 0.0], answer_fn=lambda *a: "x", min_similarity=0.3)
    assert result == {"answer": NOT_YET, "sources": []}


def test_ask_hides_sources_when_model_says_not_yet(r, tmp_path):
    add_doc(r, tmp_path, "refund-policy.md", "refund text", [1.0, 0.0])
    result = ask(r, "q", embed_fn=lambda q: [1.0, 0.0], answer_fn=lambda *a: (NOT_YET, [1]), min_similarity=0.3)
    assert result == {"answer": NOT_YET, "sources": []}


def two_docs(r, tmp_path):
    add_doc(r, tmp_path, "travel-policy.md", "travel text", [0.9, 0.3])
    add_doc(r, tmp_path, "refund-policy.md", "refund text", [1.0, 0.0])
    add_doc(r, tmp_path, "far-away.md", "far text", [0.0, 1.0])


def test_ask_cites_only_the_passages_the_model_used(r, tmp_path):
    two_docs(r, tmp_path)
    seen = {}

    def answer_fn(question, chunks):
        seen["args"] = (question, chunks)
        return "Travel is booked in the portal.", [2]

    result = ask(r, "travel?", embed_fn=lambda q: [1.0, 0.0], answer_fn=answer_fn, min_similarity=0.3)
    assert seen["args"] == ("travel?", ["refund text", "travel text"])
    assert result == {"answer": "Travel is booked in the portal.", "sources": ["Travel policy"]}


def test_ask_cites_several_used_passages_best_first(r, tmp_path):
    two_docs(r, tmp_path)
    result = ask(r, "q", embed_fn=lambda q: [1.0, 0.0], answer_fn=lambda *a: ("Both.", [2, 1]), min_similarity=0.3)
    assert result["sources"] == ["Refund policy", "Travel policy"]


def test_ask_falls_back_to_best_match_when_model_names_no_passage(r, tmp_path):
    two_docs(r, tmp_path)
    result = ask(r, "q", embed_fn=lambda q: [1.0, 0.0], answer_fn=lambda *a: ("Refunds in 30 days.", []),
                 min_similarity=0.3)
    assert result == {"answer": "Refunds in 30 days.", "sources": ["Refund policy"]}
