import pytest

import db
from config import get_settings
from retrieval import Retriever, rrf_fuse
from tracing import Trace
from tests.fakes import FakeDense, FakeReranker, FakeSparse, FakeStore
from vectorstore import Hit


def test_rrf_reference_example():
    fused = rrf_fuse([["a", "b", "c"], ["c", "x", "a"]], k=60)
    assert fused[0][0] == "a"
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 63)
    assert dict(fused)["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert [cid for cid, _ in fused] == ["a", "c", "b", "x"]  # tie a/c broken by first appearance


def test_rrf_single_list_order_kept():
    assert [c for c, _ in rrf_fuse([["z", "y", "x"]])] == ["z", "y", "x"]


ROWS = {
    f"c{i}": {"id": f"c{i}", "doc_id": f"d{i}", "ordinal": 0, "section_path": "S", "text": f"text {i}",
              "token_count": 2, "title": f"T{i}", "source_id": "s"}
    for i in range(20)
}


@pytest.fixture(autouse=True)
def fake_chunks(monkeypatch):
    monkeypatch.setattr(db, "get_chunks", lambda conn, ids: {i: ROWS[i] for i in ids if i in ROWS})


def _retriever(store, reranker, **overrides):
    s = get_settings(**overrides)
    return Retriever(None, store, FakeDense(8), FakeSparse(), reranker, s)


def _hits(*ids):
    return [Hit(i, ROWS[i]["doc_id"], 1.0 - n / 100) for n, i in enumerate(ids)]


def test_retrieve_threshold_drops_all():
    store = FakeStore(_hits("c1", "c2"), _hits("c3"))
    r = _retriever(store, FakeReranker(scores={}), rerank_min_score=0.2)
    trace = Trace("A", {})
    assert r.retrieve("q", "A", ["eng"], None, trace) == []
    assert len(trace.stages["rerank"]["candidates"]) == 3


def test_retrieve_rerank_orders_and_thresholds():
    store = FakeStore(_hits("c1", "c2", "c3"), _hits("c3"))
    scores = {"T1 > S\n\ntext 1": 0.3, "T2 > S\n\ntext 2": 0.9, "T3 > S\n\ntext 3": 0.05}
    out = _retriever(store, FakeReranker(scores), rerank_min_score=0.2).retrieve("q", "A", [], None, Trace("A", {}))
    assert [c.chunk_id for c in out] == ["c2", "c1"]
    assert out[0].rerank_score == 0.9 and out[0].dense_rank == 2


def test_retrieve_no_rerank_keeps_top_k_times_two():
    ids = [f"c{i}" for i in range(15)]
    reranker = FakeReranker()
    out = _retriever(FakeStore(_hits(*ids)), reranker, rerank=False, top_k=3).retrieve("q", "A", [], None, Trace("A", {}))
    assert [c.chunk_id for c in out] == ids[:6]
    assert all(c.rerank_score is None for c in out)
    assert reranker.calls == 0


def test_retrieve_dense_only_when_hybrid_off():
    store = FakeStore(_hits("c1"), _hits("c2"))
    out = _retriever(store, FakeReranker(), hybrid=False, rerank=False).retrieve("q", "A", [], None, Trace("A", {}))
    assert store.sparse_calls == []
    assert [c.chunk_id for c in out] == ["c1"]


def test_retrieve_uses_acl_filter_for_both_searches():
    store = FakeStore(_hits("c1"), _hits("c2"))
    _retriever(store, FakeReranker(), rerank=False).retrieve("q", "A", ["hr"], ["s9"], Trace("A", {}))
    for flt in store.dense_calls + store.sparse_calls:
        keys = {c.key for c in flt.must}
        assert keys == {"tenant_id", "roles", "source_id"}


def test_chunk_missing_in_postgres_is_skipped():
    store = FakeStore([Hit("ghost", "dx", 0.9)] + _hits("c1"))
    out = _retriever(store, FakeReranker(), rerank=False).retrieve("q", "A", [], None, Trace("A", {}))
    assert [c.chunk_id for c in out] == ["c1"]


def test_trace_stage_timing_and_cost():
    s = get_settings(price_answer_in_per_m=1.0, price_answer_out_per_m=2.0, price_embed_per_m=0.5)
    t = Trace("A", {"question": "q"})
    with t.stage("search"):
        pass
    t.note("search", dense=3)
    t.add_tokens("answer", 1_000_000, 500_000)
    t.add_tokens("embed", 2_000_000, 0)
    d = t.to_dict(s, {"answer": "x"})
    assert d["stages"]["search"]["dense"] == 3 and "ms" in d["stages"]["search"]
    assert d["cost_usd"] == pytest.approx(1.0 + 1.0 + 1.0)
    assert d["latency_ms"] >= 0 and d["response"] == {"answer": "x"}
