import pytest

import db
from answer import ABSTAIN_MESSAGE, QueryRequest, RagService, rewrite_question, validate_citations
from config import get_settings
from retrieval import Candidate
from tests.fakes import FakeLLM


@pytest.fixture(autouse=True)
def no_db(monkeypatch):
    saved = []
    monkeypatch.setattr(db, "save_trace", lambda conn, trace: saved.append(trace) or "trace-1")
    monkeypatch.setattr(db, "get_neighbours", lambda conn, doc, ords: {})
    return saved


class FakeRetriever:
    def __init__(self, cands):
        self.cands = cands
        self.queries = []

    def retrieve(self, query, tenant_id, roles, source_ids, trace):
        self.queries.append(query)
        return self.cands


LEAVE = Candidate("c1", "d1", "HR Handbook", "Leave", "Employees get 24 days of annual leave.", 0, 1, 1, 0.03, 0.9)


def _service(cands, replies):
    llm = FakeLLM(replies)
    return RagService(None, FakeRetriever(cands), llm, get_settings()), llm


def test_validate_citations_forms():
    text = "A [1, 3]. B [1][2]. C [ 2 ]. D [7]."
    clean, valid, invalid = validate_citations(text, 3)
    assert valid == [1, 2, 3]
    assert invalid == 1
    assert "[7]" not in clean and "[1][3]" in clean and "[2]" in clean


def test_rewrite_skipped_without_history():
    llm = FakeLLM(["should not be used"])
    assert rewrite_question(llm, get_settings(), "What is the leave policy?", []) == ("What is the leave policy?", None)
    assert llm.calls == []


def test_rewrite_uses_history():
    llm = FakeLLM(["How many leave days do contractors get?"])
    history = [{"role": "user", "content": "How many leave days do employees get?"},
               {"role": "assistant", "content": "24 days [1]."}]
    q, res = rewrite_question(llm, get_settings(), "what about contractors?", history)
    assert q == "How many leave days do contractors get?" and res is not None
    assert "contractors" in llm.calls[0]["messages"][-1]["content"]
    assert "temperature" not in llm.calls[0]


def test_rewrite_falls_back_on_error():
    llm = FakeLLM([RuntimeError("proxy down")])
    q, res = rewrite_question(llm, get_settings(), "and for contractors?", [{"role": "user", "content": "x"}])
    assert q == "and for contractors?" and res is None


def test_query_abstains_when_no_candidates(no_db):
    svc, llm = _service([], [])
    out = svc.query(QueryRequest("A", ["eng"], "What is the moon made of?"))
    assert out["abstained"] is True and out["reason"] == "no_relevant_context"
    assert out["answer"] == ABSTAIN_MESSAGE and out["citations"] == []
    assert llm.calls == []
    assert out["trace_id"] == "trace-1" and no_db[0]["response"]["reason"] == "no_relevant_context"


def test_query_no_valid_citations_becomes_abstain():
    svc, _ = _service([LEAVE], ["Leave is 24 days."])
    out = svc.query(QueryRequest("A", [], "How many days off?"))
    assert out["abstained"] is True and out["reason"] == "no_valid_citations"


def test_query_model_abstain_message():
    svc, _ = _service([LEAVE], [ABSTAIN_MESSAGE])
    out = svc.query(QueryRequest("A", [], "Who is the CEO?"))
    assert out["abstained"] is True and out["reason"] == "model_abstained"


def test_query_happy_path_citations(no_db):
    svc, llm = _service([LEAVE], ["Employees get 24 days of annual leave [1]."])
    out = svc.query(QueryRequest("A", [], "How many days off do I get?"))
    assert out["abstained"] is False and out["reason"] is None
    assert out["answer"] == "Employees get 24 days of annual leave [1]."
    assert out["citations"] == [{"n": 1, "doc_id": "d1", "title": "HR Handbook", "section_path": "Leave",
                                 "chunk_ids": ["c1"], "snippet": "Employees get 24 days of annual leave."}]
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "[1] HR Handbook > Leave" in prompt and "How many days off do I get?" in prompt
    stages = no_db[0]["stages"]
    assert {"rewrite", "context", "generate", "validate", "tokens"} <= set(stages)


def test_query_rewrites_before_retrieval():
    svc, llm = _service([LEAVE], ["How many leave days do contractors get?", "They get 24 days [1]."])
    retriever = svc.retriever
    out = svc.query(QueryRequest("A", [], "what about contractors?",
                                 history=[{"role": "user", "content": "How many leave days do employees get?"}]))
    assert retriever.queries == ["How many leave days do contractors get?"]
    assert out["standalone_question"] == "How many leave days do contractors get?"


def test_snippet_is_matched_chunk_not_neighbour(monkeypatch):
    monkeypatch.setattr(db, "get_neighbours", lambda conn, doc, ords: {
        -1: {"id": "c0", "text": "Previous section about passwords."}, 1: {"id": "c2", "text": "Next section."}})
    svc, _ = _service([LEAVE], ["Employees get 24 days of annual leave [1]."])
    out = svc.query(QueryRequest("A", [], "How many days off do I get?"))
    assert out["citations"][0]["snippet"] == "Employees get 24 days of annual leave."
    assert out["citations"][0]["chunk_ids"] == ["c0", "c1", "c2"]
