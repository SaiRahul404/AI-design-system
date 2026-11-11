import pytest

import db
from ingest import Ingestor
from retrieval import Retriever
from tests.fakes import FakeReranker
from tracing import Trace

pytestmark = pytest.mark.integration

DISTRACTORS = [
    "What is the status of invoice payment for the {} team? The invoice status is reviewed weekly by finance.",
    "Invoice payment status questions for {} go to the finance desk; what is pending is listed there.",
    "The status of every invoice and payment for {} is shown in the finance portal.",
]


def _ingest_texts(pg, store, dense, sparse, settings, tmp_path, texts, roles=("everyone",)):
    ing = Ingestor(pg, store, dense, sparse, settings)
    src = db.create_source(pg, "A", "src", "text")
    ids = []
    for i, text in enumerate(texts):
        f = tmp_path / f"doc{len(ids)}_{i}.md"
        f.write_text(text, encoding="utf-8")
        doc = db.create_document(pg, src, "A", f"Doc {i}", str(f), list(roles))
        ing.process(doc)
        ids.append(doc)
    return ids


def test_hybrid_finds_exact_id_dense_misses(pg, store, dense, sparse, settings, tmp_path):
    texts = [t.format(team) for team in ("sales", "ops", "legal", "hr") for t in DISTRACTORS]
    texts.append("INV-20931: balance due 4,200 USD, net 30.")
    docs = _ingest_texts(pg, store, dense, sparse, settings, tmp_path, texts)
    target = docs[-1]
    query = "what is the status of invoice INV-20931 payment"

    # Small candidate pool: what each search can bring to the reranker at all (recall).
    s = settings.replace(rerank=False, candidates=5, top_k=10)
    dense_only = Retriever(pg, store, dense, sparse, FakeReranker(), s.replace(hybrid=False)).retrieve(
        query, "A", [], None, Trace("A", {}))
    trace = Trace("A", {})
    hybrid = Retriever(pg, store, dense, sparse, FakeReranker(), s).retrieve(query, "A", [], None, trace)

    assert target not in [c.doc_id for c in dense_only]
    assert target in [c.doc_id for c in hybrid]
    assert trace.stages["search"]["sparse_top"][0][0] in {c.chunk_id for c in hybrid if c.doc_id == target}


def test_retrieve_respects_acl(pg, store, dense, sparse, settings, tmp_path):
    secret = _ingest_texts(pg, store, dense, sparse, settings, tmp_path,
                           ["Salary band L5 is 150,000 to 180,000."], roles=["hr"])[0]
    _ingest_texts(pg, store, dense, sparse, settings, tmp_path, ["Office hours are 9 to 5."])
    r = Retriever(pg, store, dense, sparse, FakeReranker(), settings.replace(rerank_min_score=0.0))
    as_eng = r.retrieve("salary band L5", "A", ["eng"], None, Trace("A", {}))
    as_hr = r.retrieve("salary band L5", "A", ["hr"], None, Trace("A", {}))
    assert secret not in {c.doc_id for c in as_eng}
    assert as_hr[0].doc_id == secret
