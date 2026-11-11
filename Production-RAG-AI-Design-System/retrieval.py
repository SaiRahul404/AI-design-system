"""Retrieval: hybrid search -> Reciprocal Rank Fusion -> cross-encoder rerank -> one threshold.

  1. Dense (meaning) and sparse BM25 (exact words) searches run in parallel, BOTH with the same
     access-control filter. Each returns up to CANDIDATES chunks.
  2. RRF merges the two ranked lists by position, not score: 1/(k + rank) summed across lists.
     Cosine scores and BM25 scores are on different scales; ranks are not.
  3. The cross-encoder reads question + chunk together and scores 0..1 (the precision step).
  4. Chunks below RERANK_MIN_SCORE are dropped. Because this one threshold is applied to one score scale,
     a chunk found only by keyword search is judged the same way as one found by meaning.

Returns the kept candidates, best first. An empty list means "nothing relevant": the caller abstains.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import db
from vectorstore import acl_filter


@dataclass
class Candidate:
    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    text: str
    ordinal: int
    dense_rank: int | None
    sparse_rank: int | None
    rrf: float
    rerank_score: float | None = None

    @property
    def header_text(self) -> str:
        where = f"{self.title} > {self.section_path}" if self.section_path else self.title
        return f"{where}\n\n{self.text}"


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    first_seen = {item: i for i, item in enumerate(dict.fromkeys(x for r in rankings for x in r))}
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def _top(hits, n=5):
    return [[h.chunk_id, round(h.score, 4)] for h in hits[:n]]


class Retriever:
    def __init__(self, conn, store, dense, sparse, reranker, settings):
        self.conn = conn
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.settings = settings
        self._pool = ThreadPoolExecutor(max_workers=2)

    def retrieve(self, query: str, tenant_id: str, roles: list[str], source_ids: list[str] | None,
                 trace) -> list[Candidate]:
        s = self.settings
        flt = acl_filter(tenant_id, roles, source_ids, enforce=s.acl)

        with trace.stage("embed_query"):
            vector = self.dense.embed([query])[0]
            trace.add_tokens("embed", getattr(self.dense, "last_tokens", 0), 0)
            sparse_vec = self.sparse.embed_query(query) if s.hybrid else None

        with trace.stage("search"):
            dense_future = self._pool.submit(self.store.search_dense, vector, flt, s.candidates)
            sparse_future = self._pool.submit(self.store.search_sparse, sparse_vec, flt, s.candidates) if s.hybrid else None
            dense_hits = dense_future.result()
            sparse_hits = sparse_future.result() if sparse_future else []
        trace.note("search", dense=len(dense_hits), sparse=len(sparse_hits), acl=s.acl, hybrid=s.hybrid,
                   dense_top=_top(dense_hits), sparse_top=_top(sparse_hits))

        with trace.stage("fuse"):
            dense_ids = [h.chunk_id for h in dense_hits]
            sparse_ids = [h.chunk_id for h in sparse_hits]
            fused = rrf_fuse([dense_ids, sparse_ids] if s.hybrid else [dense_ids], k=s.rrf_k)
            rows = db.get_chunks(self.conn, [cid for cid, _ in fused])
            dense_rank = {cid: i for i, cid in enumerate(dense_ids, start=1)}
            sparse_rank = {cid: i for i, cid in enumerate(sparse_ids, start=1)}
            candidates = [
                Candidate(cid, rows[cid]["doc_id"], rows[cid]["title"], rows[cid]["section_path"], rows[cid]["text"],
                          rows[cid]["ordinal"], dense_rank.get(cid), sparse_rank.get(cid), score)
                for cid, score in fused if cid in rows  # a point without a Postgres row is mid-reindex: skip it
            ]
        trace.note("fuse", fused=len(fused), loaded=len(candidates))

        if not s.rerank:
            kept = candidates[: s.top_k * 2]
            trace.note("rerank", enabled=False, kept=len(kept),
                       candidates=[{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": round(c.rrf, 5)}
                                   for c in candidates])
            return kept

        with trace.stage("rerank"):
            shortlist = candidates[: s.rerank_top_n]
            for c, score in zip(shortlist, self.reranker.score(query, [c.header_text for c in shortlist])):
                c.rerank_score = float(score)
            shortlist.sort(key=lambda c: -c.rerank_score)
            kept = [c for c in shortlist if c.rerank_score >= s.rerank_min_score]
        trace.note("rerank", enabled=True, min_score=s.rerank_min_score, kept=len(kept),
                   candidates=[{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": round(c.rerank_score, 4)}
                               for c in shortlist])
        return kept
