"""Retrieval metrics on a ranked list of retrieved chunks.

A retrieved chunk is RELEVANT when it contains one of the case's evidence strings (whitespace and case
ignored). Labelling by text, not by chunk ID, keeps the golden set valid when chunk size changes.

  recall@k   (coverage)  share of the case's evidence strings found in the top k chunks
  MRR                    1 / rank of the first relevant chunk  (how high the first hit is)
  nDCG@k                 rewards relevant chunks near the top, normalised to 0..1
"""

import math
import re


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_relevant(text: str, evidence: list[str]) -> bool:
    t = squash(text)
    return any(squash(e) in t for e in evidence)


def coverage_at_k(texts: list[str], evidence: list[str], k: int) -> float:
    top = [squash(t) for t in texts[:k]]
    found = sum(1 for e in evidence if any(squash(e) in t for t in top))
    return found / len(evidence) if evidence else 0.0


def recall_at_k(rels: list[bool], k: int) -> float:
    return 1.0 if any(rels[:k]) else 0.0


def mrr(rels: list[bool], k: int = 10) -> float:
    for i, rel in enumerate(rels[:k]):
        if rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg(rels: list[bool], k: int = 10, n_relevant: int | None = None) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(rels[:k]) if rel)
    ideal = min(n_relevant if n_relevant is not None else sum(rels), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg else 0.0


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
