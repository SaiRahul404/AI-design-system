"""Answering questions: the one SYNCHRONOUS path in this project, on purpose.

A person is watching the screen for a quick answer, so we call the models directly:
embed the question -> find the most similar SEARCHABLE chunks -> answer only from them.
Ingestion (heavy, bursty) is event-driven; asking (quick, someone waiting) is not.
"""

import math

from llm import NOT_YET
from store import indexed_chunks

TOP_K = 4


def cosine(a: list[float], b: list[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if not norm_a or not norm_b:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def search(r, query_vec: list[float], top_k: int = TOP_K) -> list[dict]:
    # Only chunks in the index set: embedded-but-not-yet-indexed chunks are invisible.
    hits = [{"doc_id": c["doc_id"], "title": c["title"], "text": c["text"], "score": cosine(query_vec, c["vector"])}
            for c in indexed_chunks(r)]
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:top_k]


def ask(r, question: str, embed_fn, answer_fn, min_similarity: float) -> dict:
    hits = [h for h in search(r, embed_fn(question)) if h["score"] >= min_similarity]
    if not hits:
        return {"answer": NOT_YET, "sources": []}  # nothing relevant is searchable (yet): don't ask the LLM
    answer, used = answer_fn(question, [h["text"] for h in hits])
    if answer.strip() == NOT_YET:
        return {"answer": NOT_YET, "sources": []}  # the chunks looked close but didn't hold the answer
    # Cite only the passages the model says it used (best match first); if it named none, the best match.
    cited = [hits[n - 1] for n in sorted(used)] or hits[:1]
    sources = list(dict.fromkeys(h["title"] for h in cited))
    return {"answer": answer, "sources": sources}
