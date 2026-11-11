"""Check every dependency the pipeline needs and print OK / FAIL for each.

Run after `docker compose up -d` and filling in `.env`:  python check_setup.py
"""

import sys
import traceback

from config import get_settings


def _check(name, fn):
    try:
        detail = fn()
        print(f"OK    {name}" + (f"  ({detail})" if detail else ""))
        return True
    except Exception as exc:  # noqa: BLE001 - this script reports every failure
        print(f"FAIL  {name}: {type(exc).__name__}: {str(exc)[:200]}")
        if "-v" in sys.argv:
            traceback.print_exc()
        return False


def main() -> int:
    s = get_settings()

    def postgres():
        import psycopg
        with psycopg.connect(s.database_url, connect_timeout=5) as conn:
            return conn.execute("select version()").fetchone()[0].split(",")[0]

    def qdrant():
        from qdrant_client import QdrantClient
        info = QdrantClient(url=s.qdrant_url, timeout=5).get_collections()
        return f"{len(info.collections)} collections"

    def openai_embedding():
        from embeddings import DenseEmbedder
        vec = DenseEmbedder(s).embed(["hello"])[0]
        return f"{s.embed_model}, dim {len(vec)}"

    def litellm_chat():
        from llm import LLM
        reply = LLM(s).chat(s.answer_model, [{"role": "user", "content": "Reply with the word OK."}], max_tokens=20)
        return f"{s.answer_model}: {reply.content.strip()[:30]!r}"

    def sparse_model():
        from embeddings import SparseEmbedder
        vec = SparseEmbedder(s.sparse_model).embed_query("laptop replacement")
        return f"{s.sparse_model}, {len(vec.indices)} terms"

    def reranker():
        from reranker import Reranker
        scores = Reranker(s.rerank_model).score("annual leave days", ["Employees get 24 days of annual leave.", "Economy class flights."])
        return f"{s.rerank_model}, scores {[round(x, 3) for x in scores]}"

    checks = [
        ("Postgres", postgres),
        ("Qdrant", qdrant),
        ("OpenAI embeddings", openai_embedding),
        ("LiteLLM chat", litellm_chat),
        ("Sparse BM25 model", sparse_model),
        ("Cross-encoder reranker", reranker),
    ]
    results = [_check(name, fn) for name, fn in checks]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
