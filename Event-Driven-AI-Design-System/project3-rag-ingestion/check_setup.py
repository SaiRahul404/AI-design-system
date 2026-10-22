"""Check that Redis, the chat model and the embedding model all answer.

Run: .venv\\Scripts\\python check_setup.py
"""

import sys
import time

from embeddings import embed
from llm import one_line_summary
from store import get_redis


def check(name: str, fn) -> bool:
    start = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:  # report any failure, but never print settings or keys
        print(f"{name:<11} FAILED after {time.perf_counter() - start:.1f}s: {type(exc).__name__}: {exc}")
        return False
    print(f"{name:<11} OK in {time.perf_counter() - start:.1f}s  ({result})")
    return True


def main() -> None:
    results = [
        check("Redis", lambda: "ping" if get_redis().ping() else "no reply"),
        check("Chat", lambda: one_line_summary("Event-driven systems react to events instead of polling.")),
        check("Embedding", lambda: f"{len(embed('hello'))} numbers"),
    ]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
