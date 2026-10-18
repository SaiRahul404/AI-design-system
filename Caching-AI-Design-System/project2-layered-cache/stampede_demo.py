"""Cache-stampede demo: N users ask the SAME new question at the SAME moment.

Without protection, every one of them misses the cache and calls the LLM.
With STAMPEDE_PROTECTION=true, one request calls the LLM and the others wait for its answer.

Run (API on 8302; this CLEARS the cache first):
    .venv\\Scripts\\python stampede_demo.py --users 20
"""

import argparse
import asyncio
import time
from collections import Counter

import httpx

QUESTION = "Do you ship to Mexico?"


async def main(url: str, users: int) -> None:
    async with httpx.AsyncClient(base_url=url, timeout=120) as client:
        await client.delete("/cache")
        print(f"Cache cleared. {users} users ask {QUESTION!r} at the same moment...")

        async def user(i):
            started = time.perf_counter()
            body = (await client.post("/ask", json={"question": QUESTION})).json()
            return body, time.perf_counter() - started

        started = time.perf_counter()
        results = await asyncio.gather(*(user(i) for i in range(users)))
        wall = time.perf_counter() - started
        stats = (await client.get("/cache/stats")).json()

    sources = Counter("waited for another request" if b.get("coalesced") else b["source"] for b, _ in results)
    prompt_tokens = sum(b["tokens"]["prompt"] for b, _ in results)
    latencies = sorted(t for _, t in results)
    print(f"\nanswered by         : {dict(sources)}")
    print(f"LLM calls           : {stats['misses']}   (for ONE question)")
    print(f"LLM prompt tokens   : {prompt_tokens}")
    print(f"slowest user waited : {latencies[-1]:.2f}s   total time {wall:.2f}s")
    print(f"distinct answers    : {len({b['answer'] for b, _ in results})}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8302")
    parser.add_argument("--users", type=int, default=20)
    args = parser.parse_args()
    asyncio.run(main(args.url, args.users))
