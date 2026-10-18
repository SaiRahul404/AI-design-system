"""Load test: replay a realistic support-question stream and print the scoreboard.

Same seed -> same 60 questions in the same order in both projects.
Run (with the API running):
    .venv\\Scripts\\python loadtest.py
"""

import argparse
import asyncio
import time

import httpx

from scoreboard import AskResult, format_scoreboard, prices_from_env, summarize
from workload import build_stream

DEFAULT_URL = "http://127.0.0.1:8302"
DEFAULT_TITLE = "LAYERED CACHE"


async def ask_one(client, url, i, question, gate) -> AskResult:
    async with gate:  # at most --concurrency questions in flight (users arriving over time)
        start = time.perf_counter()
        try:
            response = await client.post(f"{url}/ask", json={"question": question.text})
        except httpx.HTTPError as exc:
            print(f"  #{i:>3} ERROR   {type(exc).__name__}")
            return AskResult("llm", time.perf_counter() - start, error=True)
    latency = time.perf_counter() - start
    if response.status_code != 200:
        print(f"  #{i:>3} ERROR   HTTP {response.status_code} {response.text[:60]}")
        return AskResult("llm", latency, error=True)
    body = response.json()
    wrong = body["primary_topic"] != question.expected_topic
    extra = f" sim={body['similarity']:.3f}" if body.get("similarity") is not None else ""
    print(f"  #{i:>3} {body['source']:<8} {latency:6.2f}s  {body['primary_topic']:<14}"
          f"{'WRONG (expected ' + question.expected_topic + ')' if wrong else 'ok'}{extra}  | {question.text}")
    tokens = body["tokens"]
    return AskResult(body["source"], latency, tokens["prompt"], tokens["completion"], tokens["cached_prompt"],
                     tokens["embedding"], body["embedding_calls"], wrong, False, body["cache_error"])


async def main(args) -> None:
    stream = build_stream(args.requests, args.seed)
    print(f"Asking {len(stream)} questions (seed {args.seed}, {args.concurrency} at a time) at {args.url}")
    gate = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        start = time.perf_counter()
        results = await asyncio.gather(*(ask_one(client, args.url, i, q, gate) for i, q in enumerate(stream)))
        wall = time.perf_counter() - start
        stats_response = await client.get(f"{args.url}/cache/stats")
    print(format_scoreboard(args.title, summarize(list(results), wall, prices_from_env())))
    if stats_response.status_code == 200:
        print(f"cache stats: {stats_response.json()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--timeout", type=float, default=60.0)
    asyncio.run(main(parser.parse_args()))
