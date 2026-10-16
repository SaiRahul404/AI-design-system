"""Load test for Project 1: fire N requests AT ONCE and see what survives.

Run (with the API running on port 8001):
    .venv\\Scripts\\python loadtest.py --requests 20
"""

import argparse
import asyncio
import time

import httpx

from samples import SAMPLE_TEXTS
from scoreboard import RequestResult, format_scoreboard, summarize_results


async def one_request(client: httpx.AsyncClient, url: str, i: int) -> RequestResult:
    start = time.perf_counter()
    try:
        response = await client.post(f"{url}/summarize", json={"text": SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]})
    except httpx.TimeoutException:
        print(f"  #{i:>3} TIMEOUT after {time.perf_counter() - start:.1f}s")
        return RequestResult("timeout", None)
    except httpx.HTTPError as exc:
        print(f"  #{i:>3} ERROR {type(exc).__name__}")
        return RequestResult("error", None)
    latency = time.perf_counter() - start
    if response.status_code == 200:
        print(f"  #{i:>3} ok      {latency:.1f}s")
        return RequestResult("ok", latency)
    print(f"  #{i:>3} ERROR   HTTP {response.status_code} after {latency:.1f}s")
    return RequestResult("error", latency)


async def main(requests: int, url: str, timeout: float) -> None:
    print(f"Sending {requests} requests at once to {url} (client timeout {timeout}s)...")
    limits = httpx.Limits(max_connections=requests)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        start = time.perf_counter()
        results = await asyncio.gather(*(one_request(client, url, i) for i in range(requests)))
        wall = time.perf_counter() - start
    print(format_scoreboard("SYNC", summarize_results(list(results), wall)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    asyncio.run(main(args.requests, args.url, args.timeout))
