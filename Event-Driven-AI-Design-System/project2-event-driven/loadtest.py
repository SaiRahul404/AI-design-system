"""Load test for Project 2: submit N jobs AT ONCE, then watch them drain.

Run (with Redis, the API on port 8002, and at least one worker running):
    .venv\\Scripts\\python loadtest.py --requests 20
"""

import argparse
import asyncio
import time
from collections import Counter

import httpx

from samples import SAMPLE_TEXTS
from scoreboard import RequestResult, format_scoreboard, summarize_results

TERMINAL = ("done", "failed")


async def submit(client: httpx.AsyncClient, url: str, i: int) -> tuple[str | None, float | None, str]:
    start = time.perf_counter()
    try:
        response = await client.post(f"{url}/jobs", json={"text": SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]})
    except httpx.TimeoutException:
        return None, None, "timeout"
    except httpx.HTTPError:
        return None, None, "error"
    accept = time.perf_counter() - start
    if response.status_code != 202:
        print(f"  #{i:>3} rejected: HTTP {response.status_code} {response.text}")
        return None, accept, "error"
    return response.json()["job_id"], accept, "accepted"


async def main(requests: int, url: str, timeout: float, deadline: float, poll: float) -> None:
    print(f"Submitting {requests} jobs at once to {url}...")
    async with httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=requests)) as client:
        start = time.perf_counter()
        submitted = await asyncio.gather(*(submit(client, url, i) for i in range(requests)))
        accepted = [(job_id, accept) for job_id, accept, status in submitted if status == "accepted"]
        print(f"All submissions answered in {time.perf_counter() - start:.2f}s "
              f"({len(accepted)} accepted). Now waiting for workers...")

        jobs: dict[str, dict] = {}
        while time.perf_counter() - start < deadline:
            responses = await asyncio.gather(*(client.get(f"{url}/jobs/{job_id}") for job_id, _ in accepted))
            jobs = {job_id: resp.json() for (job_id, _), resp in zip(accepted, responses)}
            counts = Counter(job["status"] for job in jobs.values())
            print(f"  t={time.perf_counter() - start:5.1f}s  queued {counts['queued']:>3} / processing "
                  f"{counts['processing']:>3} / done {counts['done']:>3} / failed {counts['failed']:>3}")
            if all(job["status"] in TERMINAL for job in jobs.values()):
                break
            await asyncio.sleep(poll)
        wall = time.perf_counter() - start

    results = [RequestResult(status, None) for job_id, _, status in submitted if status != "accepted"]
    for job_id, accept in accepted:
        job = jobs.get(job_id, {})
        if job.get("status") == "done":
            latency = float(job["finished_at"]) - float(job["created_at"])  # submit -> summary ready
            results.append(RequestResult("ok", latency, accept))
        elif job.get("status") == "failed":
            results.append(RequestResult("failed_dlq", None, accept))
        else:
            results.append(RequestResult("lost", None, accept))  # still not finished at the deadline
    print(format_scoreboard("EVENT-DRIVEN", summarize_results(results, wall)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--deadline", type=float, default=600.0, help="give up waiting after this many seconds")
    parser.add_argument("--poll", type=float, default=0.5)
    args = parser.parse_args()
    asyncio.run(main(args.requests, args.url, args.timeout, args.deadline, args.poll))
