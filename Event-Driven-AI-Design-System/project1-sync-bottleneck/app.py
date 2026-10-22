"""Project 1: the SYNCHRONOUS summarizer.

The request handler calls the LLM and WAITS for it. While it waits, it holds
one of the server's few worker threads. When all threads are busy, every new
request queues up inside the server -- invisible, unbounded, and lost if
anything fails.

Run: .venv\\Scripts\\uvicorn app:app --port 8201
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio.to_thread
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from llm import summarize
from samples import SAMPLE_TEXTS

load_dotenv(Path(__file__).parent / ".env")
SYNC_MAX_CONCURRENCY = int(os.getenv("SYNC_MAX_CONCURRENCY", "4"))
STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
BURST_SIZE = 100  # "Simulate 100 other users" on the demo page
_burst_task: asyncio.Task | None = None  # strong reference, or the task can be garbage-collected
_burst_users: list[str] = []  # one entry per simulated user: "waiting" -> "ok" | "error"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Plain `def` endpoints run in a thread pool. Shrinking it models a modest
    # server that can only work on N requests at once.
    anyio.to_thread.current_default_thread_limiter().total_tokens = SYNC_MAX_CONCURRENCY
    print(f"[sync] server can process {SYNC_MAX_CONCURRENCY} requests at a time")
    yield


app = FastAPI(title="Project 1 - Synchronous Summarizer", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def index():
    # Served from memory by an async endpoint: anything touching a thread (sync endpoints, FileResponse's
    # file reads) waits in line for one of the few threads, so the page would hang during a burst.
    return HTMLResponse(INDEX_HTML)


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1)


@app.post("/summarize")
def summarize_endpoint(body: SummarizeRequest):
    start = time.perf_counter()
    try:
        summary = summarize(body.text)  # <-- the thread blocks here for the whole LLM call
    except Exception as exc:
        # No retry, no record: the caller gets an error and the work is gone.
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
    return {"summary": summary, "latency_s": round(time.perf_counter() - start, 3)}


async def run_burst(base_url: str, n: int, transport: httpx.AsyncBaseTransport | None = None) -> None:
    """Play n other users: they hit the real /summarize over HTTP, so they compete for the same threads."""
    global _burst_users
    _burst_users = ["waiting"] * n
    users = _burst_users

    async def one_user(client: httpx.AsyncClient, i: int) -> None:
        try:
            response = await client.post("/summarize", json={"text": SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]})
            users[i] = "ok" if response.status_code == 200 else "error"
        except httpx.HTTPError:
            users[i] = "error"

    async with httpx.AsyncClient(base_url=base_url, timeout=None, transport=transport) as client:
        await asyncio.gather(*(one_user(client, i) for i in range(n)))


def _burst_running() -> bool:
    return _burst_task is not None and not _burst_task.done()


@app.post("/demo/busy", status_code=202, include_in_schema=False)
async def start_busy(request: Request):
    global _burst_task, _burst_users
    if _burst_running():
        raise HTTPException(status_code=409, detail="busy day already running")
    _burst_users = ["waiting"] * BURST_SIZE  # visible at once, before the task gets to run
    _burst_task = asyncio.create_task(run_burst(str(request.base_url).rstrip("/"), BURST_SIZE))
    return {"started": BURST_SIZE}


@app.get("/demo/busy", include_in_schema=False)
async def busy_status():
    return {"running": _burst_running(), "users": _burst_users}
