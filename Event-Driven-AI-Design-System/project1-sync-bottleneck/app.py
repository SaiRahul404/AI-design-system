"""Project 1: the SYNCHRONOUS summarizer.

The request handler calls the LLM and WAITS for it. While it waits, it holds
one of the server's few worker threads. When all threads are busy, every new
request queues up inside the server -- invisible, unbounded, and lost if
anything fails.

Run: .venv\\Scripts\\uvicorn app:app --port 8201
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio.to_thread
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from llm import summarize

load_dotenv(Path(__file__).parent / ".env")
SYNC_MAX_CONCURRENCY = int(os.getenv("SYNC_MAX_CONCURRENCY", "4"))
STATIC_DIR = Path(__file__).parent / "static"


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
    # async on purpose: sync endpoints wait for one of the few threads, so the page would hang under load
    return FileResponse(STATIC_DIR / "index.html")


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
