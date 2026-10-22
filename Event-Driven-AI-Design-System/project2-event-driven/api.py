"""Project 2: the EVENT-DRIVEN summarizer API.

The API never calls the LLM. It records the job, publishes an event, and
answers 202 Accepted in milliseconds. Workers (worker.py) do the slow part.

Run: .venv\\Scripts\\uvicorn api:app --port 8202
"""

import threading
from pathlib import Path

import redis
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from jobs import enqueue_job, ensure_group, get_job, get_redis, job_key
from samples import SAMPLE_TEXTS

REDIS_DOWN = "Redis unavailable - run: docker compose up -d"
STATIC_DIR = Path(__file__).parent / "static"
BURST_SIZE = 100  # "Simulate 100 other users" on the demo page
BURST_KEY = "demo:busy-jobs"  # Redis list: job ids of the current simulated burst
_burst_lock = threading.Lock()  # two clicks at once (e.g. audience devices) must not start two bursts

app = FastAPI(title="Project 2 - Event-Driven Summarizer")
_redis = None
_redis_lock = threading.Lock()  # many requests arrive at once; set up Redis only once


def get_r() -> redis.Redis:
    global _redis
    with _redis_lock:
        if _redis is None:
            r = get_redis()
            ensure_group(r)  # raises ConnectionError (-> 503) if Redis is down; retried next request
            _redis = r
    return _redis


@app.exception_handler(redis.exceptions.ConnectionError)
async def redis_down(request: Request, exc: redis.exceptions.ConnectionError):
    return JSONResponse(status_code=503, content={"detail": REDIS_DOWN})


@app.get("/", include_in_schema=False)
async def index():
    # no Redis dependency: the page loads even when Redis is down, and says so on submit
    return FileResponse(STATIC_DIR / "index.html")


class JobRequest(BaseModel):
    text: str = Field(min_length=1)


@app.post("/jobs", status_code=202)
def create_job(body: JobRequest, r: redis.Redis = Depends(get_r)):
    job_id = enqueue_job(r, body.text)  # store + publish event, then return immediately
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def read_job(job_id: str, r: redis.Redis = Depends(get_r)):
    job = get_job(r, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    job.pop("text", None)
    return {"job_id": job_id, **job}


def burst_running(r: redis.Redis) -> bool:
    """True while any job of the last simulated burst is unfinished (a flushed/missing job counts as finished)."""
    ids = r.lrange(BURST_KEY, 0, -1)
    pipe = r.pipeline()
    for job_id in ids:
        pipe.hget(job_key(job_id), "status")
    return any(status not in (None, "done", "failed") for status in pipe.execute())


@app.post("/demo/busy", status_code=202, include_in_schema=False)
def start_busy(r: redis.Redis = Depends(get_r)):
    with _burst_lock:
        if burst_running(r):
            raise HTTPException(status_code=409, detail="busy day already running")
        r.delete(BURST_KEY)
        ids = [enqueue_job(r, SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]) for i in range(BURST_SIZE)]
        r.rpush(BURST_KEY, *ids)
    return {"started": BURST_SIZE}


@app.get("/demo/busy", include_in_schema=False)
def busy_status(r: redis.Redis = Depends(get_r)):
    return {"running": burst_running(r)}
