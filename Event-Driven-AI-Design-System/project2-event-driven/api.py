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

from jobs import enqueue_job, ensure_group, get_job, get_redis

REDIS_DOWN = "Redis unavailable - run: docker compose up -d"
STATIC_DIR = Path(__file__).parent / "static"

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
