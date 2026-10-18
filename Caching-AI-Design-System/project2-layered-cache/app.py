"""Project 2: support Q&A bot with a LAYERED cache.

Every question tries the cheapest answer first:
  1. exact cache    - same question seen before?           ~1 ms, 0 tokens
  2. semantic cache - a question with the same MEANING?     one cheap embedding call
  3. LLM            - nothing cached: pay full price, then store the answer (tagged by KB topic)
A KB update deletes the cached answers that used that topic (invalidation).
If Redis or the embedding API fails, we skip the cache and still answer (fail-open).

Run: .venv\\Scripts\\uvicorn app:app --port 8302
"""

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import redis
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import cache
from embeddings import embed
from llm import answer

load_dotenv(Path(__file__).parent / ".env")


@dataclass(frozen=True)
class Config:
    ttl_s: int
    semantic_enabled: bool
    threshold: float
    invalidate_on_update: bool
    # Stampede protection: on a miss, one request asks the LLM while identical requests wait for it.
    stampede_protection: bool = True
    lock_ttl_ms: int = 35000   # longer than one LLM call; auto-frees the lock if its holder crashes
    wait_s: float = 35.0       # how long a waiting request waits before calling the LLM itself
    poll_s: float = 0.05


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


CONFIG = Config(
    ttl_s=int(os.getenv("CACHE_TTL_S", "3600")),
    semantic_enabled=_flag("SEMANTIC_ENABLED", "true"),
    threshold=float(os.getenv("SEMANTIC_THRESHOLD", "0.90")),
    invalidate_on_update=_flag("INVALIDATE_ON_UPDATE", "true"),
    stampede_protection=_flag("STAMPEDE_PROTECTION", "true"),
)
KB: dict[str, str] = json.loads((Path(__file__).parent / "kb.json").read_text(encoding="utf-8"))
# Bumped on every KB change. A request that started before a change must not cache its answer:
# it was built from the OLD facts, and invalidation has already run.
KB_VERSION = 0
log = logging.getLogger("uvicorn.error")  # shows up in the uvicorn console

app = FastAPI(title="Project 2 - Support bot, layered cache")
_redis = None
_redis_lock = threading.Lock()


def get_r() -> redis.Redis:
    global _redis
    with _redis_lock:
        if _redis is None:
            url = os.getenv("REDIS_URL", "redis://localhost:6381/0")
            _redis = redis.Redis.from_url(url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)
    return _redis


@app.exception_handler(redis.exceptions.RedisError)
async def redis_down(request: Request, exc: redis.exceptions.RedisError):
    # Only the cache admin endpoints get here; /ask never fails because of Redis.
    return JSONResponse(status_code=503, content={"detail": "Redis unavailable - run: docker compose up -d"})


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class KBUpdate(BaseModel):
    text: str = Field(min_length=1)


def _response(entry: dict, source: str, start: float, *, tokens=None, embedding_tokens=0, embedding_calls=0,
              cache_error=False, similarity=None) -> dict:
    tokens = tokens or {"prompt": 0, "completion": 0, "cached_prompt": 0}
    body = {
        "answer": entry["answer"],
        "source": source,
        "latency_s": round(time.perf_counter() - start, 3),
        "primary_topic": entry["primary_topic"],
        "topics": entry["topics"],
        "tokens": {**tokens, "embedding": embedding_tokens},
        "embedding_calls": embedding_calls,
        "cache_error": cache_error,
    }
    if similarity is not None:
        body["similarity"] = round(similarity, 4)
        body["matched_question"] = entry["question"]
    return body


def _try_record(r, field: str) -> None:
    try:
        cache.record(r, field)
    except redis.exceptions.RedisError:
        pass


def _release(r, question: str, token: str | None) -> None:
    if token:
        try:
            cache.release_lock(r, question, token)
        except redis.exceptions.RedisError:
            pass  # it expires on its own


@app.post("/ask")
def ask(body: AskRequest, r: redis.Redis = Depends(get_r)):
    start, question, cfg = time.perf_counter(), body.question, CONFIG
    kb_version = KB_VERSION  # which version of the facts this request is answering from
    redis_ok, cache_error = True, False
    vector, emb_tokens, emb_calls = None, 0, 0

    # Layer 1: exact match
    try:
        entry = cache.exact_get(r, question)
        if entry:
            cache.record(r, "exact_hits")
            return _response(entry, "exact", start)
    except redis.exceptions.RedisError as exc:
        log.warning("cache: Redis failed on exact lookup, answering without cache: %s", type(exc).__name__)
        redis_ok, cache_error = False, True

    # Layer 2: semantic match
    if cfg.semantic_enabled:
        try:
            vector, emb_tokens = embed(question)
            emb_calls = 1
        except Exception as exc:  # bad key, network, rate limit... skip the semantic layer
            log.warning("cache: embedding failed, skipping semantic cache: %s: %s", type(exc).__name__, exc)
            cache_error = True
        if vector is not None and redis_ok:
            try:
                hit = cache.semantic_get(r, vector, cfg.threshold)
                if hit:
                    entry, similarity = hit
                    cache.record(r, "semantic_hits")
                    return _response(entry, "semantic", start, embedding_tokens=emb_tokens,
                                     embedding_calls=emb_calls, cache_error=cache_error, similarity=similarity)
            except Exception as exc:  # Redis down, or e.g. vectors from a different EMBEDDING_MODEL
                log.warning("cache: semantic lookup failed, answering without cache: %s: %s", type(exc).__name__, exc)
                redis_ok = not isinstance(exc, redis.exceptions.RedisError)
                cache_error = True

    # Stampede protection: if an identical question is already being asked, wait for its answer.
    lock_token = None
    if cfg.stampede_protection and redis_ok:
        try:
            lock_token = cache.acquire_lock(r, question, cfg.lock_ttl_ms)
            if lock_token is None:  # someone else holds the lock -> they're asking the LLM right now
                entry = cache.wait_for_entry(r, question, cfg.wait_s, cfg.poll_s)
                if entry:
                    cache.record(r, "coalesced")
                    body = _response(entry, "exact", start, embedding_tokens=emb_tokens,
                                     embedding_calls=emb_calls, cache_error=cache_error)
                    return {**body, "coalesced": True}
                log.warning("cache: waited %.0fs for another request's answer, calling the LLM myself", cfg.wait_s)
        except redis.exceptions.RedisError as exc:
            log.warning("cache: Redis failed on stampede lock: %s", type(exc).__name__)
            redis_ok, cache_error = False, True

    # Layer 3: the LLM (full price). A failure here is never cached.
    try:
        result = answer(question, KB)
    except Exception as exc:
        _release(r, question, lock_token)  # let the next request try straight away
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
    entry = {"question": question, "answer": result.answer,
             "primary_topic": result.primary_topic, "topics": result.topics}
    if redis_ok:
        try:
            cache.record(r, "misses")
            if kb_version == KB_VERSION:
                cache.store(r, question, entry, cfg.ttl_s, vector)
            else:  # the KB changed while the LLM was answering: this answer may use the OLD facts
                log.info("cache: KB changed during this request, not caching the answer")
        except redis.exceptions.RedisError as exc:
            log.warning("cache: Redis failed on store: %s", type(exc).__name__)
            cache_error = True
    _release(r, question, lock_token)
    if cache_error:
        _try_record(r, "errors")
    tokens = {"prompt": result.prompt_tokens, "completion": result.completion_tokens,
              "cached_prompt": result.cached_prompt_tokens}
    return _response(entry, "llm", start, tokens=tokens, embedding_tokens=emb_tokens,
                     embedding_calls=emb_calls, cache_error=cache_error)


@app.get("/kb")
def read_kb():
    return KB


@app.get("/kb/{topic}")
def read_topic(topic: str):
    if topic not in KB:
        raise HTTPException(status_code=404, detail=f"unknown topic {topic!r}")
    return {"topic": topic, "text": KB[topic]}


@app.put("/kb/{topic}")
def update_topic(topic: str, body: KBUpdate, r: redis.Redis = Depends(get_r)):
    if topic not in KB:
        raise HTTPException(status_code=404, detail=f"unknown topic {topic!r}")
    global KB_VERSION
    KB[topic] = body.text
    KB_VERSION += 1  # in-flight requests that read the old facts will now skip caching
    invalidated, cache_error = 0, False
    if CONFIG.invalidate_on_update:
        try:
            invalidated = cache.invalidate_topic(r, topic)  # cached answers built on the old fact are now wrong
            for _ in range(invalidated):
                cache.record(r, "invalidated_entries")
        except redis.exceptions.RedisError as exc:
            log.warning("cache: Redis failed on invalidation, cached answers may be STALE: %s", type(exc).__name__)
            cache_error = True
    return {"topic": topic, "text": body.text, "invalidated": invalidated, "cache_error": cache_error}


@app.get("/cache/stats")
def cache_stats(r: redis.Redis = Depends(get_r)):
    return cache.stats(r)


@app.delete("/cache")
def cache_clear(r: redis.Redis = Depends(get_r)):
    cache.clear(r)
    return {"cleared": True}
